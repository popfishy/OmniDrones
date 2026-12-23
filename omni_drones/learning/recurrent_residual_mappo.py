"""Sequence-preserving PPO with causal risk heads over valid episode prefixes."""

import torch
from torch import nn
from torch.nn import functional as functional
from torch.distributions import Normal


HORIZONS = (4, 12, 31)


def risk_targets(events, valid):
    steps, slots, risks = events.shape
    events = events & valid[..., None]
    labels, masks = [], []
    prefix = functional.pad(events.long().cumsum(0), (0, 0, 0, 0, 1, 0))
    start = torch.arange(steps, device=events.device)
    for horizon in HORIZONS:
        end = (start + horizon).clamp_max(steps)
        positive = prefix[end] > prefix[start]
        complete = ((start + horizon <= steps)[:, None] & valid[end - 1])
        masks.append((complete[..., None] | positive) & valid[..., None])
        labels.append(positive.float())
    return torch.cat(labels, -1), torch.cat(masks, -1)


def returns(reward, value, valid, gamma=.999, trace=.985):
    advantage = torch.zeros_like(value)
    carry = torch.zeros_like(value[0])
    following = torch.zeros_like(value[0])
    for step in reversed(range(len(value))):
        delta = reward[step] / 25 + gamma * following - value[step]
        carry = torch.where(valid[step, :, None], delta + gamma * trace * carry, 0.)
        advantage[step] = carry
        following = torch.where(valid[step, :, None], value[step], 0.)
    result = value + advantage
    real = advantage[valid]
    return (advantage - real.mean()) / real.std(unbiased=False).clamp_min(1e-6), result


class RecurrentResidual(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.base = policy.actor.module[0].module.requires_grad_(False)
        self.critic = policy.critic.module
        self.memory = nn.GRU(73, 128)
        self.correction = nn.Linear(128, 3)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        self.risk = nn.Linear(128, 5 * len(HORIZONS))

    def forward(self, obs, hidden=None):
        steps, slots, agents, features = obs.shape
        center, scale = self.base(obs)
        latents, following = self.memory(obs.reshape(steps, slots * agents, features), hidden)
        latents = latents.reshape(steps, slots, agents, -1)
        dist = Normal(center + .15 * self.correction(latents).tanh(), scale)
        return dist, following, self.risk(latents).mean(-2)

    def optimize(self, rollout, optimizer, epochs=4, length=64, auxiliary=.05):
        obs, central, actions, old_logp, values, rewards, events, valid, states = rollout
        advantage, target = returns(rewards, values, valid)
        labels, known = risk_targets(events, valid)
        losses = []
        chunks = list(range(0, len(obs), length))
        for _ in range(epochs):
            for chunk in torch.randperm(len(chunks)).tolist():
                start = chunks[chunk]
                window = slice(start, start + length)
                active = valid[window]
                if not active.any():
                    continue
                dist, _, logits = self(obs[window], states[chunk])
                ratio = (dist.log_prob(actions[window]).sum(-1) - old_logp[window])[active].exp()
                weights = advantage[window][active]
                actor_loss = -torch.minimum(ratio * weights, ratio.clamp(.9, 1.1) * weights).mean()
                predicted = self.critic(central[window][active]).squeeze(-1)
                value_loss = functional.smooth_l1_loss(predicted, target[window][active])
                weights = known[window].float()
                risk_loss = functional.binary_cross_entropy_with_logits(logits, labels[window],
                            weight=weights, pos_weight=logits.new_full((15,), 12.), reduction='sum') / weights.sum().clamp_min(1)
                loss = actor_loss + value_loss + auxiliary * risk_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 10., error_if_nonfinite=True)
                optimizer.step()
                losses.append(torch.stack((actor_loss, value_loss, risk_loss)).detach())
        return torch.stack(losses).mean(0).tolist()
