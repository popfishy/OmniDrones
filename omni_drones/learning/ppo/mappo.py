# MIT License
#
# Copyright (c) 2023 Botian Xu, Tsinghua University
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
This is a more concise and readable implementation of MAPPO using TorchRL.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

from torch.func import vmap
from tensordict import TensorDict
from tensordict.nn import (
    EnsembleModule as _EnsembleModule,
    TensorDictSequential,
    TensorDictModule,
    TensorDictModuleBase,
    make_functional,
    TensorDictParams
)
from torchrl.modules import ProbabilisticActor
from torchrl.data import TensorSpec, CompositeSpec
from torchrl.envs.transforms import CatTensors
from einops.layers.torch import Rearrange, Reduce

from omegaconf import OmegaConf

from .common import GAE, make_mlp
from ..modules.distributions import IndependentNormal, TanhNormalWithEntropy
from ..utils.valuenorm import ValueNorm1


def resolve_gae_parameters(cfg):
    """Read the discount and GAE trace parameters from the algorithm config."""
    gamma = float(OmegaConf.select(cfg, "gamma", default=0.99))
    gae_lambda = float(OmegaConf.select(cfg, "gae_lambda", default=0.95))
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1]")
    return gamma, gae_lambda

def make_transformer(
    obs_spec: CompositeSpec,
    embed_dim: int=128,
    nhead: int=1,
    num_layers: int=1
):

    embedding_keys = []
    embeddings = []

    for key, spec in obs_spec.items(True, True):
        embeddings.append(TensorDictModule(nn.LazyLinear(embed_dim), [key], [key + "_embedding"]))
        embedding_keys.append(key + "_embedding")

    encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=nhead, dim_feedforward=256)
    encoder = nn.Sequential(
        nn.TransformerEncoder(encoder_layer, num_layers=num_layers),
        Reduce("b t n e -> b n e", "mean")
    )

    module = TensorDictSequential(
        *embeddings,
        CatTensors(embedding_keys, "embedding", del_keys=True),
        TensorDictModule(encoder, ["embedding"], ["embedding"]),
    )

    return module


class Actor(nn.Module):
    def __init__(
        self,
        action_dim: int,
        predict_std: bool = False,
        initial_loc: float = 0.0,
        initial_std: float = 1.0,
        min_std: float = 1.0e-4,
    ) -> None:
        super().__init__()
        self.predict_std = predict_std
        self.initial_loc = float(initial_loc)
        self.initial_std = float(initial_std)
        self.min_std = float(min_std)
        if self.initial_std <= 0.0 or self.min_std <= 0.0:
            raise ValueError("initial_std and min_std must be positive")
        if predict_std:
            self.actor_mean = nn.LazyLinear(action_dim * 2)
        else:
            self.actor_mean = nn.LazyLinear(action_dim)
            self.actor_std = nn.Parameter(
                torch.full((action_dim,), math.log(initial_std))
            )
        self.scale_mapping = torch.exp

    def reset_output_parameters(self):
        """Initialize the policy around a known-safe action operating point."""
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        if self.predict_std:
            action_dim = self.actor_mean.bias.numel() // 2
            with torch.no_grad():
                self.actor_mean.bias[:action_dim].fill_(self.initial_loc)
                self.actor_mean.bias[action_dim:].fill_(
                    math.log(self.initial_std)
                )
        else:
            nn.init.constant_(self.actor_mean.bias, self.initial_loc)
            nn.init.constant_(
                self.actor_std, math.log(self.initial_std)
            )

    def forward(self, features: torch.Tensor):
        if self.predict_std:
            loc, scale = self.actor_mean(features).chunk(2, dim=-1)
        else:
            loc = self.actor_mean(features)
            scale = self.actor_std.expand_as(loc)
        scale = self.scale_mapping(scale).clamp_min(self.min_std)
        return loc, scale


class EnsembleModule(_EnsembleModule):

    def __init__(self, module: TensorDictModuleBase, num_copies: int):
        super(_EnsembleModule, self).__init__()
        self.in_keys = module.in_keys
        self.out_keys = module.out_keys
        self.num_copies = num_copies

        # Each copy is independently trainable even though all agents start from
        # the same safe operating point. Clone removes expanded zero-stride views.
        params_td = make_functional(module).expand(num_copies).clone().to_tensordict()
        self.module = module
        self.vmapped_forward = vmap(self.module, (1, 0), 1)
        self.params_td = TensorDictParams(params_td)

    def forward(self, tensordict: TensorDict):
        tensordict = tensordict.select(*self.in_keys)
        tensordict.batch_size = [tensordict.shape[0], self.num_copies]
        return self.vmapped_forward(tensordict, self.params_td)


def init_(module):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, 0.01)
        nn.init.constant_(module.bias, 0.)


class MAPPO:

    def __init__(
        self,
        cfg,
        observation_spec: CompositeSpec,
        action_spec: TensorSpec,
        reward_spec: TensorSpec,
        device
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.entropy_coef = OmegaConf.select(cfg, "entropy_coef", default=0.001)
        self.clip_param = OmegaConf.select(cfg, "clip_param", default=0.1)
        self.critic_loss_fn = nn.HuberLoss(delta=10)
        self.gamma, self.gae_lambda = resolve_gae_parameters(cfg)
        self.gae = GAE(self.gamma, self.gae_lambda)

        if not action_spec.ndim > 2:
            raise ValueError("Please use PPOPolicy for single-agent environments.")

        self.num_agents, self.action_dim = action_spec.shape[-2:]
        fake_input = observation_spec.zero()

        self.action_distribution = OmegaConf.select(
            cfg, "action_distribution", default="tanh_normal"
        )
        initial_action_mean = float(
            OmegaConf.select(cfg, "action_mean_init", default=0.0)
        )
        initial_action_std = float(
            OmegaConf.select(cfg, "action_std_init", default=0.5)
        )
        self.minimum_action_std = float(
            OmegaConf.select(cfg, "action_std_min", default=1.0e-4)
        )
        self.curriculum_action_std_reset = float(
            OmegaConf.select(
                cfg,
                "curriculum_action_std_reset",
                default=initial_action_std,
            )
        )
        if not 0.0 < initial_action_std:
            raise ValueError("action_std_init must be positive")
        if not 0.0 < self.minimum_action_std:
            raise ValueError("action_std_min must be positive")
        if self.action_distribution == "tanh_normal":
            bounded_mean = torch.tensor(initial_action_mean).clamp(
                -1.0 + 1.0e-6, 1.0 - 1.0e-6
            )
            initial_loc = torch.atanh(bounded_mean).item()
            distribution_class = TanhNormalWithEntropy
            distribution_kwargs = {
                "low": -1.0,
                "high": 1.0,
                "event_dims": 1,
            }
        elif self.action_distribution == "normal":
            initial_loc = initial_action_mean
            distribution_class = IndependentNormal
            distribution_kwargs = {}
        else:
            raise ValueError(
                f"Unknown MAPPO action_distribution: {self.action_distribution}"
            )

        actor_module = TensorDictModule(
            nn.Sequential(
                make_mlp([256, 256], nn.Mish),
                Actor(
                    self.action_dim,
                    initial_loc=initial_loc,
                    initial_std=initial_action_std,
                    min_std=self.minimum_action_std,
                )
            ),
            [("agents", "observation")], ["loc", "scale"]
        ).to(self.device)
        actor_module(fake_input)
        actor_module.apply(init_)
        for module in actor_module.modules():
            if isinstance(module, Actor):
                module.reset_output_parameters()

        if not cfg.share_actor:
            actor_module = EnsembleModule(actor_module, self.num_agents)

        self.actor = ProbabilisticActor(
            module=actor_module,
            in_keys=["loc", "scale"],
            out_keys=[("agents", "action")],
            distribution_class=distribution_class,
            distribution_kwargs=distribution_kwargs,
            return_log_prob=True
        ).to(self.device)

        self.critic = TensorDictModule(
            nn.Sequential(
                make_mlp([512, 256], nn.Mish),
                nn.LazyLinear(self.num_agents),
                Rearrange("... -> ... 1")
            ),
            [("agents", "observation_central")], ["state_value"]
        ).to(self.device)
        self.critic(fake_input)
        self.critic.apply(init_)

        actor_lr = OmegaConf.select(cfg, "actor.lr", default=5e-4)
        critic_lr = OmegaConf.select(cfg, "critic.lr", default=5e-4)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.value_norm = ValueNorm1(input_shape=1).to(self.device)

    @torch.no_grad()
    def on_curriculum_stage_change(self):
        """Keep policy weights while restoring exploration and critic scaling."""
        reset_std = max(
            self.curriculum_action_std_reset, self.minimum_action_std
        )
        reset_parameters = []
        for name, parameter in self.actor.named_parameters():
            if name.endswith("actor_std"):
                parameter.fill_(math.log(reset_std))
                reset_parameters.append(parameter)
        for parameter in reset_parameters:
            self.actor_opt.state.pop(parameter, None)
        self.value_norm.reset_parameters()
        return {
            "action_std": reset_std,
            "parameters_reset": len(reset_parameters),
        }

    def __call__(self, tensordict: TensorDict):
        tensordict.update(self.actor(tensordict))
        self.critic(tensordict)
        return tensordict

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "value_norm": self.value_norm.state_dict(),
        }

    def load_state_dict(self, state_dict):
        self.actor.load_state_dict(state_dict["actor"])
        self.critic.load_state_dict(state_dict["critic"])
        self.actor_opt.load_state_dict(state_dict["actor_opt"])
        self.critic_opt.load_state_dict(state_dict["critic_opt"])
        self.value_norm.load_state_dict(state_dict["value_norm"])

    def train_op(self, tensordict: TensorDict):
        rollout_actions = tensordict[("agents", "action")]
        rollout_action_info = {
            "action/mean": rollout_actions.mean().item(),
            "action/min": rollout_actions.amin().item(),
            "action/max": rollout_actions.amax().item(),
            "action/saturation_fraction": (
                rollout_actions.abs() >= 0.98
            ).float().mean().item(),
        }
        if "loc" in tensordict.keys():
            rollout_action_info["action/loc_mean"] = tensordict["loc"].mean().item()
        if "scale" in tensordict.keys():
            rollout_action_info["action/scale_mean"] = tensordict["scale"].mean().item()

        next_tensordict = tensordict["next"]
        with torch.no_grad():
            next_values = self.critic(next_tensordict)["state_value"]
        rewards = tensordict[("next", "agents", "reward")]
        dones = tensordict[("next", "terminated")]
        dones = einops.repeat(dones, "t n 1 -> t n a 1", a=self.num_agents)
        values = tensordict["state_value"]
        values = self.value_norm.denormalize(values)
        next_values = self.value_norm.denormalize(next_values)

        finite_inputs = {
            "rewards": rewards,
            "values": values,
            "next_values": next_values,
        }
        nonfinite = {
            name: int((~torch.isfinite(tensor)).sum().item())
            for name, tensor in finite_inputs.items()
            if not torch.isfinite(tensor).all()
        }
        if nonfinite:
            raise RuntimeError(
                "MAPPO received non-finite rollout tensors: " + str(nonfinite)
            )

        adv, ret = self.gae(rewards, dones, values, next_values)
        adv_mean = adv.mean()
        adv_std = adv.std()
        adv = (adv - adv_mean) / adv_std.clip(1e-7)
        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)

        tensordict.set("adv", adv)
        tensordict.set("ret", ret)

        infos = []
        for epoch in range(self.cfg.ppo_epochs):
            batch = make_batch(tensordict, self.cfg.num_minibatches)
            for minibatch in batch:
                info = self._update(minibatch)
                if info is not None:
                    infos.append(info)

        if not infos:
            raise RuntimeError(
                "MAPPO has no valid non-reset samples in this rollout. "
                "Check environment termination/reset frequency."
            )

        infos: TensorDict = torch.stack(infos).to_tensordict()
        infos = infos.apply(torch.mean, batch_size=[])
        rollout_action_info.update({k: v.item() for k, v in infos.items()})
        return rollout_action_info

    def _update(self, tensordict: TensorDict):
        tensordict = tensordict[~tensordict["is_init"].squeeze(1)]
        if tensordict.numel() == 0:
            return None
        dist = self.actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[("agents", "action")])
        entropy = dist.entropy().mean()

        adv = tensordict["adv"]
        ratio = torch.exp(log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1.-self.clip_param, 1.+self.clip_param)
        policy_loss = - torch.mean(torch.min(surr1, surr2)) * self.action_dim
        entropy_loss = - self.entropy_coef * entropy

        b_values = tensordict["state_value"]
        b_returns = tensordict["ret"]
        values = self.critic(tensordict)["state_value"]
        values_clipped = b_values + (values - b_values).clamp(
            -self.clip_param, self.clip_param
        )
        value_loss_clipped = self.critic_loss_fn(b_returns, values_clipped)
        value_loss_original = self.critic_loss_fn(b_returns, values)
        value_loss = torch.max(value_loss_original, value_loss_clipped)

        loss = policy_loss + entropy_loss + value_loss
        if not torch.isfinite(loss):
            raise RuntimeError(
                "MAPPO loss became non-finite before backward: "
                f"policy={policy_loss.item()}, value={value_loss.item()}, "
                f"entropy={entropy.item()}"
            )
        self.actor_opt.zero_grad()
        self.critic_opt.zero_grad()
        loss.backward()
        max_grad_norm = OmegaConf.select(self.cfg, "max_grad_norm", default=5.0)
        actor_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.actor.parameters(), max_grad_norm)
        critic_grad_norm = nn.utils.clip_grad.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
        self.actor_opt.step()
        self.critic_opt.step()
        explained_var = 1 - F.mse_loss(values, b_returns) / b_returns.var()
        return TensorDict({
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "actor_grad_norm": actor_grad_norm,
            "critic_grad_norm": critic_grad_norm,
            "explained_var": explained_var
        }, [])


def make_batch(tensordict: TensorDict, num_minibatches: int):
    tensordict = tensordict.reshape(-1)
    perm = torch.randperm(
        (tensordict.shape[0] // num_minibatches) * num_minibatches,
        device=tensordict.device,
    ).reshape(num_minibatches, -1)
    for indices in perm:
        yield tensordict[indices]
