"""Measure the four-airframe assembly in Isaac Sim before sizing the gate."""

import argparse
import csv
import json
from pathlib import Path

import torch

from eval_net_gate import evaluation_config
from omni_drones import init_simulation_app


@torch.inference_mode()
def measure(env, output, runs):
    fields = (
        "trial",
        "env",
        "step",
        "seconds",
        "x",
        "length",
        "width",
        "height",
        "pair_left",
        "pair_right",
        "min_spacing",
        "attachment",
        "edge_stretch",
        "passed",
    )
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for repeat in range(runs):
            state = env.reset()
            for step in range(env.max_episode_length):
                state["agents", "action"] = env.action_spec.zero()
                state = env.step(state)["next"]
                if step % 4 == 0:
                    data = (
                        torch.column_stack(
                            (
                                env.net_center[:, 0],
                                env.extent,
                                env.pair_distances,
                                env.minimum_spacing,
                                env.attachment_error,
                                env.virtual_error,
                                env.next_gate,
                            )
                        )
                        .cpu()
                        .tolist()
                    )
                    for index, values in enumerate(data):
                        writer.writerow((repeat, index, step + 1, (step + 1) * env.dt, *values))
                if state["done"].all():
                    break
            stats = state["stats"]
            print(
                "TRIAL",
                repeat,
                json.dumps(
                    {
                        key: stats[key][:, 0].tolist()
                        for key in (
                            "stage_success",
                            "complete_success",
                            "failed_gate",
                            "unstable",
                            "contact",
                            "gate_1_width",
                            "gate_2_width",
                            "gate_3_width",
                            "gate_2_clearance",
                            "gate_1_formation",
                            "gate_2_formation",
                            "gate_3_formation",
                        )
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", default="NetGateFormation")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--width", type=float, default=3.6)
    parser.add_argument(
        "--mode", choices=("adaptive", "expanded", "compressed"), default="adaptive"
    )
    args = parser.parse_args()
    cfg = evaluation_config(args.envs, False, args.task)
    cfg.task.gate_widths[1] = args.width
    cfg.task.formation_mode = args.mode
    app = init_simulation_app(cfg)
    try:
        from omni_drones.envs.transport.net_gate_formation import NetGateFormation

        env = NetGateFormation(cfg, True).eval()
        env.set_seed(781)
        measure(env, args.output, args.runs)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
