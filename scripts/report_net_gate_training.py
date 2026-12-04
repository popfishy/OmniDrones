"""Export metrics and plots from a local W&B NetGate training run."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wandb_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gates", type=int, choices=(2, 3), required=True)
    args = parser.parse_args()

    datastore = DataStore()
    datastore.open_for_scan(str(args.wandb_file))
    rows = []
    while payload := datastore.scan_data():
        record = wandb_internal_pb2.Record.FromString(payload)
        if record.HasField("history"):
            rows.append(
                {
                    item.key or ".".join(item.nested_key): json.loads(item.value_json)
                    for item in record.history.item
                }
            )
    if not rows:
        raise ValueError(f"No training history in {args.wandb_file}")

    args.output.mkdir(parents=True, exist_ok=True)
    keys = set().union(*(row.keys() for row in rows)) - {
        "_timestamp",
        "_runtime",
        "_step",
        "env_frames",
    }
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["env_frames", *sorted(keys)], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    figure, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained", sharex=True)
    series = {
        "return": (axes[0], "Team return"),
        "stage_success": (axes[1], "Full course"),
        "complete_success": (axes[1], "Course and formation"),
        "contact": (axes[1], "Contact"),
        **{f"gate_{i}": (axes[1], f"Gate {i}") for i in range(1, args.gates + 1)},
    }
    for key, (axis, label) in series.items():
        for split in ("train", "eval"):
            full_key = f"{split}/stats.{key}"
            points = [(row["env_frames"], row[full_key]) for row in rows if full_key in row]
            if points:
                axis.plot(
                    *zip(*points),
                    label=f"{label} ({split})",
                    marker="." if split == "eval" else None,
                )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(loc="best")
    axes[0].set_ylabel("Episode return")
    axes[1].set_ylabel("Episode fraction")
    axes[1].set_xlabel("Environment frames")
    axes[1].set_ylim(-0.05, 1.05)
    figure.savefig(args.output / "curves.png", dpi=150)


if __name__ == "__main__":
    main()
