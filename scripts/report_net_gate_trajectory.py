"""Summarize matched holdouts and chart raw net-centre tracking traces."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def comparison(root):
    measurements = []
    matched = initial_criteria = None
    for case in ("empty", "loaded"):
        for method in ("legacy-zero", "zero", "mappo"):
            run = root / "holdout" / case / method
            rows = read_rows(run / "holdout.csv")
            metadata = json.loads((run / "holdout.json").read_text())
            if len(rows) != 100 or metadata["episodes"] != 100:
                raise ValueError(f"Expected 100 episodes in {run}")
            starts = [(r["seed"], r["start_x_m"], r["start_y_m"]) for r in rows]
            if matched is None:
                matched, initial_criteria = starts, metadata["assessment"]
            if starts != matched or metadata["assessment"] != initial_criteria:
                raise ValueError(f"Starts or frozen criteria differ in {run}")
            if len({seed for seed, _, _ in starts}) != 100:
                raise ValueError(f"Duplicate holdout seeds in {run}")
            success = sum(float(r["complete_success"]) == 1 for r in rows)
            measurements.append({
                "condition": case,
                "method": method,
                "passed_two_gates": sum(int(r["passed_gates"]) == 2 for r in rows),
                "complete": success,
                "passes_90_of_100": success >= 90,
                "collision_episodes": sum(r["outcome"] == "contact" for r in rows),
                "mean_position_rmse_m": mean(float(r["position_rmse_m"]) for r in rows),
                "mean_velocity_rmse_m_s": mean(float(r["velocity_rmse_m_s"]) for r in rows),
                "minimum_narrow_clearance_m": min(float(r["gate_1_clearance_m"]) for r in rows),
                "minimum_wide_clearance_m": min(float(r["gate_2_clearance_m"]) for r in rows),
                "minimum_assembly_spacing_m": min(float(r["spacing_min_m"]) for r in rows),
                "minimum_cruise_speed_m_s": min(float(r["progress_min_m_s"]) for r in rows),
                "maximum_attachment_m": max(float(r["attachment_max_m"]) for r in rows),
                "maximum_flight_attachment_m": max(float(r["flight_attachment_max_m"]) for r in rows),
                "first_failure_counts": dict(Counter(
                    r["first_failure_reason"] for r in rows if r["first_failure_reason"]
                )),
                "payload_kg": metadata["preinstalled_payload_kg"],
                "payload_retained": sum(float(r["payload_retained"]) == 1 for r in rows) if case == "loaded" else None,
                "cargo_recovery_s": None,  # The fixed load is already present at reset.
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "training_frames": metadata["training_frames"],
            })
    timed_release = {}
    loading_root = root.parent / "net_gate_loading-26-12-02"
    for label, folder in (("mappo", "evaluation"), ("zero", "zero")):
        path = loading_root / folder / "holdout.csv"
        if path.is_file():
            data = read_rows(path)
            recovered = [float(row["recovery_s"]) for row in data if float(row["settled"]) == 1]
            timed_release[label] = {
                "episodes": len(data), "settled_episodes": len(recovered),
                "mean_recovery_s": mean(recovered) if recovered else None,
                "maximum_recovery_s": max(recovered) if recovered else None,
                "seed_first": int(data[0]["seed"]), "seed_last": int(data[-1]["seed"]),
            }
    return {
        "matched_seed_first": int(matched[0][0]), "matched_seed_last": int(matched[-1][0]),
        "assessment": initial_criteria, "methods": measurements,
        "historical_net_gate_loading": timed_release,
    }


def plot_trace(path, output):
    rows = read_rows(path)
    time = np.asarray([float(row["time_s"]) for row in rows])
    figure, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for axis, color in zip("xyz", ("tab:blue", "tab:green", "tab:orange")):
        for panel, key, unit in zip(axes, ("p", "v", "a"), ("m", "m_s", "m_s2")):
            actual = "a_filtered" if key == "a" else key
            panel.plot(time, [float(row[f"{actual}_{axis}_{unit}"]) for row in rows], color=color, label=f"{axis} measured")
            panel.plot(time, [float(row[f"{key}_ref_{axis}_{unit}"]) for row in rows], color=color, linestyle="--", label=f"{axis} reference")
    for panel, label in zip(axes, ("Position (m)", "Velocity (m/s)", "Acceleration (m/s²)")):
        panel.grid(alpha=0.22)
        panel.set_ylabel(label)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Episode time (s)")
    figure.savefig(output / f"{path.stem}.png", dpi=160)
    plt.close(figure)
    figure, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
    for panel, key, label in zip(axes, ("position_error_m", "velocity_error_m_s"), ("Position error (m)", "Velocity error (m/s)")):
        panel.plot(time, [float(row[key]) for row in rows], color="tab:blue")
        panel.grid(alpha=0.22)
        panel.set_ylabel(label)
    axes[-1].set_xlabel("Episode time (s)")
    figure.savefig(output / f"{path.stem}_error.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = comparison(args.root)
    (args.root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    playback = args.root / "playback"
    for path in sorted(playback.rglob("*_trace.csv")):
        plot_trace(path, path.parent)
    for row in report["methods"]:
        print(row["condition"], row["method"], row["complete"], row["mean_position_rmse_m"],
              row["mean_velocity_rmse_m_s"], row["minimum_narrow_clearance_m"])


if __name__ == "__main__":
    main()
