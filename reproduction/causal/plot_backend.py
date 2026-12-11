"""Plot verified backend costs; never launches a model or simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .protocol import file_hash, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("reproduction/results/backend_summary.json"))
    parser.add_argument("--out", type=Path, default=Path("reproduction/results/backend_costs"))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    if not summary["complete"] or not summary["verification"]["all_present_pair_checks_passed"]:
        raise ValueError("Plot only a complete verified backend study")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    labels, totals, total_sd = [], [], []
    costs = {"Collection": [], "WM fitting": [], "Actor update": [], "Setup, warmup, host, writes": []}
    data = []
    for mode in ("fixed", "online"):
        for backend in ("physics", "learned"):
            rows = [r for r in summary["rows"] if r["mode"] == mode and r["backend"] == backend]
            if len(rows) != 3:
                raise ValueError("Expected exactly three paired seeds per backend condition")
            mean = lambda field: statistics.mean(r[field] for r in rows)
            values = [mean(field) for field in ("collection_seconds", "wm_seconds", "policy_seconds")]
            total = mean("training_seconds")
            other = total - sum(values)
            if other < -1e-5:
                raise ValueError("Phase totals exceed the complete training clock")
            for key, value in zip(costs, (*values, max(other, 0)), strict=True):
                costs[key].append(value)
            totals.append(total)
            total_sd.append(statistics.stdev(r["training_seconds"] for r in rows))
            labels.append(f"{mode}\n{backend}")
            data.append({"mode": mode, "backend": backend, "total_mean_s": total,
                         "phases_mean_s": dict(zip(costs, (*values, max(other, 0)), strict=True))})
    x, base = np.arange(4), np.zeros(4)
    palette = ("#3B8CB8", "#DEA44B", "#7275B6", "#B8BEC6")
    for (name, values), color in zip(costs.items(), palette, strict=True):
        axes[0].bar(x, values, bottom=base, color=color, label=name, width=.65)
        base += values
    axes[0].errorbar(x, totals, yerr=total_sd, fmt="none", ecolor="#20252B", capsize=4)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Complete recorded training time (s)")
    axes[0].set_title("Training costs (mean ± sample SD, 3 seeds)")
    axes[0].legend(fontsize=8)

    metrics = (("forward", "Forward only"), ("collection_speedup", "Collection"),
               ("steady_iteration_speedup", "Steady iteration"), ("training_speedup", "Complete training"),
               ("training_plus_preparation_speedup", "+ shared teacher prep"))
    ratio_data = []
    for i, (mode, color) in enumerate((("fixed", "#207BA5"), ("online", "#CB6A3B"))):
        group = next(g for g in summary["groups"] if g["mode"] == mode)
        means, spreads = [], []
        for key, _ in metrics:
            if key == "forward":
                values = [r["forward_only_speedup"] for r in summary["rows"] if r["mode"] == mode]
                if any(value is None for value in values):
                    raise ValueError("Missing standalone forward timings")
                mean, spread = statistics.mean(values), statistics.stdev(values)
            else:
                mean, spread = group[key]["mean"], group[key]["sample_sd"]
            means.append(mean)
            spreads.append(spread or 0)
            ratio_data.append({"mode": mode, "metric": key, "mean_ratio": mean, "sample_sd": spread})
        axes[1].bar(np.arange(len(metrics)) + (i - .5) * .36, means, width=.36, color=color,
                    yerr=spreads, capsize=3, label=mode)
    axes[1].set_xticks(np.arange(len(metrics)), [label for _, label in metrics], rotation=15, ha="right")
    axes[1].set_yscale("log")
    axes[1].axhline(1, color="#333333", linestyle=":", linewidth=1)
    axes[1].set_ylabel("Physics time / learned-backend time (×, log scale)")
    axes[1].set_title("Forward throughput and training speed are separate")
    axes[1].legend()
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Warm compile caches; physical evaluation and standalone forward timing excluded from training", fontsize=10)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for extension in ("svg", "png"):
        path = args.out.with_suffix("." + extension)
        fig.savefig(path, dpi=180)
        outputs.append({"file": str(path), "sha256": file_hash(path)})
    plt.close(fig)
    write_json({"input": str(args.summary), "input_sha256": file_hash(args.summary),
                "plotter_sha256": file_hash(Path(__file__)), "costs": data, "ratios": ratio_data, "outputs": outputs,
                "forward_repetitions": "six saved forward measurements per mode, two arms times three seeds",
                "timing_pairs": "three same-GPU training pairs per mode; all independent evaluations excluded",
                "qualification": "See backend_summary for physical policy quality; a timing ratio alone is not equal-quality speedup."},
               args.out.with_suffix(".json"))


if __name__ == "__main__":
    main()
