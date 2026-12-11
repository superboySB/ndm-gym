"""Replot the two published quadrotor speedup rows; run no benchmark.

All plotted values are parsed from the pinned upstream Markdown table. The
first panel follows speedups.webp: batch step time relative to the corresponding
MuJoCo-Warp baseline. The second shows which inference optimization produced it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reproduction/results"
SOURCE = ROOT / "benchmarks/quadrotor_racing_tracking/results_a100.md"
ORIGINAL = ROOT / "docs/media/speedups.webp"
BASE = "f74be5a8284c10dde2dbdd206acd974456430d71"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair(cell: str) -> list[dict]:
    values = []
    for item in cell.split("/"):
        numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", item)]
        values.append({"mean": numbers[0], "sd": numbers[1] if len(numbers) > 1 else None})
    if len(values) != 2:
        raise ValueError(f"Expected ST / SM pair: {cell}")
    return values


def data() -> dict:
    row = next(line for line in SOURCE.read_text().splitlines() if line.startswith("| 4,096 |"))
    cells = [x.strip() for x in row.strip("|").split("|")]
    if len(cells) != 6:
        raise ValueError("Published throughput table layout changed")
    parsed = [pair(cell) for cell in cells[1:]]
    models = []
    for index, (name, kind) in enumerate((("SuperTrack", "acceleration"), ("SuperMimic", "increment"))):
        physics, ordinary, compiled, kernel, speedup = [x[index] for x in parsed]
        models.append({
            "algorithm": name, "world_model": kind,
            "physics_million_world_steps_s": physics["mean"],
            "ordinary_million_world_steps_s": ordinary["mean"],
            "fused_layers_million_world_steps_s": compiled["mean"],
            "fused_layers_sd": compiled["sd"],
            "fused_kernel_million_world_steps_s": kernel["mean"],
            "fused_kernel_sd": kernel["sd"],
            "published_speedup": speedup["mean"],
            "time_fraction_from_published_speedup": 1 / speedup["mean"],
            "ratio_from_rounded_throughputs": kernel["mean"] / physics["mean"],
            "approx_batch_physics_ms_from_rounded_throughput": 4096 / (physics["mean"] * 1000),
            "approx_batch_kernel_ms_from_rounded_throughput": 4096 / (kernel["mean"] * 1000),
        })
    if [x["published_speedup"] for x in models] != [22.8, 22.6]:
        raise ValueError("The two published chart labels have changed")
    return {
        "kind": "replot_of_published_values_not_a_new_experiment",
        "source": str(SOURCE.relative_to(ROOT)), "source_sha256": sha(SOURCE),
        "source_url": f"https://github.com/superboySB/ndm-gym/blob/{BASE}/benchmarks/quadrotor_racing_tracking/results_a100.md#the-world-model-as-the-simulator",
        "original_chart": str(ORIGINAL.relative_to(ROOT)), "original_chart_sha256": sha(ORIGINAL),
        "settings": {
            "gpu": "one otherwise idle A100 40GB SXM4", "worlds": 4096,
            "control_step_ms": 10, "physics_substeps_per_control_step": 4,
            "checkpoint_training_iterations": 6000, "training_seeds": [0, 1, 2],
            "model_selection": "contributed study selected configurations, not the later named accurate configurations",
            "world_model_mlp_hidden": [256, 256, 256], "precision": "fp32 weights, TF32 matrix products",
            "warmup_steps": 50, "additional_warmup_seconds": 2,
            "timed_steps_per_repeat": 500, "timing_repeats": 5,
            "aggregation": "median timing per checkpoint, mean and sample SD across training seeds",
        },
        "rounding_note": "The table supplies rounded summaries, not raw timings or the exact ratio aggregation. Preserve the published 22.6 label rather than replacing it with 73.7 / 3.27; the displayed summaries cannot recover the exact ratio.",
        "scope": "Forward state-transition inference only. No collection, WM fitting, actor backward, critic update or full training speedup is measured.",
        "models": models,
    }


def main() -> None:
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Use reproduction/run.sh python reproduction/analysis/plot_quadrotor_speedups.py")
    result = data()
    RESULTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "ndm-gym-reimplementation"})
    fig, (time_ax, throughput_ax) = plt.subplots(2, 1, figsize=(10.8, 8.2), gridspec_kw={"height_ratios": [1, 1.6]})
    models = result["models"]
    names = [f"{row['algorithm']}\n{row['world_model']} model" for row in models]
    colors = ["#2166ac", "#d97918"]
    y = np.arange(2)
    time_ax.barh(y, [100, 100], height=.48, color="#e0e0e0", label="MuJoCo-Warp control step = 100%")
    fractions = [100 * x["time_fraction_from_published_speedup"] for x in models]
    time_ax.barh(y, fractions, height=.48, color=colors)
    for i, row in enumerate(models):
        time_ax.text(7, i, f"{fractions[i]:.2f}% of physics time   |   {row['published_speedup']:.1f}x", va="center", fontweight="bold", color=colors[i])
    time_ax.set_yticks(y, names)
    time_ax.invert_yaxis()
    time_ax.set_xlim(0, 105)
    time_ax.set_xlabel("Batch step time relative to its own physics baseline [%; lower is faster]")
    time_ax.set_title("The two quadrotor rows in speedups.webp", fontweight="bold", pad=12)
    time_ax.legend(loc="lower right", frameon=False, fontsize=9)
    time_ax.spines[["top", "right"]].set_visible(False)

    fields = ["physics_million_world_steps_s", "ordinary_million_world_steps_s", "fused_layers_million_world_steps_s", "fused_kernel_million_world_steps_s"]
    labels = ["MuJoCo-Warp\n4 physics substeps", "Ordinary WM\ntraining step path", "Fused WM\nMLP layer by layer", "Fused WM\nMLP one kernel"]
    x = np.arange(4)
    for index, row in enumerate(models):
        values = [row[key] for key in fields]
        bars = throughput_ax.bar(x + (index - .5) * .35, values, width=.34, color=colors[index], label=row["algorithm"])
        for bar, value in zip(bars, values):
            throughput_ax.text(bar.get_x() + bar.get_width()/2, value + 1.1, f"{value:.2f}".rstrip("0").rstrip("."), ha="center", va="bottom", fontsize=10)
    throughput_ax.set_xticks(x, labels)
    throughput_ax.set_ylim(0, 88)
    throughput_ax.set_ylabel("Million world control-steps / second")
    throughput_ax.set_title("Most of the headline ratio comes from the fused inference path", pad=12)
    throughput_ax.legend(loc="upper left", frameon=False)
    throughput_ax.grid(axis="y", color="#dddddd", linewidth=.7)
    throughput_ax.set_axisbelow(True)
    throughput_ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Published A100 results: 4,096 worlds, one 10 ms control step per world", y=.985, fontsize=14)
    fig.text(.5, .022, "Published table values re-plotted; no new experiment. fp32 / TF32, 6,000-iteration selected models.\n22.8x / 22.6x are forward dynamics speedups, not end-to-end training speedups.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .075, 1, .955), h_pad=2.0)
    for extension in ("svg", "png"):
        output = RESULTS / f"quadrotor_speedups.{extension}"
        fig.savefig(output, dpi=180, metadata={"Date": None} if extension == "svg"
                    else {"Software": "NDM Gym reproduction"})
        if extension == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
    plt.close(fig)
    with (RESULTS / "quadrotor_speedups.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(models[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(models)
    result["plot_script_sha256"] = sha(Path(__file__))
    result["plots"] = {name: sha(RESULTS / name) for name in ("quadrotor_speedups.svg", "quadrotor_speedups.png", "quadrotor_speedups.csv")}
    (RESULTS / "quadrotor_speedups.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"models": [x["algorithm"] for x in models], "published_speedups": [x["published_speedup"] for x in models], "new_experiments": 0}))


if __name__ == "__main__":
    main()
