"""Paper figure from main.py's llm_sst2 CSV: throughput and GPU memory of each generation
runtime for each Qwen2.5 size, with the whole test set in one batch.

Throughput is the mean over the repeats with its 95% confidence interval; GPU memory is the
mean (the Logger's "gpu memory"). Same style as plot.py; HF and TensorRT-LLM take PyTorch's
and TensorRT's colours from the DINOv2 figure.

  python plot_llm.py                   # from results/llm_a2.csv
  python plot_llm.py <csv> <name>

Writes figures/<name>.{pdf,png} next to this script.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot import ci95          # also applies the paper's rcParams

BATCH = "all"                  # the whole test set in one batch
MODELS = [("qwen2.5-0.5b", "0.5B"), ("qwen2.5-1.5b", "1.5B"), ("qwen2.5-3b", "3B")]
WIDTH = 0.19
# (runtime, legend label, colour, hatch)
SERIES = [
    ("hf",     "HF Transformers", "#4c72b0", ""),
    ("vllm",   "vLLM",            "#da8bc3", "////"),
    ("sglang", "SGLang",          "#c44e52", "..."),
    ("trtllm", "TensorRT-LLM",    "#55a868", "xxx"),
]


def summarize(csv):
    df = pd.read_csv(csv)
    df = df[df["inference_batch_size"].astype(str) == BATCH]
    g = df.groupby(["backbone", "runtime"])
    stats = pd.DataFrame({
        "throughput": g["throughput(requests/s)"].mean(),
        "throughput_ci": g["throughput(requests/s)"].apply(ci95),
        "memory": g["gpu memory(MB)"].mean() / 1024,          # GB
        "accuracy": 100 * g["result"].mean(),
        "runs": g.size(),
    })
    print(stats.round(2).to_string())
    return stats


def panel(ax, stats, col, ci_col, ylabel, xlabel):
    for i, (runtime, label, color, hatch) in enumerate(SERIES):
        rows = [stats.loc[(model, runtime)] for model, _ in MODELS]
        ax.bar([m + (i - 1.5) * WIDTH for m in range(len(MODELS))], [r[col] for r in rows], WIDTH,
               color=color, hatch=hatch, edgecolor="black", linewidth=0.6, label=label, zorder=2,
               yerr=[r[ci_col] for r in rows] if ci_col else None,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6, "zorder": 3})
    top = (stats[col] + (stats[ci_col] if ci_col else 0)).max()
    ax.set_ylim(0, 1.15 * top)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([name for _, name in MODELS])          # Qwen2.5 sizes; the family goes in the caption
    ax.tick_params(axis="x", which="both", length=0)          # group labels, not a scale
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(-0.55, len(MODELS) - 0.45)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main(csv, name):
    stats = summarize(csv)
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.05))
    panel(axs[0], stats, "throughput", "throughput_ci", "Throughput (requests/s)", "(a) Throughput")
    panel(axs[1], stats, "memory", None, "GPU memory (GB)", "(b) GPU memory")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(SERIES), frameon=False,
               bbox_to_anchor=(0.5, 1.01), handlelength=1.6, handleheight=0.9, columnspacing=1.0,
               handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=0.8)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        main(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/llm_a2.csv"),
             "qwen25_sst2_a2")
