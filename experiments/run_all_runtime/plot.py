"""Paper figure from main.py's CSV: throughput and GPU memory of every runtime at FP32 and FP16.

Throughput is the mean over the repeats with its 95% confidence interval; GPU memory is the
mean (the Logger's "gpu memory", which varies by at most a few MB between repeats). Styled like
the FMTK paper's other figures: STIX font, seaborn "deep" colours with black edges and hatches.

  python plot.py                       # both figures from results/dinov2_{a2,jetson}.csv
  python plot.py results/dinov2_a2.csv dinov2s_eurosat_batch1_a2

Writes figures/<name>.{pdf,png} next to this script.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRECISIONS = ["fp32", "fp16"]
GROUP_X = {"fp32": 0.0, "fp16": 1.1}
WIDTH = 0.17
# (runtime, legend label, colour, hatch): the colour-blind-safe subset of seaborn "deep",
# red and green told apart by the hatches too
SERIES = [
    ("pytorch",       "PyTorch",       "#4c72b0", ""),
    ("torch_compile", "torch.compile", "#da8bc3", "////"),
    ("tensorrt",      "TensorRT",      "#55a868", "xxx"),
    ("onnxruntime",   "ONNX Runtime",  "#c44e52", "..."),
]

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 7.5, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "hatch.linewidth": 0.45,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "ytick.minor.width": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,          # embedded TrueType: IEEE PDF eXpress rejects Type 3
})

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def ci95(v):
    """Half-width of the 95% confidence interval of the mean (Student t)."""
    return T95.get(len(v), 1.96) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def summarize(csv):
    df = pd.read_csv(csv)
    g = df.groupby(["runtime", "precision"])
    stats = pd.DataFrame({
        "throughput": g["throughput(samples/s)"].mean(),
        "throughput_ci": g["throughput(samples/s)"].apply(ci95),
        "memory": g["gpu memory(MB)"].mean(),
        "accuracy": 100 * g["result"].mean(),
        "runs": g.size(),
    })
    print(stats.round(2).to_string())
    return stats


def panel(ax, stats, col, ci_col, ylabel, xlabel):
    for runtime, label, color, hatch in SERIES:
        xs, ys, es = [], [], []
        for i, p in enumerate(PRECISIONS):
            if (runtime, p) not in stats.index:
                continue
            row = stats.loc[(runtime, p)]
            xs.append(GROUP_X[p] + ([s[0] for s in SERIES].index(runtime) - 1.5) * WIDTH)
            ys.append(row[col])
            es.append(row[ci_col] if ci_col else 0)
        ax.bar(xs, ys, WIDTH, color=color, hatch=hatch, edgecolor="black", linewidth=0.6, label=label,
               zorder=2, yerr=es if ci_col else None,
               error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6, "zorder": 3})
    top = (stats[col] + (stats[ci_col] if ci_col else 0)).max()
    ax.set_ylim(0, 1.15 * top)
    ax.set_xticks([GROUP_X[p] for p in PRECISIONS])
    ax.set_xticklabels([p.upper() for p in PRECISIONS])
    ax.tick_params(axis="x", which="both", length=0)          # group labels, not a scale
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    ax.set_xlim(GROUP_X["fp32"] - 3 * WIDTH, GROUP_X["fp16"] + 3.2 * WIDTH)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main(csv, name):
    stats = summarize(csv)
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.05))
    panel(axs[0], stats, "throughput", "throughput_ci", "Throughput (samples/s)", "(a) Throughput")
    panel(axs[1], stats, "memory", None, "GPU memory (MB)", "(b) GPU memory")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(SERIES), frameon=False,
               bbox_to_anchor=(0.5, 1.01), handlelength=1.6, handleheight=0.9, columnspacing=1.2,
               handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=0.8)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {out}.pdf/.png")


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = [("results/dinov2_a2.csv", "dinov2s_eurosat_batch1_a2"),
            ("results/dinov2_jetson.csv", "dinov2s_eurosat_batch1_jetson")]

if __name__ == "__main__":
    if len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        for csv, name in DEFAULTS:
            main(os.path.join(HERE, csv), name)
