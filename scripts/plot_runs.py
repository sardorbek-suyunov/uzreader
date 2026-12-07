"""Plot training curves of finished runs for the report and slides.

Reads runs/<name>/log.csv (written by uzreader.train every --eval-every steps) and draws
two panels side by side: validation CER (%) and the smoothed training CTC loss, both
against the training step. Two panels instead of one chart with two y-axes, because
the two measures have different scales.

    python scripts/plot_runs.py                                  # E1-E3, default output
    python scripts/plot_runs.py E1_crnn_synth E3_crnn_norm --out fig.png

Reused (disclosed): matplotlib for drawing.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-3 of the team's chart palette (blue, orange, aqua), always in this
# order so a run keeps its color in every figure. Each run also gets its own marker shape,
# so the lines stay apart in grayscale prints and for colorblind readers.
COLORS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "^"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

DEFAULT_RUNS = ["E1_crnn_synth", "E2_ctr_synth", "E3_crnn_norm"]


def read_log(run: str) -> dict[str, list[float]]:
    with open(Path("runs") / run / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in ("step", "train_loss", "val_cer")}


def label_for(run: str) -> str:
    """'E1 CRNN' / 'E2 CNN+Transformer' / 'E3 CRNN + norm', from the run's config.json."""
    cfg = json.loads((Path("runs") / run / "config.json").read_text(encoding="utf-8"))
    model = {"crnn": "CRNN", "ctr": "CNN+Transformer"}.get(cfg["model"], cfg["model"])
    pre = "" if cfg.get("preproc", "none") == "none" else f" + {cfg['preproc']}"
    return f"{run.split('_')[0]} {model}{pre}"


def dodge(values: list[float], min_gap: float) -> list[float]:
    """Spread end-of-line label positions apart so close lines get readable labels."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = list(values)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def panel(ax, logs, labels, key, scale, title, ylabel, fmt):
    ends = []
    for i, (run, log) in enumerate(logs.items()):
        y = [v * scale for v in log[key]]
        ax.plot(log["step"], y, color=COLORS[i], lw=2, marker=MARKERS[i], ms=6,
                mec="white", mew=1.2, label=labels[run], zorder=3)
        ends.append(y[-1])
    lo, hi = ax.get_ylim()
    x_end = max(max(log["step"]) for log in logs.values())
    for i, (run, y_lab) in enumerate(zip(logs, dodge(ends, (hi - lo) * 0.06))):
        ax.annotate(f"{labels[run].split()[0]}  {fmt.format(ends[i])}", (x_end, ends[i]),
                    xytext=(x_end * 1.025, y_lab), color=INK, fontsize=9, va="center",
                    annotation_clip=False)
    ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.set_xlabel("training step", color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--out", default="experiments/figures/training_curves.png")
    args = ap.parse_args()
    if len(args.runs) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs per figure; make a second figure")

    logs = {r: read_log(r) for r in args.runs}
    labels = {r: label_for(r) for r in args.runs}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    panel(axes[0], logs, labels, "val_cer", 100, "Validation CER (synthetic val, 6,000 lines)",
          "CER %", "{:.2f}%")
    panel(axes[1], logs, labels, "train_loss", 1, "Training CTC loss (smoothed)",
          "loss", "{:.3f}")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False,
               fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 0.97, 0.93), w_pad=4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
