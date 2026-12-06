"""Draw the figures from results/ and runs/.

    python plots.py
    python plots.py --out ../../SaeedTaghavi.github.io/docs/writing/posts/img

Colours follow the palette of saeedtaghavi.github.io: grey for context and
baselines, blue for the classical model, vermilion for the fine-tuned model.
Lines also differ in marker and dash, so they read in greyscale.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import FIELDS, LABELS, RESULTS, RUNS, read_jsonl

INK = "#13212b"
MUTED = "#a3b1ba"
MUTED_DARK = "#51606b"
ACCENT = "#cf3e24"
BLUE = "#1a5188"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": MUTED_DARK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED_DARK,
        "ytick.color": MUTED_DARK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def load():
    base = json.loads((RESULTS / "baselines.json").read_text())
    tuned = {}
    for p in RESULTS.glob("n*.json"):
        m = json.loads(p.read_text())
        tuned[int(p.stem[1:])] = m
    zero = json.loads((RESULTS / "zero-shot.json").read_text())
    return base, tuned, zero


def learning_curve(base, tuned, zero, out, dpi):
    sizes = sorted(tuned)
    tf = {m["n_train"]: m for m in base if m["method"] == "tfidf"}
    maj = next(m for m in base if m["method"] == "majority" and m["n_train"] == max(sizes))
    pool = max(tf)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    y_tf = [tf[n]["all_three"] for n in sizes]
    y_ft = [tuned[n]["all_three"] for n in sizes]
    ax.plot(sizes, y_tf, "s--", color=BLUE, lw=1.8, ms=6)
    ax.plot(sizes, y_ft, "o-", color=ACCENT, lw=2.2, ms=7)
    ax.plot([pool], [tf[pool]["all_three"]], "s", color=BLUE, ms=6, mfc="white", mew=1.6)
    ax.axhline(zero["all_three"], color=MUTED_DARK, ls=(0, (4, 3)), lw=1.2)
    ax.axhline(maj["all_three"], color=MUTED, ls=":", lw=1.4)

    ax.annotate("QLoRA, Qwen2.5-3B", (sizes[-1], y_ft[-1]), xytext=(8, 4), textcoords="offset points", color=ACCENT, fontweight="bold")
    ax.annotate("TF-IDF + logistic regression", (sizes[-1], y_tf[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=BLUE)
    ax.annotate(f"TF-IDF on all {pool:,}", (pool, tf[pool]["all_three"]), xytext=(-6, 8), textcoords="offset points", color=BLUE, ha="right", fontsize=8.5)
    ax.text(pool * 3.6, zero["all_three"], "same model, no training", ha="right", va="bottom", color=MUTED_DARK, fontsize=8.5)
    ax.text(pool * 3.6, maj["all_three"], "always the most common label", ha="right", va="bottom", color=MUTED_DARK, fontsize=8.5)

    ax.set_xscale("log")
    ax.set_xticks(sizes + [pool])
    ax.set_xticklabels([f"{n:,}" for n in sizes + [pool]])
    ax.set_xlim(sizes[0] * 0.8, pool * 4)
    ax.set_ylim(0, max(y_ft + y_tf + [tf[pool]["all_three"]]) * 1.25)
    ax.set_xlabel("training tickets")
    ax.set_ylabel("test tickets with all three labels right")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", color=MUTED, alpha=0.35, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "ticket-learning-curve.png", dpi=dpi)
    plt.close(fig)


def per_field(base, tuned, zero, out, dpi):
    n = max(tuned)
    tf = next(m for m in base if m["method"] == "tfidf" and m["n_train"] == n)
    maj = next(m for m in base if m["method"] == "majority" and m["n_train"] == n)
    series = [
        ("most common label", maj, MUTED, None),
        ("no training", zero, MUTED_DARK, None),
        (f"TF-IDF, {n:,} tickets", tf, BLUE, None),
        (f"QLoRA, {n:,} tickets", tuned[n], ACCENT, None),
    ]
    groups = [(f, f"{f}_macro_f1") for f in FIELDS]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    width = 0.2
    x = np.arange(len(groups))
    for k, (label, m, color, _) in enumerate(series):
        vals = [m[key] for _, key in groups]
        bars = ax.bar(x + (k - 1.5) * width, vals, width * 0.92, color=color, label=label)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f for f, _ in groups])
    ax.set_ylabel("macro-F1 on the test set")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    ax.grid(axis="y", color=MUTED, alpha=0.35, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "ticket-per-field.png", dpi=dpi)
    plt.close(fig)


def confusion(tuned, out, dpi):
    n = max(tuned)
    preds = read_jsonl(RESULTS / f"n{n}_predictions.jsonl")
    labels = LABELS["queue"]
    idx = {q: i for i, q in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels) + 1))
    for p in preds:
        mat[idx[p["gold_queue"]], idx.get(p["pred_queue"], len(labels))] += 1
    columns = labels + ["(invalid)"]
    if not mat[:, -1].any():
        mat, columns = mat[:, :-1], labels
    row = mat / mat.sum(axis=1, keepdims=True)

    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f6f7", BLUE])
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.imshow(row, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(row.shape[0]):
        for j in range(row.shape[1]):
            if mat[i, j]:
                ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=8, color="white" if row[i, j] > 0.5 else INK)
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"{q} ({int(mat[i].sum())})" for i, q in enumerate(labels)], fontsize=8.5)
    ax.set_xlabel("predicted queue")
    ax.set_ylabel("labelled queue (test tickets)")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "ticket-confusion.png", dpi=dpi)
    plt.close(fig)


def loss(tuned, out, dpi):
    n = max(tuned)
    hist = json.loads((RUNS / f"n{n}" / "log_history.json").read_text())
    tr = [(h["epoch"], h["loss"]) for h in hist if "loss" in h]
    ev = [(h["epoch"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(*zip(*tr), color=MUTED_DARK, lw=1.2)
    ax.plot(*zip(*ev), "o-", color=ACCENT, lw=2, ms=5)
    ax.annotate("training batches", tr[len(tr) // 3], xytext=(0, 14), textcoords="offset points", color=MUTED_DARK)
    ax.annotate("validation tickets", ev[-1], xytext=(-4, -16), textcoords="offset points", color=ACCENT, ha="right", fontweight="bold")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss on the answer tokens")
    ax.set_ylim(0, max(l for _, l in tr[2:]) * 1.15)
    ax.grid(axis="y", color=MUTED, alpha=0.35, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "ticket-loss.png", dpi=dpi)
    plt.close(fig)


def leak(base, out, dpi):
    group = sorted((m["n_train"], m["all_three"]) for m in base if m["method"] == "tfidf")
    rand = sorted((m["n_train"], m["all_three"]) for m in base if m["method"] == "tfidf_random_split")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(*zip(*rand), "^:", color=MUTED_DARK, lw=1.6, ms=6)
    ax.plot(*zip(*group), "s--", color=BLUE, lw=1.8, ms=6)
    ax.text(0.62, 0.78, "random split: rewordings of test\ntickets are in the training set", transform=ax.transAxes, ha="right", va="center", color=MUTED_DARK, fontsize=8.5)
    ax.text(0.98, 0.14, "split by groups of near-duplicates", transform=ax.transAxes, ha="right", va="center", color=BLUE, fontsize=8.5)
    ax.set_xscale("log")
    ns = [n for n, _ in group]
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n:,}" for n in ns])
    ax.set_xlabel("training tickets")
    ax.set_ylabel("TF-IDF: all three labels right")
    ax.set_ylim(0, max(v for _, v in rand) * 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", color=MUTED, alpha=0.35, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "ticket-leak.png", dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS / "figures")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base, tuned, zero = load()
    leak(base, args.out, args.dpi)
    learning_curve(base, tuned, zero, args.out, args.dpi)
    per_field(base, tuned, zero, args.out, args.dpi)
    confusion(tuned, args.out, args.dpi)
    loss(tuned, args.out, args.dpi)
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
