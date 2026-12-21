"""Rebuild paper figures from the compact, redistributable statistics."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wiki_summary import summarize

HERE = Path(__file__).resolve().parent
NAVY, TEAL, ORANGE, GRAY = "#21334b", "#00756e", "#b24d2a", "#657289"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.edgecolor": "#a8b7c4",
        "axes.labelcolor": NAVY,
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 2,
        "ytick.major.size": 0,
    }
)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, path):
    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.03,
        metadata={"CreationDate": None, "ModDate": None, "Creator": "ATG4LLM"},
    )
    plt.close(fig)


def sensitivity(base, out):
    r = read(base / "controlled.csv")
    assert len(r) == 40
    fig, ax = plt.subplots(1, 2, figsize=(6.55, 2.08))
    fig.subplots_adjust(wspace=0.29)
    for j, (key, unit, title) in enumerate(
        [
            ("keep", "pp", "A   Retention difference (pp)"),
            ("ppl", "PPL", "B   Perplexity difference"),
        ]
    ):
        a = ax[j]
        a.set_title(title, loc="left", pad=7)
        a.axhline(0, lw=0.9, c=NAVY, zorder=0)
        a.grid(axis="y", color="#e0e7eb", lw=0.6)
        a.set_axisbelow(True)
        for k, color, marker in [(230, GRAY, "s"), (231, TEAL, "o")]:
            pairs = [
                (float(row["level"]), float(row[key + "1"]) - float(row[key + "0"]))
                for row in r
                if int(row["train"]) == k
            ]
            xs, ys = zip(*pairs)
            a.scatter(xs, ys, s=11, c=color, marker=marker, lw=0, label=f"{k} correct")
            for x, y in pairs:
                if x == 0.84:
                    a.scatter([x], [y], s=60, edgecolors=NAVY, facecolor="none", lw=1)
        a.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2])
        a.set_xlim(0.34, 1.22)
        a.set_ylim(*((-0.3, 6.65) if not j else (-4.9, 1.05)))
        a.set_xlabel("Scale $t$")
    ax[0].legend(
        loc="lower right", frameon=False, fontsize=7, handlelength=0.9, borderpad=0.15
    )
    save(fig, out / "scales.pdf")


def retention(base, out):
    mask = read(base / "mask_summary.csv")

    def row(part, name):
        val = next(
            r
            for r in mask
            if r["criterion"] == "same_gain_equal"
            and r["part"] == part
            and r["mask"] == name
        )
        return tuple(float(val["retention_" + k]) for k in ("delta", "lo", "hi"))

    w = next(
        t
        for t in summarize(base / "wikilines.csv")
        if t["criterion"] == "controlled" and t["metric"] == "retention"
    )
    data = [
        row("new", "all"),
        row("new", "unk"),
        row("new", "exclude_markers"),
        row("previous", "exclude_markers"),
        (w["diff"], w["lo"], w["hi"]),
    ]
    labels = [
        "PTB, all targets",
        "PTB, <unk> pieces only",
        "PTB, markers excluded",
        "Earlier PTB, markers excluded",
        "WikiText-2 Raw",
    ]
    fig, ax = plt.subplots(figsize=(6.55, 1.85))
    fig.subplots_adjust(left=0.34, right=0.85, top=0.95, bottom=0.25)
    ax.axvline(0, lw=1, c=NAVY)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="x", color="#dce5ea", lw=0.6)
    ax.set_axisbelow(True)
    for j, (d, l, u) in enumerate(data):
        c = [NAVY, TEAL, ORANGE, ORANGE, GRAY][j]
        ax.errorbar(
            d,
            j,
            xerr=[[d - l], [u - d]],
            c=c,
            fmt="o",
            ms=4,
            elinewidth=1.35,
            capsize=2.5,
        )
        ax.text(
            1.025,
            j,
            f"{d:+.2f} pp",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=c,
            fontweight="bold",
        )
    ax.set_yticks(range(len(data)), labels)
    ax.set_ylim(len(data) - 0.55, -0.45)
    ax.set_xlim(min(-5, min(d[1] for d in data) - 0.5), 26)
    ax.set_xlabel("Change in retention of correct predictions (pp)")
    save(fig, out / "retention.pdf")


def comparison(base, out):
    """Contrast two references at the same final increment norm per size."""
    data = {(r["model"], r["contrast"]): r for r in read(base / "comparisons.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.87))
    fig.subplots_adjust(wspace=0.26, bottom=0.30)
    for ax, (key, title) in zip(
        axes, [("wiki_nll", "A    WikiText-2 Raw"), ("news_nll", "B    AG News")]
    ):
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.027, 0.045)
        ax.set_xticks([-0.02, 0, 0.02, 0.04], ["−0.02", "0", "+0.02", "+0.04"])
        ax.set_yticks([2, 1, 0], ["2B", "4B", "9B"])
        ax.set_ylim(-0.48, 2.48)
        ax.grid(axis="x", color="#e4ebee", linewidth=0.6)
        ax.axvline(0, color=NAVY, linewidth=0.8)
        for y, size in enumerate(["9B", "4B", "2B"]):
            for mode, off, c, shape, label in [
                ("no_to_atg", 0.14, TEAL, "o", "Product minus unpenalized"),
                ("rank_to_atg", -0.14, ORANGE, "s", "Product minus log participation"),
            ]:
                row = data[(size, mode)]
                v, lo, hi = [float(row[key + t]) for t in ("", "_lo", "_hi")]
                ax.errorbar(
                    v,
                    y + off,
                    xerr=[[v - lo], [hi - v]],
                    fmt=shape,
                    ms=4.2,
                    elinewidth=1.4,
                    capsize=2,
                    color=c,
                    label=label if y == 0 else None,
                )
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handletextpad=0.5)
    save(fig, out / "comparison.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE.parent / "paper")
    p.add_argument(
        "--results", type=Path, help="Use regenerated CSVs in experiment/results"
    )
    p.add_argument(
        "--scale",
        type=Path,
        default=HERE.parent / "scale" / "reference",
        help="Directory with larger-model comparison tables",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    sensitivity(a.results or HERE.parent / "experiment" / "reference", a.out)
    retention(a.results or HERE / "reference", a.out)
    comparison(a.scale, a.out)
