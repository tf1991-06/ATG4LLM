"""Render the unchanged-answer audit from the published summary table."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ROWS = [
    ("logit_shift", "Centered logit change"),
    ("js", "Output JS divergence"),
    ("centered_shift", "Hidden displacement"),
    ("centroid_shift", "Centroid cosine shift"),
    ("half_perimeter", "Anchored half-perimeter"),
    ("batch_combo", "Shift + rival margin"),
]


def render():
    with (ROOT / "reference" / "output_risk.csv").open(newline="") as f:
        data = {r["method"]: r for r in csv.DictReader(f) if r["metric"] == "same_choice"}
    style = {"pdf.fonttype": 42, "font.size": 8.6, "font.family": "DejaVu Sans"}
    with plt.rc_context(style):
        navy, teal, grey = "#182F47", "#006C65", "#567082"
        fig = plt.figure(figsize=(6.55, 1.95))
        ax = fig.add_axes([.286, .138, .421, .742])
        ax.set_xlim(.39, .86)
        ax.set_ylim(-.5, len(ROWS) - .5)
        ax.set_xticks([.4, .5, .6, .7, .8])
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=grey, length=0, pad=3, labelsize=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#DEE6EA", linewidth=.6)
        ax.axvline(.5, ls="--", lw=.9, color="#61788A")
        for x, text in [(.004, "Score"), (.286, "AUROC"), (.725, "AUROC [97.5% interval]")]:
            fig.text(x, .93, text, fontsize=8.4, weight="bold", color=navy)
        for y, (key, label) in enumerate(reversed(ROWS)):
            r = data[key]
            m, lo, hi = (float(r[k]) for k in ("mean", "lo", "hi"))
            main = key == "half_perimeter"
            color = teal if main else navy
            weight = "bold" if main else "normal"
            level = .138 + .742 * (y + .5) / len(ROWS)
            fig.text(.004, level, label, va="center", color=color, weight=weight)
            ax.errorbar(m, y, xerr=[[m-lo], [hi-m]], color=color, capsize=2.7,
                        fmt="D" if main else "o", ms=4.7, lw=1.35, capthick=1)
            fig.text(.725, level, f"{m:.3f}  [{lo:.3f}, {hi:.3f}]", va="center",
                     color=color, weight=weight)
        path = ROOT.parent / "paper" / "detection.pdf"
        fig.savefig(path, metadata={"CreationDate": None, "ModDate": None,
                                    "Title": "Probe failures with unchanged legal predictions",
                                    "Author": "Takuya Fukatsu"})
        fig.savefig(ROOT / "detection.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    render()
