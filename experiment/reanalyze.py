"""Audit paired effects without downloads, benchmark tokens or a model.

By default read reference/. With --extract, first create the same compact
tables from a completed local run. Row order is shared across model variants.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from paired_new import compare

PAIRS = ("primary", "same_gain_equal", "230")
SUMMARY = (
    "comparison_plan",
    "controlled",
    "group_scores",
    "ptb_direct",
    "ptb_kl",
    "ptb_pairs",
    "ptb_summary",
    "retained_correct",
    "sst_pairs",
    "sst_summary",
    "train_scores",
)


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pair(folder, criterion):
    items = sorted(
        (
            r
            for r in read(folder, "comparison_plan")
            if r["seed"] == "0" and r["criterion"] == criterion
        ),
        key=lambda r: r["alpha"],
    )
    assert [r["alpha"] for r in items] == ["0", "1"]
    assert items[0]["train"] == items[1]["train"]
    if criterion == "same_gain_equal":
        assert items[0]["norm"] == items[1]["norm"]
    return items


def extract(raw, out):
    """Keep scalar scores, hit indicators and count summaries only."""
    out.mkdir(parents=True, exist_ok=True)
    for name in SUMMARY:
        write(out, name, read(raw, name))
    checks = json.loads((raw / "merged_check.json").read_text())
    write(out, "merged_check", checks)
    p = np.load(raw / "ptb_tokens.npz", allow_pickle=False)
    direct = np.load(raw / "ptb_direct.npz", allow_pickle=False)
    sst = read(raw, "sst_cases")
    base = p["pred"][0, :4096]
    target = p["correct"][:4096]
    old = base == target
    stats = []
    hits = {}
    for label in PAIRS:
        for cond in pair(out, label):
            tag = cond["model"]
            if tag in hits:
                continue
            hits[tag] = [r["hit"] for r in sst if r["model"] == tag]
            idx = p["names"].tolist().index(tag)
            direct_idx = direct["names"].tolist().index(tag)
            pred = p["pred"][idx, :4096]
            nll = p["loss"][idx, :4096].astype(float)
            kl = direct["kl"][direct_idx]
            for j in range(256):
                sl = slice(16 * j, 16 * j + 16)
                correct = pred[sl] == target[sl]
                stats.append(
                    dict(
                        model=tag,
                        eligible=old[sl].sum(),
                        kept=(old[sl] & correct).sum(),
                        correct=correct.sum(),
                        agreement=(pred[sl] == base[sl]).sum(),
                        nll=nll[sl].mean(),
                        kl=kl[sl].mean(),
                    )
                )
    write(out, "ptb_counts", stats)
    write(out, "sst_hits", [dict(zip(hits, row)) for row in zip(*hits.values(), strict=True)])


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-10), (a, b)


def one(folder, name, **keys):
    (row,) = [r for r in read(folder, name) if all(r[k] == v for k, v in keys.items())]
    return row


def check(folder):
    rows = read(folder, "ptb_counts")
    hits = read(folder, "sst_hits")
    assert len(hits) == 872
    for label in PAIRS:
        arms = pair(folder, label)
        print(f"\n{label}   matched training count {arms[0]['train']}/256")
        scores = []
        for arm in arms:
            model = arm["model"]
            records = [r for r in rows if r["model"] == model]
            assert len(records) == 256

            def values(key):
                return np.array([float(r[key]) for r in records])

            kept = values("kept")
            eligible = values("eligible")
            assert np.all((kept >= 0) & (kept <= eligible) & (eligible <= 16))
            measurements = dict(
                nll=values("nll"),
                ppl=values("nll"),
                ret=values("agreement") * 100 / 16,
                acc=values("correct") * 100 / 16,
                kl=values("kl"),
                sst=np.array([int(r[model]) * 100 for r in hits]),
                eligible=eligible,
                kept=kept,
            )
            scores.append(measurements)
            summary = one(folder, "ptb_summary", part="new", model=model)
            close(summary["ppl"], np.exp(measurements["nll"].mean()))
            close(summary["lost"], eligible.sum() - kept.sum())
            close(summary["gained"], values("correct").sum() - kept.sum())
            close(summary["ret"], measurements["ret"].mean())
            close(summary["acc"], measurements["acc"].mean())
            close(one(folder, "sst_summary", model=model)["match"], measurements["sst"].sum() / 100)
            close(one(folder, "ptb_direct", model=model)["kl"], measurements["kl"].mean())
            print(
                f"  {model} norm {float(arm['norm']):.4f}  SST {measurements['sst'].sum() // 100}/872  kept {int(kept.sum())}/{int(eligible.sum())}  PPL {float(summary['ppl']):.2f}"
            )
        a, b = scores
        for metric in ("nll", "ppl", "ret", "acc", "sst", "kl"):
            effect = compare(b[metric], a[metric], transform="ppl" if metric == "ppl" else "mean")
            if metric == "kl":
                ref = one(folder, "ptb_kl", criterion=label)
            elif metric == "sst":
                ref = one(folder, "sst_pairs", criterion=label)
            else:
                ref = one(folder, "ptb_pairs", criterion=label, part="new", metric=metric)
            for key, val in effect.items():
                close(val, ref[key])
            print(
                f"  {metric:10s} {effect['diff']:+.4f}  [{effect['lo']:+.4f}, {effect['hi']:+.4f}]"
            )
        assert np.array_equal(a["eligible"], b["eligible"])
        samples = np.random.default_rng(20261221).integers(0, 256, (5000, 256))
        counts = b["kept"] - a["kept"]
        boot = 100 * counts[samples].sum(1) / a["eligible"][samples].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        diff = 100 * counts.sum() / a["eligible"].sum()
        ref = one(folder, "retained_correct", part="new", criterion=label)
        for key, val in (("delta", diff), ("lo", lo), ("hi", hi)):
            close(val, ref[key])
        print(f"  retained   {diff:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    sweep = read(folder, "controlled")
    delta = [float(q["keep1"]) - float(q["keep0"]) for q in sweep]
    print(f"\nSame-norm sweep, {len(sweep)} paired scales")
    print(
        "  more preserved",
        sum(x > 0 for x in delta),
        "median change",
        round(float(np.median(delta)), 3),
    )
    print("  lower PPL", sum(float(q["ppl1"]) < float(q["ppl0"]) for q in sweep))
    assert all(int(r["same"]) == int(r["generated"]) for r in read(folder, "merged_check"))
    assert all(int(r["top_diff"]) == 0 for r in read(folder, "ptb_direct"))
    print("All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="Local results from reproduce.sh")
    parser.add_argument(
        "--output", type=Path, help="Write compact tables into a separate directory"
    )
    args = parser.parse_args()
    if (args.extract is None) != (args.output is None):
        parser.error("Use --extract and --output together")
    if args.extract:
        if args.extract.resolve() == args.output.resolve():
            parser.error("Output directory must differ from raw data")
        extract(args.extract, args.output)
    check(args.output or Path(__file__).parent / "reference")
