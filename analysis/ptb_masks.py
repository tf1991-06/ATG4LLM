"""Post hoc sensitivity of next-token retention to PTB preprocessing markers.

Run in the experiment directory after reproduction. The output contains
aggregate counts and estimates only. A mask removes targets from scoring,
not tokens from the model's input context. The confidence intervals describe
sampling of lines conditional on this fit. They are unadjusted for multiplicity.
"""

import argparse
import csv
import hashlib
import os
import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

PTB_SHA256 = "dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0"
TOKENIZER_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
MARKER = re.compile(r"(?<!\S)(<unk>|N)(?!\S)")


def masks(data, ptb_path, tokenizer_path):
    raw = ptb_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PTB_SHA256:
        raise ValueError("Unexpected PTB file")
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Unexpected tokenizer")
    lines = raw.decode("utf-8").splitlines()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # make_states.py strips outer whitespace before encoding, so all offsets
    # below refer to that same stripped string. Internal spaces remain intact.
    labels = np.full((len(data["rows"]), 16), "other", dtype="U5")
    gold = data["correct"].reshape(-1, 16)
    for j, line_id in enumerate(data["rows"]):
        s = lines[line_id].strip()
        tokens = tokenizer.encode(s, add_special_tokens=False)
        if not np.array_equal(tokens.ids[1:17], gold[j]):
            raise ValueError("Tokenization differs from the archived targets")
        spans = list(MARKER.finditer(s))
        # The first token is context only. A token such as a leading-space
        # opening bracket is counted if it overlaps a nonspace marker span.
        for i, (left, right) in enumerate(tokens.offsets[1:17]):
            hits = [m[0] for m in spans if left < m.end() and m.start() < right]
            if len(hits) > 1:
                raise ValueError("A target overlaps multiple markers")
            if hits:
                labels[j, i] = hits[0]
    unk, num = labels == "<unk>", labels == "N"
    return {
        "all": np.ones_like(unk),
        "unk": unk,
        "number": num,
        "markers": unk | num,
        "exclude_unk": ~unk,
        "exclude_markers": ~(unk | num),
        "lines_without_marker_targets": np.broadcast_to(
            ~(unk | num).any(axis=1, keepdims=True), labels.shape
        ),
    }


def contrast(a, b, denom, draws, scale=100.0, exponential=False):
    # Each draw samples 256 complete lines with replacement. Recompute
    # denominators because different lines contribute different token counts.
    def estimate(x, n):
        if exponential:
            return np.exp(x / n)
        return scale * x / n

    off, on = (estimate(x.sum(), denom.sum()) for x in (a, b))
    d = denom[draws].sum(1)
    # For sparse strata (especially N) some resamples have no eligible
    # tokens. Omit those undefined draws and record the valid draw count.
    keep = d > 0
    diff = estimate(b[draws].sum(1)[keep], d[keep]) - estimate(a[draws].sum(1)[keep], d[keep])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {
        "off": off,
        "on": on,
        "delta": on - off,
        "lo": lo,
        "hi": hi,
        "valid_draws": int(keep.sum()),
    }


def conditions(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for name in ("same_gain_equal", "primary", "230"):
        pair = {
            int(r["alpha"]): r["model"]
            for r in rows
            if r["seed"] == "0" and r["criterion"] == name
        }
        yield name, (pair[0], pair[1])


def results(data, regions, pairs, sweep):
    names = data["names"].tolist()
    draws = np.random.default_rng(20261221).integers(0, 256, (5000, 256))
    gold = data["correct"].reshape(512, 16)
    pred = data["pred"].reshape(len(names), 512, 16)
    loss = data["loss"].astype(np.float64).reshape(len(names), 512, 16)
    old = pred[names.index("base")] == gold
    top = sweep["top"].reshape(-1, 2, 256, 16)
    if not np.all(sweep["pairs"][:, 0].reshape(-1, 2) == [0, 1]):
        raise ValueError("Unexpected order of sweep models")
    for part, sl in [("new", slice(256)), ("previous", slice(256, 512))]:
        for condition, pair in pairs:
            i, j = (names.index(name) for name in pair)
            a, b = (pred[idx, sl] == gold[sl] for idx in (i, j))
            for label, full in regions.items():
                region = full[sl]
                eligible = region & old[sl]
                counts = region.sum(1)
                den = eligible.sum(1)
                off = (a & eligible).sum(1)
                on = (b & eligible).sum(1)
                row = {
                    "part": part,
                    "criterion": condition,
                    "mask": label,
                    "positions": int(counts.sum()),
                    "lines": int((counts > 0).sum()),
                    "eligible": int(den.sum()),
                    "retained_off": int(off.sum()),
                    "retained_on": int(on.sum()),
                    "gained": int((eligible & b & ~a).sum()),
                    "lost": int((eligible & a & ~b).sum()),
                }
                for prefix, stats in [
                    ("retention", contrast(off, on, den, draws)),
                    (
                        "accuracy",
                        contrast((a & region).sum(1), (b & region).sum(1), counts, draws),
                    ),
                    (
                        "ppl",
                        contrast(
                            (loss[i, sl] * region).sum(1),
                            (loss[j, sl] * region).sum(1),
                            counts,
                            draws,
                            exponential=True,
                        ),
                    ),
                ]:
                    row.update({prefix + "_" + key: value for key, value in stats.items()})
                # Also summarize the correlated sweep. Only the new PTB lines
                # were evaluated for all equal-scale, equal-training-score pairs.
                row.update(sweep_better="", sweep_tied="", sweep_worse="", sweep_median_pp="")
                if part == "new" and condition == "same_gain_equal":
                    keep = ((top == gold[sl]) & eligible).sum(axis=(2, 3))
                    delta = 100 * (keep[:, 1] - keep[:, 0]) / den.sum()
                    row.update(
                        sweep_better=int((delta > 0).sum()),
                        sweep_tied=int((delta == 0).sum()),
                        sweep_worse=int((delta < 0).sum()),
                        sweep_median_pp=np.median(delta),
                    )
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/mask_summary.csv"))
    parser.add_argument(
        "--ptb", type=Path, default=Path(os.getenv("PTB_FILE", "nlp/ptb.test.txt"))
    )
    parser.add_argument("--tokenizer", type=Path, default=Path("model/tokenizer.json"))
    opts = parser.parse_args()
    data = np.load("results/ptb_tokens.npz")
    sweep = np.load("results/sweep_tokens.npz")
    region = masks(data, opts.ptb, opts.tokenizer)
    pairs = list(conditions(Path("results/comparison_plan.csv")))
    rows = list(results(data, region, pairs, sweep))
    with opts.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row["criterion"] == "same_gain_equal":
            print(
                "{part:8} {mask:30} {eligible:4} {retained_off:4} {retained_on:4} "
                "{retention_delta:+.2f} [{retention_lo:+.2f}, {retention_hi:+.2f}] "
                "{accuracy_delta:+.2f} {ppl_off:.2f}/{ppl_on:.2f} "
                "{sweep_better} {sweep_tied} {sweep_worse}".format(**row)
            )


if __name__ == "__main__":
    main()
