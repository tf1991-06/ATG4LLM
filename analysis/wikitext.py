"""Secondary corpus check. Run from experiment/, with duckdb==1.4.3 installed."""

import gc
import hashlib
import re
import urllib.request
from pathlib import Path

import duckdb
import matched as m
import torch

SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)


def data():
    path = Path("nlp/wiki_test.parquet")
    if not path.exists():
        raw = urllib.request.urlopen(URL, timeout=120).read()
        assert hashlib.sha256(raw).hexdigest() == SHA
        path.write_bytes(raw)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    docs = duckdb.read_parquet(str(path)).fetchall()
    candidates = []
    article = -1
    for j, (s,) in enumerate(docs):
        s = s.strip()
        if re.match(r"^= [^=].*[^=] =$", s):
            article += 1
        if not s or s.startswith("=") or "<unk>" in s:
            continue
        tokens = m.enc(s)[:17]
        if len(tokens) < 17:
            continue
        key = hashlib.sha256(("ATG-wiki-v1-" + str(j)).encode()).digest()
        candidates.append((key, article, tokens))
    chosen = []
    seen = set()
    clusters = []
    for _, article, tokens in sorted(candidates):
        if tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        chosen.append(tokens)
        clusters.append(article)
        if len(chosen) == 256:
            break
    assert len(chosen) == 256 and min(clusters) >= 0
    return chosen, clusters


def run():
    seq, clusters = data()
    t = torch.tensor([v[1:] for v in seq]).flatten()
    rows = []
    for src, tags in (
        ("base", ["base"]),
        ("plain", ["local", "w00_168", "w01_168", "w00_167", "w01_338"]),
    ):
        w = m.prepare(src)
        y, x = m.collect(
            w, [s[:-1] for s in seq], [(j, i) for j in range(len(seq)) for i in range(16)], 4100
        )
        for tag in tags:
            d = w[m.LAST] if tag in ("base", "local") else m.projection("plain", tag)
            h = m.hidden(w, y, x, d)
            pred, loss = m.project(w, h, t, chunk=192)
            if tag == "base":
                base = pred
            correct = pred == t
            kept = correct & (base == t)
            for j, article in enumerate(clusters):
                sl = slice(16 * j, 16 * j + 16)
                rows.append(
                    {
                        "model": tag,
                        "cluster": article,
                        "kept": int(kept[sl].sum()),
                        "correct": int(correct[sl].sum()),
                        "nll": float(loss[sl].double().mean()),
                    }
                )
            m.log(
                "WikiText",
                tag,
                len(set(clusters)),
                int(kept.sum()),
                int(correct.sum()),
                float(loss.double().mean().exp()),
            )
        del w, x, y, d
        gc.collect()
    m.savecsv(m.OUT / "wikilines.csv", rows)


if __name__ == "__main__":
    m.init()
    with torch.inference_mode():
        run()
