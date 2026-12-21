"""Use with the ATG4LLM experiment directory as cwd and scale/code on the search path."""

import gc
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import corpora as c
from matched import (
    LAST,
    collect,
    dump,
    enc,
    hidden,
    init,
    log,
    prepare,
    project,
    readstate,
    torch,
)

from retention import SHA

DIR = Path(
    os.getenv("ATG_RETENTION_RUN", Path(__file__).resolve().parent / "run")
).resolve()
DIR.mkdir(parents=True, exist_ok=True)
CACHE = DIR / "cache"
OUT = DIR / "out"
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)


def get():
    w = c.wiki()
    # Skip all past 17-token evaluation prefixes. Wiki uses 18-34 instead.
    old = {tuple(s) for s, k in w}
    wiki = []
    article = -1
    for i, (s,) in enumerate(c._read("wiki_test.parquet")):
        s = s.strip()
        if c.re.match(r"^= [^=].*[^=] =$", s):
            article += 1
        if not s or s.startswith("=") or "<unk>" in s:
            continue
        q = enc(s)[17:34]
        if len(q) == 17 and tuple(q) not in old:
            wiki.append((q, article))
            old.add(tuple(q))
    pt = Path("nlp/ptb.test.txt")
    assert hashlib.sha256(pt.read_bytes()).hexdigest() == SHA
    docs = pt.read_text().splitlines()
    rows = set(readstate("ptb_base")["row"])
    old.update(tuple(enc(docs[i].strip())[:17]) for i in rows)
    ptb = []
    for i, s in enumerate(docs):
        if i in rows or "<unk>" in s:
            continue
        q = enc(s.strip())[:17]
        if len(q) == 17 and tuple(q) not in old:
            ptb.append((q, i))
            old.add(tuple(q))
    import numpy as np

    rng = np.random.default_rng(64123)
    rng.shuffle(wiki)
    rng.shuffle(ptb)
    dd = {"news": c.news()[1664:2176], "wiki": wiki[:512], "ptb": ptb[:512]}
    for name, x in dd.items():
        log(name, len(x), len({r for s, r in x}))
        assert len(x) == 512, (name, len(x))
    assert len({tuple(s) for x in dd.values() for s, r in x}) == 1536
    return dd


def run(dd=None, cache=CACHE, out=OUT):
    import numpy as np

    if dd is None:
        dd = get()
    for src in ["plain", "base"]:
        w = prepare(src)
        for name, ls in dd.items():
            dst = cache / (src + name + ".pt")
            if dst.exists():
                continue
            seq = [s[:-1] for s, _ in ls]
            t = torch.tensor([s[1:] for s, _ in ls]).flatten()
            y, x = collect(
                w, seq, [(i, p) for i in range(len(ls)) for p in range(16)], 4100
            )
            if src == "base":
                p, l = project(w, hidden(w, y, x, w[LAST]), t, chunk=384)
                dump(dst, {"p": p, "l": l, "t": t})
            else:
                dump(dst, {"res": y, "x": x, "t": t})
                np.savez_compressed(
                    out / (name + "_indices.npz"),
                    cluster=[r for _, r in ls],
                    hash17=[hashlib.sha256(str(s).encode()).hexdigest() for s, _ in ls],
                )
            log("done states", src, name)
            del y, x
        del w
        gc.collect()


if __name__ == "__main__":
    init()
    with torch.inference_mode():
        run()
