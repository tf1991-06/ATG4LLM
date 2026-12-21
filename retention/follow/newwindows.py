"""Fresh AG News rows and Wiki validation articles excluded from protection."""

import hashlib

import getdata as f
import protection

T = f.DIR / "extension"
CACHE = f.CACHE / "ext"
T.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)


def select():
    c = f.c
    guards = {tuple(x) for x in protection.protection()}
    seen = {tuple(x) for x, _ in c.wiki()} | guards
    for subset in f.get().values():
        seen.update(tuple(x) for x, r in subset)
    seen.update(tuple(x) for x, _ in c.news()[:2176])
    news = c.news()[2176:2688]
    assert len(news) == 512 and not seen.intersection(tuple(x) for x, r in news)
    seen.update(tuple(x) for x, r in news)
    bad = set()
    candidates = []
    article = -1
    for i, (s,) in enumerate(c._read("wiki_validation.parquet")):
        s = s.strip()
        if c.re.match(r"^= [^=].*[^=] =$", s):
            article += 1
        if article < 0 or not s or s.startswith("=") or "<unk>" in s:
            continue
        ids = f.enc(s)
        if len(ids) < 17:
            continue
        for j in range(len(ids) - 16):
            if tuple(ids[j : j + 17]) in guards:
                bad.add(article)
                break
        candidates.append(
            (hashlib.sha256(("64124-" + str(i)).encode()).digest(), ids[:17], article)
        )
    wiki = []
    for _, s, r in sorted(candidates):
        if r in bad or tuple(s) in seen:
            continue
        seen.add(tuple(s))
        wiki.append((s, r))
        if len(wiki) == 512:
            break
    assert len(bad) >= 32
    f.log(
        "extension",
        len(news),
        len(wiki),
        "articles",
        len({r for x, r in wiki}),
        "excluded",
        len(bad),
    )
    return {"news": news, "wiki": wiki}


if __name__ == "__main__":
    f.init()
    windows = select()
    with f.torch.inference_mode():
        f.run(windows, CACHE, T)
