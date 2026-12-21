"""Unlabeled guard contexts for forward-only fitting. Run python protection.py to verify."""

from functools import lru_cache
from hashlib import sha256
import re

import corpora

corpora.FILES.update(
    {
        "wiki_validation.parquet": (
            corpora.FILES["wiki_test.parquet"][0].replace("/test-", "/validation-"),
            "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
        ),
        "ag_news_train.parquet": (
            corpora.FILES["ag_news_test.parquet"][0].replace("/test-", "/train-"),
            "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
        ),
    }
)


def _rank(name, i):
    return sha256(f"ATG-protect-v1-{name}-{i}".encode()).digest()


def _wiki():
    name = "wiki_validation.parquet"
    article = -1
    candidates = []
    for i, (text,) in enumerate(corpora._read(name)):
        text = text.strip()
        if re.match(r"^= [^=].*[^=] =$", text):
            article += 1
        if article >= 0 and text and not text.startswith("=") and "<unk>" not in text:
            candidates.append((_rank(name, i), article, text))
    selected = {}
    for _, article, text in sorted(candidates):
        if article not in selected:
            ids = corpora._prefix(text)
            if len(ids) == 17:
                selected[article] = ids
        if len(selected) == 32:
            return list(selected.values())
    raise ValueError("Too few distinct WikiText articles")


def _news():
    name = "ag_news_train.parquet"
    rows = corpora._read(name)
    groups = [[], [], [], []]
    for i in sorted(range(len(rows)), key=lambda j: _rank(name, j)):
        text, label = rows[i]
        if len(groups[label]) < 8 and "<unk>" not in text:
            ids = corpora._prefix(text)
            if len(ids) == 17:
                groups[label].append(ids)
        if all(len(g) == 8 for g in groups):
            return [ids for group in zip(*groups) for ids in group]
    raise ValueError("Too few distinct AG News rows")


@lru_cache(maxsize=1)
def _verified():
    # Select on non-test splits alone, then fail closed if a full guard prefix
    # occurs anywhere in a stripped test row (even beyond its first 17 tokens).
    rows = tuple(tuple(ids) for ids in _wiki() + _news())
    guards = set(rows)
    if len(guards) != 64:
        raise ValueError("Duplicate guard sequence")
    first = {ids[0] for ids in guards}
    tok = corpora.tokenizer()
    for name in ("wiki_test.parquet", "ag_news_test.parquet"):
        for row in corpora._read(name):
            ids = tok.encode(row[0].strip(), add_special_tokens=False).ids
            for i in range(len(ids) - 16):
                if ids[i] in first and tuple(ids[i : i + 17]) in guards:
                    raise ValueError(f"Guard sequence occurs in {name}")
    return rows


def protection():
    """32 WikiText-2 Raw validation articles, then 8 AG News train rows per class."""
    return [list(ids) for ids in _verified()]


if __name__ == "__main__":
    rows = protection()
    print(len(rows), "distinct guards,", sum(map(len, rows)), "tokens, no test overlap")
