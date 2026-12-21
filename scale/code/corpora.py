"""Deterministic, hash-verified SST-2 training and out-of-domain prefix probes.

Requires Python 3.12, tokenizers==0.22.2, duckdb==1.4.3.
Files live under ../data relative to this module. No model imports required.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

DATA = Path(__file__).resolve().parent.parent / "data"
FILES = {
    "SST-2.zip": (
        "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip",
        "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa",
    ),
    "wiki_test.parquet": (
        "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
        "b08601e04326c79dfdd32d625aee71d232d685c3/"
        "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
    "ag_news_test.parquet": (
        "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/"
        "eb185aade064a813bc0b7f42de02595523103ca4/data/test-00000-of-00001.parquet",
        "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
    ),
    "tokenizer.json": (
        "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/"
        "2fc06364715b967f1860aea9cf38778875588b17/tokenizer.json",
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
}


def verified(name):
    """Download only missing files and reject any digest mismatch."""
    path = DATA / name
    url, digest = FILES[name]
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=150) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}")
        with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as f:
            f.write(raw)
        os.replace(f.name, path)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"File has changed: {path}")
    return path


def _rows(z, filename, count):
    lines = z.read("SST-2/" + filename).decode("utf-8").splitlines()
    if lines[0] != "sentence\tlabel" or len(lines) != count + 1:
        raise ValueError("Unexpected GLUE data format or count")
    for line in lines[1:]:
        x, y = line.rsplit("\t", 1)
        if not x.strip() or y not in ("0", "1"):
            raise ValueError("Invalid example in " + filename)
        yield x.strip(), int(y)


def _key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _rank(item):
    return sha256(("ATG-Qwen35-SST2-v1\0" + _key(item[0])).encode()).digest()


def dataset():
    """Class-balanced train (512), dev (192) and full official validation (872).

    Only GLUE train.tsv contributes to adaptation or model selection. The SST-2
    validation split has public labels, unlike the official test split. Exact
    normalized matches are removed, not all fragments of a common review.
    """
    with ZipFile(verified("SST-2.zip")) as z:
        test = list(_rows(z, "dev.tsv", 872))
        exclude = {_key(x) for x, _ in test}
        first, labels = {}, defaultdict(set)
        for x, y in _rows(z, "train.tsv", 67349):
            key = _key(x)
            if key not in exclude:
                first.setdefault(key, (x, y))
                labels[key].add(y)
    groups = [[], []]
    for key, item in first.items():
        if len(labels[key]) == 1:
            groups[item[1]].append(item)
    for group in groups:
        group.sort(key=_rank)
    train = sorted(groups[0][:256] + groups[1][:256], key=_rank)
    dev = sorted(groups[0][256:352] + groups[1][256:352], key=_rank)
    if len({_key(x) for x, _ in train + dev + test}) != 512 + 192 + 872:
        raise ValueError("Missing or duplicate normalized examples")
    return dict(train=train, dev=dev, test=test)


@lru_cache(maxsize=1)
def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(verified("tokenizer.json")))


def _read(name):
    import duckdb

    with duckdb.connect(config={"threads": 1}) as con:
        return con.read_parquet(str(verified(name))).fetchall()


def _prefix(text):
    return tokenizer().encode(text.strip(), add_special_tokens=False).ids[:17]


def wiki():
    """Unique WikiText-2 Raw test prefixes with article index as cluster ID.

    First come fresh prefixes. The last 256 reproduce the prior ATG4LLM
    WikiText sample in its original order. A target is always tokens 2 to 17.
    """
    candidates = []
    article = -1
    for j, (text,) in enumerate(_read("wiki_test.parquet")):
        text = text.strip()
        if re.match(r"^= [^=].*[^=] =$", text):
            article += 1
        if not text or text.startswith("=") or "<unk>" in text:
            continue
        tokens = _prefix(text)
        if len(tokens) != 17:
            continue
        key = sha256(("ATG-wiki-v1-" + str(j)).encode()).digest()
        candidates.append((key, tokens, article))
    seen, rows = set(), []
    for _, tokens, cluster in sorted(candidates):
        if tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        if cluster < 0:
            raise ValueError("Unidentified article")
        rows.append((tokens, cluster))
    if len(rows) <= 256:
        raise ValueError("Insufficient WikiText-2 data")
    return rows[256:] + rows[:256]


def news():
    """Unique AG News test prefixes with source row ID as cluster ID.

    Deduplicate by 17-token prefix in hash order across all labels. Use the
    same count per class and interleave 0,1,2,3. Any multiple of four from
    the start of this list is balanced. Labels are not supplied to the model.
    """
    candidates = []
    for j, (text, label) in enumerate(_read("ag_news_test.parquet")):
        tokens = _prefix(text)
        if len(tokens) != 17 or "<unk>" in text:
            continue
        key = sha256(("ATG-agnews-v1-" + str(j)).encode()).digest()
        candidates.append((key, tokens, j, label))
    groups = [[], [], [], []]
    seen = set()
    for _, tokens, j, label in sorted(candidates):
        if tuple(tokens) in seen:
            continue
        seen.add(tuple(tokens))
        groups[label].append((tokens, j))
    return [row for group in zip(*groups) for row in group]


if __name__ == "__main__":
    for split, rows in dataset().items():
        print("SST-2", split, len(rows), Counter(y for _, y in rows))
    for corpus, rows in [("WikiText-2 Raw", wiki()), ("AG News", news())]:
        print(
            corpus,
            len(rows),
            "prefixes,",
            len(set(k for _, k in rows)),
            "clusters,",
            16 * len(rows),
            "targets",
        )
