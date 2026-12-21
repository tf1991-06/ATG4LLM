"""GLUE / SST-2, deterministic few-shot split. Python standard library only.

The official GLUE validation split (dev.tsv) is used for *evaluation*.
There are no public gold labels in GLUE test.tsv. Both the small training
split and the small development split come only from the official train.tsv.
"""

import os
import tempfile
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://dl.fbaipublicfiles.com/glue/data/SST-2.zip"
SHA256 = "d67e16fb55739c1b32cdce9877596db1c127dc322d93c082281f64057c16deaa"
ZIP_PATH = Path(__file__).resolve().with_name("SST-2.zip")
SEED = "ATG-Qwen35-SST2-v1"


def _archive():
    if ZIP_PATH.is_file():
        raw = ZIP_PATH.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("SST-2.zip SHA-256 does not match the pinned GLUE release")
    if not ZIP_PATH.is_file():
        with tempfile.NamedTemporaryFile(dir=ZIP_PATH.parent, delete=False) as f:
            f.write(raw)
        os.replace(f.name, ZIP_PATH)
    return ZipFile(BytesIO(raw))


def _rows(z, filename, expected):
    lines = z.read("SST-2/" + filename).decode("utf-8").splitlines()
    if lines[0] != "sentence\tlabel" or len(lines) != expected + 1:
        raise ValueError("Unexpected GLUE data format or count")
    output = []
    for line in lines[1:]:
        x, y = line.rsplit("\t", 1)
        x = x.strip()
        if not x or y not in ("0", "1"):
            raise ValueError("Invalid example in " + filename)
        output.append((x, int(y)))
    return output


def _key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _rank(item):
    return sha256((SEED + "\0" + _key(item[0])).encode("utf-8")).digest()


def load():
    """Return {'train': [(str,int),...], 'dev': ..., 'test': ...}; 1=positive."""
    with _archive() as z:
        source = _rows(z, "train.tsv", 67349)
        test = _rows(z, "dev.tsv", 872)
    exclude = {_key(x) for x, _ in test}
    first, labels = {}, defaultdict(set)
    for x, y in source:
        key = _key(x)
        if key not in exclude:
            first.setdefault(key, (x, y))
            labels[key].add(y)
    # Keep one example of each normalized sentence; discard label conflicts.
    groups = [[], []]
    for key, item in first.items():
        if len(labels[key]) == 1:
            groups[item[1]].append(item)
    for group in groups:
        group.sort(key=_rank)
    train = sorted(groups[0][:128] + groups[1][:128], key=_rank)
    dev = sorted(groups[0][128:192] + groups[1][128:192], key=_rank)
    all_keys = {_key(x) for x, _ in train + dev + test}
    if len(all_keys) != 256 + 128 + 872:
        raise ValueError("Missing examples or duplicate normalized sentences")
    return dict(train=train, dev=dev, test=test)


if __name__ == "__main__":
    for name, items in load().items():
        print(name, len(items), dict(Counter(y for _, y in items)))
