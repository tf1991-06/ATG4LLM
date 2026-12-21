"""Exploratory out-of-domain retention, fixed unseen PTB subset. Never used to fit a model."""

import hashlib
import os
import urllib.request
from pathlib import Path

from data import enc

URL = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.test.txt"
SHA = "dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0"


def sample():
    path = Path(os.getenv("PTB_FILE", "nlp/ptb.test.txt"))
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as f:
            v = f.read()
        assert hashlib.sha256(v).hexdigest() == SHA
        path.write_bytes(v)
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == SHA
    lines = data.decode().splitlines()
    assert len(lines) == 3761
    order = sorted(
        range(len(lines)), key=lambda j: hashlib.sha256(("ATG-PTB1-" + str(j)).encode()).digest()
    )
    seq = []
    idx = []
    for j in order:
        ids = enc(lines[j].strip())
        if len(ids) < 17:
            continue
        seq.append(ids[:17])
        idx.append(j)
        if len(idx) == 256:
            break
    return idx, seq
