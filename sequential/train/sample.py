"""Use the pinned prompt reconstruction shared with the other 0.8B experiments."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

IDS = [357, 417, 351, 414]
NCLASS = {'S': 2, 'N': 4, 'Q': 4}
DIGEST = 'f5f7966d19fe36cc3d3a3508b5c7f6fca3f1c106b746921abb8bb3588c18c48d'

@lru_cache(None)
def inputs():
    data = json.loads(Path('.inputs.json').read_text())
    if hashlib.sha256(str(data).encode()).hexdigest() != DIGEST:
        raise ValueError('Unexpected prompt set')
    return data

@lru_cache(None)
def load():
    # public_inputs.py checks the actual labels against this class order.
    return {(task, split): [(ids, j % k) for j, ids in enumerate(rows)]
            for task, k in NCLASS.items() for split, rows in inputs()[task].items()}
