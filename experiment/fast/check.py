"""Run 'python -m fast.check' from experiment/ after building delta.so.

Compares original and accelerated 24-layer cached inference on mixed
lengths, including very short prompts. Weights are streamed to bound RAM.
"""

import json

import torch
import torch.nn.functional as F
from safetensors import safe_open

import decode_cached
import fast
from data import enc
from engine import ROOT, E, init, readkey


class StreamingBase:
    def __getitem__(self, key):
        if isinstance(key, str):
            return self if key == E else readkey(key)
        if isinstance(key, slice):
            with safe_open(ROOT, framework="pt") as model:
                return model.get_slice(E)[key].float()
        return readkey(E, key)


@torch.inference_mode()
def compare():
    model = StreamingBase()
    seq = [
        enc(x)
        for x in ("The road is wet.", "The road is long.", "He left first.", "He left the office.")
    ] + [[111], [123, 221], enc("125+536="), enc("125+535=")]
    reference, observed = [], []
    ids = decode_cached.generate(model, seq, steps=5, observe=reference)
    fast.install()
    actual = decode_cached.generate(model, seq, steps=5, observe=observed)
    a, b = torch.stack(reference), torch.stack(observed)
    metrics = dict(
        prompts=len(seq),
        tokens=ids.numel(),
        equal=int((ids == actual).sum()),
        min_cosine=float(F.cosine_similarity(a, b, dim=-1).min()),
        max_abs=float((a - b).abs().max()),
        baseline_ids=ids.tolist(),
        accelerated_ids=actual.tolist(),
    )
    print(json.dumps(metrics, indent=2))
    assert torch.equal(ids, actual) and metrics["min_cosine"] > 0.99999


if __name__ == "__main__":
    init()
    compare()
