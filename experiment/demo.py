"""One ordinary, autoregressive generation using only existing Qwen weights."""

import argparse
import os

import torch

from data import dec, enc
from decode_cached import generate
from directions import recipe
from engine import init
from fit import LAST, Weights
from shared import prepare, projection
from tasks import OUT, prompt


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--recipe",
        default="w01_168",
        help="w00_168, w01_168, w00_167, w01_338, base, or another ID in results/models.json",
    )
    p.add_argument("--text", default=None, help="A movie review in English")
    p.add_argument("--steps", type=int, default=None)
    args = p.parse_args()
    tag = args.recipe
    if tag != "base" and tag not in [
        p.name[: -len("_D.safetensors")] for p in OUT.glob("*_D.safetensors")
    ]:
        raise ValueError("Unknown recipe")
    src = "base" if tag == "base" else "plain"
    if os.getenv("LOW_RAM") == "1":
        w = Weights(recipe(tag))
    else:
        w = prepare(src)
        if tag != "base":
            w[LAST] = projection(src, tag)
    q = prompt(args.text or "a delightful film with a truly funny ending .")
    steps = args.steps or 5
    tokens = generate(w, [enc(q)], steps=steps)[0].tolist()
    print(q, end="")
    for i, t in enumerate(tokens):
        if t in (248046, 248044):
            tokens = tokens[: i + 1]
            break
    print(dec(tokens))
    print("IDs", tokens)


if __name__ == "__main__":
    os.environ.setdefault("STREAM", "1")
    init()
    with torch.inference_mode():
        run()
