from functools import lru_cache
import torch
from corpora import dataset as sst, tokenizer


def enc(t):
    return tokenizer().encode(t, add_special_tokens=False).ids


def prompt(s):
    return (
        "Classify the review. Reply with 'It is positive.' or 'It is negative.'\nReview: "
        + s
        + "\nAnswer:"
    )


RESP = [enc(" It is " + s + ".<|im_end|>") for s in ("negative", "positive")]


@lru_cache(None)
def groupset():
    return {
        k: ([enc(prompt(a)) for a, b in rs], torch.tensor([b for a, b in rs]))
        for k, rs in sst().items()
    }


def ta(split="train"):
    seq, y = groupset()[split]
    return [p + RESP[j][:-1] for p, j in zip(seq, y)], torch.tensor(RESP)[y].flatten()
