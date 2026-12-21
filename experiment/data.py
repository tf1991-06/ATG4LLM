"""Tokenizer for plain prompts."""

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("model/tokenizer.json")


def enc(x):
    return tokenizer.encode(x, add_special_tokens=False).ids


def dec(x):
    return tokenizer.decode(x, skip_special_tokens=False)
