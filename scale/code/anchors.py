"""Synthetic control texts used only for local ridge fitting and group ranking."""

from pathlib import Path

from prepare import enc


def external():
    lines = lambda p: [
        enc(x)
        for x in Path(__file__).with_name(p).read_text(encoding="utf-8").splitlines()
    ]
    anchors = lines("anchors.txt")
    probes = lines("probes.txt")
    assert len(anchors) == 104 and len(probes) == 16
    # Machine prompts use the first 192 states in order, including sentence-final states.
    fit = [(i, j) for i, q in enumerate(anchors[:14]) for j in range(len(q))][:192]
    fit.extend(
        (i, j) for i, q in enumerate(anchors[14:], 14) for j in range(1, len(q) - 1)
    )
    held = [
        (i, j) for i, q in enumerate(probes, len(anchors)) for j in range(1, len(q) - 1)
    ]
    assert len(fit) == 988 and len(held) == 127
    return anchors + probes, fit + held
