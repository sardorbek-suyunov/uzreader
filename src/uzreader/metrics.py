"""CER / WER implemented from scratch (Levenshtein distance by dynamic programming).

Both reference and hypothesis are passed through `text.normalize` first, so every
system (ours and Tesseract) is scored identically.
"""
from __future__ import annotations

from collections import Counter
from typing import Sequence

from .text import normalize


def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance with unit costs, O(len(a)*len(b)) time, O(len(b)) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1,            # deletion
                         cur[j - 1] + 1,         # insertion
                         prev[j - 1] + (ca != cb))  # substitution
        prev = cur
    return prev[-1]


def align(ref: str, hyp: str) -> list[tuple[str, str]]:
    """Character alignment (ref_char, hyp_char); '' marks insertion/deletion.

    Used for error analysis: which letters get confused with which (ў->у, қ->к ...).
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs: list[tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            pairs.append((ref[i - 1], "")); i -= 1
        else:
            pairs.append(("", hyp[j - 1])); j -= 1
    return pairs[::-1]


class OCRScore:
    """Accumulates corpus-level CER and WER (total edits / total reference length)."""

    def __init__(self) -> None:
        self.char_err = self.char_tot = 0
        self.word_err = self.word_tot = 0
        self.lines = self.exact = 0
        self.confusions: Counter[tuple[str, str]] = Counter()

    def add(self, ref: str, hyp: str, track_confusions: bool = False) -> None:
        ref, hyp = normalize(ref), normalize(hyp)
        self.char_err += levenshtein(ref, hyp)
        self.char_tot += max(len(ref), 1)
        rw, hw = ref.split(), hyp.split()
        self.word_err += levenshtein(rw, hw)
        self.word_tot += max(len(rw), 1)
        self.lines += 1
        self.exact += ref == hyp
        if track_confusions and ref != hyp:
            for r, h in align(ref, hyp):
                if r != h:
                    self.confusions[(r, h)] += 1

    @property
    def cer(self) -> float:
        return self.char_err / max(self.char_tot, 1)

    @property
    def wer(self) -> float:
        return self.word_err / max(self.word_tot, 1)

    def summary(self) -> dict:
        return {"CER": round(self.cer, 4), "WER": round(self.wer, 4),
                "line_acc": round(self.exact / max(self.lines, 1), 4), "lines": self.lines}


def cer(ref: str, hyp: str) -> float:
    s = OCRScore(); s.add(ref, hyp); return s.cer


def wer(ref: str, hyp: str) -> float:
    s = OCRScore(); s.add(ref, hyp); return s.wer
