"""Character n-gram language model with Witten-Bell interpolation (written by the team).

Used only during CTC beam search (`decode.beam_search`) to prefer character sequences
that look like real Uzbek. Trained on the same text corpus as the synthetic generator,
so scores on the *synthetic* validation set are optimistic (the LM has seen those
sentences). Report LM results on the real, hand-labeled test set only.

Witten-Bell estimate for history h (the last n-1 characters) and its shorter suffix h':
    P(c | h) = (C(h, c) + T(h) * P(c | h')) / (C(h) + T(h))
where C(h) is how often h was seen, C(h, c) how often c followed it, and T(h) how many
different characters followed it. The recursion ends in a uniform distribution.

Usage:
    python -m uzreader.lm --order 5 --out runs/lm/char5.pkl.gz \
        data/corpus/sentences_latin.txt data/corpus/sentences_cyrillic.txt
"""
from __future__ import annotations

import argparse
import gzip
import math
import pickle
from collections.abc import Iterable
from pathlib import Path

from .text import CHARSET, filter_charset, normalize


class CharNgramLM:
    def __init__(self, order: int = 5, charset: str = CHARSET):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.vocab = set(charset)
        # counts[k][history of length k][next char] = count
        self.counts: list[dict[str, dict[str, int]]] = [{} for _ in range(order)]
        self.stats: list[dict[str, tuple[int, int]]] = [{} for _ in range(order)]  # (C(h), T(h))
        self._cache: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------ training
    def fit(self, lines: Iterable[str]) -> "CharNgramLM":
        for line in lines:
            text = " " + filter_charset(normalize(line))
            for i, c in enumerate(text):
                for k in range(min(self.order, i + 1)):
                    hist = text[i - k:i]
                    nxt = self.counts[k].setdefault(hist, {})
                    nxt[c] = nxt.get(c, 0) + 1
        self.vocab |= {c for d in self.counts[0].values() for c in d}
        self.stats = [{h: (sum(d.values()), len(d)) for h, d in level.items()}
                      for level in self.counts]
        self._cache.clear()
        return self

    # ------------------------------------------------------------------ scoring
    def logp(self, char: str, history: str) -> float:
        """Natural-log probability of `char` following `history`."""
        hist = history[len(history) - (self.order - 1):] if self.order > 1 else ""
        key = (char, hist)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = 1.0 / len(self.vocab)
        for k in range(len(hist) + 1):
            h = hist[len(hist) - k:]
            d = self.counts[k].get(h)
            if d is None:          # a longer history containing h cannot have been seen either
                break
            total, types = self.stats[k][h]
            p = (d.get(char, 0) + types * p) / (total + types)
        lp = math.log(p)
        if len(self._cache) < 2_000_000:
            self._cache[key] = lp
        return lp

    def bits_per_char(self, lines: Iterable[str]) -> float:
        bits = n = 0
        for line in lines:
            text = filter_charset(normalize(line))
            hist = " "
            for c in text:
                bits -= self.logp(c, hist) / math.log(2)
                hist += c
                n += 1
        return bits / max(n, 1)

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb") as f:
            pickle.dump({"order": self.order, "vocab": sorted(self.vocab),
                         "counts": self.counts, "stats": self.stats}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "CharNgramLM":
        # pickle: only load LM files this project created
        with gzip.open(path, "rb") as f:
            d = pickle.load(f)
        lm = cls(d["order"], "")
        lm.vocab, lm.counts, lm.stats = set(d["vocab"]), d["counts"], d["stats"]
        return lm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", nargs="+", help="text files, one sentence per line")
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lines", type=int, default=0, help="0 = all lines of every file")
    args = ap.parse_args()

    lines: list[str] = []
    for path in args.corpus:
        rows = Path(path).read_text(encoding="utf-8").splitlines()
        lines += rows[: args.max_lines] if args.max_lines else rows
    held_out = lines[::100]                    # 1% for bits-per-char, never trained on
    train = [l for i, l in enumerate(lines) if i % 100]
    lm = CharNgramLM(args.order).fit(train)
    print(f"order {args.order}: trained on {len(train)} lines, "
          f"{sum(len(c) for c in lm.counts)} histories; "
          f"held-out {lm.bits_per_char(held_out):.3f} bits/char")
    lm.save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
