"""CTC decoding: prefix beam search with optional character language model fusion.

Written by the team (NumPy only, no decoding library).

Greedy decoding (`CTCCodec.decode_greedy`) takes the single most likely label per time
step. Prefix beam search instead keeps the `beam` most likely *output strings*, adding up
the probability of every alignment (path) that collapses to the same string. With a
character LM, each new character also gets  alpha * log P_lm(char | text so far) + beta,
so spellings that look like real Uzbek are preferred when the image is ambiguous.
"""
from __future__ import annotations

import math
from typing import Protocol

import numpy as np

NEG_INF = -math.inf


class CharLM(Protocol):
    def logp(self, char: str, history: str) -> float: ...


def _lse(a: float, b: float) -> float:
    """log(exp(a) + exp(b)) without overflow."""
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def greedy_decode(logp: np.ndarray, charset: str) -> str:
    """Best path for one line. logp: (T, C) log-probabilities, index 0 = blank."""
    out, prev = [], 0
    for k in logp.argmax(-1):
        k = int(k)
        if k != prev and k != 0:
            out.append(charset[k - 1])
        prev = k
    return "".join(out)


def beam_search(logp: np.ndarray, charset: str, beam: int = 10, lm: CharLM | None = None,
                alpha: float = 0.5, beta: float = 0.0, prune: float = 1e-3) -> str:
    """CTC prefix beam search for one line.

    logp  : (T, C) log-probabilities (log_softmax output), index 0 = blank,
            index k >= 1 = charset[k - 1].
    beam  : number of prefixes kept after every time step.
    lm    : optional character LM with .logp(char, history).
    alpha : LM weight; beta: bonus per emitted character (offsets the LM's
            preference for short outputs).
    prune : labels with probability below this at a time step are skipped (speed).

    For every prefix we track two acoustic scores: the log-probability of all paths
    that end in a blank (pb) and of all paths that end in the prefix's last character
    (pnb). The split is needed because "a" + "a" collapses to "a", while
    "a" + blank + "a" gives "aa".
    """
    log_prune = math.log(prune)
    beams: dict[str, tuple[float, float, float]] = {"": (0.0, NEG_INF, 0.0)}  # pb, pnb, lm

    for row in logp:
        cand = np.flatnonzero(row >= log_prune)
        if cand.size == 0:
            cand = np.array([int(row.argmax())])
        nxt: dict[str, list[float]] = {}

        for prefix, (pb, pnb, lms) in beams.items():
            ptot = _lse(pb, pnb)
            for k in cand:
                k = int(k)
                p = float(row[k])
                if k == 0:                                    # blank: prefix unchanged
                    e = nxt.setdefault(prefix, [NEG_INF, NEG_INF, lms])
                    e[0] = _lse(e[0], ptot + p)
                    continue
                ch = charset[k - 1]
                if prefix and prefix[-1] == ch:
                    # repeating the last char without a blank in between collapses
                    e = nxt.setdefault(prefix, [NEG_INF, NEG_INF, lms])
                    e[1] = _lse(e[1], pnb + p)
                    src = pb + p                              # only blank-ending paths add a new char
                else:
                    src = ptot + p
                if src == NEG_INF:
                    continue
                new = prefix + ch
                e = nxt.get(new)
                if e is None:
                    # lines start at a word boundary, matching the LM's " " + sentence training
                    bonus = alpha * lm.logp(ch, " " + prefix) + beta if lm is not None else 0.0
                    e = nxt[new] = [NEG_INF, NEG_INF, lms + bonus]
                e[1] = _lse(e[1], src)

        ranked = sorted(nxt.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2],
                        reverse=True)[:beam]
        beams = {pfx: (v[0], v[1], v[2]) for pfx, v in ranked}

    return max(beams.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2])[0]
