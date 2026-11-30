import math

import numpy as np
import pytest

from uzreader.decode import beam_search, greedy_decode
from uzreader.lm import CharNgramLM

CS = "ab"   # index 1 = a, 2 = b, 0 = blank


def logp(rows):
    return np.log(np.asarray(rows, dtype=np.float64))


def test_greedy_merges_repeats_and_drops_blanks():
    # a a blank a b  ->  "aab"
    lp = logp([[.1, .8, .1], [.1, .8, .1], [.8, .1, .1], [.1, .8, .1], [.1, .1, .8]])
    assert greedy_decode(lp, CS) == "aab"


def test_beam_matches_greedy_on_confident_input():
    lp = logp([[.05, .9, .05], [.9, .05, .05], [.05, .05, .9]])
    assert beam_search(lp, CS, beam=5) == greedy_decode(lp, CS) == "ab"


def test_beam_beats_greedy_by_summing_paths():
    # greedy: blank, blank -> "" (p=.36); but P("a") = .16 + .24 + .24 = .64
    lp = logp([[.6, .4, 1e-9], [.6, .4, 1e-9]])
    assert greedy_decode(lp, CS) == ""
    assert beam_search(lp, CS, beam=5) == "a"


def test_beam_keeps_double_letters_split_by_blank():
    lp = logp([[.01, .98, .01], [.98, .01, .01], [.01, .98, .01]])
    assert beam_search(lp, CS, beam=5) == "aa"


def test_lm_is_a_distribution_and_prefers_seen_text():
    lm = CharNgramLM(order=3, charset="abc ").fit(["abc abc abc", "cab"])
    for hist in ["", " a", "ab", "zz"]:
        total = sum(math.exp(lm.logp(c, hist)) for c in lm.vocab)
        assert total == pytest.approx(1.0)
    assert lm.logp("c", " ab") > lm.logp("a", " ab")


def test_lm_save_load_roundtrip(tmp_path):
    lm = CharNgramLM(order=2, charset="ab ").fit(["ab ab"])
    path = tmp_path / "lm.pkl.gz"
    lm.save(path)
    lm2 = CharNgramLM.load(path)
    assert lm2.logp("b", "a") == pytest.approx(lm.logp("b", "a"))


def test_lm_fusion_changes_ambiguous_decision():
    # acoustics slightly prefer "ab" over "aa"; an LM that has only seen "aa" flips it
    lp = logp([[.02, .96, .02], [.9, .05, .05], [.02, .47, .51]])
    assert beam_search(lp, CS, beam=5) == "ab"
    lm = CharNgramLM(order=2, charset=CS + " ").fit(["aa aa aa aa"])
    assert beam_search(lp, CS, beam=5, lm=lm, alpha=1.0) == "aa"
