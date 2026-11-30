import pytest

from uzreader.metrics import OCRScore, align, cer, levenshtein, wer


def test_levenshtein():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein(["a", "b"], ["a", "b"]) == 0


def test_cer_wer():
    assert cer("abc", "abc") == 0
    assert cer("abcd", "abed") == pytest.approx(0.25)
    assert wer("a b c", "a x c") == pytest.approx(1 / 3)


def test_apostrophe_variants_are_not_errors():
    assert cer("o'g'il", "oʻgʻil") == 0


def test_align_marks_substitution_and_deletion():
    assert align("abc", "axc") == [("a", "a"), ("b", "x"), ("c", "c")]
    assert align("ab", "a") == [("a", "a"), ("b", "")]


def test_corpus_level_score():
    s = OCRScore()
    s.add("salom", "salom")
    s.add("ўзбек", "узбек", track_confusions=True)
    assert s.summary()["line_acc"] == 0.5
    assert s.confusions[("ў", "у")] == 1
    assert s.cer == pytest.approx(1 / 10)
