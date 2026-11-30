"""Uzbek alphabet, text normalization and Latin <-> Cyrillic transliteration.

Written by the team. No external libraries.

Why normalization matters: the Latin letters oʻ / gʻ and the tutuq belgisi ʼ are
printed with many look-alike characters (' ‘ ’ ` ´ ʻ ʼ). If ground truth uses one
and the model outputs another, CER is punished for something no human would call an
error. We map every variant to one canonical code point before training AND before
scoring, for every system (ours and Tesseract), so the comparison stays fair.
"""
from __future__ import annotations

import re
import unicodedata

# ---------------------------------------------------------------------------
# Canonical characters
# ---------------------------------------------------------------------------
OKINA = "ʻ"   # ʻ  used in oʻ, gʻ (Oʻ, Gʻ)
TUTUQ = "ʼ"   # ʼ  tutuq belgisi (glottal stop), e.g. maʼno, taʼlim

APOSTROPHE_VARIANTS = "'`´‘’‛ʹʻʼ′"

LATIN_LETTERS = "abdefghijklmnopqrstuvxyz" + "ABDEFGHIJKLMNOPQRSTUVXYZ" + "cw" + "CW"
CYRILLIC_LETTERS = (
    "абвгдеёжзийклмнопрстуфхцчшъьэюяўқғҳщы"
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЪЬЭЮЯЎҚҒҲЩЫ"
)
DIGITS = "0123456789"
PUNCT = " .,;:!?-—()«»\"/%№+=*&§[]…" + OKINA + TUTUQ

# The model's output alphabet. Index 0 is reserved for the CTC blank.
CHARSET = "".join(dict.fromkeys(LATIN_LETTERS + CYRILLIC_LETTERS + DIGITS + PUNCT))

_DQUOTES = str.maketrans({"“": '"', "”": '"', "„": '"', "‟": '"', "″": '"'})
_DASHES = str.maketrans({"–": "—", "―": "—", "‒": "—", "−": "-", "‐": "-", "‑": "-"})
# Latin look-alikes that sometimes sneak into Cyrillic text (and vice versa) are left
# alone on purpose: we do not know which script the author intended.


def normalize(text: str) -> str:
    """Canonical form used for labels, predictions and metrics."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_DQUOTES).translate(_DASHES)
    text = text.replace("...", "…")
    # o/g (+ any apostrophe variant) -> oʻ / gʻ ; any other apostrophe -> tutuq ʼ
    text = re.sub(f"([oOgG])[{APOSTROPHE_VARIANTS}]", lambda m: m.group(1) + OKINA, text)
    text = re.sub(f"(?<![oOgG])[{APOSTROPHE_VARIANTS}]", TUTUQ, text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def filter_charset(text: str, charset: str = CHARSET) -> str:
    allowed = set(charset)
    return "".join(c for c in text if c in allowed)


def script_of(text: str) -> str:
    """'latin', 'cyrillic' or 'mixed' by letter majority."""
    lat = sum(c in LATIN_LETTERS for c in text)
    cyr = sum(c in CYRILLIC_LETTERS for c in text)
    if lat == cyr == 0:
        return "mixed"
    if lat > 4 * cyr:
        return "latin"
    if cyr > 4 * lat:
        return "cyrillic"
    return "mixed"


# ---------------------------------------------------------------------------
# Latin -> Cyrillic (used to create Cyrillic synthetic text from Latin corpora)
# ---------------------------------------------------------------------------
_L2C_MULTI = [
    ("o" + OKINA, "ў"), ("g" + OKINA, "ғ"), ("sh", "ш"), ("ch", "ч"),
    ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е"),
]
_L2C_SINGLE = {
    "a": "а", "b": "б", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "ҳ", "i": "и",
    "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ",
    "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "x": "х", "y": "й", "z": "з",
    "c": "ц", "w": "в", TUTUQ: "ъ",
}


def _match_case(src: str, dst: str) -> str:
    if src.isupper():
        return dst.upper() if len(src) > 1 or len(dst) == 1 else dst[0].upper() + dst[1:]
    if src[0].isupper():
        return dst[0].upper() + dst[1:]
    return dst


def latin_to_cyrillic(text: str) -> str:
    text = normalize(text)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        low = text[i:i + 2].lower()
        prev_is_letter = i > 0 and text[i - 1].isalpha()
        # word-initial "e" is "э" in Cyrillic Uzbek (ekin -> экин), otherwise "е"
        if text[i] in "eE" and not prev_is_letter:
            out.append("Э" if text[i] == "E" else "э")
            i += 1
            continue
        for lat, cyr in _L2C_MULTI:
            if low == lat:
                src = text[i:i + 2]
                # "ye" -> "е" only word-initially or after a vowel; else keep "йе"
                out.append(_match_case(src, cyr))
                i += 2
                break
        else:
            ch = text[i]
            cyr = _L2C_SINGLE.get(ch.lower())
            if cyr is None:
                out.append(ch)
            else:
                out.append(cyr.upper() if ch.isupper() else cyr)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# Cyrillic -> Latin (used in the app: "show me this Cyrillic page in Latin")
# ---------------------------------------------------------------------------
_C2L = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": TUTUQ, "ь": "", "ы": "i", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o" + OKINA, "қ": "q", "ғ": "g" + OKINA, "ҳ": "h",
}
_VOWELS_C = set("аеёиоуэюяўАЕЁИОУЭЮЯЎ")


def cyrillic_to_latin(text: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(text):
        low = ch.lower()
        if low not in _C2L:
            out.append(ch)
            continue
        lat = _C2L[low]
        # "е" at word start or after a vowel is "ye" (ер -> yer, миллиее...)
        if low == "е" and (i == 0 or not text[i - 1].isalpha() or text[i - 1] in _VOWELS_C):
            lat = "ye"
        if ch.isupper() and lat:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            lat = lat.upper() if (nxt.isupper() and len(lat) > 1) else lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)
