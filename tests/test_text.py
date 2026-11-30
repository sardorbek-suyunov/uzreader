from uzreader.text import (CHARSET, OKINA, TUTUQ, cyrillic_to_latin, filter_charset,
                           latin_to_cyrillic, normalize, script_of)


def test_okina_variants_become_canonical():
    for apo in ["'", "‘", "’", "`", "ʻ", "ʼ"]:
        assert normalize(f"o{apo}g{apo}il") == f"o{OKINA}g{OKINA}il"


def test_other_apostrophes_become_tutuq():
    assert normalize("ma'no") == f"ma{TUTUQ}no"
    assert normalize("ta’lim") == f"ta{TUTUQ}lim"


def test_quotes_dashes_spaces():
    assert normalize("“salom”  –   dunyo...") == '"salom" — dunyo…'


def test_latin_to_cyrillic():
    assert latin_to_cyrillic("shahar") == "шаҳар"
    assert latin_to_cyrillic("o'zbek") == "ўзбек"
    assert latin_to_cyrillic("ekin") == "экин"
    assert latin_to_cyrillic("Toshkent") == "Тошкент"


def test_cyrillic_to_latin():
    assert cyrillic_to_latin("шаҳар") == "shahar"
    assert cyrillic_to_latin("ўзбек") == f"o{OKINA}zbek"
    assert cyrillic_to_latin("ер") == "yer"
    assert cyrillic_to_latin("Тошкент") == "Toshkent"


def test_charset_has_no_duplicates_and_filter():
    assert len(CHARSET) == len(set(CHARSET))
    assert filter_charset("abc☺") == "abc"


def test_script_of():
    assert script_of("salom dunyo") == "latin"
    assert script_of("салом дунё") == "cyrillic"
    assert script_of("123") == "mixed"
