import pytest

from bhasha.text import comparison_key, normalise, to_devanagari


@pytest.mark.parametrize(
    "word", ["কমল", "கமல", "కమల", "ಕಮಲ", "കമല"], ids=["bn", "ta", "te", "kn", "ml"]
)
def test_every_script_folds_to_the_same_devanagari_word(word: str) -> None:
    assert to_devanagari(word) == "कमल"


def test_folding_leaves_devanagari_and_latin_alone() -> None:
    assert to_devanagari("कमल wifi 7") == "कमल wifi 7"


def test_normalise_composes_and_collapses_spaces() -> None:
    assert normalise("  Cafe\u0301\n NOW ") == "café now"


def test_comparison_key_drops_punctuation_but_keeps_vowel_signs() -> None:
    assert comparison_key("गाना, बजाओ!") == "गाना बजाओ"
    assert comparison_key("की") != comparison_key("का")
