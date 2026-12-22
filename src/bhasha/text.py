"""Text normalisation shared by the models, the leakage checks and the API."""

import re
import unicodedata

_SPACES = re.compile(r"\s+")
_DEVANAGARI = 0x0900
_BLOCK = 0x80
# Bengali, Tamil, Telugu, Kannada and Malayalam blocks. All descend from the ISCII layout, so the
# same offset within a block is (almost always) the same sound.
_BRAHMIC_STARTS = (0x0980, 0x0B80, 0x0C00, 0x0C80, 0x0D00)
_TO_DEVANAGARI = {
    start + offset: _DEVANAGARI + offset for start in _BRAHMIC_STARTS for offset in range(_BLOCK)
}


def normalise(text: str) -> str:
    """NFC, lower case, single spaces."""
    return _SPACES.sub(" ", unicodedata.normalize("NFC", text).lower()).strip()


def comparison_key(text: str) -> str:
    """Normalised text without punctuation, for finding duplicates.

    Marks (category M) are kept: dropping them would delete vowel signs and merge different words.
    """
    kept = (c if unicodedata.category(c)[0] in "LMN" else " " for c in normalise(text))
    return _SPACES.sub(" ", "".join(kept)).strip()


def to_devanagari(text: str) -> str:
    """Map five Indic scripts onto Devanagari by Unicode block offset."""
    return text.translate(_TO_DEVANAGARI)
