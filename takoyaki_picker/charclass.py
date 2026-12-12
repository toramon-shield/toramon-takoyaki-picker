"""Character classes shared by the picker (core) and the table / grammar builders (tools/). Standard library only."""
from __future__ import annotations
import unicodedata

# scripts that never belong in Japanese text (Hangul, Bopomofo and Han are handled separately)
OTHER_SCRIPTS = frozenset({"Cyrillic", "Arabic", "Hebrew", "Thai", "Devanagari", "Armenian", "Georgian", "Bengali",
                           "Tamil", "Lao", "Khmer", "Myanmar", "Ethiopic"})
_NAME_TO_SCRIPT = {s.upper(): s for s in OTHER_SCRIPTS | {"Latin", "Greek", "Hiragana", "Katakana"}}
_NAME_TO_SCRIPT["CJK"] = "Han"


def is_han(ch: str, compat: bool = False) -> bool:
    """CJK unified ideographs (URO, Extension A, planes 2-3). compat=True also counts the compatibility ideographs
    (U+F900-FAFF) and the radical blocks (U+2E80-2FDF)."""
    o = ord(ch)
    if 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0x20000 <= o <= 0x2FFFF:
        return True
    return compat and (0xF900 <= o <= 0xFAFF or 0x2E80 <= o <= 0x2FDF)


def is_jis2004(ch: str) -> bool:
    """True if the character exists in JIS X 0213:2004 (i.e. it can be written in Japanese text)."""
    try:
        ch.encode("euc_jis_2004")
        return True
    except UnicodeEncodeError:
        return False


def is_cp932_only(ch: str) -> bool:
    """True for kanji outside JIS X 0213 that CP932 still has (NEC/IBM extension kanji used in Japanese names,
    such as U+9AD9 and U+FA11)."""
    if is_jis2004(ch):
        return False
    try:
        ch.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def is_hangul(ch: str) -> bool:
    o = ord(ch)
    return (0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F
            or 0xD7B0 <= o <= 0xD7FF)


def is_bopomofo(ch: str) -> bool:
    o = ord(ch)
    return 0x3100 <= o <= 0x312F or 0x31A0 <= o <= 0x31BF


def script_of(ch: str) -> str:
    """Script of a character, from its Unicode name: 'Hangul', 'Han', 'Hiragana', 'Katakana', 'Latin', 'Greek', one of
    OTHER_SCRIPTS, or 'Other'. An approximation of the Unicode Script property that needs no third-party module: a
    character whose name mentions a script (ARABIC COMMA, ARABIC-INDIC DIGIT ONE) is counted as that script."""
    if is_hangul(ch):
        return "Hangul"
    name = unicodedata.name(ch, "")
    for word in name.replace("-", " ").split(" "):
        s = _NAME_TO_SCRIPT.get(word)
        if s:
            return s
    return "Other"
