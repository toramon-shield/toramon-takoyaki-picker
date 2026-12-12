#!/usr/bin/env python3
"""Build the exact character grammar (GBNF) for llama.cpp: a single rule that excludes every forbidden CHARACTER
(Hangul, Bopomofo, Han outside JIS X 0213, and scripts that never appear in Japanese text). Unlike a token ban this
is stateful: llama.cpp matches partial UTF-8 across tokens, so a forbidden character cannot be assembled from byte
fragments. The grammar does not depend on the model.

    python tools/build_grammar.py --out ja_only.gbnf
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
from takoyaki_picker.charclass import OTHER_SCRIPTS, is_bopomofo, is_cp932_only, is_han, is_hangul, is_jis2004, script_of
from takoyaki_picker.core import H2J  # noqa: E402
from takoyaki_picker.core import kind  # noqa: E402


def forbidden(cp: int) -> bool:
    ch = chr(cp)
    if is_hangul(ch) or is_bopomofo(ch):
        return True
    if is_han(ch, compat=True):
        return not is_jis2004(ch) and not (ch not in H2J and is_cp932_only(ch))
    if script_of(ch) in OTHER_SCRIPTS:
        return True
    return ch != "\ufffd" and kind(ch) is not None       # never narrower than the picker's own detector


def forbidden_ranges() -> list:
    """maximal [first, last] runs of forbidden code points in U+0080..U+2FFFF (surrogates skipped)"""
    rng, start, prev = [], None, None
    for cp in list(range(0x80, 0xD800)) + list(range(0xE000, 0x30000)):
        if start is not None and (cp != prev + 1 or not forbidden(cp)):
            rng.append((start, prev)); start = None
        if start is None and forbidden(cp):
            start = cp
        prev = cp
    if start is not None:
        rng.append((start, prev))
    return rng


def _esc(cp: int) -> str:
    return f"\\u{cp:04X}" if cp <= 0xFFFF else f"\\U{cp:08X}"


def build() -> tuple:
    rng = forbidden_ranges()
    cls = "".join(_esc(a) if a == b else f"{_esc(a)}-{_esc(b)}" for a, b in rng)
    return f"root ::= [^{cls}]*\n", rng


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="path of the GBNF file to write")
    a = ap.parse_args(argv)
    text, rng = build()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{len(rng)} ranges, {sum(b - a + 1 for a, b in rng)} forbidden code points -> {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
