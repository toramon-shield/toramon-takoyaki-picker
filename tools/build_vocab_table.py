#!/usr/bin/env python3
"""Build the Japanese vocabulary table for one tokenizer: which token ids are NOT selectable in mode "ja".
Byte-level, so it also closes the byte-fragment route (a Hangul syllable assembled from partial UTF-8 tokens):
  A  token contains a complete Hangul / Bopomofo / other-script character, or a Han character outside JIS X 0213
     (split into "uncorrectable" and "correctable": every Chinese-only character in it has a Japanese form)
  B  token contains a UTF-8 lead byte 0xEA-0xED (U+A000-U+DFFF: Hangul syllables, Yi, ...) without its full sequence
  C  token is exactly a Chinese-only word written in JIS characters (optional; needs --zh-lexicon, a text file with
     one word per line or whitespace-separated; no such list ships with this package)
Japanese needs lead bytes E3 (kana, CJK punctuation), E4-E9 (kanji), EF (full-width forms) -> untouched.

    python tools/build_vocab_table.py --tokenizer <HF repo id or local dir> --out vocab_table_ja.json

Needs `transformers` (or only `tokenizers` when --tokenizer is a local directory / tokenizer.json file).
Output keys: hard (all of A + B, for the rewriter), block_only (A uncorrectable + B, for the decoder), correctable,
zh_lexicon, counts, example_B.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from a checkout without installing
from takoyaki_picker.charclass import OTHER_SCRIPTS, is_bopomofo, is_cp932_only, is_han, is_hangul, is_jis2004, script_of  # noqa: E402
from takoyaki_picker.core import H2J, kind  # noqa: E402


def _byte_alphabet() -> dict:
    """GPT-2 byte-level BPE alphabet: printable stand-in character -> raw byte"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


U2B = _byte_alphabet()


def load_vocab(tokenizer: str, trust_remote_code: bool = False):
    """-> (vocab {token string or bytes: id}, ids of added/special tokens, byte_level: bool)"""
    p = Path(tokenizer)
    tk_file = p if p.is_file() else p / "tokenizer.json"
    if tk_file.is_file():
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(tk_file))
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=trust_remote_code)
        tk = getattr(tok, "backend_tokenizer", None)
        if tk is None:
            # slow / custom tokenizer. tiktoken-style ones expose id -> bytes in `decoder`
            added = set(getattr(tok, "added_tokens_decoder", {}) or {})
            dec = getattr(tok, "decoder", None)
            if isinstance(dec, dict) and dec and all(isinstance(v, (bytes, str)) for v in list(dec.values())[:100]):
                return {v: k for k, v in dec.items()}, added, True
            return tok.get_vocab(), added, False
    spec = json.loads(tk.to_str())
    added = {t["id"] for t in spec.get("added_tokens", [])}
    byte_level = "ByteLevel" in json.dumps([spec.get("decoder"), spec.get("pre_tokenizer")])
    return tk.get_vocab(with_added_tokens=True), added, byte_level


def token_bytes(token, byte_level: bool):
    """raw bytes of one vocabulary entry, or None if it is not a byte-level piece (special / added token)"""
    if isinstance(token, bytes):
        return token
    if byte_level:
        if not all(ch in U2B for ch in token):
            return None
        return bytes(U2B[ch] for ch in token)
    # SentencePiece / WordPiece style vocabularies store text: every token is whole characters (no byte fragments)
    return token.replace("▁", " ").encode("utf-8", "ignore")


def has_fragment(b: bytes) -> bool:
    """an incomplete sequence: lead byte EA..ED whose continuation bytes are not all inside this token"""
    j = 0
    while j < len(b):
        x = b[j]
        n = 1 if x < 0x80 else 2 if 0xC0 <= x < 0xE0 else 3 if 0xE0 <= x < 0xF0 else 4 if x >= 0xF0 else 1
        if 0xEA <= x <= 0xED and j + n > len(b):
            return True
        j += n
    return False


def classify(b: bytes, lexicon=frozenset()):
    """'A' (uncorrectable character) | 'AC' (correctable Han only) | 'B' (byte fragment) | 'C' (zh word) | None"""
    s = b.decode("utf-8", "ignore")
    chinese_only = [c for c in s if is_han(c, compat=True) and not is_jis2004(c) and not (c not in H2J and is_cp932_only(c))]
    if any(is_hangul(c) or is_bopomofo(c) or (ord(c) > 0x2FF and script_of(c) in OTHER_SCRIPTS)
           or (c != "\ufffd" and kind(c) == "other") for c in s) \
            or any(c not in H2J for c in chinese_only):
        return "A"
    if chinese_only:
        return "AC"
    if has_fragment(b):
        return "B"
    if lexicon and s.strip() in lexicon:
        return "C"
    return None


def build(vocab: dict, added=frozenset(), byte_level: bool = True, lexicon=frozenset()) -> dict:
    ids = {"A": [], "AC": [], "B": [], "C": []}
    shown = {}
    for token, i in sorted(vocab.items(), key=lambda kv: kv[1]):
        if i in added:
            continue                      # special / added tokens: never selectable text in Hangul or Han
        b = token_bytes(token, byte_level)
        if b is None:
            continue
        k = classify(b, lexicon)
        if k:
            ids[k].append(i); shown[i] = token
    A, AC, B, C = ids["A"], ids["AC"], ids["B"], ids["C"]
    return {"hard": A + AC + B, "block_only": A + B, "correctable": AC, "zh_lexicon": C,
            "counts": {"A_uncorrectable": len(A), "A_correctable_han": len(AC), "B_byte_fragment": len(B), "C_zh_lexicon": len(C)},
            "example_B": [repr(shown[i]) for i in B[:8]]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="Hugging Face repo id, a local tokenizer directory, or a tokenizer.json file")
    ap.add_argument("--out", required=True, help="path of the JSON table to write")
    ap.add_argument("--zh-lexicon", help="optional text file of Chinese-only words written in JIS characters (category C)")
    ap.add_argument("--trust-remote-code", action="store_true", help="passed to AutoTokenizer.from_pretrained (off by default)")
    a = ap.parse_args(argv)
    lexicon = frozenset(Path(a.zh_lexicon).read_text(encoding="utf-8").split()) if a.zh_lexicon else frozenset()
    vocab, added, byte_level = load_vocab(a.tokenizer, a.trust_remote_code)
    table = build(vocab, added, byte_level, lexicon)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table), encoding="utf-8")
    print(f"{len(vocab)} tokens ({'byte-level' if byte_level else 'text'} vocabulary) -> {out}")
    print(table["counts"], table["example_B"][:6])
    return 0


if __name__ == "__main__":
    sys.exit(main())
