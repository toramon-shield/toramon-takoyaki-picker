"""tools/build_grammar.py and tools/build_vocab_table.py (no tokenizer download: synthetic vocabularies only)"""
import importlib.util
import json
import re
from pathlib import Path

import pytest

from takoyaki_picker import charclass, core

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def grammar():
    return _load("build_grammar")


@pytest.fixture(scope="module")
def vocab_table():
    return _load("build_vocab_table")


def test_charclass():
    assert charclass.is_han("経") and charclass.is_han("经") and not charclass.is_han("あ")
    assert not charclass.is_han("豈") and charclass.is_han("豈", compat=True)
    assert charclass.is_jis2004("経") and not charclass.is_jis2004("经")
    assert charclass.is_hangul("한") and charclass.is_hangul("ㅎ") and not charclass.is_hangul("漢")
    assert charclass.is_bopomofo("ㄅ") and not charclass.is_bopomofo("ア")
    assert [charclass.script_of(c) for c in "한дกa漢あア"] == ["Hangul", "Cyrillic", "Thai", "Latin", "Han", "Hiragana", "Katakana"]
    assert charclass.script_of("。") == "Other"


def test_grammar_agrees_with_detector(grammar):
    for ch in "한ㄅ经дกע":
        assert grammar.forbidden(ord(ch)), ch
    for ch in "経あアｱ、。「」ー々〆éαβ→①㈱":
        assert not grammar.forbidden(ord(ch)), ch
    # every character the picker flags is excluded by the grammar (U+FFFD is left to the decoder)
    for cp in list(range(0x80, 0xD800)) + list(range(0xE000, 0x30000)):
        if core.kind(chr(cp)) and chr(cp) != "�":
            assert grammar.forbidden(cp), hex(cp)


def test_grammar_file(grammar, tmp_path):
    out = tmp_path / "sub" / "ja_only.gbnf"
    assert grammar.main(["--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert re.fullmatch(r"root ::= \[\^(?:\\u[0-9A-F]{4}|\\U[0-9A-F]{8}|-)+\]\*\n", text)
    assert "\\uAC00-\\uD7FF" in text                      # Hangul syllables .. jamo extended-B
    rng = grammar.forbidden_ranges()
    assert all(a <= b for a, b in rng) and all(x[1] + 1 < y[0] for x, y in zip(rng, rng[1:]))


def _bl(vt, s: bytes) -> str:
    """bytes -> GPT-2 byte-level token string"""
    b2u = {b: u for u, b in vt.U2B.items()}
    return "".join(b2u[x] for x in s)


def test_byte_alphabet(vocab_table):
    assert len(vocab_table.U2B) == 256 and sorted(vocab_table.U2B.values()) == list(range(256))
    assert vocab_table.U2B["Ġ"] == 0x20 and vocab_table.U2B["a"] == ord("a")
    assert vocab_table.token_bytes(_bl(vocab_table, " 日本".encode()), True) == " 日本".encode()
    assert vocab_table.token_bytes("<|日本|>", True) is None
    assert vocab_table.token_bytes("▁日本", False) == " 日本".encode()


def test_vocab_table_categories(vocab_table):
    enc = lambda s: _bl(vocab_table, s if isinstance(s, bytes) else s.encode())  # noqa: E731
    vocab = {enc(" 日本語"): 0, enc("한국"): 1, enc("经济"): 2, enc("经㐀"): 3, enc("привет"): 4,
             enc("한".encode()[:2]): 5, enc(b"\xec"): 6, enc("あ".encode()[:2]): 7, enc("漢".encode()[:1]): 8,
             enc("文件"): 9, enc(" hello"): 10, enc("ㄅ"): 11, "<|한|>": 12}
    t = vocab_table.build(vocab, added={12}, byte_level=True)
    assert t["correctable"] == [2]
    assert t["block_only"] == [1, 3, 4, 11, 5, 6]         # A (uncorrectable) + B (fragments)
    assert t["hard"] == [1, 3, 4, 11, 2, 5, 6]
    assert t["zh_lexicon"] == [] and t["counts"]["B_byte_fragment"] == 2
    t = vocab_table.build(vocab, added={12}, byte_level=True, lexicon=frozenset({"文件"}))
    assert t["zh_lexicon"] == [9] and 9 not in t["hard"]


def test_vocab_table_cli_with_local_tokenizer(vocab_table, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import decoders, models, pre_tokenizers
    enc = lambda s: _bl(vocab_table, s.encode())  # noqa: E731
    vocab = {enc("日本"): 0, enc("한"): 1, enc("经"): 2, _bl(vocab_table, b"\xed"): 3, enc("a"): 4}
    tk = tokenizers.Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens(["<|endoftext|>"])
    tk.save(str(tmp_path / "tokenizer.json"))
    out = tmp_path / "vt.json"
    assert vocab_table.main(["--tokenizer", str(tmp_path), "--out", str(out)]) == 0
    t = json.loads(out.read_text(encoding="utf-8"))
    assert t["block_only"] == [1, 3] and t["correctable"] == [2] and t["hard"] == [1, 2, 3]
