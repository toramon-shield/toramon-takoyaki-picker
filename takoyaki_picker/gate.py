#!/usr/bin/env python3
"""Language gate: decide the OUTPUT-language mode of a conversation from its input.

mode "ja"   : a Japanese answer is expected -> restrictions and repairs apply
mode "free" : the user asks for, or writes in, Chinese/Korean -> nothing is restricted
Rule-based on purpose: deterministic, auditable, no GPU."""
import re
from . import core

ZHKO_NAME = r"(中国語|中文|簡体字|繁体字|簡體|繁體|北京語|広東語|台湾華語|韓国語|朝鮮語|ハングル|한국어|조선어|中文|汉语|漢語|Chinese|Korean|Mandarin|Cantonese|ピンイン|拼音)"
_VERB = r"(翻訳|訳|で(答|書|返|説明|教|言|話)|に(して|直|変換)|併記|対訳|表記|原文|原語|綴|スペル|書き方|何と(言|い)|どう(言|書)|あいさつ|挨拶|読み方|発音|単語|フレーズ|例文)"
ASK = re.compile(
    ZHKO_NAME + r".{0,40}" + _VERB
    + r"|(翻訳|訳|併記|対訳|原文|原語).{0,40}" + ZHKO_NAME
    + r"|(translate|answer|write|reply|respond).{0,40}(Chinese|Korean|Mandarin)|用中文|请用|請用|한국어로|중국어로",
    re.I | re.S)


TO_JA = re.compile(r"(日本語|和文|邦文)(に|へ)(翻訳|訳|直|変換|して)|日本語で(答|書|返|説明|要約|まとめ|教)|和訳|일본어로|翻译成日语|译成日文|into Japanese|in Japanese", re.I)


def foreign_share(text):
    t = core._EXEMPT.sub(" ", text)
    n = sum(1 for c in t if not c.isspace())
    f = sum(1 for c in t if core.kind(c) in ("hangul", "han"))
    return f / max(1, n), f


def mode(messages):
    """messages: OpenAI-style list. Looks at the system prompt and every user turn (a request stays in force)."""
    txt = "\n".join(m.get("content") or "" for m in messages if m["role"] in ("system", "user"))
    last = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")
    to_ja = TO_JA.search(last)
    if ASK.search(txt) and not to_ja:
        return "free", "explicit zh/ko request"
    if to_ja:
        return "ja", "explicit request for Japanese output"      # e.g. Korean source text + 日本語に翻訳して 
    sh, n = foreign_share(last)
    kana_last = sum(1 for c in last if ("\u3040" <= c <= "\u30ff"))
    if n >= 4 and sh >= 0.15 and kana_last < 4:
        return "free", f"user writes zh/ko ({n} chars), no Japanese instruction"
    kana = sum(1 for c in last if ("\u3040" <= c <= "\u30ff"))
    if kana == 0 and sum(1 for c in last if ("\u4e00" <= c <= "\u9fff")) >= 6:
        return "free", "Han-only input (likely Chinese)"
    return "ja", "default"


