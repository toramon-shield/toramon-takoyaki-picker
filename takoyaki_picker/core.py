#!/usr/bin/env python3
"""Toramon Takoyaki Picker — core (detect -> clause -> repair tiers -> verify). Model-agnostic post-processor.

Tier 0  detect   : characters that do not belong in Japanese text (Hangul, Bopomofo, Han outside JIS X 0213, other
                   scripts), outside code blocks / inline code / URLs. Deterministic, 100% recall for these classes.
Tier 1  table    : Chinese-only character with a Japanese form -> that form (经 -> 経).  No model.
Tier 1b gloss    : a parenthesised gloss that is purely foreign script, e.g. 韓屋（한옥） -> 韓屋.  No model.
Tier 2  rewrite  : the clause containing what is left is rewritten by a model (callback), given its neighbours.
Verify           : the repaired clause must contain no forbidden character and stay within a length band;
                   otherwise the next tier (or the 'drop span' last resort) is used.
"""
from __future__ import annotations
import json, re, unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .charclass import is_bopomofo, is_cp932_only as _cp932, is_hangul, is_han as _is_han, is_jis2004 as _jis

_D = Path(__file__).resolve().parent
H2J: dict = json.loads((_D / "data" / "han_to_ja.json").read_text(encoding="utf-8"))

_EXEMPT = re.compile(r"```.*?```|`[^`\n]+`|https?://\S+", re.S)
_OTHER = re.compile(r"[\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF"
                    r"\u0E00-\u0E7F\u0E80-\u0EFF\u1000-\u109F\u10A0-\u10FF\u1200-\u137F\u1780-\u17FF]")
_CLAUSE_END = "。！？!?\n"
_CLAUSE_SOFT = "、，,；;：:"


def kind(ch: str) -> str | None:
    """None | 'han' (Chinese-only character) | 'hangul' | 'other'"""
    o = ord(ch)
    if o < 0x300:
        return None
    if is_hangul(ch):
        return "hangul"
    if is_bopomofo(ch):
        return "other"
    if _is_han(ch):
        if _jis(ch) or (ch not in H2J and _cp932(ch)):   # name kanji such as U+9AD9 are Japanese
            return None
        return "han"
    if ch == "\ufffd" or _OTHER.match(ch):
        return "other"
    return None


@dataclass
class Span:
    start: int
    end: int
    text: str
    kinds: set = field(default_factory=set)


_MENTION = re.compile(r"[「『“\"]([^「」『』“”\"\n]{1,40})[」』”\"]")


def _mention_spans(text: str):
    """quoted text that is purely foreign script = the foreign word is being talked ABOUT (「한」→ ㅂ + ㅏ,
    「피서객」は「避暑客」): leave as is. Isolated Hangul jamo letters are always mentions."""
    for m in _MENTION.finditer(text):
        inner = [c for c in m.group(1) if not c.isspace() and unicodedata.category(c)[0] in "LN"]
        if inner and all(kind(c) for c in inner):
            yield m.start(1), m.end(1)
    for i, c in enumerate(text):
        if 0x3131 <= ord(c) <= 0x318E:
            yield i, i + 1


def detect(text: str, keep_mentions: bool = True) -> list[Span]:
    """maximal runs of forbidden characters (a run may contain spaces between forbidden characters)"""
    mask = [True] * len(text)
    for m in _EXEMPT.finditer(text):
        for i in range(m.start(), m.end()):
            mask[i] = False
    if keep_mentions:
        for a, b in _mention_spans(text):
            for i in range(a, b):
                mask[i] = False
    spans, i, n = [], 0, len(text)
    while i < n:
        k = kind(text[i]) if mask[i] else None
        if not k:
            i += 1; continue
        j, ks, last = i, set(), i
        while j < n and mask[j] and (kind(text[j]) or (text[j] == " " and j + 1 < n and kind(text[j + 1]))):
            if kind(text[j]):
                ks.add(kind(text[j])); last = j
            j += 1
        spans.append(Span(i, last + 1, text[i:last + 1], ks)); i = last + 1
    return spans


def clause_bounds(text: str, s: int, e: int, soft: bool = True) -> tuple[int, int]:
    """widen [s, e) to the surrounding clause: back to after the previous delimiter, forward through the next one"""
    stops = _CLAUSE_END + (_CLAUSE_SOFT if soft else "")
    a = s
    while a > 0 and text[a - 1] not in stops:
        a -= 1
    b = e
    while b < len(text) and text[b] not in stops:
        b += 1
    return a, min(len(text), b)


_GLOSS = re.compile(r"[（(]([^（）()]{1,40})[）)]")


try:                                    # optional: phrase-aware conversion (范围 -> 範囲; per character it would be 范囲)
    import opencc as _opencc
    _S2T, _T2JP = _opencc.OpenCC("s2t"), _opencc.OpenCC("t2jp")
except Exception:  # noqa: BLE001
    _S2T = _T2JP = None


def fix_han_run(run: str) -> str:
    """a maximal run of Han characters that contains at least one Chinese-only character -> Japanese forms.
    Whole-run conversion with OpenCC phrase tables when available and safe (same length, all JIS), else per character."""
    if _S2T is not None:
        conv = _T2JP.convert(_S2T.convert(run))
        if len(conv) == len(run) and all(_jis(c) for c in conv):
            return conv
    return "".join(H2J.get(c, c) if kind(c) == "han" else c for c in run)


def tier1(text: str) -> tuple[str, dict]:
    """table conversion + purely-foreign parenthesised gloss removal. Returns (text, stats)."""
    st = {"han_fixed": 0, "gloss_dropped": 0}
    mask = [True] * len(text)
    for m in _EXEMPT.finditer(text):
        for i in range(m.start(), m.end()):
            mask[i] = False
    out, i, n = [], 0, len(text)
    while i < n:
        if not (mask[i] and _is_han(text[i])):
            out.append(text[i]); i += 1; continue
        j = i
        while j < n and mask[j] and _is_han(text[j]):
            j += 1
        run = text[i:j]
        if any(kind(c) == "han" and c in H2J for c in run):
            fixed = fix_han_run(run)
            st["han_fixed"] += sum(1 for x, y in zip(run, fixed) if x != y)
            out.append(fixed)
        else:
            out.append(run)
        i = j
    text = "".join(out)

    def drop(m):
        inner = m.group(1)
        letters = [c for c in inner if not c.isspace() and unicodedata.category(c)[0] in "LN"]
        if letters and all(kind(c) in ("hangul", "other", "han") for c in letters):
            st["gloss_dropped"] += 1
            return ""
        return m.group(0)
    # do not touch exempt regions: apply only when the match has no backtick / fence inside (cheap guard)
    text = _GLOSS.sub(lambda m: m.group(0) if "`" in m.group(0) else drop(m), text)
    return text, st


def _check(clause: str, new: str | None) -> str | None:
    """None if the repair is acceptable, else the reason it is rejected"""
    if not new or not new.strip():
        return "empty"
    if detect(new):
        return "still_foreign"
    if "\n" in new.strip():
        return "multiline"
    if not (0.4 * len(clause) <= len(new) <= 2.2 * len(clause) + 8):
        return "length"
    return None


def pick(text: str, rewrite=None, judge=None, max_rewrites: int = 12) -> tuple[str, dict]:
    """full pipeline (v0.2).
    rewrite(left, clause, right, span_text, attempt) -> new clause or None
    judge(before, after) -> bool   (optional; when given, a repair must also be accepted by the judge)
    Per span, in the order that did best on the full-information table: whole sentence -> clause with a katakana
    reading hint -> clause. The first repair that passes verification (and the judge) is used. If the judge rejects
    all of them, the first verified repair is used and counted as 'unconfirmed'; if nothing verifies, the span is dropped."""
    from . import hangul_kana
    st = {"spans_in": len(detect(text)), "han_fixed": 0, "gloss_dropped": 0, "rewritten": 0, "rewritten_wide": 0, "unconfirmed": 0,
          "rewrite_failed": 0, "dropped": 0, "model_calls": 0, "fail_reasons": [], "log": []}
    text, s1 = tier1(text); st.update(s1)
    n = 0
    while rewrite is not None and n < max_rewrites:
        sp = detect(text)
        if not sp:
            break
        s = sp[0]; n += 1
        kat = "".join(hangul_kana.translit(c) if kind(c) == "hangul" else c for c in s.text)
        plans = [("sentence", False, s.text), ("hint", True, f"{s.text}（読み: {kat}）" if "hangul" in s.kinds else s.text), ("clause", True, s.text)]
        chosen, fallback = None, None
        for k, (name, soft, hint) in enumerate(plans):
            a, b = clause_bounds(text, s.start, s.end, soft=soft)
            clause = text[a:b]
            if len(clause) > 400:
                st["fail_reasons"].append("clause_too_long"); continue
            new = rewrite(text[max(0, a - 300):a], clause, text[b:b + 150], hint, 1 if name == "sentence" else 0); st["model_calls"] += 1
            why = _check(clause, new)
            if why is not None:
                st["fail_reasons"].append(why); continue
            cand = (a, b, clause, new.strip(), name)
            if judge is None:
                chosen = cand; break
            st["model_calls"] += 1
            if judge(clause.strip(), new.strip()):
                chosen = cand; break
            st["fail_reasons"].append("judge_rejected"); fallback = fallback or cand
        if chosen is None and fallback is not None:
            chosen = fallback; st["unconfirmed"] += 1
        if chosen is not None:
            a, b, clause, new, name = chosen
            st["log"].append({"span": s.text, "before": clause, "after": new, "action": name, "confirmed": chosen is not fallback})
            text = text[:a] + new + text[b:]; st["rewritten"] += 1; st["rewritten_wide"] += name == "sentence"
        else:
            st["log"].append({"span": s.text, "before": text[max(0, s.start - 40):s.end + 40], "after": None, "action": "drop", "confirmed": False})
            text = text[:s.start] + text[s.end:]; st["rewrite_failed"] += 1; st["dropped"] += 1
    st["spans_out"] = len(detect(text))
    return text, st
