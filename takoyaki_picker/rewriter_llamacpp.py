#!/usr/bin/env python3
"""Tier-2 rewriter backed by any llama.cpp server."""
import json, urllib.request
from pathlib import Path
SYS = ("あなたは日本語の校正者です。日本語の文章の一部に、誤ってハングル・中国語・その他の外国語の文字が混ざっています。"
       "「対象」の部分だけを、意味を変えずに自然な日本語に直して出力してください。混ざった語は文脈に合う日本語に置き換えます。"
       "固有名詞はカタカナまたは日本の漢字で書きます。説明や前置きは書かず、直した「対象」だけを1行で出力してください。")


def make(url="http://127.0.0.1:8080", vocab_table=None, max_tokens=200, temperature=0.2, seed=0):
    """vocab_table: path to a per-model table built by tools/build_vocab_table.py (recommended: without it the
    rewriter itself re-emits Hangul more often; 64% vs 50% accepted repairs in our test)."""
    bias = None
    if vocab_table:
        vt = json.load(open(vocab_table))
        bias = [[i, False] for i in vt["hard"]]

    def rewrite(left, clause, right, span_text, attempt=0):
        user = f"前の文脈:\n{left[-300:]}\n\n対象:\n{clause}\n\n後ろの文脈:\n{right[:150]}\n\n混ざっている語: {span_text}"
        body = {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}], "max_tokens": max_tokens,
                "temperature": temperature if attempt < 2 else 0.6, "seed": seed + attempt, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
        if bias:
            body["logit_bias"] = bias
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                out = json.loads(r.read())["choices"][0]["message"]["content"].strip()
        except Exception:  # noqa: BLE001
            return None
        out = next((ln for ln in out.split("\n") if ln.strip()), "").strip()
        for p in ("対象:", "対象：", "修正後:", "修正後："):
            if out.startswith(p):
                out = out[len(p):].strip()
        # keep the clause's leading whitespace / list marker context intact
        lead = clause[: len(clause) - len(clause.lstrip())]
        return lead + out
    return rewrite
