#!/usr/bin/env python3
"""Repair judge: is the repaired clause fluent Japanese, and does it keep the meaning of the original (whose foreign
span the judge can read)? Backed by a llama.cpp server. Returns dict(fluent, meaning, ok, raw)."""
import json, re, urllib.request
SYS = ("あなたは日本語の校正の審査員です。「元の文」には誤って外国語（韓国語・中国語など）が混ざっています。「直した文」はそれを日本語に直したものです。"
       "次の2点を判定し、JSONだけを出力してください。\n"
       "fluent: 直した文が自然で正しい日本語か（意味の通らない漢字や造語、文法の崩れがあれば false）。\n"
       "meaning: 直した文が、元の文の意味（混ざっていた外国語の意味を含む）を保っているか。固有名詞の読みが明らかに違う場合は false。\n"
       '出力形式: {"fluent": true/false, "meaning": true/false, "reason": "短い理由"}')


def judge(url, before, after, seed=0):
    body = {"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": f"元の文:\n{before}\n\n直した文:\n{after}"}],
            "max_tokens": 200, "temperature": 0.0, "seed": seed, "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = json.loads(r.read())["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", raw, re.S); d = json.loads(m.group(0))
        return {"fluent": bool(d.get("fluent")), "meaning": bool(d.get("meaning")), "ok": bool(d.get("fluent")) and bool(d.get("meaning")), "reason": d.get("reason", ""), "raw": raw}
    except Exception as e:  # noqa: BLE001
        return {"fluent": None, "meaning": None, "ok": None, "reason": f"judge error {e}", "raw": ""}




def make(url="http://127.0.0.1:8080"):
    """judge callback for core.pick: (before, after) -> bool"""
    return lambda before, after: judge(url, before, after)["ok"] is True
