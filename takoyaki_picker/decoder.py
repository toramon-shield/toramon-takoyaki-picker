#!/usr/bin/env python3
"""Streaming decoder: language gate -> vocabulary table -> in-stream corrector, on top of a llama.cpp server.

  stage 1  lang_gate.mode(messages)      "ja" | "free"   (free: plain generation, nothing restricted)
  stage 2  vocabulary table (logit_bias)  tokens with Hangul / Bopomofo / other scripts / Chinese-only characters that
                                          have NO Japanese form, and the UTF-8 fragment tokens that could start Hangul,
                                          are not selectable
  stage 3  corrector                      a Chinese-only character that HAS a Japanese form (经 -> 経) is allowed out
                                          of the model, replaced by its Japanese form, and generation continues from
                                          the corrected text. The model's intent is fulfilled, so there is no pressure
                                          to escape into other spellings; the context it reads back is Japanese.
           fallback                       any other forbidden character that still completes (assembled from byte
                                          fragments) is cut and the next segment runs under the exact character grammar.
Thinking-off only for now (the template prefills an empty think block).
"""
import asyncio, json
from pathlib import Path
import aiohttp

from . import core, gate as lang_gate
from .core import H2J

BIAS, GBNF = None, None


def configure(vocab_table: str, grammar: str | None = None):
    """vocab_table: JSON built by tools/build_vocab_table.py for the served model; grammar: optional GBNF file built by
    tools/build_grammar.py (used for a short segment after a blocked character leaks through byte fragments)."""
    global BIAS, GBNF
    BIAS = [[i, False] for i in json.loads(Path(vocab_table).read_text(encoding="utf-8"))["block_only"]]
    GBNF = Path(grammar).read_text(encoding="utf-8") if grammar else None

SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)


def bad_kind(ch):
    """None | 'fix' (has a Japanese form) | 'block'"""
    k = core.kind(ch)
    if k is None:
        return None
    return "fix" if k == "han" and ch in H2J else "block"


async def sse_lines(resp):
    """SSE 'data:' payloads; own line splitting (the final event echoes the whole logit_bias table, > aiohttp's line cap)."""
    buf = b""
    async for chunk in resp.content.iter_any():
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"data: "):
                yield line[6:].decode("utf-8", "ignore")


async def generate(session, base, messages, max_tokens=2048, seed=0, max_segments=60):
    """returns dict(content, finish, stats). Assumes reasoning_effort off."""
    st = {"mode": None, "segments": 0, "fixed": 0, "fixed_chars": [], "blocked": 0, "blocked_chars": [], "tokens": 0}
    st["mode"], _ = lang_gate.mode(messages)
    async with session.post(base + "/apply-template", json={"messages": messages, "chat_template_kwargs":
                            {"reasoning_effort": "off", "enable_thinking": False}}) as r:
        prompt = (await r.json())["prompt"]
    text, finish, use_grammar = "", "length", False
    while st["tokens"] < max_tokens and st["segments"] < max_segments:
        st["segments"] += 1
        body = dict(prompt=prompt + text, n_predict=max_tokens - st["tokens"], stream=True, cache_prompt=True,
                    seed=seed + st["segments"], **SAMPLING)
        if st["mode"] == "ja":
            body["logit_bias"] = BIAS
            if use_grammar and GBNF:
                body["grammar"] = GBNF; body["n_predict"] = min(body["n_predict"], 24); use_grammar = False
        interrupted = False
        async with session.post(base + "/completion", json=body, timeout=aiohttp.ClientTimeout(total=1800)) as r:
            async for line in sse_lines(r):
                d = json.loads(line)
                piece = d.get("content") or ""
                if piece:
                    st["tokens"] += 1
                if st["mode"] == "ja" and piece:
                    kinds = [bad_kind(c) for c in piece]
                    if "block" in kinds:                        # cut before the first blocked character, constrain next segment
                        i = kinds.index("block")
                        text += "".join(H2J.get(c, c) if k == "fix" else c for c, k in zip(piece[:i], kinds[:i]))
                        st["blocked"] += 1; st["blocked_chars"].append(piece[i]); use_grammar = True; interrupted = True
                        break
                    if "fix" in kinds:                          # correct the whole piece (one token) and continue from it
                        st["fixed"] += kinds.count("fix"); st["fixed_chars"] += [c + H2J[c] for c, k in zip(piece, kinds) if k == "fix"]
                        text += "".join(H2J[c] if k == "fix" else c for c, k in zip(piece, kinds)); interrupted = True
                        break
                text += piece
                if d.get("stop"):
                    finish = "stop" if d.get("stop_type") in ("eos", "word") or d.get("stopped_eos") else "length"
                    break
        if not interrupted:
            if body.get("grammar") and finish == "length" and st["tokens"] < max_tokens:
                continue                                         # the 24-token grammar segment ended; resume unconstrained
            break
    return {"content": text, "reasoning": "", "finish": finish, "stats": st}


