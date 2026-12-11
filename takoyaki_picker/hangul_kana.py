#!/usr/bin/env python3
"""Deterministic Hangul -> katakana transliteration (Picker action 'translit'). Rule-based: syllable decomposition,
liaison of a final consonant into a following vowel, voicing of ㄱㄷㅂㅈ between voiced sounds. Approximates the usual
Japanese transcription of Korean (전세 -> チョンセ, 자갈치 -> チャガルチ, 월세 -> ウォルセ)."""
INI = ["g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h"]
MED = ["a", "e", "ya", "ye", "o", "e", "yo", "ye", "o", "wa", "we", "we", "yo", "u", "wo", "we", "wi", "yu", "u", "wi", "i"]
FIN = ["", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t"]
ROWS = {"": "アイウエオ", "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サシスセソ", "n": "ナニヌネノ", "h": "ハヒフヘホ", "m": "マミムメモ",
        "r": "ラリルレロ", "p": "パピプペポ", "b": "バビブベボ"}
SPECIAL = {"t": ["タ", "ティ", "トゥ", "テ", "ト"], "d": ["ダ", "ディ", "ドゥ", "デ", "ド"], "ch": ["チャ", "チ", "チュ", "チェ", "チョ"],
           "j": ["ジャ", "ジ", "ジュ", "ジェ", "ジョ"]}
V = "aiueo"
IROW = {"": "イ", "k": "キ", "g": "ギ", "s": "シ", "n": "ニ", "h": "ヒ", "m": "ミ", "r": "リ", "p": "ピ", "b": "ビ", "t": "ティ", "d": "ディ", "ch": "チ", "j": "ジ"}
UROW = {"": "ウ", "k": "ク", "g": "グ", "s": "ス", "n": "ヌ", "h": "フ", "m": "ム", "r": "ル", "p": "プ", "b": "ブ", "t": "トゥ", "d": "ドゥ", "ch": "チュ", "j": "ジュ"}
SMALL_Y = {"a": "ャ", "u": "ュ", "o": "ョ", "e": "ェ"}
SMALL_W = {"a": "ァ", "o": "ォ", "i": "ィ", "e": "ェ"}


def _kana(c, v):
    if len(v) == 1:
        return SPECIAL[c][V.index(v)] if c in SPECIAL else ROWS[c][V.index(v)]
    g, w = v[0], v[1]
    if g == "y":
        if c == "":
            return {"a": "ヤ", "u": "ユ", "o": "ヨ", "e": "イェ"}[w]
        if c in ("ch", "j"):
            return SPECIAL[c][V.index(w)]
        if c == "s":
            return "シ" + SMALL_Y[w]
        return IROW[c] + SMALL_Y[w]
    if c == "":
        return {"a": "ワ", "o": "ウォ", "i": "ウィ", "e": "ウェ"}[w]
    return UROW[c] + SMALL_W[w]


def translit(s: str) -> str:
    syl = []
    for ch in s:
        o = ord(ch) - 0xAC00
        syl.append((INI[o // 588], MED[(o % 588) // 28], FIN[o % 28]) if 0 <= o < 11172 else ch)
    out = []
    for i, x in enumerate(syl):
        if isinstance(x, str):
            out.append(x); continue
        c, v, f = x
        prev = syl[i - 1] if i > 0 and not isinstance(syl[i - 1], str) else None
        nxt = syl[i + 1] if i + 1 < len(syl) and not isinstance(syl[i + 1], str) else None
        if c == "" and prev and prev[2] and prev[2] != "ng":         # liaison: previous final moves here
            c = {"k": "g", "t": "s" if FIN and prev[2] == "t" else "d", "p": "b", "l": "r", "n": "n", "m": "m"}[prev[2]]
        elif prev is None:                                             # word-initial: unvoiced
            c = {"g": "k", "d": "t", "b": "p", "j": "ch"}.get(c, c)
        elif prev[2] in ("k", "t", "p"):                               # after an obstruent final: unvoiced
            c = {"g": "k", "d": "t", "b": "p", "j": "ch"}.get(c, c)
        c = {"kk": "k", "tt": "t", "pp": "p", "ss": "s", "jj": "ch"}.get(c, c)
        k = _kana(c, v)
        if nxt is not None and nxt[0] == "" and f not in ("", "ng"):
            f = ""                                                     # moved to the next syllable
        if f:
            if f == "n" or f == "ng":
                k += "ン"
            elif f == "m":
                k += "ム"
            elif f == "l":
                k += "ル"
            elif nxt is not None:
                k += "ッ"
            else:
                k += {"k": "ク", "t": "ッ", "p": "プ"}[f]
        out.append(k)
    return "".join(out)


if __name__ == "__main__":
    for w, want in [("전세", "チョンセ"), ("월세", "ウォルセ"), ("자갈치", "チャガルチ"), ("한빛", "ハンビッ"), ("해운대", "ヘウンデ"), ("부산", "プサン"),
                    ("김치", "キムチ"), ("잔치", "チャンチ"), ("믹스", "ミクス"), ("한옥", "ハノク"), ("온돌", "オンドル"), ("반찬", "パンチャン"), ("서울", "ソウル"),
                    ("한국어", "ハングゴ"), ("비빔밥", "ピビムパプ"), ("고려", "コリョ")]:
        g = translit(w); print(w, g, "" if g == want else f"(want {want})")
