import pytest

from takoyaki_picker import core, gate, hangul_kana, output_mode


def test_table_fixes_chinese_only_characters():
    # per-character table: works with or without opencc
    out, st = core.tier1("中国经济は成長した。")
    assert out == "中国経済は成長した。" and st["han_fixed"] == 2


def test_phrase_aware_conversion_with_opencc():
    # 范 exists in JIS, so only a phrase-aware conversion turns 范围 into 範囲 (per character it would be 范囲)
    pytest.importorskip("opencc")
    out, st = core.tier1("中国经济は成長し、范围が広がった。")
    assert out == "中国経済は成長し、範囲が広がった。" and st["han_fixed"] == 4


def test_per_character_fallback_without_opencc(monkeypatch):
    monkeypatch.setattr(core, "_S2T", None)
    monkeypatch.setattr(core, "_T2JP", None)
    out, st = core.tier1("中国经济は成長し、范围が広がった。")
    assert out == "中国経済は成長し、范囲が広がった。" and st["han_fixed"] == 3
    assert core.detect(out) == []


def test_foreign_only_gloss_is_dropped():
    out, st = core.tier1("伝統的な住宅は韓屋（한옥）と呼ばれる。")
    assert out == "伝統的な住宅は韓屋と呼ばれる。" and st["gloss_dropped"] == 1


def test_detect_hangul_span():
    text = "会社情報に 맞춰 ください。"
    (span,) = core.detect(text)
    assert span.text == "맞춰" and span.kinds == {"hangul"}
    assert text[span.start:span.end] == "맞춰"


def test_detect_kinds():
    assert core.kind("经") == "han" and core.kind("経") is None
    assert core.kind("한") == "hangul" and core.kind("ㄅ") == "other" and core.kind("д") == "other"
    assert core.kind("あ") is None and core.kind("A") is None and core.kind("é") is None
    spans = core.detect("これは经济と привет の例。")
    assert [(s.text, s.kinds) for s in spans] == [("经济", {"han"}), ("привет", {"other"})]


def test_detect_ignores_code_and_quoted_mentions():
    assert core.detect("`한옥` は変数名です。") == []
    assert core.detect("```\nprint('한옥')\n```") == []
    assert core.detect("詳細は https://example.com/한옥 を参照。") == []
    assert core.detect("「피서객」は避暑客の意味です。") == []
    assert [s.text for s in core.detect("「피서객」は避暑客の意味です。", keep_mentions=False)] == ["피서객"]


def test_pure_japanese_is_untouched():
    text = "吾輩は猫である。名前はまだ無い。高島屋で「カレー」を食べた（2024年）。ABC, café, αβγ も OK。"
    assert core.detect(text) == []
    assert core.tier1(text) == (text, {"han_fixed": 0, "gloss_dropped": 0})
    out, st = core.pick(text, rewrite=lambda *a: pytest.fail("rewriter must not be called"))
    assert out == text and st["spans_in"] == 0 and st["model_calls"] == 0


def test_code_blocks_are_not_converted():
    text = "変数は `经济` です。"
    assert core.tier1(text)[0] == text


def test_pick_with_stub_rewriter():
    rw = lambda left, clause, right, span, attempt: clause.replace(" 맞춰 ", "合わせて")  # noqa: E731
    out, st = core.pick("会社情報に 맞춰 ください。", rw)
    assert out == "会社情報に合わせてください。" and st["spans_out"] == 0 and st["rewritten"] == 1


def test_pick_drops_span_when_rewriter_fails():
    out, st = core.pick("会社情報に 맞춰 ください。", rewrite=lambda *a: None)
    assert core.detect(out) == [] and st["dropped"] == 1 and st["spans_out"] == 0


def test_pick_rejects_repair_that_is_still_foreign():
    calls = []

    def rw(left, clause, right, span, attempt):
        calls.append(clause)
        return clause            # unchanged: still contains Hangul
    out, st = core.pick("会社情報に 맞춰 ください。", rw)
    assert len(calls) == 3 and "still_foreign" in st["fail_reasons"] and st["dropped"] == 1


def test_pick_judge_rejection_is_counted_unconfirmed():
    rw = lambda left, clause, right, span, attempt: clause.replace(" 맞춰 ", "合わせて")  # noqa: E731
    out, st = core.pick("会社情報に 맞춰 ください。", rw, judge=lambda before, after: False)
    assert out == "会社情報に合わせてください。" and st["unconfirmed"] == 1


def test_pick_without_rewriter_only_uses_the_table():
    out, st = core.pick("中国の经济とは 다르게 発展した。")
    assert "経済" in out and st["han_fixed"] == 2 and st["spans_out"] == 1 and st["model_calls"] == 0


def test_gate():
    assert gate.mode([{"role": "user", "content": "次の文を韓国語に翻訳してください。\n明日は雨です。"}])[0] == "free"
    assert gate.mode([{"role": "user", "content": "韓国の住宅について教えて。"}])[0] == "ja"
    assert gate.mode([{"role": "user", "content": "日本語に翻訳して: 부산은 한국에서 두 번째로 큰 도시이다."}])[0] == "ja"


def test_gate_more():
    assert output_mode is gate.mode
    # the user writes Korean / Chinese without asking for Japanese
    assert gate.mode([{"role": "user", "content": "부산은 한국에서 두 번째로 큰 도시입니까?"}])[0] == "free"
    assert gate.mode([{"role": "user", "content": "请介绍一下东京的历史和文化。"}])[0] == "free"
    # a request made in the system prompt or an earlier turn stays in force
    assert gate.mode([{"role": "system", "content": "回答には中国語の対訳を併記してください。"},
                      {"role": "user", "content": "明日は雨です。"}])[0] == "free"
    # ... until the last user turn asks for Japanese
    assert gate.mode([{"role": "user", "content": "韓国語で挨拶を教えて。"}, {"role": "assistant", "content": "안녕하세요"},
                      {"role": "user", "content": "今の文を日本語で説明して。"}])[0] == "ja"
    assert gate.mode([{"role": "user", "content": "Pythonでクイックソートを書いて。"}])[0] == "ja"


def test_transliteration():
    assert hangul_kana.translit("전세") == "チョンセ" and hangul_kana.translit("자갈치") == "チャガルチ"
    assert hangul_kana.translit("부산 시장") == "プサン シジャン" or hangul_kana.translit("부산")[:3] == "プサン"


def test_data_files():
    import json
    from pathlib import Path
    d = Path(core.__file__).parent / "data"
    table = json.loads((d / "han_to_ja.json").read_text(encoding="utf-8"))
    ambiguous = json.loads((d / "han_to_ja_ambiguous.json").read_text(encoding="utf-8"))
    assert table == core.H2J and len(table) > 2000 and table["经"] == "経"
    assert all(len(k) == 1 and len(v) == 1 for k, v in table.items())
    assert ambiguous and set(ambiguous) <= set(table)


def test_cp932_name_kanji_are_japanese():
    from takoyaki_picker import core
    assert core.detect("\u9ad9島屋と宮\ufa11さんに会った。") == []
    assert core.kind("\u9ad9") is None and core.kind("\ufa11") is None
    assert core.kind("\u952e") == "han"      # simplified-only character is still flagged
