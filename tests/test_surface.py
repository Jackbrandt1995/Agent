from wmdetect.surface import scan_surface


def test_finds_zero_width_space():
    text = "hello​world"
    hits = scan_surface(text)
    assert len(hits) == 1
    assert hits[0].codepoint == "U+200B"
    assert hits[0].index == 5


def test_finds_bom_and_nbsp():
    text = "﻿foo bar"
    hits = scan_surface(text)
    cps = {h.codepoint for h in hits}
    assert "U+FEFF" in cps
    assert "U+00A0" in cps


def test_finds_tag_characters():
    # Hidden ASCII smuggled via Unicode tag block.
    text = "visible\U000e0068\U000e0069"
    hits = scan_surface(text)
    assert len(hits) == 2


def test_clean_text_has_no_hits():
    assert scan_surface("A perfectly ordinary sentence, with punctuation!") == []
