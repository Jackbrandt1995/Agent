from wmdetect.detector import detect
from wmdetect.greenlist import green_count, z_score
from wmdetect.simulate import generate


def _text_from_tokens(tokens):
    return " ".join(tokens)


def test_watermarked_stream_scores_high():
    key = "secret-42"
    tokens = generate(key=key, n_tokens=500, delta=2.0, gamma=0.5, seed=1)
    green, scored = green_count(tokens, key, 0.5, context_width=1)
    z = z_score(green, scored, 0.5)
    assert z > 4.0, z


def test_clean_stream_scores_low():
    key = "secret-42"
    tokens = generate(key=key, n_tokens=500, delta=0.0, gamma=0.5, seed=2)
    green, scored = green_count(tokens, key, 0.5, context_width=1)
    z = z_score(green, scored, 0.5)
    assert abs(z) < 3.0, z


def test_wrong_key_does_not_detect():
    # A watermark under one key is invisible to a detector using another key.
    tokens = generate(key="right-key", n_tokens=500, delta=2.0, gamma=0.5, seed=3)
    green, scored = green_count(tokens, "wrong-key", 0.5, context_width=1)
    z = z_score(green, scored, 0.5)
    assert abs(z) < 3.0, z


def test_detect_on_text_roundtrip():
    # Feed generated tokens through the text path (join -> tokenizer -> detect).
    # The default tokenizer preserves these simple alnum tokens, so detection
    # over text agrees with detection over the raw token stream.
    key = "roundtrip"
    tokens = generate(key=key, n_tokens=600, delta=2.5, gamma=0.5, seed=4)
    result = detect(_text_from_tokens(tokens), key=key, gamma=0.5)
    assert result.likely_watermarked
    assert result.verdict.startswith("watermark signal present")


def test_detect_reports_inconclusive_on_short_text():
    result = detect("just a few words here", key="k")
    assert "inconclusive" in result.verdict
