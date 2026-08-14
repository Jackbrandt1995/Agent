import math
import random

import pytest

from wmdetect.greenlist import (
    green_count,
    is_green,
    iter_scored,
    p_value,
    z_score,
)


def test_is_green_is_deterministic():
    assert is_green("k", ["a"], "b", 0.5) == is_green("k", ["a"], "b", 0.5)


def test_is_green_rejects_bad_gamma():
    with pytest.raises(ValueError):
        is_green("k", ["a"], "b", 0.0)
    with pytest.raises(ValueError):
        is_green("k", ["a"], "b", 1.0)


def test_green_fraction_matches_gamma_under_null():
    # Over many random, distinct tokens the green fraction should approximate
    # gamma (each token is Bernoulli(gamma) under an unrelated key).
    gamma = 0.35
    tokens = [f"w{i}" for i in range(6000)]
    green, scored = green_count(tokens, key="null-key", gamma=gamma, context_width=1)
    frac = green / scored
    assert abs(frac - gamma) < 0.03, frac


def test_key_changes_partition():
    tokens = [f"w{i}" for i in range(2000)]
    g1, _ = green_count(tokens, key="key-a", gamma=0.5)
    g2, _ = green_count(tokens, key="key-b", gamma=0.5)
    # Different keys give substantially different green sets.
    assert g1 != g2


def test_dedupe_skips_repeated_ngrams():
    tokens = ["a", "b", "a", "b", "a", "b"]  # (a,b) repeats
    scored_deduped = list(iter_scored(tokens, "k", 0.5, context_width=1, dedupe=True))
    scored_all = list(iter_scored(tokens, "k", 0.5, context_width=1, dedupe=False))
    assert len(scored_deduped) < len(scored_all)


def test_z_score_and_p_value_math():
    # 60 green of 100 with gamma 0.5 -> z = 10/5 = 2.0
    z = z_score(60, 100, 0.5)
    assert math.isclose(z, 2.0, rel_tol=1e-9)
    # p-value of z=0 is 0.5
    assert math.isclose(p_value(0.0), 0.5, rel_tol=1e-9)
    # p decreases as z increases
    assert p_value(4.0) < p_value(2.0) < p_value(0.0)


def test_z_score_empty_is_zero():
    assert z_score(0, 0, 0.5) == 0.0
