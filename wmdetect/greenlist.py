"""Core green-list primitives and the detection statistic.

Green-list watermarking (Kirchenbauer et al., 2023, "A Watermark for Large
Language Models", https://arxiv.org/abs/2301.10226) works like this:

  * At each generation step, a pseudo-random function seeded by a secret key
    and the preceding token context partitions the vocabulary into a
    "green" subset (a fraction ``gamma`` of the vocab) and a "red" subset.
  * During sampling the model's logits are nudged toward green tokens.
  * The bias is imperceptible per-token, but over a long passage the green
    tokens occur measurably more often than the ``gamma`` baseline you would
    expect by chance.

Detection therefore needs no model and no logits — only the ability to
recompute, for each observed token, whether it was green in its context.
This module provides:

  * :func:`is_green` — the keyed green test for one token in its context.
  * :func:`green_count` — count green tokens over a token stream.
  * :func:`z_score` / :func:`p_value` — the one-proportion z-test that turns
    a green count into a calibrated detection statistic.

The green test here is defined as ``H(key, context, token) < gamma`` where
``H`` maps to a uniform value in ``[0, 1)``. Under unwatermarked text each
scored token is green independently with probability ``gamma``, so the green
count follows ``Binomial(T, gamma)`` and the z-test below is exact in the
large-``T`` limit. Canonical implementations instead permute the whole
vocabulary and take the first ``gamma * |V|`` ids as green; the per-token
Bernoulli(gamma) behaviour — and hence the detection statistic — is
identical. See the README for why this variant is used.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence, Tuple

# Resolution of the hash-to-unit-interval map. 2**32 buckets makes the
# discretisation error (~2e-10) utterly negligible next to sampling noise.
_BUCKETS = 1 << 32


def _hash_to_unit(key: object, context: Sequence[object], token: object) -> float:
    """Map (key, context, token) to a deterministic value in ``[0, 1)``.

    The mapping is a pure function of its inputs, stable across processes and
    machines (SHA-256, big-endian byte order). ``context`` is the sequence of
    preceding tokens used to seed the partition.
    """
    h = hashlib.sha256()
    h.update(str(key).encode("utf-8"))
    h.update(b"\x1f")  # unit separator between key and context
    for tok in context:
        h.update(str(tok).encode("utf-8"))
        h.update(b"\x1e")  # record separator between context tokens
    h.update(b"\x1d")  # separator between context and the scored token
    h.update(str(token).encode("utf-8"))
    digest = int.from_bytes(h.digest()[:8], "big")
    return (digest % _BUCKETS) / _BUCKETS


def is_green(key: object, context: Sequence[object], token: object, gamma: float) -> bool:
    """Return ``True`` if ``token`` is green in ``context`` under ``key``.

    ``gamma`` is the target green fraction (0 < gamma < 1).
    """
    if not 0.0 < gamma < 1.0:
        raise ValueError(f"gamma must be in (0, 1), got {gamma!r}")
    return _hash_to_unit(key, context, token) < gamma


def iter_scored(
    tokens: Sequence[object],
    key: object,
    gamma: float,
    context_width: int = 1,
    dedupe: bool = True,
) -> Iterable[Tuple[int, bool]]:
    """Yield ``(index, is_green)`` for each scored token.

    The first ``context_width`` tokens cannot be scored (they have no full
    context) and are skipped. When ``dedupe`` is true, a token is scored only
    the first time a given ``(context, token)`` n-gram appears; this prevents
    a repeated phrase from inflating the statistic, following the h-gram
    de-duplication recommended in the original paper.
    """
    if context_width < 1:
        raise ValueError("context_width must be >= 1")
    seen: set[Tuple] = set()
    for i in range(context_width, len(tokens)):
        context = tuple(tokens[i - context_width : i])
        token = tokens[i]
        if dedupe:
            ngram = context + (token,)
            if ngram in seen:
                continue
            seen.add(ngram)
        yield i, is_green(key, context, token, gamma)


def green_count(
    tokens: Sequence[object],
    key: object,
    gamma: float,
    context_width: int = 1,
    dedupe: bool = True,
) -> Tuple[int, int]:
    """Return ``(green, scored)`` counts over ``tokens``."""
    green = 0
    scored = 0
    for _, g in iter_scored(tokens, key, gamma, context_width, dedupe):
        scored += 1
        if g:
            green += 1
    return green, scored


def z_score(green: int, scored: int, gamma: float) -> float:
    """One-proportion z-statistic for an excess of green tokens.

    ``z = (green - gamma * scored) / sqrt(scored * gamma * (1 - gamma))``.

    Large positive values indicate more green tokens than chance would
    produce — the signature of a green-list watermark. Returns 0.0 when there
    is nothing to score.
    """
    if scored <= 0:
        return 0.0
    expected = gamma * scored
    variance = scored * gamma * (1.0 - gamma)
    return (green - expected) / math.sqrt(variance)


def p_value(z: float) -> float:
    """One-sided p-value P(Z >= z) under the standard normal null."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))
