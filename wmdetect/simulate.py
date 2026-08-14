"""Generate synthetic watermarked / clean token streams.

There is no way to *add* a green-list watermark to already-written text — the
signal is created during generation, by biasing token sampling. To let the
detector be validated end-to-end (and to let you feel how ``delta`` and text
length affect detectability), this module simulates a tiny language model
generating over a toy vocabulary:

  * ``delta = 0``  -> uniform sampling: unwatermarked text (z should hover ~0).
  * ``delta > 0``  -> green tokens up-weighted by ``exp(delta)``: watermarked
    text (z grows with length and with ``delta``).

This is a faithful analogue of a real green-list generator; only the "model"
(uniform base distribution over a toy vocab) is a stand-in.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence

from .greenlist import is_green


def make_vocab(size: int = 400) -> List[str]:
    """A toy vocabulary of distinct tokens."""
    return [f"tok{i:04d}" for i in range(size)]


def generate(
    key: object,
    n_tokens: int,
    delta: float = 2.0,
    gamma: float = 0.5,
    context_width: int = 1,
    vocab: Optional[Sequence[str]] = None,
    seed: int = 0,
) -> List[str]:
    """Sample ``n_tokens`` from the toy generator.

    With ``delta > 0`` the sampler applies the green-list bias, producing a
    watermarked stream detectable with the same ``key``/``gamma``.
    """
    vocab = list(vocab) if vocab is not None else make_vocab()
    rng = random.Random(seed)
    boost = math.exp(delta)

    # Seed the context with random tokens so the first real token has context.
    tokens: List[str] = [rng.choice(vocab) for _ in range(context_width)]

    for _ in range(n_tokens):
        context = tokens[-context_width:]
        if delta == 0.0:
            tokens.append(rng.choice(vocab))
            continue
        weights = [
            boost if is_green(key, context, tok, gamma) else 1.0 for tok in vocab
        ]
        tokens.append(rng.choices(vocab, weights=weights, k=1)[0])

    return tokens[context_width:]
