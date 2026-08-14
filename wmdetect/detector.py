"""High-level detection over raw text."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .greenlist import green_count, p_value, z_score
from .tokenizer import default_tokenize

# Conventional z thresholds. These are reporting bands, not hard truth: a
# green-list z of ~4 corresponds to a one-sided p of ~3e-5, i.e. a false
# positive rate of about 1 in 30,000 for unwatermarked text.
Z_STRONG = 4.0
Z_MODERATE = 2.5


@dataclass
class DetectionResult:
    """Outcome of running the green-list z-test on a passage."""

    total_tokens: int
    scored_tokens: int
    green_tokens: int
    gamma: float
    context_width: int
    dedupe: bool
    z_score: float
    p_value: float

    @property
    def green_fraction(self) -> float:
        return self.green_tokens / self.scored_tokens if self.scored_tokens else 0.0

    @property
    def verdict(self) -> str:
        """Coarse, human-readable band for the statistic."""
        if self.scored_tokens < 40:
            return "inconclusive (too little text)"
        if self.z_score >= Z_STRONG:
            return "watermark signal present (strong)"
        if self.z_score >= Z_MODERATE:
            return "possible watermark signal (weak)"
        return "no watermark signal detected"

    @property
    def likely_watermarked(self) -> bool:
        return self.scored_tokens >= 40 and self.z_score >= Z_STRONG

    def summary(self) -> str:
        return (
            f"tokens={self.total_tokens} scored={self.scored_tokens} "
            f"green={self.green_tokens} ({self.green_fraction:.1%}, "
            f"expected {self.gamma:.1%})\n"
            f"z={self.z_score:.3f}  p={self.p_value:.3e}\n"
            f"verdict: {self.verdict}"
        )


def detect(
    text: str,
    key: object,
    gamma: float = 0.5,
    context_width: int = 1,
    dedupe: bool = True,
    tokenizer: Optional[Callable[[str], Sequence[object]]] = None,
) -> DetectionResult:
    """Run the green-list z-test on ``text``.

    Parameters
    ----------
    text:
        The passage to analyse.
    key:
        The watermark key/seed. Detection only works when this matches the
        key the text was (hypothetically) generated with — that is the whole
        point of a keyed watermark. With the wrong key you measure noise.
    gamma:
        Target green fraction the scheme used (default 0.5).
    context_width:
        Number of preceding tokens that seed each token's partition.
    dedupe:
        De-duplicate repeated n-grams before scoring (recommended).
    tokenizer:
        Custom ``str -> tokens`` callable. Defaults to a simple word
        tokenizer; supply the generating model's tokenizer for best results.
    """
    tok = tokenizer or default_tokenize
    tokens: List[object] = list(tok(text))
    green, scored = green_count(tokens, key, gamma, context_width, dedupe)
    z = z_score(green, scored, gamma)
    return DetectionResult(
        total_tokens=len(tokens),
        scored_tokens=scored,
        green_tokens=green,
        gamma=gamma,
        context_width=context_width,
        dedupe=dedupe,
        z_score=z,
        p_value=p_value(z),
    )
