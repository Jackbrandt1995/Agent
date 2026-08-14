"""wmdetect — a green-list text-watermark detector.

This package implements the *detection* side of statistical LLM text
watermarking (the Kirchenbauer et al. 2023 "green-list" family of schemes).
Given a passage of text and the watermark parameters (key + green fraction),
it runs the standard one-proportion z-test and reports how likely the text
was produced under a watermarked token distribution.

It is a transparency tool: it helps a reader *check whether* a green-list
watermark signal is present. It is intentionally not a removal tool.

See the README for what it can and cannot tell you about any specific
vendor's watermark.
"""

from .greenlist import is_green, green_count, z_score, p_value
from .detector import DetectionResult, detect
from .tokenizer import default_tokenize
from .surface import SurfaceHit, scan_surface

__all__ = [
    "is_green",
    "green_count",
    "z_score",
    "p_value",
    "DetectionResult",
    "detect",
    "default_tokenize",
    "SurfaceHit",
    "scan_surface",
]

__version__ = "0.1.0"
