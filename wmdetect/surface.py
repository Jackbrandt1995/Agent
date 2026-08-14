"""Surface-level scan for *non-statistical* text fingerprints.

Statistical green-list watermarks live in word choice and are invisible to
any character scan. But copied-and-pasted text often also carries visible-to-
a-machine artefacts: zero-width characters, bidi controls, non-breaking
spaces, byte-order marks, Unicode "tag" characters, and the like. These are a
different, weaker kind of fingerprint and are trivially inspectable.

``scan_surface`` reports every such character with its position, codepoint,
and Unicode name, so a reader can see exactly what invisible content a passage
contains. This does *not* detect the green-list watermark — the two are
independent, and this scan is offered purely for transparency.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import List

# Characters that are invisible or otherwise suspicious when they appear in
# ordinary prose. Keys use explicit \u escapes to avoid embedding invisible
# glyphs in source. The scan also flags any Unicode "Cf" (format) character
# and the tag block, so this table only needs the names worth calling out.
_NAMED_SUSPECTS = {
    "​": "ZERO WIDTH SPACE",
    "‌": "ZERO WIDTH NON-JOINER",
    "‍": "ZERO WIDTH JOINER",
    "⁠": "WORD JOINER",
    "﻿": "ZERO WIDTH NO-BREAK SPACE / BOM",
    " ": "NO-BREAK SPACE",
    " ": "NARROW NO-BREAK SPACE",
    "‎": "LEFT-TO-RIGHT MARK",
    "‏": "RIGHT-TO-LEFT MARK",
    "؜": "ARABIC LETTER MARK",
    "᠎": "MONGOLIAN VOWEL SEPARATOR",
    "­": "SOFT HYPHEN",
}


@dataclass
class SurfaceHit:
    """One flagged character."""

    index: int
    char: str
    codepoint: str
    name: str

    def __str__(self) -> str:
        return f"@{self.index}: {self.codepoint} {self.name}"


def _describe(ch: str) -> str:
    if ch in _NAMED_SUSPECTS:
        return _NAMED_SUSPECTS[ch]
    try:
        return unicodedata.name(ch)
    except ValueError:
        return "UNNAMED CONTROL/FORMAT CHARACTER"


def _is_suspect(ch: str) -> bool:
    if ch in _NAMED_SUSPECTS:
        return True
    cp = ord(ch)
    # Unicode "tag" characters (used to smuggle hidden ASCII).
    if 0xE0000 <= cp <= 0xE007F:
        return True
    # Variation selectors can carry hidden state in some schemes.
    if 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF:
        return True
    # Any format character (category Cf) that is not a normal newline/tab.
    if unicodedata.category(ch) == "Cf":
        return True
    return False


def scan_surface(text: str) -> List[SurfaceHit]:
    """Return every invisible/suspicious character found in ``text``."""
    hits: List[SurfaceHit] = []
    for i, ch in enumerate(text):
        if _is_suspect(ch):
            hits.append(
                SurfaceHit(
                    index=i,
                    char=ch,
                    codepoint=f"U+{ord(ch):04X}",
                    name=_describe(ch),
                )
            )
    return hits
