"""Command-line interface for wmdetect.

Subcommands
-----------
detect    Run the green-list z-test on a passage of text.
scan      Report invisible / suspicious Unicode characters in text.
simulate  Generate watermarked vs. clean synthetic text and detect both,
          demonstrating that the statistic separates them (a self-test).
"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .detector import detect
from .greenlist import green_count, p_value, z_score
from .simulate import generate
from .surface import scan_surface


def _read_input(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def _cmd_detect(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    result = detect(
        text,
        key=args.key,
        gamma=args.gamma,
        context_width=args.context_width,
        dedupe=not args.no_dedupe,
    )
    print(result.summary())
    if args.json:
        import json

        print(
            json.dumps(
                {
                    "total_tokens": result.total_tokens,
                    "scored_tokens": result.scored_tokens,
                    "green_tokens": result.green_tokens,
                    "green_fraction": result.green_fraction,
                    "gamma": result.gamma,
                    "z_score": result.z_score,
                    "p_value": result.p_value,
                    "verdict": result.verdict,
                    "likely_watermarked": result.likely_watermarked,
                }
            )
        )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    text = _read_input(args.input)
    hits = scan_surface(text)
    if not hits:
        print("No invisible or suspicious characters found.")
        return 0
    print(f"Found {len(hits)} suspicious character(s):")
    for hit in hits:
        print(f"  {hit}")
    print(
        "\nNote: this is a surface scan. It does NOT detect statistical "
        "green-list watermarks, which live in word choice, not characters."
    )
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    wm = generate(
        key=args.key,
        n_tokens=args.n,
        delta=args.delta,
        gamma=args.gamma,
        context_width=args.context_width,
        seed=args.seed,
    )
    clean = generate(
        key=args.key,
        n_tokens=args.n,
        delta=0.0,
        gamma=args.gamma,
        context_width=args.context_width,
        seed=args.seed + 1,
    )
    for label, tokens in (("watermarked", wm), ("clean", clean)):
        green, scored = green_count(
            tokens, args.key, args.gamma, args.context_width, dedupe=not args.no_dedupe
        )
        z = z_score(green, scored, args.gamma)
        print(
            f"{label:>12}: scored={scored} green={green} "
            f"({green / scored:.1%})  z={z:.2f}  p={p_value(z):.2e}"
        )
    print(
        f"\n(delta={args.delta}, gamma={args.gamma}, n={args.n}. "
        "The watermarked stream should show a large positive z; the clean "
        "stream should sit near 0.)"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wmdetect",
        description="Detect statistical green-list text watermarks (transparency tool).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--key", default="default-key", help="watermark key/seed")
        p.add_argument("--gamma", type=float, default=0.5, help="green fraction")
        p.add_argument(
            "--context-width", type=int, default=1, help="preceding tokens seeding each partition"
        )
        p.add_argument("--no-dedupe", action="store_true", help="do not de-duplicate n-grams")

    p_detect = sub.add_parser("detect", help="run the green-list z-test on text")
    p_detect.add_argument("input", nargs="?", default="-", help="file path or '-' for stdin")
    p_detect.add_argument("--json", action="store_true", help="also emit a JSON record")
    add_common(p_detect)
    p_detect.set_defaults(func=_cmd_detect)

    p_scan = sub.add_parser("scan", help="report invisible/suspicious Unicode characters")
    p_scan.add_argument("input", nargs="?", default="-", help="file path or '-' for stdin")
    p_scan.set_defaults(func=_cmd_scan)

    p_sim = sub.add_parser("simulate", help="self-test: detect synthetic watermarked vs clean text")
    p_sim.add_argument("--n", type=int, default=400, help="tokens to generate per stream")
    p_sim.add_argument("--delta", type=float, default=2.0, help="green-list bias strength")
    p_sim.add_argument("--seed", type=int, default=0, help="RNG seed")
    add_common(p_sim)
    p_sim.set_defaults(func=_cmd_simulate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
