# wmdetect — a green-list text-watermark detector

`wmdetect` is a small, dependency-free tool for **detecting** statistical
"green-list" text watermarks — the family of schemes introduced by
[Kirchenbauer et al., 2023](https://arxiv.org/abs/2301.10226) and now used by
some LLM providers to mark AI-generated text for provenance/transparency.

It answers one question: *given a passage and the watermark parameters, does
this text carry a green-list signal?* It is a transparency tool. It does not
remove, weaken, or hide watermarks.

## What a green-list watermark is (and why detection needs no model)

At generation time, a pseudo-random function seeded by a secret **key** and
the preceding token context splits the vocabulary into a **green** subset (a
fraction `gamma`) and a **red** subset. Sampling is nudged toward green
tokens. The nudge is imperceptible per token, but across a long passage green
tokens appear more often than the `gamma` baseline. To detect it you don't
need the model or its probabilities — only the ability to recompute, for each
observed token, whether it was green. A one-proportion **z-test** on the green
count then tells you how surprising the excess is:

```
z = (green − gamma·T) / sqrt(T · gamma · (1 − gamma))
```

Large positive `z` ⇒ far more green tokens than chance ⇒ a watermark signal.

## Install

Pure standard library. Clone and go:

```bash
git clone <this-repo> && cd Agent
python3 -m wmdetect.cli --help
```

(Tests use `pytest`; install it with `pip install pytest` if you want to run them.)

## Usage

**Detect** a watermark in text (file or stdin):

```bash
echo "your passage here" | python3 -m wmdetect.cli detect - --key SECRET --gamma 0.5
```

Output:

```
tokens=812 scored=780 green=470 (60.3%, expected 50.0%)
z=5.742  p=4.68e-09
verdict: watermark signal present (strong)
```

**Simulate** (self-test) — generate watermarked vs. clean synthetic text and
detect both, to see the statistic separate them:

```bash
python3 -m wmdetect.cli simulate --n 400 --delta 2.0
#  watermarked: scored=397 green=353 (88.9%)  z=15.51  p=1.53e-54
#        clean: scored=398 green=207 (52.0%)  z=0.80  p=2.11e-01
```

**Scan** for invisible/suspicious Unicode (a separate, weaker kind of
fingerprint — *not* the statistical watermark):

```bash
printf 'hello​world' | python3 -m wmdetect.cli scan -
#  @5: U+200B ZERO WIDTH SPACE
```

### Library API

```python
from wmdetect import detect

result = detect(text, key="SECRET", gamma=0.5, context_width=1)
print(result.z_score, result.p_value, result.verdict)
print(result.likely_watermarked)  # True/False
```

Pass your own tokenizer for best results:

```python
detect(text, key="SECRET", tokenizer=my_model_tokenizer)
```

## What this can and cannot tell you

**It can:**

- Detect a green-list watermark when you know (or can guess/brute-force) the
  **key**, `gamma`, and tokenization the text was generated with.
- Validate itself end-to-end on synthetic watermarked text (`simulate`).
- Serve as a clear reference implementation of green-list detection for
  research into robustness, false-positive rates, and detectability vs. length.

**It cannot:**

- **Detect a specific vendor's watermark without that vendor's parameters.**
  Real watermarks are keyed on a *secret* key and the model's *own subword
  tokenizer*. Vendors (Anthropic included) have not published these. With the
  wrong key the test measures noise — this is by design, and `wmdetect`
  demonstrates it (`test_wrong_key_does_not_detect`).
- **Prove authorship.** A detected mark means text was likely *produced under*
  a watermarked distribution — not who wrote or edited it. Short passages
  (roughly < 40 scored tokens) are reported as inconclusive.
- **Detect a watermark that has been edited away.** Heavy editing,
  paraphrasing, or translation degrade the signal.

### Note on the green test used here

For a self-contained, tokenizer-agnostic implementation, the green test is
`H(key, context, token) < gamma` (each token independently green with
probability `gamma` under the null). Canonical implementations instead permute
the whole vocabulary and take the first `gamma·|V|` ids as green. The
per-token `Bernoulli(gamma)` behaviour — and therefore the z-statistic and its
calibration — is identical; only the vocabulary-partition bookkeeping differs.
See `wmdetect/greenlist.py` for details.

## Why detection and not removal

The watermark is a content-provenance / transparency signal (part of why
providers added it is EU AI Act disclosure requirements). This project
deliberately implements only the detection side, which *supports* that
transparency. If you want text that is genuinely your own, write or rewrite it
yourself — there is no honest shortcut that a "remover" would provide.

## Layout

```
wmdetect/
  greenlist.py   green test + z-statistic + p-value (core)
  detector.py    detect() over raw text, with a graded verdict
  tokenizer.py   default word tokenizer (pluggable)
  surface.py     invisible/suspicious Unicode scanner (independent of the above)
  simulate.py    toy green-list generator for validation/demos
  cli.py         `detect` / `scan` / `simulate` subcommands
tests/           pytest suite (statistics, detection, wrong-key, surface)
```

## References

- Kirchenbauer, Geiping, Wen, Katz, Miers, Goldstein. *A Watermark for Large
  Language Models.* 2023. https://arxiv.org/abs/2301.10226
- C2PA — Coalition for Content Provenance and Authenticity. https://c2pa.org

## License

MIT — see [LICENSE](LICENSE).
