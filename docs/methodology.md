# Methodology

ERA is opinionated about *how* a relationship should be read from text. This
document states the assumptions so results can be challenged.

## Theoretical grounding

### Sternberg's triangular theory of love

Relationships are described along three axes:

- **Intimacy** — trust, disclosure, mutual understanding, emotional openness.
- **Passion** — attraction cues, flirtation, exclusivity, special desire for the
  other's attention.
- **Commitment** — stable future orientation, pair priority, repeated intent to
  maintain the bond.

**Constraints ERA enforces:**

- High intimacy alone is *not* romance. Warm, disclosing friends are common.
- Admiration alone is *not* passion. Praise is mapped to a modifier (`高欣赏`),
  not to escalation.
- Future references alone are *not* commitment, unless they imply **pair
  priority** (just the two of you, one-on-one time, making room).

### Social exchange theory

Interaction is read as a flow of resources: attention, emotional support, help,
time. ERA measures:

- **Reciprocity** — is giving roughly balanced?
- **Asymmetry** — who initiates, who follows up, who gives vs. receives support.
- **Extraction risk** — is one side used as a task/validation/regulation
  resource? Captured by request asymmetry and support imbalance.

## The six labels

| Label | Meaning |
| --- | --- |
| 学习搭子 | Shared learning/collaboration; trust real, romance weak/absent |
| 高信任朋友 | Strong warmth & disclosure, still framed as friendship |
| 礼貌合作 | Functional, cordial, low-risk, not deeply personal |
| 单向情绪承接 | One side repeatedly absorbs/stabilizes the other |
| 模糊暧昧 | Attraction/pair cues exist, commitment & progression unclear |
| 明显推进 | Repeated special dyadic interest + concrete progression |

## The five dimensions

Scored 0–5, each with confidence and evidence:

1. **双向主动性** — shared initiation & follow-up.
2. **情绪支持对等度** — two-way emotional presence.
3. **现实推进度** — movement from text into real-world/future contact.
4. **边界跨越度** — soft-boundary crossing → explicit pair framing.
5. **交换失衡风险** — one-sided use/dependence (higher = more risk).

## What ERA deliberately does not do

- **No diagnosis.** No mental-health claims, no "narcissist/avoidant" labels.
- **No manipulation.** Actions are limited to observational/self-protective
  moves (`继续观察`, `降低情绪投入`, `用一次轻邀约测试现实推进`, `不要把欣赏误判成承诺`).
- **No false certainty.** Short or ambiguous transcripts lower confidence and add
  caveats instead of forcing a verdict.
- **No single-line over-weighting.** Evidence is drawn from *repeated* patterns;
  a vivid line alone does not drive a score.

## Evidence standard

Every non-trivial conclusion cites:

- the **turn** and **timestamp** (if available),
- the **speaker**,
- a **quote** or tight paraphrase,
- **why** that line matters (which signal it supports).

Conflicting evidence is reported as conflict with reduced confidence — the
system does not flatten contradictions into a clean story.

## Known limitations

- **Lexicon-based signalling** is high-precision but not exhaustive; sarcasm,
  code-switching, and heavy emoji usage are hard.
- **Synthetic benchmark.** The bundled labeled set is generated to exercise the
  pipeline; it is not a human-annotated gold standard. Real-world accuracy
  requires human labels (see `eval/README.md` for how to add them).
- **Two-party only.** Group chats are out of scope by design.
- **Cultural skew.** Lexicons are Chinese-first with English support; other
  languages need their own lexicons.

## Reproducing results

The core is deterministic: the same input yields byte-identical `Assessment`
JSON (modulo `generated_at`, which golden tests strip). The benchmark regenerates
its dataset from a fixed seed, so macro-F1 and MAE are stable across runs.
