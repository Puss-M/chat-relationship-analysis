# Architecture

ERA is a **deterministic core with optional enrichment**. The layering is
deliberate: it is what makes the system testable, benchmarkable, and honest.

```
ingest ──► features ──► scoring ──► Assessment ──┬─► report (render only)
   (pure)     (pure)      (pure)     (immutable)  ├─► llm (additive, gated)
                                                  └─► eval (reads artifacts)
```

## Layers and contracts

| Layer | Module | Input | Output | Purity |
| --- | --- | --- | --- | --- |
| Ingest | `era.ingest` | raw text | `Chat` + `IngestReport` | pure |
| Features | `era.features` | `Chat` | `FeatureBundle` (43 keys + evidence) | pure |
| Scoring | `era.scoring` | features + chat | `Scorecard`, `TheoryMapping`, `Assessment` | pure |
| Pipeline | `era.pipeline` | text / file | `Assessment` | orchestration |
| Report | `era.report` | `Assessment` | markdown / text / json | pure |
| LLM | `era.llm` | `Assessment` + `Chat` + client | enriched `Assessment` | network (optional) |
| API | `era.api` | HTTP | JSON | thin over pipeline |
| Eval | `eval` | dataset + predictor | metrics report | pure |

## The data contract

Everything speaks `era.schema`. Key invariants enforced by Pydantic:

- `Chat.messages[i].turn == i` (contiguous indices — evidence can cite turns).
- `Scorecard` contains **all five** dimensions exactly once.
- A `Score.value` is an int in `0..5`; a float passed in is rounded.
- `Assessment.modifiers` ≤ 2, unique.
- `SCHEMA_VERSION` bumps on any breaking change to the model.

Because `Assessment` is fully serialisable and deterministic, it is diffable.
Golden tests (`tests/golden/`) pin the full output of the four fixtures.

## Feature keys

`era.config.FeatureKeys` is the single registry. Extractors must emit those
keys; the scorer may only read them. This prevents the classic drift where a
feature is renamed in one place and silently ignored in another. If a feature
cannot be computed (e.g. no timestamps), it is zeroed and the reason is appended
to `FeatureBundle.notes` — never dropped silently.

## Scoring

1. Each dimension function turns the feature dict into a continuous `0..1`
   "goodness/intensity" value plus a rationale.
2. `bucket()` maps `0..1` to `0..5` via `RUBRIC_BOUNDS` (half-open buckets).
3. `confidence_from_features()` scales confidence by transcript size and skip
   ratio — short or badly-parsed transcripts are marked less certain.
4. `assign_label()` is a documented decision tree over the five integer scores.
   It is the *only* place labels are chosen in the deterministic core.
5. `assemble_assessment()` composes the final `Assessment`, attaching evidence
   per dimension, a risk note (if imbalance ≥ 3), and allowed-vocabulary actions.

## Why a closed label set

Free-form labels are unmeasurable. A closed enum plus a documented decision tree
makes the output **evaluable** (macro-F1 over 6 classes) and **diffable** (golden
tests). The tree is intentionally conservative: ambiguity is reported as
ambiguity (`模糊暧昧`) rather than forced into a confident romantic verdict.

## Optional LLM layer

The LLM layer never mutates the deterministic core. It:

- receives an excerpt + the deterministic scores as a *hint*,
- must return strict JSON,
- may override the label only if its own confidence ≥ a gate *and* overrides are
  enabled,
- always records what it did as a caveat.

If anything goes wrong (no client, parse error, invalid evidence), the
deterministic assessment is returned unchanged with a status recorded. This is
why the benchmark can run entirely without a model.

## Extension points

- **New export format**: add `src/era/ingest/parsers/<fmt>.py`, implement `sniff`
  + `parse`, register in `registry.py`. Add a fixture and a parser test.
- **New feature**: add a key to `FeatureKeys`, emit it from an extractor, consume
  it in a dimension function. Add a test.
- **New dimension**: add to `Dimension`, update `Scorecard` validation, add a
  scoring function, bump `SCHEMA_VERSION`.
- **New baseline**: add to `eval/baselines.py`, wire into the leaderboard.
