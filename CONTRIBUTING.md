# Contributing

## Setup

```bash
python -m venv .venv
. .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"
```

## Checks (must pass before a PR)

```bash
ruff check src eval tests
pytest -q --cov=src/era
era doctor                     # CLI smoke test
```

CI (`.github/workflows/ci.yml`) runs these on Python 3.10–3.12 across Ubuntu and
Windows, then regenerates the dataset and runs the benchmark.

## Where things live

See [`docs/architecture.md`](docs/architecture.md). In short:

- **Add an export format** → `src/era/ingest/parsers/<fmt>.py`, register in
  `ingest/registry.py`, add a fixture under `tests/fixtures/` and a parser test.
- **Add a feature** → key in `config.FeatureKeys`, emit it from an extractor in
  `features/extractors.py`, consume it in a dimension function. Keep the key
  documented; the scorer may only read registered keys.
- **Change a label rule** → `scoring/rules.py`. Update the module docstring's
  decision tree *and* `tests/unit/test_scoring.py` branch coverage.
- **Change the rubric** → `config.RUBRIC_BOUNDS`; rerun the benchmark and update
  the leaderboard.

## Invariants you must not break

1. The deterministic core stays pure — no I/O, no clock, no network in
   `ingest` / `features` / `scoring`.
2. Every non-trivial score cites evidence; do not emit a score with no rationale.
3. `SCHEMA_VERSION` bumps on any breaking change to `schema.py`.
4. The four golden fixtures (`tests/golden/`) must keep their labels. If a rule
   change legitimately moves one, update the golden expectation *and* explain why
   in the commit message.

## Benchmark discipline

The bundled dataset is synthetic and template-generated, and the `keyword`
baseline shares its lexicon (see `eval/README.md`). Do **not** tune rules until
the whole synthetic set is memorised — that is overfitting. Improve features
that are principled (robust to language variation), and report the leaderboard
honestly. A human-labeled held-out set is the right next step for real numbers.
