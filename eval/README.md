# ERA Evaluation Layer

The benchmark for **ERA** — Evidence-grounded Relationship Assessment. It
answers one question with numbers: *given a chat transcript, how often does the
system pick the same relationship label a human would, and how far off are its
five scorecard dimensions?*

Everything in this directory is **stdlib-only** and **independent of the
analysis pipeline**. The harness never imports `era.ingest`, `era.features` or
`era.scoring` at module load, so it can be run, audited and trusted even while
the pipeline is being rewritten.

```
eval/
├── datasets/
│   ├── _generate.py      deterministic generator (seed = 20260501)
│   └── labeled.jsonl     42 labeled examples, 7 per label
├── metrics.py            pure metric functions (no deps)
├── harness.py            evaluate(predictor, dataset) -> EvalReport, plus CLI
├── baselines.py          majority / random / keyword-heuristic
├── report.py             md/json writers + leaderboard + CLI
└── README.md             this file
```

## 1. The dataset

`datasets/labeled.jsonl` — one JSON object per line:

```json
{"id": "ex_001", "label": "学习搭子", "modifiers": ["资源交换双向"],
 "notes": "why this label, in one sentence",
 "scores": {"交换失衡风险": 0, "双向主动性": 3, "情绪支持对等度": 4,
            "现实推进度": 3, "边界跨越度": 1},
 "transcript": "2026-03-08 22:02:00 | 林小满 | 要不要周末一起去图书馆刷高数\n…"}
```

**Composition.** 42 examples, **7 per label** across all six labels, so macro
averages are not swamped by a majority class. Each transcript is 15-60 messages
with timestamps, in one of three formats the project's parser handles (WeChat
`ts | name | text`, QQ `HH:MM name: text` with date headers, WhatsApp
`[d/m/Y, h:mm:ss AM] name: text`). Roughly two-thirds are Chinese, one-third
English.

**Construction.** `_generate.py` composes transcripts from label-specific
conversation blocks rather than writing 42 chats by hand. That buys three
things:

* *Behavioural consistency* — the 单向情绪承接 examples really do have one
  speaker carrying all initiation and support; they are not just labelled that
  way. A model cannot win by reading the label from a stray keyword.
* *Reproducibility* — same seed, same bytes. `--check` validates without
  writing.
* *Legibility* — adding an example means adding a block, not inventing a chat.

**Deliberate near-misses.** Several blocks are lexically close to a *neighbour*
label while structurally belonging to their own. A warm, praise-heavy but purely
work-focused exchange sits in 礼貌合作; a two-way deep-disclosure exchange sits
in 高信任朋友; an exclusive-sounding but perpetually-deflected invite sits in
模糊暧昧; a concrete, mutually-confirmed plan sits in 明显推进. This is what
stops the benchmark from being a keyword lookup.

**Known limitation — lexical leakage.** Because the generator draws from a
small fixed vocabulary, a keyword baseline can memorise the cue sets. The
`baseline:keyword` system currently scores *above* the deterministic pipeline
(see §5). Treat these numbers as a **regression and sanity harness**, not as an
estimate of real-world accuracy. A held-out, human-written test set is the
right next step; the generator is the scaffold that lets the harness be built
and trusted first.

## 2. Metrics

All in `metrics.py`, all pure, all stdlib.

| function | returns |
| --- | --- |
| `accuracy(gold, pred)` | exact-match rate |
| `confusion_matrix(gold, pred, labels)` | `{labels, matrix, n}`, rows = gold |
| `per_label_prf(gold, pred, labels)` | per label `{precision, recall, f1, support}` |
| `macro_f1(gold, pred, labels)` | unweighted mean F1 over all declared labels |
| `cohen_kappa(gold, pred, labels)` | chance-corrected agreement |
| `mae_scores(gold_list, pred_list, dims)` | mean absolute error per scorecard dimension |
| `bootstrap_ci(values, n, alpha, seed)` | percentile CI for a mean |
| `bootstrap_metric(gold, pred, metric, …)` | percentile CI for any paired metric (e.g. macro-F1) |

Conventions worth knowing:

* Label and dimension **order is caller-supplied**, so matrices are stable and
  diffable.
* Undefined values are `NaN`, rendered as `n/a` / `null`, never silently `0.0`.
  The exceptions are precision/recall/F1, which use `0.0` on an empty
  denominator (standard convention; keeps macro averages defined).
* `cohen_kappa` returns `0.0` when chance agreement is 1.0 (undefined case).
* Bootstrap is **seeded** (`random.Random`); same seed, same interval.

## 3. The harness

```python
from eval.harness import evaluate
report = evaluate(predictor, "eval/datasets/labeled.jsonl")
```

`predictor(text) -> Assessment | dict` is the only contract. Output is
normalised, so a pydantic `Assessment`, a `model_dump()`, a raw dict with a
`scorecard`, or a dict with `scores` all work — scores may be ints, floats or
`Score`-like objects, and are clamped to 0-5.

`EvalReport` carries accuracy, macro-F1, kappa, per-label PRF, the confusion
matrix, per-dimension MAE, bootstrap CIs for accuracy and macro-F1, and the
list of misclassified examples. Serialise it with `.to_dict()`, `.to_json()`,
`.to_markdown()`.

### CLI

```bash
# score a predictor given as module:function
PYTHONPATH=src python -m eval.harness \
    --predictor era.build:predict_chat \
    --dataset eval/datasets/labeled.jsonl \
    --out eval/reports/

# score a reference baseline
PYTHONPATH=src python -m eval.harness --baseline keyword --out eval/reports/

# with no --predictor, the CLI probes era.build / era.pipeline / era.api
PYTHONPATH=src python -m eval.harness --out eval/reports/
```

Import of the real pipeline is **lazy** and happens only on the CLI path. If no
predictor is found the CLI exits with a clear message rather than an
`ImportError`. When `--predictor` is passed, a missing module is a normal
import error — the CLI does not hide it.

## 4. Baselines

`baselines.py` — three floors, each a sanity check on a different property.

| baseline | what it proves |
| --- | --- |
| `MajorityBaseline` | nothing beats label skew. Floor for any classifier. |
| `RandomBaseline` | expected accuracy 1/6; gives "better than chance" a variance bar (seeded). |
| `KeywordHeuristicBaseline` | signal *presence*. If a learned system cannot beat a dozen documented regexes, something is wrong upstream. |

The keyword baseline parses turns, counts signature cues per label, scores each
label with a handful of documented rules (see the class docstring), and returns
the argmax plus rule-derived 0-5 dimensions. It is intentionally simple and
intentionally strong on these transcripts — see the leakage note in §1.

## 5. Reading the numbers

Current state (`eval/reports/comparison.md`, 42 examples):

| system | accuracy | macro-F1 | kappa | MAE (mean) |
| --- | ---: | ---: | ---: | ---: |
| baseline:keyword | 0.833 | 0.819 | 0.800 | 1.338 |
| era.build:predict_chat | 0.524 | 0.474 | 0.429 | 1.324 |
| baseline:random | 0.190 | 0.180 | 0.029 | 1.929 |
| baseline:majority | 0.167 | 0.048 | 0.000 | 1.295 |

How to read this:

* **The keyword baseline winning is a finding, not a bug.** It was written
  against the same cue vocabulary the generator uses. The honest conclusion is
  *"the dataset is too lexically easy"*, and the fix is a held-out human set —
  not suppressing the baseline.
* **MAE is comparable across systems** because it measures distance to the
  human scorecard, not agreement with a class. Read the whole column, not one
  comparison: the real system scores MAE **1.324**, the keyword baseline 1.34,
  but the *majority* baseline — which emits a constant scorecard and learns
  nothing — scores **1.295**, i.e. lower (better) than the real system. Comparing
  only against the keyword baseline (1.34) and calling 1.324 "matching" hides
  the comparison that matters. The honest statement is: *the real system's
  scorecard does not yet beat a constant predictor*, so its dimensions are not
  demonstrably informative and the label decision is not the only weak link.
  At n=42 the MAE gap (1.324 vs 1.295, ≈0.03) is also well inside the noise, so
  the supportable claim is only "not better than constant", not "worse".
* **CIs matter at n=42.** The real system's macro-F1 CI is roughly ±0.11. A
  difference smaller than that between two systems is not evidence.
* **Accuracy alone is the wrong leaderboard.** Labels are balanced here, so
  accuracy and macro-F1 agree; on a skewed real dataset, macro-F1 (which ranks
  first in `leaderboard()`) is the one to read.

## 6. Reproduce

```bash
cd <repo>
export PYTHONPATH=src

# 1. regenerate the dataset (deterministic)
.venv/Scripts/python.exe eval/datasets/_generate.py

# 2. verify shape and balance
.venv/Scripts/python.exe -c "import json,collections; \
rows=[json.loads(l) for l in open('eval/datasets/labeled.jsonl',encoding='utf-8')]; \
print(len(rows)); print(collections.Counter(r['label'] for r in rows))"

# 3. tests
.venv/Scripts/python.exe -m pytest tests/unit/test_eval.py -q

# 4. lint
.venv/Scripts/python.exe -m ruff check eval

# 5. reports + leaderboard
for b in majority random keyword; do
  .venv/Scripts/python.exe -m eval.harness --baseline "$b" --out eval/reports/
done
.venv/Scripts/python.exe -m eval.harness --out eval/reports/
.venv/Scripts/python.exe -m eval.report --reports eval/reports/ \
    --out eval/reports/comparison.md
```

## 7. Extending

> **Note on leaderboards.** `eval.leaderboard` (a separate module) writes
> `reports/LEADERBOARD.md`, while `python -m eval.report` writes
> `reports/comparison.md`. The two are intentionally different files: on
> case-insensitive filesystems (Windows/macOS) `LEADERBOARD.md` and
> `leaderboard.md` would be the same path, so the names are kept distinct.

* **Add an example** — append a block to the right list in `_generate.py`, rerun
  the generator; `validate()` enforces the size and balance contract.
* **Add a predictor** — anything callable `text -> Assessment | dict` works. Pass
  it to `evaluate()` directly, or expose `module:function` and use the CLI.
* **Add a metric** — put it in `metrics.py` as a pure function taking
  `(gold, pred, …)`; the harness wires it in next to the existing ones.
* **Add a baseline** — subclass `Baseline`, implement `predict`, add it to
  `default_baselines()` and the CLI's `--baseline` choices.
