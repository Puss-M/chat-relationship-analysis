"""Evaluation harness: run a predictor over the labeled dataset and score it.

The harness is the seam between "the pipeline" and "the benchmark". It takes
any callable ``predictor(text) -> Assessment | dict``, so the real deterministic
pipeline, an LLM variant, or a toy lambda in a unit test are all evaluated the
same way — same dataset, same metrics, same report.

Import discipline
-----------------
The pipeline modules (``era.ingest``/``features``/``scoring``) are *not*
imported here at module scope. They are loaded lazily, and only in the CLI
path, so that:

* importing ``eval.harness`` never fails while those modules are mid-write;
* unit tests can drive the harness with an injected predictor and zero
  project dependencies.

CLI::

    PYTHONPATH=src python -m eval.harness \\
        --predictor era.build:predict_chat \\
        --dataset eval/datasets/labeled.jsonl \\
        --out eval/reports/
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from eval import metrics

# The predictor contract. A Protocol documents it without forcing imports.
Prediction = dict[str, Any]


class Predictor(Protocol):
    """Anything that maps a transcript to ``{"label": str, "scores": {...}}``."""

    def __call__(self, transcript: str) -> AssessmentLike: ...


AssessmentLike = Any  # era.schema.Assessment or a plain dict


# --------------------------------------------------------------------------- #
# Normalisation: tolerate Assessment objects, pydantic enums-ish, plain dicts
# --------------------------------------------------------------------------- #


def _as_label_string(value: Any) -> str:
    """Coerce an enum / str / obj with ``.value`` into the bare label string."""
    if isinstance(value, str):
        return value
    inner = getattr(value, "value", None)
    if isinstance(inner, str):
        return inner
    return str(value)


def normalise_prediction(raw: Any) -> Prediction:
    """Turn an Assessment, a model dump, or a dict into a plain prediction dict.

    Output shape: ``{"label": str, "scores": {dimension: int}, "modifiers": [...]}``.
    Dimensions are keyed by Chinese dimension names to match the dataset. A
    ``Scorecard`` (dict[Dimension, Score]) is accepted and flattened.
    """
    if raw is None:
        raise ValueError("predictor returned None")

    if isinstance(raw, dict):
        obj = raw
    elif hasattr(raw, "model_dump"):
        obj = raw.model_dump()
    elif hasattr(raw, "dict"):
        obj = raw.dict()  # pydantic v1 fallback
    else:
        raise TypeError(f"cannot normalise prediction of type {type(raw)!r}")

    label = _as_label_string(obj.get("label", ""))
    if not label:
        raise ValueError(f"prediction missing 'label': {obj!r}")

    scores: dict[str, int] = {}
    raw_scores = obj.get("scores")
    if raw_scores is None and "scorecard" in obj:
        sc = obj["scorecard"]
        raw_scores = sc.get("scores") if isinstance(sc, dict) else getattr(sc, "scores", None)
    if isinstance(raw_scores, dict):
        for key, value in raw_scores.items():
            dim = _as_label_string(key)
            scores[dim] = _coerce_score(value)

    modifiers = [
        _as_label_string(m) for m in (obj.get("modifiers") or [])
    ]
    return {"label": label, "scores": scores, "modifiers": modifiers}


def _coerce_score(value: Any) -> int:
    """Read an int 0-5 from an int, float or Score-like object."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a score")
    if isinstance(value, (int, float)):
        return max(0, min(5, int(round(value))))
    inner = getattr(value, "value", None)
    if isinstance(inner, (int, float)) and not isinstance(inner, bool):
        return max(0, min(5, int(round(inner))))
    if isinstance(value, dict) and "value" in value:
        return _coerce_score(value["value"])
    raise ValueError(f"cannot read score from {value!r}")


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DatasetRow:
    id: str
    label: str
    modifiers: tuple[str, ...]
    scores: dict[str, int]
    transcript: str
    notes: str = ""


def load_dataset(path: str | Path, *, limit: int | None = None) -> list[DatasetRow]:
    """Read a JSONL labeled dataset. Blank lines are skipped."""
    rows: list[DatasetRow] = []
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - corrupt file
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            rows.append(
                DatasetRow(
                    id=str(obj["id"]),
                    label=str(obj["label"]),
                    modifiers=tuple(obj.get("modifiers", [])),
                    scores={str(k): int(v) for k, v in obj.get("scores", {}).items()},
                    transcript=str(obj["transcript"]),
                    notes=str(obj.get("notes", "")),
                )
            )
    if limit is not None:
        rows = rows[:limit]
    return rows


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


@dataclass
class EvalReport:
    """Everything one evaluation run produced, serialisable three ways."""

    predictor_name: str
    dataset_path: str
    n: int
    labels: list[str]
    accuracy: float
    macro_f1: float
    kappa: float
    per_label: dict[str, dict[str, float]]
    confusion: dict[str, object]
    mae: dict[str, float]
    mae_mean: float
    accuracy_ci: tuple[float, float]
    macro_f1_ci: tuple[float, float]
    n_errors: int
    errors: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    generated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict; NaN becomes ``null`` so strict JSON parsers accept it."""
        return {
            "predictor": self.predictor_name,
            "dataset": self.dataset_path,
            "generated_at": self.generated_at,
            "n": self.n,
            "labels": self.labels,
            "accuracy": _finite(self.accuracy),
            "accuracy_ci": [_finite(self.accuracy_ci[0]), _finite(self.accuracy_ci[1])],
            "macro_f1": _finite(self.macro_f1),
            "macro_f1_ci": [_finite(self.macro_f1_ci[0]), _finite(self.macro_f1_ci[1])],
            "kappa": _finite(self.kappa),
            "per_label": {
                label: {k: _finite(v) for k, v in stats.items()}
                for label, stats in self.per_label.items()
            },
            "confusion": self.confusion,
            "mae": {dim: _finite(v) for dim, v in self.mae.items()},
            "mae_mean": _finite(self.mae_mean),
            "n_errors": self.n_errors,
            "errors": self.errors,
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def to_markdown(self) -> str:
        """Human-readable report: headline numbers, per-label table, errors."""
        lines: list[str] = []
        lines.append(f"# Evaluation: `{self.predictor_name}`")
        lines.append("")
        lines.append(f"- Dataset: `{self.dataset_path}`  ({self.n} examples)")
        if self.generated_at:
            lines.append(f"- Run at: {self.generated_at}")
        lines.append("")
        lines.append("## Headline")
        lines.append("")
        lines.append("| metric | value | 95% CI |")
        lines.append("| --- | ---: | --- |")
        lines.append(
            f"| accuracy | {_fmt(self.accuracy)} | "
            f"[{_fmt(self.accuracy_ci[0])}, {_fmt(self.accuracy_ci[1])}] |"
        )
        lines.append(
            f"| macro-F1 | {_fmt(self.macro_f1)} | "
            f"[{_fmt(self.macro_f1_ci[0])}, {_fmt(self.macro_f1_ci[1])}] |"
        )
        lines.append(f"| Cohen's kappa | {_fmt(self.kappa)} | — |")
        lines.append(f"| MAE (mean of 5 dims) | {_fmt(self.mae_mean)} | — |")
        lines.append("")
        lines.append("## Per-label precision / recall / F1")
        lines.append("")
        lines.append("| label | precision | recall | F1 | support |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for label in self.labels:
            stats = self.per_label.get(label, {})
            lines.append(
                f"| {label} | {_fmt(stats.get('precision', 0.0))} "
                f"| {_fmt(stats.get('recall', 0.0))} | {_fmt(stats.get('f1', 0.0))} "
                f"| {int(stats.get('support', 0))} |"
            )
        lines.append("")
        lines.append("## Scorecard MAE per dimension")
        lines.append("")
        lines.append("| dimension | MAE |")
        lines.append("| --- | ---: |")
        for dim, value in self.mae.items():
            lines.append(f"| {dim} | {_fmt(value)} |")
        lines.append("")
        lines.append("## Confusion matrix (rows = gold, cols = predicted)")
        lines.append("")
        cm = self.confusion
        labels = list(cm.get("labels", self.labels))  # type: ignore[union-attr]
        matrix = cm.get("matrix", [])  # type: ignore[union-attr]
        header = "| gold \\ pred | " + " | ".join(labels) + " |"
        lines.append(header)
        lines.append("| --- | " + " | ".join("---:" for _ in labels) + " |")
        for label, row in zip(labels, matrix, strict=False):
            lines.append(f"| {label} | " + " | ".join(str(c) for c in row) + " |")
        lines.append("")
        if self.errors:
            lines.append(f"## Errors ({self.n_errors} of {self.n})")
            lines.append("")
            lines.append("| id | gold | predicted |")
            lines.append("| --- | --- | --- |")
            for err in self.errors[:50]:
                lines.append(f"| {err['id']} | {err['gold']} | {err['pred']} |")
            if self.n_errors > 50:
                lines.append(f"| … | ({self.n_errors - 50} more) | |")
            lines.append("")
        return "\n".join(lines)


def _finite(value: float) -> float | None:
    return None if metrics.is_nan(value) else float(value)


def _fmt(value: float | None) -> str:
    if value is None or metrics.is_nan(value):
        return "n/a"
    return f"{value:.3f}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# Core evaluate()
# --------------------------------------------------------------------------- #


def evaluate(
    predictor: Callable[[str], AssessmentLike],
    dataset_path: str | Path,
    *,
    limit: int | None = None,
    labels: Sequence[str] | None = None,
    dimensions: Sequence[str] | None = None,
    bootstrap_n: int = 1000,
    seed: int = 0,
    predictor_name: str | None = None,
) -> EvalReport:
    """Run ``predictor`` over the dataset and compute the full metric bundle.

    Parameters
    ----------
    predictor:
        ``text -> Assessment | dict``. Its output is normalised, so pydantic
        models and plain dicts both work.
    dataset_path:
        Path to a JSONL file in the format of ``eval/datasets/labeled.jsonl``.
    limit:
        Evaluate only the first N rows (useful for smoke tests).
    labels / dimensions:
        Override the label/dimension vocabulary; defaults mirror the schema.
    predictor_name:
        Label for the report; defaults to ``type(predictor).__name__``.

    Raises
    ------
    ValueError
        If a prediction is missing a label or the dataset is empty.
    """
    rows = load_dataset(dataset_path, limit=limit)
    if not rows:
        raise ValueError(f"dataset is empty: {dataset_path}")

    label_order = list(labels) if labels is not None else list(metrics.DEFAULT_LABELS)
    dim_order = list(dimensions) if dimensions is not None else list(metrics.DEFAULT_DIMENSIONS)

    gold: list[str] = []
    pred: list[str] = []
    gold_scores: list[dict[str, object]] = []
    pred_scores: list[dict[str, object]] = []
    errors: list[dict[str, Any]] = []

    for row in rows:
        raw = predictor(row.transcript)
        norm = normalise_prediction(raw)
        gold.append(row.label)
        pred.append(norm["label"])
        gold_scores.append(row.scores)
        pred_scores.append(norm["scores"])
        if row.label != norm["label"]:
            errors.append({"id": row.id, "gold": row.label, "pred": norm["label"]})

    correct = [1.0 if g == p else 0.0 for g, p in zip(gold, pred, strict=False)]
    acc = metrics.accuracy(gold, pred)
    mf1 = metrics.macro_f1(gold, pred, label_order)
    kappa = metrics.cohen_kappa(gold, pred, label_order)
    per_label = metrics.per_label_prf(gold, pred, label_order)
    cm = metrics.confusion_matrix(gold, pred, label_order)
    mae = metrics.mae_scores(gold_scores, pred_scores, dim_order)
    mae_mean = metrics.mae_mean(mae)

    acc_ci = metrics.bootstrap_ci(correct, n=bootstrap_n, seed=seed)
    f1_ci = metrics.bootstrap_metric(
        gold,
        pred,
        functools.partial(metrics.macro_f1, labels=label_order),
        n=bootstrap_n,
        seed=seed,
    )

    return EvalReport(
        predictor_name=predictor_name or getattr(predictor, "__name__", type(predictor).__name__),
        dataset_path=str(dataset_path),
        n=len(rows),
        labels=label_order,
        accuracy=acc,
        macro_f1=mf1,
        kappa=kappa,
        per_label=per_label,
        confusion=cm,
        mae=mae,
        mae_mean=mae_mean,
        accuracy_ci=acc_ci,
        macro_f1_ci=f1_ci,
        n_errors=len(errors),
        errors=errors,
        metadata={
            "limit": limit,
            "bootstrap_n": bootstrap_n,
            "seed": seed,
            "dimensions": dim_order,
        },
        generated_at=_now_iso(),
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _load_target(spec: str) -> Callable[[str], AssessmentLike]:
    """Resolve ``module:attr`` into a callable. Import is lazy by design."""
    if ":" not in spec:
        raise SystemExit(f"--predictor must look like 'module:function', got {spec!r}")
    module_name, attr = spec.split(":", 1)
    module = importlib.import_module(module_name)
    target: Any = module
    for part in attr.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise SystemExit(f"{spec!r} did not resolve to a callable")
    return target


def resolve_default_predictor() -> str:
    """Best-effort discovery of the real pipeline entry point.

    The pipeline is built in parallel, so we probe a short list of plausible
    ``module:function`` targets and return the first that imports cleanly.
    The caller can always override with ``--predictor``.
    """
    candidates = (
        "era.build:predict_chat",
        "era.pipeline:predict",
        "era.api:predict_chat",
    )
    for spec in candidates:
        module_name, _, attr = spec.partition(":")
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        obj: Any = module
        for part in attr.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if callable(obj):
            return spec
    raise SystemExit(
        "no real predictor found (tried era.build, era.pipeline, era.api). "
        "Pass --predictor module:function explicitly, or run a baseline with "
        "--baseline."
    )


def _baseline_predictor(name: str, dataset_path: str | Path) -> Callable[[str], AssessmentLike]:
    """Build a baseline callable, fitted on the dataset's gold labels."""
    from eval.baselines import (
        KeywordHeuristicBaseline,
        MajorityBaseline,
        RandomBaseline,
    )

    rows = load_dataset(dataset_path)
    if name == "majority":
        return MajorityBaseline([r.label for r in rows]).predict
    if name == "random":
        return RandomBaseline(seed=0).predict
    if name in {"keyword", "keyword-heuristic"}:
        return KeywordHeuristicBaseline().predict
    raise SystemExit(f"unknown baseline {name!r}; choose majority|random|keyword")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the ERA evaluation harness.")
    parser.add_argument("--predictor", help="module:function, e.g. era.build:predict_chat")
    parser.add_argument(
        "--baseline",
        choices=("majority", "random", "keyword"),
        help="evaluate a reference baseline instead of the real system",
    )
    parser.add_argument(
        "--dataset", default="eval/datasets/labeled.jsonl", help="path to labeled JSONL"
    )
    parser.add_argument("--out", default="eval/reports/", help="directory for report files")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N rows")
    parser.add_argument("--name", default=None, help="display name for the report")
    parser.add_argument(
        "--min-macro-f1",
        type=float,
        default=None,
        metavar="X",
        help=(
            "exit non-zero if macro-F1 is below X. Without this the harness prints a "
            "score and always exits 0, so a regression cannot fail CI."
        ),
    )
    args = parser.parse_args(argv)

    if args.predictor and args.baseline:
        parser.error("pass only one of --predictor / --baseline")

    if args.baseline:
        predictor = _baseline_predictor(args.baseline, args.dataset)
        name = args.name or f"baseline:{args.baseline}"
    elif args.predictor:
        predictor = _load_target(args.predictor)
        name = args.name or args.predictor
    else:
        spec = resolve_default_predictor()
        predictor = _load_target(spec)
        name = args.name or spec

    report = evaluate(predictor, args.dataset, limit=args.limit, predictor_name=name)

    from eval.report import write_report

    slug = name.replace(":", "_").replace("/", "_").replace(".", "_")
    out_dir = Path(args.out)
    md_path = write_report(report, out_dir / f"{slug}.md", fmt="md")
    json_path = write_report(report, out_dir / f"{slug}.json", fmt="json")

    print(report.to_markdown())
    print(f"\nwrote {md_path}")
    print(f"wrote {json_path}")

    if args.min_macro_f1 is not None:
        score = report.macro_f1
        if metrics.is_nan(score):
            print(
                f"FAIL: macro-F1 is NaN, cannot satisfy --min-macro-f1 {args.min_macro_f1}",
                file=sys.stderr,
            )
            return 1
        if score < args.min_macro_f1:
            print(
                f"FAIL: macro-F1 {score:.3f} < required {args.min_macro_f1:.3f}",
                file=sys.stderr,
            )
            return 1
        print(f"OK: macro-F1 {score:.3f} >= required {args.min_macro_f1:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
