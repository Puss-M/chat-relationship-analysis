"""Classification and scorecard metrics for ERA.

Everything here is pure stdlib and free of project imports: the evaluation
layer must stay auditable, reproducible and runnable even while the analysis
pipeline is being rewritten. Counts are integer, rates are float in [0, 1],
and every division guards against an empty denominator.

Conventions
-----------
* ``gold`` and ``pred`` are equal-length sequences of label strings.
* Label order is always caller-supplied (``labels``) so that confusion
  matrices and macro averages have a stable orientation and are diffable.
* Undefined values are returned as ``float("nan")`` so callers can render
  them as "n/a" instead of silently seeing 0.0.
* Bootstrap helpers use a seeded ``random.Random``; same seed, same numbers.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

# Mirrors ``era.schema.RelationshipLabel`` value order. Duplicated on purpose:
# the eval layer must not import the pipeline it is measuring, and a unit test
# asserts the two stay identical.
DEFAULT_LABELS: tuple[str, ...] = (
    "学习搭子",
    "高信任朋友",
    "礼貌合作",
    "单向情绪承接",
    "模糊暧昧",
    "明显推进",
)

# Mirrors ``era.schema.Dimension`` value order, same rationale as above.
DEFAULT_DIMENSIONS: tuple[str, ...] = (
    "双向主动性",
    "情绪支持对等度",
    "现实推进度",
    "边界跨越度",
    "交换失衡风险",
)

NAN = float("nan")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _check_aligned(gold: Sequence[object], pred: Sequence[object]) -> None:
    if len(gold) != len(pred):
        raise ValueError(f"gold and pred differ in length: {len(gold)} != {len(pred)}")


def _div(num: float, den: float) -> float:
    """Safe division: 0/0 is 0.0, not an exception."""
    return float(num) / float(den) if den else 0.0


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted sequence."""
    if not sorted_values:
        return NAN
    if q <= 0.0:
        return float(sorted_values[0])
    if q >= 1.0:
        return float(sorted_values[-1])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def is_nan(value: float) -> bool:
    """True for NaN, tolerating None as used by JSON round-trips."""
    return value is None or (isinstance(value, float) and math.isnan(value))


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #


def confusion_matrix(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, object]:
    """Return the confusion matrix with rows=gold, columns=predicted.

    The result is ``{"labels": [...], "matrix": [[int, ...], ...], "n": int}``.
    Matrix entry ``[i][j]`` counts examples whose gold label is ``labels[i]``
    and prediction is ``labels[j]``. Labels outside ``labels`` are an error
    rather than being silently dropped.
    """
    _check_aligned(gold, pred)
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for g, p in zip(gold, pred, strict=False):
        if g not in index:
            raise ValueError(f"gold label not in declared labels: {g!r}")
        if p not in index:
            raise ValueError(f"predicted label not in declared labels: {p!r}")
        matrix[index[g]][index[p]] += 1
    return {"labels": list(labels), "matrix": matrix, "n": len(gold)}


def per_label_prf(
    gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Per-label precision / recall / F1 / support.

    Support is the number of gold examples for the label. Precision and recall
    use 0.0 when their denominator is zero (the usual convention when a label
    never appears or is never predicted), so macro averages stay defined.
    """
    _check_aligned(gold, pred)
    counts: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for label in labels
    }
    index = set(labels)
    for g, p in zip(gold, pred, strict=False):
        if g not in index or p not in index:
            raise ValueError(f"label outside declared set: gold={g!r} pred={p!r}")
        counts[g]["support"] += 1
        if g == p:
            counts[g]["tp"] += 1
        else:
            counts[g]["fn"] += 1
            counts[p]["fp"] += 1

    out: dict[str, dict[str, float]] = {}
    for label in labels:
        c = counts[label]
        precision = _div(c["tp"], c["tp"] + c["fp"])
        recall = _div(c["tp"], c["tp"] + c["fn"])
        f1 = _div(2 * precision * recall, precision + recall)
        out[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(c["support"]),
        }
    return out


def accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Fraction of exact label matches. Empty input yields 0.0."""
    _check_aligned(gold, pred)
    if not gold:
        return 0.0
    return _div(sum(1 for g, p in zip(gold, pred, strict=False) if g == p), len(gold))


def macro_f1(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float:
    """Unweighted mean of per-label F1 over all declared labels.

    Labels with zero support still contribute 0.0, matching the standard
    macro definition and keeping the number comparable across datasets that
    gain or lose rare classes.
    """
    prf = per_label_prf(gold, pred, labels)
    if not labels:
        return 0.0
    return sum(prf[label]["f1"] for label in labels) / len(labels)


def cohen_kappa(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> float:
    """Cohen's kappa for two label assignments.

    ``pe`` is the chance agreement implied by the two marginal distributions.
    When chance agreement is 1.0 (everything in one class, identically) kappa
    is undefined; we return 0.0 so downstream tables stay numeric.
    """
    _check_aligned(gold, pred)
    if not gold:
        return 0.0
    n = len(gold)
    po = accuracy(gold, pred)
    gold_counts: dict[str, int] = dict.fromkeys(labels, 0)
    pred_counts: dict[str, int] = dict.fromkeys(labels, 0)
    for g in gold:
        gold_counts[g] = gold_counts.get(g, 0) + 1
    for p in pred:
        pred_counts[p] = pred_counts.get(p, 0) + 1
    pe = sum((gold_counts[label] / n) * (pred_counts[label] / n) for label in labels)
    if math.isclose(pe, 1.0):
        return 0.0
    return (po - pe) / (1.0 - pe)


# --------------------------------------------------------------------------- #
# Scorecard (regression) metrics
# --------------------------------------------------------------------------- #


def _score_value(raw: object) -> float | None:
    """Read a numeric score out of int/float/Score-like/dict shapes."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    inner = getattr(raw, "value", None)
    if isinstance(inner, (int, float)) and not isinstance(inner, bool):
        return float(inner)
    if isinstance(raw, dict):
        return _score_value(raw.get("value"))
    return None


def mae_scores(
    gold_list: Sequence[dict[str, object]],
    pred_list: Sequence[dict[str, object]],
    dimensions: Sequence[str] | None = None,
) -> dict[str, float]:
    """Mean absolute error per scorecard dimension.

    ``gold_list`` and ``pred_list`` are equal-length lists of dimension->score
    mappings (ints or Score objects). A pair only counts when both sides carry
    a numeric value for that dimension; dimensions with no usable pair come
    back as NaN rather than 0.0.
    """
    _check_aligned(gold_list, pred_list)
    dims = tuple(dimensions) if dimensions is not None else DEFAULT_DIMENSIONS
    sums = dict.fromkeys(dims, 0.0)
    counts = dict.fromkeys(dims, 0)
    for gold, pred in zip(gold_list, pred_list, strict=False):
        for dim in dims:
            g = _score_value(gold.get(dim) if isinstance(gold, dict) else None)
            p = _score_value(pred.get(dim) if isinstance(pred, dict) else None)
            if g is None or p is None:
                continue
            sums[dim] += abs(g - p)
            counts[dim] += 1
    return {dim: (sums[dim] / counts[dim] if counts[dim] else NAN) for dim in dims}


def mae_mean(mae: dict[str, float]) -> float:
    """Mean of the per-dimension MAEs, skipping dimensions with no data."""
    values = [v for v in mae.values() if not is_nan(v)]
    return sum(values) / len(values) if values else NAN


# --------------------------------------------------------------------------- #
# Bootstrap uncertainty
# --------------------------------------------------------------------------- #


def bootstrap_ci(
    values: Sequence[float], n: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of ``values``.

    Use it on per-example 0/1 correctness (accuracy) or on any per-example
    scalar. ``n`` resamples of the full size are drawn with replacement from a
    seeded RNG; the interval is the ``[alpha/2, 1-alpha/2]`` percentile range.
    """
    vals = [float(v) for v in values]
    if not vals:
        return (NAN, NAN)
    rng = random.Random(seed)
    k = len(vals)
    means: list[float] = []
    for _ in range(max(1, n)):
        total = 0.0
        for _ in range(k):
            total += vals[rng.randrange(k)]
        means.append(total / k)
    means.sort()
    return (_quantile(means, alpha / 2.0), _quantile(means, 1.0 - alpha / 2.0))


def bootstrap_metric(
    gold: Sequence[str],
    pred: Sequence[str],
    metric: Callable[[Sequence[str], Sequence[str]], float],
    n: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for an arbitrary paired metric.

    ``metric`` must accept the (resampled) gold/pred sequences and return a
    scalar. Use ``functools.partial(macro_f1, labels=labels)`` for macro-F1.
    """
    _check_aligned(gold, pred)
    if not gold:
        return (NAN, NAN)
    rng = random.Random(seed)
    k = len(gold)
    stats: list[float] = []
    for _ in range(max(1, n)):
        idx = [rng.randrange(k) for _ in range(k)]
        stats.append(float(metric([gold[i] for i in idx], [pred[i] for i in idx])))
    stats.sort()
    return (_quantile(stats, alpha / 2.0), _quantile(stats, 1.0 - alpha / 2.0))


__all__ = [
    "DEFAULT_DIMENSIONS",
    "DEFAULT_LABELS",
    "accuracy",
    "bootstrap_ci",
    "bootstrap_metric",
    "cohen_kappa",
    "confusion_matrix",
    "is_nan",
    "macro_f1",
    "mae_mean",
    "mae_scores",
    "per_label_prf",
]
