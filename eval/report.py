"""Report serialisation and the baseline leaderboard.

Two responsibilities, both file-oriented:

``write_report(report, path, fmt=...)``
    Persist one :class:`eval.harness.EvalReport` as Markdown or JSON. Kept
    separate from the harness so that reporting never changes evaluation
    semantics, and so tests can round-trip a report without a predictor.

``leaderboard(reports, out_path=None)``
    Rank several systems (baselines plus the real pipeline when it is
    available) on accuracy / macro-F1 / kappa / MAE, and optionally write the
    table to disk. This is the artefact a reviewer reads first.

Nothing here imports the analysis pipeline.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval import metrics
from eval.harness import EvalReport


def write_report(report: EvalReport, path: str | Path, fmt: str = "md") -> Path:
    """Write ``report`` to ``path`` in ``fmt`` ("md" or "json").

    Parent directories are created. The format is inferred from the
    extension when ``fmt`` is left at its default and the suffix is
    unambiguous.
    """
    target = Path(path)
    if fmt == "md" and target.suffix.lower() == ".json":
        fmt = "json"
    elif fmt == "json" and target.suffix.lower() in {".md", ".markdown"}:
        fmt = "md"

    target.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "md":
        target.write_text(report.to_markdown(), encoding="utf-8")
    elif fmt == "json":
        target.write_text(report.to_json() + "\n", encoding="utf-8")
    else:
        raise ValueError(f"unsupported fmt {fmt!r}; use 'md' or 'json'")
    return target


# --------------------------------------------------------------------------- #
# Leaderboard
# --------------------------------------------------------------------------- #


def _ranking_key(report: EvalReport) -> tuple[float, float]:
    """Sort key: macro-F1 first, accuracy as the tiebreaker.

    Macro-F1 leads because the dataset is deliberately balanced and a system
    that only nails the majority class should not outrank a better-rounded
    one. NaN sorts last.
    """
    mf1 = -1.0 if metrics.is_nan(report.macro_f1) else report.macro_f1
    acc = -1.0 if metrics.is_nan(report.accuracy) else report.accuracy
    return (mf1, acc)


def leaderboard(
    reports: Sequence[EvalReport],
    out_path: str | Path | None = None,
    *,
    title: str = "ERA benchmark leaderboard",
) -> str:
    """Render (and optionally write) a Markdown leaderboard.

    Rows are sorted best-first by macro-F1, then accuracy. The ``Δ macro-F1``
    column is the gap to the strongest row, so a reviewer sees at a glance how
    much the real system adds over the best baseline. Returns the Markdown.
    """
    if not reports:
        raise ValueError("leaderboard needs at least one report")

    ranked = sorted(reports, key=_ranking_key, reverse=True)
    best = _ranking_key(ranked[0])[0]

    lines: list[str] = [f"# {title}", ""]
    lines.append(f"Dataset: `{ranked[0].dataset_path}` ({ranked[0].n} examples)")
    lines.append("")
    lines.append(
        "| rank | system | accuracy | macro-F1 | Δ macro-F1 | kappa | MAE (mean) | errors |"
    )
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for rank, rep in enumerate(ranked, start=1):
        gap = "—" if metrics.is_nan(rep.macro_f1) else f"{rep.macro_f1 - best:+.3f}"
        lines.append(
            f"| {rank} | `{rep.predictor_name}` | {_fmt(rep.accuracy)} "
            f"| {_fmt(rep.macro_f1)} | {gap} | {_fmt(rep.kappa)} "
            f"| {_fmt(rep.mae_mean)} | {rep.n_errors}/{rep.n} |"
        )
    lines.append("")

    baseline_rows = [r for r in ranked if r.predictor_name.startswith("baseline:")]
    system_rows = [r for r in ranked if not r.predictor_name.startswith("baseline:")]
    if baseline_rows and system_rows:
        top_baseline = baseline_rows[0]
        top_system = system_rows[0]
        delta = top_system.macro_f1 - top_baseline.macro_f1
        verdict = "above" if delta > 0 else "at or below"
        lines.append(
            f"Best non-baseline system `{top_system.predictor_name}` is **{verdict}** "
            f"the strongest baseline `{top_baseline.predictor_name}` "
            f"by {abs(delta):.3f} macro-F1."
        )
        lines.append("")
    elif not system_rows:
        lines.append("_No non-baseline system evaluated yet; baselines only._")
        lines.append("")

    md = "\n".join(lines)
    if out_path is not None:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(md, encoding="utf-8")
    return md


def load_report(path: str | Path) -> dict[str, Any]:
    """Read a JSON report back into a plain dict (for leaderboard assembly)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fmt(value: float | None) -> str:
    if value is None or metrics.is_nan(value):
        return "n/a"
    return f"{value:.3f}"


# --------------------------------------------------------------------------- #
# CLI: assemble a leaderboard from a directory of JSON reports
# --------------------------------------------------------------------------- #


def _report_from_dict(data: dict[str, Any]) -> EvalReport:
    """Rebuild an ``EvalReport`` from its JSON form (NaN came back as null)."""

    def _num(value: Any) -> float:
        return metrics.NAN if value is None else float(value)

    acc_ci = data.get("accuracy_ci") or [None, None]
    f1_ci = data.get("macro_f1_ci") or [None, None]
    return EvalReport(
        predictor_name=str(data["predictor"]),
        dataset_path=str(data["dataset"]),
        n=int(data["n"]),
        labels=list(data["labels"]),
        accuracy=_num(data["accuracy"]),
        macro_f1=_num(data["macro_f1"]),
        kappa=_num(data.get("kappa")),
        per_label={
            label: {k: _num(v) for k, v in stats.items()}
            for label, stats in data.get("per_label", {}).items()
        },
        confusion=data.get("confusion", {}),
        mae={dim: _num(v) for dim, v in data.get("mae", {}).items()},
        mae_mean=_num(data.get("mae_mean")),
        accuracy_ci=(_num(acc_ci[0]), _num(acc_ci[1])),
        macro_f1_ci=(_num(f1_ci[0]), _num(f1_ci[1])),
        n_errors=int(data.get("n_errors", 0)),
        errors=list(data.get("errors", [])),
        metadata=dict(data.get("metadata", {})),
        generated_at=str(data.get("generated_at", "")),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Build ``leaderboard.md`` from every ``*.json`` report in a directory."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Assemble an ERA leaderboard from JSON reports.")
    parser.add_argument("--reports", default="eval/reports/", help="directory of *.json reports")
    parser.add_argument(
        "--out",
        default="eval/reports/comparison.md",
        help="output markdown path (distinct from eval.leaderboard's LEADERBOARD.md)",
    )
    args = parser.parse_args(argv)

    report_dir = Path(args.reports)
    reports: list[EvalReport] = []
    skipped: list[str] = []
    for path in sorted(report_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            skipped.append(path.name)
            continue
        # A report is an object with a "predictor" key; anything else in the
        # directory (e.g. a previously written leaderboard list) is not a report.
        if not isinstance(data, dict) or "predictor" not in data:
            skipped.append(path.name)
            continue
        reports.append(_report_from_dict(data))

    if skipped:
        print(f"skipped non-report files: {', '.join(skipped)}", file=sys.stderr)
    if not reports:
        print(f"no report JSON files in {report_dir}", file=sys.stderr)
        return 1
    md = leaderboard(reports, args.out)
    print(md)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["leaderboard", "load_report", "main", "write_report"]
