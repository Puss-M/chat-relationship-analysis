"""Build a leaderboard across all evaluation reports in ``eval/reports/``.

Each ``*.json`` report produced by :mod:`eval.harness` is read and its headline
metrics are tabulated, sorted by macro-F1. This is the single artifact to cite
when reporting benchmark numbers.

Usage::

    PYTHONPATH=src python -m eval.leaderboard
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORTS_DIR = Path(__file__).parent / "reports"
OUT_MD = REPORTS_DIR / "LEADERBOARD.md"
OUT_JSON = REPORTS_DIR / "leaderboard.json"

# Provenance notes shown under the table. Kept here so the caveats travel with
# the numbers and cannot be lost when the report is copy-pasted.
NOTES = (
    "The dataset is **synthetic and template-generated** "
    "(`eval/datasets/_generate.py`). The `keyword` baseline reads the same lexicon "
    "used to generate the examples (`era.config.LEXICONS`), so it has an unfair, "
    "**shared-source advantage** — it is a sanity check on separability, not a "
    "strong baseline to beat. The real system scores below it here; treat the "
    "absolute numbers as an end-to-end pipeline smoke test and a harness for "
    "future human-labeled data, not as a real-world accuracy claim.",
    "The metrics that matter for engineering quality are reproducibility "
    "(the deterministic core is byte-stable), evidence grounding (every score "
    "cites turns), and the fact that the pipeline runs without any LLM/network.",
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in sorted(REPORTS_DIR.glob("*.json")):
        if f.name == OUT_JSON.name:
            continue
        try:
            d = _load(f)
        except json.JSONDecodeError:
            continue
        if "macro_f1" not in d:
            continue
        rows.append(
            {
                "predictor": d.get("predictor", f.stem),
                "accuracy": d.get("accuracy"),
                "macro_f1": d.get("macro_f1"),
                "kappa": d.get("kappa"),
                "mae_mean": d.get("mae_mean"),
                "n": d.get("n"),
            }
        )
    rows.sort(key=lambda r: (-(r["macro_f1"] or 0), -(r["accuracy"] or 0)))
    return rows


def render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["# Benchmark leaderboard\n"]
    if not rows:
        lines.append("_no reports found; run `python -m eval.harness ...` first_\n")
        return "\n".join(lines)
    lines.append("| rank | predictor | accuracy | macro-F1 | Cohen κ | MAE (mean) | n |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for i, r in enumerate(rows, 1):
        def fmt(x: Any, nd: int = 3) -> str:
            return "—" if x is None else f"{x:.{nd}f}"

        lines.append(
            f"| {i} | `{r['predictor']}` | {fmt(r['accuracy'])} | "
            f"{fmt(r['macro_f1'])} | {fmt(r['kappa'])} | {fmt(r['mae_mean'])} | {r['n']} |"
        )
    lines.append("\n## How to read these numbers\n")
    for note in NOTES:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    rows = build()
    REPORTS_DIR.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(rows), encoding="utf-8")
    print(render_markdown(rows))
    print(f"wrote {OUT_MD} and {OUT_JSON}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
