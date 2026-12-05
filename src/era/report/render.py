"""Render an :class:`~era.schema.Assessment` to human-readable formats.

Formats
-------
* ``markdown`` — the two-layer report described in the skill (速判 / 关系标签 /
  理论映射 / 评分卡 / 证据摘录 / 建议动作)
* ``text`` — plain terminal output
* ``json`` — canonical serialisation (delegates to Assessment.to_json)

Rendering is deterministic and side-effect free. It never invents content: every
line traces to a field on the assessment.
"""

from __future__ import annotations

from era.schema import Assessment, Dimension, Score

_DIM_ORDER = [
    Dimension.MUTUAL_INITIATIVE,
    Dimension.EMOTIONAL_RECIPROCITY,
    Dimension.REAL_WORLD_PROGRESSION,
    Dimension.BOUNDARY_CROSSING,
    Dimension.EXCHANGE_IMBALANCE_RISK,
]


def _bar(value: int, width: int = 5) -> str:
    return "█" * value + "·" * (width - value)


def _fmt_ts(ts) -> str:
    return ts.strftime("%Y-%m-%d %H:%M") if ts else "??"


def render_markdown(a: Assessment) -> str:
    lines: list[str] = []
    lines.append("# 关系分析报告\n")

    # Layer 1: short verdict
    lines.append(f"**速判**: {a.verdict}\n")
    mods = f"（{'、'.join(m.value for m in a.modifiers)}）" if a.modifiers else ""
    lines.append(f"**关系标签**: `{a.label.value}`{mods}\n")
    if a.risk_note:
        lines.append(f"> ⚠️ {a.risk_note}\n")
    lines.append(f"_综合置信度: {a.overall_confidence:.0%} · 方法: {a.method}_\n")

    # Theory
    lines.append("## 理论映射\n")
    t = a.theory
    lines.append(
        f"- **三角理论**: 亲密 {t.intimacy}/5 · 激情 {t.passion}/5 · 承诺 {t.commitment}/5"
    )
    lines.append(
        f"- **社会交换**: 互惠 {t.reciprocity}/5 · 不对称 {t.asymmetry}/5 · "
        f"被索取风险 {t.extraction_risk}/5"
    )
    lines.append(f"\n{t.narrative}\n")

    # Scorecard
    lines.append("## 评分卡\n")
    lines.append("| 维度 | 分数 | 置信度 | 依据 |")
    lines.append("| --- | --- | --- | --- |")
    for d in _DIM_ORDER:
        s: Score = a.scorecard.scores[d]
        lines.append(
            f"| {d.value} | `{s.value}/5` {_bar(s.value)} | {s.confidence:.0%} | {s.rationale} |"
        )
    lines.append("")

    # Evidence
    lines.append("## 证据摘录\n")
    if not a.evidence:
        lines.append("_（无足够可引用证据）_\n")
    for e in a.evidence[:20]:
        lines.append(f"- `[{_fmt_ts(e.ts)}] {e.speaker.value}` 「{e.quote}」 → {e.why}")
    lines.append("")

    # Actions
    if a.recommended_actions:
        lines.append("## 建议动作\n")
        for act in a.recommended_actions:
            lines.append(f"- {act}")
        lines.append("")

    if a.caveats:
        lines.append("## 说明\n")
        for c in a.caveats:
            lines.append(f"- {c}")
        lines.append("")

    lines.append(f"\n---\n_来源: {a.source or '未知'} · schema {a.schema_version}_\n")
    return "\n".join(lines)


def render_text(a: Assessment) -> str:
    out: list[str] = []
    out.append("=" * 56)
    out.append(f"速判: {a.verdict}")
    mods = f" [{', '.join(m.value for m in a.modifiers)}]" if a.modifiers else ""
    out.append(f"标签: {a.label.value}{mods}   置信度: {a.overall_confidence:.0%}")
    if a.risk_note:
        out.append(f"风险: {a.risk_note}")
    out.append("-" * 56)
    t = a.theory
    out.append(f"三角: 亲密{t.intimacy} 激情{t.passion} 承诺{t.commitment}")
    out.append(f"交换: 互惠{t.reciprocity} 不对称{t.asymmetry} 索取风险{t.extraction_risk}")
    out.append("-" * 56)
    for d in _DIM_ORDER:
        s = a.scorecard.scores[d]
        out.append(f"{d.value:<8} {s.value}/5 {_bar(s.value)} ({s.confidence:.0%})")
    out.append("=" * 56)
    return "\n".join(out)


def render(a: Assessment, fmt: str = "markdown") -> str:
    if fmt in ("markdown", "md"):
        return render_markdown(a)
    if fmt == "text":
        return render_text(a)
    if fmt == "json":
        return a.to_json()
    raise ValueError(f"unknown report format: {fmt!r}")
