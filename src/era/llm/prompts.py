"""Prompt construction for the qualitative analysis pass.

Prompts live here, not inline in the orchestrator, so they can be reviewed and
versioned independently of the plumbing. The rules encoded in
:data:`SYSTEM_PROMPT` are intentional product constraints, not politeness:

* strict JSON output (parsed by :func:`era.llm.base.extract_json`);
* no mental-health diagnosis, no manipulation coaching, no certainty claims;
* every claim must cite a quoted turn.

The transcript excerpt builder is deterministic and lossless in the small case;
it only truncates in the middle when the chat exceeds the character budget,
preserving both the opening and the most recent turns.
"""

from __future__ import annotations

from typing import Any

from era.schema import Chat, RelationshipLabel

__all__ = [
    "LABEL_VALUES",
    "SYSTEM_PROMPT",
    "build_analysis_prompt",
    "build_excerpt",
]

# Human-readable label vocabulary, derived from the enum so the prompt cannot
# drift from the schema.
LABEL_VALUES: tuple[str, ...] = tuple(label.value for label in RelationshipLabel)

SYSTEM_PROMPT = f"""\
You are a careful relationship analyst. You read a two-person chat transcript \
and produce a grounded qualitative assessment of the relationship pattern.

Hard rules — violating any of them makes your output unusable:
1. Output STRICT JSON only. No markdown, no commentary outside the JSON object. \
The output must parse as a single JSON object.
2. Never diagnose mental health, personality disorders, or any clinical \
condition. Never speculate about trauma, abuse, or illness.
3. Never give manipulative, deceptive, or coercive advice. Do not suggest \
tactics to "win", "trap", pressure, or mislead the other person.
4. Never claim certainty. Express judgements as observations with a confidence \
between 0 and 1. Hedging is expected; overconfidence is a defect.
5. Every substantive claim must be backed by an evidence item that quotes an \
actual message verbatim. If you cannot quote it, do not claim it.
6. Do not contradict the provided deterministic scores unless you cite evidence \
that justifies the disagreement. When in doubt, defer to the scores.
7. You observe one pair of speakers, "A" and "B". Do not assume genders, ages, \
or roles beyond what the transcript states.

Labels (choose exactly one, verbatim):
{", ".join(LABEL_VALUES)}

Respond with a JSON object matching exactly this schema:
{{
  "narrative": string,
  "label": one of the labels above,
  "modifiers": array of strings (at most 2),
  "confidence": number in [0, 1],
  "risks": array of strings,
  "caveats": array of strings,
  "evidence": array of {{"turn": integer, "quote": string, "why": string}}
}}
"""


def _render_line(turn: int, speaker: str, text: str) -> str:
    return f"[{turn}] {speaker}: {text}"


def build_excerpt(chat: Chat, max_chars: int = 6000) -> str:
    """Render a chat as ``[turn] Speaker: text`` lines, truncating in the middle.

    The excerpt is built from the head and the tail so the analyst sees both how
    the relationship opened and where it is now. A ``[...N turns omitted...]``
    marker records any gap, keeping the rendering honest.

    Args:
        chat: the transcript to render.
        max_chars: soft ceiling on the rendered length.

    Returns:
        The rendered excerpt. Never longer than roughly ``max_chars`` plus one
        marker line, and never empty when the chat has messages.
    """
    lines = [_render_line(m.turn, m.speaker.value, m.text) for m in chat.messages]
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full

    if not lines:
        return ""

    # Budget split: roughly 45% head, 45% tail, remainder for the marker.
    marker_budget = 40
    per_side = max((max_chars - marker_budget) // 2, 1)

    def take_from_start(budget: int) -> tuple[list[str], int]:
        taken: list[str] = []
        used = 0
        for line in lines:
            cost = len(line) + 1
            if used + cost > budget:
                break
            taken.append(line)
            used += cost
        return taken, used

    def take_from_end(budget: int) -> tuple[list[str], int]:
        taken: list[str] = []
        used = 0
        for line in reversed(lines):
            cost = len(line) + 1
            if used + cost > budget:
                break
            taken.append(line)
            used += cost
        taken.reverse()
        return taken, used

    head, _ = take_from_start(per_side)
    tail, _ = take_from_end(per_side)

    # Guarantee at least one line per side for tiny budgets.
    if not head:
        head = lines[:1]
    if not tail:
        tail = lines[-1:]

    head_count = len(head)
    tail_count = len(tail)
    omitted = len(lines) - head_count - tail_count
    if omitted <= 0:
        return full

    marker = f"[...{omitted} turns omitted...]"
    return "\n".join([*head, marker, *tail])


def build_analysis_prompt(transcript_excerpt: str, deterministic_hint: dict[str, Any]) -> str:
    """Build the user prompt asking for the strict-JSON qualitative assessment.

    Args:
        transcript_excerpt: output of :func:`build_excerpt`.
        deterministic_hint: deterministic scores/label, included so the model can
            agree, nuance, or (with cited evidence) disagree — never silently
            contradict.

    Returns:
        The user-turn prompt text.
    """
    hint_lines: list[str] = []
    for key, value in deterministic_hint.items():
        hint_lines.append(f"  - {key}: {value}")
    hint_block = "\n".join(hint_lines) if hint_lines else "  (no deterministic scores supplied)"

    return f"""\
Below are the deterministic scores produced by a separate, rule-based layer. \
Treat them as a strong prior. You may refine them qualitatively, but if you \
disagree with any score or the overall label you MUST justify it with a quoted \
evidence item. Otherwise defer to them.

DETERMINISTIC HINT
{hint_block}

TRANSCRIPT EXCERPT
<<<TRANSCRIPT
{transcript_excerpt}
TRANSCRIPT>>>

Produce the strict JSON assessment now. Requirements recap:
- "label" must be one of: {", ".join(LABEL_VALUES)}.
- "confidence" is a number in [0, 1]; be conservative.
- "modifiers" has at most 2 entries.
- Each "evidence" item must reference a real "turn" integer shown above and \
quote text that appears in that turn. Do not invent quotes.
- "narrative" is one short paragraph in plain language, no clinical claims.
- "risks" and "caveats" are short, concrete strings.
"""
