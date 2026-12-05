"""Golden regression: the four canonical fixtures must land on their intended
labels. This guards the end-to-end behaviour against silent drift in lexicons,
balance smoothing, or rule thresholds.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from era.pipeline import analyse_file

FIXTURES = Path(__file__).parents[1] / "fixtures"

# fixture filename -> expected main label
EXPECTED = {
    "sample_wechat_learning.txt": "学习搭子",
    "sample_qq_onesided.txt": "单向情绪承接",
    "sample_whatsapp_ambiguous.txt": "模糊暧昧",
    "sample_generic_colleague.txt": "礼貌合作",
}


@pytest.mark.parametrize("filename,expected", EXPECTED.items())
def test_fixture_label_is_stable(filename: str, expected: str) -> None:
    a = analyse_file(str(FIXTURES / filename))
    assert a.label.value == expected, (
        f"{filename}: expected {expected}, got {a.label.value} "
        f"(scores={ {d.value: s.value for d, s in a.scorecard.scores.items()} })"
    )


@pytest.mark.parametrize("filename", EXPECTED)
def test_fixture_assessment_is_wellformed(filename: str) -> None:
    a = analyse_file(str(FIXTURES / filename))
    assert len(a.scorecard.scores) == 5
    assert 0.0 <= a.overall_confidence <= 1.0
    assert a.verdict
    assert a.theory.narrative
    # JSON serialisation must not fail.
    assert a.to_json()
