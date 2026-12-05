"""Unit tests for the evaluation layer.

These tests are deliberately dependency-free: they import only ``eval.*`` and
the stdlib, and drive the harness through a toy predictor so that a
half-written pipeline cannot make the benchmark tests fail.
"""

from __future__ import annotations

import json

import pytest

from eval import metrics
from eval.baselines import (
    KeywordHeuristicBaseline,
    MajorityBaseline,
    RandomBaseline,
    parse_turns,
)
from eval.harness import EvalReport, evaluate, load_dataset, normalise_prediction
from eval.report import leaderboard, write_report

LABELS = ["A", "B", "C"]

# gold/pred pair with hand-computed metrics (see the comments for the maths).
GOLD = ["A", "A", "B", "C"]
PRED = ["A", "B", "B", "C"]


# --------------------------------------------------------------------------- #
# Metrics: exact values on a toy confusion matrix
# --------------------------------------------------------------------------- #


def test_accuracy_exact() -> None:
    # 3 of 4 correct.
    assert metrics.accuracy(GOLD, PRED) == pytest.approx(0.75)


def test_per_label_prf_exact() -> None:
    prf = metrics.per_label_prf(GOLD, PRED, LABELS)
    # A: tp1 fp0 fn1 -> P=1, R=0.5, F1=2/3
    assert prf["A"]["precision"] == pytest.approx(1.0)
    assert prf["A"]["recall"] == pytest.approx(0.5)
    assert prf["A"]["f1"] == pytest.approx(2 / 3)
    assert prf["A"]["support"] == 2.0
    # B: tp1 fp1 fn0 -> P=0.5, R=1, F1=2/3
    assert prf["B"]["precision"] == pytest.approx(0.5)
    assert prf["B"]["recall"] == pytest.approx(1.0)
    assert prf["B"]["f1"] == pytest.approx(2 / 3)
    # C: perfect.
    assert prf["C"]["f1"] == pytest.approx(1.0)


def test_macro_f1_exact() -> None:
    expected = (2 / 3 + 2 / 3 + 1.0) / 3
    assert metrics.macro_f1(GOLD, PRED, LABELS) == pytest.approx(expected)


def test_cohen_kappa_exact() -> None:
    # po=0.75, pe=0.3125 -> (0.75-0.3125)/(1-0.3125) = 0.636363...
    assert metrics.cohen_kappa(GOLD, PRED, LABELS) == pytest.approx(0.4375 / 0.6875)


def test_confusion_matrix_shape_and_counts() -> None:
    cm = metrics.confusion_matrix(GOLD, PRED, LABELS)
    assert cm["labels"] == LABELS
    assert cm["n"] == 4
    # rows gold, cols pred: A->A once, A->B once, B->B once, C->C once.
    assert cm["matrix"] == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_metrics_reject_length_mismatch() -> None:
    with pytest.raises(ValueError):
        metrics.accuracy(["A"], ["A", "B"])


def test_metrics_reject_unknown_label() -> None:
    with pytest.raises(ValueError):
        metrics.confusion_matrix(["A"], ["Z"], LABELS)


def test_mae_scores_per_dimension() -> None:
    gold = [{"x": 1, "y": 5}, {"x": 3, "y": 2}]
    pred = [{"x": 2, "y": 5}, {"x": 1, "y": 4}]
    mae = metrics.mae_scores(gold, pred, ["x", "y"])
    assert mae["x"] == pytest.approx((1 + 2) / 2)
    assert mae["y"] == pytest.approx((0 + 2) / 2)


def test_mae_scores_skips_missing_pairs() -> None:
    # Second example has no prediction for x, so only the first counts.
    gold = [{"x": 1}, {"x": 3}]
    pred = [{"x": 2}, {}]
    mae = metrics.mae_scores(gold, pred, ["x"])
    assert mae["x"] == pytest.approx(1.0)


def test_mae_scores_reads_score_objects() -> None:
    class FakeScore:
        def __init__(self, value: int) -> None:
            self.value = value

    gold = [{"d": FakeScore(4)}]
    pred = [{"d": FakeScore(2)}]
    assert metrics.mae_scores(gold, pred, ["d"])["d"] == pytest.approx(2.0)


def test_mae_scores_absent_dimension_is_nan() -> None:
    mae = metrics.mae_scores([{}], [{}], ["d"])
    assert metrics.is_nan(mae["d"])


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def test_bootstrap_ci_brackets_point_estimate() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    point = sum(values) / len(values)
    lo, hi = metrics.bootstrap_ci(values, n=500, seed=0)
    assert lo <= point <= hi


def test_bootstrap_ci_is_deterministic() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    first = metrics.bootstrap_ci(values, n=300, seed=42)
    second = metrics.bootstrap_ci(values, n=300, seed=42)
    assert first == second


def test_bootstrap_ci_degenerate_inputs() -> None:
    assert metrics.bootstrap_ci([]) == (metrics.NAN, metrics.NAN)
    lo, hi = metrics.bootstrap_ci([1.0, 1.0, 1.0], n=100)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_bootstrap_metric_macro_f1() -> None:
    import functools

    lo, hi = metrics.bootstrap_metric(
        GOLD, PRED, functools.partial(metrics.macro_f1, labels=LABELS), n=200, seed=1
    )
    point = metrics.macro_f1(GOLD, PRED, LABELS)
    assert lo <= point <= hi


# --------------------------------------------------------------------------- #
# Normalisation of predictor outputs
# --------------------------------------------------------------------------- #


def test_normalise_plain_dict() -> None:
    out = normalise_prediction({"label": "A", "scores": {"x": 3}})
    assert out["label"] == "A"
    assert out["scores"] == {"x": 3}


def test_normalise_handles_scorecard_shape() -> None:
    raw = {"label": "B", "scorecard": {"scores": {"双向主动性": {"value": 4}}}}
    out = normalise_prediction(raw)
    assert out["label"] == "B"
    assert out["scores"]["双向主动性"] == 4


def test_normalise_handles_enum_like_label() -> None:
    class FakeEnum:
        value = "明显推进"

    out = normalise_prediction({"label": FakeEnum(), "scores": {}})
    assert out["label"] == "明显推进"


def test_normalise_clamps_out_of_range_score() -> None:
    out = normalise_prediction({"label": "A", "scores": {"x": 9, "y": -3}})
    assert out["scores"] == {"x": 5, "y": 0}


def test_normalise_rejects_missing_label() -> None:
    with pytest.raises(ValueError):
        normalise_prediction({"scores": {}})


# --------------------------------------------------------------------------- #
# Harness end-to-end over an in-memory dataset
# --------------------------------------------------------------------------- #


@pytest.fixture
def toy_dataset(tmp_path):
    """A 4-example dataset, two labels, with known gold scores."""
    rows = []
    specs = [
        ("ex_1", "学习搭子", "hello there friend", {"双向主动性": 4, "边界跨越度": 1}),
        ("ex_2", "学习搭子", "help me with this problem", {"双向主动性": 3, "边界跨越度": 1}),
        ("ex_3", "礼貌合作", "here is the file you asked for", {"双向主动性": 2, "边界跨越度": 0}),
        ("ex_4", "礼貌合作", "kindly confirm receipt", {"双向主动性": 2, "边界跨越度": 0}),
    ]
    for rid, label, text, scores in specs:
        rows.append(
            {"id": rid, "label": label, "modifiers": [], "scores": scores,
             "transcript": text, "notes": "toy note for testing purposes here"}
        )
    path = tmp_path / "toy.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    return path


def test_harness_with_dummy_predictor(toy_dataset) -> None:
    # Correct on ex_1/ex_2/ex_4, wrong on ex_3 (a 礼貌合作 example labelled 学习搭子).
    def dummy(text: str) -> dict:
        if "hello" in text or "problem" in text:
            return {"label": "学习搭子", "scores": {"双向主动性": 4, "边界跨越度": 1}}
        if "confirm" in text:
            return {"label": "礼貌合作", "scores": {"双向主动性": 2, "边界跨越度": 0}}
        return {"label": "学习搭子", "scores": {"双向主动性": 2, "边界跨越度": 0}}

    report = evaluate(
        dummy,
        toy_dataset,
        labels=["学习搭子", "礼貌合作"],
        dimensions=["双向主动性", "边界跨越度"],
        bootstrap_n=100,
        predictor_name="dummy",
    )
    assert isinstance(report, EvalReport)
    assert report.n == 4
    assert report.predictor_name == "dummy"
    # 3 of 4 match; only ex_3 is wrong.
    assert report.accuracy == pytest.approx(0.75)
    assert report.n_errors == 1
    assert report.errors[0]["id"] == "ex_3"
    # MAE on 双向主动性: gold (4,3,2,2) vs pred (4,4,2,2) -> 1/4 = 0.25.
    assert report.mae["双向主动性"] == pytest.approx(0.25)


def test_harness_respects_limit(toy_dataset) -> None:
    report = evaluate(
        lambda _: {"label": "学习搭子", "scores": {}},
        toy_dataset,
        limit=2,
        labels=["学习搭子", "礼貌合作"],
        bootstrap_n=50,
    )
    assert report.n == 2


def test_harness_accepts_assessment_like_object(toy_dataset) -> None:
    class FakeAssessment:
        def model_dump(self) -> dict:
            return {"label": "礼貌合作", "scorecard": {"scores": {}}, "modifiers": []}

    report = evaluate(
        lambda _: FakeAssessment(),
        toy_dataset,
        labels=["学习搭子", "礼貌合作"],
        bootstrap_n=50,
    )
    assert report.accuracy == pytest.approx(0.5)


def test_load_dataset_rejects_bad_json(tmp_path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(bad)


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #


def test_majority_baseline_picks_most_frequent() -> None:
    base = MajorityBaseline(["A", "A", "B"])
    assert base.predict("anything")["label"] == "A"


def test_majority_baseline_tie_breaks_on_label_order() -> None:
    base = MajorityBaseline(["B", "A"], tie_break=LABELS)
    assert base.predict("x")["label"] == "A"


def test_random_baseline_is_seeded_and_valid() -> None:
    a = RandomBaseline(seed=7, labels=LABELS)
    b = RandomBaseline(seed=7, labels=LABELS)
    seq_a = [a.predict("t")["label"] for _ in range(20)]
    seq_b = [b.predict("t")["label"] for _ in range(20)]
    assert seq_a == seq_b
    assert set(seq_a) <= set(LABELS)


def test_keyword_baseline_returns_valid_shape() -> None:
    base = KeywordHeuristicBaseline()
    out = base.predict("2026-05-01 10:00:00 | 我 | 一起吃饭吗\n2026-05-01 10:01:00 | 你 | 好啊")
    assert out["label"] in metrics.DEFAULT_LABELS
    assert set(out["scores"]) == set(metrics.DEFAULT_DIMENSIONS)
    assert all(0 <= v <= 5 for v in out["scores"].values())


def test_keyword_baseline_detects_one_sided_support() -> None:
    text = "\n".join(
        [
            "20:15 苏岸: 在干嘛呀",
            "20:15 我: 刚下班",
            "20:17 苏岸: 辛苦啦 吃饭没有",
            "20:18 我: 还没",
            "20:19 苏岸: 别老吃外卖 对身体不好",
            "20:20 我: 哈哈",
            "20:22 苏岸: 你今天是不是又加班到很晚 我猜你肯定累了",
            "20:23 我: 还好",
            "20:25 苏岸: 有需要随时跟我说 我都在",
            "20:26 我: 嗯",
            "20:28 苏岸: 别担心 我陪着你",
            "20:31 我: 哦",
        ]
    )
    out = KeywordHeuristicBaseline().predict(text)
    assert out["label"] == "单向情绪承接"


def test_parse_turns_three_formats() -> None:
    pipe = "2026-05-01 10:00:00 | 我 | hello"
    qq = "20:15 苏岸: 在干嘛"
    wa = "[11/05/2026, 9:14:22 PM] Alex: hey"
    assert parse_turns(pipe)[0][1] == "hello"
    assert parse_turns(qq)[0] == ("苏岸", "在干嘛")
    assert parse_turns(wa)[0] == ("Alex", "hey")


def test_keyword_baseline_beats_random_on_learning_sample() -> None:
    """A weak but real signal check: learning cues must map to 学习搭子."""
    from pathlib import Path

    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "fixtures"
        / "sample_wechat_learning.txt"
    )
    text = fixture.read_text(encoding="utf-8")
    assert KeywordHeuristicBaseline().predict(text)["label"] == "学习搭子"


# --------------------------------------------------------------------------- #
# Reports and leaderboard
# --------------------------------------------------------------------------- #


def _make_report(name: str, acc: float, mf1: float, n: int = 10) -> EvalReport:
    return EvalReport(
        predictor_name=name,
        dataset_path="d.jsonl",
        n=n,
        labels=list(metrics.DEFAULT_LABELS),
        accuracy=acc,
        macro_f1=mf1,
        kappa=0.5,
        per_label={label: {"precision": acc, "recall": acc, "f1": mf1, "support": 1}
                   for label in metrics.DEFAULT_LABELS},
        confusion={"labels": list(metrics.DEFAULT_LABELS),
                   "matrix": [[0] * 6 for _ in range(6)], "n": n},
        mae=dict.fromkeys(metrics.DEFAULT_DIMENSIONS, 0.5),
        mae_mean=0.5,
        accuracy_ci=(acc - 0.1, acc + 0.1),
        macro_f1_ci=(mf1 - 0.1, mf1 + 0.1),
        n_errors=2,
        generated_at="2026-12-05T00:00:00+00:00",
    )


def test_report_markdown_and_json_roundtrip(tmp_path) -> None:
    report = _make_report("baseline:majority", 0.4, 0.2)
    md_path = write_report(report, tmp_path / "r.md")
    json_path = write_report(report, tmp_path / "r.json")
    assert "macro-F1" in md_path.read_text(encoding="utf-8")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["n"] == 10
    assert data["accuracy"] == pytest.approx(0.4)
    assert len(data["labels"]) == 6


def test_report_nan_is_serialised_as_null(tmp_path) -> None:
    report = _make_report("x", 0.5, 0.5)
    report.mae["现实推进度"] = metrics.NAN
    data = json.loads(write_report(report, tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["mae"]["现实推进度"] is None


def test_write_report_rejects_bad_format(tmp_path) -> None:
    with pytest.raises(ValueError):
        write_report(_make_report("x", 0.5, 0.5), tmp_path / "r.txt", fmt="xml")


def test_leaderboard_orders_and_flags_gap(tmp_path) -> None:
    reports = [
        _make_report("baseline:random", 0.2, 0.15),
        _make_report("era", 0.7, 0.65),
        _make_report("baseline:keyword", 0.4, 0.35),
    ]
    md = leaderboard(reports, tmp_path / "board.md")
    assert "| 1 | `era`" in md
    assert "above" in md  # real system beats best baseline
    assert (tmp_path / "board.md").exists()


def test_leaderboard_single_report() -> None:
    md = leaderboard([_make_report("baseline:majority", 0.3, 0.2)])
    assert "baselines only" in md


def test_report_cli_skips_non_report_json(tmp_path) -> None:
    """A stray list-shaped JSON in the reports dir must not crash the CLI."""
    from eval import report as report_mod

    write_report(_make_report("baseline:majority", 0.3, 0.2), tmp_path / "r.json")
    (tmp_path / "stray.json").write_text("[1, 2, 3]", encoding="utf-8")
    out = tmp_path / "board.md"
    code = report_mod.main(["--reports", str(tmp_path), "--out", str(out)])
    assert code == 0
    assert "baseline:majority" in out.read_text(encoding="utf-8")
