"""Reference baselines for the ERA benchmark.

Three deliberately weak systems, so that a real predictor has to earn its
place:

``MajorityBaseline``
    Always predicts the most frequent label in the training split. The floor
    any classifier must beat; it captures label skew and nothing else.

``RandomBaseline``
    Uniform draws over the six labels (and over 0-5 for scores), from a seeded
    RNG. Expected accuracy is 1/6. Included so that "better than chance" can
    be stated with a variance bar attached.

``KeywordHeuristicBaseline``
    A transparent, hand-written rule set over lexicon counts. It parses the
    transcript into turns, counts signature cues per label, and picks the
    argmax. It is a sanity floor for *signal presence*: if a learned system
    cannot beat a dozen regexes, something is wrong upstream.

Every baseline implements the same surface::

    predict(transcript_text) -> {"label": str, "scores": {dimension: int}}

so the harness treats them exactly like the real predictor.

Design notes
------------
* No project imports at module scope. ``era.config`` lexicons are loaded
  lazily with a built-in fallback, so this file runs standalone.
* All scoring is integer 0-5, matching ``era.schema.Score.value``.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from eval.metrics import DEFAULT_DIMENSIONS, DEFAULT_LABELS

# --------------------------------------------------------------------------- #
# Lexicons: prefer the project's canonical lists, fall back to a seed set.
# --------------------------------------------------------------------------- #

_FALLBACK_LEXICONS: dict[str, tuple[str, ...]] = {
    "positive": ("哈哈", "开心", "喜欢", "谢谢", "感谢", "赞", "厉害", "期待", "haha", "thanks"),
    "support": ("没事", "别担心", "加油", "辛苦了", "抱抱", "理解你", "慢慢来", "我在",
                "no worries", "you got this", "take care", "i'm here"),
    "disclosure": ("我觉得", "其实我", "说实话", "压力", "焦虑", "难过", "有点累", "失眠",
                   "honestly", "i feel", "lately", "i'm tired"),
    "praise": ("你真的很", "你真", "佩服", "崇拜", "欣赏你", "好厉害", "向你学习",
               "you're amazing", "i admire", "impressive"),
    "invite": ("一起", "要不要", "出来", "见面", "吃饭", "周末", "看电影",
               "let's", "meet up", "hang out", "coffee", "dinner"),
    "real_world": ("我们上次", "那天", "到了", "出发", "在路上了", "见过", "下次一起",
                   "last time we", "on my way", "see you", "when we met"),
    "flirt": ("想你", "喜欢你", "心动", "宝", "亲爱的", "晚安", "在干嘛", "睡了吗",
              "miss you", "crush", "babe", "good night", "thinking of you"),
    "exclusivity": ("只有你", "第一个告诉你", "只跟你说", "专属", "我们俩", "就我们",
                    "only you", "just us", "between us"),
    "distancing": ("忙", "没空", "改天", "再说吧", "下次吧", "不方便", "算了",
                   "busy", "maybe later", "some other time", "not now"),
    "request": ("帮我", "能不能", "可以帮我", "麻烦你", "借我", "can you", "could you",
                "help me", "would you mind"),
}

# Learning-domain cues are ERA-specific and live here rather than in
# ``era.config`` because they are a baseline artefact, not a scored feature.
LEARNING_CUES: tuple[str, ...] = (
    "题", "复习", "作业", "考试", "论文", "笔记", "课", "老师", "作业", "答疑",
    "deadline", "assignment", "exam", "thesis", "lecture", "homework", "study",
)

POLITE_CUES: tuple[str, ...] = (
    "收到", "好的", "麻烦", "谢谢", "辛苦", "请问", "不好意思", "那就",
    "acknowledged", "regards", "please", "noted",
)

_SPEAKER_LINE = re.compile(
    r"""^\s*(?:
        \[[^\]]*(?:AM|PM|am|pm)?[^\]]*\]\s*          # [11/05/2026, 9:14:22 PM]
        |\d{2,4}[-/]\d{1,2}[-/]\d{1,2}[ T][\d:]{4,8}\s*[|｜]?\s*   # 2026-05-01 10:00:00 |
        |\d{1,2}:\d{2}(?::\d{2})?\s*                  # 20:15
        )?
        (?P<speaker>[^:：|｜]{1,24})
        \s*[:：|｜]\s*
        (?P<text>.+)$""",
    re.VERBOSE,
)

# Messages that carry no lexical content but do carry social weight.
_ACK_ONLY = frozenset({"嗯", "哦", "好", "嗯嗯", "ok", "okay", "k", "行", "是", "对", "收到"})


def _load_lexicons() -> dict[str, tuple[str, ...]]:
    """Return the project lexicons if importable, else the fallback seeds."""
    try:
        from era.config import LEXICONS

        merged = dict(_FALLBACK_LEXICONS)
        for name, lexicon in LEXICONS.items():
            merged[name] = tuple(lexicon.terms)
        return merged
    except Exception:  # pragma: no cover - only when src/ is absent
        return _FALLBACK_LEXICONS


# --------------------------------------------------------------------------- #
# Transcript parsing (baseline-grade: deliberately simple)
# --------------------------------------------------------------------------- #


def parse_turns(text: str) -> list[tuple[str, str]]:
    """Best-effort ``(speaker, message)`` extraction from a chat dump.

    Recognises the three formats used in this repo: pipe-delimited exports,
    QQ ``HH:MM Name: msg``, and WhatsApp ``[ts] Name: msg``. Unrecognised
    lines are attached to the previous speaker (continuation lines) or, at the
    top of the file, to an ``unknown`` speaker.
    """
    turns: list[tuple[str, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("===") or line.startswith("时间:") or line.startswith("昵称:"):
            continue
        match = _SPEAKER_LINE.match(line)
        if match:
            speaker = match.group("speaker").strip()
            body = match.group("text").strip()
            # Guard against timestamp fragments being read as speakers.
            if body and len(speaker) <= 24:
                turns.append((speaker, body))
                continue
        if turns:
            speaker, prev = turns[-1]
            turns[-1] = (speaker, f"{prev} {line}")
    return turns


def _count_terms(turns: Sequence[tuple[str, str]], terms: Sequence[str]) -> int:
    lowered = [t.lower() for t in terms]
    total = 0
    for _, msg in turns:
        low = msg.lower()
        total += sum(1 for term in lowered if term in low)
    return total


def _speaker_profile(turns: Sequence[tuple[str, str]]) -> dict[str, object]:
    """Volume, initiation and lexical counts split by the two participants."""
    if not turns:
        return {"speakers": [], "volumes": {}, "share": {}, "totals": {}}
    speakers = [s for s, _ in turns]
    ranked = [name for name, _ in Counter(speakers).most_common()]
    volumes = dict(Counter(speakers))
    # The most prolific speaker is "the initiator candidate" for asymmetry.
    share: dict[str, float] = {}
    total = sum(volumes.values()) or 1
    for name in ranked[:2]:
        share[name] = volumes[name] / total
    return {"speakers": ranked[:2], "volumes": volumes, "share": share}


def _int(value: float, lo: int = 0, hi: int = 5) -> int:
    return max(lo, min(hi, int(round(value))))


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #


class Baseline:
    """Common protocol: ``predict`` returns a label plus five integer scores."""

    name: str = "baseline"

    def predict(self, transcript_text: str) -> dict[str, object]:
        raise NotImplementedError

    def _neutral_scores(self) -> dict[str, int]:
        return dict.fromkeys(DEFAULT_DIMENSIONS, 2)

    def predict_many(self, texts: Sequence[str]) -> list[dict[str, object]]:
        return [self.predict(t) for t in texts]


class MajorityBaseline(Baseline):
    """Always predict the most frequent label seen at fit time.

    :param train_labels: gold labels used to pick the majority class.
    :param tie_break: label order used when several labels tie for first.
    """

    name = "majority"

    def __init__(
        self,
        train_labels: Sequence[str],
        *,
        tie_break: Sequence[str] | None = None,
        scores: dict[str, int] | None = None,
    ) -> None:
        order = list(tie_break) if tie_break is not None else list(DEFAULT_LABELS)
        counts = Counter(train_labels)
        if not counts:
            raise ValueError("MajorityBaseline needs at least one training label")
        best = max(counts.values())
        winners = [label for label in order if counts.get(label, 0) == best]
        self.label = winners[0] if winners else counts.most_common(1)[0][0]
        self.scores = dict(scores) if scores else self._neutral_scores()

    def predict(self, transcript_text: str) -> dict[str, object]:
        return {"label": self.label, "scores": dict(self.scores)}


class RandomBaseline(Baseline):
    """Uniform random label and scores, reproducible from ``seed``."""

    name = "random"

    def __init__(self, *, seed: int = 0, labels: Sequence[str] | None = None) -> None:
        self.labels = list(labels) if labels is not None else list(DEFAULT_LABELS)
        self._rng = random.Random(seed)
        self.seed = seed

    def predict(self, transcript_text: str) -> dict[str, object]:
        return {
            "label": self._rng.choice(self.labels),
            "scores": {dim: self._rng.randint(0, 5) for dim in DEFAULT_DIMENSIONS},
        }


class KeywordHeuristicBaseline(Baseline):
    """Rule-based label from lexicon counts.

    Each label has a signature score; the highest wins, ties broken by label
    order. The rules, in plain words:

    * ``明显推进``  -- many invites and real-world references, plus flirt cues.
    * ``模糊暧昧``  -- flirt and exclusivity cues without real-world follow up.
    * ``单向情绪承接`` -- one speaker dominates volume, support flows one way,
      and the other speaker discloses while returning little.
    * ``学习搭子``  -- learning cues dominate and there is reciprocal volume.
    * ``高信任朋友`` -- disclosure and support are present and balanced, no
      flirt and no real-world push.
    * ``礼貌合作``  -- requests and polite acknowledgements, short low-affect
      turns, no intimacy cues.

    All thresholds are counts, not tuned weights, so the baseline is easy to
    read and easy to beat.
    """

    name = "keyword-heuristic"

    def __init__(self, *, lexicons: dict[str, tuple[str, ...]] | None = None) -> None:
        self.lex = lexicons if lexicons is not None else _load_lexicons()

    # -- signal extraction ------------------------------------------------- #

    def _signals(self, text: str) -> dict[str, float]:
        turns = parse_turns(text)
        profile = _speaker_profile(turns)
        n = len(turns) or 1

        counts = {name: _count_terms(turns, terms) for name, terms in self.lex.items()}
        learn = _count_terms(turns, LEARNING_CUES)
        polite = _count_terms(turns, POLITE_CUES)

        # Per-speaker support / disclosure gives the one-sidedness signal.
        speakers = profile["speakers"]
        support_by: dict[str, int] = defaultdict(int)
        disclosure_by: dict[str, int] = defaultdict(int)
        for speaker, msg in turns:
            low = msg.lower()
            support_by[speaker] += sum(1 for t in self.lex["support"] if t in low)
            disclosure_by[speaker] += sum(1 for t in self.lex["disclosure"] if t in low)

        share = profile["share"]
        top_share = max(share.values()) if share else 0.0
        # Share of support coming from the single loudest supporter.
        total_support = sum(support_by.values()) or 1
        support_top = max(support_by.values()) if support_by else 0
        support_one_sided = support_top / total_support if total_support else 0.0
        # Does the quieter side disclose more than it supports? Classic
        # "absorber / absorber'ee" asymmetry.
        disclosure_asym = 0.0
        if len(speakers) >= 2:
            a, b = speakers[0], speakers[1]
            disclosure_asym = abs(disclosure_by[a] - disclosure_by[b]) / (
                disclosure_by[a] + disclosure_by[b] or 1
            )

        short_turns = sum(1 for _, m in turns if len(m) <= 6)
        return {
            "n": float(n),
            "top_share": top_share,
            "support_one_sided": support_one_sided,
            "disclosure_asym": disclosure_asym,
            "short_ratio": short_turns / n,
            "learn": float(learn),
            "polite": float(polite),
            **{f"c_{name}": float(value) for name, value in counts.items()},
        }

    # -- label decision ---------------------------------------------------- #

    def _label_scores(self, s: dict[str, float]) -> dict[str, float]:
        invite, rw = s["c_invite"], s["c_real_world"]
        flirt, excl = s["c_flirt"], s["c_exclusivity"]
        disc, sup, praise = s["c_disclosure"], s["c_support"], s["c_praise"]
        request = s["c_request"]

        return {
            "明显推进": 0.6 * invite + 0.8 * rw + 0.7 * flirt + 0.5 * excl
            - 1.5 * (1.0 - min(1.0, s["top_share"] + 0.2)),
            "模糊暧昧": 1.0 * flirt + 0.9 * excl - 0.5 * rw,
            "单向情绪承接": 4.0 * max(0.0, s["top_share"] - 0.7)
            + 1.5 * s["support_one_sided"]
            + 1.2 * s["disclosure_asym"]
            + 0.3 * min(disc, 6.0),
            "学习搭子": 1.6 * s["learn"] + 0.5 * sup * 0.2 - 0.3 * flirt,
            "高信任朋友": 0.7 * disc + 0.6 * sup + 0.7 * praise - 0.6 * flirt - 0.4 * invite,
            "礼貌合作": 1.2 * request + 1.0 * s["polite"] + 1.5 * s["short_ratio"]
            - 0.5 * disc - 0.4 * sup,
        }

    def _dimension_scores(self, s: dict[str, float], label: str) -> dict[str, int]:
        top_share = s["top_share"]
        initiative = _int(5.0 * (1.0 - max(0.0, top_share - 0.5) / 0.5)) if top_share else 2
        reciprocity = _int(5.0 * (1.0 - s["support_one_sided"]))
        progression = _int(s["c_real_world"] + 0.5 * s["c_invite"])
        boundary = _int(1.2 * s["c_flirt"] + 1.5 * s["c_exclusivity"])
        risk = _int(5.0 * s["support_one_sided"] * max(0.0, top_share))
        scores = {
            "双向主动性": initiative,
            "情绪支持对等度": reciprocity,
            "现实推进度": progression,
            "边界跨越度": boundary,
            "交换失衡风险": risk,
        }
        if label == "礼貌合作":
            scores["交换失衡风险"] = min(scores["交换失衡风险"], 2)
        return scores

    def predict(self, transcript_text: str) -> dict[str, object]:
        signals = self._signals(transcript_text)
        raw = self._label_scores(signals)
        order = {label: i for i, label in enumerate(DEFAULT_LABELS)}
        best = max(raw, key=lambda label: (raw[label], -order.get(label, 99)))
        return {"label": best, "scores": self._dimension_scores(signals, best)}


def default_baselines(train_labels: Sequence[str], *, seed: int = 0) -> list[Baseline]:
    """Convenience factory: the three reference baselines, fitted on ``labels``."""
    return [
        MajorityBaseline(train_labels),
        RandomBaseline(seed=seed),
        KeywordHeuristicBaseline(),
    ]


__all__ = [
    "Baseline",
    "KeywordHeuristicBaseline",
    "MajorityBaseline",
    "RandomBaseline",
    "default_baselines",
    "parse_turns",
]
