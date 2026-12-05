"""Shared configuration: lexicons, thresholds, and canonical feature keys.

This module is the single source of truth for *vocabulary*. Parsers, feature
extractors and scorers must import from here rather than hard-coding strings,
so the deterministic pipeline and the evaluation harness cannot drift apart.

Everything here is data, not logic. Change thresholds in one place.
"""

from __future__ import annotations

from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Canonical feature keys
# --------------------------------------------------------------------------- #
# Feature extractors emit a flat ``dict[str, float]``. These are the keys the
# scorer is allowed to read. Any extractor producing a new key must add it here.


@dataclass(frozen=True)
class FeatureKeys:
    # Volume / structure
    N_MESSAGES: str = "n_messages"
    N_A: str = "n_a"
    N_B: str = "n_b"
    BALANCE: str = "volume_balance"  # 0..1, 1 = equal volume
    MEDIAN_LEN_A: str = "median_len_a"
    MEDIAN_LEN_B: str = "median_len_b"

    # Initiative
    INIT_A: str = "initiatives_a"  # conversation-opening turns by A
    INIT_B: str = "initiatives_b"
    INIT_BALANCE: str = "initiative_balance"  # 0..1
    FOLLOWUP_A: str = "followups_a"  # question-back rate
    FOLLOWUP_B: str = "followups_b"
    FOLLOWUP_BALANCE: str = "followup_balance"  # 0..1

    # Affect / reciprocity
    POSITIVE_A: str = "positive_a"
    POSITIVE_B: str = "positive_b"
    POSITIVE_BALANCE: str = "positive_balance"  # 0..1
    SUPPORT_GIVEN_A: str = "support_given_a"
    SUPPORT_GIVEN_B: str = "support_given_b"
    SUPPORT_BALANCE: str = "support_balance"  # 0..1
    DISCLOSURE_A: str = "disclosure_a"
    DISCLOSURE_B: str = "disclosure_b"
    DISCLOSURE_BALANCE: str = "disclosure_balance"  # 0..1
    PRAISE_A: str = "praise_a"
    PRAISE_B: str = "praise_b"

    # Progression / boundaries
    INVITE_A: str = "invites_a"
    INVITE_B: str = "invites_b"
    INVITE_TOTAL: str = "invites_total"
    REAL_WORLD_CUES: str = "real_world_cues"
    FLIRT_A: str = "flirt_a"
    FLIRT_B: str = "flirt_b"
    FLIRT_BALANCE: str = "flirt_balance"  # 0..1
    EXCLUSIVITY: str = "exclusivity_cues"
    DISTANCING: str = "distancing_cues"
    LEARNING_CUES: str = "learning_cues"
    WORK_CUES: str = "work_cues"

    # Exchange / task
    REQUEST_A: str = "requests_a"  # A asks B for something
    REQUEST_B: str = "requests_b"
    TASK_FULFILL_A: str = "task_fulfil_a"
    TASK_FULFIL_B: str = "task_fulfil_b"
    EXTRACTION: str = "extraction_index"  # 0..1, high = one side extracting

    # Temporal dynamics
    INIT_TREND: str = "initiative_trend"  # slope of A-share of initiative over time
    RESPONSE_LATENCY_A: str = "median_latency_a_hours"
    RESPONSE_LATENCY_B: str = "median_latency_b_hours"
    LATENCY_RATIO: str = "latency_ratio"  # A latency / B latency, >1 = A slower
    GHOSTING_A: str = "long_silence_replies_a"
    GHOSTING_B: str = "long_silence_replies_b"


KEYS = FeatureKeys()

# Minimum transcript size for a confident assessment.
MIN_MESSAGES_FOR_CONFIDENCE = 20
MIN_MESSAGES_ABSOLUTE = 4


# --------------------------------------------------------------------------- #
# Lexicons
# --------------------------------------------------------------------------- #
# The project is Chinese-first (WeChat/QQ exports) with English support for
# WhatsApp/generic exports. Lexicons are intentionally small, high-precision
# seed sets; feature extractors may extend them per domain but must not
# silently drop these.


@dataclass(frozen=True)
class Lexicon:
    name: str
    terms: tuple[str, ...]


def _merge(*groups: tuple[str, ...]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for g in groups:
        for t in g:
            seen.setdefault(t, None)
    return tuple(seen)


POSITIVE_ZH = ("哈哈", "开心", "喜欢", "太好了", "谢谢", "感谢", "nice", "赞", "牛", "棒",
               "太强", "厉害", "优秀", "可爱", "哈哈哈哈哈", "笑死", "有趣", "期待")
POSITIVE_EN = ("haha", "lol", "thanks", "thank you", "great", "awesome", "love", "nice",
               "amazing", "cool", "cute", "fun", "excited", "appreciate")

SUPPORT_ZH = ("没事", "别担心", "加油", "辛苦", "抱抱", "理解你", "陪着你", "没那么严重",
              "你已经很棒", "慢慢来", "我在", "支持你", "别急", "早点休息", "注意身体",
              "记得吃", "照顾好自己", "别太累", "好好休息", "别难过", "心疼", "别硬撑")
SUPPORT_EN = ("no worries", "you got this", "take care", "i'm here", "that sounds hard",
              "i understand", "hang in there", "proud of you", "don't worry")

DISCLOSURE_ZH = ("我觉得", "其实我", "说实话", "最近有点", "压力", "焦虑", "难过", "开心的是",
                 "跟你讲", "我最近", "有点累", "失眠", "家里")
DISCLOSURE_EN = ("honestly", "to be honest", "i feel", "i've been", "lately", "i'm stressed",
                 "i'm tired", "between us", "can't sleep")

PRAISE_ZH = ("你真的很", "你真", "你太", "佩服", "崇拜", "欣赏你", "羡慕", "好厉害",
             "向你学习", "你总是")
PRAISE_EN = ("you're amazing", "you're so", "i admire", "i respect", "impressive", "inspiring",
             "i look up to")

INVITE_ZH = ("一起", "要不要", "出来", "见面", "约", "吃饭", "喝杯", "周末", "什么时候有空",
             "来我家", "看电影", "去玩")
INVITE_EN = ("let's", "wanna", "want to grab", "meet up", "hang out", "coffee", "dinner",
             "this weekend", "free on")

REAL_WORLD_ZH = ("我们上次", "那天", "现场", "到了", "已经到", "出发", "在地铁", "在路上了",
                 "见面", "见过", "下次一起", "接你", "送你", "楼下", "门口等你", "到家",
                 "不见不散", "订好", "一起吃饭", "提前过去")
REAL_WORLD_EN = ("last time we", "when we met", "on my way", "i'm here", "see you",
                 "next time we", "pick you up", "walk you home", "made a reservation")

FLIRT_ZH = ("想你", "喜欢你", "心动", "可爱", "宝", "亲爱的", "晚安", "在干嘛",
            "睡了吗", "只有你", "专属", "撒娇", "么么", "亲亲", "想跟你", "想你啦",
            "舍不得", "陪你", "抱抱你", "牵手", "想见你", "离不开")
FLIRT_EN = ("miss you", "like you", "crush", "babe", "honey", "good night", "thinking of you",
            "only you", "special", "my favorite", "want to see you", "can't stop thinking")

EXCLUSIVITY_ZH = ("只有你", "第一个告诉你", "只跟你说", "专属", "我们俩", "别人都不知道",
                  "就我们", "只想跟你", "只属于", "留给你", "重要的人", "说的就是你",
                  "只对你", "我没跟别人", "单独约", "只想和")
EXCLUSIVITY_EN = ("only you", "just us", "between us", "first person i told", "our secret",
                  "just the two of us", "only for you", "important person")

DISTANCING_ZH = ("忙", "没空", "改天", "再说吧", "下次吧", "有点忙", "不方便", "算了",
                 "嗯嗯", "哦", "好的吧")
DISTANCING_EN = ("busy", "maybe later", "some other time", "can't today", "not now",
                 "i'll let you know", "sure ok")

REQUEST_ZH = ("帮我", "能不能", "可以帮我", "麻烦你", "求", "借我", "代我", "替我")
REQUEST_EN = ("can you", "could you", "help me", "would you mind", "do me a favor")

QUESTION_MARKERS_ZH = ("吗", "呢", "?", "？", "怎么", "为什么", "什么", "哪", "多少")
QUESTION_MARKERS_EN = ("?", "how", "why", "what", "where", "when", "which")

LEXICONS: dict[str, Lexicon] = {
    "positive": Lexicon("positive", _merge(POSITIVE_ZH, POSITIVE_EN)),
    "support": Lexicon("support", _merge(SUPPORT_ZH, SUPPORT_EN)),
    "disclosure": Lexicon("disclosure", _merge(DISCLOSURE_ZH, DISCLOSURE_EN)),
    "praise": Lexicon("praise", _merge(PRAISE_ZH, PRAISE_EN)),
    "invite": Lexicon("invite", _merge(INVITE_ZH, INVITE_EN)),
    "real_world": Lexicon("real_world", _merge(REAL_WORLD_ZH, REAL_WORLD_EN)),
    "flirt": Lexicon("flirt", _merge(FLIRT_ZH, FLIRT_EN)),
    "exclusivity": Lexicon("exclusivity", _merge(EXCLUSIVITY_ZH, EXCLUSIVITY_EN)),
    "distancing": Lexicon("distancing", _merge(DISTANCING_ZH, DISTANCING_EN)),
    "request": Lexicon("request", _merge(REQUEST_ZH, REQUEST_EN)),
}

QUESTION_MARKERS = _merge(QUESTION_MARKERS_ZH, QUESTION_MARKERS_EN)


# Learning/collaboration discourse. Used to separate a genuine "learning
# partner" bond from generic polite cooperation: both can be task-oriented and
# low-affect, but only a learning partner talks about studying/learning itself.
LEARNING_TERMS = _merge(
    ("题", "作业", "复习", "课程", "考试", "刷题", "错题", "笔记", "知识点", "论文",
     "实验", "报告", "考试周", "背单词", "高数", "真题", "答疑", "讲解", "辅导", "自习"),
    ("study", "homework", "assignment", "exam", "revise", "notes", "lecture", "course",
     "thesis", "problem set", "quiz", "tutorial"),
)

# Work/collaboration-register terms. When these outweigh learning terms the chat
# is functional cooperation, not a study-partner bond. Kept small and specific.
WORK_TERMS = _merge(
    ("方案", "预算", "会议", "客户", "项目", "邮件", "合同", "汇报", "对接", "排期",
     "需求", "交付", "上线", "定稿", "审批", "KPI", "周报", "排期", "排期表", "报价"),
    ("client", "deadline", "deliverable", "meeting", "budget", "proposal", "invoice",
     "stakeholder", "sprint", "deck", "roadmap", "contract"),
)


# --------------------------------------------------------------------------- #
# Rubric bucket boundaries
# --------------------------------------------------------------------------- #
# The scorer maps a continuous 0..1 "goodness" signal to an integer 0..5.
# Boundaries are half-open: value < b0 -> 0, < b1 -> 1, ... >= b4 -> 5.
# Kept here so the eval harness can sweep them as hyper-parameters.

RUBRIC_BOUNDS: tuple[float, ...] = (0.10, 0.25, 0.45, 0.65, 0.85)

# Weight of each dimension when composing the label decision.
DIMENSION_WEIGHTS: dict[str, float] = {
    "boundary": 0.30,
    "progression": 0.30,
    "escalation": 0.15,
    "support": 0.15,
    "initiative": 0.10,
}

# Conversion rules: label -> minimum conditions expressed over scorecard.
# Interpreted in era.scoring.rules; documented here for review.
LABEL_RULES_VERSION = "1.1"
