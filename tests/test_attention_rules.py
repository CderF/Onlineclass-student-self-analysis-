import numpy as np
import pytest

from app import attention_rules
from app.attention_rules import COGNITIVE_STATE_LABELS_JA, COGNITIVE_STATES, AttentionAnalyzer, FaceLossConfig



def one_hot(state):
    return np.eye(len(COGNITIVE_STATES))[COGNITIVE_STATES.index(state)]


NEUTRAL = one_hot("Neutral")
NO_FACE = (None, None, None, None, None)


class FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = FakeClock()
    monkeypatch.setattr(attention_rules.time, "time", c)
    return c


def feed(analyzer, clock, seconds, *frame, fps=10):
    for _ in range(int(seconds * fps)):
        analyzer.process_frame(*frame)
        clock.now += 1.0 / fps


def at(analyzer, clock, t, frame=NO_FACE):
    clock.now = t
    return analyzer.process_frame(*frame)


def test_away_decays_then_absent_after_120s(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 10, NEUTRAL, 0.3, 0.1, 0.0, 0.0)
    t0 = clock.now
    first = at(a, clock, t0)
    assert first.spatial_state == "away"

    # 回归：宏观窗口清空（>60 秒）后曾回跳为 100 / 初始化中
    r61 = at(a, clock, t0 + 61)
    assert r61.spatial_state == "away" and 0 < r61.score < first.score

    r119 = at(a, clock, t0 + 119)
    assert r119.spatial_state == "away" and r119.score < 10

    r121 = at(a, clock, t0 + 121)
    assert r121.spatial_state == "absent" and r121.score == 0
    assert r121.alert is not None and r121.alert[0] == "absence"


def test_face_return_resets_absence_timer(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 10, NEUTRAL, 0.3, 0.1, 0.0, 0.0)
    at(a, clock, clock.now + 30)
    r = at(a, clock, clock.now + 1, (NEUTRAL, 0.3, 0.1, 0.0, 0.0))
    assert r.spatial_state == "normal" and r.cognitive_state == "Neutral"
    assert a.face_not_detected_time is None


def test_rules_still_run_without_model(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 16, None, 0.3, 0.1, -30.0, 0.0)
    r = a.process_frame(None, 0.3, 0.1, -30.0, 0.0)
    assert r.spatial_state == "taking_notes"
    assert r.cognitive_state is None

    b = AttentionAnalyzer()
    feed(b, clock, 5, None, 0.3, 0.1, 0.0, 0.0)
    t0 = clock.now
    at(b, clock, t0)
    assert at(b, clock, t0 + 121).spatial_state == "absent"


def test_head_down_under_15s_is_head_down(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 5, NEUTRAL, 0.3, 0.1, 0.0, 0.0)
    r = a.process_frame(NEUTRAL, 0.3, 0.1, -30.0, 0.0)
    assert r.spatial_state == "head_down"
    assert r.cognitive_state == "Neutral"


def test_hidden_with_low_score_stays_abnormal(clock):
    a = AttentionAnalyzer()
    # 闭眼低头 10 秒：疲劳指数升高，分数降到 60 以下
    feed(a, clock, 10, NEUTRAL, 0.1, 0.1, -30.0, 0.0)
    before = a.process_frame(NEUTRAL, 0.1, 0.1, -30.0, 0.0)
    assert before.score < 60
    t0 = clock.now + 0.1
    assert at(a, clock, t0).spatial_state == "hidden_notes"
    # 回归：窗口清空后曾被误判为记笔记
    for sec in (10, 70, 119):
        r = at(a, clock, t0 + sec)
        assert r.spatial_state == "hidden_abnormal"
        assert r.score <= before.score
    r = at(a, clock, t0 + 121)
    assert r.spatial_state == "absent" and r.score == 0


def test_hidden_with_high_score_stays_taking_notes(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 10, NEUTRAL, 0.3, 0.1, -30.0, 0.0)
    t0 = clock.now
    for sec in (0, 10, 70, 119):
        r = at(a, clock, t0 + sec)
        assert r.spatial_state == "hidden_notes" and r.score >= 60


def test_no_face_frames_have_no_cognitive_state(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 3, NEUTRAL, 0.3, 0.1, 0.0, 0.0)
    r = at(a, clock, clock.now)
    assert not r.has_face and r.cognitive_state is None


# 疲劳指数为 0 时：56.25 + 43.75 × 分值（喜悦 1.0、困惑 0.7、中性 0.5、分心 0.1），取整
@pytest.mark.parametrize("index, state, score", [
    (0, "Confusion", 86), (1, "Distraction", 60), (2, "Happiness", 100), (3, "Neutral", 78),
])
def test_model_class_becomes_cognitive_state(clock, index, state, score):
    a = AttentionAnalyzer()
    r = a.process_frame(np.eye(4)[index], 0.3, 0.1, 0.0, 0.0)
    assert (r.cognitive_state, r.score) == (state, score)
    assert r.status_text == f"認知状態：{COGNITIVE_STATE_LABELS_JA[state]}"


def test_cognitive_state_uses_3s_average(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 2, one_hot("Happiness"), 0.3, 0.1, 0.0, 0.0)
    # 单帧误判不改变状态；持续足够久后才改变
    assert a.process_frame(one_hot("Confusion"), 0.3, 0.1, 0.0, 0.0).cognitive_state == "Happiness"
    feed(a, clock, 3, one_hot("Confusion"), 0.3, 0.1, 0.0, 0.0)
    assert a.process_frame(one_hot("Confusion"), 0.3, 0.1, 0.0, 0.0).cognitive_state == "Confusion"


def test_yawn_and_long_eye_closure_count_as_neutral(clock):
    yawn = AttentionAnalyzer().process_frame(one_hot("Happiness"), 0.3, 0.8, 0.0, 0.0)
    assert yawn.cognitive_state == "Neutral"

    a = AttentionAnalyzer()
    assert a.process_frame(one_hot("Confusion"), 0.1, 0.1, 0.0, 0.0).cognitive_state == "Confusion"  # 普通眨眼
    feed(a, clock, 6, one_hot("Confusion"), 0.1, 0.1, 0.0, 0.0)                                       # 闭眼超过 2 秒
    assert a.process_frame(one_hot("Confusion"), 0.1, 0.1, 0.0, 0.0).cognitive_state == "Neutral"


def test_wrong_number_of_classes_is_an_error(clock):
    with pytest.raises(ValueError, match="7 类"):
        AttentionAnalyzer().process_frame(np.eye(7)[4], 0.3, 0.1, 0.0, 0.0)


# ---------- 看不到脸时的规则（#30、#36），参数在 FaceLossConfig ----------

UP = (NEUTRAL, 0.3, 0.1, 0.0, 0.0)
DOWN = (NEUTRAL, 0.3, 0.1, -25.0, 0.0)
DROWSY = (NEUTRAL, 0.1, 0.1, 0.0, 0.0)  # 一直闭眼：疲劳指数 0.60


def lose_face_after(clock, *scenes, config=None, wait=30):
    """依次输入 (秒数, 帧)，然后脸丢失 wait 秒，返回最后一帧的结果"""
    a = AttentionAnalyzer(config) if config else AttentionAnalyzer()
    for seconds, frame in scenes:
        feed(a, clock, seconds, *frame, fps=20)
    feed(a, clock, wait, *NO_FACE, fps=20)
    return a.process_frame(*NO_FACE)


def test_away_after_earlier_head_down(clock):
    """#36：低过一次头、抬头听课之后离开座位，按离席处理"""
    scenes = (3, DOWN), (300, UP)
    assert lose_face_after(clock, *scenes).spatial_state == "away"
    r = lose_face_after(clock, *scenes, wait=150)
    assert (r.spatial_state, r.score) == ("absent", 0)


@pytest.mark.parametrize("scenes, state", [
    ([(60, UP), (5, DOWN)], "hidden_notes"),                 # 低头中丢脸
    ([(60, UP), (5, DOWN), (0.1, UP)], "hidden_notes"),      # 丢失前有几帧误测成抬头
    ([(60, UP), (0.3, DOWN)], "away"),                       # 起身时前倾一下
    ([(60, UP), (5, DOWN), (0.5, UP)], "away"),              # 抬头后马上离开
])
def test_head_down_before_loss_uses_last_second(clock, scenes, state):
    assert lose_face_after(clock, *scenes).spatial_state == state


@pytest.mark.parametrize("before, flash, state", [
    (DOWN, UP, "hidden_notes"),    # 低头写字时脸闪现几帧、角度测成抬头：仍是低头后脸被挡住
    (UP, DOWN, "away"),            # 离席时误检出几帧「低头」的脸：仍是离席
])
def test_brief_face_flash_keeps_previous_judgement(clock, before, flash, state):
    for seconds in (0.05, 0.5):
        assert lose_face_after(clock, (30, before), (60, NO_FACE), (seconds, flash)).spatial_state == state
    # 回来满 1 秒后重新判断
    other = {"hidden_notes": "away", "away": "hidden_notes"}[state]
    assert lose_face_after(clock, (30, before), (60, NO_FACE), (2, flash)).spatial_state == other


def test_hidden_becomes_absent_after_limit(clock):
    a = AttentionAnalyzer()
    feed(a, clock, 10, *DOWN)
    t0 = clock.now
    assert at(a, clock, t0).spatial_state == "hidden_notes"
    assert at(a, clock, t0 + 120).spatial_state == "hidden_notes"
    r = at(a, clock, t0 + 121)
    assert (r.spatial_state, r.score, r.alert[0]) == ("absent", 0, "absence")


def test_fatigue_unknown_while_away_and_until_recomputed(clock):
    """#30：离席 5 秒内沿用旧值，之后为空且不弹疲劳警报；回来后重新累计 7.5 秒才有值"""
    a = AttentionAnalyzer()
    feed(a, clock, 12, *DROWSY)
    a.last_alert_time = clock.now  # 冷却从离开时算起，60 秒后旧代码会在离席中弹疲劳警报
    t0 = clock.now
    away = []
    for _ in range(100 * 10):
        away.append((clock.now - t0, a.process_frame(*NO_FACE)))
        clock.now += 0.1
    assert all(r.fatigue_index == pytest.approx(0.60) for t, r in away if t < 4.9)
    assert all(r.fatigue_index is None for t, r in away if t > 5.1)
    assert [r.alert for _, r in away if r.alert] == []

    back = []
    t1 = clock.now
    for _ in range(100):
        back.append((clock.now - t1, a.process_frame(*UP)))
        clock.now += 0.1
    assert all(r.fatigue_index is None for t, r in back if t < 7.4)
    assert all(r.fatigue_index == 0.0 for t, r in back if t > 7.6)


def test_fatigue_survives_short_dropouts(clock):
    """困倦时每 3 秒漏检一帧：疲劳指数照常计算"""
    a = AttentionAnalyzer()
    values = []
    for _ in range(10):
        feed(a, clock, 3, *DROWSY)
        values.append(a.process_frame(*NO_FACE).fatigue_index)
        clock.now += 0.1
    assert min(values[3:]) > 0.5


def test_hidden_score_keeps_fatigue_before_loss(clock):
    """低头后脸被挡住：疲劳指数记为空，但分数不因此上升"""
    a = AttentionAnalyzer()
    for _ in range(5):                         # 每 4 秒闭眼 1 秒
        feed(a, clock, 3, *DOWN)
        feed(a, clock, 1, NEUTRAL, 0.1, 0.1, -25.0, 0.0)
    before = a.process_frame(*DOWN)
    assert 60 <= before.score < 78 and before.fatigue_index > 0.1
    at(a, clock, clock.now)
    r = at(a, clock, clock.now + 30)
    assert (r.spatial_state, r.fatigue_index, r.score) == ("hidden_notes", None, before.score)


def test_face_loss_config_is_the_single_place_to_tune(clock):
    brief = (60, UP), (0.3, DOWN)
    assert lose_face_after(clock, *brief, config=FaceLossConfig(head_down_lookback=0)).spatial_state == "hidden_notes"
    any_down = FaceLossConfig(head_down_ratio=0)
    assert lose_face_after(clock, *brief, config=any_down).spatial_state == "hidden_notes"
    assert lose_face_after(clock, (60, UP), config=any_down).spatial_state == "away"  # 从未低头
    no_limit = FaceLossConfig(hidden_max_seconds=None)
    assert lose_face_after(clock, (10, DOWN), config=no_limit, wait=600).spatial_state == "hidden_notes"
    keep = FaceLossConfig(fatigue_hold=None)
    assert lose_face_after(clock, (12, DROWSY), config=keep, wait=100).fatigue_index == pytest.approx(0.60)
