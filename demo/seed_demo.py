"""
生成演示用的虚拟课程记录，写入 data/demo.db（不碰 data/self_analysis.db）。

数据不是手写的：按场景合成每帧的输入（表情概率、EAR、MAR、头部姿态、是否检测到脸），
交给真实的 AttentionAnalyzer 与 SessionRecorder 处理，分数、空间状态、警报、问题时段都由系统规则算出。

运行（仓库根目录）：
    python demo/seed_demo.py
"""
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import attention_rules, report_data, session_store  # noqa: E402
from app.attention_rules import AttentionAnalyzer  # noqa: E402
from app.session_recorder import SessionRecorder  # noqa: E402

DEMO_DB = ROOT / "data" / "demo.db"
FPS = 20
DT = 1.0 / FPS
CALIBRATION_SECONDS = 3.0
RESUME_WARMUP_SECONDS = 1.0

# 7 类表情的顺序与 AttentionAnalyzer.EMOTION_IDX 相同：Anger, Disgust, Fear, Happy, Neutral, Sad, Surprise
EMOTIONS = {
    "neutral":    [0.03, 0.02, 0.02, 0.18, 0.62, 0.08, 0.05],
    "understand": [0.02, 0.01, 0.01, 0.60, 0.28, 0.03, 0.05],
    "doubt":      [0.24, 0.04, 0.05, 0.04, 0.20, 0.23, 0.20],
    "bored":      [0.06, 0.52, 0.03, 0.02, 0.22, 0.12, 0.03],
}


@dataclass
class Scene:
    seconds: float
    emotion: str = "neutral"
    eyes: str = "normal"     # normal / drowsy
    head: str = "up"         # up / down
    face: bool = True        # False：检测不到脸（离席，或低头后被挡住）


@dataclass
class Lesson:
    started: datetime
    course: Optional[str]
    segments: List[List[Scene]]          # 每段之间是一次暂停
    pause_minutes: float = 5.0
    interrupted: bool = False            # True：模拟程序崩溃，下次启动时标为「中断」


class Body:
    """按场景逐帧生成 MediaPipe 会给出的特征；眨眼、长闭眼、哈欠、点头用简单的计时器模拟"""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.eye_closed_left = 0.0
        self.next_blink = rng.uniform(2, 5)
        self.yawn_left = 0.0
        self.next_yawn = rng.uniform(8, 20)
        self.nod_left = 0.0
        self.next_nod = rng.uniform(4, 10)

    def frame(self, scene: Scene):
        r = self.rng
        if not scene.face:
            return None, None, None, None, None
        drowsy = scene.eyes == "drowsy"

        # 眼睛：平时 0.1–0.15 秒的普通眨眼；困倦时频繁闭眼 1.0–1.8 秒
        if self.eye_closed_left > 0:
            self.eye_closed_left -= DT
            ear = r.normal(0.12, 0.015)
        else:
            self.next_blink -= DT
            ear = r.normal(0.29, 0.015)
            if self.next_blink <= 0:
                if drowsy:
                    self.eye_closed_left = r.uniform(1.0, 1.8)
                    self.next_blink = r.uniform(0.4, 1.0)
                else:
                    self.eye_closed_left = r.uniform(0.1, 0.15)
                    self.next_blink = r.uniform(2.5, 5.0)

        # 嘴：困倦时约每 20 秒打一次 3 秒的哈欠
        mar = r.normal(0.25, 0.03)
        if drowsy:
            if self.yawn_left > 0:
                self.yawn_left -= DT
                mar = r.normal(0.82, 0.04)
            else:
                self.next_yawn -= DT
                if self.next_yawn <= 0:
                    self.yawn_left = 3.0
                    self.next_yawn = r.uniform(15, 25)

        # 头：低头 / 困倦时的点头（短暂低头两次）
        pitch = r.normal(0.0, 2.5)
        if scene.head == "down":
            pitch = r.normal(-26.0, 2.0)
        elif drowsy:
            if self.nod_left > 0:
                self.nod_left -= DT
                if 1.6 > self.nod_left > 1.1 or 0.5 > self.nod_left > 0:
                    pitch = r.normal(-20.0, 1.5)
            else:
                self.next_nod -= DT
                if self.next_nod <= 0:
                    self.nod_left = 1.6
                    self.next_nod = r.uniform(6, 12)
        yaw = r.normal(0.0, 3.5)

        base = np.array(EMOTIONS[scene.emotion])
        probs = r.dirichlet(base * 60 + 0.05)
        return probs, ear, mar, pitch, yaw


def record(conn, lesson: Lesson, rng: np.random.Generator) -> int:
    clock = lesson.started.timestamp()
    attention_rules.time.time = lambda: clock  # 分析器内部用 time.time()，改为模拟时钟
    session_id = session_store.create_session(conn, clock)
    session_store.set_baseline(conn, session_id, rng.normal(-6, 2), rng.normal(2, 2))
    clock += CALIBRATION_SECONDS
    body = Body(rng)

    for i, segment in enumerate(lesson.segments):
        if i > 0:
            clock += lesson.pause_minutes * 60 + RESUME_WARMUP_SECONDS
        analyzer = AttentionAnalyzer()  # 继续时系统同样换新分析器，窗口全部清空
        recorder = SessionRecorder(session_id, clock, DEMO_DB)
        for scene in segment:
            for _ in range(int(round(scene.seconds * FPS))):
                attention_rules.time.time = lambda c=clock: c
                result = analyzer.process_frame(*body.frame(scene))
                recorder.add_frame(result, clock)
                clock += DT
        last = i == len(lesson.segments) - 1
        if last and lesson.interrupted:
            recorder.conn.close()  # 崩溃：最后不满一秒的数据和进行中的事件都没写完
        elif last:
            recorder.close(clock)
        else:
            recorder.pause(clock)

    if not lesson.interrupted:
        session_store.finish_session(conn, session_id, clock + 0.5)
    # 中断的记录没有经过课程名对话框，这里相当于事后在「記録の管理」里补上了课程名
    session_store.set_course_name(conn, session_id, lesson.course)
    return session_id


S = Scene
DS = "データサイエンス入門"
LA = "線形代数"

LESSONS = [
    Lesson(datetime(2026, 11, 20, 13, 0), DS, [[
        S(240), S(150, "understand"), S(40, head="down"), S(300), S(120, "understand"), S(350),
    ]]),
    Lesson(datetime(2026, 11, 24, 10, 40), LA, [[
        S(200), S(210, "doubt"), S(180), S(110, "understand"), S(200),
    ]]),
    Lesson(datetime(2026, 11, 27, 13, 0), DS, [[
        S(300), S(120, "understand"), S(420), S(220, eyes="drowsy"), S(140),
    ]]),
    Lesson(datetime(2026, 12, 1, 10, 40), LA, [[
        S(180), S(240, "doubt"), S(300),
    ]], interrupted=True),
    Lesson(datetime(2026, 12, 4, 19, 30), None, [[
        S(240), S(90, face=False), S(270, "understand"),
    ]]),
    Lesson(datetime(2026, 12, 11, 13, 0), DS, [[
        S(260), S(180, "understand"), S(300), S(130, "doubt"), S(330),
    ]]),
    # 本次演示的主角：40 分钟，含暂停；各种状态、警报与三类问题时段都会出现
    Lesson(datetime(2026, 12, 18, 13, 0), DS, [
        [
            S(300),                              # 0:00 普通听讲
            S(120, "understand"),                # 5:00 理解
            S(50, head="down"),                  # 7:00 低头记笔记（低头前分数高 → ノート記録中）
            S(3, head="down", face=False),       # 7:50 低头时脸短暂被挡住（5 秒内 → 仍算记笔记）
            S(7, head="down"),
            S(120),                              # 8:00
            S(200, "doubt"),                     # 10:00 疑问集中 → 理解不足の可能性
            S(140, "understand"), S(200),        # 13:20
            S(240, eyes="drowsy"),               # 19:00 困倦 → 疲労（疲劳警报）
            S(90, "bored"),                      # 23:00 厌烦，分数下降
            S(70, "bored", head="down"),         # 24:30 长时间低头且分数低 → 注意散漫（警报）
            S(60, head="down", face=False),      # 25:40 低头后脸丢失超过 5 秒 → 顔未検出（警報）
            S(80),                               # 26:40 恢复
        ],                                       # 28:00 暂停 5 分钟（休息）
        [
            S(180, "understand"),                # 28:00 继续
            S(150, face=False),                  # 31:00 离开座位 → 離席中，超过 2 分钟 → 不在（警报）
            S(150),                              # 33:30 回来
            S(240, "understand"),                # 36:00 理解，到 40:00 结束
        ],
    ]),
]


def main() -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(str(DEMO_DB) + suffix).unlink(missing_ok=True)
    rng = np.random.default_rng(20261218)
    real_time = attention_rules.time.time
    conn = session_store.connect(DEMO_DB)
    try:
        ids = [record(conn, lesson, rng) for lesson in LESSONS]
        print(f"标记中断：{session_store.mark_interrupted_sessions(conn)} 条")
    finally:
        attention_rules.time.time = real_time

    print(f"已写入 {DEMO_DB}\n")
    for sid in ids:
        d = report_data.load_session(conn, sid)
        s = d["session"]
        alerts = sorted({e["type"] for e in d["events"] if e["kind"] == "alert"})
        spatial = sorted({e["type"] for e in d["events"] if e["kind"] == "spatial"})
        print(f"#{sid} {s['course_name']} {s['status']} {s['seconds'] // 60}分{s['seconds'] % 60}秒 "
              f"平均 {s['avg_score']:.1f} 暂停 {len(d['pauses'])}")
        print(f"   空间状态 {spatial}\n   警报 {alerts}")
        for p in d["problems"]:
            print(f"   问题时段 {p['category']:12s} {p['start'] / 60:5.1f}–{p['end'] / 60:5.1f} 分")
        if d["feedback"]:
            fb = d["feedback"]
            print(f"   総評 {fb['summary']}")
            for seg in fb["segments"]:
                print(f"   ・{seg['text']}")
            if fb["more"]:
                print(f"   ほかに {fb['more']} か所")
            if fb["comparison"]:
                print(f"   比較 {fb['comparison']['text']}")
    conn.close()


if __name__ == "__main__":
    main()
