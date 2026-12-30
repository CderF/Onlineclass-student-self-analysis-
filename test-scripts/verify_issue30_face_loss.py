"""
#30、#36 看不到脸时的规则与数据库升级的专项验证（补充 tests/test_attention_rules.py、tests/test_session_store.py）

运行：在仓库根目录执行（无窗口，约 30 秒，不需要模型权重）
    python test-scripts/verify_issue30_face_loss.py

检查项：
  1. 合成一节课，经真实 AttentionAnalyzer → SessionRecorder → 报告数据 / CSV，核对空间状态、疲劳指数、疲劳时段、警报
  2. 报告页 90 分钟课程的疲劳曲线在离席期间断开（取色核对，曲线降采样后仍然断开）
  3. 60 节 90 分钟的第 1 版数据库升级：逐行不变、耗时
  4. 升级中途进程被 SIGKILL：数据完整，再次打开时重新升级
数据库写在临时目录，不碰 data/。任一检查失败时退出码为 1。
"""
import csv
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402

from app import attention_rules, export_csv, report_data, session_store  # noqa: E402
from app.attention_rules import COGNITIVE_STATES, AnalysisResult, AttentionAnalyzer  # noqa: E402
from app.session_recorder import SessionRecorder  # noqa: E402

T0 = 1_760_000_000.0
FPS = 20
failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        failures.append(name)


def verify_lesson(tmp):
    neutral = np.eye(len(COGNITIVE_STATES))[COGNITIVE_STATES.index("Neutral")]
    up, down = (neutral, 0.3, 0.1, 0.0, 0.0), (neutral, 0.3, 0.1, -25.0, 0.0)
    drowsy, lost = (neutral, 0.1, 0.1, 0.0, 0.0), (None,) * 5
    scenes = [
        (60, up), (3, down), (57, up),      # 0:00 低过一次头
        (150, lost),                        # 2:00 抬头后离席：away → absent
        (60, up),                           # 4:30
        (60, drowsy), (90, lost),           # 5:30 困倦；6:30 困倦中离席：不弹疲劳警报，疲劳时段不延伸
        (60, up),                           # 8:00
        (10, down), (200, lost),            # 9:00 低头后脸被挡住：hidden_notes → absent
        (30, up),                           # 12:30
    ]
    db = tmp / "lesson.db"
    conn = session_store.connect(db)
    sid = session_store.create_session(conn, T0)
    now = [T0]
    real, attention_rules.time.time = attention_rules.time.time, lambda: now[0]
    try:
        analyzer, recorder = AttentionAnalyzer(), SessionRecorder(sid, T0, db)
        n = 0
        for seconds, frame in scenes:
            for _ in range(seconds * FPS):
                now[0] = T0 + n / FPS
                recorder.add_frame(analyzer.process_frame(*frame), now[0])
                n += 1
        recorder.close(T0 + n / FPS)
    finally:
        attention_rules.time.time = real
    session_store.finish_session(conn, sid, now[0])

    d = report_data.load_session(conn, sid)
    events = [(e["type"], round(e["t_start"]), round(e["t_end"])) for e in d["events"] if e["kind"] == "spatial"]
    check("空间状态区间", events == [
        ("head_down", 60, 63), ("away", 120, 240), ("absent", 240, 270), ("away", 390, 480),
        ("head_down", 540, 550), ("hidden_notes", 550, 670), ("absent", 670, 750)], str(events))
    empty = [s["t"] for s in d["samples"] if s["fatigue_index"] is None]
    # 每次离席：丢失 5 秒后开始为空，回来重新累计 7.5 秒后结束
    expect = [*range(125, 278), *range(395, 488), *range(555, 758)]
    check("疲劳指数为空的区间", len(set(empty) ^ set(expect)) <= 6, f"{len(empty)} 秒，预期约 {len(expect)} 秒")
    fatigue = [(p["start"], p["end"]) for p in d["problems"] if p["category"] == "fatigue"]
    check("疲劳时段不延伸到离席期间（最多 5 秒）", len(fatigue) == 1 and 330 <= fatigue[0][0] and fatigue[0][1] <= 396, str(fatigue))
    away = [(120, 270), (390, 480), (550, 750)]
    wrong = [e for e in d["events"] if e["kind"] == "alert" and e["type"] == "fatigue"
             and any(a + 5 < e["t_start"] < b for a, b in away)]
    check("离席期间没有疲劳警报", not wrong and any(e["type"] == "fatigue" for e in d["events"]), str(wrong))

    folder = Path(export_csv.export(conn, tmp)["dir"])
    with open(folder / "samples.csv", encoding=export_csv.ENCODING, newline="") as f:
        cells = {int(r["t"]): r["fatigue_index"] for r in csv.DictReader(f)}
    check("CSV 中同样为空", sorted(t for t, v in cells.items() if v == "") == empty)
    conn.close()


def verify_chart(tmp):
    """90 分钟，30:00–50:00 疲劳指数为空：疲劳曲线那一行在这段没有曲线颜色的像素"""
    import PyQt5.QtWebEngineWidgets  # noqa: F401  必须早于创建 QApplication
    from PyQt5 import sip
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication
    from app.view.report_interface import ReportInterface
    app = QApplication.instance() or QApplication(sys.argv)
    db = tmp / "chart.db"
    conn = session_store.connect(db)
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    rng = np.random.default_rng(30)
    for t in range(5400):
        rec.add_frame(AnalysisResult(80, "", None, True, "Neutral", None if 1800 <= t < 3000 else float(rng.uniform(0.4, 0.6)),
                                     "normal", 0.0, 0.0), T0 + t)
    rec.close(T0 + 5400)
    session_store.finish_session(conn, sid, T0 + 5400)
    conn.close()
    session_store.DEFAULT_DB_PATH = db
    report = ReportInterface()
    report.resize(1280, 1500)
    report.show()

    def js(code):
        box = []
        report.page.runJavaScript(code, box.append)
        for _ in range(200):
            if box:
                return box[0]
            QTest.qWait(20)

    for _ in range(200):
        if js("document.body && document.body.dataset.state") == "ready":
            break
        QTest.qWait(50)
    count = """((from, to) => {
        const el = document.getElementById('score-chart'), chart = echarts.getInstanceByDom(el);
        const px = (m, v) => chart.convertToPixel({xAxisIndex: 1, yAxisIndex: 1}, [m, v]);
        const [x0, y0] = px(from, 0.65), [x1, y1] = px(to, 0.35), c = el.querySelector('canvas'), k = c.width / c.clientWidth;
        const d = c.getContext('2d').getImageData(x0 * k, y0 * k, (x1 - x0) * k, (y1 - y0) * k).data;
        let n = 0;
        for (let i = 0; i < d.length; i += 4) if (d[i + 3] > 200 && Math.abs(d[i] - 82) < 12 && Math.abs(d[i + 2] - 78) < 12) n++;
        return n;
    })"""
    inside, outside = js(f"{count}(31, 49)"), js(f"{count}(11, 29)")
    check("疲劳曲线在为空的区间断开", inside == 0 and (outside or 0) > 100, f"区间内 {inside} 像素，区间外 {outside} 像素")
    check("报告页没有 JS 错误", report.page.js_errors == [], str(report.page.js_errors[:2]))
    report.shutdown()
    sip.delete(report)
    app.processEvents()


def make_v1(path, lessons, seconds=5400):
    c = sqlite3.connect(str(path))
    c.execute("PRAGMA journal_mode = WAL")
    c.executescript(session_store.SCHEMA.replace("fatigue_index   REAL,", "fatigue_index   REAL NOT NULL,"))
    for i in range(1, lessons + 1):
        start = T0 + i * 86400
        c.execute("INSERT INTO sessions VALUES (?, '数学', ?, ?, 'completed', 0, 0)", (i, start, start + seconds))
        c.executemany("INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, 'normal', 1.0, ?, NULL, 30)", (
            (i, t, start + t, 50 + (t * i) % 50 + 0.123, (t % 97) / 100, COGNITIVE_STATES[t % 4] if t % 5 else None, -t / 7)
            for t in range(seconds)))
    c.execute("PRAGMA user_version = 1")
    c.commit()
    c.close()


def digest(path):
    import hashlib
    c = sqlite3.connect(str(path))
    h = hashlib.sha256()
    for table in ("sessions", "samples", "events", "pauses"):
        for row in c.execute(f"SELECT * FROM {table} ORDER BY 1, 2"):
            h.update(repr(row).encode())
    version, ok = c.execute("PRAGMA user_version").fetchone()[0], c.execute("PRAGMA integrity_check").fetchone()[0]
    c.close()
    return h.hexdigest(), version, ok


def verify_migration(tmp):
    db = tmp / "v1.db"
    make_v1(db, 60)
    before = digest(db)
    killed = tmp / "killed.db"
    killed.write_bytes(db.read_bytes())

    t = time.perf_counter()
    session_store.connect(db).close()
    seconds = time.perf_counter() - t
    after = digest(db)
    check("第 1 版数据库升级后逐行不变", before[1] == 1 and after == (before[0], session_store.SCHEMA_VERSION, "ok"), str(after[1:]))
    check("60 节 90 分钟的数据库升级 < 5 秒（只在第一次打开时）", seconds < 5, f"{seconds:.2f} 秒")

    # 子进程执行到删除旧表之后、提交之前停住，此时强制结束
    code = f"""
import sys, time; sys.path.insert(0, {str(ROOT)!r})
from app import session_store
class Stop(list):
    def __iter__(self):
        yield from list.__iter__(self)
        print("reached", flush=True); time.sleep(60)
session_store.MIGRATIONS[1] = Stop(session_store.MIGRATIONS[1])
session_store.connect({str(killed)!r})
"""
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    reached = child.stdout.readline().strip()
    child.send_signal(signal.SIGKILL)
    child.wait()
    check("升级中途被 SIGKILL 后数据库保持第 1 版且完整", reached == "reached" and digest(killed) == before)
    session_store.connect(killed).close()
    check("再次打开时完成升级，数据不变", digest(killed) == after)


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        verify_lesson(tmp)
        verify_migration(tmp)
        verify_chart(tmp)
    print(f"\n{'全部通过' if not failures else '失败：' + '、'.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
