import pytest

from app import session_store
from app.attention_rules import AnalysisResult
from app.session_recorder import SessionRecorder

T0 = 1_000_000.0  # 墙上时间起点


def frame(score=80, fatigue=0.1, cognitive="Neutral", spatial="normal", has_face=True,
          pitch=0.0, yaw=0.0, alert=None) -> AnalysisResult:
    return AnalysisResult(
        score=score, status_text="", alert=alert, has_face=has_face, cognitive_state=cognitive,
        fatigue_index=fatigue, spatial_state=spatial, delta_pitch=pitch, delta_yaw=yaw,
    )


@pytest.fixture
def db(tmp_path):
    return tmp_path / "data" / "test.db"


@pytest.fixture
def conn(db):
    c = session_store.connect(db)
    yield c
    c.close()


def samples(conn, session_id):
    return [dict(r) for r in conn.execute("SELECT * FROM samples WHERE session_id = ? ORDER BY t", (session_id,))]


def events(conn, session_id, kind=None):
    sql = "SELECT * FROM events WHERE session_id = ?" + (" AND kind = ?" if kind else "") + " ORDER BY t_start, id"
    return [dict(r) for r in conn.execute(sql, (session_id, kind) if kind else (session_id,))]


# ---------- 表结构 ----------

def test_connect_creates_schema_once(db):
    c = session_store.connect(db)
    assert c.execute("PRAGMA user_version").fetchone()[0] == session_store.SCHEMA_VERSION
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"sessions", "samples", "events", "pauses"} <= tables
    c.close()
    session_store.connect(db).close()  # 再次打开不应重复建表


def test_connect_rejects_newer_schema(db):
    c = session_store.connect(db)
    c.execute("PRAGMA user_version = 99")
    c.close()
    with pytest.raises(RuntimeError):
        session_store.connect(db)


def make_v1_db(db):
    """表结构第 1 版（fatigue_index 不允许空值），含 1 条课程记录、3 秒样本、1 个事件"""
    import sqlite3
    db.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(db))
    c.executescript(session_store.SCHEMA.replace("fatigue_index   REAL,", "fatigue_index   REAL NOT NULL,"))
    c.execute("INSERT INTO sessions (started_at, ended_at, status) VALUES (?, ?, 'completed')", (T0, T0 + 3))
    c.executemany("INSERT INTO samples VALUES (1, ?, ?, 80.5, 0.25, 'Neutral', 'normal', 1.0, -1.5, NULL, 30)",
                  [(t, T0 + t) for t in range(3)])
    c.execute("INSERT INTO events (session_id, kind, type, t_start, t_end, wall_start) VALUES (1, 'spatial', 'away', 1, 2, ?)", (T0 + 1,))
    c.execute("PRAGMA user_version = 1")
    c.commit()
    with pytest.raises(sqlite3.IntegrityError):
        c.execute("UPDATE samples SET fatigue_index = NULL")
    c.close()


def table_columns(conn, table):
    return [tuple(r) for r in conn.execute(f"PRAGMA table_info({table})")]


def test_migrate_v1_keeps_data_and_allows_empty_fatigue(db, tmp_path):
    make_v1_db(db)
    c = session_store.connect(db)
    assert c.execute("PRAGMA user_version").fetchone()[0] == session_store.SCHEMA_VERSION
    rows = samples(c, 1)
    assert [r["t"] for r in rows] == [0, 1, 2]
    assert {k: rows[1][k] for k in ("wall_time", "score", "fatigue_index", "cognitive_state", "delta_pitch", "delta_yaw",
                                    "frame_count")} == {
        "wall_time": T0 + 1, "score": 80.5, "fatigue_index": 0.25, "cognitive_state": "Neutral", "delta_pitch": -1.5,
        "delta_yaw": None, "frame_count": 30}
    assert len(events(c, 1)) == 1
    with c:
        c.execute("UPDATE samples SET fatigue_index = NULL WHERE t = 0")
    # 升级后的表与新建的表相同，外键级联仍有效
    fresh = session_store.connect(tmp_path / "fresh.db")
    assert table_columns(c, "samples") == table_columns(fresh, "samples")
    fresh.close()
    assert session_store.delete_session(c, 1)
    assert c.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 0
    c.close()


def test_failed_migration_leaves_database_unchanged(db, monkeypatch):
    make_v1_db(db)
    good = session_store.MIGRATIONS[1]
    monkeypatch.setitem(session_store.MIGRATIONS, 1, good[:3] + ["ALTER TABLE no_such_table RENAME TO x"])
    with pytest.raises(Exception, match="no_such_table"):
        session_store.connect(db)
    monkeypatch.setitem(session_store.MIGRATIONS, 1, good)
    c = session_store.connect(db)                      # 修好后仍能从第 1 版升级，数据都在
    assert len(samples(c, 1)) == 3
    c.close()


def test_every_older_version_has_a_migration():
    assert sorted(session_store.MIGRATIONS) == list(range(1, session_store.SCHEMA_VERSION))


def test_fatigue_averages_known_frames_only(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for wall, fatigue in ((T0, 0.4), (T0 + 0.5, None), (T0 + 1.0, None), (T0 + 1.5, None)):
        rec.add_frame(frame(fatigue=fatigue, has_face=False), wall)
    rec.close(T0 + 2)
    assert [r["fatigue_index"] for r in samples(conn, sid)] == [pytest.approx(0.4), None]


def record_one_second(db, sid, wall=T0):
    rec = SessionRecorder(sid, wall, db)
    rec.add_frame(frame(), wall)
    rec.close(wall + 0.5)


def test_session_lifecycle(conn, db):
    sid = session_store.create_session(conn, T0)
    session_store.set_baseline(conn, sid, -4.5, 2.0)
    record_one_second(db, sid)
    assert session_store.finish_session(conn, sid, T0 + 60) is True
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    assert (row["status"], row["ended_at"], row["baseline_pitch"], row["baseline_yaw"]) == ("completed", T0 + 60, -4.5, 2.0)
    assert row["course_name"] is None


# ---------- 每秒汇总 ----------

def test_per_second_aggregation_rules(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    # 第 0 秒：4 帧
    rec.add_frame(frame(score=80, fatigue=0.1, cognitive="Confusion", pitch=-2.0, yaw=1.0), T0 + 0.0)
    rec.add_frame(frame(score=60, fatigue=0.3, cognitive="Neutral", pitch=None, yaw=None, has_face=False), T0 + 0.25)
    rec.add_frame(frame(score=70, fatigue=0.2, cognitive="Confusion", pitch=-4.0, yaw=3.0), T0 + 0.5)
    rec.add_frame(frame(score=90, fatigue=0.2, cognitive=None, spatial="head_down", pitch=-20.0, yaw=2.0), T0 + 0.75)
    # 第 1 秒：认知状态全为空
    rec.add_frame(frame(cognitive=None, has_face=False, pitch=None, yaw=None, spatial="away"), T0 + 1.2)
    rec.close(T0 + 1.5)

    s0, s1 = samples(conn, sid)
    assert s0["t"] == 0 and s0["frame_count"] == 4 and s0["wall_time"] == T0
    assert s0["score"] == pytest.approx(75.0)
    assert s0["fatigue_index"] == pytest.approx(0.2)
    assert s0["cognitive_state"] == "Confusion"  # 众数，忽略空值
    assert s0["spatial_state"] == "head_down"  # 最后一帧
    assert s0["face_ratio"] == pytest.approx(0.75)
    assert s0["delta_pitch"] == pytest.approx((-2.0 - 4.0 - 20.0) / 3)  # 只平均有值的帧
    assert s0["delta_yaw"] == pytest.approx(2.0)

    assert s1["t"] == 1 and s1["cognitive_state"] is None
    assert s1["delta_pitch"] is None and s1["face_ratio"] == 0.0


def test_cognitive_tie_takes_first_seen(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for i, state in enumerate(["Happiness", "Confusion", "Confusion", "Happiness"]):
        rec.add_frame(frame(cognitive=state), T0 + i * 0.2)
    rec.close(T0 + 0.9)
    assert samples(conn, sid)[0]["cognitive_state"] == "Happiness"


def test_each_full_second_is_committed_immediately(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for i in range(25):  # 0.0 ~ 2.4 秒，10 fps
        rec.add_frame(frame(), T0 + i * 0.1)
    # 另一个连接只能看到已提交的数据：第 0、1 秒已写入，第 2 秒还在汇总中
    other = session_store.connect(db)
    assert [s["t"] for s in samples(other, sid)] == [0, 1]
    other.close()
    rec.close(T0 + 2.5)
    assert [s["t"] for s in samples(conn, sid)] == [0, 1, 2]


# ---------- 暂停与听课时间轴 ----------

def test_pause_resume_keeps_timeline_continuous(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for i in range(35):  # 0.0 ~ 3.4 秒
        rec.add_frame(frame(spatial="head_down" if i >= 30 else "normal"), T0 + i * 0.1)
    rec.pause(T0 + 3.45)

    # 暂停点是最后一帧的听课时间（3.4），墙上时间记按下暂停的时刻
    pause = dict(conn.execute("SELECT * FROM pauses WHERE session_id = ?", (sid,)).fetchone())
    assert pause["t"] == pytest.approx(3.4) and pause["paused_at"] == T0 + 3.45 and pause["resumed_at"] is None
    # 暂停时关闭进行中的事件（止于最后一帧）
    (ev,) = events(conn, sid, "spatial")
    assert (ev["type"], ev["t_start"], ev["t_end"]) == ("head_down", pytest.approx(3.0), pytest.approx(3.4))

    # 暂停 10 分钟后继续：时间轴从暂停前最后一秒的下一秒接着走
    resume_wall = T0 + 600
    rec2 = SessionRecorder(sid, resume_wall, db)
    assert rec2.t_base == 4.0
    for i in range(15):
        rec2.add_frame(frame(), resume_wall + i * 0.1)
    rec2.close(resume_wall + 1.5)

    ts = [s["t"] for s in samples(conn, sid)]
    assert ts == [0, 1, 2, 3, 4, 5]
    pause = conn.execute("SELECT resumed_at FROM pauses WHERE session_id = ?", (sid,)).fetchone()
    assert pause["resumed_at"] == resume_wall
    # 墙上时间保留真实时刻，便于与外部问卷对齐
    assert samples(conn, sid)[4]["wall_time"] == resume_wall


def test_pause_without_frames_records_no_pause(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    rec.pause(T0 + 30)  # 例如校准刚结束、还没有监控帧就暂停
    assert conn.execute("SELECT COUNT(*) FROM pauses").fetchone()[0] == 0
    assert SessionRecorder(sid, T0 + 60, db).t_base == 0.0  # 继续后从 0 开始


def test_resume_continuous_when_last_frames_missing_before_pause(conn, db):
    """最后一帧在 2.98，3.05 才暂停：第 3 秒没有帧，继续后应从第 3 秒开始，而不是第 4 秒（#15）"""
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for i in range(150):  # 0.00 ~ 2.98 秒
        rec.add_frame(frame(), T0 + i * 0.02)
    rec.pause(T0 + 3.05)
    rec2 = SessionRecorder(sid, T0 + 100, db)
    assert rec2.t_base == 3.0
    rec2.add_frame(frame(), T0 + 100)
    rec2.close(T0 + 100.5)
    assert [s["t"] for s in samples(conn, sid)] == [0, 1, 2, 3]


def test_resume_after_frame_exactly_on_second_boundary(conn, db):
    """最后一帧恰在整秒（3.0）：它写成第 3 秒，继续后从第 4 秒开始，不重复"""
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    for i in range(7):  # 0.0 ~ 3.0 秒
        rec.add_frame(frame(), T0 + i * 0.5)
    rec.pause(T0 + 3.0)
    rec2 = SessionRecorder(sid, T0 + 100, db)
    assert rec2.t_base == 4.0
    rec2.add_frame(frame(), T0 + 100)
    rec2.close(T0 + 100.2)
    assert [s["t"] for s in samples(conn, sid)] == [0, 1, 2, 3, 4]


def test_resume_segment_starting_on_first_frame_then_paused(conn, db):
    """继续后只处理了一帧（t 恰为整数）就再次暂停：下一次继续不与它重复"""
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    rec.add_frame(frame(), T0 + 0.3)
    rec.pause(T0 + 0.5)
    rec = SessionRecorder(sid, T0 + 10, db)   # 继续：记录器在首帧时刻启动，首帧 t = 1.0
    rec.add_frame(frame(), T0 + 10)
    rec.pause(T0 + 10.2)
    rec = SessionRecorder(sid, T0 + 20, db)
    rec.add_frame(frame(), T0 + 20)
    rec.close(T0 + 20.5)
    assert [s["t"] for s in samples(conn, sid)] == [0, 1, 2]
    assert [p["t"] for p in conn.execute("SELECT t FROM pauses ORDER BY id")] == [pytest.approx(0.3), 1.0]


# ---------- 事件 ----------

def test_spatial_events_open_and_close_on_state_change(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    sequence = ["normal"] * 5 + ["head_down"] * 5 + ["distracted"] * 5 + ["normal"] * 5 + ["away"] * 3
    for i, state in enumerate(sequence):
        rec.add_frame(frame(spatial=state), T0 + i * 0.1)
    rec.close(T0 + 2.3)

    got = [(e["type"], round(e["t_start"], 2), round(e["t_end"], 2)) for e in events(conn, sid, "spatial")]
    # 结束时进行中的事件止于最后一帧（2.2），而不是结束时刻
    assert got == [("head_down", 0.5, 1.0), ("distracted", 1.0, 1.5), ("away", 2.0, 2.2)]
    assert all(e["wall_start"] == pytest.approx(T0 + e["t_start"]) for e in events(conn, sid, "spatial"))


def test_alerts_are_point_events(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    rec.add_frame(frame(), T0)
    rec.add_frame(frame(alert=("fatigue", "疲労アラート", "...")), T0 + 0.5)
    rec.close(T0 + 1)
    (ev,) = events(conn, sid, "alert")
    assert (ev["type"], ev["t_start"], ev["t_end"]) == ("fatigue", 0.5, 0.5)


# ---------- 崩溃遗留 ----------

def test_crash_keeps_committed_data_and_marks_interrupted(db):
    c = session_store.connect(db)
    sid = session_store.create_session(c, T0)
    rec = SessionRecorder(sid, T0, db)
    for i in range(30):  # 0.0 ~ 2.9 秒，之后崩溃：不调用 close / pause
        rec.add_frame(frame(spatial="away" if i >= 15 else "normal"), T0 + i * 0.1)
    del rec  # 模拟进程崩溃，未提交的第 2 秒丢失
    done = session_store.create_session(c, T0)
    record_one_second(db, done)
    session_store.finish_session(c, done, T0 + 5)
    empty_leftover = session_store.create_session(c, T0)  # 崩溃时还在校准期：没有任何数据
    c.close()

    c = session_store.connect(db)  # 下次启动
    assert session_store.mark_interrupted_sessions(c) == 1
    row = c.execute("SELECT status, ended_at FROM sessions WHERE id = ?", (sid,)).fetchone()
    assert row["status"] == "interrupted" and row["ended_at"] == pytest.approx(T0 + 1.0)
    assert [s["t"] for s in samples(c, sid)] == [0, 1]
    (ev,) = events(c, sid, "spatial")
    assert ev["t_end"] == 2.0  # 在最后一条样本末尾关闭
    assert c.execute("SELECT status FROM sessions WHERE id = ?", (done,)).fetchone()["status"] == "completed"
    assert c.execute("SELECT 1 FROM sessions WHERE id = ?", (empty_leftover,)).fetchone() is None  # 空的遗留记录被删除
    assert session_store.mark_interrupted_sessions(c) == 0
    c.close()


def test_deleting_session_cascades(conn, db):
    sid = session_store.create_session(conn, T0)
    rec = SessionRecorder(sid, T0, db)
    rec.add_frame(frame(spatial="away", alert=("absence", "a", "b")), T0)
    rec.pause(T0 + 0.5)
    with conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    for table in ("samples", "events", "pauses"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0



def test_finish_deletes_empty_session(conn, db):
    sid = session_store.create_session(conn, T0)
    session_store.set_baseline(conn, sid, 0.0, 0.0)
    rec = SessionRecorder(sid, T0, db)
    rec.pause(T0 + 1)  # 只有暂停点，没有任何每秒数据
    assert session_store.finish_session(conn, sid, T0 + 2) is False
    for table in ("sessions", "pauses"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
