"""课程记录的 SQLite 存储（表结构见 docs/adr/0002-session-storage-schema.md）"""
import sqlite3
from pathlib import Path
from typing import List, Optional, Union

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "self_analysis.db"
SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE sessions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    course_name    TEXT,
    started_at     REAL NOT NULL,
    ended_at       REAL,
    status         TEXT NOT NULL CHECK (status IN ('recording', 'completed', 'interrupted')),
    baseline_pitch REAL,
    baseline_yaw   REAL
);

CREATE TABLE samples (
    session_id      INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t               INTEGER NOT NULL,
    wall_time       REAL NOT NULL,
    score           REAL NOT NULL,
    fatigue_index   REAL,
    cognitive_state TEXT,
    spatial_state   TEXT NOT NULL,
    face_ratio      REAL NOT NULL,
    delta_pitch     REAL,
    delta_yaw       REAL,
    frame_count     INTEGER NOT NULL,
    PRIMARY KEY (session_id, t)
);

CREATE TABLE events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('spatial', 'alert')),
    type       TEXT NOT NULL,
    t_start    REAL NOT NULL,
    t_end      REAL,
    wall_start REAL NOT NULL
);
CREATE INDEX idx_events_session ON events(session_id, t_start);

CREATE TABLE pauses (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t          REAL NOT NULL,
    paused_at  REAL NOT NULL,
    resumed_at REAL
);
CREATE INDEX idx_pauses_session ON pauses(session_id, t);
"""

PathLike = Union[str, Path]

# 旧版本 → 升到下一版本要执行的语句。以后改表结构：SCHEMA_VERSION 加 1、改 SCHEMA，再在这里加一项
MIGRATIONS = {
    1: [  # samples.fatigue_index 改为允许空值（#30）。SQLite 不能直接去掉 NOT NULL，需要重建表
        """CREATE TABLE samples_new (
            session_id      INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            t               INTEGER NOT NULL,
            wall_time       REAL NOT NULL,
            score           REAL NOT NULL,
            fatigue_index   REAL,
            cognitive_state TEXT,
            spatial_state   TEXT NOT NULL,
            face_ratio      REAL NOT NULL,
            delta_pitch     REAL,
            delta_yaw       REAL,
            frame_count     INTEGER NOT NULL,
            PRIMARY KEY (session_id, t)
        )""",
        """INSERT INTO samples_new (session_id, t, wall_time, score, fatigue_index, cognitive_state, spatial_state,
                                    face_ratio, delta_pitch, delta_yaw, frame_count)
           SELECT session_id, t, wall_time, score, fatigue_index, cognitive_state, spatial_state,
                  face_ratio, delta_pitch, delta_yaw, frame_count FROM samples""",
        "DROP TABLE samples",
        "ALTER TABLE samples_new RENAME TO samples",
    ],
}


def _migrate(conn: sqlite3.Connection) -> None:
    """把旧数据库逐版本升到 SCHEMA_VERSION。整个过程是一个事务，失败时保持原样"""
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        # 拿到写锁后重新读版本：可能已被另一个连接升级
        for version in range(conn.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION):
            for statement in MIGRATIONS[version]:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {version + 1}")


def connect(db_path: Optional[PathLike] = None) -> sqlite3.Connection:
    """打开数据库（默认 DEFAULT_DB_PATH，调用时解析，便于测试替换）；首次使用时建表。连接只能在创建它的线程内使用。"""
    db_path = Path(db_path if db_path is not None else DEFAULT_DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # 删除的数据用 0 覆盖、不留在文件的空闲空间里（#17）；默认值取决于 SQLite 的编译选项，因此显式开启
    conn.execute("PRAGMA secure_delete = ON")
    conn.execute("PRAGMA journal_mode = WAL")

    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        with conn:
            conn.executescript(SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    elif version < SCHEMA_VERSION:
        try:
            _migrate(conn)
        except Exception:
            conn.close()
            raise
    elif version > SCHEMA_VERSION:
        conn.close()
        raise RuntimeError(f"数据库表结构版本 {version} 高于程序支持的 {SCHEMA_VERSION}：{db_path}")
    return conn


def create_session(conn: sqlite3.Connection, started_at: float) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO sessions (started_at, status) VALUES (?, 'recording')", (started_at,)
        )
    return cur.lastrowid


def set_baseline(conn: sqlite3.Connection, session_id: int, pitch: float, yaw: float) -> None:
    with conn:
        conn.execute(
            "UPDATE sessions SET baseline_pitch = ?, baseline_yaw = ? WHERE id = ?",
            (float(pitch), float(yaw), session_id),
        )


def _clean_name(name: Optional[str]) -> Optional[str]:
    return (name or "").strip() or None


def set_course_name(conn: sqlite3.Connection, session_id: int, name: Optional[str]) -> None:
    """课程名去除首尾空白；空字符串视为未填写"""
    with conn:
        conn.execute("UPDATE sessions SET course_name = ? WHERE id = ?", (_clean_name(name), session_id))


def rename_session(conn: sqlite3.Connection, session_id: int, name: Optional[str]) -> bool:
    """报告页改课程名（#10）：规则同 set_course_name；记录中的课不改。返回是否改了"""
    with conn:
        cur = conn.execute(
            "UPDATE sessions SET course_name = ? WHERE id = ? AND status != 'recording'",
            (_clean_name(name), session_id),
        )
    return cur.rowcount > 0


def delete_session(conn: sqlite3.Connection, session_id: int) -> bool:
    """
    报告页删除记录（#10）：样本、事件、暂停随外键级联删除；记录中的课不删。返回是否删了。
    删除后把 WAL 写回主库并清空（#17），否则 WAL 里仍留着这些数据写入时的旧页面。
    """
    with conn:
        cur = conn.execute("DELETE FROM sessions WHERE id = ? AND status != 'recording'", (session_id,))
    if cur.rowcount == 0:
        return False
    if not truncate_wal(conn):
        print("⚠️ 删除后未能清空 WAL（另一连接正在读取），旧数据留在 WAL 中，直到最后一个连接关闭时写回并删除")
    return True


def truncate_wal(conn: sqlite3.Connection) -> bool:
    """
    把 WAL 中的内容写回主库并把 WAL 截断为 0 字节。有其他连接仍在读取旧快照时无法完成（返回 False）；
    这时 SQLite 会在最后一个连接关闭时写回并删除 WAL。等待写锁最多为连接的 busy timeout（默认 5 秒）。
    """
    busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    return busy == 0


def list_course_names(conn: sqlite3.Connection) -> List[str]:
    """已使用过的课程名，最近使用的在前"""
    rows = conn.execute(
        "SELECT course_name FROM sessions WHERE course_name IS NOT NULL"
        " GROUP BY course_name ORDER BY MAX(started_at) DESC"
    ).fetchall()
    return [r[0] for r in rows]


def finish_session(conn: sqlite3.Connection, session_id: int, ended_at: float) -> bool:
    """
    正常结束（Stop 或关闭窗口）。一秒数据都没有的记录（如校准期内就终了）直接删除。
    返回 True 表示记录被保留，False 表示因为是空记录而被删除。
    """
    with conn:
        if _is_empty(conn, session_id):
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return False
        conn.execute(
            "UPDATE sessions SET status = 'completed', ended_at = ? WHERE id = ? AND status = 'recording'",
            (ended_at, session_id),
        )
    return True


def _is_empty(conn: sqlite3.Connection, session_id: int) -> bool:
    return conn.execute("SELECT 1 FROM samples WHERE session_id = ? LIMIT 1", (session_id,)).fetchone() is None


def mark_interrupted_sessions(conn: sqlite3.Connection) -> int:
    """
    程序启动时调用：仍为 recording 的记录是崩溃遗留，改为 interrupted。
    遗留的未关闭事件在最后一条每秒样本的末尾关闭；ended_at 取最后一条样本的墙上时间。
    没有任何数据的遗留记录直接删除。返回标记为 interrupted 的记录数。
    """
    rows = conn.execute("SELECT id FROM sessions WHERE status = 'recording'").fetchall()
    marked = 0
    with conn:
        for (session_id,) in rows:
            if _is_empty(conn, session_id):
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                continue
            marked += 1
            last = conn.execute(
                "SELECT t, wall_time FROM samples WHERE session_id = ? ORDER BY t DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            last_end: Optional[float] = last["t"] + 1 if last else None
            last_wall: Optional[float] = last["wall_time"] if last else None
            conn.execute(
                "UPDATE events SET t_end = MAX(t_start, COALESCE(?, t_start)) WHERE session_id = ? AND t_end IS NULL",
                (last_end, session_id),
            )
            conn.execute(
                "UPDATE sessions SET status = 'interrupted', ended_at = COALESCE(?, started_at) WHERE id = ?",
                (last_wall, session_id),
            )
    return marked
