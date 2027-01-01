"""The request log (SQLite). Every answer is recorded here, and the good Gemini answers become
exam questions (held out) or training data (everything else). A row's held-out flag is set once,
when it is logged, and never changes, so exam rows can never leak into training.
"""

import json
import sqlite3
import time

from src import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    week        INTEGER,            -- NULL for chat messages
    job         TEXT NOT NULL,
    message     TEXT NOT NULL,
    model       TEXT NOT NULL,
    answer_json TEXT,               -- NULL when the model did not return valid JSON
    raw         TEXT,
    valid       INTEGER NOT NULL,
    problem     TEXT,
    gold_json   TEXT,               -- the desk's true answer, when we know it
    held_out    INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER
);
CREATE TABLE IF NOT EXISTS routing (
    job        TEXT PRIMARY KEY,
    model      TEXT NOT NULL,
    since_ts   REAL NOT NULL,
    exam_score REAL
);
CREATE TABLE IF NOT EXISTS exams (
    id         INTEGER PRIMARY KEY,
    ts         REAL NOT NULL,
    model      TEXT NOT NULL,
    job        TEXT NOT NULL,
    n          INTEGER NOT NULL,
    score      REAL NOT NULL,       -- agreement with Gemini on held-out answers
    gold_score REAL,                -- agreement with the desk's true answers
    passed     INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    name          TEXT PRIMARY KEY,
    source        TEXT NOT NULL,
    registered_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS spot_checks (
    id          INTEGER PRIMARY KEY,
    ts          REAL NOT NULL,
    job         TEXT NOT NULL,
    model       TEXT NOT NULL,      -- the local model that answered
    agree       INTEGER NOT NULL,   -- did it agree with the teacher?
    student_right INTEGER,          -- did it match the desk's true answer? (NULL when unknown)
    teacher_right INTEGER
);
CREATE TABLE IF NOT EXISTS handbacks (
    job   TEXT NOT NULL,
    model TEXT NOT NULL,            -- this model may not take the job again
    ts    REAL NOT NULL,
    PRIMARY KEY (job, model)
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def connect(path=None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")   # the router and the watcher run in two terminals
    conn.executescript(SCHEMA)
    from src.desk import JOBS
    now = time.time()
    for job in JOBS:
        conn.execute("INSERT OR IGNORE INTO routing(job, model, since_ts) VALUES (?, ?, ?)",
                     (job, config.BIG_MODEL, now))
    conn.execute("INSERT OR IGNORE INTO models(name, source, registered_ts) VALUES (?, 'ollama', 0)",
                 (config.SMALL_MODEL,))
    conn.commit()
    return conn


# --- meta / activity -----------------------------------------------------------------
def get_meta(conn, key, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn, key, value):
    conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))
    conn.commit()


def touch(conn):
    """Mark the desk as busy right now."""
    set_meta(conn, "last_activity", time.time())


def last_activity(conn) -> float:
    return float(get_meta(conn, "last_activity", 0))


# --- routing ----------------------------------------------------------------------
def routing(conn) -> dict[str, str]:
    return {r["job"]: r["model"] for r in conn.execute("SELECT job, model FROM routing ORDER BY job")}


def owner(conn, job: str) -> str:
    return routing(conn)[job]


def set_owner(conn, job: str, model: str, score: float | None):
    conn.execute("UPDATE routing SET model = ?, since_ts = ?, exam_score = ? WHERE job = ?",
                 (model, time.time(), score, job))
    conn.commit()


def owner_since(conn, job: str) -> float:
    return conn.execute("SELECT since_ts FROM routing WHERE job = ?", (job,)).fetchone()[0]


# --- spot checks and hand-backs -----------------------------------------------------
def local_answer_count(conn, job: str, model: str) -> int:
    return conn.execute("SELECT COUNT(*) FROM requests WHERE job = ? AND model = ?", (job, model)).fetchone()[0]


def log_spot_check(conn, *, job, model, agree, student_right, teacher_right):
    conn.execute("INSERT INTO spot_checks(ts, job, model, agree, student_right, teacher_right) "
                 "VALUES (?, ?, ?, ?, ?, ?)",
                 (time.time(), job, model, int(agree),
                  None if student_right is None else int(student_right),
                  None if teacher_right is None else int(teacher_right)))
    conn.commit()


def spot_check_stats(conn, job: str, model: str, since: float) -> tuple[int, int]:
    """(checks, agreements) for `model` on `job` since it took the job."""
    n, agree = conn.execute("SELECT COUNT(*), COALESCE(SUM(agree), 0) FROM spot_checks "
                            "WHERE job = ? AND model = ? AND ts >= ?", (job, model, since)).fetchone()
    return n, agree


def log_handback(conn, job: str, model: str):
    conn.execute("INSERT OR REPLACE INTO handbacks(job, model, ts) VALUES (?, ?, ?)", (job, model, time.time()))
    conn.commit()


def was_handed_back(conn, job: str, model: str) -> bool:
    return conn.execute("SELECT 1 FROM handbacks WHERE job = ? AND model = ?", (job, model)).fetchone() is not None


# --- requests ---------------------------------------------------------------------
def log_request(conn, *, week, job, message, model, answer, raw, valid, problem, gold, latency_ms):
    held_out = 0
    if model == config.BIG_MODEL and valid:
        # Every HELD_OUT_EVERY-th good Gemini answer for this job goes to the exam set.
        count = conn.execute("SELECT COUNT(*) FROM requests WHERE job = ? AND model = ? AND valid = 1",
                             (job, model)).fetchone()[0]
        held_out = int(count % config.HELD_OUT_EVERY == config.HELD_OUT_EVERY - 1)
    conn.execute(
        "INSERT INTO requests(ts, week, job, message, model, answer_json, raw, valid, problem, gold_json, "
        "held_out, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (time.time(), week, job, message, model,
         json.dumps(answer, ensure_ascii=False) if answer is not None else None, raw,
         int(valid), problem or None, json.dumps(gold, ensure_ascii=False) if gold else None,
         held_out, latency_ms))
    conn.commit()


def week_exists(conn, week: int) -> bool:
    return conn.execute("SELECT 1 FROM requests WHERE week = ? LIMIT 1", (week,)).fetchone() is not None


def held_out_rows(conn, job: str) -> list[tuple[str, dict, dict | None]]:
    """Exam questions: (message, Gemini's answer, true answer or None).
    A question whose message was already a worked example before it may have been trained on, so it is skipped."""
    rows = conn.execute(
        "SELECT message, answer_json, gold_json FROM requests h "
        "WHERE job = ? AND model = ? AND valid = 1 AND held_out = 1 AND NOT EXISTS ("
        "  SELECT 1 FROM requests r WHERE r.model = h.model AND r.valid = 1 AND r.held_out = 0 "
        "  AND r.job = h.job AND r.message = h.message AND r.id < h.id) "
        "ORDER BY id",
        (job, config.BIG_MODEL))
    return [(r["message"], json.loads(r["answer_json"]), json.loads(r["gold_json"]) if r["gold_json"] else None)
            for r in rows]


def training_rows(conn) -> list[tuple[str, str, dict]]:
    """Worked examples: (job, message, Gemini's answer) for every good answer not kept for exams.
    When a message was logged more than once, its first copy decides: an exam question stays out of training,
    and a worked example stays in even if a later copy is held out (held_out_rows skips that copy)."""
    rows = conn.execute(
        "SELECT job, message, answer_json FROM requests r "
        "WHERE model = ? AND valid = 1 AND held_out = 0 AND NOT ("
        "  SELECT f.held_out FROM requests f WHERE f.model = r.model AND f.valid = 1 "
        "  AND f.job = r.job AND f.message = r.message ORDER BY f.id LIMIT 1) "
        "ORDER BY id", (config.BIG_MODEL,))
    return [(r["job"], r["message"], json.loads(r["answer_json"])) for r in rows]


def week_rows(conn):
    return conn.execute(
        "SELECT week, job, model, answer_json, gold_json, valid FROM requests "
        "WHERE week IS NOT NULL ORDER BY week, id").fetchall()


# --- exams and models -------------------------------------------------------------
def log_exam(conn, *, model, job, n, score, gold_score, passed):
    conn.execute("INSERT INTO exams(ts, model, job, n, score, gold_score, passed) VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (time.time(), model, job, n, score, gold_score, int(passed)))
    conn.commit()


def exam_history(conn):
    return conn.execute("SELECT * FROM exams ORDER BY id").fetchall()


def registered_models(conn) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM models ORDER BY registered_ts, name")]


def register_model(conn, name: str, source: str):
    conn.execute("INSERT OR REPLACE INTO models(name, source, registered_ts) VALUES (?, ?, ?)",
                 (name, source, time.time()))
    conn.commit()
