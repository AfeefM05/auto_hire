"""
database/db.py — SQLite schema and helper functions.
Single source of truth for every candidate, interaction, and system learning.
"""

import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DB_PATH

# ── Schema ─────────────────────────────────────────────────────────────────────

SCHEMA = """
PRAGMA journal_mode=WAL;   -- concurrent readers + one writer, safe for 24/7 use

-- ── Candidates ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS candidates (
    id                  TEXT PRIMARY KEY,   -- platform-native applicant ID
    name                TEXT,
    email               TEXT UNIQUE,
    phone               TEXT,
    platform            TEXT DEFAULT 'internshala',
    profile_url         TEXT,
    github_url          TEXT,
    resume_url          TEXT,
    raw_answers         TEXT,               -- JSON blob of screening Q→A pairs
    applied_at          DATETIME,
    ingested_at         DATETIME DEFAULT (datetime('now')),

    -- Scores
    total_score         REAL DEFAULT 0,
    tier                TEXT DEFAULT 'Unscored',
    score_breakdown     TEXT,               -- JSON {component: score}
    strikes             INTEGER DEFAULT 0,
    eliminated          BOOLEAN DEFAULT 0,

    -- Engagement state
    current_round       INTEGER DEFAULT 0,
    last_contacted_at   DATETIME,
    last_replied_at     DATETIME,
    gmail_thread_id     TEXT,
    conversation_status TEXT DEFAULT 'new', -- new|awaiting_reply|replied|closed

    -- Metadata
    notes               TEXT,
    tags                TEXT                -- JSON list of string tags
);

-- ── Email Interactions ────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS email_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    TEXT REFERENCES candidates(id),
    direction       TEXT CHECK(direction IN ('sent','received')),
    round           INTEGER,
    subject         TEXT,
    body            TEXT,
    sent_at         DATETIME,
    received_at     DATETIME,
    gmail_message_id TEXT,
    gmail_thread_id  TEXT,
    response_time_s  INTEGER     -- NULL for 'sent'; seconds since last outbound
);

-- ── Anti-Cheat Events ─────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS cheat_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id    TEXT REFERENCES candidates(id),
    event_type      TEXT,       -- ai_similarity|cross_copy|timing|phrase_match
    detail          TEXT,       -- JSON with evidence
    similarity      REAL,
    created_at      DATETIME DEFAULT (datetime('now'))
);

-- ── System Learnings ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS learnings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger_at_n    INTEGER,    -- after how many candidates this was generated
    report          TEXT,       -- JSON analysis report
    applied_to_scoring BOOLEAN DEFAULT 0,
    created_at      DATETIME DEFAULT (datetime('now'))
);

-- ── Score Calibration History ─────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS calibration_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    weight_snapshot TEXT,       -- JSON of ScoringWeights at that moment
    reason          TEXT,
    applied_at      DATETIME DEFAULT (datetime('now'))
);
"""

# ── Connection helper ──────────────────────────────────────────────────────────

@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, detect_types=sqlite3.PARSE_DECLTYPES)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.executescript(SCHEMA)
    print(f"[DB] Initialised → {DB_PATH}")


# ── Candidate CRUD ─────────────────────────────────────────────────────────────

def upsert_candidate(data: Dict[str, Any]) -> str:
    """Insert or update a candidate. Returns candidate id."""
    cols = ", ".join(data.keys())
    placeholders = ", ".join(["?"] * len(data))
    updates = ", ".join(f"{k}=excluded.{k}" for k in data if k != "id")
    sql = f"""
        INSERT INTO candidates ({cols}) VALUES ({placeholders})
        ON CONFLICT(id) DO UPDATE SET {updates}
    """
    with get_conn() as conn:
        conn.execute(sql, list(data.values()))
    return data["id"]


def get_candidate(candidate_id: str) -> Optional[Dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE id=?", (candidate_id,)
        ).fetchone()
    return dict(row) if row else None


def get_candidates_by_tier(tier: str) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM candidates WHERE tier=? AND eliminated=0 ORDER BY total_score DESC",
            (tier,)
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_candidates(limit: int = 9999) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM candidates ORDER BY total_score DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def count_candidates() -> int:
    with get_conn() as conn:
        return conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]


def update_candidate_score(candidate_id: str, total: float, tier: str, breakdown: dict):
    with get_conn() as conn:
        conn.execute(
            """UPDATE candidates SET total_score=?, tier=?, score_breakdown=?
               WHERE id=?""",
            (total, tier, json.dumps(breakdown), candidate_id)
        )


def add_strike(candidate_id: str, reason: str) -> int:
    """Adds a strike. Returns new strike count. Auto-eliminates at threshold."""
    from config import STRIKES_TO_ELIMINATE
    with get_conn() as conn:
        conn.execute(
            "UPDATE candidates SET strikes=strikes+1 WHERE id=?", (candidate_id,)
        )
        row = conn.execute(
            "SELECT strikes FROM candidates WHERE id=?", (candidate_id,)
        ).fetchone()
        strikes = row["strikes"]
        if strikes >= STRIKES_TO_ELIMINATE:
            conn.execute(
                "UPDATE candidates SET eliminated=1, tier='Rejected', conversation_status='closed' WHERE id=?",
                (candidate_id,)
            )
    return strikes


# ── Email log ─────────────────────────────────────────────────────────────────

def log_email(candidate_id: str, direction: str, round_: int, subject: str,
              body: str, gmail_message_id: str = None, gmail_thread_id: str = None,
              response_time_s: int = None):
    ts_col = "sent_at" if direction == "sent" else "received_at"
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(f"""
            INSERT INTO email_log
            (candidate_id, direction, round, subject, body, {ts_col},
             gmail_message_id, gmail_thread_id, response_time_s)
            VALUES (?,?,?,?,?,?,?,?,?)
        """, (candidate_id, direction, round_, subject, body, now,
              gmail_message_id, gmail_thread_id, response_time_s))


def get_conversation(candidate_id: str) -> List[Dict]:
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT * FROM email_log WHERE candidate_id=?
               ORDER BY COALESCE(sent_at, received_at)""",
            (candidate_id,)
        ).fetchall()
    return [dict(r) for r in rows]


# ── Anti-cheat log ────────────────────────────────────────────────────────────

def log_cheat_event(candidate_id: str, event_type: str, detail: dict, similarity: float = 0.0):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO cheat_events (candidate_id,event_type,detail,similarity) VALUES (?,?,?,?)",
            (candidate_id, event_type, json.dumps(detail), similarity)
        )


# ── Learnings ─────────────────────────────────────────────────────────────────

def save_learning(trigger_n: int, report: dict):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO learnings (trigger_at_n, report) VALUES (?,?)",
            (trigger_n, json.dumps(report))
        )


def get_latest_learning() -> Optional[Dict]:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM learnings ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    return dict(row) if row else None
