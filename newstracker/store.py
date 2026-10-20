"""SQLite store for sessions and timestamped transcript segments (with FTS5 search)."""
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, asdict
from typing import List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          INTEGER PRIMARY KEY,
    source      TEXT NOT NULL,
    title       TEXT,
    is_live     INTEGER NOT NULL DEFAULT 0,
    status      TEXT NOT NULL DEFAULT 'starting',   -- starting|running|stopped|finished|error
    error       TEXT,
    started_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t_start     REAL NOT NULL,      -- seconds from the start of the stream
    t_end       REAL NOT NULL,
    wall_time   REAL NOT NULL,      -- unix time the words were spoken (approx.)
    text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS segments_by_session ON segments(session_id, t_start);
CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
    text, content='segments', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
    INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
    INSERT INTO segments_fts(segments_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


@dataclass
class Segment:
    id: int
    session_id: int
    t_start: float
    t_end: float
    wall_time: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Session:
    id: int
    source: str
    title: Optional[str]
    is_live: bool
    status: str
    error: Optional[str]
    started_at: float

    def to_dict(self) -> dict:
        return asdict(self)


def _fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 OR-query of its words."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", text.lower()) if len(w) > 2]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    # ---- sessions -------------------------------------------------------
    def create_session(self, source: str) -> Session:
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO sessions(source, started_at) VALUES (?, ?)", (source, time.time()))
        return self.get_session(cur.lastrowid)

    def update_session(self, session_id: int, **fields) -> None:
        allowed = {"title", "is_live", "status", "error", "started_at"}
        cols = {k: v for k, v in fields.items() if k in allowed}
        if not cols:
            return
        sets = ", ".join(f"{k} = ?" for k in cols)
        with self._lock, self._db:
            self._db.execute(f"UPDATE sessions SET {sets} WHERE id = ?", (*cols.values(), session_id))

    def get_session(self, session_id: int) -> Optional[Session]:
        with self._lock:
            r = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return _session(r) if r else None

    def list_sessions(self) -> List[Session]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        return [_session(r) for r in rows]

    def delete_session(self, session_id: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM segments WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    # ---- segments -------------------------------------------------------
    def add_segment(self, session_id: int, t_start: float, t_end: float,
                    wall_time: float, text: str) -> Segment:
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT INTO segments(session_id, t_start, t_end, wall_time, text) VALUES (?,?,?,?,?)",
                (session_id, t_start, t_end, wall_time, text))
        return Segment(cur.lastrowid, session_id, t_start, t_end, wall_time, text)

    def segments(self, session_id: int, since_id: int = 0) -> List[Segment]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM segments WHERE session_id = ? AND id > ? ORDER BY t_start",
                (session_id, since_id)).fetchall()
        return [_segment(r) for r in rows]

    def recent(self, session_id: int, seconds: float) -> List[Segment]:
        with self._lock:
            last = self._db.execute(
                "SELECT MAX(t_end) FROM segments WHERE session_id = ?", (session_id,)).fetchone()[0]
            if last is None:
                return []
            rows = self._db.execute(
                "SELECT * FROM segments WHERE session_id = ? AND t_end >= ? ORDER BY t_start",
                (session_id, last - seconds)).fetchall()
        return [_segment(r) for r in rows]

    def search(self, session_id: int, query: str, limit: int = 40) -> List[Segment]:
        q = _fts_query(query)
        if not q:
            return []
        with self._lock:
            rows = self._db.execute(
                """SELECT s.* FROM segments_fts f JOIN segments s ON s.id = f.rowid
                   WHERE segments_fts MATCH ? AND s.session_id = ?
                   ORDER BY bm25(segments_fts) LIMIT ?""",
                (q, session_id, limit)).fetchall()
        return [_segment(r) for r in rows]


def _session(r) -> Session:
    return Session(r["id"], r["source"], r["title"], bool(r["is_live"]), r["status"],
                   r["error"], r["started_at"])


def _segment(r) -> Segment:
    return Segment(r["id"], r["session_id"], r["t_start"], r["t_end"], r["wall_time"], r["text"])
