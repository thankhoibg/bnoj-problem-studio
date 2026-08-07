from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import GenerationOptions, ProblemPackage


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "bnoj.sqlite3"


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db() -> None:
    with _connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                problem_code TEXT NOT NULL,
                idea TEXT NOT NULL,
                options_json TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS revisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                version INTEGER NOT NULL,
                package_json TEXT NOT NULL,
                change_note TEXT NOT NULL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(job_id, version)
            );
            """
        )
        db.execute(
            "UPDATE jobs SET status='failed', error='App đã dừng khi tác vụ đang chạy.', updated_at=? "
            "WHERE status IN ('queued','running')",
            (_now(),),
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_job(problem_code: str, idea: str, options: GenerationOptions, model: str) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = _now()
    with _connect() as db:
        db.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, 'queued', NULL, ?, ?)",
            (job_id, problem_code, idea, options.model_dump_json(), model, now, now),
        )
    return job_id


def set_job_status(job_id: str, status: str, error: str | None = None) -> None:
    with _connect() as db:
        db.execute(
            "UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?",
            (status, error, _now(), job_id),
        )


def add_revision(
    job_id: str,
    package: ProblemPackage,
    change_note: str,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> int:
    with _connect() as db:
        version = int(db.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM revisions WHERE job_id=?", (job_id,)
        ).fetchone()[0])
        cursor = db.execute(
            """INSERT INTO revisions
               (job_id, version, package_json, change_note, prompt_tokens, completion_tokens, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (job_id, version, package.model_dump_json(), change_note,
             prompt_tokens, completion_tokens, _now()),
        )
        return int(cursor.lastrowid)


def list_jobs(limit: int = 100) -> list[dict[str, Any]]:
    with _connect() as db:
        rows = db.execute(
            """SELECT j.*, COUNT(r.id) AS revision_count
               FROM jobs j LEFT JOIN revisions r ON r.job_id=j.id
               GROUP BY j.id ORDER BY j.created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_job(job_id: str) -> dict[str, Any] | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def get_revisions(job_id: str) -> list[dict[str, Any]]:
    with _connect() as db:
        rows = db.execute(
            "SELECT * FROM revisions WHERE job_id=? ORDER BY version DESC", (job_id,)
        ).fetchall()
    return [dict(row) for row in rows]


def get_revision(revision_id: int) -> tuple[dict[str, Any], ProblemPackage] | None:
    with _connect() as db:
        row = db.execute("SELECT * FROM revisions WHERE id=?", (revision_id,)).fetchone()
    if not row:
        return None
    data = dict(row)
    return data, ProblemPackage.model_validate_json(data["package_json"])


def get_options(job_id: str) -> GenerationOptions:
    job = get_job(job_id)
    if not job:
        raise KeyError(job_id)
    return GenerationOptions.model_validate_json(job["options_json"])

