from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .images import ProblemImage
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
            CREATE TABLE IF NOT EXISTS job_images (
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                name TEXT NOT NULL,
                mime TEXT NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY (job_id, position)
            );
            CREATE TABLE IF NOT EXISTS themis_checkers (
                revision_id INTEGER NOT NULL,
                fingerprint TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                exe BLOB NOT NULL,
                summary TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (revision_id, fingerprint)
            );
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
                source_revision_id INTEGER NOT NULL,
                result_revision_id INTEGER,
                status TEXT NOT NULL,
                progress TEXT NOT NULL DEFAULT '',
                verdict TEXT,
                report_json TEXT,
                tests_zip BLOB,
                error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        columns = {row[1] for row in db.execute("PRAGMA table_info(job_images)")}
        if "text" not in columns:  # nâng cấp CSDL cũ
            db.execute("ALTER TABLE job_images ADD COLUMN text TEXT NOT NULL DEFAULT ''")
        db.execute(
            "UPDATE jobs SET status='failed', error='App đã dừng khi tác vụ đang chạy.', updated_at=? "
            "WHERE status IN ('queued','running')",
            (_now(),),
        )
        db.execute(
            "UPDATE verifications SET status='failed', error='App đã dừng khi đang kiểm chứng.', updated_at=? "
            "WHERE status IN ('queued','running')",
            (_now(),),
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def create_job(
    problem_code: str,
    idea: str,
    options: GenerationOptions,
    model: str,
    images: list[ProblemImage] | None = None,
) -> str:
    job_id = uuid.uuid4().hex[:12]
    now = _now()
    with _connect() as db:
        db.execute(
            "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, 'queued', NULL, ?, ?)",
            (job_id, problem_code, idea, options.model_dump_json(), model, now, now),
        )
        db.executemany(
            "INSERT INTO job_images (job_id, position, name, mime, data, text) VALUES (?, ?, ?, ?, ?, ?)",
            [(job_id, i, img.name, img.mime, img.data, img.text) for i, img in enumerate(images or [])],
        )
    return job_id


def get_job_images(job_id: str) -> list[ProblemImage]:
    with _connect() as db:
        rows = db.execute(
            "SELECT name, mime, data, text FROM job_images WHERE job_id=? ORDER BY position", (job_id,)
        ).fetchall()
    return [ProblemImage(data=bytes(row["data"]), mime=row["mime"], name=row["name"], text=row["text"] or "")
            for row in rows]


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
            """SELECT j.*, COUNT(r.id) AS revision_count,
                      (SELECT COUNT(*) FROM job_images i WHERE i.job_id=j.id) AS image_count,
                      (SELECT v.status FROM verifications v WHERE v.job_id=j.id
                       ORDER BY v.id DESC LIMIT 1) AS verify_status,
                      (SELECT v.verdict FROM verifications v WHERE v.job_id=j.id
                       ORDER BY v.id DESC LIMIT 1) AS verify_verdict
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



def set_problem_code(job_id: str, problem_code: str) -> None:
    """Đổi mã bài của một lần chạy (ví dụ mã do AI đọc từ đề bị sai)."""
    with _connect() as db:
        cursor = db.execute(
            "UPDATE jobs SET problem_code=?, updated_at=? WHERE id=?",
            (problem_code, _now(), job_id),
        )
        if cursor.rowcount == 0:
            raise KeyError(job_id)


# ---- Kiểm chứng kiểu AutoCode ----

_VERIFICATION_FIELDS = {
    "status", "progress", "verdict", "report_json", "tests_zip", "error", "result_revision_id",
}


def create_verification(job_id: str, source_revision_id: int) -> int:
    now = _now()
    with _connect() as db:
        cursor = db.execute(
            "INSERT INTO verifications (job_id, source_revision_id, status, created_at, updated_at) "
            "VALUES (?, ?, 'queued', ?, ?)",
            (job_id, source_revision_id, now, now),
        )
        return int(cursor.lastrowid)


def update_verification(verification_id: int, **fields: Any) -> None:
    unknown = set(fields) - _VERIFICATION_FIELDS
    if unknown:
        raise ValueError(f"Trường không hợp lệ: {unknown}")
    assignments = ", ".join(f"{name}=?" for name in fields)
    with _connect() as db:
        db.execute(
            f"UPDATE verifications SET {assignments}, updated_at=? WHERE id=?",
            (*fields.values(), _now(), verification_id),
        )


def latest_verification(job_id: str) -> dict[str, Any] | None:
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM verifications WHERE job_id=? ORDER BY id DESC LIMIT 1", (job_id,)
        ).fetchone()
    return dict(row) if row else None


def verification_for_revision(revision_id: int) -> dict[str, Any] | None:
    """Lần kiểm chứng hoàn tất đã tạo ra revision này (để dùng bộ test đã kiểm chứng)."""
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM verifications WHERE result_revision_id=? AND status='completed' "
            "ORDER BY id DESC LIMIT 1",
            (revision_id,),
        ).fetchone()
    return dict(row) if row else None


def get_themis_checker(revision_id: int, fingerprint: str) -> dict[str, Any] | None:
    """Checker C++ cho Themis đã tạo và kiểm tra cho đúng phiên bản + bộ test này (nếu có)."""
    with _connect() as db:
        row = db.execute(
            "SELECT * FROM themis_checkers WHERE revision_id=? AND fingerprint=?", (revision_id, fingerprint)
        ).fetchone()
    return dict(row) if row else None


def save_themis_checker(revision_id: int, fingerprint: str, kind: str, source: str, exe: bytes, summary: str) -> None:
    with _connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO themis_checkers VALUES (?, ?, ?, ?, ?, ?, ?)",
            (revision_id, fingerprint, kind, source, exe, summary, _now()),
        )


def set_job_options(job_id: str, options: GenerationOptions) -> None:
    """Cập nhật cấu hình bài (ví dụ áp dụng time limit đề xuất sau khi kiểm chứng)."""
    with _connect() as db:
        cursor = db.execute(
            "UPDATE jobs SET options_json=?, updated_at=? WHERE id=?",
            (options.model_dump_json(), _now(), job_id),
        )
        if cursor.rowcount == 0:
            raise KeyError(job_id)
