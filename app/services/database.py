import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator


DATABASE_PATH = Path(__file__).resolve().parents[2] / "analyses.db"


@contextmanager
def _connection() -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_type TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_analysis(
    analysis_id: str,
    filename: str,
    content_type: str,
    result: dict,
) -> dict:
    created_at = datetime.now(timezone.utc).isoformat()
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO analyses (
                analysis_id, filename, content_type, result_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (analysis_id, filename, content_type, json.dumps(result), created_at),
        )

    return {
        "analysis_id": analysis_id,
        "filename": filename,
        "content_type": content_type,
        "result": result,
        "created_at": created_at,
    }


def get_analysis(analysis_id: str) -> dict | None:
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT analysis_id, filename, content_type, result_json, created_at
            FROM analyses
            WHERE analysis_id = ?
            """,
            (analysis_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "analysis_id": row["analysis_id"],
        "filename": row["filename"],
        "content_type": row["content_type"],
        "result": json.loads(row["result_json"]),
        "created_at": row["created_at"],
    }
