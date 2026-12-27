import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[2] / ".cache" / "search_history.sqlite3"


def _connect() -> sqlite3.Connection:
    db_path = Path(os.getenv("SEARCH_HISTORY_DB", str(DEFAULT_DB)))
    if str(db_path) != ":memory:":
        db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path))
    connection.execute(
        "CREATE TABLE IF NOT EXISTS search_history "
        "(id INTEGER PRIMARY KEY, description TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    return connection


def record(description: str) -> None:
    with _connect() as connection:
        connection.execute(
            "INSERT INTO search_history (description, created_at) VALUES (?, ?)",
            (description, datetime.now(timezone.utc).isoformat()),
        )


def recent(limit: int = 20) -> list[dict[str, str]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT description, created_at FROM search_history "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [{"description": row[0], "created_at": row[1]} for row in rows]
