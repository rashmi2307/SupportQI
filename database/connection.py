"""SQLite connection and session helpers for SupportQI."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sqlite3


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "supportqi.db"


def resolve_db_path(db_path: str | Path | None = None) -> str | Path:
    """Resolve the target SQLite path and ensure its parent directory exists."""
    if db_path is None:
        resolved = DEFAULT_DB_PATH
    elif isinstance(db_path, str) and db_path == ":memory:":
        return ":memory:"
    else:
        resolved = Path(db_path).expanduser().resolve()

    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with row access by column name."""
    target = resolve_db_path(db_path)
    connection = sqlite3.connect(target)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON;")
    return connection


@contextmanager
def db_session(
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """Provide a transactional SQLite connection that always closes cleanly."""
    connection = get_connection(db_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()
