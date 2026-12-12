"""SQLite access. One file, WAL mode, safe for several processes on brunel."""
import sqlite3
import time
import uuid
from pathlib import Path

from .config import DB_PATH
from .schema import DDL


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(path or DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(p, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(DDL)
    return conn


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


def insert(conn: sqlite3.Connection, table: str, row: dict) -> None:
    cols = ",".join(row)
    qs = ",".join("?" for _ in row)
    conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({qs})", list(row.values()))
    conn.commit()


def update(conn: sqlite3.Connection, table: str, key: str, key_val, fields: dict) -> None:
    sets = ",".join(f"{k}=?" for k in fields)
    conn.execute(f"UPDATE {table} SET {sets} WHERE {key}=?", [*fields.values(), key_val])
    conn.commit()
