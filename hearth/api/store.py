"""Thread-safe wrapper around the shared SQLite connection (used by the API and the gateway)."""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from hearth.common import config, db


class Store:
    def __init__(self, path: Path | str | None = None):
        self.path = str(path or config.DB_PATH)
        self.conn = db.connect(self.path)
        self.lock = threading.Lock()

    def insert(self, table: str, row: dict) -> None:
        with self.lock:
            db.insert(self.conn, table, row)

    def update(self, table: str, key: str, key_val, fields: dict) -> None:
        with self.lock:
            db.update(self.conn, table, key, key_val, fields)

    def execute(self, sql: str, params: tuple | list = ()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.rowcount

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def live_adapters(self) -> dict[str, dict]:
        """kind -> newest live adapter row."""
        rows = self.query("SELECT * FROM adapters WHERE status='live' ORDER BY ts ASC")
        return {r["kind"]: r for r in rows}

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass
