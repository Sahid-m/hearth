"""Register and promote adapters through the Hearth API, falling back to the DB directly if the API is down.

The API's promote path hot-loads the adapter into vLLM as spec-<kind> and retires the previous live one; the DB
fallback mirrors that (best-effort vLLM load first, so a row is never marked live without a loaded adapter).
"""
from __future__ import annotations

import json
import sys

import httpx

from hearth.common import config, db
from hearth.common.schema import AdapterInfo, AdapterStatus


def _say(msg: str) -> None:
    print(f"[registry] {msg}", file=sys.stderr, flush=True)


class Registry:
    def __init__(self, api_url: str | None = None, db_path=None, vllm_url: str | None = None,
                 http: httpx.Client | None = None):
        self.api_url = (api_url or config.API_URL).rstrip("/")
        self.db_path = db_path
        self.vllm_url = (vllm_url or config.VLLM_URL).rstrip("/")
        self.http = http or httpx.Client(timeout=180)
        self.via: str | None = None  # "api" or "db" for the last call

    # ------------------------------------------------------------------------------------------- register
    def register(self, info: AdapterInfo, exam: dict | None = None) -> str:
        """Upsert the adapter row; returns "api" or "db" (the path that worked)."""
        body = info.model_dump(mode="json") | {"exam_json": exam}
        try:
            r = self.http.post(f"{self.api_url}/v1/adapters", json=body)
            if r.status_code == 409:
                # Already registered (re-exam): the API has no update endpoint, so refresh the exam numbers in the
                # shared DB, then move the status through the API (so live/demote side effects still run there).
                self._db_update_metrics(info, exam)
                self._api_status(info.id, info.status.value)
                self.via = "api"
                return "api"
            if r.status_code < 400:
                self.via = "api"
                return "api"
            if r.status_code == 422 and '"kind"' in r.text:
                # API process predates this kind (its Kind enum is stale until restarted): the DB is the truth.
                _say("API doesn't know this kind yet (restart it to pick up schema changes); writing to DB")
            elif 400 <= r.status_code < 500 and r.status_code not in (404, 405):
                raise RuntimeError(f"API rejected adapter: {r.status_code} {r.text[:300]}")
            _say(f"API returned {r.status_code}; falling back to DB")
        except httpx.HTTPError as e:
            _say(f"API unreachable ({type(e).__name__}); falling back to DB")
        self._db_upsert(info, exam)
        self.via = "db"
        return "db"

    def _db_upsert(self, info: AdapterInfo, exam: dict | None) -> None:
        row = info.model_dump(mode="json")
        row["ts"] = db.now()
        row["exam_json"] = json.dumps(exam) if exam is not None else None
        conn = db.connect(self.db_path)
        try:
            cols = ",".join(row)
            conn.execute(f"INSERT OR REPLACE INTO adapters ({cols}) VALUES ({','.join('?' for _ in row)})",
                         list(row.values()))
            conn.commit()
        finally:
            conn.close()

    def _db_update_metrics(self, info: AdapterInfo, exam: dict | None) -> None:
        fields = {k: getattr(info, k) for k in ("n_train", "n_test", "exam_pass_rate", "teacher_pass_rate",
                                                "base_pass_rate", "threshold", "path", "base")}
        if exam is not None:
            fields["exam_json"] = json.dumps(exam)
        conn = db.connect(self.db_path)
        try:
            db.update(conn, "adapters", "id", info.id, fields)
        finally:
            conn.close()

    # ------------------------------------------------------------------------------------------- status
    def _api_status(self, adapter_id: str, status: str) -> httpx.Response:
        r = self.http.post(f"{self.api_url}/v1/adapters/{adapter_id}/status", json={"status": status})
        if r.status_code >= 400:
            raise RuntimeError(f"API status {status} failed: {r.status_code} {r.text[:300]}")
        return r

    def set_status(self, adapter_id: str, status: AdapterStatus | str) -> str:
        status = AdapterStatus(status)
        try:
            self._api_status(adapter_id, status.value)
            self.via = "api"
            return "api"
        except httpx.HTTPError as e:
            _say(f"API unreachable ({type(e).__name__}); setting status in DB")
        self._db_status(adapter_id, status)
        self.via = "db"
        return "db"

    def promote(self, adapter_id: str) -> str:
        return self.set_status(adapter_id, AdapterStatus.live)

    def _db_status(self, adapter_id: str, status: AdapterStatus) -> None:
        conn = db.connect(self.db_path)
        try:
            row = conn.execute("SELECT * FROM adapters WHERE id=?", (adapter_id,)).fetchone()
            if row is None:
                raise RuntimeError(f"adapter {adapter_id} not in DB")
            if status == AdapterStatus.live:
                self._vllm_load(config.adapter_lora_name(row["kind"]), row["path"])
                conn.execute("UPDATE adapters SET status='retired' WHERE kind=? AND status='live' AND id<>?",
                             (row["kind"], adapter_id))
            conn.execute("UPDATE adapters SET status=? WHERE id=?", (status.value, adapter_id))
            conn.commit()
        finally:
            conn.close()

    def _vllm_load(self, name: str, path: str) -> None:
        try:
            self.http.post(f"{self.vllm_url}/v1/unload_lora_adapter", json={"lora_name": name})
        except httpx.HTTPError:
            pass
        r = self.http.post(f"{self.vllm_url}/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path})
        if r.status_code >= 400:
            raise RuntimeError(f"vLLM load {name} failed: {r.status_code} {r.text[:300]}")
