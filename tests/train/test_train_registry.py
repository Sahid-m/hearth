import json

import httpx
import pytest

from hearth.common import db
from hearth.common.schema import AdapterInfo, AdapterStatus, Kind
from hearth.train.registry import Registry


def info(status=AdapterStatus.passed, id_="ad_abc"):
    return AdapterInfo(id=id_, kind=Kind.commit_msg, base="Qwen/Qwen3-4B-Instruct-2507", path="/a/ad_abc/final",
                       n_train=480, n_test=120, exam_pass_rate=0.9, teacher_pass_rate=0.95, base_pass_rate=0.4,
                       threshold=0.85, status=status)


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_register_via_api(tmp_path):
    seen = []

    def handler(req):
        seen.append((req.method, req.url.path, json.loads(req.content or b"{}")))
        return httpx.Response(200, json={"ok": True})

    reg = Registry(api_url="http://api", db_path=tmp_path / "h.db", http=client(handler))
    assert reg.register(info(), {"passed": True}) == "api"
    method, path, body = seen[0]
    assert (method, path) == ("POST", "/v1/adapters")
    assert body["id"] == "ad_abc" and body["status"] == "passed" and body["exam_json"] == {"passed": True}
    assert reg.promote("ad_abc") == "api"
    assert seen[-1][1] == "/v1/adapters/ad_abc/status" and seen[-1][2] == {"status": "live"}


def test_register_409_refreshes_metrics_in_db_and_syncs_status(tmp_path):
    calls = []

    def handler(req):
        calls.append((req.url.path, json.loads(req.content or b"{}")))
        return httpx.Response(409 if req.url.path == "/v1/adapters" else 200, json={})

    dbp = tmp_path / "h.db"
    conn = db.connect(dbp)
    old = info(status=AdapterStatus.failed).model_dump(mode="json") | {"ts": 1.0, "exam_json": "{}",
                                                                       "exam_pass_rate": 0.69}
    db.insert(conn, "adapters", old)
    new = info(status=AdapterStatus.passed)
    assert Registry(api_url="http://api", db_path=dbp, http=client(handler)).register(new, {"ratio": 0.93}) == "api"
    assert [c[0] for c in calls] == ["/v1/adapters", "/v1/adapters/ad_abc/status"]
    assert calls[1][1] == {"status": "passed"}  # status moves through the API (live/demote logic lives there)
    row = conn.execute("SELECT * FROM adapters WHERE id='ad_abc'").fetchone()
    assert row["exam_pass_rate"] == 0.9 and row["teacher_pass_rate"] == 0.95 and row["threshold"] == 0.85
    assert json.loads(row["exam_json"]) == {"ratio": 0.93}
    assert row["status"] == "failed"  # untouched by the registry; the (mock) API owns the status change


def test_api_down_falls_back_to_db(tmp_path):
    vllm_calls = []

    def handler(req):
        if req.url.host == "api":
            raise httpx.ConnectError("connection refused")
        vllm_calls.append((req.url.path, json.loads(req.content)))
        return httpx.Response(200, text="ok")

    dbp = tmp_path / "h.db"
    reg = Registry(api_url="http://api", vllm_url="http://vllm", db_path=dbp, http=client(handler))
    # an older live adapter of the same kind gets retired on promote
    reg.register(info(status=AdapterStatus.live, id_="ad_old"), None)
    assert reg.register(info(), {"passed": True, "pass_rate": 0.9}) == "db"
    conn = db.connect(dbp)
    row = conn.execute("SELECT * FROM adapters WHERE id='ad_abc'").fetchone()
    assert row["status"] == "passed" and row["n_train"] == 480 and json.loads(row["exam_json"])["pass_rate"] == 0.9
    # rerun is an upsert, not a crash
    assert reg.register(info(status=AdapterStatus.failed), None) == "db"
    assert conn.execute("SELECT status FROM adapters WHERE id='ad_abc'").fetchone()[0] == "failed"

    assert reg.promote("ad_abc") == "db"
    st = dict(conn.execute("SELECT id, status FROM adapters").fetchall())
    assert st == {"ad_abc": "live", "ad_old": "retired"}
    assert vllm_calls[-1] == ("/v1/load_lora_adapter", {"lora_name": "spec-commit_msg", "lora_path": "/a/ad_abc/final"})


def test_db_promote_refuses_when_vllm_load_fails(tmp_path):
    def handler(req):
        if req.url.host == "api":
            raise httpx.ConnectError("down")
        return httpx.Response(500 if req.url.path.endswith("load_lora_adapter") and "unload" not in req.url.path
                              else 200, text="boom")

    dbp = tmp_path / "h.db"
    reg = Registry(api_url="http://api", vllm_url="http://vllm", db_path=dbp, http=client(handler))
    reg.register(info(), None)
    with pytest.raises(RuntimeError):
        reg.promote("ad_abc")
    assert db.connect(dbp).execute("SELECT status FROM adapters").fetchone()[0] == "passed"


def test_api_5xx_falls_back_but_4xx_validation_raises(tmp_path):
    reg = Registry(api_url="http://api", db_path=tmp_path / "h.db",
                   http=client(lambda req: httpx.Response(503, text="down")))
    assert reg.register(info(), None) == "db"
    reg = Registry(api_url="http://api", db_path=tmp_path / "h.db",
                   http=client(lambda req: httpx.Response(422, text="bad")))
    with pytest.raises(RuntimeError):
        reg.register(info(), None)


def test_stale_api_kind_enum_falls_back_to_db(tmp_path):
    body = {"detail": [{"type": "enum", "loc": ["body", "kind"], "msg": "Input should be 'summarize', ..."}]}
    reg = Registry(api_url="http://api", db_path=tmp_path / "h.db",
                   http=client(lambda req: httpx.Response(422, json=body)))
    assert reg.register(info(), None) == "db"
    assert db.connect(tmp_path / "h.db").execute("SELECT status FROM adapters").fetchone()[0] == "passed"
