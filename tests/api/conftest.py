import httpx
import pytest

from hearth.api.app import create_app

from .fakes import FakeVLLM


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def fake_vllm():
    return FakeVLLM()


@pytest.fixture
async def api(tmp_path, fake_vllm):
    vclient = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_vllm.app), base_url="http://vllm")
    app = create_app(db_path=str(tmp_path / "h.db"), vllm_client=vclient)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api") as c:
        c.app = app
        yield c
    await vclient.aclose()
