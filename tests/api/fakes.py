"""Fake vLLM OpenAI-compatible server (ASGI) for tests. No network."""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class FakeVLLM:
    def __init__(self):
        self.calls: list[dict] = []          # chat payloads
        self.lora_calls: list[tuple[str, dict]] = []
        self.loaded: set[str] = set()
        self.fail_models: set[str] = set()   # models that return HTTP 500
        self.answer = "fake answer"
        self.prompt_tokens: int | None = 1234
        self.completion_tokens = 56
        self.delay_s = 0.0
        self.app = self._build()

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(req: Request):
            import asyncio

            payload = await req.json()
            self.calls.append(payload)
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            if payload["model"] in self.fail_models:
                return JSONResponse({"error": "boom"}, status_code=500)
            usage = {"completion_tokens": self.completion_tokens}
            if self.prompt_tokens is not None:
                usage["prompt_tokens"] = self.prompt_tokens
            return {
                "id": "cmpl-1", "object": "chat.completion", "model": payload["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": self.answer},
                             "finish_reason": "stop"}],
                "usage": usage,
            }

        @app.get("/v1/models")
        async def models():
            return {"object": "list", "data": [{"id": "helper"}] + [{"id": n} for n in sorted(self.loaded)]}

        @app.post("/v1/load_lora_adapter")
        async def load(req: Request):
            body = await req.json()
            self.lora_calls.append(("load", body))
            if body["lora_name"] in self.loaded:
                return JSONResponse({"error": "already loaded"}, status_code=400)
            self.loaded.add(body["lora_name"])
            return "ok"

        @app.post("/v1/unload_lora_adapter")
        async def unload(req: Request):
            body = await req.json()
            self.lora_calls.append(("unload", body))
            self.loaded.discard(body["lora_name"])
            return "ok"

        return app
