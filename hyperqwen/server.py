"""HyperQwen OpenAI-Compatible Inference Gateway & Live Telemetry API.

Exposes:
- OpenAI API:  POST /v1/chat/completions, POST /v1/completions, GET /v1/models
- Telemetry:   GET  /api/telemetry, GET /health
- Control:     POST /api/profile, POST /api/benchmark
- Studio UI:   GET  /
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Generator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from .connectors import CONNECTORS, connect_agent, get_integrations_status
from .engine import HyperQwenEngine
from .planner import PROFILES, UNSLOTH_BASELINE, ProfileName

UI_INDEX = Path(__file__).parent / "ui" / "index.html"

BENCH_PROMPTS = [
    (
        "prose",
        "Technical Prose",
        "Write a concise technical explanation of how Mixture-of-Experts routing and GPU memory hierarchy govern LLM decoding speed.",
        200,
    ),
    (
        "long_prefill",
        "Long Prompt Prefill (~1.4K tok)",
        "You are a GPU systems engineer. Analyze these architecture notes carefully.\n\n"
        + (
            "In sparse Mixture-of-Experts models with 256 experts and top-8 routing, each decode step activates only a small subset of weights while attention and recurrent DeltaNet states stay dense. VRAM bandwidth, PCIe DMA locality, and speculative verification govern latency. "
            * 25
        )
        + "\n\nSummarize the top 5 optimizations in a brief numbered checklist.",
        180,
    ),
    (
        "code",
        "Python Code Gen",
        "Write a complete, clean Python thread-safe LRU cache class with O(1) get/put, TTL expiration, hit-rate stats, and a short self-test.",
        260,
    ),
]


def create_app(engine: HyperQwenEngine) -> FastAPI:
    app = FastAPI(title="HyperQwen Inference Framework", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", response_class=HTMLResponse)
    def serve_ui():
        if UI_INDEX.is_file():
            return HTMLResponse(UI_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>HyperQwen Inference Server Running</h1>")

    @app.get("/health")
    def health():
        return {
            "status": "ok" if engine.is_running() else engine.telemetry.state,
            "model": engine.inspection.name,
            "profile": engine.profile,
        }

    @app.get("/api/telemetry")
    def telemetry():
        return JSONResponse(engine.get_telemetry_payload())

    @app.get("/v1/models")
    def list_models():
        model_id = engine.inspection.name
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "hyperqwen",
                    "aliases": ["qwen4", "qwen4-35b-a3b", "qwen4-uncensored"],
                },
                {
                    "id": f"{model_id}-Fast",
                    "object": "model",
                    "created": now,
                    "owned_by": "hyperqwen",
                },
            ],
        }

    def _proxy_stream(endpoint: str, body: Dict[str, Any]) -> Generator[bytes, None, None]:
        req = urllib.request.Request(
            f"{engine.backend_url}{endpoint}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if raw_line.startswith(b"data:"):
                    payload = raw_line[5:].strip()
                    if payload and payload != b"[DONE]":
                        try:
                            obj = json.loads(payload.decode("utf-8", errors="replace"))
                            if "timings" in obj:
                                engine._record_timings(obj["timings"])
                        except Exception:
                            pass
                yield raw_line

    def _proxy_json(endpoint: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{engine.backend_url}{endpoint}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "timings" in data:
            engine._record_timings(data["timings"])
        return data

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        if not engine.is_running():
            raise HTTPException(status_code=503, detail=f"Engine not ready (state={engine.telemetry.state})")
        body = await request.json()
        # Normalize convenience fields for reasoning_effort / enable_thinking
        ctk = dict(body.get("chat_template_kwargs") or {})
        req_model = str(body.get("model") or "")
        if req_model.lower().endswith("-fast"):
            ctk.setdefault("enable_thinking", False)
            body["model"] = engine.inspection.name
        if "enable_thinking" in body:
            ctk["enable_thinking"] = bool(body.pop("enable_thinking"))
        if "reasoning_effort" in body:
            eff = body.pop("reasoning_effort")
            if eff in ("off", "none", False, None):
                ctk["enable_thinking"] = False
            else:
                ctk["enable_thinking"] = True
                ctk["reasoning_effort"] = str(eff)
        if ctk:
            body["chat_template_kwargs"] = ctk

        stream = bool(body.get("stream", False))
        if stream:
            body.setdefault("stream_options", {"include_usage": True})
            return StreamingResponse(
                _proxy_stream("/v1/chat/completions", body),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )
        try:
            return JSONResponse(_proxy_json("/v1/chat/completions", body))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise HTTPException(status_code=e.code, detail=detail)

    @app.post("/v1/completions")
    async def completions(request: Request):
        if not engine.is_running():
            raise HTTPException(status_code=503, detail=f"Engine not ready (state={engine.telemetry.state})")
        body = await request.json()
        if body.get("stream", False):
            return StreamingResponse(
                _proxy_stream("/v1/completions", body),
                media_type="text/event-stream",
            )
        try:
            return JSONResponse(_proxy_json("/v1/completions", body))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise HTTPException(status_code=e.code, detail=detail)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        """Native Anthropic Messages API proxy for Claude Code."""
        if not engine.is_running():
            raise HTTPException(status_code=503, detail=f"Engine not ready (state={engine.telemetry.state})")
        body = await request.json()
        req_model = str(body.get("model") or "")
        if req_model.lower().endswith("-fast"):
            body["model"] = engine.inspection.name
            body["thinking"] = {"type": "disabled"}
        else:
            body["model"] = engine.inspection.name

        if body.get("stream", False):
            return StreamingResponse(
                _proxy_stream("/v1/messages", body),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        try:
            return JSONResponse(_proxy_json("/v1/messages", body))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise HTTPException(status_code=e.code, detail=detail)

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        if not engine.is_running():
            raise HTTPException(status_code=503, detail=f"Engine not ready (state={engine.telemetry.state})")
        body = await request.json()
        body["model"] = engine.inspection.name
        try:
            return JSONResponse(_proxy_json("/v1/messages/count_tokens", body))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            raise HTTPException(status_code=e.code, detail=detail)

    @app.get("/api/integrations")
    def list_integrations(request: Request):
        base_url = str(request.base_url).rstrip("/") + "/v1"
        return JSONResponse({"base_url": base_url, "integrations": get_integrations_status(base_url)})

    @app.post("/api/connect/{agent_id}")
    def api_connect_agent(agent_id: str, request: Request):
        base_url = str(request.base_url).rstrip("/") + "/v1"
        ctx = engine.plan.ctx_size if engine.plan else 32768
        if agent_id != "all" and agent_id not in CONNECTORS:
            raise HTTPException(status_code=404, detail=f"Unknown integration '{agent_id}'")
        try:
            res = connect_agent(
                agent_id,
                base_url=base_url,
                model_id=engine.inspection.name,
                context_window=max(ctx, 32768),
            )
            return JSONResponse(
                {
                    "status": "ok",
                    "result": res,
                    "integrations": get_integrations_status(base_url),
                }
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/profile")
    async def switch_profile(request: Request):
        data = await request.json()
        profile = data.get("profile", "turbo")
        if profile not in PROFILES:
            raise HTTPException(status_code=400, detail=f"Unknown profile '{profile}'. Valid: {list(PROFILES)}")
        ctx_size = data.get("ctx_size")
        plan = engine.start(profile=profile, ctx_size=ctx_size)
        return JSONResponse({"status": "ok", "plan": plan.to_dict(), "telemetry": engine.get_telemetry_payload()})

    @app.post("/api/benchmark")
    def run_live_benchmark():
        if not engine.is_running():
            raise HTTPException(status_code=503, detail="Engine not running.")
        results = []
        for key, label, prompt, max_tok in BENCH_PROMPTS:
            t0 = time.perf_counter()
            res = engine.chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                temperature=0.0,
                enable_thinking=False,
            )
            wall = round(time.perf_counter() - t0, 2)
            tm = res.get("timings", {})
            pp = round(float(tm.get("prompt_per_second", 0.0) or 0.0), 1)
            tg = round(float(tm.get("predicted_per_second", 0.0) or 0.0), 2)
            results.append(
                {
                    "key": key,
                    "label": label,
                    "prompt_tokens": tm.get("prompt_n", 0),
                    "gen_tokens": tm.get("predicted_n", 0),
                    "prefill_tps": pp,
                    "decode_tps": tg,
                    "speedup_decode": round(tg / UNSLOTH_BASELINE["decode_tps"], 2) if tg > 0 else 0.0,
                    "speedup_prefill": round(pp / UNSLOTH_BASELINE["prefill_tps"], 1) if pp > 0 else 0.0,
                    "draft_accepted": tm.get("draft_n_accepted"),
                    "draft_total": tm.get("draft_n"),
                    "wall_s": wall,
                }
            )
        return JSONResponse(
            {
                "baseline": UNSLOTH_BASELINE,
                "results": results,
                "telemetry": engine.get_telemetry_payload(),
            }
        )

    return app
