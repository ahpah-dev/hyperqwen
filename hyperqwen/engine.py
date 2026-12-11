"""HyperQwen Native Inference Engine & Telemetry Orchestrator.

Manages the Blackwell CUDA native runtime, Win32 priority boosting,
real-time log telemetry extraction (graph splits, MoE cache slots, MTP acceptance),
background Qwen4 PLE n-gram page-cache pre-warming, hot-expert GPU cache warming,
and direct Python SDK / streaming inference APIs.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional

from .gguf_inspector import ModelInspection, discover_qwen4_models, inspect_gguf
from .hardware import (
    HardwareSnapshot,
    boost_process_priority,
    locate_runtime_paths,
    query_gpu,
    query_host_memory,
    snapshot_hardware,
)
from .planner import (
    PROFILES,
    UNSLOTH_BASELINE,
    ExecutionPlan,
    ProfileName,
    build_execution_plan,
)
from .ple_prewarmer import DEFAULT_WARMUP_CORPUS, PLEWarmupStats, prewarm_ple_page_cache


@dataclass
class EngineTelemetry:
    state: str = "stopped"  # stopped | starting | warming | ready | error
    load_seconds: float = 0.0
    warmup_seconds: float = 0.0
    ple_warmup: Optional[PLEWarmupStats] = None
    device_lookup_layers: int = 0
    tg_graph_splits: int = 0
    moe_cache_slots: int = 0
    moe_cache_pct: float = 0.0
    last_prompt_tps: float = 0.0
    last_gen_tps: float = 0.0
    peak_gen_tps: float = 0.0
    peak_prompt_tps: float = 0.0
    last_mtp_mean_len: float = 0.0
    last_mtp_acc_rate: float = 0.0
    total_tokens_generated: int = 0
    total_requests: int = 0
    error_message: str = ""
    recent_logs: List[str] = field(default_factory=list)


def _pick_free_port(start: int = 60420) -> int:
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


class HyperQwenEngine:
    """High-speed hardware-aware inference engine for Qwen4-35B-A3B."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        profile: ProfileName = "turbo",
        ctx_size: Optional[int] = None,
        backend_port: Optional[int] = None,
        auto_warm: bool = True,
    ) -> None:
        if model_path is None:
            found = discover_qwen4_models()
            if not found:
                raise FileNotFoundError(
                    "No Qwen4 GGUF model found in Unsloth / HuggingFace cache. "
                    "Pass --model <path-to-shard-1.gguf>."
                )
            model_path = found[0]

        self.model_path = model_path
        self.inspection: ModelInspection = inspect_gguf(model_path)
        self.profile: ProfileName = profile
        self.ctx_override = ctx_size
        self.auto_warm = auto_warm
        self.backend_port = backend_port or _pick_free_port()
        self.runtime = locate_runtime_paths()
        if not self.runtime.get("llama_server"):
            raise RuntimeError(
                "Unsloth's Blackwell llama.cpp runtime was not found at "
                r"C:\Users\David\.unsloth\llama.cpp\build\bin\Release\llama-server.exe"
            )

        self.plan: Optional[ExecutionPlan] = None
        self.hw: Optional[HardwareSnapshot] = None
        self.telemetry = EngineTelemetry()
        self._proc: Optional[subprocess.Popen] = None
        self._log_lines: deque[str] = deque(maxlen=400)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._log_thread: Optional[threading.Thread] = None

    @property
    def backend_url(self) -> str:
        return f"http://127.0.0.1:{self.backend_port}"

    def compute_plan(
        self,
        profile: Optional[ProfileName] = None,
        ctx_size: Optional[int] = None,
    ) -> ExecutionPlan:
        self.hw = snapshot_hardware(0)
        prof = profile or self.profile
        ctx = ctx_size if ctx_size is not None else self.ctx_override
        self.plan = build_execution_plan(self.inspection, self.hw, prof, ctx_override=ctx)
        return self.plan

    def _build_env(self, plan: ExecutionPlan) -> Dict[str, str]:
        env = os.environ.copy()
        path_parts = []
        if self.runtime.get("torch_lib"):
            path_parts.append(self.runtime["torch_lib"])
        if self.runtime.get("llama_dir"):
            path_parts.append(self.runtime["llama_dir"])
        path_parts.append(env.get("PATH", ""))
        env["PATH"] = ";".join(p for p in path_parts if p)
        env.update(plan.env_vars)
        return env

    def _parse_log_line(self, line: str) -> None:
        s = line.strip()
        if not s:
            return
        self._log_lines.append(s)

        if "MoE cache lookups of small batches run on the device for" in s:
            m = re.search(r"for (\d+) layers", s)
            if m:
                self.telemetry.device_lookup_layers = int(m.group(1))
        elif "slots (" in s and "tokens worth" in s:
            m = re.search(r":\s*(\d+)\s+slots\s+\(([\d.]+)%", s)
            if m:
                self.telemetry.moe_cache_slots = int(m.group(1))
                self.telemetry.moe_cache_pct = float(m.group(2))
        elif "graph (pp bs=" in s and "splits =" in s:
            m = re.search(r"splits\s*=\s*\d+\s*/\s*(\d+)", s)
            if m:
                self.telemetry.tg_graph_splits = int(m.group(1))
        elif "draft acceptance =" in s:
            m = re.search(r"draft acceptance = ([\d.]+).*mean len =\s*([\d.]+)", s)
            if m:
                self.telemetry.last_mtp_acc_rate = float(m.group(1))
                self.telemetry.last_mtp_mean_len = float(m.group(2))

    def _reader_loop(self, stream) -> None:
        try:
            for raw in iter(stream.readline, ""):
                if not raw:
                    break
                self._parse_log_line(raw)
        except Exception:
            pass

    def start(
        self,
        profile: Optional[ProfileName] = None,
        ctx_size: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> ExecutionPlan:
        """Start the native inference worker, pre-warm PLE & GPU MoE cache."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self.stop()

            if profile is not None:
                self.profile = profile
            if ctx_size is not None:
                self.ctx_override = ctx_size

            self.telemetry = EngineTelemetry(state="starting")
            self._log_lines.clear()
            self._stop_event.clear()

            plan = self.compute_plan(self.profile, self.ctx_override)
            if on_status:
                on_status(
                    f"Planned {plan.profile}: {plan.static_gpu_moe_layers}/{self.inspection.n_layers} static VRAM layers + "
                    f"{plan.moe_cache_mib} MiB GPU MoE cache ({plan.cache_coverage_pct:.1f}%) + "
                    f"{'MTP-' + str(plan.mtp_draft_max) if plan.use_mtp else 'no-MTP'}"
                )

            cmd = [
                self.runtime["llama_server"],
                "--host", "127.0.0.1",
                "--port", str(self.backend_port),
            ] + plan.cli_args

            t0 = time.perf_counter()
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self._build_env(plan),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            boost_process_priority(self._proc.pid, high=True)

            self._log_thread = threading.Thread(
                target=self._reader_loop, args=(self._proc.stdout,), daemon=True
            )
            self._log_thread.start()

            # Wait for /health == ok
            ready = False
            deadline = t0 + 180.0
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    self.telemetry.state = "error"
                    self.telemetry.error_message = (
                        f"Native backend exited early (code {self._proc.returncode})."
                    )
                    self.telemetry.recent_logs = list(self._log_lines)[-25:]
                    raise RuntimeError(
                        self.telemetry.error_message
                        + "\n"
                        + "\n".join(self.telemetry.recent_logs[-12:])
                    )
                try:
                    with urllib.request.urlopen(f"{self.backend_url}/health", timeout=2) as r:
                        if r.status == 200 and json.loads(r.read().decode()).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)

            if not ready:
                self.stop()
                raise TimeoutError("Timed out waiting for HyperQwen native backend to load.")

            self.telemetry.load_seconds = round(time.perf_counter() - t0, 2)

            if self.auto_warm:
                self.telemetry.state = "warming"
                if on_status:
                    on_status("Pre-warming Qwen4 PLE n-gram OS cache & hot GPU MoE experts...")
                self._run_startup_warmup()

            self.telemetry.state = "ready"
            self.telemetry.recent_logs = list(self._log_lines)[-30:]
            return plan

    def _tokenize(self, text: str) -> List[int]:
        payload = json.dumps({"content": text, "add_special": False}).encode()
        req = urllib.request.Request(
            f"{self.backend_url}/tokenize",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode()).get("tokens", [])

    def _run_startup_warmup(self) -> None:
        """Warm BOTH the NVMe PLE n-gram page cache AND the GPU MoE expert cache.

        Ensures the user's very first message runs at full 115-160+ tok/s & 1,200+ t/s prefill
        rather than paying cold-cache miss penalties on prompt #1.
        """
        tw0 = time.perf_counter()
        # 1) Pre-warm Qwen4 PLE n-gram table pages in parallel
        try:
            if self.inspection.ple.present:
                tok_seqs = [self._tokenize(s) for s in DEFAULT_WARMUP_CORPUS]
                self.telemetry.ple_warmup = prewarm_ple_page_cache(
                    self.inspection.ple, tok_seqs, max_pages=10000, workers=6
                )
        except Exception:
            pass

        # 2) Seed GPU MoE expert cache with a short mixed prose + code burst
        try:
            seed_prompt = (
                "Summarize how GPU memory bandwidth works, then write a 3-line Python dict comprehension."
            )
            _ = self.chat(
                messages=[{"role": "user", "content": seed_prompt}],
                max_tokens=48,
                temperature=0.0,
                enable_thinking=False,
                record_stats=False,
            )
        except Exception:
            pass
        self.telemetry.warmup_seconds = round(time.perf_counter() - tw0, 2)

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            if self._proc is not None:
                try:
                    if self._proc.poll() is None:
                        self._proc.terminate()
                        try:
                            self._proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            self._proc.kill()
                            self._proc.wait(timeout=4)
                except Exception:
                    pass
                self._proc = None
            self.telemetry.state = "stopped"

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self.telemetry.state == "ready"

    def _record_timings(self, timings: Dict[str, Any]) -> None:
        if not timings:
            return
        pp = float(timings.get("prompt_per_second", 0.0) or 0.0)
        tg = float(timings.get("predicted_per_second", 0.0) or 0.0)
        gen_n = int(timings.get("predicted_n", 0) or 0)
        if pp > 0:
            self.telemetry.last_prompt_tps = round(pp, 2)
            self.telemetry.peak_prompt_tps = max(self.telemetry.peak_prompt_tps, round(pp, 2))
        if tg > 0:
            self.telemetry.last_gen_tps = round(tg, 2)
            self.telemetry.peak_gen_tps = max(self.telemetry.peak_gen_tps, round(tg, 2))
        self.telemetry.total_tokens_generated += gen_n
        self.telemetry.total_requests += 1

    def chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
        record_stats: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a non-streaming chat completion."""
        kwargs: Dict[str, Any] = {"enable_thinking": enable_thinking}
        if enable_thinking and reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        body: Dict[str, Any] = {
            "model": self.inspection.name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stream": False,
            "chat_template_kwargs": kwargs,
        }
        if extra:
            body.update(extra)

        req = urllib.request.Request(
            f"{self.backend_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.loads(r.read().decode())
        if record_stats and "timings" in res:
            self._record_timings(res["timings"])
        return res

    def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        enable_thinking: bool = False,
        reasoning_effort: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream parsed SSE JSON chunks directly from the native engine."""
        kwargs: Dict[str, Any] = {"enable_thinking": enable_thinking}
        if enable_thinking and reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        body: Dict[str, Any] = {
            "model": self.inspection.name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": kwargs,
        }
        if extra:
            body.update(extra)

        req = urllib.request.Request(
            f"{self.backend_url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if "timings" in chunk:
                    self._record_timings(chunk["timings"])
                yield chunk

    def get_telemetry_payload(self) -> Dict[str, Any]:
        """Return a complete live telemetry snapshot for API & UI HUD."""
        try:
            gpu = query_gpu(0)
            gpu_dict = {
                "name": gpu.name,
                "compute_cap": gpu.compute_cap,
                "vram_total_mib": gpu.vram_total_mib,
                "vram_used_mib": gpu.vram_used_mib,
                "vram_free_mib": gpu.vram_free_mib,
                "temp_c": gpu.temp_c,
                "util_gpu_pct": gpu.util_gpu_pct,
                "util_mem_pct": gpu.util_mem_pct,
                "power_w": gpu.power_w,
                "power_limit_w": gpu.power_limit_w,
                "pcie": f"Gen{gpu.pcie_gen} x{gpu.pcie_width}",
            }
        except Exception:
            gpu_dict = {}

        ram = query_host_memory()
        gen_tps = self.telemetry.last_gen_tps
        pp_tps = self.telemetry.last_prompt_tps

        return {
            "state": self.telemetry.state,
            "error": self.telemetry.error_message,
            "model": {
                "name": self.inspection.name,
                "arch": self.inspection.arch,
                "path": self.inspection.primary_shard,
                "size_gib": round(self.inspection.total_file_gib, 2),
                "layers": self.inspection.n_layers,
                "experts": f"{self.inspection.n_experts_used}/{self.inspection.n_experts}",
                "has_mtp": self.inspection.n_mtp_layers > 0,
                "ple_mib": round(self.inspection.ple_mib, 1),
            },
            "plan": self.plan.to_dict() if self.plan else None,
            "profiles": {
                k: {"label": v.label, "description": v.description, "ctx_size": v.ctx_size}
                for k, v in PROFILES.items()
            },
            "gpu": gpu_dict,
            "ram": {
                "total_mib": ram.total_mib,
                "avail_mib": ram.avail_mib,
                "load_pct": ram.load_pct,
            },
            "performance": {
                "load_seconds": self.telemetry.load_seconds,
                "warmup_seconds": self.telemetry.warmup_seconds,
                "device_lookup_layers": self.telemetry.device_lookup_layers,
                "tg_graph_splits": self.telemetry.tg_graph_splits,
                "moe_cache_slots": self.telemetry.moe_cache_slots,
                "moe_cache_pct": self.telemetry.moe_cache_pct,
                "last_prompt_tps": pp_tps,
                "last_gen_tps": gen_tps,
                "peak_prompt_tps": self.telemetry.peak_prompt_tps,
                "peak_gen_tps": self.telemetry.peak_gen_tps,
                "mtp_mean_len": self.telemetry.last_mtp_mean_len,
                "mtp_acc_rate": self.telemetry.last_mtp_acc_rate,
                "total_tokens": self.telemetry.total_tokens_generated,
                "total_requests": self.telemetry.total_requests,
                "speedup_vs_unsloth_decode": round(gen_tps / UNSLOTH_BASELINE["decode_tps"], 2)
                if gen_tps > 0
                else 0.0,
                "speedup_vs_unsloth_prefill": round(pp_tps / UNSLOTH_BASELINE["prefill_tps"], 1)
                if pp_tps > 0
                else 0.0,
                "ple_warmup": {
                    "ngrams_hashed": self.telemetry.ple_warmup.ngrams_hashed,
                    "pages_touched": self.telemetry.ple_warmup.unique_pages_touched,
                    "elapsed_ms": self.telemetry.ple_warmup.elapsed_ms,
                }
                if self.telemetry.ple_warmup
                else None,
            },
            "baseline": UNSLOTH_BASELINE,
        }
