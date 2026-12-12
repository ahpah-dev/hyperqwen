"""Command-line interface for the HyperQwen inference framework."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import webbrowser
from typing import Optional

from .engine import HyperQwenEngine
from .gguf_inspector import discover_qwen4_models, inspect_gguf
from .hardware import snapshot_hardware
from .planner import PROFILES, UNSLOTH_BASELINE, build_execution_plan


def _print_banner() -> None:
    print("=" * 72)
    print("  HyperQwen v1.0 — High-Speed Qwen4-35B-A3B Inference Framework")
    print("=" * 72)


def cmd_plan(args: argparse.Namespace) -> int:
    _print_banner()
    model_path = args.model
    if not model_path:
        found = discover_qwen4_models()
        if not found:
            print("ERROR: No Qwen4 GGUF model found. Pass --model <path>.")
            return 1
        model_path = found[0]

    info = inspect_gguf(model_path)
    hw = snapshot_hardware(0)
    plan = build_execution_plan(info, hw, profile=args.profile, ctx_override=args.ctx)

    print(f"Model         : {info.name} ({info.arch}, {info.total_file_gib:.2f} GiB across {len(info.shards)} shards)")
    print(f"Primary Shard : {info.primary_shard}")
    print(f"Architecture  : {info.n_layers} trunk layers ({info.full_attn_layers} full-attn, {info.recurrent_layers} recurrent) + {info.n_mtp_layers} MTP")
    print(f"MoE Structure : {info.n_experts_used}/{info.n_experts} experts/token | Total MoE = {info.moe_total_mib:.0f} MiB")
    for g in info.moe_groups:
        print(f"  - Group [{g.signature}]: layers {g.layers[0]:02d}..{g.layers[-1]:02d} ({len(g.layers)} layers, {g.total_mib:.0f} MiB)")
    print(f"PLE Table     : {info.ple_mib:.0f} MiB (lazy-read NVMe + OS page-cache pre-warm)")
    print(f"Hardware      : {hw.gpu.name} (sm_{hw.gpu.compute_cap.replace('.','')}, {hw.gpu.vram_free_mib}/{hw.gpu.vram_total_mib} MiB free VRAM)")
    print(f"Host System   : {hw.cpu_cores}C/{hw.cpu_threads}T CPU | {hw.ram.avail_mib}/{hw.ram.total_mib} MiB free RAM")
    if hw.conflicting_servers:
        print("WARNING: Other GPU compute processes detected:")
        for c in hw.conflicting_servers:
            print(f"  - PID {c['pid']} ({c['name']}): {c['vram_mib']} MiB VRAM")
    print("-" * 72)
    print(f"Profile       : {plan.profile} ({PROFILES[plan.profile].label})")
    print(f"Context / KV  : {plan.ctx_size:,} tokens ({plan.kv_type} KV + indexer + RS = {plan.kv_and_state_mib:.0f} MiB)")
    print(f"Static VRAM   : {plan.static_gpu_moe_layers}/{info.n_layers} MoE layers + dense + output"
          f"{' + blk.40 MTP' if plan.use_mtp else ''} = {plan.static_gpu_mib:.0f} MiB")
    print(f"GPU MoE Cache : {plan.moe_cache_mib} MiB covering {plan.host_moe_mib:.0f} MiB ({plan.cache_coverage_pct:.1f}% coverage, {plan.n_cpu_moe} layers)")
    print(f"Speculative   : {'draft-mtp (n_max=' + str(plan.mtp_draft_max) + ', vocab=' + str(plan.mtp_draft_vocab or 'full') + ')' if plan.use_mtp else 'off'}"
          f"{' + ngram-mod' if plan.use_ngram else ''}")
    print(f"Planned VRAM  : ~{plan.total_planned_vram_mib:.0f} MiB / {plan.vram_free_at_plan_mib} MiB free")
    print("-" * 72)
    for note in plan.notes:
        print(f"  * {note}")
    print("=" * 72)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from .server import create_app

    _print_banner()
    engine = HyperQwenEngine(
        model_path=args.model,
        profile=args.profile,
        ctx_size=args.ctx,
        auto_warm=not args.no_warm,
    )
    print(f"Model   : {engine.inspection.name} ({engine.inspection.total_file_gib:.2f} GiB)")
    print(f"Profile : {args.profile}")

    def _status(msg: str) -> None:
        print(f"[HyperQwen] {msg}", flush=True)

    plan = engine.start(on_status=_status)
    perf = engine.telemetry
    print(f"[HyperQwen] Loaded in {perf.load_seconds:.2f}s | Warmup: {perf.warmup_seconds:.2f}s")
    print(
        f"[HyperQwen] MoE Cache: {plan.moe_cache_mib} MiB ({plan.cache_coverage_pct:.1f}% coverage) | "
        f"On-Device CUDA Lookup: {perf.device_lookup_layers}L | TG Graph Splits: {perf.tg_graph_splits}"
    )
    if perf.ple_warmup:
        print(
            f"[HyperQwen] PLE Pre-Warm: {perf.ple_warmup.unique_pages_touched:,} hot n-gram pages "
            f"({perf.ple_warmup.bytes_read / (1024*1024):.1f} MiB) in {perf.ple_warmup.elapsed_ms:.0f} ms"
        )

    url = f"http://{args.host}:{args.port}"
    print("-" * 72)
    print(f"  Studio Web UI : {url}")
    print(f"  OpenAI API    : {url}/v1")
    print(f"  Telemetry API : {url}/api/telemetry")
    print("-" * 72)

    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    app = create_app(engine)

    def _shutdown(*_a):
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        engine.stop()
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    _print_banner()
    engine = HyperQwenEngine(
        model_path=args.model,
        profile=args.profile,
        ctx_size=args.ctx,
        auto_warm=not args.no_warm,
    )
    engine.start(on_status=lambda m: print(f"[HyperQwen] {m}", flush=True))
    print(
        f"[HyperQwen] Ready in {engine.telemetry.load_seconds:.1f}s! "
        "Commands: /think on|off, /stats, /clear, /quit\n"
    )

    history = []
    thinking = bool(args.thinking)
    try:
        while True:
            try:
                user_text = input("You> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                history.clear()
                print("[cleared]\n")
                continue
            if user_text.startswith("/think"):
                thinking = "on" in user_text.lower()
                print(f"[thinking = {'ON' if thinking else 'OFF'}]\n")
                continue
            if user_text == "/stats":
                t = engine.get_telemetry_payload()
                p = t["performance"]
                print(
                    f"[stats] last={p['last_gen_tps']} t/s | peak={p['peak_gen_tps']} t/s | "
                    f"pp={p['last_prompt_tps']} t/s | mtp={p['mtp_mean_len']}x | "
                    f"vram={t['gpu'].get('vram_used_mib')}/{t['gpu'].get('vram_total_mib')} MiB\n"
                )
                continue

            history.append({"role": "user", "content": user_text})
            print("Qwen4> ", end="", flush=True)
            full_text = []
            in_think = False
            timings = None
            for chunk in engine.chat_stream(
                history,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                enable_thinking=thinking,
            ):
                if "timings" in chunk:
                    timings = chunk["timings"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    if not in_think:
                        print("\n<think>\n", end="", flush=True)
                        in_think = True
                    print(rc, end="", flush=True)
                ct = delta.get("content")
                if ct:
                    if in_think:
                        print("\n</think>\n", end="", flush=True)
                        in_think = False
                    print(ct, end="", flush=True)
                    full_text.append(ct)
            print()
            if timings:
                tg = float(timings.get("predicted_per_second", 0.0) or 0.0)
                pp = float(timings.get("prompt_per_second", 0.0) or 0.0)
                mult = tg / UNSLOTH_BASELINE["decode_tps"] if tg > 0 else 0.0
                print(f"  [{tg:.1f} tok/s decode ({mult:.1f}x vs Unsloth) | {pp:.0f} tok/s prefill]\n")
            history.append({"role": "assistant", "content": "".join(full_text)})
    finally:
        engine.stop()
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from .server import BENCH_PROMPTS

    _print_banner()
    engine = HyperQwenEngine(
        model_path=args.model,
        profile=args.profile,
        ctx_size=args.ctx,
        auto_warm=not args.no_warm,
    )
    plan = engine.start(on_status=lambda m: print(f"[HyperQwen] {m}", flush=True))
    t = engine.get_telemetry_payload()
    print(
        f"\nEngine Ready: load={t['performance']['load_seconds']}s | "
        f"warmup={t['performance']['warmup_seconds']}s | "
        f"VRAM={t['gpu'].get('vram_used_mib')}/{t['gpu'].get('vram_total_mib')} MiB | "
        f"splits={t['performance']['tg_graph_splits']} (Unsloth was 32)\n"
    )
    print(f"{'Workload':<32} | {'Prefill':>14} | {'Decode':>14} | {'vs Unsloth':>12} | {'Wall':>6}")
    print("-" * 88)
    try:
        for _key, label, prompt, max_tok in BENCH_PROMPTS:
            t0 = time.perf_counter()
            res = engine.chat(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tok,
                temperature=0.0,
                enable_thinking=False,
            )
            wall = time.perf_counter() - t0
            tm = res.get("timings", {})
            pp = float(tm.get("prompt_per_second", 0.0) or 0.0)
            tg = float(tm.get("predicted_per_second", 0.0) or 0.0)
            mult = tg / UNSLOTH_BASELINE["decode_tps"] if tg > 0 else 0.0
            print(
                f"{label:<32} | {pp:>10.1f} t/s | {tg:>10.2f} t/s | {mult:>10.1f}x | {wall:>5.2f}s"
            )
        print("-" * 88)
        print(
            f"Unsloth Desktop Baseline         | "
            f"{UNSLOTH_BASELINE['prefill_tps']:>10.1f} t/s | "
            f"{UNSLOTH_BASELINE['decode_tps']:>10.2f} t/s |       1.0x | (dips to 4.8 t/s)"
        )
        print(f"Peak Decode Achieved             : {engine.telemetry.peak_gen_tps:.2f} tok/s "
              f"({engine.telemetry.peak_gen_tps / UNSLOTH_BASELINE['decode_tps']:.1f}x avg / "
              f"{engine.telemetry.peak_gen_tps / UNSLOTH_BASELINE['decode_dip_tps']:.1f}x vs dips)")
        print(f"Peak Prefill Achieved            : {engine.telemetry.peak_prompt_tps:.1f} tok/s "
              f"({engine.telemetry.peak_prompt_tps / UNSLOTH_BASELINE['prefill_tps']:.0f}x faster)")
    finally:
        engine.stop()
    return 0


def cmd_connect_atomic(args: argparse.Namespace) -> int:
    from .atomic_connect import connect_atomic_chat

    _print_banner()
    res = connect_atomic_chat(
        base_url=args.url,
        provider_name=args.name,
        model_id=args.model_id,
        select_default=not args.no_select,
    )
    print(f"Provider      : {res['provider']} ({res['base_url']})")
    print(f"Model         : {res['model_id']}")
    print(f"Core Settings : {'UPDATED' if res['core_updated'] else 'SKIPPED'}")
    print(f"Desktop UI DB : {'UPDATED (CRC verified: ' + str(res.get('wal_crc_verified')) + ' blocks, seq=' + str(res.get('wal_seq')) + ')' if res['ui_updated'] else 'SKIPPED'}")
    if res["backups"]:
        print("Backups       :")
        for b in res["backups"]:
            print(f"  - {b}")
    print("\nAtomic Chat is now connected to HyperQwen! Launch Atomic Chat to start chatting.")
    return 0


def cmd_connect_cline(args: argparse.Namespace) -> int:
    from .cline_connect import connect_cline

    _print_banner()
    res = connect_cline(
        base_url=args.url,
        model_id=args.model_id,
        api_key=args.api_key,
        context_window=args.ctx,
    )
    print(f"Provider      : openai-compatible ({res['base_url']})")
    print(f"Model         : {res['model_id']} (context={res['context_window']:,})")
    print(f"Cline CLI Auth: {'OK' if res['cli_used'] else 'fallback'}")
    print(f"Global State  : {res['global_state']}")
    print("\nCline is now connected to HyperQwen! Run `cline` or open Cline Desktop / VS Code.")
    return 0


def cmd_connect(args: argparse.Namespace) -> int:
    from .connectors import connect_agent, get_integrations_status

    _print_banner()
    if args.agent == "status":
        print(f"{'Agent':<14} | {'Protocol':<22} | {'Status':<12} | Config Path")
        print("-" * 88)
        for item in get_integrations_status(args.url):
            st = "CONNECTED" if item["connected"] else ("INSTALLED" if item["installed"] else "not found")
            print(f"{item['name']:<14} | {item['protocol']:<22} | {st:<12} | {item['config_path']}")
        return 0

    res = connect_agent(
        args.agent,
        base_url=args.url,
        model_id=args.model_id,
        context_window=args.ctx,
    )
    if args.agent == "all":
        for aid, info in res["connected"].items():
            mark = "OK" if info.get("ok") else f"ERR: {info.get('error')}"
            print(f"  [{mark}] {aid} -> {info.get('config_path', '')}")
    else:
        print(f"Connected     : {args.agent}")
        print(f"Endpoint      : {res.get('base_url', args.url)}")
        print(f"Model         : {res.get('model', res.get('model_id', args.model_id))}")
        print(f"Config Path   : {res.get('config_path', res.get('global_state', ''))}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hyperqwen",
        description="HyperQwen — Hardware-aware high-speed inference framework for Qwen4-35B-A3B",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", "-m", default=None, help="Path to primary GGUF shard (auto-detected if omitted)")
        p.add_argument(
            "--profile", "-p",
            choices=list(PROFILES.keys()),
            default="turbo",
            help="Execution profile (default: turbo)",
        )
        p.add_argument("--ctx", "-c", type=int, default=None, help="Override context length")
        p.add_argument("--no-warm", action="store_true", help="Skip PLE + GPU MoE cache startup warm-up")

    p_plan = sub.add_parser("plan", help="Inspect GGUF & hardware and print optimal placement plan")
    _add_common(p_plan)
    p_plan.set_defaults(func=cmd_plan)

    p_serve = sub.add_parser("serve", help="Start OpenAI-compatible server + HyperQwen Studio Web UI")
    _add_common(p_serve)
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    p_serve.add_argument("--open", action="store_true", help="Open HyperQwen Studio in browser")
    p_serve.set_defaults(func=cmd_serve)

    p_chat = sub.add_parser("chat", help="Interactive streaming terminal chat")
    _add_common(p_chat)
    p_chat.add_argument("--max-tokens", type=int, default=2048)
    p_chat.add_argument("--temp", type=float, default=0.7)
    p_chat.add_argument("--thinking", action="store_true", help="Enable thinking mode by default")
    p_chat.set_defaults(func=cmd_chat)

    p_bench = sub.add_parser("bench", help="Run automated benchmark suite vs Unsloth Desktop baseline")
    _add_common(p_bench)
    p_bench.set_defaults(func=cmd_bench)

    p_atomic = sub.add_parser("connect-atomic", help="Register HyperQwen as a provider inside Atomic Chat")
    p_atomic.add_argument("--url", default="http://127.0.0.1:8080/v1", help="HyperQwen OpenAI base URL")
    p_atomic.add_argument("--name", default="HyperQwen", help="Provider name in Atomic Chat")
    p_atomic.add_argument("--model-id", default="Qwen4-35B-A3B", help="Model ID to register")
    p_atomic.add_argument("--no-select", action="store_true", help="Do not set HyperQwen as the active default model")
    p_atomic.set_defaults(func=cmd_connect_atomic)

    p_cline = sub.add_parser("connect-cline", help="Connect Cline coding agent (CLI, Desktop, VS Code) to HyperQwen")
    p_cline.add_argument("--url", default="http://127.0.0.1:8080/v1", help="HyperQwen OpenAI base URL")
    p_cline.add_argument("--model-id", default="Qwen4-35B-A3B", help="Model ID to register")
    p_cline.add_argument("--api-key", default="hyperqwen", help="API key string")
    p_cline.add_argument("--ctx", type=int, default=32768, help="Context window reported to Cline (default: 32768)")
    p_cline.set_defaults(func=cmd_connect_cline)

    p_conn = sub.add_parser(
        "connect",
        help="One-click connect OpenCode, Claude Code, Pi, Qwen Code, Cline, or Atomic Chat",
    )
    p_conn.add_argument(
        "agent",
        choices=["opencode", "claude-code", "pi", "qwen-code", "cline", "atomic-chat", "all", "status"],
        help="Target agent ('all' connects all 5 coding agents, 'status' lists status)",
    )
    p_conn.add_argument("--url", default="http://127.0.0.1:8080/v1", help="HyperQwen OpenAI base URL")
    p_conn.add_argument("--model-id", default="Qwen4-35B-A3B", help="Model ID to register")
    p_conn.add_argument("--ctx", type=int, default=32768, help="Context window (default: 32768)")
    p_conn.set_defaults(func=cmd_connect)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
