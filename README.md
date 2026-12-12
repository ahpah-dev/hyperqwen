# HyperQwen — High-Speed Inference Framework for Qwen4-35B-A3B

**HyperQwen** is a hardware-aware inference framework built to run **Qwen4-35B-A3B (`qwen4exp`)** at **8x–11x faster decode** and **200x+ faster prompt processing** on constrained-VRAM / low-bandwidth-RAM PCs (tested on **RTX 5070 12 GB + Ryzen 9 3900X + 16 GB single-channel DDR4-2666**) — with **zero quality loss** and **zero extra disk space** (reusing your existing Unsloth / HuggingFace GGUF cache directly).

## Verified Benchmarks (RTX 5070 12 GB + 16 GB DDR4-2666)

| Workload / Metric | Unsloth Desktop Baseline | **HyperQwen (`turbo`)** | Speedup |
|---|---:|---:|---:|
| **Long Prompt Prefill (~1.4K tok)** | 6.5 tok/s | **1,401.1 tok/s** | **216x faster** |
| **Technical Prose Decode** | 14.7 tok/s (dips to 4.8) | **113.7 – 117.1 tok/s** | **7.7x – 8.0x** (24x vs dips) |
| **Python Code Generation** | 14.7 tok/s (dips to 4.8) | **150.8 – 165.6 tok/s** | **10.3x – 11.3x** (34x vs dips) |
| **Model Load Time** | 47.1 s | **26.2 s** (+2.0 s warm-up) | **1.8x faster** |
| **Decode Graph Splits** | 32 splits | **2 splits** (on-device CUDA) | **16x fewer PCIe syncs** |

## Key Architecture & Optimizations

1. **Zero-Dependency GGUF v3 Multi-Shard Inspector** (`hyperqwen/gguf_inspector.py`): Parses split `qwen4exp` headers in milliseconds, classifying the dense backbone, homogeneous MoE layer groups (`L00–L23` `IQ2_XS/IQ2_S` vs `L24–L39` `IQ2_S/IQ3_XXS`), the 10.73 GiB lazy-read PLE n-gram table (`per_layer_token_embd.weight`), and the built-in `blk.40` MTP predictor.
2. **MoE Working-Set Phase-Transition Planner** (`hyperqwen/planner.py`):
   - Statically pins the 16 larger `L24–L39` MoE layers + dense backbone + output head + `blk.40` MTP predictor in VRAM.
   - Places the homogeneous 24-layer `L00–L23` group (5.52 GiB) in pinned DMA host RAM backed by a dynamically sized **~3.68 GiB on-device GPU MoE cache (~67% coverage)** — staying strictly above the ~55% LRU working-set cliff with **100% on-device CUDA lookup (`splits = 2`)** and zero Direct I/O stalls.
   - Enables built-in **MTP-4 + ngram-mod** speculative decoding (`blk.40` pinned on GPU, `--spec-draft-n-ubatch 64`, 65,536-token restricted draft head), `q4_0` KV/indexer caches, Blackwell `sm_120` **PDL**, **CUDA Graph Opt**, and **Layer-Major MoE Prefill**.
3. **PLE N-Gram & Hot-Expert Pre-Warmers** (`hyperqwen/ple_prewarmer.py`, `hyperqwen/engine.py`): Uses Qwen4's exact 64-bit XOR-multiply n-gram hash to pre-warm hot Shard 2 NVMe pages into Windows File Cache and seeds the GPU MoE cache in ~2 seconds so even prompt #1 runs hot.
4. **OpenAI-Compatible Server + Studio Web UI** (`hyperqwen/server.py`, `hyperqwen/ui/index.html`): Full SSE streaming `/v1/chat/completions`, `/v1/models`, live tok/s & VRAM/MoE telemetry HUD, reasoning effort controls, profile hot-switcher (`turbo`, `balanced`, `long`, `nomtp`, `vision`), and 1-click benchmark runner.
5. **One-Click Connectors (Web UI + CLI)**:
   - Open **HyperQwen Studio → 1-Click Connectors** (or run `.\hyperqwen.bat connect <agent|all>`) to wire up:
     - **OpenCode** (`~/.config/opencode/opencode.json`)
     - **Claude Code** (`~/.claude/settings.json` via HyperQwen's native Anthropic `/v1/messages` gateway)
     - **Pi** (`~/.pi/agent/models.json` & `settings.json`)
     - **Qwen Code** (`~/.qwen/settings.json`)
     - **Cline** (`~/.cline/data/settings/providers.json` & `globalState.json`)
     - **Atomic Chat** (Desktop UI + Core)

## Quick Start

### 1. Double-Click Launch (Windows)
Double-click **`Launch_HyperQwen.bat`** to start the server and open **HyperQwen Studio** at `http://127.0.0.1:8080`.

### 2. CLI Usage
```powershell
# Inspect hardware & print exact VRAM/MoE placement plan (instant, no GPU load)
.\hyperqwen.bat plan

# Launch OpenAI API server + Studio Web UI
.\hyperqwen.bat serve --profile turbo --port 8080 --open
.\hyperqwen.bat serve --profile balanced --open   # 32K context (recommended for Cline coding)
.\hyperqwen.bat serve --profile long --open       # 65K context
.\hyperqwen.bat serve --profile vision --open     # + mmproj-BF16 vision

# Interactive streaming terminal chat
.\hyperqwen.bat chat

# Live 3-workload benchmark
.\hyperqwen.bat bench

# One-click connect coding agents (or check status)
.\hyperqwen.bat connect status
.\hyperqwen.bat connect all          # OpenCode, Claude Code, Pi, Qwen Code & Cline
.\hyperqwen.bat connect opencode
.\hyperqwen.bat connect claude-code
.\hyperqwen.bat connect pi
.\hyperqwen.bat connect qwen-code
.\hyperqwen.bat connect cline
.\hyperqwen.bat connect atomic-chat
```

### 3. Connect Any OpenAI-Compatible Client
- **Base URL**: `http://127.0.0.1:8080/v1`
- **API Key**: `hyperqwen`
- **Models**: `Qwen4-35B-A3B` (reasoning + tools) or `Qwen4-35B-A3B-Fast` (instant non-thinking)

### 4. Python SDK
```python
from hyperqwen import HyperQwenEngine

engine = HyperQwenEngine(profile="turbo")
engine.start()
for chunk in engine.chat_stream([{"role": "user", "content": "Explain Blackwell PDL."}]):
    print(chunk["choices"][0]["delta"].get("content", ""), end="", flush=True)
engine.stop()
```

## Requirements
- Windows x64 + NVIDIA GPU (optimized for RTX 50-series Blackwell; works on Ampere/Ada/Hopper too)
- Python 3.10+ (`fastapi`, `uvicorn`)
- Unsloth's Blackwell-enabled `llama.cpp` runtime & cached Qwen4 GGUF (auto-discovered from Unsloth Desktop / HuggingFace cache)

## License
MIT
