"""Unified one-click connectors for coding agents & desktop chat clients.

Supported integrations:
- OpenCode      (~/.config/opencode/opencode.json)
- Claude Code   (~/.claude/settings.json -> Anthropic /v1/messages)
- Pi            (~/.pi/agent/models.json & settings.json)
- Qwen Code     (~/.qwen/settings.json)
- Cline         (~/.cline/data/settings/providers.json & globalState.json)
- Atomic Chat   (%APPDATA%/Atomic Chat + WebView2 Local Storage LevelDB)
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .atomic_connect import connect_atomic_chat
from .cline_connect import connect_cline


def _backup_once(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    bak = path.with_name(path.name + ".bak-before-hyperqwen")
    if not bak.exists():
        shutil.copy2(path, bak)
        return str(bak)
    return None


def _read_json(path: Path) -> Dict[str, Any]:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. OpenCode
# ---------------------------------------------------------------------------

def _opencode_path() -> Path:
    return Path.home() / ".config" / "opencode" / "opencode.json"


def connect_opencode(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    api_key: str = "hyperqwen",
    context_window: int = 32768,
) -> Dict[str, Any]:
    path = _opencode_path()
    bak = _backup_once(path)
    cfg = _read_json(path)
    if "$schema" not in cfg:
        cfg["$schema"] = "https://opencode.ai/config.json"

    providers = cfg.setdefault("provider", {})
    providers["hyperqwen"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "HyperQwen",
        "options": {
            "baseURL": base_url,
            "apiKey": api_key,
        },
        "models": {
            model_id: {
                "name": "Qwen4 35B A3B Uncensored (HyperQwen)",
                "limit": {"context": context_window, "output": 8192},
            },
            f"{model_id}-Fast": {
                "name": "Qwen4 35B A3B Fast (No-Think)",
                "limit": {"context": context_window, "output": 8192},
            },
        },
    }
    cfg["model"] = f"hyperqwen/{model_id}"
    _write_json(path, cfg)
    return {
        "agent": "opencode",
        "config_path": str(path),
        "base_url": base_url,
        "model": f"hyperqwen/{model_id}",
        "backup": bak,
    }


# ---------------------------------------------------------------------------
# 2. Claude Code (Anthropic Messages API -> http://127.0.0.1:8080/v1/messages)
# ---------------------------------------------------------------------------

def _claude_code_path() -> Path:
    return Path.home() / ".claude" / "settings.json"


def connect_claude_code(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    api_key: str = "hyperqwen",
    context_window: int = 32768,
) -> Dict[str, Any]:
    path = _claude_code_path()
    bak = _backup_once(path)
    cfg = _read_json(path)

    # Claude Code appends /v1/messages to ANTHROPIC_BASE_URL
    anthropic_root = base_url[:-3] if base_url.rstrip("/").endswith("/v1") else base_url.rstrip("/")

    env = cfg.setdefault("env", {})
    env["ANTHROPIC_API_KEY"] = ""
    env["ANTHROPIC_AUTH_TOKEN"] = api_key
    env["ANTHROPIC_BASE_URL"] = anthropic_root
    env["ANTHROPIC_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = f"{model_id}-Fast"
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = f"{model_id}-Fast"
    env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(context_window)
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "8192"
    env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["CLAUDE_CODE_USE_BEDROCK"] = ""
    env["CLAUDE_CODE_USE_FOUNDRY"] = ""
    env["CLAUDE_CODE_USE_VERTEX"] = ""

    cfg["model"] = model_id
    _write_json(path, cfg)
    return {
        "agent": "claude-code",
        "config_path": str(path),
        "base_url": anthropic_root,
        "model": model_id,
        "backup": bak,
    }


# ---------------------------------------------------------------------------
# 3. Pi Coding Agent
# ---------------------------------------------------------------------------

def _pi_dir() -> Path:
    return Path.home() / ".pi" / "agent"


def connect_pi(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    api_key: str = "hyperqwen",
    context_window: int = 32768,
) -> Dict[str, Any]:
    pi_dir = _pi_dir()
    models_path = pi_dir / "models.json"
    settings_path = pi_dir / "settings.json"
    backups = [b for b in (_backup_once(models_path), _backup_once(settings_path)) if b]

    models_cfg = _read_json(models_path)
    providers = models_cfg.setdefault("providers", {})
    providers["hyperqwen"] = {
        "api": "openai-completions",
        "apiKey": api_key,
        "baseUrl": base_url,
        "name": "HyperQwen",
        "compat": {
            "maxTokensField": "max_tokens",
            "reasoningEffortMap": {"medium": "high", "minimal": "low"},
            "supportsDeveloperRole": False,
            "supportsReasoningEffort": True,
            "supportsStore": False,
        },
        "models": [
            {
                "id": model_id,
                "name": "Qwen4 35B A3B Uncensored (HyperQwen)",
                "contextWindow": context_window,
                "maxTokens": 8192,
                "input": ["text"],
                "reasoning": True,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            },
            {
                "id": f"{model_id}-Fast",
                "name": "Qwen4 35B A3B Fast (No-Think)",
                "contextWindow": context_window,
                "maxTokens": 8192,
                "input": ["text"],
                "reasoning": False,
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            },
        ],
    }
    _write_json(models_path, models_cfg)

    settings_cfg = _read_json(settings_path)
    settings_cfg["defaultProvider"] = "hyperqwen"
    settings_cfg["defaultModel"] = model_id
    compaction = settings_cfg.setdefault("compaction", {})
    overrides = compaction.setdefault("modelOverrides", {})
    overrides[f"hyperqwen/{model_id}"] = {
        "keepRecentTokens": 3200,
        "reserveTokens": 4096,
    }
    _write_json(settings_path, settings_cfg)

    return {
        "agent": "pi",
        "config_path": str(models_path),
        "settings_path": str(settings_path),
        "base_url": base_url,
        "model": f"hyperqwen/{model_id}",
        "backups": backups,
    }


# ---------------------------------------------------------------------------
# 4. Qwen Code
# ---------------------------------------------------------------------------

def _qwen_code_path() -> Path:
    return Path.home() / ".qwen" / "settings.json"


def connect_qwen_code(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    api_key: str = "hyperqwen",
    context_window: int = 32768,
) -> Dict[str, Any]:
    path = _qwen_code_path()
    bak = _backup_once(path)
    cfg = _read_json(path)
    cfg.setdefault("$version", 4)

    env = cfg.setdefault("env", {})
    env["HYPERQWEN_API_KEY"] = api_key

    mp = cfg.setdefault("modelProviders", {})
    openai_list: List[Dict[str, Any]] = mp.setdefault("openai", [])
    entry = {
        "id": model_id,
        "name": "Qwen4 35B A3B Uncensored (HyperQwen)",
        "baseUrl": base_url,
        "envKey": "HYPERQWEN_API_KEY",
    }
    fast_entry = {
        "id": f"{model_id}-Fast",
        "name": "Qwen4 35B A3B Fast (HyperQwen)",
        "baseUrl": base_url,
        "envKey": "HYPERQWEN_API_KEY",
    }

    # Upsert both entries at the top
    openai_list[:] = [
        item for item in openai_list if item.get("id") not in (model_id, f"{model_id}-Fast")
    ]
    openai_list.insert(0, fast_entry)
    openai_list.insert(0, entry)

    cfg.setdefault("model", {})["name"] = model_id
    sec = cfg.setdefault("security", {}).setdefault("auth", {})
    sec["baseUrl"] = base_url
    sec["selectedType"] = "openai"

    _write_json(path, cfg)
    return {
        "agent": "qwen-code",
        "config_path": str(path),
        "base_url": base_url,
        "model": model_id,
        "backup": bak,
    }


# ---------------------------------------------------------------------------
# Unified Registry & Live Detection
# ---------------------------------------------------------------------------

def _check_connected_in_json(path: Path, needles: List[str]) -> bool:
    if not path.is_file():
        return False
    try:
        txt = path.read_text(encoding="utf-8", errors="ignore").lower()
        return all(n.lower() in txt for n in needles)
    except Exception:
        return False


def get_integrations_status(base_url: str = "http://127.0.0.1:8080/v1") -> List[Dict[str, Any]]:
    """Return install & connection status for all supported coding agents and chat apps."""
    host_port = base_url.replace("http://", "").replace("https://", "").split("/")[0]
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))

    oc_path = _opencode_path()
    cc_path = _claude_code_path()
    pi_models = _pi_dir() / "models.json"
    qc_path = _qwen_code_path()
    cline_prov = home / ".cline" / "data" / "settings" / "providers.json"
    atomic_cfg = appdata / "Atomic Chat" / "data" / "atomic-core" / "settings.json"

    return [
        {
            "id": "opencode",
            "name": "OpenCode",
            "category": "Coding Agent",
            "protocol": "OpenAI /v1",
            "description": "Terminal AI coding agent (adds HyperQwen provider & sets default model).",
            "installed": oc_path.parent.is_dir() or bool(shutil.which("opencode")),
            "connected": _check_connected_in_json(oc_path, ["hyperqwen", host_port]),
            "config_path": str(oc_path),
        },
        {
            "id": "claude-code",
            "name": "Claude Code",
            "category": "Coding Agent",
            "protocol": "Anthropic /v1/messages",
            "description": "Anthropic CLI coding agent via HyperQwen's native /v1/messages gateway.",
            "installed": cc_path.parent.is_dir() or bool(shutil.which("claude")),
            "connected": _check_connected_in_json(cc_path, ["ANTHROPIC_BASE_URL", host_port]),
            "config_path": str(cc_path),
        },
        {
            "id": "pi",
            "name": "Pi",
            "category": "Coding Agent",
            "protocol": "OpenAI /v1",
            "description": "Pi coding agent (registers Qwen4 + Fast in models.json & sets default).",
            "installed": _pi_dir().is_dir() or bool(shutil.which("pi")),
            "connected": _check_connected_in_json(pi_models, ["hyperqwen", host_port]),
            "config_path": str(pi_models),
        },
        {
            "id": "qwen-code",
            "name": "Qwen Code",
            "category": "Coding Agent",
            "protocol": "OpenAI /v1",
            "description": "Official Qwen CLI coding agent (adds HyperQwen to modelProviders & auth).",
            "installed": qc_path.parent.is_dir() or bool(shutil.which("qwen")),
            "connected": _check_connected_in_json(qc_path, ["HYPERQWEN_API_KEY", host_port]),
            "config_path": str(qc_path),
        },
        {
            "id": "cline",
            "name": "Cline",
            "category": "Coding Agent",
            "protocol": "OpenAI /v1",
            "description": "Cline CLI, Desktop & VS Code extension (openai-compatible + globalState).",
            "installed": (home / ".cline").is_dir() or bool(shutil.which("cline")),
            "connected": _check_connected_in_json(cline_prov, ["Qwen4-35B-A3B", host_port]),
            "config_path": str(cline_prov),
        },
        {
            "id": "atomic-chat",
            "name": "Atomic Chat",
            "category": "Desktop Chat",
            "protocol": "OpenAI /v1",
            "description": "Atomic Chat Desktop UI & Core (requires Atomic Chat closed during sync).",
            "installed": atomic_cfg.is_file(),
            "connected": _check_connected_in_json(atomic_cfg, ["HyperQwen", host_port]),
            "config_path": str(atomic_cfg),
        },
    ]


CONNECTORS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "opencode": connect_opencode,
    "claude-code": connect_claude_code,
    "pi": connect_pi,
    "qwen-code": connect_qwen_code,
    "cline": connect_cline,
    "atomic-chat": connect_atomic_chat,
}


def connect_agent(
    agent_id: str,
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    context_window: int = 32768,
) -> Dict[str, Any]:
    if agent_id == "all":
        results = {}
        for aid in ("opencode", "claude-code", "pi", "qwen-code", "cline"):
            try:
                results[aid] = {"ok": True, **connect_agent(aid, base_url, model_id, context_window)}
            except Exception as exc:
                results[aid] = {"ok": False, "error": str(exc)}
        return {"connected": results}

    fn = CONNECTORS.get(agent_id)
    if fn is None:
        raise ValueError(f"Unknown integration '{agent_id}'. Valid: {list(CONNECTORS)} or 'all'")

    if agent_id == "atomic-chat":
        return fn(base_url=base_url, model_id=model_id)
    return fn(base_url=base_url, model_id=model_id, context_window=context_window)
