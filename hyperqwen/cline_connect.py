"""Connect Cline coding agent (CLI, Desktop App, and VS Code extension) to HyperQwen."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict


def _find_cline_cli() -> str | None:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Cline" / "cline-cli.exe",
        Path(os.environ.get("APPDATA", "")) / "npm" / "cline.cmd",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return shutil.which("cline")


def connect_cline(
    base_url: str = "http://127.0.0.1:8080/v1",
    model_id: str = "Qwen4-35B-A3B",
    api_key: str = "hyperqwen",
    context_window: int = 32768,
    max_tokens: int = 8192,
) -> Dict[str, Any]:
    """Configure Cline (`~/.cline/data/globalState.json` & `secrets.json`) to use HyperQwen."""
    cline_data = Path.home() / ".cline" / "data"
    gs_path = cline_data / "globalState.json"
    sec_path = cline_data / "secrets.json"
    backups = []

    # Use official Cline CLI auth if available
    cli_bin = _find_cline_cli()
    cli_used = False
    if cli_bin:
        try:
            subprocess.run(
                [cli_bin, "auth", "-p", "openai", "-k", api_key, "-m", model_id, "-b", base_url],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            cli_used = True
        except Exception:
            pass

    # Ensure model metadata (contextWindow, maxTokens, supportsPromptCache, etc.) is optimal
    cline_data.mkdir(parents=True, exist_ok=True)
    if gs_path.is_file():
        bak = gs_path.with_name(gs_path.name + ".bak-before-hyperqwen")
        if not bak.exists():
            shutil.copy2(gs_path, bak)
            backups.append(str(bak))
        gs = json.loads(gs_path.read_text(encoding="utf-8"))
    else:
        gs = {}

    model_info = {
        "maxTokens": max_tokens,
        "contextWindow": context_window,
        "supportsImages": False,
        "supportsPromptCache": True,
        "inputPrice": 0,
        "outputPrice": 0,
        "temperature": 0.2,
    }

    gs["actModeApiProvider"] = "openai"
    gs["planModeApiProvider"] = "openai"
    gs["openAiBaseUrl"] = base_url
    gs["actModeOpenAiModelId"] = model_id
    gs["planModeOpenAiModelId"] = model_id
    gs["actModeOpenAiModelInfo"] = model_info
    gs["planModeOpenAiModelInfo"] = model_info
    gs_path.write_text(json.dumps(gs, indent=2), encoding="utf-8")

    # Ensure API key is persisted in secrets.json if CLI didn't write it
    if sec_path.is_file():
        sec = json.loads(sec_path.read_text(encoding="utf-8"))
    else:
        sec = {}
    if not sec.get("openAiApiKey"):
        sec["openAiApiKey"] = api_key
        sec_path.write_text(json.dumps(sec, indent=2), encoding="utf-8")

    return {
        "provider": "openai",
        "base_url": base_url,
        "model_id": model_id,
        "context_window": context_window,
        "cli_used": cli_used,
        "global_state": str(gs_path),
        "backups": backups,
    }
