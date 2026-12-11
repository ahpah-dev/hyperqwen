"""Connect Atomic Chat directly to a running HyperQwen OpenAI-compatible server.

Updates BOTH:
1. Atomic Chat Core config (`%APPDATA%/Atomic Chat/data/atomic-core/settings.json`)
   -> registers `HyperQwen` in `cloud.providers` (used by core API & iPhone remote access)
   -> also registers `Qwen4-35B-A3B` under `llamacpp-server` (`http://localhost:8080/v1`)
2. Atomic Chat Desktop UI WebView2 Local Storage LevelDB
   (`%LOCALAPPDATA%/chat.atomic.app/EBWebView/Default/Local Storage/leveldb/*.log`)
   -> appends a spec-compliant LevelDB WAL WriteBatch (verified Castagnoli CRC32C)
      adding the `HyperQwen` custom OpenAI provider with `Qwen4-35B-A3B`,
      enabling completion/tools/reasoning capabilities, and selecting it by default.
"""

from __future__ import annotations

import datetime
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LEVELDB_BLOCK_SIZE = 32768
MODEL_PROVIDER_KEY = b"_http://tauri.localhost\x00\x01model-provider"


def _make_crc32c_table() -> List[int]:
    poly = 0x82F63B78
    tbl: List[int] = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        tbl.append(c)
    return tbl


_CRC32C_TABLE = _make_crc32c_table()


def _crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _mask_crc(c: int) -> int:
    return (((c >> 15) | ((c << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _decode_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_wal_records(data: bytes) -> Tuple[List[bytes], int, int]:
    """Parse all logical LevelDB WAL records and verify every fragment CRC32C."""
    off = 0
    cur = bytearray()
    records: List[bytes] = []
    ok_crc = 0
    bad_crc = 0
    while off < len(data):
        rem = LEVELDB_BLOCK_SIZE - (off % LEVELDB_BLOCK_SIZE)
        if rem < 7:
            off += rem
            continue
        if off + 7 > len(data):
            break
        crc, length, rtype = struct.unpack("<IHB", data[off : off + 7])
        if rtype == 0 and length == 0 and crc == 0:
            off += rem
            continue
        payload = data[off + 7 : off + 7 + length]
        calc = _mask_crc(_crc32c(bytes([rtype]) + payload))
        if calc == crc:
            ok_crc += 1
        else:
            bad_crc += 1
        off += 7 + length
        if rtype == 1:  # FULL
            records.append(payload)
        elif rtype == 2:  # FIRST
            cur = bytearray(payload)
        elif rtype == 3:  # MIDDLE
            cur.extend(payload)
        elif rtype == 4:  # LAST
            cur.extend(payload)
            records.append(bytes(cur))
            cur = bytearray()
    return records, ok_crc, bad_crc


def _append_wal_record(existing: bytes, logical_payload: bytes) -> bytes:
    """Append one logical record to a LevelDB WAL stream with exact 32 KiB block framing."""
    out = bytearray(existing)
    pos = 0
    total = len(logical_payload)
    first = True
    while pos < total or first:
        rem = LEVELDB_BLOCK_SIZE - (len(out) % LEVELDB_BLOCK_SIZE)
        if rem < 7:
            out.extend(b"\x00" * rem)
            rem = LEVELDB_BLOCK_SIZE
        avail = rem - 7
        chunk_len = min(total - pos, avail)
        end = (pos + chunk_len) >= total
        if first and end:
            rtype = 1  # FULL
        elif first:
            rtype = 2  # FIRST
        elif end:
            rtype = 4  # LAST
        else:
            rtype = 3  # MIDDLE
        chunk = logical_payload[pos : pos + chunk_len]
        crc = _mask_crc(_crc32c(bytes([rtype]) + chunk))
        out.extend(struct.pack("<IHB", crc, chunk_len, rtype))
        out.extend(chunk)
        pos += chunk_len
        first = False
    return bytes(out)


def _decode_writebatch(batch: bytes) -> Tuple[int, int, List[Tuple[int, bytes, bytes]]]:
    seq, cnt = struct.unpack("<QI", batch[:12])
    pos = 12
    ops: List[Tuple[int, bytes, bytes]] = []
    for _ in range(cnt):
        vt = batch[pos]
        pos += 1
        klen, pos = _decode_varint(batch, pos)
        key = batch[pos : pos + klen]
        pos += klen
        val = b""
        if vt == 1:
            vlen, pos = _decode_varint(batch, pos)
            val = batch[pos : pos + vlen]
            pos += vlen
        ops.append((vt, key, val))
    return seq, cnt, ops


def _encode_put_writebatch(seq: int, key: bytes, value: bytes) -> bytes:
    out = bytearray()
    out.extend(struct.pack("<QI", seq, 1))
    out.append(1)  # kTypeValue
    out.extend(_encode_varint(len(key)))
    out.extend(key)
    out.extend(_encode_varint(len(value)))
    out.extend(value)
    return bytes(out)


def _is_atomic_running() -> bool:
    if os.name != "nt":
        return False
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq Atomic-Chat.exe", "/NH"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        if "Atomic-Chat.exe" in out:
            return True
        out2 = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq atomic-chat-app-core.exe", "/NH"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return "atomic-chat-app-core.exe" in out2
    except Exception:
        return False


def build_ui_provider_entry(
    provider_name: str,
    base_url: str,
    model_id: str,
    display_name: str,
    api_key: str = "hyperqwen",
) -> Dict[str, Any]:
    return {
        "provider": provider_name,
        "custom_endpoint": True,
        "active": True,
        "models": [
            {
                "id": model_id,
                "model": model_id,
                "name": display_name,
                "capabilities": ["completion", "tools", "reasoning"],
                "version": "1.0",
            }
        ],
        "settings": [
            {
                "key": "api-key",
                "title": "API Key",
                "description": "The OpenAI API uses API keys for authentication. Visit your [API Keys](https://platform.openai.com/account/api-keys) page to retrieve the API key you'll use in your requests.",
                "controller_type": "input",
                "controller_props": {
                    "placeholder": "Insert API Key",
                    "value": api_key,
                    "type": "password",
                    "input_actions": ["unobscure", "copy"],
                },
            },
            {
                "key": "base-url",
                "title": "Base URL",
                "description": "The base endpoint to use. See the [OpenAI API documentation](https://platform.openai.com/docs/api-reference/chat/create) for more information.",
                "controller_type": "input",
                "controller_props": {
                    "placeholder": "https://api.openai.com/v1",
                    "value": base_url,
                },
            },
        ],
        "api_key": api_key,
        "base_url": base_url,
    }


def connect_atomic_chat(
    base_url: str = "http://127.0.0.1:8080/v1",
    provider_name: str = "HyperQwen",
    model_id: str = "Qwen4-35B-A3B",
    display_name: str = "Qwen4-35B-A3B Uncensored (HyperQwen)",
    select_default: bool = True,
) -> Dict[str, Any]:
    """Wire Atomic Chat (both Core settings.json and Desktop UI Local Storage) to HyperQwen."""
    if _is_atomic_running():
        raise RuntimeError(
            "Atomic Chat is currently running and holds a lock on its settings database. "
            "Close Atomic Chat completely (including system tray) and re-run."
        )

    appdata = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    localappdata = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))

    core_settings_path = appdata / "Atomic Chat" / "data" / "atomic-core" / "settings.json"
    leveldb_dir = localappdata / "chat.atomic.app" / "EBWebView" / "Default" / "Local Storage" / "leveldb"

    result: Dict[str, Any] = {
        "provider": provider_name,
        "base_url": base_url,
        "model_id": model_id,
        "core_updated": False,
        "ui_updated": False,
        "backups": [],
    }

    # 1) Update Atomic Core settings.json
    if core_settings_path.is_file():
        bak = core_settings_path.with_name(core_settings_path.name + ".bak-before-hyperqwen")
        if not bak.exists():
            shutil.copy2(core_settings_path, bak)
            result["backups"].append(str(bak))

        cfg = json.loads(core_settings_path.read_text(encoding="utf-8"))
        cloud = cfg.setdefault("cloud", {})
        provs: List[Dict[str, Any]] = cloud.setdefault("providers", [])

        updated_existing = False
        for p in provs:
            if p.get("provider") == provider_name:
                p["base_url"] = base_url
                p["custom_headers"] = p.get("custom_headers", [])
                p["models"] = [model_id]
                updated_existing = True
            elif p.get("provider") == "llamacpp-server" and base_url.endswith(":8080/v1"):
                models_list = list(p.get("models") or [])
                if model_id not in models_list:
                    models_list.insert(0, model_id)
                p["models"] = models_list

        if not updated_existing:
            provs.append(
                {
                    "provider": provider_name,
                    "base_url": base_url,
                    "custom_headers": [],
                    "models": [model_id],
                }
            )

        cfg["revision"] = int(cfg.get("revision", 0)) + 1
        cfg["updated_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        core_settings_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        result["core_updated"] = True
        result["core_settings_path"] = str(core_settings_path)

    # 2) Update WebView2 Local Storage LevelDB WAL cleanly
    if leveldb_dir.is_dir():
        logs = sorted(leveldb_dir.glob("*.log"))
        if not logs:
            raise FileNotFoundError(f"No LevelDB WAL (.log) found in {leveldb_dir}")
        wal_path = logs[-1]
        bak = wal_path.with_name(wal_path.name + ".bak-before-hyperqwen")
        if not bak.exists():
            shutil.copy2(wal_path, bak)
            result["backups"].append(str(bak))

        raw_wal = wal_path.read_bytes()
        records, ok_crc, bad_crc = _parse_wal_records(raw_wal)
        if bad_crc > 0:
            raise RuntimeError(f"Refusing to modify {wal_path}: {bad_crc} pre-existing CRC errors.")

        latest_mp_raw: Optional[bytes] = None
        next_seq = 1
        for rec in records:
            if len(rec) < 12:
                continue
            seq, cnt, ops = _decode_writebatch(rec)
            next_seq = max(next_seq, seq + max(cnt, 1))
            for vt, key, val in ops:
                if vt == 1 and key == MODEL_PROVIDER_KEY:
                    latest_mp_raw = val

        if latest_mp_raw is None:
            raise RuntimeError(
                "Could not locate active `model-provider` record in Atomic Chat WAL. "
                "Open Atomic Chat once, close it, and re-run."
            )

        is_utf16 = latest_mp_raw[0] == 0
        mp_json = (
            latest_mp_raw[1:].decode("utf-16le")
            if is_utf16
            else latest_mp_raw[1:].decode("utf-8")
        )
        mp_obj = json.loads(mp_json)
        state = mp_obj.setdefault("state", {})
        ui_providers: List[Dict[str, Any]] = state.setdefault("providers", [])

        new_entry = build_ui_provider_entry(
            provider_name=provider_name,
            base_url=base_url,
            model_id=model_id,
            display_name=display_name,
        )

        replaced = False
        for idx, p in enumerate(ui_providers):
            if p.get("provider") == provider_name:
                ui_providers[idx] = new_entry
                replaced = True
            elif p.get("provider") == "llamacpp-server" and base_url.endswith(":8080/v1"):
                existing_ids = {m.get("id") for m in p.get("models", [])}
                if model_id not in existing_ids:
                    p.setdefault("models", []).insert(0, new_entry["models"][0])

        if not replaced:
            ui_providers.append(new_entry)

        if select_default:
            state["selectedProvider"] = provider_name
            state["selectedModel"] = dict(new_entry["models"][0])

        encoded_json = json.dumps(mp_obj, separators=(",", ":"), ensure_ascii=False)
        new_val = (
            b"\x00" + encoded_json.encode("utf-16le")
            if is_utf16
            else b"\x01" + encoded_json.encode("utf-8")
        )

        wb = _encode_put_writebatch(next_seq, MODEL_PROVIDER_KEY, new_val)
        new_wal = _append_wal_record(raw_wal, wb)

        # Verify integrity BEFORE touching disk
        v_recs, v_ok, v_bad = _parse_wal_records(new_wal)
        if v_bad != 0 or len(v_recs) != len(records) + 1:
            raise RuntimeError(f"WAL verification failed (bad_crc={v_bad}, recs={len(v_recs)}).")

        tmp_path = wal_path.with_name(wal_path.name + ".tmp")
        tmp_path.write_bytes(new_wal)
        os.replace(tmp_path, wal_path)

        result["ui_updated"] = True
        result["wal_path"] = str(wal_path)
        result["wal_seq"] = next_seq
        result["wal_crc_verified"] = v_ok

    return result
