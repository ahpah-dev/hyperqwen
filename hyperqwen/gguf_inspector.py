"""Zero-dependency GGUF v3 multi-shard inspector for Qwen4-35B-A3B (`qwen4exp`).

Parses GGUF headers directly in milliseconds to extract:
- Architecture hyperparameters (layers, experts, attention heads, recurrent layers, MTP)
- Per-Layer Embedding (PLE / Engram) n-gram hash parameters & file byte layout
- Exact per-tensor sizes, quantization formats, and homogeneous MoE layer groups
- Auto-discovery of Unsloth Desktop / HuggingFace cached Qwen4 models
"""

from __future__ import annotations

import glob
import os
import re
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GGUF_MAGIC = b"GGUF"

# ggml_type -> (name, block_size, type_size_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# Scalar GGUF metadata value struct formats
_SCALAR_FMTS: Dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

# Keys we want to keep in memory (skip huge tokenizer string/merge arrays for speed)
_KEEP_ARRAY_PREFIXES = (
    "qwen4exp.",
    "general.",
)


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    type_id: int
    type_name: str
    size_bytes: int
    data_offset: int  # relative to tensor data section in its shard
    shard_path: str
    shard_data_start: int  # absolute file offset where tensor data begins


@dataclass
class MoELayerInfo:
    layer_idx: int
    expert_bytes: int = 0
    dense_bytes: int = 0
    expert_types: Tuple[str, ...] = ()
    is_mtp: bool = False


@dataclass
class MoEGroup:
    """Contiguous group of MoE layers sharing identical expert quant layout."""

    signature: str
    layers: List[int] = field(default_factory=list)
    total_bytes: int = 0

    @property
    def total_mib(self) -> float:
        return self.total_bytes / (1024 * 1024)


@dataclass
class PLEConfig:
    """Per-Layer Embedding (Engram n-gram hash table) specification."""

    present: bool = False
    tensor_path: str = ""
    tensor_file_offset: int = 0
    tensor_size_bytes: int = 0
    row_bytes: int = 0
    row_paired: bool = False
    ngram_size: int = 3
    heads_per_ngram: int = 8
    n_heads: int = 16
    head_dim: int = 128
    eos_token_id: int = 248044
    multipliers: List[int] = field(default_factory=list)
    head_offsets: List[int] = field(default_factory=list)
    head_vocab_sizes: List[int] = field(default_factory=list)


@dataclass
class ModelInspection:
    primary_shard: str
    shards: List[str]
    mmproj_path: Optional[str]
    arch: str
    name: str
    size_label: str
    n_layers: int  # active trunk layers (40 for Qwen4-35B-A3B)
    n_layers_all: int  # including MTP layers (41)
    n_mtp_layers: int
    n_ctx_train: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int
    full_attn_layers: int
    recurrent_layers: int
    n_experts: int
    n_experts_used: int
    n_vocab: int
    total_file_bytes: int
    dense_backbone_bytes: int
    output_head_bytes: int
    token_embd_bytes: int
    moe_total_bytes: int
    mtp_total_bytes: int
    mtp_expert_bytes: int
    mtp_dense_bytes: int
    ple: PLEConfig
    layers: Dict[int, MoELayerInfo]
    moe_groups: List[MoEGroup]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def dense_plus_output_mib(self) -> float:
        return (self.dense_backbone_bytes + self.output_head_bytes) / (1024 * 1024)

    @property
    def moe_total_mib(self) -> float:
        return self.moe_total_bytes / (1024 * 1024)

    @property
    def mtp_total_mib(self) -> float:
        return self.mtp_total_bytes / (1024 * 1024)

    @property
    def ple_mib(self) -> float:
        return self.ple.tensor_size_bytes / (1024 * 1024)

    @property
    def total_file_gib(self) -> float:
        return self.total_file_bytes / (1024 ** 3)


def _read_string(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    if vtype in _SCALAR_FMTS:
        f.seek(struct.calcsize(_SCALAR_FMTS[vtype]), 1)
    elif vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        etype, cnt = struct.unpack("<IQ", f.read(12))
        if etype in _SCALAR_FMTS:
            f.seek(cnt * struct.calcsize(_SCALAR_FMTS[etype]), 1)
        else:
            for _ in range(cnt):
                _skip_value(f, etype)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _read_value(f, vtype: int, keep_array: bool = True) -> Any:
    if vtype in _SCALAR_FMTS:
        fmt = _SCALAR_FMTS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _read_string(f)
    if vtype == 9:
        etype, cnt = struct.unpack("<IQ", f.read(12))
        if not keep_array:
            if etype in _SCALAR_FMTS:
                f.seek(cnt * struct.calcsize(_SCALAR_FMTS[etype]), 1)
            else:
                for _ in range(cnt):
                    _skip_value(f, etype)
            return f"<array[{cnt}]>"
        if etype in _SCALAR_FMTS:
            fmt = _SCALAR_FMTS[etype]
            item_sz = struct.calcsize(fmt)
            raw = f.read(cnt * item_sz)
            return list(struct.unpack(f"<{cnt}{fmt[1]}", raw))
        return [_read_value(f, etype, True) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def resolve_shards(primary_gguf: str) -> List[str]:
    """Given shard 1 (or any shard) of a split GGUF, return all sorted shard paths."""
    p = Path(primary_gguf)
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name, re.IGNORECASE)
    if not m:
        return [str(p)]
    prefix, _, total_str = m.groups()
    total = int(total_str)
    shards = []
    for i in range(1, total + 1):
        cand = p.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            shards.append(str(cand))
    return shards if shards else [str(p)]


def find_mmproj(primary_gguf: str) -> Optional[str]:
    """Locate sibling or parent mmproj*.gguf if present."""
    p = Path(primary_gguf)
    for folder in (p.parent, p.parent.parent):
        if folder.is_dir():
            for cand in sorted(folder.glob("mmproj*.gguf")):
                if cand.is_file():
                    return str(cand)
    return None


def discover_qwen4_models() -> List[str]:
    """Auto-discover Qwen4 GGUF primary shards in Unsloth / HuggingFace / local caches."""
    user = Path.home()
    found: List[str] = []
    seen = set()

    def _scan_dir(root: Path, max_depth: int, hub_filter: bool = False) -> None:
        if not root.is_dir():
            return
        root_str = str(root)
        root_depth = root_str.rstrip("\\/").count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root_str):
            depth = dirpath.rstrip("\\/").count(os.sep) - root_depth
            if hub_filter and depth == 0:
                dirnames[:] = [d for d in dirnames if "qwen4" in d.lower()]
            elif depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d for d in dirnames
                    if d not in (".git", "node_modules", "__pycache__", ".venv", "venv", "blobs", ".locks", "trees")
                ]
            for fn in filenames:
                low = fn.lower()
                if not low.endswith(".gguf") or low.startswith("mmproj"):
                    continue
                if "qwen4" not in low and "qwen4" not in dirpath.lower():
                    continue
                m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", low)
                if m and int(m.group(1)) != 1:
                    continue
                full = str(Path(dirpath) / fn)
                if full not in seen:
                    seen.add(full)
                    found.append(full)

    _scan_dir(user / ".cache" / "huggingface" / "hub", max_depth=4, hub_filter=True)
    _scan_dir(user / ".unsloth" / "studio" / "library", max_depth=3)
    _scan_dir(user / "Downloads", max_depth=2)

    # Prefer abliterated / uncensored Qwen4-35B-A3B first
    found.sort(
        key=lambda p: (
            0 if "abliterated" in p.lower() or "uncensored" in p.lower() else 1,
            0 if "35b" in p.lower() else 1,
            p.lower(),
        )
    )
    return found


def inspect_gguf(primary_gguf: str) -> ModelInspection:
    """Fast binary inspection of all shards of a GGUF model."""
    shards = resolve_shards(primary_gguf)
    metadata: Dict[str, Any] = {}
    tensors: List[TensorInfo] = []
    total_file_bytes = 0

    for shard_idx, shard_path in enumerate(shards):
        total_file_bytes += os.path.getsize(shard_path)
        with open(shard_path, "rb") as f:
            magic = f.read(4)
            if magic != GGUF_MAGIC:
                raise ValueError(f"Invalid GGUF file: {shard_path}")
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            alignment = 32
            for _ in range(n_kv):
                key = _read_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                keep_arr = any(key.startswith(pfx) for pfx in _KEEP_ARRAY_PREFIXES)
                if shard_idx == 0:
                    val = _read_value(f, vtype, keep_array=keep_arr)
                    if key == "general.alignment" and isinstance(val, int):
                        alignment = val
                    if keep_arr or vtype != 9:
                        metadata[key] = val
                else:
                    if key == "general.alignment":
                        val = _read_value(f, vtype, keep_array=False)
                        if isinstance(val, int):
                            alignment = val
                    else:
                        _skip_value(f, vtype)

            shard_tensors: List[Tuple[str, Tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                tname = _read_string(f)
                ndims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
                tid, toff = struct.unpack("<IQ", f.read(12))
                shard_tensors.append((tname, dims, tid, toff))

            pos = f.tell()
            data_start = ((pos + alignment - 1) // alignment) * alignment

            for tname, dims, tid, toff in shard_tensors:
                type_name, bs, ts = GGML_TYPES.get(tid, (f"TYPE_{tid}", 1, 2))
                ne = 1
                for d in dims:
                    ne *= d
                sz = (ne // bs) * ts
                tensors.append(
                    TensorInfo(
                        name=tname,
                        dims=dims,
                        type_id=tid,
                        type_name=type_name,
                        size_bytes=sz,
                        data_offset=toff,
                        shard_path=shard_path,
                        shard_data_start=data_start,
                    )
                )

    arch = str(metadata.get("general.architecture", "unknown"))
    prefix = f"{arch}."

    n_layers_all = int(metadata.get(prefix + "block_count", 40))
    n_mtp_layers = int(metadata.get(prefix + "nextn_predict_layers", 0))
    n_layers = n_layers_all - n_mtp_layers
    n_ctx_train = int(metadata.get(prefix + "context_length", 32768))
    n_embd = int(metadata.get(prefix + "embedding_length", 2048))
    n_head = int(metadata.get(prefix + "attention.head_count", 16))
    n_head_kv = int(metadata.get(prefix + "attention.head_count_kv", 2))
    head_dim_k = int(metadata.get(prefix + "attention.key_length", 256))
    head_dim_v = int(metadata.get(prefix + "attention.value_length", 256))
    n_experts = int(metadata.get(prefix + "expert_count", 0))
    n_experts_used = int(metadata.get(prefix + "expert_used_count", 0))
    n_vocab = 248320
    recr_arr = metadata.get(prefix + "attention.recurrent_layers")
    if isinstance(recr_arr, list) and len(recr_arr) >= n_layers:
        recurrent_layers = sum(1 for x in recr_arr[:n_layers] if x)
        full_attn_layers = n_layers - recurrent_layers
    else:
        interval = int(metadata.get(prefix + "full_attention_interval", 4))
        full_attn_layers = n_layers // max(interval, 1)
        recurrent_layers = n_layers - full_attn_layers

    # Classify tensors
    layers: Dict[int, MoELayerInfo] = {}
    layer_types_acc: Dict[int, set] = defaultdict(set)
    dense_backbone = 0
    output_head = 0
    token_embd = 0
    moe_total = 0
    mtp_total = 0
    mtp_exp = 0
    mtp_dense = 0
    ple_tensor: Optional[TensorInfo] = None

    for t in tensors:
        if t.name == "per_layer_token_embd.weight":
            ple_tensor = t
        elif t.name == "token_embd.weight":
            token_embd += t.size_bytes
            if len(t.dims) >= 2:
                n_vocab = int(t.dims[1])
        elif t.name.startswith("output"):
            output_head += t.size_bytes
        elif t.name.startswith("blk."):
            parts = t.name.split(".")
            L = int(parts[1])
            is_mtp = L >= n_layers
            info = layers.setdefault(L, MoELayerInfo(layer_idx=L, is_mtp=is_mtp))
            if "_exps." in t.name:
                info.expert_bytes += t.size_bytes
                layer_types_acc[L].add(t.type_name)
                if is_mtp:
                    mtp_exp += t.size_bytes
                    mtp_total += t.size_bytes
                else:
                    moe_total += t.size_bytes
            else:
                info.dense_bytes += t.size_bytes
                if is_mtp:
                    mtp_dense += t.size_bytes
                    mtp_total += t.size_bytes
                else:
                    dense_backbone += t.size_bytes

    for L, info in layers.items():
        info.expert_types = tuple(sorted(layer_types_acc.get(L, ())))

    # Group trunk MoE layers by homogeneous expert quant signature (mirrors llama-moe-cache grouping)
    groups_map: Dict[str, MoEGroup] = {}
    for L in sorted(layers):
        info = layers[L]
        if info.is_mtp or info.expert_bytes == 0:
            continue
        sig = "+".join(info.expert_types)
        if sig not in groups_map:
            groups_map[sig] = MoEGroup(signature=sig)
        groups_map[sig].layers.append(L)
        groups_map[sig].total_bytes += info.expert_bytes
    moe_groups = list(groups_map.values())

    # Build PLE configuration
    ple = PLEConfig()
    if ple_tensor is not None:
        head_dim = int(metadata.get(prefix + "embedding_length_per_layer_input", 128))
        ngram_size = int(metadata.get(prefix + "ple.ngram_size", 3))
        heads_per = int(metadata.get(prefix + "ple.heads_per_ngram", 8))
        n_heads = (ngram_size - 1) * heads_per
        _, bs, ts = GGML_TYPES.get(ple_tensor.type_id, ("IQ4_NL", 32, 18))
        row_paired = len(ple_tensor.dims) >= 1 and int(ple_tensor.dims[0]) == 2 * head_dim
        stored_cols = int(ple_tensor.dims[0]) if ple_tensor.dims else head_dim
        row_bytes = (stored_cols // bs) * ts
        ple = PLEConfig(
            present=True,
            tensor_path=ple_tensor.shard_path,
            tensor_file_offset=ple_tensor.shard_data_start + ple_tensor.data_offset,
            tensor_size_bytes=ple_tensor.size_bytes,
            row_bytes=row_bytes,
            row_paired=row_paired,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per,
            n_heads=n_heads,
            head_dim=head_dim,
            eos_token_id=int(metadata.get(prefix + "ple.eos_token_id", 248044)),
            multipliers=[int(x) for x in metadata.get(prefix + "ple.layer_multipliers", [])],
            head_offsets=[int(x) for x in metadata.get(prefix + "ple.head_offsets", [])],
            head_vocab_sizes=[int(x) for x in metadata.get(prefix + "ple.head_vocab_sizes", [])],
        )

    return ModelInspection(
        primary_shard=shards[0],
        shards=shards,
        mmproj_path=find_mmproj(shards[0]),
        arch=arch,
        name=str(metadata.get("general.name", Path(primary_gguf).stem)),
        size_label=str(metadata.get("general.size_label", "")),
        n_layers=n_layers,
        n_layers_all=n_layers_all,
        n_mtp_layers=n_mtp_layers,
        n_ctx_train=n_ctx_train,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
        full_attn_layers=full_attn_layers,
        recurrent_layers=recurrent_layers,
        n_experts=n_experts,
        n_experts_used=n_experts_used,
        n_vocab=n_vocab,
        total_file_bytes=total_file_bytes,
        dense_backbone_bytes=dense_backbone,
        output_head_bytes=output_head,
        token_embd_bytes=token_embd,
        moe_total_bytes=moe_total,
        mtp_total_bytes=mtp_total,
        mtp_expert_bytes=mtp_exp,
        mtp_dense_bytes=mtp_dense,
        ple=ple,
        layers=layers,
        moe_groups=moe_groups,
        metadata=metadata,
    )
