"""Qwen4 PLE (Per-Layer Embedding / Engram) NVMe Page-Cache Pre-Warmer.

Qwen4-35B-A3B stores a 10.73 GiB n-gram hash table (`per_layer_token_embd.weight`)
on disk and reads 16 rows per token via lazy mmap. On cold runs, random 4 KiB
page faults against NVMe add jitter to decode latency.

This module implements the exact `qwen4exp` 64-bit XOR-multiply n-gram hash from
`qwen4exp.cpp`, computes the exact file byte offsets in Shard 2 for high-frequency
English, reasoning, chat-template, and code token n-grams, sorts them in ascending
disk-LBA order, and pre-reads them into Windows File System Cache using parallel
I/O threads.
"""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from .gguf_inspector import PLEConfig

MASK64 = (1 << 64) - 1


@dataclass
class PLEWarmupStats:
    ngrams_hashed: int
    unique_pages_touched: int
    bytes_read: int
    elapsed_ms: float


# Representative high-frequency text covering chat templates, reasoning, prose, and code
DEFAULT_WARMUP_CORPUS = [
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
    "<|im_start|>assistant\n<think>\nLet's break this down step by step. First, we need to understand the problem carefully.\n</think>\n",
    "The quick brown fox jumps over the lazy dog. In general, however, therefore, because, although, whereas, furthermore, in addition, for example, as a result, on the other hand, in conclusion.",
    "def main():\n    import os, sys, json, time, math\n    for i in range(len(items)):\n        if item is not None and isinstance(item, dict):\n            return {'status': 'ok', 'result': result}\n    raise ValueError('invalid input')\n",
    "async function fetchData(url) { const response = await fetch(url); if (!response.ok) throw new Error('HTTP error'); return await response.json(); }",
    "SELECT id, name, value FROM table WHERE status = 'active' ORDER BY created_at DESC LIMIT 100;",
    "```python\nclass Engine:\n    def __init__(self, config):\n        self.config = config\n```\n",
    "1. First\n2. Second\n3. Third\n- **Key point**: Here is how it works:\n",
]


def compute_ple_row_indices(
    token_sequences: Sequence[Sequence[int]],
    ple: PLEConfig,
) -> List[int]:
    """Compute exact `qwen4exp` PLE stored row indices for all n-grams in token_sequences."""
    if not ple.present or not ple.multipliers or not ple.head_offsets:
        return []

    ngram_size = ple.ngram_size
    per_gram = ple.heads_per_ngram
    eos = ple.eos_token_id
    mult = ple.multipliers
    offsets = ple.head_offsets
    vocabs = ple.head_vocab_sizes
    row_paired = ple.row_paired

    rows: List[int] = []
    for seq in token_sequences:
        for i, tok in enumerate(seq):
            # Build backward context window matching qwen4exp.cpp lines 1485-1493
            ctx = [tok]
            cut = False
            for s in range(1, ngram_size):
                prev_idx = i - s
                t = -1 if (cut or prev_idx < 0) else seq[prev_idx]
                if t < 0 or t == eos:
                    cut = True
                    ctx.append(eos)
                else:
                    ctx.append(t)

            # Hash for n = 2 .. ngram_size
            for n in range(2, ngram_size + 1):
                mixed = (ctx[0] * mult[0]) & MASK64
                for j in range(1, n):
                    mixed ^= (ctx[j] * mult[j]) & MASK64
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    h_i = base + g
                    r = (mixed % vocabs[h_i]) + offsets[h_i]
                    if row_paired:
                        r >>= 1
                    rows.append(int(r))
    return rows


def prewarm_ple_page_cache(
    ple: PLEConfig,
    token_sequences: Sequence[Sequence[int]],
    max_pages: int = 12000,
    workers: int = 6,
) -> PLEWarmupStats:
    """Touch NVMe pages for hot PLE n-gram rows in ascending offset order."""
    t0 = time.perf_counter()
    if not ple.present or not ple.tensor_path or ple.row_bytes <= 0:
        return PLEWarmupStats(0, 0, 0, 0.0)

    row_ids = compute_ple_row_indices(token_sequences, ple)
    if not row_ids:
        return PLEWarmupStats(0, 0, 0, 0.0)

    # Deduplicate to 4 KiB OS page boundaries and sort for NVMe elevator efficiency
    page_size = 4096
    base_off = ple.tensor_file_offset
    row_bytes = ple.row_bytes
    unique_pages = sorted({((base_off + r * row_bytes) // page_size) * page_size for r in row_ids})
    if len(unique_pages) > max_pages:
        unique_pages = unique_pages[:max_pages]

    # Split sorted pages across parallel reader threads
    chunks: List[List[int]] = [[] for _ in range(max(1, workers))]
    for idx, off in enumerate(unique_pages):
        chunks[idx % len(chunks)].append(off)

    path = ple.tensor_path

    def _touch_chunk(offsets: List[int]) -> int:
        total = 0
        if not offsets:
            return 0
        with open(path, "rb", buffering=0) as f:
            for off in offsets:
                f.seek(off)
                data = f.read(page_size)
                total += len(data)
        return total

    bytes_read = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        for n in pool.map(_touch_chunk, chunks):
            bytes_read += n

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return PLEWarmupStats(
        ngrams_hashed=len(row_ids),
        unique_pages_touched=len(unique_pages),
        bytes_read=bytes_read,
        elapsed_ms=round(dt_ms, 1),
    )
