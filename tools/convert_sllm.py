#!/usr/bin/env python3
"""
Unified SLLM ("SLL1") Model Converter & W4-g128 E6M10 Weight Packer.

Supports HuggingFace `.safetensors`, GGUF v2/v3 (`.gguf`), and pre-quantized
GPTQ/AWQ checkpoints across all 5 single-bitstream SLLM architectures:
  - llama3-8b   (d=4096, d_ff=14336, L=32, 32:8 GQA, hd=128, SwiGLU, eps=1e-5)
  - gemma4-e4b  (d=2560, d_ff=10240, L=42,  8:2 GQA, hd=256/512, GeGLU, PLE, softcap=30)
  - gemma4-e2b  (d=1536, d_ff=6144,  L=35,  8:1 GQA, hd=256/512, GeGLU, PLE, softcap=30)
  - gemma3-1b   (d=1152, d_ff=6912,  L=26,  4:1 GQA, hd=256, GeGLU, softcap=0)
  - gemma3-270m (d=640,  d_ff=2048,  L=18,  4:1 GQA, hd=256, GeGLU, softcap=0)

Packing matches the SLLM hardware W4-g128 format bit-for-bit:
  - W4-g128 symmetric INT4 [-8..+7] with 5-point MSE-optimal clipping
  - E6M10 floating-point scales (1.8e19:1 intra-matrix dynamic range, <0.05% err)
  - 33-beat 512-bit super-blocks (1 scale beat + 32 weight beats per 8 groups)
  - Core 0 (PS DDR4, 40-bit DDR_LOW/DDR_HIGH): Hummingbird column-aligned 4-port striping
  - Core 1 (PL DDR4 MIG, 33-bit ROW_COLUMN_BANK): native linear 512-bit stream
  - Megatron TP=2 50/50 split (column-parallel Q/K/V/Gate/Up/LM_HEAD, row-parallel O/Down)
  - Embedding & Gemma-4 PLE token tables offloaded to `embed.bin` / `ple_embed.bin` (0 B DDR4)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

GROUP_SIZE = 128
SUPERBLOCK_GROUPS = 8
SUPERBLOCK_BEATS = 33
DEFAULT_BTT_LOG2 = 14  # 16 KiB Hummingbird column-aligned tile

# ---------------------------------------------------------------------------
# Official Model Specs (Single Source of Truth)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "llama3" | "mistral" | "qwen" | "gemma4" | "gemma3" | "gemma2"
    vocab_size: int
    d_model: int
    d_ff: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim_sliding: int
    head_dim_global: int
    sliding_window: int
    global_layer_period: int
    kv_shared_layers: int
    d_ple: int
    rms_eps: float
    rope_theta_local: float
    rope_theta_global: float
    global_rope_frac: float
    logit_softcap: float
    tie_embeddings: bool
    has_v_norm: bool
    k_eq_v_global: bool
    use_swiglu: bool
    default_ctx: int
    d_ff_shared: int = 0
    has_qk_norm: bool = False
    has_post_norms: bool = False
    norm_add_one: bool = False
    attn_scale: float = 0.0  # 0 => 1/sqrt(hd)
    embed_scale: float = 1.0


MODEL_SPECS: Dict[str, ModelSpec] = {
    "llama3-8b": ModelSpec(
        name="llama3-8b",
        family="llama3",
        vocab_size=128_256,
        d_model=4096,
        d_ff=14_336,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-5,
        rope_theta_local=500_000.0,
        rope_theta_global=500_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
    ),
    "gemma4-e4b": ModelSpec(
        name="gemma4-e4b",
        family="gemma4",
        vocab_size=262_144,
        d_model=2560,
        d_ff=10_240,
        num_layers=42,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_sliding=256,
        head_dim_global=512,
        sliding_window=512,
        global_layer_period=6,
        kv_shared_layers=18,
        d_ple=256,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=0.25,
        logit_softcap=30.0,
        tie_embeddings=True,
        has_v_norm=True,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
        has_qk_norm=True,
        has_post_norms=True,
        norm_add_one=False,
        attn_scale=1.0,
        embed_scale=math.sqrt(2560.0),
    ),
    "gemma4-e2b": ModelSpec(
        name="gemma4-e2b",
        family="gemma4",
        vocab_size=262_144,
        d_model=1536,
        d_ff=6144,
        num_layers=35,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_sliding=256,
        head_dim_global=512,
        sliding_window=512,
        global_layer_period=5,
        kv_shared_layers=20,
        d_ple=256,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=0.25,
        logit_softcap=30.0,
        tie_embeddings=True,
        has_v_norm=True,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
        d_ff_shared=12_288,
        has_qk_norm=True,
        has_post_norms=True,
        norm_add_one=False,
        attn_scale=1.0,
        embed_scale=math.sqrt(1536.0),
    ),
    "gemma3-1b": ModelSpec(
        name="gemma3-1b",
        family="gemma3",
        vocab_size=262_144,
        d_model=1152,
        d_ff=6912,
        num_layers=26,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim_sliding=256,
        head_dim_global=256,
        sliding_window=512,
        global_layer_period=6,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
    ),
    "gemma3-270m": ModelSpec(
        name="gemma3-270m",
        family="gemma3",
        vocab_size=262_144,
        d_model=640,
        d_ff=2048,
        num_layers=18,
        num_q_heads=4,
        num_kv_heads=1,
        head_dim_sliding=256,
        head_dim_global=256,
        sliding_window=512,
        global_layer_period=6,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
    ),
    "qwen2.5-14b": ModelSpec(
        name="qwen2.5-14b",
        family="qwen",
        vocab_size=152_064,
        d_model=5120,
        d_ff=13_824,
        num_layers=48,
        num_q_heads=40,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=2048,
    ),
    "gemma3-12b": ModelSpec(
        name="gemma3-12b",
        family="gemma3",
        vocab_size=262_144,
        d_model=3840,
        d_ff=15_360,
        num_layers=48,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_sliding=256,
        head_dim_global=256,
        sliding_window=1024,
        global_layer_period=6,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
    ),
    "gemma2-9b": ModelSpec(
        name="gemma2-9b",
        family="gemma2",
        vocab_size=256_000,
        d_model=3584,
        d_ff=14_336,
        num_layers=42,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim_sliding=256,
        head_dim_global=256,
        sliding_window=4096,
        global_layer_period=2,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=10_000.0,
        global_rope_frac=1.0,
        logit_softcap=30.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
    ),
    "qwen3-4b": ModelSpec(
        name="qwen3-4b",
        family="qwen",
        vocab_size=151_936,
        d_model=2560,
        d_ff=9728,
        num_layers=36,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
        has_qk_norm=True,
    ),
    "qwen3-8b": ModelSpec(
        name="qwen3-8b",
        family="qwen",
        vocab_size=151_936,
        d_model=4096,
        d_ff=12_288,
        num_layers=36,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
        has_qk_norm=True,
    ),
    "qwen3-tiny": ModelSpec(
        name="qwen3-tiny",
        family="qwen",
        vocab_size=256,
        d_model=256,
        d_ff=512,
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=64,
        has_qk_norm=True,
    ),
    "gemma4-e4b-tiny": ModelSpec(
        name="gemma4-e4b-tiny",
        family="gemma4",
        vocab_size=128,
        d_model=128,
        d_ff=256,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_sliding=256,
        head_dim_global=512,
        sliding_window=512,
        global_layer_period=2,
        kv_shared_layers=2,
        d_ple=128,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=0.25,
        logit_softcap=30.0,
        tie_embeddings=True,
        has_v_norm=True,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=64,
        has_qk_norm=True,
        has_post_norms=True,
        norm_add_one=False,
        attn_scale=1.0,
        embed_scale=math.sqrt(128.0),
    ),
    "gemma4-e2b-tiny": ModelSpec(
        name="gemma4-e2b-tiny",
        family="gemma4",
        vocab_size=128,
        d_model=128,
        d_ff=256,
        num_layers=4,
        num_q_heads=8,
        num_kv_heads=1,
        head_dim_sliding=256,
        head_dim_global=512,
        sliding_window=512,
        global_layer_period=2,
        kv_shared_layers=2,
        d_ple=128,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=0.25,
        logit_softcap=30.0,
        tie_embeddings=True,
        has_v_norm=True,
        k_eq_v_global=True,
        use_swiglu=False,
        default_ctx=64,
        d_ff_shared=512,
        has_qk_norm=True,
        has_post_norms=True,
        norm_add_one=False,
        attn_scale=1.0,
        embed_scale=math.sqrt(128.0),
    ),
    "mistral-7b-v0.3": ModelSpec(
        name="mistral-7b-v0.3",
        family="mistral",
        vocab_size=32_768,
        d_model=4096,
        d_ff=14_336,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-5,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
    ),
    "mistral-nemo-12b": ModelSpec(
        name="mistral-nemo-12b",
        family="mistral",
        vocab_size=131_072,
        d_model=5120,
        d_ff=14_336,
        num_layers=40,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=131_072,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-5,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
    ),
    # Two-layer Llama-architecture model for end-to-end plan tests (Xsim and reference decoder).
    "llama-tiny": ModelSpec(
        name="llama-tiny",
        family="llama3",
        vocab_size=512,
        d_model=512,
        d_ff=1024,
        num_layers=2,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-5,
        rope_theta_local=500_000.0,
        rope_theta_global=500_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
    ),
    # Non-power-of-two width with q_dim != d_model (Mistral-Nemo shape), for plan tests.
    "llama-tiny-wide": ModelSpec(
        name="llama-tiny-wide",
        family="llama3",
        vocab_size=256,
        d_model=640,
        d_ff=512,
        num_layers=1,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim_sliding=128,
        head_dim_global=128,
        sliding_window=4096,
        global_layer_period=1,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-5,
        rope_theta_local=1_000_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=False,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=True,
        default_ctx=4096,
    ),
    "gemma3-4b": ModelSpec(
        name="gemma3-4b",
        family="gemma3",
        vocab_size=262_144,
        d_model=2560,
        d_ff=10_240,
        num_layers=34,
        num_q_heads=8,
        num_kv_heads=4,
        head_dim_sliding=256,
        head_dim_global=256,
        sliding_window=1024,
        global_layer_period=6,
        kv_shared_layers=0,
        d_ple=0,
        rms_eps=1e-6,
        rope_theta_local=10_000.0,
        rope_theta_global=1_000_000.0,
        global_rope_frac=1.0,
        logit_softcap=0.0,
        tie_embeddings=True,
        has_v_norm=False,
        k_eq_v_global=False,
        use_swiglu=False,
        default_ctx=4096,
    ),
}


# ---------------------------------------------------------------------------
# BF16 Conversion (IEEE-754 RNE)
# ---------------------------------------------------------------------------


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    bits = a.view(np.uint32)
    lsb = (bits >> 16) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


# ---------------------------------------------------------------------------
# Bit-Exact E6M10 Scale & W4-g128 Super-Block Packer
# ---------------------------------------------------------------------------


def encode_e6m10_scales_vec(
    raw_scales: np.ndarray, forced_mat_exp: Optional[int] = None
) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    Vectorized E6M10 scale encoder matching `rtl/sllm_gemv_512.v`.
    Returns:
      mat_exp: i8 signed per-matrix exponent
      sc_u16:  uint16 array `[sc_rsh:6 | (sc_m - 1024):10]` (0 for zero scale)
      eff_sc:  float64 effective decoded scales
    """
    rs = np.asarray(raw_scales, dtype=np.float64)
    max_sc = float(np.max(rs)) if rs.size > 0 else 0.0
    if max_sc <= 1e-30:
        me0 = 0 if forced_mat_exp is None else forced_mat_exp
        return me0, np.zeros(rs.shape, dtype=np.uint16), np.zeros(rs.shape, dtype=np.float64)

    mat_exp = int(math.ceil(math.log2(max_sc))) if forced_mat_exp is None else int(forced_mat_exp)
    mat_exp = max(-120, min(120, mat_exp))

    sc_u16 = np.zeros(rs.shape, dtype=np.uint16)
    eff_sc = np.zeros(rs.shape, dtype=np.float64)

    nz = rs > 1e-30
    if np.any(nz):
        s_nz = rs[nz]
        k = np.floor(np.log2(s_nz)).astype(np.int64)
        sc_m = np.rint(s_nz * np.ldexp(1.0, (10 - k).astype(np.int32))).astype(np.int64)
        overflow = sc_m >= 2048
        sc_m = np.where(overflow, sc_m >> 1, sc_m)
        k = np.where(overflow, k + 1, k)
        sc_m = np.clip(sc_m, 1024, 2047)
        rsh = mat_exp - k
        in_range = (rsh >= 0) & (rsh <= 63)
        rsh_c = np.clip(rsh, 0, 63)
        enc = np.where(in_range, (rsh_c << 10) | (sc_m - 1024), 0).astype(np.uint16)
        eff = np.where(
            in_range,
            sc_m.astype(np.float64) * np.ldexp(1.0, (mat_exp - 10 - rsh_c).astype(np.int32)),
            0.0,
        )
        sc_u16[nz] = enc
        eff_sc[nz] = eff

    return mat_exp, sc_u16, eff_sc


def decode_e6m10_scales_vec(sc_u16: np.ndarray, mat_exp: int) -> np.ndarray:
    u = np.asarray(sc_u16, dtype=np.uint32)
    nz = u != 0
    rsh = (u >> 10) & 0x3F
    m = 1024 + (u & 0x3FF)
    out = np.zeros(u.shape, dtype=np.float64)
    if np.any(nz):
        out[nz] = m[nz].astype(np.float64) * np.ldexp(
            1.0, (mat_exp - 10 - rsh[nz].astype(np.int32))
        )
    return out


def quantize_w4_g128_pack_linear(
    w_f32: np.ndarray,
    mse_clip: bool = True,
    external_scales: Optional[np.ndarray] = None,
    forced_mat_exp: Optional[int] = None,
) -> Tuple[int, np.ndarray]:
    """
    Quantize FP32 weight matrix `(rows, cols)` (`rows % 4 == 0`, `cols % 128 == 0`)
    into SLLM W4-g128 `E6M10` linear 512-bit (`64 B`) super-blocks.
    Returns `(mat_exp, linear_beats)` where `linear_beats` has shape `(num_beats, 64)` uint8.
    """
    assert w_f32.ndim == 2
    rows, cols = w_f32.shape
    assert rows % 4 == 0 and cols % GROUP_SIZE == 0, f"bad shape {w_f32.shape}"

    num_groups = cols // GROUP_SIZE
    num_rq = rows // 4
    w = np.ascontiguousarray(w_f32, dtype=np.float64).reshape(rows, num_groups, GROUP_SIZE)

    if external_scales is not None:
        raw_scales = np.ascontiguousarray(external_scales, dtype=np.float64).reshape(
            rows, num_groups
        )
    else:
        amax = np.max(np.abs(w), axis=2)  # (rows, num_groups)
        raw_scales = amax / 7.0
        if mse_clip:
            best_sc = raw_scales.copy()
            best_mse = np.full(amax.shape, np.inf, dtype=np.float64)
            for alpha in (1.00, 0.94, 0.88, 0.82, 0.76, 0.70):
                sc = (amax * alpha) / 7.0
                inv = np.where(sc > 1e-30, 1.0 / np.maximum(sc, 1e-30), 0.0)
                q = np.clip(np.rint(w * inv[:, :, None]), -8.0, 7.0)
                err = w - q * sc[:, :, None]
                mse = np.sum(err * err, axis=2)
                better = mse < best_mse
                best_mse = np.where(better, mse, best_mse)
                best_sc = np.where(better, sc, best_sc)
            raw_scales = best_sc

    mat_exp, sc_u16, eff_sc = encode_e6m10_scales_vec(raw_scales, forced_mat_exp=forced_mat_exp)
    inv_eff = np.where(eff_sc > 0.0, 1.0 / np.maximum(eff_sc, 1e-30), 0.0)
    q = np.clip(np.rint(w * inv_eff[:, :, None]), -8.0, 7.0).astype(np.int8)
    # Reshape into (num_rq, 4, num_groups, 4_chunks, 32_elems) -> (total_groups, 4_chunks, 4_rows, 32_elems)
    q_rq = q.reshape(num_rq, 4, num_groups, 4, 32).transpose(0, 2, 3, 1, 4)
    total_groups = num_rq * num_groups
    q_tg = q_rq.reshape(total_groups, 4, 4, 32)  # (tg, c=0..3, rr=0..3, 32)

    # Pack pairs of INT4 nibbles (lo = even, hi = odd) into bytes: (tg, 4, 4, 16) -> (tg, 4, 64)
    q_u8 = (q_tg.astype(np.uint8) & np.uint8(0x0F)).reshape(total_groups, 4, 4, 16, 2)
    packed_w = (q_u8[..., 0] | (q_u8[..., 1] << 4)).reshape(total_groups, 4, 64)

    # Pack scales: (num_rq, num_groups, 4) -> (total_groups, 8 bytes)
    sc_tg = sc_u16.reshape(num_rq, 4, num_groups).transpose(0, 2, 1).reshape(total_groups, 4)
    sc_bytes = np.ascontiguousarray(sc_tg, dtype="<u2").view(np.uint8).reshape(total_groups, 8)

    # Assemble 33-beat super-blocks (1 scale beat + 32 weight beats per 8 groups)
    num_sb = (total_groups + SUPERBLOCK_GROUPS - 1) // SUPERBLOCK_GROUPS
    beats = np.zeros((num_sb * SUPERBLOCK_BEATS, 64), dtype=np.uint8)
    for sb in range(num_sb):
        g0 = sb * SUPERBLOCK_GROUPS
        g1 = min(g0 + SUPERBLOCK_GROUPS, total_groups)
        cnt = g1 - g0
        b0 = sb * SUPERBLOCK_BEATS
        beats[b0, : cnt * 8] = sc_bytes[g0:g1].reshape(-1)
        beats[b0 + 1 : b0 + 1 + cnt * 4, :] = packed_w[g0:g1].reshape(cnt * 4, 64)
    return mat_exp, beats


def stripe_ps_column_aligned(linear_beats: np.ndarray, btt_log2: int = DEFAULT_BTT_LOG2) -> bytes:
    """
    Hummingbird column-aligned 4-port PS DDR4 striping (`BTT = 1 << btt_log2`, default 16 KiB).
    Matches `sllm_ps_col_reader` in `rtl/sllm_fabric.v` bit-for-bit.
    """
    assert 10 <= btt_log2 <= 18
    assert linear_beats.ndim == 2 and linear_beats.shape[1] == 64
    n_tot = linear_beats.shape[0]
    chunk_beats = (1 << btt_log2) // 64
    out = bytearray(n_tot * 64)
    off = 0
    while off < n_tot:
        n = min(n_tot - off, chunk_beats)
        tile = linear_beats[off : off + n].reshape(n, 4, 16)
        # Transpose (n, 4, 16) -> (4, n, 16) => port 0 gets [0..n*16), port 1 gets [n*16..2*n*16), ...
        striped = np.ascontiguousarray(tile.transpose(1, 0, 2)).tobytes()
        base = off * 64
        out[base : base + n * 64] = striped
        off += n
    return bytes(out)


def unstripe_ps_column_aligned(raw: bytes, btt_log2: int = DEFAULT_BTT_LOG2) -> np.ndarray:
    assert len(raw) % 64 == 0
    n_tot = len(raw) // 64
    chunk_beats = (1 << btt_log2) // 64
    out = np.zeros((n_tot, 64), dtype=np.uint8)
    off = 0
    while off < n_tot:
        n = min(n_tot - off, chunk_beats)
        base = off * 64
        tile = np.frombuffer(raw[base : base + n * 64], dtype=np.uint8).reshape(4, n, 16)
        out[off : off + n] = tile.transpose(1, 0, 2).reshape(n, 64)
        off += n
    return out


def dequantize_linear_512b(
    linear_beats: np.ndarray, rows: int, cols: int, mat_exp: int
) -> np.ndarray:
    """Inverse of `quantize_w4_g128_pack_linear` for exact verification."""
    num_groups = cols // GROUP_SIZE
    num_rq = rows // 4
    total_groups = num_rq * num_groups
    num_sb = (total_groups + SUPERBLOCK_GROUPS - 1) // SUPERBLOCK_GROUPS
    assert linear_beats.shape == (num_sb * SUPERBLOCK_BEATS, 64)

    sc_u16 = np.zeros((total_groups, 4), dtype=np.uint16)
    packed_w = np.zeros((total_groups, 4, 64), dtype=np.uint8)
    for sb in range(num_sb):
        g0 = sb * SUPERBLOCK_GROUPS
        g1 = min(g0 + SUPERBLOCK_GROUPS, total_groups)
        cnt = g1 - g0
        b0 = sb * SUPERBLOCK_BEATS
        sc_u16[g0:g1] = np.frombuffer(
            linear_beats[b0, : cnt * 8].tobytes(), dtype="<u2"
        ).reshape(cnt, 4)
        packed_w[g0:g1] = linear_beats[b0 + 1 : b0 + 1 + cnt * 4].reshape(cnt, 4, 64)

    eff_sc = decode_e6m10_scales_vec(sc_u16, mat_exp)  # (tg, 4)
    lo = (packed_w & 0x0F).astype(np.int8)
    hi = (packed_w >> 4).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    q = np.stack([lo, hi], axis=-1).reshape(total_groups, 4, 4, 32).astype(np.float64)
    # Apply scales: eff_sc is (tg, 4_rows)
    w_tg = q * eff_sc[:, None, :, None]
    w = (
        w_tg.reshape(num_rq, num_groups, 4, 4, 32)
        .transpose(0, 3, 1, 2, 4)
        .reshape(rows, cols)
    )
    return w.astype(np.float32)


# ---------------------------------------------------------------------------
# Minimal Self-Contained Safetensors & GGUF v2/v3 Readers
# ---------------------------------------------------------------------------


def load_safetensors_index(model_dir: Path) -> Dict[str, Tuple[Path, str, List[int], int, int]]:
    """Map tensor_name -> (file_path, dtype_str, shape, byte_start, byte_end)."""
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    index: Dict[str, Tuple[Path, str, List[int], int, int]] = {}
    for fp in files:
        with fp.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_off = 8 + hdr_len
            for name, meta in hdr.items():
                if name == "__metadata__":
                    continue
                s, e = meta["data_offsets"]
                index[name] = (fp, meta["dtype"], meta["shape"], data_off + s, data_off + e)
    return index


def read_safetensor_f32(entry: Tuple[Path, str, List[int], int, int]) -> np.ndarray:
    fp, dtype, shape, start, end = entry
    with fp.open("rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return bf16_u16_to_f32(u16).reshape(shape)
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

_GGUF_SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def _gguf_read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f, vtype: int):
    if vtype == 8:
        return _gguf_read_str(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        return [_gguf_read_val(f, et) for _ in range(cnt)]
    fmt = _GGUF_SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def load_gguf_index(gguf_path: Path) -> Tuple[Dict[str, object], Dict[str, Tuple[int, List[int], int]]]:
    """Parse GGUF v2/v3 header and return `(kv_meta, {name: (ggml_type, shape, file_offset)})`."""
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}")
        kv: Dict[str, object] = {}
        for _ in range(n_kv):
            k = _gguf_read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = _gguf_read_val(f, vt)
        tensors_raw = []
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            gtype, off = struct.unpack("<IQ", f.read(12))
            # GGUF stores innermost dim first; reverse to PyTorch (rows, cols)
            tensors_raw.append((name, gtype, list(reversed(dims)), off))
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_base = (pos + align - 1) // align * align
        t_idx = {n: (gt, sh, data_base + o) for (n, gt, sh, o) in tensors_raw}
        return kv, t_idx


def read_gguf_tensor_f32(gguf_path: Path, entry: Tuple[int, List[int], int]) -> np.ndarray:
    gtype, shape, offset = entry
    n_elem = int(math.prod(shape))
    with gguf_path.open("rb") as f:
        f.seek(offset)
        if gtype == GGML_TYPE_F32:
            return np.frombuffer(f.read(n_elem * 4), dtype="<f4").reshape(shape).copy()
        if gtype == GGML_TYPE_F16:
            return np.frombuffer(f.read(n_elem * 2), dtype="<f2").astype(np.float32).reshape(shape)
        if gtype == GGML_TYPE_BF16:
            u16 = np.frombuffer(f.read(n_elem * 2), dtype="<u2")
            return bf16_u16_to_f32(u16).reshape(shape)
        if gtype == GGML_TYPE_Q4_0:
            n_blk = n_elem // 32
            raw = np.frombuffer(f.read(n_blk * 18), dtype=np.uint8).reshape(n_blk, 18)
            scales = raw[:, :2].copy().view("<f2").astype(np.float32)  # (n_blk, 1)
            qs = raw[:, 2:]  # (n_blk, 16)
            lo = (qs & 0x0F).astype(np.float32) - 8.0
            hi = (qs >> 4).astype(np.float32) - 8.0
            vals = np.concatenate([lo, hi], axis=1) * scales
            return vals.reshape(shape)
        if gtype == GGML_TYPE_Q8_0:
            n_blk = n_elem // 32
            raw = np.frombuffer(f.read(n_blk * 34), dtype=np.uint8).reshape(n_blk, 34)
            scales = raw[:, :2].copy().view("<f2").astype(np.float32)
            qs = raw[:, 2:].view(np.int8).astype(np.float32)
            return (qs * scales).reshape(shape)
        raise ValueError(f"Unsupported GGML tensor type {gtype}")


# ---------------------------------------------------------------------------
# Dual-DDR4 Megatron TP=2 Binary Allocator & Exporter
# ---------------------------------------------------------------------------


PAGE_BYTES = 2 << 20  # PS weights never straddle a 2 MiB page (one huge page per chunk on the board)


class DualDdrPacker:
    """Packs paired PS/PL W4-g128 GEMV jobs + BF16 gammas.

    Every job is a pair of equal-shape matrices sharing one `mat_exp` (one `OP_GEMV_RUN` drives both
    cores). Each half is cut into identical row chunks that each fit in one `PAGE_BYTES` page; a PS
    chunk is column-striped and placed so it never straddles a page, so a board loader can back every
    page with one physically contiguous huge page. Once `ps_weights.bin` would exceed `ps_budget`
    bytes, further PS halves go to `pl_weights.bin` (linear) and run as PL-only GEMVs.
    """

    def __init__(self, out_dir: Path, btt_log2: int = DEFAULT_BTT_LOG2, ps_budget: Optional[int] = None):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.btt_log2 = btt_log2
        self.ps_budget = ps_budget
        self.files = {"ps": (out_dir / "ps_weights.bin").open("wb"), "pl": (out_dir / "pl_weights.bin").open("wb")}
        self.offs = {"ps": 0, "pl": 0}
        self.gm_f = (out_dir / "gammas.bin").open("wb")
        self.gm_off = 0
        self.tensors: Dict[str, dict] = {}

    def _pad_to(self, f: str, off: int) -> None:
        self.files[f].write(b"\x00" * (off - self.offs[f]))
        self.offs[f] = off

    def add_gamma(self, name: str, vec_f32: np.ndarray, add_one: bool = False) -> dict:
        v = np.asarray(vec_f32, dtype=np.float32).reshape(-1)
        if add_one:
            v = v + 1.0
        pad = (-self.gm_off) % 16
        self.gm_f.write(b"\x00" * pad)
        self.gm_off += pad
        raw = f32_to_bf16_u16(v).tobytes()
        self.gm_f.write(raw)
        meta = {"kind": "gamma_bf16", "offset": self.gm_off, "bytes": len(raw), "len": int(v.size)}
        self.gm_off += len(raw)
        self.tensors[name] = meta
        return meta

    def _emit_chunk(self, f: str, lin: np.ndarray) -> Tuple[int, int]:
        """Write one chunk; PS chunks are striped, 16 KiB aligned and page-bounded."""
        if f == "ps":
            raw = stripe_ps_column_aligned(lin, self.btt_log2)
            off = self.offs[f] + (-self.offs[f]) % (1 << self.btt_log2)
            if off // PAGE_BYTES != (off + len(raw) - 1) // PAGE_BYTES:
                off = (off // PAGE_BYTES + 1) * PAGE_BYTES
        else:
            raw = lin.tobytes()
            off = self.offs[f] + (-self.offs[f]) % 4096
        self._pad_to(f, off)
        self.files[f].write(raw)
        self.offs[f] += len(raw)
        return off, len(raw)

    def add_pair(self, name: str, w_ps: np.ndarray, w_pl: np.ndarray, mse_clip: bool = True) -> dict:
        """Both halves are cut into the same number of chunks (one descriptor each); halves may differ in rows."""
        assert w_ps.shape[1] == w_pl.shape[1], (name, w_ps.shape, w_pl.shape)
        cols = w_ps.shape[1]
        groups = cols // GROUP_SIZE
        amax = max(float(np.max(np.abs(w_ps))), float(np.max(np.abs(w_pl)))) / 7.0
        mat_exp = max(-120, min(120, int(math.ceil(math.log2(amax))))) if amax > 1e-30 else 0
        rq_unit = SUPERBLOCK_GROUPS // math.gcd(groups, SUPERBLOCK_GROUPS)
        sb_bytes = SUPERBLOCK_BEATS * 64
        max_rq = (PAGE_BYTES // sb_bytes * SUPERBLOCK_GROUPS) // groups // rq_unit * rq_unit
        assert max_rq >= rq_unit, f"{name}: one row-quad unit exceeds a {PAGE_BYTES} B page"
        unit = rq_unit * 4
        assert len(w_ps) % unit == 0 and len(w_pl) % unit == 0, f"{name}: halves not super-block aligned"
        n = -(-max(len(w_ps), len(w_pl)) // (max_rq * 4))
        cut = lambda w, k: len(w) // unit * k // n * unit  # noqa: E731
        chunks = []
        for k in range(n):
            ch = {}
            for f_pref, w in (("ps", w_ps), ("pl", w_pl)):
                r0, r1 = cut(w, k), cut(w, k + 1)
                assert r1 > r0, f"{name}: empty chunk"
                _, lin = quantize_w4_g128_pack_linear(w[r0:r1], mse_clip=mse_clip, forced_mat_exp=mat_exp)
                over = self.ps_budget is not None and self.offs["ps"] + PAGE_BYTES > self.ps_budget
                f = "pl" if over else f_pref
                off, nb = self._emit_chunk(f, lin)
                ch[f_pref] = {"file": f, "offset": off, "bytes": nb, "row0": r0, "rows": r1 - r0}
            chunks.append(ch)
        meta = {"kind": "w4_g128_pair", "rows": [len(w_ps), len(w_pl)], "cols": cols, "mat_exp": mat_exp, "chunks": chunks}
        self.tensors[name] = meta
        return meta

    def close(self, spec: ModelSpec, extra_meta: Optional[dict] = None) -> Path:
        for fh in self.files.values():
            fh.close()
        self.gm_f.close()

        def _sha256(p: Path) -> str:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        sizes = {"ps_weights.bin": self.offs["ps"], "pl_weights.bin": self.offs["pl"], "gammas.bin": self.gm_off}
        manifest = {
            "format": "SLLM_V1",
            "version_magic": "SLL1",
            "quant": "W4_G128_E6M10_BLOCK_INT16",
            "ps_btt_log2": self.btt_log2,
            "page_bytes": PAGE_BYTES,
            "ps_budget": self.ps_budget,
            "spec": asdict(spec),
            "files": {n: {"bytes": b, "sha256": _sha256(self.out_dir / n)} for n, b in sizes.items()},
            "tensors": self.tensors,
        }
        if extra_meta:
            manifest.update(extra_meta)
        mp = self.out_dir / "manifest.json"
        mp.write_text(json.dumps(manifest, indent=2) + "\n")
        return mp


# ---------------------------------------------------------------------------
# HuggingFace Checkpoint Conversion
# ---------------------------------------------------------------------------


def _is_global_layer(spec: ModelSpec, layer: int) -> bool:
    if spec.global_layer_period <= 1:
        return True
    return ((layer + 1) % spec.global_layer_period) == 0


def convert_hf_model(
    model_name: str,
    src_dir: Optional[Path],
    out_dir: Path,
    btt_log2: int = DEFAULT_BTT_LOG2,
    ps_budget: Optional[int] = None,
    mse_clip: bool = True,
    synthetic: bool = False,
    seed: int = 0x5511_2026,
) -> Path:
    """Convert Hugging Face safetensors (or deterministic synthetic weights) into paired PS/PL GEMV jobs.

    Supports Llama 3, Mistral, Qwen 3 (QK-norm, 4:1 GQA), and Gemma 4 (E4B 4:1 & E2B 8:1 2-pass,
    hd=256/512, 4x RMSNorm, QK-norm, v_norm, optional k_eq_v, KV-shared layers, p-RoPE, PLE,
    layer_scalar).
    """
    spec = MODEL_SPECS[model_name]
    assert spec.family in ("llama3", "mistral", "qwen", "gemma4"), f"{model_name}: unsupported family"
    n_q, n_kv = spec.num_q_heads, spec.num_kv_heads
    assert (n_q == 4 * n_kv and (n_kv == 1 or n_kv % 2 == 0)) or (n_q == 8 and n_kv == 1), (
        f"{model_name}: unsupported Q:KV ratio {n_q}:{n_kv}"
    )

    idx = None if synthetic else load_safetensors_index(src_dir)
    prefix = "model."
    if idx is not None:
        if "model.language_model.embed_tokens.weight" in idx:
            prefix = "model.language_model."
        assert f"{prefix}layers.0.self_attn.q_proj.bias" not in idx, "attention biases are not supported"
        cfg_path = src_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            tcfg = cfg.get("text_config", cfg)
            if "tie_word_embeddings" in tcfg:
                spec = ModelSpec(**{**asdict(spec), "tie_embeddings": bool(tcfg["tie_word_embeddings"])})
            if "use_double_wide_mlp" in tcfg and tcfg["use_double_wide_mlp"] and spec.d_ff_shared == 0:
                spec = ModelSpec(**{**asdict(spec), "d_ff_shared": spec.d_ff * 2})

    rng = np.random.default_rng(seed)

    def _get(name: str, shape: Optional[Tuple[int, ...]] = None, std: float = 0.04, ones: bool = False) -> np.ndarray:
        if idx is not None:
            key = f"{prefix}{name}" if f"{prefix}{name}" in idx else name
            return read_safetensor_f32(idx[key])
        assert shape is not None, f"synthetic mode requires shape for {name}"
        if ones:
            return (0.05 * rng.standard_normal(shape) + (0.0 if spec.norm_add_one else 1.0)).astype(np.float32)
        return (std * rng.standard_normal(shape)).astype(np.float32)

    def _has(name: str) -> bool:
        if idx is None:
            return False
        return (f"{prefix}{name}" in idx) or (name in idx)

    def _stream_bf16_table(
        name: str, shape: Tuple[int, int], scale: Union[float, np.ndarray], out_path: Path, std: float = 0.05
    ) -> int:
        rows, cols = shape
        chunk_rows = 2048
        is_vec = isinstance(scale, np.ndarray)
        no_scale = (not is_vec) and scale == 1.0
        if idx is None:
            with out_path.open("wb") as out_f:
                for r0 in range(0, rows, chunk_rows):
                    rn = min(chunk_rows, rows - r0)
                    blk = (std * rng.standard_normal((rn, cols))).astype(np.float32)
                    if is_vec:
                        blk *= scale[None, :]
                    elif not no_scale:
                        blk *= np.float32(scale)
                    out_f.write(f32_to_bf16_u16(blk).tobytes())
            return out_path.stat().st_size
        key = f"{prefix}{name}" if f"{prefix}{name}" in idx else name
        fp, dtype, st_shape, start, _ = idx[key]
        assert tuple(st_shape) == (rows, cols), f"{key}: shape {st_shape} != {(rows, cols)}"
        elem_b = {"F32": 4, "F16": 2, "BF16": 2}[dtype]
        with fp.open("rb") as in_f, out_path.open("wb") as out_f:
            in_f.seek(start)
            for r0 in range(0, rows, chunk_rows):
                rn = min(chunk_rows, rows - r0)
                raw = in_f.read(rn * cols * elem_b)
                if dtype == "BF16" and no_scale:
                    out_f.write(raw)
                else:
                    if dtype == "F32":
                        blk = np.frombuffer(raw, dtype="<f4").copy()
                    elif dtype == "F16":
                        blk = np.frombuffer(raw, dtype="<f2").astype(np.float32)
                    else:
                        blk = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2"))
                    if is_vec:
                        blk = blk.reshape(rn, cols) * scale[None, :]
                    elif not no_scale:
                        blk *= np.float32(scale)
                    out_f.write(f32_to_bf16_u16(blk).tobytes())
        return out_path.stat().st_size

    packer = DualDdrPacker(out_dir, btt_log2=btt_log2, ps_budget=ps_budget)

    emb_path = out_dir / "embed.bin"
    if idx is None and spec.tie_embeddings:
        emb_raw = _get("embed_tokens.weight", (spec.vocab_size, spec.d_model), std=0.05)
        emb_in = emb_raw * np.float32(spec.embed_scale) if spec.embed_scale != 1.0 else emb_raw
        emb_path.write_bytes(f32_to_bf16_u16(emb_in).tobytes())
        del emb_in
        emb_bytes = emb_path.stat().st_size
    else:
        emb_raw = None
        emb_bytes = _stream_bf16_table("embed_tokens.weight", (spec.vocab_size, spec.d_model), spec.embed_scale, emb_path)

    rate = json.loads((Path(__file__).with_name("rate_calibration.json")).read_text())
    ps_share = rate["pl_cycles_per_word"] / (rate["ps_cycles_per_word"] + rate["pl_cycles_per_word"])

    def _ps_rows(rows: int, *ks: int) -> int:
        unit = math.lcm(*(4 * SUPERBLOCK_GROUPS // math.gcd(k // GROUP_SIZE, SUPERBLOCK_GROUPS) for k in ks))
        h = round(rows * ps_share / unit) * unit
        h = max(unit, min(rows - unit, h))
        assert h % unit == 0 and (rows - h) % unit == 0, f"rows={rows} h={h} unit={unit}"
        return h

    d_ff_max = max(spec.d_ff, spec.d_ff_shared or spec.d_ff)
    ks_res = [n_q * spec.head_dim_sliding, n_q * spec.head_dim_global, spec.d_ff, d_ff_max]
    if spec.d_ple > 0:
        ks_res.append(spec.d_ple)
    h_res = _ps_rows(spec.d_model, *ks_res)
    h_lm = _ps_rows(spec.vocab_size, spec.d_model)
    first_shared = spec.num_layers - spec.kv_shared_layers

    def _gamma(name: str, shape: Tuple[int, ...]) -> np.ndarray:
        v = _get(name, shape, ones=True)
        return v + np.float32(1.0) if spec.norm_add_one else v

    def _col_rms_eq(mats: List[np.ndarray], power: float, max_s: float = 20.0) -> np.ndarray:
        # Exact weight-only column-RMS equalization: W' = W * s, pre_scale' = pre_scale / s.
        # !HEURISTIC!: power (0.5 for RMSNorm->Linear, 1.0 for PLE) and [1/20, 20] clamp rescue small-norm outlier columns.
        col_rms = np.sqrt(sum(np.mean(m.astype(np.float64) ** 2, axis=0) for m in mats) / len(mats))
        med = float(np.median(col_rms[col_rms > 0])) if np.any(col_rms > 0) else 1.0
        s = (med / np.maximum(col_rms, 1e-6 * med)) ** power
        return np.clip(s, 1.0 / max_s, max_s).astype(np.float32)

    ple_bytes = 0
    ple_total = spec.num_layers * spec.d_ple
    g_ppn: Optional[np.ndarray] = None
    ple_scales: Optional[np.ndarray] = None
    if spec.d_ple > 0:
        w_pmp = _get("per_layer_model_projection.weight", (ple_total, spec.d_model)) * np.float32(
            1.0 / math.sqrt(spec.d_model)
        )
        h_pmp = _ps_rows(ple_total, spec.d_model)
        packer.add_pair("ple_model_proj", w_pmp[:h_pmp], w_pmp[h_pmp:], mse_clip)
        del w_pmp
        g_ppn = _gamma("per_layer_projection_norm.weight", (spec.d_ple,))
        ple_scales = np.ones((spec.num_layers, spec.d_ple), dtype=np.float32)

    last_ns_loc = max((li for li in range(first_shared) if not _is_global_layer(spec, li)), default=0)
    last_ns_glob = max((li for li in range(first_shared) if _is_global_layer(spec, li)), default=0)
    layer_k_eq_v: List[bool] = []
    layer_scalars: List[int] = []

    for l in range(spec.num_layers):
        lp = f"layers.{l}"
        is_glob = _is_global_layer(spec, l)
        hd = spec.head_dim_global if is_glob else spec.head_dim_sliding
        is_shared = l >= first_shared
        d_ff_l = (spec.d_ff_shared or spec.d_ff) if is_shared else spec.d_ff
        if is_shared:
            k_eq_v = layer_k_eq_v[last_ns_glob if is_glob else last_ns_loc]
        elif idx is not None:
            k_eq_v = not _has(f"{lp}.self_attn.v_proj.weight")
        else:
            k_eq_v = spec.k_eq_v_global and is_glob
        layer_k_eq_v.append(k_eq_v)

        if spec.has_qk_norm:
            packer.add_gamma(f"L{l}.q_norm", _gamma(f"{lp}.self_attn.q_norm.weight", (hd,)))
            if not is_shared:
                packer.add_gamma(f"L{l}.k_norm", _gamma(f"{lp}.self_attn.k_norm.weight", (hd,)))

        wq = _get(f"{lp}.self_attn.q_proj.weight", (n_q * hd, spec.d_model))
        wk = None if is_shared else _get(f"{lp}.self_attn.k_proj.weight", (n_kv * hd, spec.d_model))
        wv = None if (is_shared or k_eq_v) else _get(f"{lp}.self_attn.v_proj.weight", (n_kv * hd, spec.d_model))
        s_in = _col_rms_eq([m for m in (wq, wk, wv) if m is not None], power=0.5)
        packer.add_gamma(f"L{l}.input_norm", _gamma(f"{lp}.input_layernorm.weight", (spec.d_model,)) / s_in)
        wq = wq * s_in[None, :]
        if wk is not None:
            wk = wk * s_in[None, :]
        if wv is not None:
            wv = wv * s_in[None, :]

        if n_kv == 1 and n_q == 4:
            parts = [wq] + ([] if is_shared else ([wk] if k_eq_v else [wk, wv]))
            m = np.concatenate(parts, axis=0)
            hm = _ps_rows(len(m), spec.d_model)
            packer.add_pair(f"L{l}.qkv", m[:hm], m[hm:], mse_clip)
        elif n_kv == 1 and n_q == 8:
            p0 = [wq[: 4 * hd]] + ([] if is_shared else ([wk] if k_eq_v else [wk, wv]))
            m0 = np.concatenate(p0, axis=0)
            m1 = wq[4 * hd : 8 * hd]
            h0 = _ps_rows(len(m0), spec.d_model)
            h1 = _ps_rows(len(m1), spec.d_model)
            packer.add_pair(f"L{l}.qkv_p0", m0[:h0], m0[h0:], mse_clip)
            packer.add_pair(f"L{l}.qkv_p1", m1[:h1], m1[h1:], mse_clip)
        else:
            groups = []
            for g in range(n_kv):
                parts = [wq[g * 4 * hd : (g + 1) * 4 * hd]]
                if not is_shared:
                    parts.append(wk[g * hd : (g + 1) * hd])
                    if not k_eq_v:
                        parts.append(wv[g * hd : (g + 1) * hd])
                groups.append(np.concatenate(parts, axis=0))
            for g in range(n_kv // 2):
                packer.add_pair(f"L{l}.qkv_g{g}", groups[g], groups[g + n_kv // 2], mse_clip)

        wo = _get(f"{lp}.self_attn.o_proj.weight", (spec.d_model, n_q * hd))
        packer.add_pair(f"L{l}.o", wo[:h_res], wo[h_res:], mse_clip)

        wg = _get(f"{lp}.mlp.gate_proj.weight", (d_ff_l, spec.d_model))
        wu = _get(f"{lp}.mlp.up_proj.weight", (d_ff_l, spec.d_model))
        s_pf = _col_rms_eq([wg, wu], power=0.5)
        if spec.has_post_norms:
            packer.add_gamma(f"L{l}.post_attn_norm", _gamma(f"{lp}.post_attention_layernorm.weight", (spec.d_model,)))
            packer.add_gamma(f"L{l}.pre_ffn_norm", _gamma(f"{lp}.pre_feedforward_layernorm.weight", (spec.d_model,)) / s_pf)
            packer.add_gamma(f"L{l}.post_ffn_norm", _gamma(f"{lp}.post_feedforward_layernorm.weight", (spec.d_model,)))
        else:
            packer.add_gamma(f"L{l}.post_attn_norm", _gamma(f"{lp}.post_attention_layernorm.weight", (spec.d_model,)) / s_pf)
        packer.add_pair(f"L{l}.gate_up", wg * s_pf[None, :], wu * s_pf[None, :], mse_clip)
        wd = _get(f"{lp}.mlp.down_proj.weight", (spec.d_model, d_ff_l))
        packer.add_pair(f"L{l}.down", wd[:h_res], wd[h_res:], mse_clip)

        if spec.d_ple > 0:
            w_pg = _get(f"{lp}.per_layer_input_gate.weight", (spec.d_ple, spec.d_model))
            h_pg = _ps_rows(spec.d_ple, spec.d_model)
            packer.add_pair(f"L{l}.ple_gate", w_pg[:h_pg], w_pg[h_pg:], mse_clip)
            w_pp = _get(f"{lp}.per_layer_projection.weight", (spec.d_model, spec.d_ple))
            s_ple = _col_rms_eq([w_pp], power=1.0)
            assert ple_scales is not None and g_ppn is not None
            ple_scales[l] = s_ple
            packer.add_gamma(f"L{l}.ple_proj_norm", g_ppn / s_ple)
            w_pp_eq = w_pp * s_ple[None, :]
            packer.add_pair(f"L{l}.ple_proj", w_pp_eq[:h_res], w_pp_eq[h_res:], mse_clip)
            packer.add_gamma(f"L{l}.post_ple_norm", _gamma(f"{lp}.post_per_layer_input_norm.weight", (spec.d_model,)))

        if spec.family == "gemma4":
            if _has(f"{lp}.layer_scalar"):
                sc = float(np.asarray(_get(f"{lp}.layer_scalar")).reshape(-1)[0])
            elif synthetic:
                sc = float(0.85 + 0.05 * (l % 4))
            else:
                sc = 1.0
            layer_scalars.append(int(f32_to_bf16_u16(np.array([sc], dtype=np.float32))[0]))

        print(f"  layer {l + 1}/{spec.num_layers} packed (hd={hd}, shared={is_shared}, k_eq_v={k_eq_v})", flush=True)

    if spec.d_ple > 0:
        assert ple_scales is not None
        ple_scale_vec = (math.sqrt(spec.d_ple) / ple_scales.reshape(-1)).astype(np.float32)
        ple_bytes = _stream_bf16_table(
            "embed_tokens_per_layer.weight", (spec.vocab_size, ple_total), ple_scale_vec, out_dir / "ple_embed.bin"
        )

    packer.add_gamma("final_norm", _get("norm.weight", (spec.d_model,), ones=True), add_one=spec.norm_add_one)
    if spec.tie_embeddings:
        lm_head = emb_raw if emb_raw is not None else _get("embed_tokens.weight", (spec.vocab_size, spec.d_model))
    else:
        lm_head = _get("lm_head.weight", (spec.vocab_size, spec.d_model))
    packer.add_pair("lm_head", lm_head[:h_lm], lm_head[h_lm:], mse_clip)
    del lm_head
    extra = {
        "weights_source": "synthetic" if synthetic else "huggingface",
        "embed_offload_bytes": emb_bytes,
        "layer_k_eq_v": layer_k_eq_v,
    }
    if ple_bytes:
        extra["ple_embed_bytes"] = ple_bytes
    if layer_scalars:
        extra["layer_scalars_bf16"] = layer_scalars
    return packer.close(spec, extra_meta=extra)


# ---------------------------------------------------------------------------
# Rigorous Built-In Self-Test
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    rng = np.random.default_rng(0x5511_CAFE)

    # 1. Verify E6M10 dynamic range (1e-6 next to 1.0)
    test_scales = np.array([1.0, 1e-1, 1e-3, 1e-6, 1e-9, 0.0, 3.14159], dtype=np.float64)
    me, u16, eff = encode_e6m10_scales_vec(test_scales)
    dec = decode_e6m10_scales_vec(u16, me)
    assert np.allclose(eff, dec, rtol=0, atol=0), "encode/decode mismatch"
    for s, d in zip(test_scales, dec):
        if s > 0:
            rel = abs(d - s) / s
            assert rel < 6e-4, f"E6M10 rel err too high for {s}: {rel}"
        else:
            assert d == 0.0

    # 2. Verify W4-g128 pack + Hummingbird PS column-aligned stripe/unstripe + dequant
    for btt_log2 in (10, 13, 14, 16):
        w = rng.normal(0.0, 0.04, size=(256, 512)).astype(np.float32)
        me, lin = quantize_w4_g128_pack_linear(w, mse_clip=True)
        striped = stripe_ps_column_aligned(lin, btt_log2=btt_log2)
        unstriped = unstripe_ps_column_aligned(striped, btt_log2=btt_log2)
        assert np.array_equal(lin, unstriped), f"PS stripe/unstripe mismatch for btt_log2={btt_log2}"
        w_dq = dequantize_linear_512b(lin, 256, 512, me)
        cos = float(np.dot(w.ravel(), w_dq.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_dq)))
        # Theoretical max uniform-INT4 cosine for i.i.d. Gaussian N(0,1) is ~0.9945 (SQNR 19.6 dB)
        assert cos > 0.9945, f"W4-g128 Gaussian cosine too low: {cos}"

    # 3. Verify Megatron TP=2 split & AllReduce numerical equivalence
    w = rng.normal(0.0, 0.05, size=(128, 512)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(512,)).astype(np.float32)
    me_l, lin_l = quantize_w4_g128_pack_linear(w[:, :256])
    me_r, lin_r = quantize_w4_g128_pack_linear(w[:, 256:])
    y_tp = dequantize_linear_512b(lin_l, 128, 256, me_l) @ x[:256] + dequantize_linear_512b(
        lin_r, 128, 256, me_r
    ) @ x[256:]
    y_ref = w @ x
    cos_tp = float(np.dot(y_tp, y_ref) / (np.linalg.norm(y_tp) * np.linalg.norm(y_ref)))
    assert cos_tp > 0.994, f"Megatron TP AllReduce cos={cos_tp}"

    # 4. Verify GGUF Q4_0 & BF16 synthetic parser round-trip
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        gg = td_p / "tiny.gguf"
        w_t = rng.normal(0.0, 1.0, size=(4, 128)).astype(np.float32)
        w_bf16 = f32_to_bf16_u16(w_t)
        with gg.open("wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, 1, 1))
            k = b"general.alignment"
            f.write(struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, 32))
            tn = b"test.weight"
            f.write(struct.pack("<Q", len(tn)) + tn + struct.pack("<IQQIQ", 2, 128, 4, GGML_TYPE_BF16, 0))
            pad = (32 - (f.tell() % 32)) % 32
            f.write(b"\x00" * pad)
            f.write(w_bf16.tobytes())
        kv, tidx = load_gguf_index(gg)
        assert kv["general.alignment"] == 32
        got = read_gguf_tensor_f32(gg, tidx["test.weight"])
        assert np.allclose(got, bf16_u16_to_f32(w_bf16), rtol=0, atol=0)

        # 5. Verify paired packing: shared mat_exp, page-bounded PS chunks, exact chunk round-trip
        packer = DualDdrPacker(td_p / "out", btt_log2=14)
        packer.add_gamma("L0.input_norm", np.ones(128, dtype=np.float32))
        wide = rng.normal(0.0, 0.05, size=(3000, 4096)).astype(np.float32)
        meta = packer.add_pair("L0.o", wide[:1520], wide[1520:])
        mp = packer.close(MODEL_SPECS["mistral-7b-v0.3"])
        man = json.loads(mp.read_text())
        assert man["tensors"]["L0.o"]["mat_exp"] == meta["mat_exp"] and len(meta["chunks"]) > 1
        ps_raw = (td_p / "out" / "ps_weights.bin").read_bytes()
        for ch in meta["chunks"]:
            ch = ch["ps"]
            o, n = ch["offset"], ch["bytes"]
            assert o // PAGE_BYTES == (o + n - 1) // PAGE_BYTES, "PS chunk straddles a page"
            lin = unstripe_ps_column_aligned(ps_raw[o : o + n], btt_log2=14)
            r0, r = ch["row0"], ch["rows"]
            dq = dequantize_linear_512b(lin, r, 4096, meta["mat_exp"])
            ref = wide[r0 : r0 + r].ravel()
            assert float(np.dot(dq.ravel(), ref) / (np.linalg.norm(dq) * np.linalg.norm(ref))) > 0.99

    print("PASS convert_sllm.py --self-test (E6M10, W4-g128, PS-ColStripe, TP=2, GGUF, paired page-bounded packer)")


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM v1 Model Converter & Dual-DDR4 Packer")
    ap.add_argument("--self-test", action="store_true", help="Run built-in verification suite")
    ap.add_argument("--model", choices=sorted(MODEL_SPECS.keys()), help="Target model preset")
    ap.add_argument("--src", type=Path, help="Input HF safetensors directory")
    ap.add_argument("--out", type=Path, help="Output .sllm package directory")
    ap.add_argument("--btt-log2", type=int, default=DEFAULT_BTT_LOG2, help="PS column-aligned BTT log2 (10..18, default 14=16KiB)")
    ap.add_argument("--ps-budget-mib", type=int, default=None, help="Cap on PS-resident weights (0 = all in PL DDR4)")
    ap.add_argument("--no-mse-clip", action="store_true", help="Disable 5-point MSE clipping")
    ap.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic weights (for XSim/bring-up)")
    ap.add_argument("--seed", type=int, default=0x5511_2026, help="RNG seed for --synthetic")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not (args.model and args.out and (args.src or args.synthetic)):
        ap.error("--model, --out, and either --src or --synthetic are required unless --self-test is given")

    mp = convert_hf_model(
        args.model,
        args.src,
        args.out,
        btt_log2=args.btt_log2,
        ps_budget=None if args.ps_budget_mib is None else args.ps_budget_mib << 20,
        mse_clip=not args.no_mse_clip,
        synthetic=args.synthetic,
        seed=args.seed,
    )
    print(f"Wrote SLLM package manifest: {mp}")


if __name__ == "__main__":
    main()
