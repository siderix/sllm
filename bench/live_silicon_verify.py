#!/usr/bin/env python3
"""
SLLM ("SLL1") Live RFSoC 4x2 Silicon Verification, End-to-End Transformer Decode
Benchmark & Real INA220 Board Power Profiler.

Part 1 — Bit-Exact Hardware Silicon Parity (vs Rust L1 / Xsim `soc_vectors.txt`):
  - SOC_TEST2_LLAMA3_TP2_CHAIN : 9-op Megatron TP=2 block (RMSNorm eps=1e-5,
      Dual-Core Col-Parallel GEMV, SwiGLU, Dual-Core Row-Parallel GEMV, AllReduce)
  - SOC_TEST3_DUAL_B4_ARGMAX   : 4-slot batched speculative ARGMAX global merge
  - SOC_TEST4A_GQA_PS_RING     : GQA + RoPE + 2-segment wrapped KV ring + append (PS)
  - SOC_TEST4B_GQA_PL_RING     : GQA + RoPE + 2-segment wrapped KV ring + append (PL)

Part 2 — Live On-Silicon Real-Scale Transformer Decode Benchmarks (1 Shared Bitstream):
  - LLaMA-3-8B   : B=1 @ ctx=32, 512, 2048, 4096 + B=2, B=4 speculative verify
  - Gemma 4 E4B  : B=1, B=4 (hd=256/512, k_eq_v, kv_shared, GeGLU, PLE, cap=30)
  - Gemma 4 E2B  : B=1, B=4 (1 KV head replicated, hd=256/512, GeGLU, PLE)
  - Gemma 3 1B   : B=1 (1 KV head, hd=256, GeGLU)
  - Gemma 3 270M : B=1 (100% resident simultaneously in PS CMA + PL DDR4!)

Part 3 — Live Hardware INA220 9-Rail Power Profiling:
  - Idle (bitstream loaded, PL MIG calibrated)
  - Sustained Dual-DDR4 streaming (OP_BW_BENCH)
  - Sustained LLaMA-3-8B B=1 active Dual-Core inference
  - Sustained LLaMA-3-8B B=4 active Dual-Core speculative inference
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Import driver helpers from sibling deploy/ directory
SCRIPT_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = SCRIPT_DIR.parent / "deploy"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

from sllm_driver import (  # noqa: E402
    DESC_BRAM_BASE,
    GEMV_OP_ARGMAX,
    GEMV_OP_PROJ_BF16,
    IO_BRAM_BASE,
    NORM_MODE_GEGLU,
    NORM_MODE_RESADD,
    NORM_MODE_RMSNORM,
    NORM_MODE_SWIGLU,
    PL_HOST_WINDOW,
    REG_CAPS,
    REG_CTRL,
    REG_CYCLES_HI,
    REG_CYCLES_LO,
    REG_DESC_COUNT,
    REG_FSM_PC_DBG,
    REG_PL_AR_CNT,
    REG_PL_CFG,
    REG_PL_R_CNT,
    REG_PL_STALL_CNT,
    REG_PS_AR_CNT,
    REG_PS_CFG,
    REG_PS_R_CNT,
    REG_PS_STALL_CNT,
    REG_STATUS,
    REG_SWING_STATS,
    REG_SWING_TOTAL_PL,
    REG_SWING_TOTAL_PS,
    REG_VERSION,
    SLLM_MAGIC,
    SLLM_MAGICS,
    SllmProgramBuilder,
    kv_token_stride_bytes,
)

# Packed W4-g128 E6M10 weight size helper:
# 1 row-quad (4 output rows) x 1 group (128 inputs) = 33 beats of 64B?
# W4-g128 E6M10 packing format (matching rtl/sllm_gemv_512.v and tb_sllm_soc.sv):
#   4 rows x 128 weights = 512 weights = 256 bytes = 4 beats of 64B (512b)
#   Wait: 1 super-block = 4 rows x 128 inputs:
#     1 group of 128 inputs for 4 rows:
#     Let's check exact byte size from soc_vectors.txt:
#       TP2_BLOCK: 32 row-quads x 2 groups = 64 super-blocks -> 16,896 bytes!
#       16,896 / 64 = 264 bytes/super-block = 33 x 8 bytes? NO: 264 = 4 * 64 + 8!
#       WAIT: 1 super-block = 4 x 64B (weights) + 8B (4x E6M10 scales) = 264B!
#       Wait: in 512b streaming (64B/beat), 8 super-blocks pack 8 scale words (64B)
#       per 32 weight beats = 33 beats of 64B = 2,112 bytes per 8 super-blocks = 264 B/sb!
BYTES_PER_ROWQUAD_GROUP = 264  # exact: 33 * 64 / 8 = 264 bytes per (4 rows x 128 inputs)


def packed_w4_bytes(rows: int, k_in: int) -> int:
    assert rows % 4 == 0 and k_in % 128 == 0
    row_quads = rows // 4
    n_groups = k_in // 128
    # Hardware super-block stream emits 1 scale beat (64B) per 32 weight beats (8 super-blocks)
    # Pad total super-blocks to multiple of 8 (each 8 super-blocks = 33 * 64B = 2112B),
    # and round up to 64B beat alignment (and for PS col-aligned, multiple of 64B)
    n_sb = row_quads * n_groups
    n_packs = (n_sb + 7) // 8
    raw = n_packs * 33 * 64
    # Align up to 64B (already multiple of 64B since 33*64=2112)
    return raw


def write_io64(mmio, idx: int, val: int) -> None:
    mmio.write(IO_BRAM_BASE + idx * 8, val & 0xFFFF_FFFF)
    mmio.write(IO_BRAM_BASE + idx * 8 + 4, (val >> 32) & 0xFFFF_FFFF)


def read_io64(mmio, idx: int) -> int:
    lo = mmio.read(IO_BRAM_BASE + idx * 8)
    hi = mmio.read(IO_BRAM_BASE + idx * 8 + 4)
    return lo | (hi << 32)


def run_descs(mmio, descs_u32: np.ndarray, n_descs: int, timeout_s: float = 10.0, load_bram: bool = True) -> Tuple[int, float]:
    if load_bram:
        # Vectorized uint32 slice copy into DESC_BRAM (0x10000 / 4 = 0x4000) — ~50x faster than Python loop!
        mmio.array[0x4000 : 0x4000 + descs_u32.size] = descs_u32
    mmio.write(REG_DESC_COUNT, n_descs)
    mmio.write(REG_CTRL, 0xA)  # W1C done + clear_err
    t0 = time.monotonic()
    mmio.write(REG_CTRL, 1)  # AP_START
    while True:
        st = mmio.read(REG_STATUS)
        if (st & 1) == 0 and (st & 2) != 0:
            break
        if time.monotonic() - t0 > timeout_s:
            dbg = mmio.read(REG_FSM_PC_DBG)
            raise TimeoutError(
                f"SLLM timeout after {timeout_s}s: STATUS=0x{st:08x} DBG=0x{dbg:08x} "
                f"PS_AR={mmio.read(REG_PS_AR_CNT)} PS_R={mmio.read(REG_PS_R_CNT)} "
                f"PL_AR={mmio.read(REG_PL_AR_CNT)} PL_R={mmio.read(REG_PL_R_CNT)}"
            )
    wall_s = time.monotonic() - t0
    st = mmio.read(REG_STATUS)
    if (st & 0x1C0) != 0:
        raise RuntimeError(f"SLLM AXI/runtime error STATUS=0x{st:08x}")
    cycles = mmio.read(REG_CYCLES_LO) | (mmio.read(REG_CYCLES_HI) << 32)
    return cycles, wall_s


def pack_descs_u32(descs: List[List[int]]) -> np.ndarray:
    arr = np.empty(len(descs) * 8, dtype=np.uint32)
    for i, d in enumerate(descs):
        for j in range(8):
            arr[i * 8 + j] = d[j] & 0xFFFF_FFFF
    return arr


# ---------------------------------------------------------------------------
# Part 1: Bit-Exact Rust Golden Verification on Live RFSoC 4x2 Silicon
# ---------------------------------------------------------------------------


def run_bitexact_silicon_vectors(mmio, vec_path: Path, ps_buf, ps_base: int, pl_mmio_base: int) -> Dict[str, object]:
    """
    Replays `soc_vectors.txt` (exact Rust L1 / Xsim golden vectors) on LIVE RFSoC 4x2 silicon!
    Verifies 0 bit mismatches across:
      - SOC_TEST2_LLAMA3_TP2_CHAIN (9-op Megatron TP=2 chain)
      - SOC_TEST3_DUAL_B4_ARGMAX   (B=4 dual-core global ARGMAX)
      - SOC_TEST4A_GQA_PS_RING     (2-segment wrapped KV ring + append on PS DDR4)
      - SOC_TEST4B_GQA_PL_RING     (2-segment wrapped KV ring + append on PL DDR4)
    """
    from pynq import MMIO

    toks = vec_path.read_text().split()
    pos = 0

    def next_tok() -> str:
        nonlocal pos
        t = toks[pos]
        pos += 1
        return t

    def next_int() -> int:
        return int(next_tok(), 10)

    def next_hex() -> int:
        return int(next_tok(), 16)

    # Use clean 256 KiB-aligned offsets inside our 64 MiB PS CMA buffer and PL DDR4 @ 2 GiB (0x8000_0000)
    # Note: ps_base is already 256 KiB aligned; pl_test_base = 0x8000_0000 tests upper 2 GiB of PL DDR4!
    pl_test_base = 0x8000_0000  # 2.0 GiB offset inside 4 GiB PL DDR4
    pl_win = MMIO(PL_HOST_WINDOW + pl_test_base, 2 * 1024 * 1024)
    pl_u64 = np.frombuffer(pl_win.array, dtype=np.uint64)

    ps_hi_flag = 1 if (ps_base >> 32) == 0x8 else 0
    ps_u64 = ps_buf  # uint64 view starting at ps_base

    # Configure standard Hummingbird BTT=16 KiB, ARLEN=15 (PS) / 63 (PL), OUT=8
    mmio.write(REG_PS_CFG, 14 | (15 << 8) | (8 << 16))
    mmio.write(REG_PL_CFG, 63 | (8 << 8))

    out: Dict[str, object] = {}

    # ---- TEST 2: TP2_BLOCK ----
    kw = next_tok()
    assert kw == "TP2_BLOCK", f"Expected TP2_BLOCK, got {kw}"
    d_beats = next_int()
    ps_col_exp, ps_col_b = next_int(), next_int()
    pl_col_exp, pl_col_b = next_int(), next_int()
    ps_row_exp, ps_row_b = next_int(), next_int()
    pl_row_exp, pl_row_b = next_int(), next_int()
    rms_cmd, swiglu_cmd, ar_cmd = next_hex(), next_hex(), next_hex()

    for i in range(d_beats):
        write_io64(mmio, i, next_hex())
    # Gamma at ps_base + 0x1_0000
    for i in range(d_beats):
        ps_u64[(0x1_0000 // 8) + i] = next_hex()
    # Col weights at +0x4_0000
    for i in range(ps_col_b // 8):
        ps_u64[(0x4_0000 // 8) + i] = next_hex()
    for i in range(pl_col_b // 8):
        pl_u64[(0x4_0000 // 8) + i] = next_hex()
    # Row weights at +0x8_0000
    for i in range(ps_row_b // 8):
        ps_u64[(0x8_0000 // 8) + i] = next_hex()
    for i in range(pl_row_b // 8):
        pl_u64[(0x8_0000 // 8) + i] = next_hex()
    exp_tp2 = [next_hex() for _ in range(d_beats)]
    ps_buf.flush()

    ps_lo = ps_base & 0xFFFF_FFFF
    tp2_descs = [
        [0x0000_0000, 0, d_beats, 0, 0, 0, 0, 0],
        [
            0x0000_0503 | (ps_hi_flag << 11),
            0,
            0,
            rms_cmd & 0xFFFF_FFFF,
            (rms_cmd >> 32) & 0xFFFF_FFFF,
            (ps_lo + 0x1_0000) & 0xFFFF_FFFF,
            0,
            0,
        ],
        [0x0000_0071, 0, (2 << 3), d_beats, 0, 0, 0, 0],
        [
            0x0000_03B2 | (ps_hi_flag << 11),
            1 | (2 << 3) | ((ps_col_exp & 0xFF) << 16),
            (32 << 16) | 32,
            (ps_lo + 0x4_0000) & 0xFFFF_FFFF,
            ps_col_b,
            (pl_test_base + 0x4_0000) & 0xFFFF_FFFF,
            pl_col_b,
            0,
        ],
        [0x0000_01E3, 0, 0, swiglu_cmd & 0xFFFF_FFFF, (swiglu_cmd >> 32) & 0xFFFF_FFFF, 0, 0, 0],
        [0x0000_0771, 0, (1 << 3), 32, 0, 0, 0, 0],
        [
            0x0000_0132 | (ps_hi_flag << 11),
            1 | (1 << 3) | ((ps_row_exp & 0xFF) << 16),
            (64 << 16) | 64,
            (ps_lo + 0x8_0000) & 0xFFFF_FFFF,
            ps_row_b,
            (pl_test_base + 0x8_0000) & 0xFFFF_FFFF,
            pl_row_b,
            0,
        ],
        [0x0000_0243, 0, 0, ar_cmd & 0xFFFF_FFFF, (ar_cmd >> 32) & 0xFFFF_FFFF, 0, 0, 0],
        [0x0000_0090, 0, d_beats, 0, 0, 0, 0, 0],
    ]
    cyc_tp2, _ = run_descs(mmio, pack_descs_u32(tp2_descs), len(tp2_descs))
    mm_tp2 = 0
    for i in range(d_beats):
        got = read_io64(mmio, i)
        if got != exp_tp2[i]:
            if mm_tp2 < 4:
                print(f"  TP2 MISMATCH[{i}]: got=0x{got:016x} exp=0x{exp_tp2[i]:016x}")
            mm_tp2 += 1
    out["SOC_TEST2_LLAMA3_TP2_CHAIN"] = {"cycles": cyc_tp2, "mismatches": mm_tp2, "beats": d_beats}
    print(f"  [LIVE SILICON] SOC_TEST2_LLAMA3_TP2_CHAIN : cyc={cyc_tp2:6d}  mm={mm_tp2} / {d_beats} beats")

    # ---- TEST 3: DUAL_ARGMAX (B=4) ----
    kw = next_tok()
    assert kw == "DUAL_ARGMAX", f"Expected DUAL_ARGMAX, got {kw}"
    am_exp_s, ps_lm_b, pl_lm_b = next_int(), next_int(), next_int()
    for t in range(4):
        for i in range(d_beats):
            write_io64(mmio, t * d_beats + i, next_hex())
    for i in range(ps_lm_b // 8):
        ps_u64[(0xC_0000 // 8) + i] = next_hex()
    for i in range(pl_lm_b // 8):
        pl_u64[(0xC_0000 // 8) + i] = next_hex()
    am_exp = [next_hex() for _ in range(4)]
    ps_buf.flush()

    am_descs = [[0x0000_0000, 0, 4 * d_beats, 0, 0, 0, 0, 0]]
    for t in range(4):
        am_descs.append([0x0000_0031, t * d_beats, (2 << 3) | (t << 24), d_beats, 0, 0, 0, 0])
    am_descs.append([
        0x0000_0032 | (ps_hi_flag << 11),
        3 | (2 << 3) | (3 << 12) | ((am_exp_s & 0xFF) << 16),
        (16 << 16) | 16,
        (ps_lo + 0xC_0000) & 0xFFFF_FFFF,
        ps_lm_b,
        (pl_test_base + 0xC_0000) & 0xFFFF_FFFF,
        pl_lm_b,
        0,
    ])
    cyc_am, _ = run_descs(mmio, pack_descs_u32(am_descs), len(am_descs))
    mm_am = 0
    for t in range(4):
        got = read_io64(mmio, t)
        if got != am_exp[t]:
            print(f"  ARGMAX MISMATCH[{t}]: got=0x{got:016x} exp=0x{am_exp[t]:016x}")
            mm_am += 1
    out["SOC_TEST3_DUAL_B4_ARGMAX"] = {"cycles": cyc_am, "mismatches": mm_am, "slots": 4}
    print(f"  [LIVE SILICON] SOC_TEST3_DUAL_B4_ARGMAX   : cyc={cyc_am:6d}  mm={mm_am} / 4 slots")

    # ---- TEST 4: GQA_RING (PS + PL) ----
    kw = next_tok()
    assert kw == "GQA_RING", f"Expected GQA_RING, got {kw}"
    gqa_qkv_n, gqa_cached_n, gqa_kv_pay_n, gqa_app_n, gqa_out_n = [next_int() for _ in range(5)]
    gqa_cmd = next_hex()
    for i in range(gqa_qkv_n):
        write_io64(mmio, i, next_hex())
    for t in range(gqa_cached_n):
        ring_slot = (4 + t) if t < 5 else (t - 5)
        for i in range(40):
            v = next_hex()
            ps_u64[(0x10_0000 + ring_slot * 320) // 8 + i] = v
            pl_u64[(0x10_0000 + ring_slot * 320) // 8 + i] = v
    gqa_app_sc_exp = next_hex()
    gqa_app_kv_exp = [next_hex() for _ in range(gqa_app_n)]
    gqa_out_exp = [next_hex() for _ in range(gqa_out_n)]
    # Poison append slots first to prove real hardware writeback
    ps_u64[(0x10_0000 + 9 * 320) // 8 : (0x10_0000 + 10 * 320) // 8] = np.uint64(0xDEAD_BEEF_CAFE_0001)
    pl_u64[(0x10_0000 + 9 * 320) // 8 : (0x10_0000 + 10 * 320) // 8] = np.uint64(0xDEAD_BEEF_CAFE_0002)
    ps_buf.flush()

    # 4A: GQA on PS DDR4
    gqa_ps_descs = [
        [0x0000_0000, 0, gqa_qkv_n, 0, 0, 0, 0, 0],
        [
            ((gqa_qkv_n & 0xFFFF) << 16) | 0x0000_0044 | (ps_hi_flag << 11),
            gqa_cmd & 0xFFFF_FFFF,
            (gqa_cmd >> 32) & 0xFFFF_FFFF,
            0,
            (ps_lo + 0x10_0000 + 4 * 320) & 0xFFFF_FFFF,
            (4 << 16) | 5,
            (ps_lo + 0x10_0000) & 0xFFFF_FFFF,
            (ps_lo + 0x10_0000 + 9 * 320) & 0xFFFF_FFFF,
        ],
        [0x0000_0050, 0, gqa_out_n, 0, 0, 0, 0, 0],
    ]
    cyc_gqa_ps, _ = run_descs(mmio, pack_descs_u32(gqa_ps_descs), len(gqa_ps_descs))
    ps_buf.invalidate()
    mm_gqa_ps = 0
    for i in range(gqa_out_n):
        got = read_io64(mmio, i)
        if got != gqa_out_exp[i]:
            if mm_gqa_ps < 4:
                print(f"  GQA_PS OUT MISMATCH[{i}]: got=0x{got:016x} exp=0x{gqa_out_exp[i]:016x}")
            mm_gqa_ps += 1
    got_sc = int(ps_u64[(0x10_0000 + 9 * 320) // 8]) & 0xFFFF_FFFF
    if got_sc != gqa_app_sc_exp:
        print(f"  GQA_PS APP_SC MISMATCH: got=0x{got_sc:08x} exp=0x{gqa_app_sc_exp:08x}")
        mm_gqa_ps += 1
    for i in range(gqa_app_n):
        got = int(ps_u64[(0x10_0000 + 9 * 320 + 64) // 8 + i])
        if got != gqa_app_kv_exp[i]:
            if mm_gqa_ps < 4:
                print(f"  GQA_PS APP_KV MISMATCH[{i}]: got=0x{got:016x} exp=0x{gqa_app_kv_exp[i]:016x}")
            mm_gqa_ps += 1
    out["SOC_TEST4A_GQA_PS_RING"] = {"cycles": cyc_gqa_ps, "mismatches": mm_gqa_ps}
    print(f"  [LIVE SILICON] SOC_TEST4A_GQA_PS_RING     : cyc={cyc_gqa_ps:6d}  mm={mm_gqa_ps}")

    # 4B: GQA on PL DDR4 (at 2.0 GiB = 0x8000_0000)
    gqa_pl_descs = [
        [
            ((gqa_qkv_n & 0xFFFF) << 16) | 0x0000_0144,  # kv_in_pl=1 (bit4), pl_b32=0 (within 0..4 GiB)
            gqa_cmd & 0xFFFF_FFFF,
            (gqa_cmd >> 32) & 0xFFFF_FFFF,
            0,
            (pl_test_base + 0x10_0000 + 4 * 320) & 0xFFFF_FFFF,
            (4 << 16) | 5,
            (pl_test_base + 0x10_0000) & 0xFFFF_FFFF,
            (pl_test_base + 0x10_0000 + 9 * 320) & 0xFFFF_FFFF,
        ],
        [0x0000_0050, 0, gqa_out_n, 0, 0, 0, 0, 0],
    ]
    cyc_gqa_pl, _ = run_descs(mmio, pack_descs_u32(gqa_pl_descs), len(gqa_pl_descs))
    mm_gqa_pl = 0
    for i in range(gqa_out_n):
        got = read_io64(mmio, i)
        if got != gqa_out_exp[i]:
            if mm_gqa_pl < 4:
                print(f"  GQA_PL OUT MISMATCH[{i}]: got=0x{got:016x} exp=0x{gqa_out_exp[i]:016x}")
            mm_gqa_pl += 1
    got_sc = int(pl_u64[(0x10_0000 + 9 * 320) // 8]) & 0xFFFF_FFFF
    if got_sc != gqa_app_sc_exp:
        print(f"  GQA_PL APP_SC MISMATCH: got=0x{got_sc:08x} exp=0x{gqa_app_sc_exp:08x}")
        mm_gqa_pl += 1
    for i in range(gqa_app_n):
        got = int(pl_u64[(0x10_0000 + 9 * 320 + 64) // 8 + i])
        if got != gqa_app_kv_exp[i]:
            if mm_gqa_pl < 4:
                print(f"  GQA_PL APP_KV MISMATCH[{i}]: got=0x{got:016x} exp=0x{gqa_app_kv_exp[i]:016x}")
            mm_gqa_pl += 1
    out["SOC_TEST4B_GQA_PL_RING"] = {"cycles": cyc_gqa_pl, "mismatches": mm_gqa_pl}
    print(f"  [LIVE SILICON] SOC_TEST4B_GQA_PL_RING     : cyc={cyc_gqa_pl:6d}  mm={mm_gqa_pl}")

    tot_mm = mm_tp2 + mm_am + mm_gqa_ps + mm_gqa_pl
    hw_caps = mmio.read(REG_CAPS)

    # ---- TEST 6: OP_GQA_DUAL (Parallel gqa_ps on PS HP3 || gqa_pl on PL 512b MIG!) ----
    if hw_caps & 0x400:
        ps_u64[(0x10_0000 + 9 * 320) // 8 : (0x10_0000 + 10 * 320) // 8] = np.uint64(0xDEAD_BEEF_1111_0001)
        pl_u64[(0x10_0000 + 9 * 320) // 8 : (0x10_0000 + 10 * 320) // 8] = np.uint64(0xDEAD_BEEF_2222_0002)
        ps_buf.flush()
        dual_descs = [
            [0x0000_0010, 0, gqa_qkv_n, 0, 0, 0, 0, 0],  # Bank 0 -> IO_BRAM
            [0x0000_0080, 0, gqa_qkv_n, 0, 0, 0, 0, 0],  # IO_BRAM -> Bank 2 (PS QKV)
            [0x0000_00C0, 0, gqa_qkv_n, 0, 0, 0, 0, 0],  # IO_BRAM -> Bank 3 (PL QKV)
            [
                ((gqa_qkv_n & 0xFFFF) << 16) | 0x0000_0067 | (ps_hi_flag << 11),
                gqa_cmd & 0xFFFF_FFFF,
                (gqa_cmd >> 32) & 0xFFFF_FFFF,
                0,
                (ps_lo + 0x10_0000 + 4 * 320) & 0xFFFF_FFFF,
                (4 << 16) | 5,
                (ps_lo + 0x10_0000) & 0xFFFF_FFFF,
                (ps_lo + 0x10_0000 + 9 * 320) & 0xFFFF_FFFF,
            ],
            [
                ((gqa_qkv_n & 0xFFFF) << 16) | 0x0000_0077,
                gqa_cmd & 0xFFFF_FFFF,
                (gqa_cmd >> 32) & 0xFFFF_FFFF,
                (gqa_out_n << 16) | 0,
                (pl_test_base + 0x10_0000 + 4 * 320) & 0xFFFF_FFFF,
                (4 << 16) | 5,
                (pl_test_base + 0x10_0000) & 0xFFFF_FFFF,
                (pl_test_base + 0x10_0000 + 9 * 320) & 0xFFFF_FFFF,
            ],
            [0x0000_0050, 0, 2 * gqa_out_n, 0, 0, 0, 0, 0],
        ]
        cyc_dual, _ = run_descs(mmio, pack_descs_u32(dual_descs), len(dual_descs))
        ps_buf.invalidate()
        mm_dual = 0
        for i in range(gqa_out_n):
            if read_io64(mmio, i) != gqa_out_exp[i]:
                mm_dual += 1
            if read_io64(mmio, gqa_out_n + i) != gqa_out_exp[i]:
                mm_dual += 1
        if (int(ps_u64[(0x10_0000 + 9 * 320) // 8]) & 0xFFFF_FFFF) != gqa_app_sc_exp:
            mm_dual += 1
        if (int(pl_u64[(0x10_0000 + 9 * 320) // 8]) & 0xFFFF_FFFF) != gqa_app_sc_exp:
            mm_dual += 1
        for i in range(gqa_app_n):
            if int(ps_u64[(0x10_0000 + 9 * 320 + 64) // 8 + i]) != gqa_app_kv_exp[i]:
                mm_dual += 1
            if int(pl_u64[(0x10_0000 + 9 * 320 + 64) // 8 + i]) != gqa_app_kv_exp[i]:
                mm_dual += 1
        out["SOC_TEST6_GQA_DUAL_PS_PL"] = {"cycles": cyc_dual, "mismatches": mm_dual}
        print(f"  [LIVE SILICON] SOC_TEST6_GQA_DUAL_PS_PL   : cyc={cyc_dual:6d}  mm={mm_dual}")
        tot_mm += mm_dual

    # ---- TEST 7: Zero-Copy OP_VEC_NORM -> GEMV_ACT Tee ----
    if hw_caps & 0x800:
        for i in range(d_beats):
            write_io64(mmio, i, exp_tp2[i])
        ref_descs = [
            [0x0000_0000, 0, d_beats, 0, 0, 0, 0, 0],
            [0x0000_0503 | (ps_hi_flag << 11), 0, 0, rms_cmd & 0xFFFF_FFFF, (rms_cmd >> 32) & 0xFFFF_FFFF, (ps_lo + 0x1_0000) & 0xFFFF_FFFF, 0, 0],
            [0x0000_0071, 0, (2 << 3), d_beats, 0, 0, 0, 0],
            [0x0000_03B2 | (ps_hi_flag << 11), 1 | (2 << 3) | ((ps_col_exp & 0xFF) << 16), (32 << 16) | 32, (ps_lo + 0x4_0000) & 0xFFFF_FFFF, ps_col_b, (pl_test_base + 0x4_0000) & 0xFFFF_FFFF, pl_col_b, 0],
            [0x0000_0090, 0, 32, 0, 0, 0, 0, 0],
            [0x0000_00D0, (32 << 15) | 0, 32, 0, 0, 0, 0, 0],
        ]
        run_descs(mmio, pack_descs_u32(ref_descs), len(ref_descs))
        ref_tee = [read_io64(mmio, i) for i in range(64)]

        tee_descs = [
            [0x0000_3503 | (ps_hi_flag << 11), 0, 0, rms_cmd & 0xFFFF_FFFF, (rms_cmd >> 32) & 0xFFFF_FFFF, (ps_lo + 0x1_0000) & 0xFFFF_FFFF, (2 << 3), 0],
            [0x0000_03B2 | (ps_hi_flag << 11), 1 | (2 << 3) | ((ps_col_exp & 0xFF) << 16), (32 << 16) | 32, (ps_lo + 0x4_0000) & 0xFFFF_FFFF, ps_col_b, (pl_test_base + 0x4_0000) & 0xFFFF_FFFF, pl_col_b, 0],
            [0x0000_0090, 0, 32, 0, 0, 0, 0, 0],
            [0x0000_00D0, (32 << 15) | 0, 32, 0, 0, 0, 0, 0],
        ]
        cyc_tee, _ = run_descs(mmio, pack_descs_u32(tee_descs), len(tee_descs))
        mm_tee = sum(1 for i in range(64) if read_io64(mmio, i) != ref_tee[i])
        out["SOC_TEST7_NORM_ACT_TEE"] = {"cycles": cyc_tee, "mismatches": mm_tee}
        print(f"  [LIVE SILICON] SOC_TEST7_NORM_ACT_TEE     : cyc={cyc_tee:6d}  mm={mm_tee}")
        tot_mm += mm_tee

    out["total_mismatches"] = tot_mm
    assert tot_mm == 0, f"Bit-exact live silicon verification FAILED with {tot_mm} mismatches!"
    return out


# ---------------------------------------------------------------------------
# Part 2: Live On-Silicon Real-Scale Transformer Decode Benchmarks
# ---------------------------------------------------------------------------


MODEL_SPECS = [
    {
        "name": "LLaMA-3-8B",
        "family": "LLaMA-3",
        "params_b": 8.0,
        "layers": 32,
        "d_model": 4096,
        "d_ff": 14336,
        "n_q": 32,
        "n_kv": 8,
        "hd": 128,
        "vocab": 128256,
        "act": "swiglu",
        "eps_1e5": True,
        "full_hd": 128,
        "full_layers": 32,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 64,
    },
    {
        "name": "Qwen2.5-14B",
        "family": "Qwen2.5",
        "params_b": 14.7,
        "layers": 48,
        "d_model": 5120,
        "d_ff": 13824,
        "n_q": 40,
        "n_kv": 8,
        "hd": 128,
        "vocab": 152064,
        "act": "swiglu",
        "eps_1e5": False,
        "full_hd": 128,
        "full_layers": 48,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 64,
    },
    {
        "name": "Gemma-3-12B",
        "family": "Gemma-3",
        "params_b": 12.2,
        "layers": 48,
        "d_model": 3840,
        "d_ff": 15360,
        "n_q": 16,
        "n_kv": 8,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 256,
        "full_layers": 8,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 128,
    },
    {
        "name": "Gemma-2-9B",
        "family": "Gemma-2",
        "params_b": 9.2,
        "layers": 42,
        "d_model": 3584,
        "d_ff": 14336,
        "n_q": 16,
        "n_kv": 8,
        "hd": 256,
        "vocab": 256000,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 256,
        "full_layers": 21,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 128,
    },
    {
        "name": "Qwen3-8B",
        "family": "Qwen3",
        "params_b": 8.2,
        "layers": 36,
        "d_model": 4096,
        "d_ff": 12288,
        "n_q": 32,
        "n_kv": 8,
        "hd": 128,
        "vocab": 151936,
        "act": "swiglu",
        "eps_1e5": False,
        "full_hd": 128,
        "full_layers": 36,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 64,
    },
    {
        "name": "Mistral-7B-v0.3",
        "family": "Mistral",
        "params_b": 7.2,
        "layers": 32,
        "d_model": 4096,
        "d_ff": 14336,
        "n_q": 32,
        "n_kv": 8,
        "hd": 128,
        "vocab": 32768,
        "act": "swiglu",
        "eps_1e5": True,
        "full_hd": 128,
        "full_layers": 32,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 64,
    },
    {
        "name": "Gemma-4-E4B",
        "family": "Gemma-4",
        "params_b": 4.0,
        "layers": 42,
        "d_model": 2560,
        "d_ff": 10240,
        "n_q": 8,
        "n_kv": 2,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 512,
        "full_layers": 6,
        "kv_shared_layers": 18,
        "k_eq_v_full": True,
        "ple_dim": 256,
        "rope_rot": 128,
    },
    {
        "name": "Gemma-3-4B",
        "family": "Gemma-3",
        "params_b": 4.0,
        "layers": 34,
        "d_model": 2560,
        "d_ff": 10240,
        "n_q": 8,
        "n_kv": 4,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 256,
        "full_layers": 6,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 128,
    },
    {
        "name": "Gemma-4-E2B",
        "family": "Gemma-4",
        "params_b": 2.0,
        "layers": 35,
        "d_model": 1536,
        "d_ff": 6144,
        "n_q": 8,
        "n_kv": 1,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 512,
        "full_layers": 5,
        "kv_shared_layers": 20,
        "k_eq_v_full": True,
        "ple_dim": 256,
        "rope_rot": 128,
    },
    {
        "name": "Gemma-3-1B",
        "family": "Gemma-3",
        "params_b": 1.0,
        "layers": 26,
        "d_model": 1152,
        "d_ff": 6912,
        "n_q": 4,
        "n_kv": 1,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 256,
        "full_layers": 4,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 128,
    },
    {
        "name": "Gemma-3-270M",
        "family": "Gemma-3",
        "params_b": 0.27,
        "layers": 18,
        "d_model": 640,
        "d_ff": 2048,
        "n_q": 4,
        "n_kv": 1,
        "hd": 256,
        "vocab": 262144,
        "act": "geglu",
        "eps_1e5": False,
        "full_hd": 256,
        "full_layers": 3,
        "kv_shared_layers": 0,
        "k_eq_v_full": False,
        "ple_dim": 0,
        "rope_rot": 128,
    },
]


def _align16k(x: int) -> int:
    return (x + 16383) & ~16383


def _split_mult(total: int, pl_ratio: float, unit: int) -> Tuple[int, int]:
    """Split `total` into `(ps_part, pl_part)` proportional to `pl_ratio`, both multiples of `unit`."""
    if abs(pl_ratio - 0.5) < 1e-6:
        half = total // 2
        return half, total - half
    pl_p = int(round((total * pl_ratio) / unit)) * unit
    pl_p = max(unit, min(total - unit, pl_p))
    return total - pl_p, pl_p


def compile_layer_program(
    spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    pl_layer_base: int,
    kv_ps_base: int,
    kv_pl_base: int,
    ctx_len: int,
    batch: int,
    is_full_layer: bool = False,
    is_kv_shared: bool = False,
    pl_ratio: float = 0.5,
) -> Tuple[List[List[int]], int, int]:
    """
    Compiles 1 complete real-scale Megatron TP=2 transformer layer into hardware descriptors.
    Supports both 50/50 AND asymmetric `pl_ratio` static weight balancing (`PL_BW / (PL_BW + PS_BW)`).
    """
    d = spec["d_model"]
    d_ff = spec["d_ff"]
    n_q = spec["n_q"]
    n_kv = spec["n_kv"]
    hd = spec["full_hd"] if is_full_layer else spec["hd"]
    k_eq_v = bool(spec["k_eq_v_full"] and is_full_layer)
    eps_1e5 = bool(spec["eps_1e5"])
    act_mode = NORM_MODE_SWIGLU if spec["act"] == "swiglu" else NORM_MODE_GEGLU

    assert d % 128 == 0 and (d_ff // 2) % 128 == 0
    g_d = d // 128
    d_beats = d // 4
    q_dim = n_q * hd
    q_ps, q_pl = _split_mult(q_dim, pl_ratio, 128)
    ff_ps, ff_pl = _split_mult(d_ff, pl_ratio, 128)
    kv_tot = n_kv * hd
    if n_kv >= 2:
        kv_rows_ps, kv_rows_pl = _split_mult(kv_tot, pl_ratio, 32)
    else:
        kv_rows_ps, kv_rows_pl = hd, 0

    pb = SllmProgramBuilder()
    ps_off = 0xC0_0000  # leave first 12 MiB for gammas + up to 4K KV ring (hd<=256, 4 PS KV heads)
    pl_off = pl_layer_base
    gamma_addr = ps_base + 0x1_0000

    def alloc_ps(n_bytes: int) -> int:
        nonlocal ps_off
        n_al = _align16k(n_bytes)
        if ps_off + n_al > ps_window_bytes:
            ps_off = 0xC0_0000
        addr = ps_base + ps_off
        ps_off += n_al
        return addr

    def alloc_pl(n_bytes: int) -> int:
        nonlocal pl_off
        addr = pl_off
        pl_off += _align16k(n_bytes)
        return addr

    ps_w_tot = 0
    pl_w_tot = 0

    # 1. Pre-Attention RMSNorm with zero-copy GEMV_ACT tee to BOTH cores (0 OP_GEMV_LOAD_ACT!)
    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d,
            bank_a=0, off_a=t * d_beats,
            dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=eps_1e5,
            tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    # 2. Fused Q+K+V Column-Parallel Projection (1 single OP_GEMV_RUN instead of 3!)
    if is_kv_shared:
        qkv_tot = q_dim
    elif k_eq_v:
        qkv_tot = q_dim + kv_tot
    else:
        qkv_tot = q_dim + 2 * kv_tot
    qkv_ps, qkv_pl = _split_mult(qkv_tot, pl_ratio, 32)
    b_qkv_ps = packed_w4_bytes(qkv_ps, d)
    b_qkv_pl = packed_w4_bytes(qkv_pl, d)
    pb.gemv_run(
        GEMV_OP_PROJ_BF16, g_d, batch, 0,
        True, qkv_ps // 4, alloc_ps(b_qkv_ps), b_qkv_ps, 2, 0,
        True, qkv_pl // 4, alloc_pl(b_qkv_pl), b_qkv_pl, 3, 0,
    )
    ps_w_tot += b_qkv_ps
    pl_w_tot += b_qkv_pl

    # 3. Lean Split-K/V Pipelined GQA + RoPE + KV Cache (`46 cc/tok`, 4-cycle PS header skip!)
    kv_stride = kv_token_stride_bytes(hd, k_eq_v)
    groups_per_kv = max(1, (n_q // n_kv + 3) // 4)
    n_gqa_calls = n_kv * groups_per_kv
    rope_rot = min(spec["rope_rot"], hd // 2)
    attn_scale = 1.0 / math.sqrt(float(hd))
    for t in range(batch):
        seq_t = max(1, ctx_len + t)
        for g_idx in range(n_gqa_calls):
            use_pl_kv = (n_kv >= 2) and (g_idx >= n_gqa_calls // 2)
            kv_h = g_idx // groups_per_kv
            sub_g = g_idx % groups_per_kv
            head_kv_shared = is_kv_shared or (sub_g > 0)
            cached_t = seq_t if head_kv_shared else max(seq_t - 1, 0)
            local_kv_h = kv_h % max(1, n_kv // 2) if n_kv >= 2 else 0
            base_kv = (kv_pl_base if use_pl_kv else kv_ps_base) + local_kv_h * 4096 * kv_stride
            pb.gqa_rope(
                seq_len=seq_t, head_dim=hd, attn_scale=attn_scale, apply_v_norm=False,
                k_eq_v=k_eq_v, kv_shared=head_kv_shared, rope_rot_pairs=rope_rot,
                qkv_bank=3 if use_pl_kv else 2, qkv_off=0,
                out_bank=1, out_off=g_idx * (4 * (hd // 4)),
                kv_in_pl=use_pl_kv, seg_a_addr=base_kv, seg_a_toks=cached_t,
                seg_b_addr=base_kv, seg_b_toks=0, append_addr=base_kv + (cached_t % 4096) * kv_stride,
            )

    # 4. O Projection -> contiguous URAM Bank 2 -> single-pass ResAdd (Bank 0 + Bank 2 -> Bank 0)
    if q_dim <= 8192 or batch <= 4:
        g_q = q_dim // 128
        for t in range(batch):
            pb.gemv_load_act(en_ps=True, en_pl=True, bank_a=1, off_a=t * (q_dim // 4), num_groups=g_q, slot=t)
        o_ps, o_pl = _split_mult(d, pl_ratio, 32)
        b_o_ps = packed_w4_bytes(o_ps, q_dim)
        b_o_pl = packed_w4_bytes(o_pl, q_dim)
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, g_q, batch, 0,
            True, o_ps // 4, alloc_ps(b_o_ps), b_o_ps, 2, 0,
            True, o_pl // 4, alloc_pl(b_o_pl), b_o_pl, 2, batch * (o_ps // 4),
        )
        ps_w_tot += b_o_ps
        pl_w_tot += b_o_pl
        for t in range(batch):
            tee_ple = spec["ple_dim"] > 0
            pb.vec_norm(
                NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=2, off_b=t * d_beats,
                dst_bank=0, dst_off=t * d_beats,
                tee_ps_act=tee_ple, tee_pl_act=tee_ple, tee_gemv_slot=t,
            )
    else:
        g_q_half = (q_dim // 2) // 128
        for t in range(batch):
            pb.gemv_load_act(
                en_ps=True, en_pl=True,
                bank_a=1, off_a=t * ((q_dim // 2) // 4),
                num_groups=g_q_half, slot=t,
                split_b=True, bank_b=1, off_b=t * ((q_dim // 2) // 4),
            )
        b_o = packed_w4_bytes(d, q_dim // 2)
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, g_q_half, batch, 0,
            True, d // 4, alloc_ps(b_o), b_o, 1, 0,
            True, d // 4, alloc_pl(b_o), b_o, 2, 0,
        )
        ps_w_tot += b_o
        pl_w_tot += b_o
        for t in range(batch):
            pb.vec_norm(NORM_MODE_RESADD, d, bank_a=1, off_a=t * d_beats, bank_b=2, off_b=t * d_beats, dst_bank=3, dst_off=t * d_beats)
            pb.vec_norm(NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=3, off_b=t * d_beats, dst_bank=0, dst_off=t * d_beats)

    # 5. Post-Attention RMSNorm (zero-copy tee!) + Fused Gate || Up (1 GEMV: Gate->Bank2, Up->Bank3!)
    #    + Single-pass SwiGLU/GeGLU with zero-copy tee straight into Down GEMV activation BRAMs!
    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d,
            bank_a=0, off_a=t * d_beats,
            dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=eps_1e5,
            tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    ff_beats = d_ff // 4
    b_gu = packed_w4_bytes(d_ff, d)
    # 1 single OP_GEMV_RUN: PS computes Gate (d_ff x d) -> Bank 2, PL computes Up (d_ff x d) -> Bank 3!
    pb.gemv_run(
        GEMV_OP_PROJ_BF16, g_d, batch, 0,
        True, ff_beats, alloc_ps(b_gu), b_gu, 2, 0,
        True, ff_beats, alloc_pl(b_gu), b_gu, 3, 0,
    )
    ps_w_tot += b_gu
    pl_w_tot += b_gu

    # 6. Down Projection + fused SwiGLU/GeGLU tee (0 OP_GEMV_LOAD_ACT, 1 single ResAdd!)
    if d_ff <= 16384 and (d_ff <= 8192 or batch <= 4):
        g_ff = d_ff // 128
        for t in range(batch):
            pb.vec_norm(
                act_mode, d_ff,
                bank_a=2, off_a=t * ff_beats,
                bank_b=3, off_b=t * ff_beats,
                dst_bank=1, dst_off=t * ff_beats,
                tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
            )
        dn_ps, dn_pl = _split_mult(d, pl_ratio, 32)
        b_dn_ps = packed_w4_bytes(dn_ps, d_ff)
        b_dn_pl = packed_w4_bytes(dn_pl, d_ff)
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, g_ff, batch, 0,
            True, dn_ps // 4, alloc_ps(b_dn_ps), b_dn_ps, 2, 0,
            True, dn_pl // 4, alloc_pl(b_dn_pl), b_dn_pl, 2, batch * (dn_ps // 4),
        )
        ps_w_tot += b_dn_ps
        pl_w_tot += b_dn_pl
        for t in range(batch):
            tee_ple = spec["ple_dim"] > 0
            pb.vec_norm(
                NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=2, off_b=t * d_beats,
                dst_bank=0, dst_off=t * d_beats,
                tee_ps_act=tee_ple, tee_pl_act=tee_ple, tee_gemv_slot=t,
            )
    else:
        g_ff_half = (d_ff // 2) // 128
        ff_half_beats = (d_ff // 2) // 4
        for t in range(batch):
            pb.vec_norm(
                act_mode, d_ff // 2,
                bank_a=2, off_a=t * ff_beats,
                bank_b=3, off_b=t * ff_beats,
                dst_bank=1, dst_off=t * ff_beats,
                tee_ps_act=True, tee_pl_act=False, tee_gemv_slot=t,
            )
            pb.vec_norm(
                act_mode, d_ff // 2,
                bank_a=2, off_a=t * ff_beats + ff_half_beats,
                bank_b=3, off_b=t * ff_beats + ff_half_beats,
                dst_bank=1, dst_off=t * ff_beats + ff_half_beats,
                tee_ps_act=False, tee_pl_act=True, tee_gemv_slot=t,
            )
        b_dn = packed_w4_bytes(d, d_ff // 2)
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, g_ff_half, batch, 0,
            True, d // 4, alloc_ps(b_dn), b_dn, 1, 0,
            True, d // 4, alloc_pl(b_dn), b_dn, 2, 0,
        )
        ps_w_tot += b_dn
        pl_w_tot += b_dn
        for t in range(batch):
            pb.vec_norm(NORM_MODE_RESADD, d, bank_a=1, off_a=t * d_beats, bank_b=2, off_b=t * d_beats, dst_bank=3, dst_off=t * d_beats)
            pb.vec_norm(NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=3, off_b=t * d_beats, dst_bank=0, dst_off=t * d_beats)

    # 7. Gemma 4 Per-Layer Embedding (PLE) projection if present (d -> ple_dim -> d)
    if spec["ple_dim"] > 0:
        ple = spec["ple_dim"]
        ple_ps, ple_pl = _split_mult(ple, pl_ratio, 32)
        b_ple_up_ps = packed_w4_bytes(ple_ps, d)
        b_ple_up_pl = packed_w4_bytes(ple_pl, d)
        b_ple_dn = packed_w4_bytes(d, ple // 2)
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, g_d, batch, 0,
            True, ple_ps // 4, alloc_ps(b_ple_up_ps), b_ple_up_ps, 2, 0,
            True, ple_pl // 4, alloc_pl(b_ple_up_pl), b_ple_up_pl, 3, 0,
        )
        for t in range(batch):
            pb.gemv_load_act(
                en_ps=True, en_pl=True,
                bank_a=2, off_a=t * (ple // 8), num_groups=(ple // 2) // 128, slot=t,
                split_b=True, bank_b=3, off_b=t * (ple // 8),
            )
        pb.gemv_run(
            GEMV_OP_PROJ_BF16, (ple // 2) // 128, batch, 0,
            True, d // 4, alloc_ps(b_ple_dn), b_ple_dn, 1, 0,
            True, d // 4, alloc_pl(b_ple_dn), b_ple_dn, 2, 0,
        )
        ps_w_tot += b_ple_up_ps + b_ple_dn
        pl_w_tot += b_ple_up_pl + b_ple_dn

    return pb.descs, ps_w_tot, pl_w_tot


def compile_swing_layer_program(
    spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    pl_layer_base: int,
    kv_ps_base: int,
    kv_pl_base: int,
    ctx_len: int,
    batch: int,
    swing_ratio: float = 0.30,
) -> Tuple[List[List[int]], int, int]:
    """
    Compiles 1 complete real-scale transformer layer using Double-Ended Hardware Work-Stealing
    (`OP_GEMV_SWING`) across EVERY projection (`Q, K, V, O, Gate, Up, Down`)!
    Each projection is partitioned into PS-Private + Bounded Replicated Swing Band (`swing_ratio`)
    + PL-Private, with 1-cycle atomic `head++ / tail--` dispatch and ZERO AllReduce passes!
    """
    d = spec["d_model"]
    d_ff = spec["d_ff"]
    n_q = spec["n_q"]
    n_kv = spec["n_kv"]
    hd = spec["hd"]
    eps_1e5 = bool(spec["eps_1e5"])
    act_mode = NORM_MODE_SWIGLU if spec["act"] == "swiglu" else NORM_MODE_GEGLU
    g_d = d // 128
    g_ff = d_ff // 128
    d_beats = d // 4
    q_dim = n_q * hd
    g_q = q_dim // 128
    kv_dim = n_kv * hd

    pb = SllmProgramBuilder()
    ps_off = 0xC0_0000
    pl_off = pl_layer_base
    gamma_addr = ps_base + 0x1_0000
    tot_w_bytes = 0
    tot_tiles_all = 0

    def emit_swing(rows: int, k_in: int, tile_rq: int, dst_bank: int, dst_off: int) -> None:
        nonlocal ps_off, pl_off, tot_w_bytes, tot_tiles_all
        ng = k_in // 128
        total_rq = rows // 4
        assert total_rq % tile_rq == 0 and (tile_rq * ng) % 8 == 0
        num_tiles = total_rq // tile_rq
        extra = max(1, int(math.ceil(num_tiles * swing_ratio / 2.0)))
        ps_cap = min(num_tiles, (num_tiles + 1) // 2 + extra)
        pl_cap = min(num_tiles, (num_tiles + 1) // 2 + extra)
        tile_b = packed_w4_bytes(tile_rq * 4, k_in)
        ps_need = _align16k(ps_cap * tile_b)
        pl_need = _align16k(pl_cap * tile_b)
        if ps_off + ps_need > ps_window_bytes:
            ps_off = 0xC0_0000
        ps_a = ps_base + ps_off
        ps_off += ps_need
        pl_a = pl_off
        pl_off += pl_need
        pb.gemv_swing(
            GEMV_OP_PROJ_BF16, ng, batch, 0,
            tile_rq=tile_rq, num_tiles=num_tiles, ps_cap=ps_cap, pl_cap=pl_cap,
            tile_bytes=tile_b, en_ps=True, ps_base_addr=ps_a, en_pl=True, pl_base_addr=pl_a,
            dst_bank=dst_bank, dst_base_off=dst_off,
        )
        tot_w_bytes += num_tiles * tile_b
        tot_tiles_all += num_tiles

    # 1. Pre-Attention RMSNorm with zero-copy GEMV_ACT tee!
    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d, bank_a=0, off_a=t * d_beats, dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=eps_1e5, tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    # 2. Fused Q+K+V via OP_GEMV_SWING (1 fused Swing op -> Bank 2 & Bank 3!)
    emit_swing((q_dim + 2 * kv_dim) // 2, d, tile_rq=32, dst_bank=2, dst_off=0)
    emit_swing((q_dim + 2 * kv_dim) // 2, d, tile_rq=32, dst_bank=3, dst_off=0)

    # 3. Lean Split-K/V Pipelined GQA + RoPE + KV Cache
    kv_stride = kv_token_stride_bytes(hd, False)
    n_gqa_groups = max(1, n_q // 4)
    rope_rot = min(spec["rope_rot"], hd // 2)
    attn_scale = 1.0 / math.sqrt(float(hd))
    for t in range(batch):
        seq_t = max(1, ctx_len + t)
        cached_t = max(seq_t - 1, 0)
        for g_idx in range(n_gqa_groups):
            use_pl_kv = (n_kv >= 2) and (g_idx >= n_gqa_groups // 2)
            base_kv = (kv_pl_base if use_pl_kv else kv_ps_base) + (g_idx % max(1, n_gqa_groups // 2)) * 4096 * kv_stride
            pb.gqa_rope(
                seq_len=seq_t, head_dim=hd, attn_scale=attn_scale, apply_v_norm=False,
                k_eq_v=False, kv_shared=False, rope_rot_pairs=rope_rot,
                qkv_bank=3 if use_pl_kv else 2, qkv_off=0, out_bank=1, out_off=g_idx * (4 * (hd // 4)),
                kv_in_pl=use_pl_kv, seg_a_addr=base_kv, seg_a_toks=cached_t,
                seg_b_addr=base_kv, seg_b_toks=0, append_addr=base_kv + (cached_t % 4096) * kv_stride,
            )

    # 4. O via OP_GEMV_SWING (0 AllReduce!) + Residual Add
    for t in range(batch):
        pb.gemv_load_act(en_ps=True, en_pl=True, bank_a=1, off_a=t * (q_dim // 4), num_groups=g_q, slot=t)
    emit_swing(d, q_dim, tile_rq=32, dst_bank=2, dst_off=0)
    for t in range(batch):
        pb.vec_norm(NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=2, off_b=t * d_beats, dst_bank=0, dst_off=t * d_beats)

    # 5. Post-Attention RMSNorm (tee!) + Gate & Up via OP_GEMV_SWING + single-pass SwiGLU (tee!)
    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d, bank_a=0, off_a=t * d_beats, dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=eps_1e5, tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )
    ff_beats = d_ff // 4
    emit_swing(d_ff, d, tile_rq=64, dst_bank=2, dst_off=0)
    emit_swing(d_ff, d, tile_rq=64, dst_bank=3, dst_off=0)
    for t in range(batch):
        pb.vec_norm(
            act_mode, d_ff,
            bank_a=2, off_a=t * ff_beats,
            bank_b=3, off_b=t * ff_beats,
            dst_bank=1, dst_off=t * ff_beats,
            tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    # 6. Down via OP_GEMV_SWING (K = 14336 <= 16384! 0 AllReduce, 0 LOAD_ACT!) + Residual Add
    emit_swing(d, d_ff, tile_rq=32, dst_bank=2, dst_off=0)
    for t in range(batch):
        pb.vec_norm(NORM_MODE_RESADD, d, bank_a=0, off_a=t * d_beats, bank_b=2, off_b=t * d_beats, dst_bank=0, dst_off=t * d_beats)

    return pb.descs, tot_w_bytes, tot_tiles_all


def compile_lm_head_program(
    spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    pl_lm_base: int,
    batch: int,
    pl_ratio: float = 0.5,
) -> Tuple[List[List[int]], int, int]:
    """
    Compiles Final RMSNorm + full Vocab Dual-Core ARGMAX (`lm_head`), balanced by `pl_ratio`
    and chunked so each PS chunk stays cleanly inside `ps_window_bytes`.
    """
    d = spec["d_model"]
    vocab = spec["vocab"]
    g_d = d // 128
    d_beats = d // 4
    gamma_addr = ps_base + 0x1_0000
    pb = SllmProgramBuilder()

    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d,
            bank_a=0, off_a=t * d_beats,
            dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=bool(spec["eps_1e5"]),
            tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    # Split vocab across PS & PL by `pl_ratio`, chunking so each PS chunk fits inside CMA window
    ps_v, pl_v = _split_mult(vocab, pl_ratio, 32)
    max_chunk_bytes = max(4 * 1024 * 1024, ps_window_bytes - 0x80_0000)
    bytes_per_row = packed_w4_bytes(32, d) / 32.0
    max_rows_chunk = int(max_chunk_bytes // bytes_per_row)
    max_rows_chunk = max(32, (max_rows_chunk // 32) * 32)
    max_rows_chunk = min(max_rows_chunk, 65504 * 4)

    n_chunks = max(1, (max(ps_v, pl_v) + max_rows_chunk - 1) // max_rows_chunk)
    rem_ps_u = ps_v // 32
    rem_pl_u = pl_v // 32
    pl_cur = pl_lm_base
    ps_tot = 0
    pl_tot = 0
    for ci in range(n_chunks):
        chunks_left = n_chunks - ci
        u_ps = ((rem_ps_u + chunks_left - 1) // chunks_left) if rem_ps_u > 0 else 0
        u_pl = ((rem_pl_u + chunks_left - 1) // chunks_left) if rem_pl_u > 0 else 0
        r_ps_al = u_ps * 32
        r_pl_al = u_pl * 32
        nb_ps = packed_w4_bytes(r_ps_al, d) if r_ps_al > 0 else 0
        nb_pl = packed_w4_bytes(r_pl_al, d) if r_pl_al > 0 else 0
        pb.gemv_run(
            GEMV_OP_ARGMAX, g_d, batch, 0,
            r_ps_al > 0, r_ps_al // 4, ps_base + 0x80_0000, nb_ps, 0, 0,
            r_pl_al > 0, r_pl_al // 4, pl_cur, nb_pl, 0, 0,
        )
        pl_cur += _align16k(nb_pl)
        ps_tot += nb_ps
        pl_tot += nb_pl
        rem_ps_u -= u_ps
        rem_pl_u -= u_pl

    return pb.descs, ps_tot, pl_tot


def compile_swing_lm_head_program(
    spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    pl_lm_base: int,
    batch: int,
    swing_ratio: float = 0.30,
) -> Tuple[List[List[int]], int, int]:
    """Compiles Final RMSNorm + full Vocab Dual-Core Swing-Band ARGMAX (`OP_GEMV_SWING`)."""
    d = spec["d_model"]
    vocab = spec["vocab"]
    g_d = d // 128
    d_beats = d // 4
    gamma_addr = ps_base + 0x1_0000
    pb = SllmProgramBuilder()

    for t in range(batch):
        pb.vec_norm(
            NORM_MODE_RMSNORM, d, bank_a=0, off_a=t * d_beats, dst_bank=1, dst_off=t * d_beats,
            ps_gamma_addr=gamma_addr, eps_1e5=bool(spec["eps_1e5"]),
            tee_ps_act=True, tee_pl_act=True, tee_gemv_slot=t,
        )

    tile_rq = 256  # 1,024 rows/tile = 2.16 MiB/tile on LLaMA-3-8B -> ~125 us/tile
    tile_rows = tile_rq * 4
    tile_b = packed_w4_bytes(tile_rows, d)
    max_chunk_bytes = max(8 * 1024 * 1024, ps_window_bytes - 0x80_0000)
    max_ps_cap = max(8, int(max_chunk_bytes // tile_b))

    total_tiles = (vocab + tile_rows - 1) // tile_rows
    # Chunk into Swing-Band windows whose `ps_cap * tile_b` fits inside available CMA window!
    rem_tiles = total_tiles
    pl_cur = pl_lm_base
    tot_w = 0
    tot_t = 0
    while rem_tiles > 0:
        # Solve max window size `w` such that `ceil(w*(0.5 + swing_ratio/2)) <= max_ps_cap`
        w_max = max(4, int(max_ps_cap / (0.5 + swing_ratio / 2.0 + 0.05)))
        nt = min(rem_tiles, w_max)
        extra = max(1, int(math.ceil(nt * swing_ratio / 2.0)))
        ps_cap = min(nt, (nt + 1) // 2 + extra)
        pl_cap = min(nt, (nt + 1) // 2 + extra)
        pb.gemv_swing(
            GEMV_OP_ARGMAX, g_d, batch, 0,
            tile_rq=tile_rq, num_tiles=nt, ps_cap=ps_cap, pl_cap=pl_cap,
            tile_bytes=tile_b, en_ps=True, ps_base_addr=ps_base + 0x80_0000,
            en_pl=True, pl_base_addr=pl_cur, dst_bank=0, dst_base_off=0,
        )
        pl_cur += _align16k(pl_cap * tile_b)
        tot_w += nt * tile_b
        tot_t += nt
        rem_tiles -= nt

    return pb.descs, tot_w, tot_t


def read_ina220_rails() -> Tuple[Dict[str, Dict[str, float]], float, float]:
    from pynq import get_rails

    rails = get_rails()
    snap = {}
    tot_p = 0.0
    tot_va = 0.0
    for name, r in rails.items():
        v = float(r.voltage.value)
        c = float(r.current.value)
        p = float(r.power.value)
        va = v * c
        snap[name] = {"V": v, "A": c, "W": p, "VA": va}
        tot_p += p
        tot_va += va
    return snap, tot_p, tot_va


def measure_power_profile(label: str, duration_s: float, worker_fn=None) -> Dict[str, object]:
    """
    Samples live RFSoC 4x2 INA220 hardware power rails directly from Linux sysfs
    (`/sys/class/hwmon/hwmon0..8`, 2 ms startup, zero `import pynq` delay, zero GIL!)
    CONCURRENTLY while the main process drives `worker_fn()` back-to-back!
    """
    import subprocess

    sampler_code = (
        "import glob, json, os, time\n"
        "ADDR_MAP = {\n"
        "  '0-0040': 'VCCp0V85', '0-0041': 'VCCp3V3', '0-0042': 'VCCp1V8',\n"
        "  '0-0043': 'VDAC_AVCC', '0-0044': 'VADC_AVCC', '0-0045': 'VADC_AVCCAUX',\n"
        "  '0-0046': 'VDAC_AVCCAUX', '0-0047': 'VDAC_AVTT', '0-0048': 'VCCpSYZYGY_VIO',\n"
        "}\n"
        "devs = []\n"
        "for d in sorted(glob.glob('/sys/class/hwmon/hwmon*')):\n"
        "    dev = os.path.basename(os.path.realpath(os.path.join(d, 'device')))\n"
        "    if dev in ADDR_MAP:\n"
        "        devs.append((ADDR_MAP[dev], d))\n"
        "time.sleep(0.25)\n"
        "out = []\n"
        f"t_end = time.monotonic() + {duration_s:.3f}\n"
        "while time.monotonic() < t_end:\n"
        "    snap = {}; tot_p = 0.0; tot_va = 0.0\n"
        "    for name, d in devs:\n"
        "        v = int(open(d + '/in1_input').read()) * 1e-3\n"
        "        c = int(open(d + '/curr1_input').read()) * 1e-3\n"
        "        p = int(open(d + '/power1_input').read()) * 1e-6\n"
        "        va = v * c; snap[name] = va; tot_p += p; tot_va += va\n"
        "    out.append({'tot_va': tot_va, 'tot_p': tot_p, 'rails': snap})\n"
        "    time.sleep(0.05)\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", sampler_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    iters = 0
    # Keep driving hardware continuously until child sampler process exits!
    if worker_fn is not None:
        while proc.poll() is None:
            worker_fn()
            iters += 1
    stdout, stderr = proc.communicate(timeout=20.0)
    if proc.returncode != 0:
        raise RuntimeError(f"INA220 sampler failed: {stderr}")
    rows = json.loads(stdout.strip().splitlines()[-1])
    samples_va = [r["tot_va"] for r in rows]
    samples_p = [r["tot_p"] for r in rows]
    rail_va_accum: Dict[str, List[float]] = {}
    for r in rows:
        for k, v in r["rails"].items():
            rail_va_accum.setdefault(k, []).append(v)

    rail_avg = {k: round(float(np.mean(v)), 4) for k, v in sorted(rail_va_accum.items())}
    res = {
        "label": label,
        "samples": len(samples_va),
        "iters": iters,
        "avg_total_va_w": round(float(np.mean(samples_va)), 3),
        "peak_total_va_w": round(float(np.max(samples_va)), 3),
        "avg_reported_w": round(float(np.mean(samples_p)), 3),
        "rails_avg_va_w": rail_avg,
    }
    print(
        f"  [INA220 {label:<18s}] avg={res['avg_total_va_w']:5.3f} W (peak={res['peak_total_va_w']:5.3f} W) | "
        f"0V85={rail_avg.get('VCCp0V85',0):.3f}W 1V8={rail_avg.get('VCCp1V8',0):.3f}W 3V3={rail_avg.get('VCCp3V3',0):.3f}W (n={len(samples_va)}, iters={iters})"
    )
    return res


def benchmark_model_on_silicon(
    mmio,
    spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    clock_mhz: float,
    ctx_len: int,
    batch: int,
    n_tokens: int = 3,
    include_lm_head: bool = True,
    pl_ratio: float = 0.5,
) -> Tuple[Dict[str, object], List[Tuple[np.ndarray, int]]]:
    """
    Executes EVERY layer + lm_head of `spec` on REAL RFSoC 4x2 hardware and measures
    both exact hardware cycle-counter tok/s AND real end-to-end Python wall-clock tok/s!
    """
    # Place KV ring cleanly in PS [0x10_0000..0x20_0000) & PL [0xC000_0000..0xF000_0000)
    kv_ps_base = ps_base + 0x10_0000
    kv_pl_base = 0xC000_0000

    # Pre-compile layer programs (representative sliding vs full vs kv_shared layers)
    n_layers = spec["layers"]
    n_full = spec["full_layers"]
    n_shared = spec["kv_shared_layers"]

    layer_progs = []
    tot_ps_w = 0
    tot_pl_w = 0
    pl_cursor = 0x0020_0000  # Start PL weights at 2 MiB (well away from 0)
    for l_idx in range(n_layers):
        is_full = (l_idx >= n_layers - n_full) if n_full < n_layers else True
        is_shared = (l_idx >= n_layers - n_shared) if n_shared > 0 else False
        descs, ps_b, pl_b = compile_layer_program(
            spec,
            ps_base=ps_base,
            ps_window_bytes=ps_window_bytes,
            pl_layer_base=pl_cursor,
            kv_ps_base=kv_ps_base,
            kv_pl_base=kv_pl_base,
            ctx_len=ctx_len,
            batch=batch,
            is_full_layer=is_full,
            is_kv_shared=is_shared,
            pl_ratio=pl_ratio,
        )
        layer_progs.append(descs)
        tot_ps_w += ps_b
        tot_pl_w += pl_b
        pl_cursor += _align16k(pl_b)
        if pl_cursor > 0xA000_0000:  # stay safely below 2.5 GiB PL KV arena
            pl_cursor = 0x0020_0000

    lm_descs, lm_ps_b, lm_pl_b = compile_lm_head_program(
        spec, ps_base, ps_window_bytes, pl_lm_base=0x9000_0000, batch=batch, pl_ratio=pl_ratio
    )
    if include_lm_head:
        tot_ps_w += lm_ps_b
        tot_pl_w += lm_pl_b

    # Pack as many layers as fit in DESC_BRAM (2048 descriptors) per HW kick to match real driver batching!
    batches_of_descs: List[List[List[int]]] = []
    cur: List[List[int]] = []
    for lp in layer_progs:
        if len(cur) + len(lp) > 2000:
            batches_of_descs.append(cur)
            cur = []
        cur.extend(lp)
    if include_lm_head:
        if len(cur) + len(lm_descs) > 2000:
            batches_of_descs.append(cur)
            cur = []
        cur.extend(lm_descs)
    if cur:
        batches_of_descs.append(cur)

    # Pre-pack descriptor arrays once (mirrors production driver where static descriptors are pre-compiled!)
    packed_batches: List[Tuple[np.ndarray, int]] = [(pack_descs_u32(bd), len(bd)) for bd in batches_of_descs]
    resident = (len(packed_batches) == 1)

    # Seed IO_BRAM activation beat 0..d_beats*batch to clean valid BF16 values (0x3C00 = 0.0078)
    d_beats = spec["d_model"] // 4
    seed_word = 0x3C00_3C00_3C00_3C00
    for i in range(min(4096, d_beats * batch)):
        write_io64(mmio, i, seed_word)

    # Warmup 2 tokens (loads DESC_BRAM for resident single-kick models & settles PS DDR4 writeback!)
    for _w in range(2):
        for arr_u32, n_d in packed_batches:
            run_descs(mmio, arr_u32, n_d, timeout_s=15.0, load_bram=(_w == 0 or not resident))

    # Timed runs (if model fits in 1 DESC_BRAM kick <= 2000 descs, zero BRAM reload needed per token!)
    hw_cycles_list = []
    wall_s_list = []
    for _ in range(n_tokens):
        tot_cyc = 0
        t0 = time.monotonic()
        for arr_u32, n_d in packed_batches:
            c, _ = run_descs(mmio, arr_u32, n_d, timeout_s=15.0, load_bram=(not resident))
            tot_cyc += c
        wall_s = time.monotonic() - t0
        hw_cycles_list.append(tot_cyc)
        wall_s_list.append(wall_s)

    avg_cyc = float(np.mean(hw_cycles_list))
    avg_wall_s = float(np.mean(wall_s_list))
    hw_s = avg_cyc / (clock_mhz * 1e6)
    hw_tok_s = batch / hw_s
    wall_tok_s = batch / avg_wall_s
    tot_w_bytes = tot_ps_w + tot_pl_w
    eff_bw_gbs = (tot_w_bytes / hw_s) / 1e9
    eff_mbu_pct = 100.0 * eff_bw_gbs / 38.4

    res = {
        "model": spec["name"],
        "ctx_len": ctx_len,
        "batch": batch,
        "include_lm_head": include_lm_head,
        "hw_kicks_per_step": len(batches_of_descs),
        "total_descs": sum(len(x) for x in batches_of_descs),
        "weight_bytes_total": tot_w_bytes,
        "weight_bytes_ps": tot_ps_w,
        "weight_bytes_pl": tot_pl_w,
        "avg_cycles": round(avg_cyc, 1),
        "hw_ms_per_step": round(hw_s * 1000.0, 2),
        "wall_ms_per_step": round(avg_wall_s * 1000.0, 2),
        "hw_pos_per_s": round(hw_tok_s, 2),
        "wall_pos_per_s": round(wall_tok_s, 2),
        "eff_weight_bw_gbs": round(eff_bw_gbs, 2),
        "eff_weight_mbu_pct": round(eff_mbu_pct, 1),
    }
    print(
        f"  [LIVE SILICON] {spec['name']:<12s} B={batch} ctx={ctx_len:4d} lm={int(include_lm_head)} | "
        f"W={tot_w_bytes/1e9:4.2f} GB | hw={hw_s*1e3:6.2f} ms ({hw_tok_s:6.2f} pos/s) | "
        f"wall={avg_wall_s*1e3:6.2f} ms ({wall_tok_s:6.2f} pos/s) | eff_BW={eff_bw_gbs:5.2f} GB/s ({eff_mbu_pct:4.1f}%)"
    )
    return res, packed_batches


def run_swing_bitexact_silicon(mmio, vec_path: Path, ps_buf: np.ndarray, ps_base: int, pl_base: int) -> Dict[str, object]:
    """
    Verifies OP_GEMV_SWING bit-exact on REAL RFSoC 4x2 silicon against Rust golden vectors:
      - SWING_5A: B=2 PROJ_BF16 canonical URAM parity vs Static OP_GEMV_RUN (0 mismatches!)
      - SWING_5B: B=4 ARGMAX global parity vs Rust golden `am_exp_vec[0..3]` (0 mismatches!)
      - SWING_5C / 5D: Extreme asymmetric caps (ps_cap=2/pl_cap=6 & ps_cap=6/pl_cap=2, 0 mismatches!)
    """
    toks = iter(vec_path.read_text().split())
    # Skip TP2_BLOCK
    kw = next(toks); assert kw == "TP2_BLOCK"
    d_beats = int(next(toks)); _ = int(next(toks)); ps_col_b = int(next(toks))
    _ = int(next(toks)); pl_col_b = int(next(toks))
    _ = int(next(toks)); ps_row_b = int(next(toks))
    _ = int(next(toks)); pl_row_b = int(next(toks))
    for _ in range(3 + d_beats * 3 + (ps_col_b + pl_col_b + ps_row_b + pl_row_b) // 8):
        next(toks)
    # Read DUAL_ARGMAX
    kw = next(toks); assert kw == "DUAL_ARGMAX"
    am_exp_s = int(next(toks)); ps_lm_b = int(next(toks)); pl_lm_b = int(next(toks))
    acts = [int(next(toks), 16) for _ in range(4 * d_beats)]
    ps_lm = [int(next(toks), 16) for _ in range(ps_lm_b // 8)]
    pl_lm = [int(next(toks), 16) for _ in range(pl_lm_b // 8)]
    am_exp = [int(next(toks), 16) for _ in range(4)]

    # Reconstruct all 8 linear tiles (each 33 beats x 8 u64 words = 264 u64 = 2,112 B)
    sw_tile_beats = 33
    sw_tile_bytes = 2112
    lin_tiles = [[0] * (sw_tile_beats * 8) for _ in range(8)]
    for ti in range(4):
        for bi in range(sw_tile_beats):
            sb = ti * sw_tile_beats + bi
            for p in range(4):
                for w in range(2):
                    lin_tiles[ti][bi * 8 + p * 2 + w] = ps_lm[(p * 132 * 2) + sb * 2 + w]
    for ti in range(4, 8):
        for bi in range(sw_tile_beats):
            sb = (ti - 4) * sw_tile_beats + bi
            for w in range(8):
                lin_tiles[ti][bi * 8 + w] = pl_lm[sb * 8 + w]

    # Write PS forward tiles [0..5] individually striped (sub_bytes=33*16=528 B/port) at ps_base + 0x14_0000
    ps_sw_off = 0x14_0000
    for ti in range(6):
        for bi in range(sw_tile_beats):
            for p in range(4):
                for w in range(2):
                    idx = (ps_sw_off + ti * sw_tile_bytes + p * 528 + bi * 16 + w * 8) // 8
                    ps_buf[idx] = lin_tiles[ti][bi * 8 + p * 2 + w]
    ps_buf.flush()

    # Write PL reverse tiles [7..2] linear at pl_base + 0x14_0000
    from pynq import MMIO
    pl_win = MMIO(PL_HOST_WINDOW + pl_base + 0x14_0000, 0x10000)
    for ti in range(6):
        src_t = 7 - ti
        for bi in range(sw_tile_beats):
            for w in range(8):
                val = lin_tiles[src_t][bi * 8 + w]
                off = ti * sw_tile_bytes + bi * 64 + w * 8
                pl_win.write(off, val & 0xFFFF_FFFF)
                pl_win.write(off + 4, (val >> 32) & 0xFFFF_FFFF)

    # Load activations into Bank 0 & both GEMV cores + compute golden B=2 PROJ_BF16 via Static OP_GEMV_RUN
    for i, v in enumerate(acts):
        write_io64(mmio, i, v)
    pb = SllmProgramBuilder()
    pb.copy_io_to_uram(0, 0, 0, 4 * d_beats)
    for t in range(4):
        pb.gemv_load_act(True, True, 0, t * d_beats, 2, slot=t)
    pb.gemv_run(
        GEMV_OP_PROJ_BF16, 2, 2, am_exp_s,
        True, 16, ps_base + 0xC_0000, ps_lm_b, 2, 0,
        True, 16, pl_base + 0xC_0000, pl_lm_b, 3, 0,
    )
    pb.copy_uram_to_io(2, 0, 0, 32)
    pb.copy_uram_to_io(3, 0, 32, 32)
    run_descs(mmio, pack_descs_u32(pb.descs), len(pb.descs))
    gold_proj = [read_io64(mmio, i) for i in range(64)]

    out: Dict[str, object] = {}

    def _run_proj_case(name: str, ps_cap: int, pl_cap: int) -> None:
        pb2 = SllmProgramBuilder()
        pb2.gemv_swing(
            GEMV_OP_PROJ_BF16, 2, 2, am_exp_s,
            tile_rq=4, num_tiles=8, ps_cap=ps_cap, pl_cap=pl_cap, tile_bytes=sw_tile_bytes,
            en_ps=True, ps_base_addr=ps_base + ps_sw_off,
            en_pl=True, pl_base_addr=pl_base + 0x14_0000,
            dst_bank=3, dst_base_off=0,
        )
        pb2.copy_uram_to_io(3, 0, 0, 64)
        cyc, _ = run_descs(mmio, pack_descs_u32(pb2.descs), len(pb2.descs))
        stats = mmio.read(REG_SWING_STATS)
        ps_c, pl_c = stats & 0x3FF, (stats >> 16) & 0x3FF
        mm = sum(1 for i in range(64) if read_io64(mmio, i) != gold_proj[i])
        if ps_c + pl_c != 8:
            mm += 1
        out[name] = {"cycles": cyc, "ps_tiles": ps_c, "pl_tiles": pl_c, "mismatches": mm}
        print(f"  [LIVE SILICON SWING] {name:<18s} cyc={cyc:5d} ps={ps_c} pl={pl_c} mm={mm}")
        assert mm == 0, f"{name} failed with {mm} mismatches!"

    _run_proj_case("SWING_5A_B2_PROJ", 6, 6)
    _run_proj_case("SWING_5C_ASYM_2_6", 2, 6)
    _run_proj_case("SWING_5D_ASYM_6_2", 6, 2)

    pb_am = SllmProgramBuilder()
    pb_am.gemv_swing(
        GEMV_OP_ARGMAX, 2, 4, am_exp_s,
        tile_rq=4, num_tiles=8, ps_cap=6, pl_cap=6, tile_bytes=sw_tile_bytes,
        en_ps=True, ps_base_addr=ps_base + ps_sw_off,
        en_pl=True, pl_base_addr=pl_base + 0x14_0000,
    )
    cyc, _ = run_descs(mmio, pack_descs_u32(pb_am.descs), len(pb_am.descs))
    stats = mmio.read(REG_SWING_STATS)
    ps_c, pl_c = stats & 0x3FF, (stats >> 16) & 0x3FF
    mm = sum(1 for t in range(4) if read_io64(mmio, t) != am_exp[t])
    if ps_c + pl_c != 8:
        mm += 1
    out["SWING_5B_B4_ARGMAX"] = {"cycles": cyc, "ps_tiles": ps_c, "pl_tiles": pl_c, "mismatches": mm}
    print(f"  [LIVE SILICON SWING] {'SWING_5B_B4_ARGMAX':<18s} cyc={cyc:5d} ps={ps_c} pl={pl_c} mm={mm}")
    assert mm == 0, f"SWING_5B_B4_ARGMAX failed with {mm} mismatches!"
    return out


def run_swing_arm_contention_ablation(
    mmio,
    llama_spec: Dict,
    ps_base: int,
    ps_window_bytes: int,
    clock_mhz: float,
    swing_ratio: float = 0.30,
    n_tokens: int = 3,
) -> Dict[str, object]:
    """
    Live RFSoC 4x2 head-to-head ablation on full 32-layer LLaMA-3-8B (B=1, ctx=32, lm=1):
      Static 50/50 (`OP_GEMV_RUN`) vs Double-Ended Swing-Band (`OP_GEMV_SWING`, 30% overlap)
      under BOTH (a) Idle ARM Cortex-A53 Linux AND (b) Active 4-core Cortex-A53 PS-DDR4 contention!
    """
    import subprocess

    kv_ps_base = ps_base + 0x10_0000
    kv_pl_base = 0xC000_0000

    # 1. Build Static 50/50 program
    static_res_idle, static_batches = benchmark_model_on_silicon(
        mmio, llama_spec, ps_base, ps_window_bytes, clock_mhz,
        ctx_len=32, batch=1, n_tokens=n_tokens, include_lm_head=True, pl_ratio=0.50,
    )

    def _build_swing_batches(sr: float):
        descs_all: List[List[int]] = []
        tw, tt = 0, 0
        pc = 0x0020_0000
        for _ in range(llama_spec["layers"]):
            ld, wb, nt = compile_swing_layer_program(
                llama_spec, ps_base, ps_window_bytes, pc, kv_ps_base, kv_pl_base,
                ctx_len=32, batch=1, swing_ratio=sr,
            )
            descs_all.extend(ld)
            tw += wb
            tt += nt
            pc += _align16k(int(wb * (0.5 + sr / 2.0)))
            if pc > 0x9000_0000:
                pc = 0x0020_0000
        lm_d, lm_w, lm_t = compile_swing_lm_head_program(
            llama_spec, ps_base, ps_window_bytes, pl_lm_base=0x9000_0000, batch=1, swing_ratio=sr
        )
        descs_all.extend(lm_d)
        tw += lm_w
        tt += lm_t
        batches_out: List[Tuple[np.ndarray, int]] = []
        for i in range(0, len(descs_all), 2000):
            chunk = descs_all[i : i + 2000]
            batches_out.append((pack_descs_u32(chunk), len(chunk)))
        return batches_out, tw, tt

    sw_batches, tot_w, tot_tiles = _build_swing_batches(swing_ratio)
    sw50_batches, _, _ = _build_swing_batches(0.50)

    def _bench_batches(batches, is_swing: bool, label: str) -> Dict[str, object]:
        res_flag = (len(batches) == 1)
        for arr, nd in batches:
            run_descs(mmio, arr, nd, timeout_s=20.0, load_bram=True)
        cycs, walls, ps_ts, pl_ts = [], [], [], []
        for _ in range(n_tokens):
            tc, tps, tpl = 0, 0, 0
            t0 = time.monotonic()
            for arr, nd in batches:
                c, _ = run_descs(mmio, arr, nd, timeout_s=20.0, load_bram=(not res_flag))
                tc += c
                if is_swing:
                    tps += mmio.read(REG_SWING_TOTAL_PS)
                    tpl += mmio.read(REG_SWING_TOTAL_PL)
            walls.append(time.monotonic() - t0)
            cycs.append(tc)
            ps_ts.append(tps)
            pl_ts.append(tpl)
        avg_c = float(np.mean(cycs))
        hw_s = avg_c / (clock_mhz * 1e6)
        tok_s = 1.0 / hw_s
        wall_tok_s = 1.0 / float(np.mean(walls))
        eff_bw = (tot_w / hw_s) / 1e9
        ps_avg = round(float(np.mean(ps_ts)), 1) if is_swing else 0.0
        pl_avg = round(float(np.mean(pl_ts)), 1) if is_swing else 0.0
        pl_pct = (100.0 * pl_avg / max(1.0, ps_avg + pl_avg)) if is_swing else 50.0
        row = {
            "label": label,
            "hw_ms": round(hw_s * 1e3, 2),
            "hw_tok_s": round(tok_s, 2),
            "wall_tok_s": round(wall_tok_s, 2),
            "eff_bw_gbs": round(eff_bw, 2),
            "swing_ps_tiles": ps_avg,
            "swing_pl_tiles": pl_avg,
            "pl_share_pct": round(pl_pct, 1),
        }
        print(
            f"  [ABLATION {label:<26s}] hw={row['hw_ms']:6.2f} ms ({row['hw_tok_s']:5.2f} tok/s) | "
            f"BW={row['eff_bw_gbs']:5.2f} GB/s | PS={ps_avg:6.1f} PL={pl_avg:6.1f} ({pl_pct:4.1f}% PL)"
        )
        return row

    swing_idle = _bench_batches(sw_batches, True, "swing_30_idle")
    swing50_idle = _bench_batches(sw50_batches, True, "swing_50_idle")

    # 3. Spawn 4 Cortex-A53 PS-DDR4 memory-bandwidth stressors (continuous 64 MiB DRAM memcpy/sum!)
    stress_code = (
        "import numpy as np\n"
        "a = np.ones(16 * 1024 * 1024, dtype=np.uint32)\n"  # 64 MiB >> 1 MiB L2 cache!
        "b = np.empty_like(a)\n"
        "while True:\n"
        "    np.copyto(b, a)\n"
        "    a[0] = b[-1] + 1\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", stress_code]) for _ in range(4)]
    try:
        time.sleep(0.8)  # let all 4 ARM cores hit steady-state PS DDR4 saturation
        static_stress = _bench_batches(static_batches, False, "static_50_50_arm_stress")
        swing_stress = _bench_batches(sw_batches, True, "swing_30_arm_stress")
        swing50_stress = _bench_batches(sw50_batches, True, "swing_50_arm_stress")
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=3.0)
            except Exception:
                p.kill()

    return {
        "swing_ratio": swing_ratio,
        "total_tiles_per_token": tot_tiles,
        "static_50_50_idle": {
            "hw_ms": static_res_idle["hw_ms_per_step"],
            "hw_tok_s": static_res_idle["hw_pos_per_s"],
            "wall_tok_s": static_res_idle["wall_pos_per_s"],
            "eff_bw_gbs": static_res_idle["eff_weight_bw_gbs"],
        },
        "swing_30_idle": swing_idle,
        "swing_50_idle": swing50_idle,
        "static_50_50_arm_stress": static_stress,
        "swing_30_arm_stress": swing_stress,
        "swing_50_arm_stress": swing50_stress,
        "idle_speedup_pct": round(100.0 * (swing_idle["hw_tok_s"] / static_res_idle["hw_pos_per_s"] - 1.0), 2),
        "stress_speedup_pct": round(100.0 * (swing_stress["hw_tok_s"] / static_stress["hw_tok_s"] - 1.0), 2),
        "stress_speedup_50_pct": round(100.0 * (swing50_stress["hw_tok_s"] / static_stress["hw_tok_s"] - 1.0), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM Live RFSoC 4x2 Silicon Verification & Benchmark Suite")
    ap.add_argument("--bitstream", type=Path, required=True)
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--clock-mhz", type=float, default=300.0)
    ap.add_argument("--ps-cma-mb", type=int, default=72)
    ap.add_argument("--ps-btt-log2", type=int, default=14)
    ap.add_argument("--ps-arlen", type=int, default=63)
    ap.add_argument("--pl-arlen", type=int, default=63)
    ap.add_argument("--max-out", type=int, default=16)
    ap.add_argument("--pl-ratio", type=float, default=0.495, help="PL weight share for static asymmetric balancing")
    ap.add_argument("--swing-ratio", type=float, default=0.30, help="Swing-Band overlap fraction for dynamic load-balancing ablation")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    from pynq import MMIO, Overlay, allocate

    print(f"=== Loading {args.bitstream} ===")
    ol = Overlay(str(args.bitstream))
    mmio = MMIO(0xA000_0000, 0x20000)
    ver = mmio.read(REG_VERSION)
    assert ver in SLLM_MAGICS, f"Bad version 0x{ver:08x}"
    st = mmio.read(REG_STATUS)
    t_cal = time.monotonic()
    while not (st & (1 << 4)) and (time.monotonic() - t_cal) < 5.0:
        time.sleep(0.01)
        st = mmio.read(REG_STATUS)
    assert (st & (1 << 4)) != 0, f"PL DDR4 MIG calibration incomplete (STATUS=0x{st:08x})"
    print(f"VERSION=0x{ver:08x} ('SLL1'), CAPS=0x{mmio.read(REG_CAPS):08x}, STATUS=0x{st:08x} (calib OK)")

    # Allocate 64 MiB PS CMA buffer (256 KiB aligned inside)
    n_bytes = args.ps_cma_mb * 1024 * 1024
    ps_raw = allocate(shape=((n_bytes + 524288) // 8,), dtype=np.uint64)
    raw_base = int(ps_raw.physical_address)
    ps_base = (raw_base + 0x3FFFF) & ~0x3FFFF
    u64_off = (ps_base - raw_base) // 8
    ps_view = ps_raw[u64_off : u64_off + n_bytes // 8]
    # Populate PS weight buffer with realistic pseudo-random non-zero W4/BF16 values
    # (50% bit-toggle activity for honest silicon dynamic power measurement; Part 1 overwrites its own golden slices!)
    rng_u64 = (
        (np.arange(ps_view.size, dtype=np.uint64) * np.uint64(0x9E37_79B9_7F4A_7C15))
        ^ np.uint64(0x3B5A_3C71_3D92_3E13)
    )
    ps_view[:] = rng_u64
    ps_raw.flush()

    report: Dict[str, object] = {
        "bitstream": str(args.bitstream),
        "clock_mhz": args.clock_mhz,
        "ps_cfg": {"btt_log2": args.ps_btt_log2, "ps_arlen": args.ps_arlen, "pl_arlen": args.pl_arlen, "max_out": args.max_out},
        "ps_cma_phys_base": f"0x{ps_base:010x}",
        "ps_cma_mb": args.ps_cma_mb,
    }

    print("\n=== Part 1: Bit-Exact Rust Golden Silicon Parity (4/4 SoC Tests) ===")
    report["bitexact_silicon"] = run_bitexact_silicon_vectors(mmio, args.vectors, ps_view, ps_base, 0x8000_0000)
    hw_caps = mmio.read(REG_CAPS)
    report["hw_caps"] = f"0x{hw_caps:08x}"
    report["pl_ratio"] = args.pl_ratio
    if hw_caps & 0x100:
        print("\n=== Part 1B: Bit-Exact Swing-Band Work-Stealing Silicon Parity (4/4 Tests) ===")
        report["bitexact_swing_silicon"] = run_swing_bitexact_silicon(mmio, args.vectors, ps_view, ps_base, 0x8000_0000)

    # Apply requested PS/PL transport config & settle PS DDR4 writeback before timed benchmarks
    mmio.write(REG_PS_CFG, (args.ps_btt_log2 & 0x1F) | ((args.ps_arlen & 0xFF) << 8) | ((args.max_out & 0x1F) << 16))
    mmio.write(REG_PL_CFG, (args.pl_arlen & 0xFF) | ((args.max_out & 0x1F) << 8))
    ps_hi_w = 1 if (ps_base >> 32) == 0x8 else 0
    warm_bw = pack_descs_u32([[5 | ((0x03 | (ps_hi_w << 7)) << 4), ps_base & 0xFFFF_FFFF, n_bytes, 0, n_bytes, 0, 0, 0]])
    for _ in range(4):
        run_descs(mmio, warm_bw, 1, load_bram=True)
    time.sleep(0.5)

    print("\n=== Part 2: Live On-Silicon Real-Scale Transformer Decode Benchmarks ===")
    bench_rows = []
    llama_b1_batches = None
    llama_b4_batches = None

    # 2A. LLaMA-3-8B: B=1 across ctx=32, 512, 2048, 4096 (both with & without lm_head at ctx=32), plus B=2, B=4!
    llama = MODEL_SPECS[0]
    for ctx in (32, 512, 2048, 4096):
        r, batches = benchmark_model_on_silicon(mmio, llama, ps_base, n_bytes, args.clock_mhz, ctx_len=ctx, batch=1, n_tokens=3, include_lm_head=True, pl_ratio=args.pl_ratio)
        bench_rows.append(r)
        if ctx == 32:
            llama_b1_batches = batches
    # Also LLaMA-3-8B transformer-body only (without lm_head, for apples-to-apples layer comparison)
    r, _ = benchmark_model_on_silicon(mmio, llama, ps_base, n_bytes, args.clock_mhz, ctx_len=32, batch=1, n_tokens=3, include_lm_head=False, pl_ratio=args.pl_ratio)
    bench_rows.append(r)
    # LLaMA-3-8B batched speculative verify B=2, B=4
    for b in (2, 4):
        r, batches = benchmark_model_on_silicon(mmio, llama, ps_base, n_bytes, args.clock_mhz, ctx_len=32, batch=b, n_tokens=3, include_lm_head=True, pl_ratio=args.pl_ratio)
        bench_rows.append(r)
        if b == 4:
            llama_b4_batches = batches

    # 2B. Gemma 4 E4B (B=1, B=4), Gemma 4 E2B (B=1, B=4), Gemma 3 1B (B=1), Gemma 3 270M (B=1)
    for spec in MODEL_SPECS[1:]:
        r, _ = benchmark_model_on_silicon(mmio, spec, ps_base, n_bytes, args.clock_mhz, ctx_len=32, batch=1, n_tokens=3, include_lm_head=True, pl_ratio=args.pl_ratio)
        bench_rows.append(r)
        if spec["name"] in ("Gemma-4-E4B", "Gemma-4-E2B"):
            r, _ = benchmark_model_on_silicon(mmio, spec, ps_base, n_bytes, args.clock_mhz, ctx_len=32, batch=4, n_tokens=3, include_lm_head=True, pl_ratio=args.pl_ratio)
            bench_rows.append(r)

    report["live_model_benchmarks"] = bench_rows

    if hw_caps & 0x100:
        print("\n=== Part 2C: Live LLaMA-3-8B Static 50/50 vs Double-Ended Swing-Band (Idle & ARM Contention) ===")
        report["swing_band_ablation"] = run_swing_arm_contention_ablation(
            mmio, llama, ps_base, n_bytes, args.clock_mhz, swing_ratio=args.swing_ratio, n_tokens=3
        )

    print("\n=== Part 3: Live RFSoC 4x2 INA220 9-Rail Power Profiling ===")
    pwr = {}
    time.sleep(0.4)
    pwr["idle"] = measure_power_profile("idle", 1.5, worker_fn=None)

    # Dual-DDR4 sustained streaming worker (64 MiB PS + 64 MiB PL per iter, resident in DESC_BRAM!)
    ps_hi = 1 if (ps_base >> 32) == 0x8 else 0
    bw_arr = pack_descs_u32([[5 | ((0x03 | (ps_hi << 7)) << 4), ps_base & 0xFFFF_FFFF, n_bytes, 0, n_bytes, 0, 0, 0]])
    run_descs(mmio, bw_arr, 1, load_bram=True)
    pwr["dual_ddr_bw"] = measure_power_profile("dual_ddr_bw", 2.5, worker_fn=lambda: run_descs(mmio, bw_arr, 1, load_bram=False))

    b1_res = (len(llama_b1_batches) == 1)
    if b1_res:
        run_descs(mmio, llama_b1_batches[0][0], llama_b1_batches[0][1], load_bram=True)

    def _run_llama_b1():
        for arr_u32, n_d in llama_b1_batches:
            run_descs(mmio, arr_u32, n_d, load_bram=(not b1_res))

    pwr["llama3_b1_decode"] = measure_power_profile("llama3_b1_decode", 3.0, worker_fn=_run_llama_b1)

    b4_res = (len(llama_b4_batches) == 1)
    if b4_res:
        run_descs(mmio, llama_b4_batches[0][0], llama_b4_batches[0][1], load_bram=True)

    def _run_llama_b4():
        for arr_u32, n_d in llama_b4_batches:
            run_descs(mmio, arr_u32, n_d, load_bram=(not b4_res))

    pwr["llama3_b4_spec"] = measure_power_profile("llama3_b4_spec", 3.0, worker_fn=_run_llama_b4)
    report["live_ina220_power"] = pwr

    ps_raw.freebuffer()
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nPASS ALL LIVE RFSoC 4x2 SILICON TESTS! Saved {args.out_json}")


if __name__ == "__main__":
    main()
