#!/usr/bin/env python3
"""
SLLM ("SLL1") RFSoC 4x2 Runtime & Dual-DDR4 Descriptor Compiler.

Drives the single shared `sllm_rfsoc4x2.bit` bitstream on AMD RFSoC 4x2 across
converted W4-g128 E6M10 checkpoints:
  - Llama 3 8B / Mistral 7B v0.3 / Mistral Nemo 12B (SwiGLU, eps=1e-5, 4K KV)
  - Qwen 3 4B / 8B (QK-norm, SwiGLU, eps=1e-6, tied/untied lm_head)
  - Gemma 4 E2B / E4B (hd=256/512, GeGLU, v_norm, p-RoPE, kv_shared, Bank-3 PLE)

Supports greedy (`ARGMAX`) and `TOPK64` decoding, 2 MiB hugepage PS weight placement
with ARM DCache cleaning (`dcache_clean.c`), streaming PL weight loads, and optional
HTTP Range PLE streaming (`--ple-url`).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import mmap
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from sllm_plan import maxe_cover

# Hardware Register Map (matching rtl/sllm_fabric.v)
REG_CTRL = 0x00000
REG_STATUS = 0x00004
REG_VERSION = 0x00008
REG_CAPS = 0x0000C
REG_DESC_COUNT = 0x00010
REG_CYCLES_LO = 0x00014
REG_CYCLES_HI = 0x00018
REG_PS_CFG = 0x0001C
REG_PL_CFG = 0x00020
REG_PS_AR_CNT = 0x00024
REG_PS_R_CNT = 0x00028
REG_PS_STALL_CNT = 0x0002C
REG_PL_AR_CNT = 0x00030
REG_PL_R_CNT = 0x00034
REG_PL_STALL_CNT = 0x00038
REG_BENCH_CSUM_LO = 0x0003C
REG_BENCH_CSUM_HI = 0x00040
REG_FSM_PC_DBG = 0x00044
REG_SWING_STATS = 0x00048
REG_SWING_TOTAL_PS = 0x0004C
REG_SWING_TOTAL_PL = 0x00050
REG_POS = 0x00054  # decode position: the attention lane's KV length and append slot

IO_BRAM_BASE = 0x08000     # 4096 x 64b = 32 KiB
DESC_BRAM_BASE = 0x10000   # 2048 x 256b = 64 KiB
MAX_DESCS = 2048
URAM_BANK_BEATS = 32768    # 256 KiB per bank x 4 banks = 1 MiB

SLLM_MAGIC = 0x534C_4C31   # "SLL1"
SLLM_MAGICS = (0x534C_4C31, 0x5353_4C31)  # "SLL1" / "SSL1" (compatible with prebuilt v1.0.0 bitstream)
PL_HOST_WINDOW = 0x5_0000_0000

# Micro-opcodes
OP_COPY_IO = 0
OP_GEMV_LOAD_ACT = 1
OP_GEMV_RUN = 2
OP_VEC_NORM = 3
OP_GQA_ROPE = 4
DESC_WAIT = 1 << 15  # dw0 bit 15: wait until the attention lane is empty
DESC_MERGE_FIRST, DESC_MERGE_LAST = 1 << 12, 1 << 13  # lm_head ARGMAX/TOPK64: start / emit the merge
OP_BW_BENCH = 5
OP_GEMV_SWING = 6

# Kernel sub-opcodes
GEMV_OP_LOAD_ACT = 0
GEMV_OP_PROJ_BF16 = 1
GEMV_OP_ARGMAX = 3
GEMV_OP_TOPK64 = 4

NORM_MODE_RMSNORM = 0
NORM_MODE_GEGLU = 1
NORM_MODE_SWIGLU = 2
NORM_MODE_RESADD = 3
NORM_MODE_RESADD_POST_SCALE = 4
NORM_MODE_SCAN = 5  # copies `a` and folds its exponents into the max-exponent register
NORM_MAXE_RESET = 1 << 26  # w0: clear the max-exponent register before the op


def f32_to_bf16_u16_scalar(v: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16) & 0xFFFF


def compute_inv_d_params(d: int) -> Tuple[int, int]:
    """Fixed-point inverse-dimension parameters matching `rtl/sllm_vec_norm.v`."""
    bl = (d - 1).bit_length()
    shift = 14 + bl
    mant = ((1 << shift) + (d // 2)) // d
    if mant >= 32768:
        mant >>= 1
        shift -= 1
    return shift, mant


def pack_gemv_cmd_w0(opcode: int, num_groups: int, batch_m1: int, mat_exp: int, slot: int = 0) -> int:
    return (
        (opcode & 0x7)
        | ((num_groups & 0x1FF) << 3)
        | ((batch_m1 & 0x7) << 12)
        | ((mat_exp & 0xFF) << 16)
        | ((slot & 0x7) << 24)
    ) & 0xFFFF_FFFF


def pack_vec_cmd(
    mode: int,
    num_beats: int,
    inv_d_shift: int = 0,
    word1_u16: int = 0,
    no_gamma: bool = False,
    eps_1e5: bool = False,
    maxe_reset: bool = False,
) -> Tuple[int, int]:
    w0 = (
        (mode & 0x7)
        | ((num_beats & 0x3FFF) << 3)
        | ((inv_d_shift & 0x7F) << 17)
        | ((int(no_gamma) & 1) << 24)
        | ((int(eps_1e5) & 1) << 25)
        | (NORM_MAXE_RESET if maxe_reset else 0)
    ) & 0xFFFF_FFFF
    return w0, (word1_u16 & 0xFFFF)


def pack_gqa_cmd(
    seq_len: int,
    attn_scale_q12: int,
    hd_mode: int,
    apply_v_norm: bool,
    k_eq_v: bool,
    kv_shared: bool,
    rope_rot_pairs: int,
) -> Tuple[int, int]:
    w0 = ((seq_len & 0xFFFF) | ((attn_scale_q12 & 0xFFFF) << 16)) & 0xFFFF_FFFF
    nope = 1 if rope_rot_pairs == 0 else 0
    w1 = (
        (hd_mode & 0x3)
        | ((int(apply_v_norm) & 1) << 2)
        | ((int(k_eq_v) & 1) << 3)
        | ((int(kv_shared) & 1) << 4)
        | ((rope_rot_pairs & 0x1FF) << 16)
        | (nope << 25)
    ) & 0xFFFF_FFFF
    return w0, w1


def kv_token_stride_bytes(head_dim: int, k_eq_v: bool) -> int:
    """64B embedded scale header + INT8 K (+ INT8 V if !k_eq_v), 64B aligned."""
    payload = head_dim if k_eq_v else (2 * head_dim)
    return 64 + payload


class SllmProgramBuilder:
    """
    Compiles layer-level ops into hardware `DESC_BRAM` 256-bit descriptors.
    Enforces URAM bounds, 40-bit PS DDR_LOW/DDR_HIGH flags, and 33-bit PL addresses.
    """

    def __init__(self) -> None:
        self.descs: List[List[int]] = []

    def _push(self, words: List[int]) -> None:
        assert len(words) == 8  # DESC_BRAM capacity is per run: see `lower_plan` segments
        self.descs.append([w & 0xFFFF_FFFF for w in words])

    @staticmethod
    def _ps_hi(addr: int) -> int:
        hi = addr >> 32
        assert hi in (0x0, 0x8), f"PS addr 0x{addr:x} outside DDR_LOW (0x0) / DDR_HIGH (0x8_0000_0000)"
        return 1 if hi == 0x8 else 0

    def copy_io_to_uram(self, bank: int, uram_off: int, io_off: int, num_beats: int) -> None:
        assert 0 <= bank <= 3 and uram_off + num_beats <= URAM_BANK_BEATS
        flags = (bank & 3) << 2
        dw0 = OP_COPY_IO | (flags << 4)
        dw1 = (uram_off & 0x7FFF) | ((io_off & 0xFFF) << 15)
        self._push([dw0, dw1, num_beats, 0, 0, 0, 0, 0])

    def copy_uram_to_io(self, bank: int, uram_off: int, io_off: int, num_beats: int) -> None:
        assert 0 <= bank <= 3 and uram_off + num_beats <= URAM_BANK_BEATS
        flags = 1 | ((bank & 3) << 2)
        dw0 = OP_COPY_IO | (flags << 4)
        dw1 = (uram_off & 0x7FFF) | ((io_off & 0xFFF) << 15)
        self._push([dw0, dw1, num_beats, 0, 0, 0, 0, 0])

    def copy_ps_to_uram(self, bank: int, uram_off: int, ps_addr: int, num_beats: int) -> None:
        assert 0 <= bank <= 3 and uram_off + num_beats <= URAM_BANK_BEATS
        assert (num_beats * 8) % 16 == 0, "PS bulk copy must be 16B aligned"
        flags = 2 | ((bank & 3) << 2) | (self._ps_hi(ps_addr) << 7)
        dw0 = OP_COPY_IO | (flags << 4)
        dw1 = uram_off & 0x7FFF
        self._push([dw0, dw1, num_beats, ps_addr & 0xFFFF_FFFF, (ps_addr >> 32) & 0xFF, 0, 0, 0])

    def gemv_load_act(
        self,
        en_ps: bool,
        en_pl: bool,
        bank_a: int,
        off_a: int,
        num_groups: int,
        slot: int = 0,
        split_b: bool = False,
        bank_b: int = 0,
        off_b: int = 0,
    ) -> None:
        num_beats = num_groups * 32  # K / 4 = 128 * num_groups / 4
        assert off_a + num_beats <= URAM_BANK_BEATS
        if split_b:
            assert off_b + num_beats <= URAM_BANK_BEATS
        flags = (
            (int(en_ps) << 0)
            | (int(en_pl) << 1)
            | ((bank_a & 3) << 2)
            | ((bank_b & 3) << 4)
            | (int(split_b) << 6)
        )
        dw0 = OP_GEMV_LOAD_ACT | (flags << 4)
        dw1 = (off_a & 0x7FFF) | ((off_b & 0x7FFF) << 16)
        dw2 = pack_gemv_cmd_w0(GEMV_OP_LOAD_ACT, num_groups, 0, 0, slot=slot)
        self._push([dw0, dw1, dw2, num_beats, 0, 0, 0, 0])

    def gemv_run(
        self,
        subop: int,
        num_groups: int,
        batch: int,
        mat_exp: int,
        en_ps: bool,
        ps_row_quads: int,
        ps_addr: int,
        ps_bytes: int,
        dst_bank_ps: int,
        dst_off_ps: int,
        en_pl: bool,
        pl_row_quads: int,
        pl_addr: int,
        pl_bytes: int,
        dst_bank_pl: int,
        dst_off_pl: int,
    ) -> None:
        assert 1 <= batch <= 8
        if num_groups > 64:
            assert batch <= 4, "K > 8192 requires B <= 4 (GEMV activation bank depth 2048)"
        ps_hi = self._ps_hi(ps_addr) if en_ps else 0
        pl_b32 = (pl_addr >> 32) & 1 if en_pl else 0
        flags = (
            (int(en_ps) << 0)
            | (int(en_pl) << 1)
            | ((dst_bank_ps & 3) << 2)
            | ((dst_bank_pl & 3) << 4)
            | (ps_hi << 7)
        )
        dw0 = OP_GEMV_RUN | (flags << 4) | (pl_b32 << 16)
        dw1 = pack_gemv_cmd_w0(subop, num_groups, batch - 1, mat_exp)
        dw2 = (ps_row_quads & 0xFFFF) | ((pl_row_quads & 0xFFFF) << 16)
        dw7 = (dst_off_ps & 0x7FFF) | ((dst_off_pl & 0x7FFF) << 16)
        self._push([
            dw0,
            dw1,
            dw2,
            ps_addr & 0xFFFF_FFFF,
            ps_bytes & 0xFFFF_FFFF,
            pl_addr & 0xFFFF_FFFF,
            pl_bytes & 0xFFFF_FFFF,
            dw7,
        ])

    def gemv_swing(
        self,
        subop: int,
        num_groups: int,
        batch: int,
        mat_exp: int,
        tile_rq: int,
        num_tiles: int,
        ps_cap: int,
        pl_cap: int,
        tile_bytes: int,
        en_ps: bool,
        ps_base_addr: int,
        en_pl: bool,
        pl_base_addr: int,
        dst_bank: int = 0,
        dst_base_off: int = 0,
    ) -> None:
        """Emit OP_GEMV_SWING (Double-Ended Atomic head++/tail-- Work-Stealing over Bounded Swing Band)."""
        assert 1 <= batch <= 8
        assert 1 <= tile_rq <= 2047
        assert 1 <= num_tiles <= 1023
        assert ps_cap + pl_cap >= num_tiles, "Swing band caps must cover all tiles"
        assert (tile_rq * num_groups) % 8 == 0, "Each Swing tile must be an exact multiple of 8 super-block groups"
        if num_groups > 64:
            assert batch <= 4, "K > 8192 requires B <= 4"
        ps_hi = self._ps_hi(ps_base_addr) if en_ps else 0
        pl_b32 = (pl_base_addr >> 32) & 1 if en_pl else 0
        flags = (
            (int(en_ps) << 0)
            | (int(en_pl) << 1)
            | ((dst_bank & 3) << 2)
            | (ps_hi << 7)
        )
        dw0 = OP_GEMV_SWING | (flags << 4) | (pl_b32 << 16) | ((tile_rq & 0x7FF) << 17)
        dw1 = pack_gemv_cmd_w0(subop, num_groups, batch - 1, mat_exp)
        dw2 = (num_tiles & 0x3FF) | ((ps_cap & 0x3FF) << 10) | ((pl_cap & 0x3FF) << 20)
        tile_out_beats = tile_rq * batch
        dst_pl_last_off = dst_base_off + (num_tiles - 1) * tile_out_beats
        pl_last_rq = (num_tiles - 1) * tile_rq
        if subop == GEMV_OP_PROJ_BF16:
            assert dst_pl_last_off + tile_out_beats <= URAM_BANK_BEATS
        dw6 = (dst_base_off & 0x7FFF) | ((tile_out_beats & 0x7FFF) << 16)
        dw7 = (dst_pl_last_off & 0x7FFF) | ((pl_last_rq & 0xFFFF) << 16)
        self._push([
            dw0,
            dw1,
            dw2,
            ps_base_addr & 0xFFFF_FFFF,
            tile_bytes & 0xFFFF_FFFF,
            pl_base_addr & 0xFFFF_FFFF,
            dw6,
            dw7,
        ])

    def vec_norm(
        self,
        mode: int,
        dim: int,
        bank_a: int,
        off_a: int,
        dst_bank: int,
        dst_off: int,
        bank_b: int = 0,
        off_b: int = 0,
        ps_gamma_addr: Optional[int] = None,
        no_gamma: bool = False,
        eps_1e5: bool = False,
        scalar_f32: float = 1.0,
        scalar_u16: Optional[int] = None,
        tee_ps_act: bool = False,
        tee_pl_act: bool = False,
        tee_gemv_slot: int = 0,
        maxe_reset: bool = False,
        maxe_valid: bool = False,
    ) -> None:
        """RMSNorm takes its input's maximum exponent from the op's register: unless `maxe_valid` (the
        RESADD run since the last `maxe_reset` wrote exactly this input), an in-place SCAN fills it first."""
        if mode == NORM_MODE_RMSNORM and not maxe_valid:
            self.vec_norm(NORM_MODE_SCAN, dim, bank_a, off_a, bank_a, off_a, maxe_reset=True)
        num_beats = dim // 4
        assert off_a + num_beats <= URAM_BANK_BEATS and dst_off + num_beats <= URAM_BANK_BEATS
        if mode == NORM_MODE_RMSNORM:
            inv_s, w1 = compute_inv_d_params(dim)
        else:
            inv_s = 0
            if scalar_u16 is not None:
                w1 = scalar_u16 & 0xFFFF
            else:
                w1 = f32_to_bf16_u16_scalar(scalar_f32) if mode in (NORM_MODE_RESADD, NORM_MODE_RESADD_POST_SCALE) else 0
        w0, w1_u = pack_vec_cmd(mode, num_beats, inv_s, w1, no_gamma=no_gamma, eps_1e5=eps_1e5, maxe_reset=maxe_reset)
        b_ddr = ps_gamma_addr is not None
        ps_hi = self._ps_hi(ps_gamma_addr) if b_ddr else 0
        tee_cmd = 0
        if tee_ps_act or tee_pl_act:
            assert dim % 128 == 0, "Zero-copy vec_norm -> GEMV_ACT tee requires dim % 128 == 0"
            tee_cmd = pack_gemv_cmd_w0(GEMV_OP_LOAD_ACT, dim // 128, 0, 0, slot=tee_gemv_slot)
        flags = (
            (bank_a & 3)
            | ((bank_b & 3) << 2)
            | ((dst_bank & 3) << 4)
            | (int(b_ddr) << 6)
            | (ps_hi << 7)
            | (int(tee_ps_act) << 8)
            | (int(tee_pl_act) << 9)
        )
        dw0 = OP_VEC_NORM | (flags << 4)
        dw1 = (off_a & 0x7FFF) | ((off_b & 0x7FFF) << 16)
        self._push([dw0, dw1, dst_off & 0x7FFF, w0, w1_u, (ps_gamma_addr or 0) & 0xFFFF_FFFF, tee_cmd, 0])

    def gqa_rope(
        self,
        head_dim: int,
        attn_scale: float,
        apply_v_norm: bool,
        k_eq_v: bool,
        kv_shared: bool,
        rope_rot_pairs: int,
        qkv_bank: int,
        qkv_off: int,
        out_bank: int,
        out_off: int,
        kv_addr: int,
        scale_q12: Optional[int] = None,
    ) -> None:
        """One KV head's attention in the attention lane. Its KV cache is `kv_addr` in PL DDR4; the
        position comes from `REG_POS`: `pos` cached tokens (`pos + 1` when shared), append at `pos`."""
        hd_mode = {128: 0, 256: 1, 512: 2}[head_dim]
        hd_beats = head_dim // 4
        rot_beats = (rope_rot_pairs + 3) // 4
        qkv_beats = 2 * rot_beats + 4 * hd_beats + (0 if kv_shared else hd_beats * (1 if k_eq_v else 2))
        sq12 = int(round(attn_scale * 4096.0)) if scale_q12 is None else int(scale_q12)
        w0, w1 = pack_gqa_cmd(0, sq12, hd_mode, apply_v_norm, k_eq_v, kv_shared, rope_rot_pairs)
        flags = (qkv_bank & 3) | ((out_bank & 3) << 2) | (1 << 4) | (((kv_addr >> 32) & 1) << 5)
        dw0 = OP_GQA_ROPE | (flags << 4) | ((qkv_beats & 0xFFFF) << 16)
        dw3 = (qkv_off & 0x7FFF) | ((out_off & 0x7FFF) << 16)
        self._push([dw0, w0, w1, dw3, kv_addr & 0xFFFF_FFFF, 0, 0, 0])


# ---------------------------------------------------------------------------
# Plan lowering and board runtime
# ---------------------------------------------------------------------------


PAGE_BYTES = 2 << 20
KV_STRIDE = 64 + 2 * 128  # one token of one KV head: scale header + INT8 K + INT8 V
ARG_BANK, ARG_BASE = 2, 24576  # merged lm_head result (token, FP32 logit bits), one beat


@dataclass
class AddrMap:
    """Physical placement of one converted package: file offset -> bus address."""

    ps: object  # Callable[[int], int]: offset in ps_weights.bin -> PS address
    pl_base: int  # pl_weights.bin at PL DDR4 `pl_base`
    gamma_base: int  # gammas.bin at this PS address
    kv_base: int  # PL DDR4: per (layer, KV head) `ctx_cap` tokens of `KV_STRIDE`
    ctx_cap: int


@dataclass
class Lowered:
    descs: np.ndarray  # (n, 8) uint32
    segments: List[Tuple[int, int]]  # [start, end) per run; URAM state carries across runs
    op_of: List[int]  # plan op index of each descriptor (-1: result copy)


def read_plan(pkg: Path) -> Tuple[List[int], List[List[int]]]:
    lines = (pkg / "plan.txt").read_text().splitlines()
    assert lines[0] in ("SLLMPLAN 1", "SSLMPLAN 1")
    header = [int(v) for v in lines[1].split()[1:]]
    ops = [[l.split()[0]] + [int(v) for v in l.split()[1:]] for l in lines[2:]]
    return header, ops


CAP_NORM_ACT_TEE = 1 << 11


def _gqa_fields(op: List[int]) -> Tuple[int, int, int, int, int, int, int, int, bool, bool, bool, int, int, int]:
    l, h, qb, qo, ob, oo = op[1:7]
    if len(op) <= 7:
        return l, h, qb, qo, ob, oo, 128, int(round(4096.0 / math.sqrt(128))), False, False, False, 64, l, h
    hd, sq12, vn, keqv, sh, rp, kvl, kvh = op[7:15]
    return l, h, qb, qo, ob, oo, hd, sq12, bool(vn), bool(keqv), bool(sh), rp, kvl, kvh


def kv_layout(ops: List[List[int]], ctx_cap: int) -> Tuple[dict, int]:
    strides = {}
    for op in ops:
        if op[0] != "GQA":
            continue
        _, _, _, _, _, _, hd, _, _, keqv, _, _, kvl, kvh = _gqa_fields(op)
        st = kv_token_stride_bytes(hd, keqv)
        key = (kvl, kvh)
        if key in strides:
            assert strides[key] == st, f"conflicting KV stride for {key}: {strides[key]} vs {st}"
        else:
            strides[key] = st
    offs, cur = {}, 0
    for key in sorted(strides):
        offs[key] = (cur, strides[key])
        cur += ctx_cap * strides[key]
    return offs, cur


def header_extra(header: List[int]) -> Tuple[int, int, int, int, int]:
    hd_s = header[4]
    if len(header) <= 9:
        return hd_s, hd_s // 2, 0, 0, 0
    return header[9], header[10], header[11], header[12], header[13]


def lower_plan(header: List[int], ops: List[List[int]], am: AddrMap, caps: int, split_head: bool = False) -> Lowered:
    """Lower `plan.txt` (see `sllm_plan.py`) to descriptors; they hold for every position (`REG_POS`)."""
    tee_hw = bool(caps & CAP_NORM_ACT_TEE)
    d, n_kv, eps_1e5 = header[0], header[3], bool(header[6])
    kv_offs, _ = kv_layout(ops, am.ctx_cap)
    b = SllmProgramBuilder.__new__(SllmProgramBuilder)
    b.descs = []
    seg_start, segments, heads, op_of = 0, [], [], []

    def file_addr(fid: int, off: int) -> int:
        return am.ps(off) if fid == 0 else am.pl_base + off

    wait = False
    maxe_resets, maxe_covered = maxe_cover(ops)
    for i, op in enumerate(ops):
        n0 = len(b.descs)
        k = op[0]
        if split_head and k == "GEMV" and op[1] == GEMV_OP_ARGMAX and not heads and n0 > seg_start:
            segments.append((seg_start, n0))
            seg_start = n0
        if k == "COPYIN":
            b.copy_io_to_uram(op[1], op[2], op[3], op[4])
        elif k == "LOADACT":
            b.gemv_load_act(True, True, op[1], op[2], op[3])
        elif k == "NORM":
            mode, dim, ba, oa, bb, ob, db, do, goff, tee = op[1:11]
            sc_u16 = op[11] if len(op) > 11 else 0
            no_gamma = bool(op[12]) if len(op) > 12 else False
            b.vec_norm(mode, dim, ba, oa, db, do, bank_b=bb, off_b=ob,
                       ps_gamma_addr=None if goff < 0 else am.gamma_base + goff,
                       no_gamma=no_gamma, eps_1e5=eps_1e5, scalar_u16=sc_u16,
                       tee_ps_act=bool(tee) and tee_hw, tee_pl_act=bool(tee) and tee_hw,
                       maxe_reset=i in maxe_resets, maxe_valid=i in maxe_covered)
            if tee and not tee_hw:
                b.gemv_load_act(True, True, db, do, dim // 128)
        elif k == "GEMV":
            subop, groups, mat_exp, vb_a, vb_b = op[1:6]
            pa, pb = op[6:12], op[12:18]
            if pa[0] == 0:
                runs = [(pa, pb, (vb_a, vb_b))]
            else:
                runs = [(None, pa, (0, vb_a)), (None, pb, (0, vb_b))]
            for ps, pl, vb in runs:
                assert ps is None or ps[3] % 4 == 0
                b.gemv_run(subop, groups, 1, mat_exp,
                           ps is not None, ps[3] // 4 if ps else 0, file_addr(0, ps[1]) if ps else 0,
                           ps[2] if ps else 0, ps[4] if ps else 0, ps[5] if ps else 0,
                           True, pl[3] // 4, file_addr(1, pl[1]), pl[2], pl[4], pl[5])
                if subop == GEMV_OP_ARGMAX:
                    assert vb[0] % 4 == 0 and vb[1] % 4 == 0 and max(vb) < 1 << 18
                    d = b.descs[-1]
                    d[0] = (d[0] & ~(3 << 6)) | (ARG_BANK << 6) | (ARG_BASE << 17)
                    d[7] = (vb[0] >> 2) | ((vb[1] >> 2) << 16)
                    heads.append(len(b.descs) - 1)
        elif k == "WAIT":
            wait = True
        elif k == "GQA":
            l, h, qb, qo, ob, oo, hd, sq12, vn, keqv, sh, rp, kvl, kvh = _gqa_fields(op)
            slot_off, stride = kv_offs[(kvl, kvh)]
            kv = am.kv_base + slot_off
            assert (kv >> 32) == ((kv + am.ctx_cap * stride - 1) >> 32), "KV region crosses the 4 GiB bit"
            b.gqa_rope(hd, 0.0, vn, keqv, sh, rp, qb, qo, ob, oo, kv, scale_q12=sq12)
        else:
            raise AssertionError(f"unknown plan op {k}")
        if wait and len(b.descs) > n0:
            b.descs[n0][0] |= DESC_WAIT
            wait = False
        op_of += [i] * (len(b.descs) - n0)
        if len(b.descs) - seg_start > MAX_DESCS - 2:
            segments.append((seg_start, n0))
            seg_start = n0
    if heads:
        b.descs[heads[0]][0] |= DESC_MERGE_FIRST
        b.descs[heads[-1]][0] |= DESC_MERGE_LAST
    b.copy_uram_to_io(ARG_BANK, ARG_BASE, 0, 1)
    b.descs[-1][0] |= DESC_WAIT
    segments.append((seg_start, len(b.descs)))
    assert all(e - s <= MAX_DESCS for s, e in segments)
    return Lowered(np.array(b.descs, dtype=np.uint32), segments, op_of + [-1])


class HttpRangeRowTable:
    """Lossless on-demand row reader over persistent HTTP/1.1 Range (for large PLE tables on small SD cards)."""

    def __init__(self, url: str, row_elems: int) -> None:
        import http.client
        import socket
        from urllib.parse import urlparse

        u = urlparse(url)
        self.host, self.port = u.hostname or "127.0.0.1", u.port or 80
        self.path = u.path or "/"
        self.row_bytes = row_elems * 2
        self._conn = http.client.HTTPConnection(self.host, self.port, timeout=10.0)
        self._conn.connect()
        self._conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def __getitem__(self, token: int) -> np.ndarray:
        import socket

        start = int(token) * self.row_bytes
        hdrs = {"Range": f"bytes={start}-{start + self.row_bytes - 1}", "Connection": "keep-alive"}
        try:
            self._conn.request("GET", self.path, headers=hdrs)
            resp = self._conn.getresponse()
            raw = resp.read()
        except Exception:
            self._conn.close()
            self._conn.connect()
            self._conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conn.request("GET", self.path, headers=hdrs)
            resp = self._conn.getresponse()
            raw = resp.read()
        assert resp.status in (200, 206) and len(raw) == self.row_bytes, (
            f"bad PLE HTTP read: status={resp.status} len={len(raw)} != {self.row_bytes}"
        )
        return np.frombuffer(raw, dtype="<u2")

    def close(self) -> None:
        self._conn.close()


def io_words(header: List[int], embed: np.ndarray, rope: np.ndarray, token: int, pos: int,
             ple: Optional[object] = None) -> np.ndarray:
    """`IO_BRAM` image for one position: embedding row, RoPE row(s), and optional Gemma 4 PLE row."""
    parts = [embed[token].view(np.uint64), rope[pos].view(np.uint64)]
    if ple is not None:
        parts.append(ple[token].view(np.uint64))
    return np.concatenate(parts)


class PsHugePages:
    """`ps_weights.bin` in runtime 2 MiB huge pages (no boot change). The converter never lets a PS
    chunk straddle a page, so every descriptor reads one physically contiguous page."""

    def __init__(self, path: Path, workdir: Path) -> None:
        n = path.stat().st_size
        self.pages = (n + PAGE_BYTES - 1) // PAGE_BYTES
        self.nr_path = Path("/proc/sys/vm/nr_hugepages")
        self.nr_orig = int(self.nr_path.read_text())
        Path("/proc/sys/vm/drop_caches").write_text("3")  # runtime only; reclaimable page cache
        Path("/proc/sys/vm/compact_memory").write_text("1")
        self.nr_path.write_text(str(self.nr_orig + self.pages))
        try:
            self._place(path, n, workdir)
        except BaseException:
            self.nr_path.write_text(str(self.nr_orig))
            raise

    def _place(self, path: Path, n: int, workdir: Path) -> None:
        import subprocess

        got = int(self.nr_path.read_text()) - self.nr_orig
        assert got >= self.pages, f"only {got} of {self.pages} huge pages available"
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        size = self.pages * PAGE_BYTES
        # PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_POPULATE|MAP_HUGETLB
        va = libc.mmap(None, size, 3, 0x02 | 0x20 | 0x8000 | 0x40000, -1, 0)
        assert va not in (None, ctypes.c_void_p(-1).value), f"huge page mmap failed (errno {ctypes.get_errno()})"
        self.libc, self.va, self.size = libc, va, size
        buf = (ctypes.c_char * size).from_address(va)
        with path.open("rb") as f:
            f.readinto(memoryview(buf)[:n])
        # HP ports are not cache-coherent: clean every written line to DDR.
        so = workdir.resolve() / "libdcache.so"
        if not so.exists():
            src = Path(__file__).with_name("dcache_clean.c")
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
        ctypes.CDLL(str(so)).dcache_clean_poc(ctypes.c_void_p(va), ctypes.c_size_t(size))
        with open("/proc/self/pagemap", "rb") as pm:
            self.phys = []
            for p in range(self.pages):
                pm.seek(((va + p * PAGE_BYTES) >> 12) * 8)
                e = struct.unpack("<Q", pm.read(8))[0]
                assert e >> 63, "huge page not present"
                self.phys.append((e & ((1 << 55) - 1)) << 12)
        assert all(ph % PAGE_BYTES == 0 for ph in self.phys)

    def addr(self, off: int) -> int:
        return self.phys[off // PAGE_BYTES] + off % PAGE_BYTES

    def close(self) -> None:
        self.libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.libc.munmap(self.va, self.size)
        self.nr_path.write_text(str(self.nr_orig))


class SllmDriver:
    """Board runtime for one converted package: PS weights in huge pages, gammas in CMA, PL weights
    through the host window, KV cache in PL DDR4 after the weights, embeddings read from the file."""

    def __init__(self, bitstream: Path, pkg: Path, workdir: Path, ctx_cap: int = 1024, split_head: bool = False,
                 ps_arlen: int = 63, pl_arlen: int = 63, max_out: int = 8, ple_url: Optional[str] = None) -> None:
        from pynq import MMIO, Overlay, allocate

        self.header, ops = read_plan(pkg)
        d, vocab, btt_log2 = self.header[0], self.header[5], self.header[7]
        assert ctx_cap <= self.header[8]
        self.ol = Overlay(str(bitstream))
        self.mmio = MMIO(0xA000_0000, 0x20000)
        assert self.mmio.read(REG_VERSION) in SLLM_MAGICS
        t0 = time.monotonic()
        while not self.mmio.read(REG_STATUS) & (1 << 4):
            assert time.monotonic() - t0 < 5.0, "PL DDR4 calibration incomplete"
            time.sleep(0.01)
        self.mmio.write(REG_PS_CFG, (btt_log2 & 0x1F) | ((ps_arlen & 0xFF) << 8) | ((max_out & 0x1F) << 16))
        self.mmio.write(REG_PL_CFG, (pl_arlen & 0xFF) | ((max_out & 0x1F) << 8))
        print(f"INIT version=0x{self.mmio.read(REG_VERSION):08x} caps=0x{self.mmio.read(REG_CAPS):08x} "
              f"status=0x{self.mmio.read(REG_STATUS):08x} ps_cfg=0x{self.mmio.read(REG_PS_CFG):08x} "
              f"pl_cfg=0x{self.mmio.read(REG_PL_CFG):08x} ps_arlen={ps_arlen} pl_arlen={pl_arlen} max_out={max_out}",
              flush=True)

        self.ps = PsHugePages(pkg / "ps_weights.bin", workdir)
        try:
            gm = np.fromfile(pkg / "gammas.bin", dtype=np.uint8)
            self.gm_buf = allocate(shape=(gm.size,), dtype=np.uint8)
            self.gm_buf[:] = gm
            self.gm_buf.flush()
            # `pl_weights.bin` may be a FIFO (streamed from the host), so its size comes from the manifest.
            pl_n = json.loads((pkg / "manifest.json").read_text())["files"]["pl_weights.bin"]["bytes"]
            self._load_pl(pkg / "pl_weights.bin", pl_n)
            kv_base = (pl_n + PAGE_BYTES - 1) // PAGE_BYTES * PAGE_BYTES
            _, kv_bytes = kv_layout(ops, ctx_cap)
            assert kv_base + kv_bytes <= 4 << 30
            am = AddrMap(self.ps.addr, 0, int(self.gm_buf.physical_address), kv_base, ctx_cap)
            self.ops, self.am, self.caps = ops, am, self.mmio.read(REG_CAPS)
            self.lw = lower_plan(self.header, ops, am, self.caps, split_head)
            self.ctx_cap = ctx_cap
            # Embedding rows come from PL DDR4 after the KV cache when the table fits there: reading
            # them from the file costs a storage access (~8 ms) whenever a row is not cached.
            emb_n = vocab * d * 2
            emb_base = -(-(kv_base + kv_bytes) // PAGE_BYTES) * PAGE_BYTES
            if emb_base + emb_n <= 4 << 30:
                self._load_pl(pkg / "embed.bin", emb_n, emb_base)
                fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
                self._emb_mm = mmap.mmap(fd, emb_n, mmap.MAP_SHARED, mmap.PROT_READ, offset=PL_HOST_WINDOW + emb_base)
                os.close(fd)
                self.embed = np.frombuffer(self._emb_mm, dtype="<u2").reshape(vocab, d)
                print(f"embedding table in PL DDR4 at {emb_base:#x}", flush=True)
            else:
                self.embed = np.memmap(pkg / "embed.bin", dtype="<u2", mode="r").reshape(vocab, d)
                print("embedding table read from the file (does not fit in PL DDR4)", flush=True)
            _, rot_s, rot_g, d_ple, _ = header_extra(self.header)
            self.rope = np.fromfile(pkg / "rope.bin", dtype="<i2").reshape(-1, 2 * (rot_s + rot_g))
            if d_ple > 0:
                if ple_url:
                    self.ple = HttpRangeRowTable(ple_url, self.header[2] * d_ple)
                    print(f"PLE table via HTTP Range: {ple_url}", flush=True)
                else:
                    self.ple = np.memmap(pkg / "ple_embed.bin", dtype="<u2", mode="r").reshape(vocab, self.header[2] * d_ple)
            else:
                self.ple = None
        except BaseException:
            self.ps.close()
            raise

    def _load_pl(self, path: Path, n: int, base: int = 0) -> None:
        fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        step = 64 << 20
        with path.open("rb") as f:
            for off in range(0, n, step):
                chunk = np.frombuffer(f.read(min(step, n - off)), dtype=np.uint8)
                assert chunk.size == min(step, n - off), f"short PL stream {path}"
                pad = (-chunk.size) % 8
                chunk = np.concatenate([chunk, np.zeros(pad, np.uint8)]) if pad else chunk
                mm = mmap.mmap(fd, chunk.size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE,
                               offset=PL_HOST_WINDOW + base + off)
                np.frombuffer(mm, dtype=np.uint64)[:] = chunk.view(np.uint64)
                back = np.frombuffer(mm, dtype=np.uint64)[:: 4096]
                assert np.array_equal(back, chunk.view(np.uint64)[:: 4096]), f"PL readback mismatch at {off:#x}"
                del back
                mm.close()
        os.close(fd)

    def run(self, lw: Lowered, start: int, end: int, load: bool = True, timeout_s: float = 10.0) -> int:
        a = self.mmio.array
        if load:
            a[DESC_BRAM_BASE // 4 : DESC_BRAM_BASE // 4 + (end - start) * 8] = lw.descs[start:end].ravel()
        self.mmio.write(REG_DESC_COUNT, end - start)
        self.mmio.write(REG_CTRL, 0xA)
        self.mmio.write(REG_CTRL, 1)
        t0 = time.monotonic()
        while True:
            st = self.mmio.read(REG_STATUS)
            if not st & 1 and st & 2:
                break
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"STATUS=0x{st:08x} DBG=0x{self.mmio.read(REG_FSM_PC_DBG):08x}")
        assert not st & 0xC, f"AXI error STATUS=0x{st:08x}"
        return self.mmio.read(REG_CYCLES_LO) | (self.mmio.read(REG_CYCLES_HI) << 32)

    def step(self, token: int, pos: int, single: bool = False) -> Tuple[int, int, List[int]]:
        """One position: returns (greedy token, FP32 logit bits, fabric cycles per segment).
        `single` runs one descriptor at a time and returns cycles per descriptor; `self.reads` then
        holds the PS and PL read beats of each."""
        assert pos < self.ctx_cap
        t0 = time.monotonic()
        io = io_words(self.header, self.embed, self.rope, token, pos, getattr(self, "ple", None))
        t1 = time.monotonic()
        a = self.mmio.array
        a[IO_BRAM_BASE // 4 : IO_BRAM_BASE // 4 + io.size * 2] = io.view(np.uint32)
        lw = self.lw
        t_p = time.monotonic()
        self.mmio.write(REG_POS, pos)
        if single:
            t_r = time.monotonic()
            cyc, self.reads = [], []
            for i in range(len(lw.descs)):
                cyc.append(self.run(lw, i, i + 1))
                self.reads.append((self.mmio.read(REG_PS_R_CNT), self.mmio.read(REG_PL_R_CNT)))
        elif len(lw.segments) == 1 and pos > 0:  # program resident
            t_r = time.monotonic()
            cyc = [self.run(lw, 0, len(lw.descs), load=False)]
        else:
            t_r = time.monotonic()
            cyc = [self.run(lw, s, e) for s, e in lw.segments]
        t2 = time.monotonic()
        self.run_ms = ((t_r - t_p) * 1e3, (t2 - t_r) * 1e3)  # position write, start-to-done
        tok, val = int(a[IO_BRAM_BASE // 4]), int(a[IO_BRAM_BASE // 4 + 1])
        self.host_ms = ((t1 - t0) * 1e3, (time.monotonic() - t2) * 1e3)  # embedding fetch, result read
        return tok, val, cyc

    def budget(self, pos: int, reps: int = 5) -> None:
        """Fabric cycles of the program at `pos` with op classes removed (results are not meaningful,
        timing is): the differences attribute the token time to weight streaming, GQA and the rest."""
        variants = {"full": set(), "no_gqa": {"GQA"}, "gemv_gqa": {"NORM", "LOADACT", "COPYIN"},
                    "gemv_only": {"NORM", "LOADACT", "COPYIN", "GQA"}, "gqa_only": {"NORM", "LOADACT", "COPYIN", "GEMV"}}
        for name, drop in variants.items():
            lw = lower_plan(self.header, [o for o in self.ops if o[0] not in drop], self.am, self.caps)
            self.mmio.write(REG_POS, pos)
            cyc = sorted(sum(self.run(lw, s, e) for s, e in lw.segments) for _ in range(reps))
            r = [self.mmio.read(x) for x in (REG_PS_AR_CNT, REG_PS_R_CNT, REG_PS_STALL_CNT, REG_PL_AR_CNT, REG_PL_R_CNT, REG_PL_STALL_CNT)]
            print(f"BUDGET pos={pos} {name} descs={len(lw.descs)} cycles={cyc[reps // 2]} "
                  f"ms={cyc[reps // 2] / 300e3:.3f} ps_ar={r[0]} ps_r={r[1]} ps_stall={r[2]} pl_ar={r[3]} pl_r={r[4]} pl_stall={r[5]}",
                  flush=True)

    def close(self) -> None:
        if getattr(self, "ple", None) is not None and hasattr(self.ple, "close"):
            self.ple.close()
        self.ps.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM RFSoC 4x2 greedy decode of a converted package")
    ap.add_argument("--bit", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--new", type=int, default=8)
    ap.add_argument("--clock-mhz", type=float, default=300.0)
    ap.add_argument("--ps-arlen", type=int, default=63)
    ap.add_argument("--pl-arlen", type=int, default=63)
    ap.add_argument("--max-out", type=int, default=8)
    ap.add_argument("--ple-url", type=str, default=None, help="optional HTTP Range URL for ple_embed.bin")
    ap.add_argument("--split-head", action="store_true", help="time the body and the lm_head as separate runs")
    ap.add_argument("--budget", action="store_true", help="after decoding, time program variants by op class")
    ap.add_argument("--profile", action="store_true",
                    help="after decoding, rerun the last position one descriptor at a time and print each one's cycles")
    ap.add_argument("tokens", type=int, nargs="+")
    a = ap.parse_args()
    drv = SllmDriver(a.bit, a.pkg, a.workdir, a.ctx, a.split_head, a.ps_arlen, a.pl_arlen, a.max_out, a.ple_url)
    try:
        toks = list(a.tokens)
        for pos in range(len(a.tokens) + a.new - 1):
            t0 = time.monotonic()
            nxt, val, cyc = drv.step(toks[pos], pos)
            wall = (time.monotonic() - t0) * 1e3
            seg = ",".join(f"{c / a.clock_mhz / 1e3:.3f}" for c in cyc)
            print(f"HW t={time.time():.3f} pos={pos} in={toks[pos]} next={nxt} logit={val:08x} cycles={sum(cyc)} "
                  f"fabric_ms={sum(cyc) / a.clock_mhz / 1e3:.3f} segment_ms={seg} wall_ms={wall:.3f} "
                  f"embed_ms={drv.host_ms[0]:.3f} result_ms={drv.host_ms[1]:.3f} pos_ms={drv.run_ms[0]:.3f} "
                  f"run_ms={drv.run_ms[1]:.3f}", flush=True)
            if pos + 1 >= len(a.tokens):
                toks.append(nxt)
        if a.budget:
            drv.budget(len(toks) - 2)
        if a.profile:
            pos = len(toks) - 2
            nxt, val, cyc = drv.step(toks[pos], pos, single=True)
            for i, (c, (ps, pl)) in enumerate(zip(cyc, drv.reads)):
                k = drv.lw.op_of[i]
                op = " ".join(map(str, drv.ops[k][:6])) if k >= 0 else "RESULT"
                print(f"PROF i={i} op={k} cycles={c} ps_r={ps} pl_r={pl} | {op}")
            print(f"PROF pos={pos} next={nxt} logit={val:08x} cycles={sum(cyc)}", flush=True)
    finally:
        drv.close()


if __name__ == "__main__":
    main()
