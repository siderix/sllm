#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-token decode plan for Llama 3, Mistral, Qwen 3, and Gemma 4 checkpoints.

The plan is the single per-token schedule consumed by `sllm_driver.py` to lower fabric
descriptors on the board. It is written as `plan.txt` (one op per line) plus `rope.bin`
(`ctx_cap x [cos | sin]` Q1.14 `int16`, local and optional global RoPE tables).

URAM layout (4 banks x 32768 beats of 4 x 16 bit):
  - banks 0/1 [0..16384): residual ping-pong, normalized input, attention output;
  - bank 0 [24576..): Gemma 4 per-layer embeddings (`ple_in[0..L]`);
  - banks 2/3 [0..16384): PS/PL GEMV outputs;
  - banks 2/3 [16384..24576): QKV group windows (`[cos | sin | 4 Q | (K) | (V)]`);
  - bank 2 [24576]: merged lm_head ARGMAX result beat.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

QKV_BASE = 16384
QKV_GLOBAL_BASE = 20480
AUX_BASE = 24576
HD = 128
ROT_PAIRS = HD // 2
ROT_BEATS = ROT_PAIRS // 4
GROUP_BEATS = 2 * ROT_BEATS + 6 * (HD // 4)

NORM_RMS, NORM_GEGLU, NORM_SWIGLU, NORM_RESADD, NORM_POST_SCALE, NORM_SCAN = 0, 1, 2, 3, 4, 5
SUB_PROJ, SUB_ARGMAX = 1, 3
FILE_ID = {"ps": 0, "pl": 1}
BF16_INV_SQRT2 = 0x3F35  # BF16(1 / sqrt(2)) = 0.70703125

Op = Tuple


def _ps_rows(t: dict) -> int:
    return t["rows"][0] if isinstance(t["rows"], list) else t["rows"]


def _gemv(t: dict, subop: int, dst: Tuple[int, int, int, int]) -> List[Op]:
    """One op per chunk; `dst = (ps_bank, ps_off, pl_bank, pl_off)` of chunk 0, advancing by rows / 4."""
    ops = []
    groups = t["cols"] // 128
    ps_rows = _ps_rows(t)
    for ch in t["chunks"]:
        parts = []
        for role, bank, off in (("ps", dst[0], dst[1]), ("pl", dst[2], dst[3])):
            p = ch[role]
            r0 = p.get("row0", ch.get("row0", 0))
            rn = p.get("rows", ch.get("rows"))
            parts += [FILE_ID[p["file"]], p["offset"], p["bytes"], rn, bank, off + r0 // 4]
        vb = (ch["ps"].get("row0", ch.get("row0", 0)), ps_rows + ch["pl"].get("row0", ch.get("row0", 0)))
        ops.append(("GEMV", subop, groups, t["mat_exp"], *vb, *parts))
    return ops


def _gqa_beats(op: Op) -> Tuple[int, int]:
    if len(op) <= 7:
        return GROUP_BEATS, HD
    hd, k_eq_v, kv_shared, rot_p = int(op[7]), bool(op[10]), bool(op[11]), int(op[12])
    hd_b = hd // 4
    rot_b = (rot_p + 3) // 4
    kv_vecs = 0 if kv_shared else (1 if k_eq_v else 2)
    return 2 * rot_b + (4 + kv_vecs) * hd_b, 4 * hd_b


def _footprint(op: Op) -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]], bool]:
    """URAM `(bank, lo, hi)` beat ranges an op reads and writes, and whether it uses reader A."""
    k = op[0]
    if k == "COPYIN":
        return [], [(op[1], op[2], op[2] + op[4])], False
    if k == "LOADACT":
        return [(op[1], op[2], op[2] + op[3] * 32)], [], True
    if k == "NORM":
        mode, n = op[1], op[2] // 4
        no_gamma = bool(op[12]) if len(op) > 12 else False
        rd_b = op[9] < 0 and mode != NORM_SCAN and not (mode == NORM_RMS and no_gamma)
        rd = [(op[3], op[4], op[4] + n)] + ([(op[5], op[6], op[6] + n)] if rd_b else [])
        return rd, [(op[7], op[8], op[8] + n)], True
    if k == "GEMV":
        wr = []
        for p in (6, 12):
            rows, bank, off = op[p + 3 : p + 6]
            wr.append((bank, off, off + rows // 4))
        return [], (wr if op[1] == SUB_PROJ else []), False
    if k == "GQA":
        qkv_b, out_b = _gqa_beats(op)
        return [(op[3], op[4], op[4] + qkv_b)], [(op[5], op[6], op[6] + out_b)], True
    assert k == "WAIT", k
    return [], [], False


def maxe_cover(ops: List[Op]) -> Tuple[set, set]:
    """The vec_norm op keeps the maximum exponent of the RESADD/POST_SCALE outputs since its last reset,
    and RMSNorm takes it as its input's maximum. Return the ops that reset it and the RMSNorm ops covered."""
    meet = lambda a, b: a[0] == b[0] and a[1] < b[2] and b[1] < a[2]  # noqa: E731
    resets, covered = set(), set()
    for i, op in enumerate(ops):
        if op[0] != "NORM" or op[1] != NORM_RMS:
            continue
        inp = _footprint(op)[0][0]
        run, beats = [], 0
        for j in range(i - 1, -1, -1):
            wr = _footprint(ops[j])[1]
            if ops[j][0] == "NORM" and ops[j][1] in (NORM_RESADD, NORM_POST_SCALE):
                w = wr[0]
                if w[0] != inp[0] or w[1] < inp[1] or w[2] > inp[2] or any(meet(w, _footprint(ops[k])[1][0]) for k in run):
                    break
                run.append(j)
                beats += w[2] - w[1]
                if beats == inp[2] - inp[1]:
                    resets.add(j)
                    covered.add(i)
                    break
            elif ops[j][0] == "NORM" and ops[j][1] in (NORM_RMS, NORM_SCAN):
                break
            elif any(meet(w, inp) for w in wr):
                break
    return resets, covered


def assert_lane_disjoint(ops: List[Op]) -> None:
    meet = lambda a, b: a[0] == b[0] and a[1] < b[2] and b[1] < a[2]  # noqa: E731
    lane_rd, lane_wr = [], []
    for op in ops:
        rd, wr, uses_ra = _footprint(op)
        if op[0] == "WAIT":
            lane_rd, lane_wr = [], []
        elif op[0] == "GQA":
            lane_rd += rd
            lane_wr += wr
        elif lane_rd:
            assert not uses_ra, f"{op} uses URAM reader A while the attention lane may run"
            assert not any(w[0] == lw[0] for w in wr for lw in lane_wr), f"{op} writes a bank the lane writes"
            assert not any(meet(w, r) for w in wr for r in lane_rd), f"{op} writes a range the lane reads"
            assert not any(meet(r, w) for r in rd for w in lane_wr), f"{op} reads the lane output"


def _is_global(sp: dict, l: int) -> bool:
    p = sp.get("global_layer_period", 1)
    return p <= 1 or ((l + 1) % p == 0)


def _rope_params(sp: dict) -> Tuple[int, int]:
    hd_s = sp["head_dim_sliding"]
    hd_g = sp.get("head_dim_global", hd_s)
    rot_s = hd_s // 2
    p = sp.get("global_layer_period", 1)
    frac = sp.get("global_rope_frac", 1.0)
    has_sep_global = p > 1 and (hd_g != hd_s or sp.get("rope_theta_global", sp["rope_theta_local"]) != sp["rope_theta_local"] or frac != 1.0)
    rot_g = int(round(hd_g * frac)) // 2 if has_sep_global else 0
    return rot_s, rot_g


def _build_llama_plan(man: dict, n_layers: int) -> Tuple[List[int], List[Op]]:
    """Byte-exact legacy SLLMPLAN 1 path for Llama 3 and Mistral (4:1, hd=128, no QK-norm/post-norm)."""
    sp, tn = man["spec"], man["tensors"]
    d, n_kv = sp["d_model"], sp["num_kv_heads"]
    q_dim, d4 = sp["num_q_heads"] * HD, d // 4
    h_res = _ps_rows(tn["L0.o"])
    assert all(_ps_rows(tn[f"L{l}.{m}"]) == h_res for l in range(n_layers) for m in ("o", "down"))
    gm = lambda name: tn[name]["offset"]  # noqa: E731
    ops: List[Op] = [("COPYIN", 0, 0, 0, d4)]
    for bank in (2, 3):
        for g in range(n_kv // 2):
            ops.append(("COPYIN", bank, QKV_BASE + g * GROUP_BEATS, d4, 2 * ROT_BEATS))
    for l in range(n_layers):
        ops.append(("NORM", NORM_RMS, d, 0, 0, 0, 0, 1, 0, gm(f"L{l}.input_norm"), 1))
        for g in range(n_kv // 2):
            off = QKV_BASE + g * GROUP_BEATS + 2 * ROT_BEATS
            ops += _gemv(tn[f"L{l}.qkv_g{g}"], SUB_PROJ, (2, off, 3, off))
            for h, bank in ((g, 2), (g + n_kv // 2, 3)):
                ops.append(("GQA", l, h, bank, QKV_BASE + g * GROUP_BEATS, 1, h * HD))
        ops.append(("WAIT",))
        ops.append(("LOADACT", 1, 0, q_dim // 128))
        ops += _gemv(tn[f"L{l}.o"], SUB_PROJ, (2, 0, 3, 0))
        ops.append(("NORM", NORM_RESADD, h_res, 0, 0, 2, 0, 1, 0, -1, 0))
        ops.append(("NORM", NORM_RESADD, d - h_res, 0, h_res // 4, 3, 0, 1, h_res // 4, -1, 0))
        ops.append(("NORM", NORM_RMS, d, 1, 0, 0, 0, 0, 0, gm(f"L{l}.post_attn_norm"), 1))
        ops += _gemv(tn[f"L{l}.gate_up"], SUB_PROJ, (2, 0, 3, 0))
        ops.append(("NORM", NORM_SWIGLU, sp["d_ff"], 2, 0, 3, 0, 0, 0, -1, 1))
        ops += _gemv(tn[f"L{l}.down"], SUB_PROJ, (2, 0, 3, 0))
        ops.append(("NORM", NORM_RESADD, h_res, 1, 0, 2, 0, 0, 0, -1, 0))
        ops.append(("NORM", NORM_RESADD, d - h_res, 1, h_res // 4, 3, 0, 0, h_res // 4, -1, 0))
    ops.append(("NORM", NORM_RMS, d, 0, 0, 0, 0, 1, 0, gm("final_norm"), 1))
    ops += _gemv(tn["lm_head"], SUB_ARGMAX, (0, 0, 0, 0))
    assert_lane_disjoint(ops)
    eps_1e5 = int(sp["rms_eps"] >= 5e-6)
    header = [d, q_dim, n_layers, n_kv, HD, sp["vocab_size"], eps_1e5, man["ps_btt_log2"]]
    return header, ops


def build_plan(man: dict, n_layers: int = -1) -> Tuple[List[int], List[Op]]:
    """Build per-token decode plan for Llama 3, Mistral, Qwen 3, and Gemma 4."""
    sp, tn = man["spec"], man["tensors"]
    n_layers = sp["num_layers"] if n_layers < 0 else n_layers
    has_qk = bool(sp.get("has_qk_norm", False))
    has_post = bool(sp.get("has_post_norms", False))
    d_ple = int(sp.get("d_ple", 0))
    kv_sh_n = int(sp.get("kv_shared_layers", 0))
    hd_s = int(sp["head_dim_sliding"])
    hd_g = int(sp.get("head_dim_global", hd_s))
    n_q, n_kv = int(sp["num_q_heads"]), int(sp["num_kv_heads"])

    if (
        sp.get("family") in ("llama3", "mistral")
        and not has_qk
        and not has_post
        and d_ple == 0
        and kv_sh_n == 0
        and hd_s == 128
        and hd_g == 128
        and n_q == 4 * n_kv
        and sp.get("use_swiglu", True)
    ):
        return _build_llama_plan(man, n_layers)

    d, d4 = int(sp["d_model"]), int(sp["d_model"]) // 4
    rot_s, rot_g = _rope_params(sp)
    rot_s_b, rot_g_b = rot_s // 4, rot_g // 4
    io_rope_s = d4
    io_rope_g = io_rope_s + 2 * rot_s_b
    io_ple = io_rope_g + 2 * rot_g_b
    io_total = io_ple + (n_layers * (d_ple // 4) if d_ple > 0 else 0)
    assert io_total <= 4096, f"IO_BRAM overflow: {io_total} > 4096 beats"

    gb_s = 2 * rot_s_b + 6 * (hd_s // 4)
    gb_g = 2 * (rot_g_b or rot_s_b) + 6 * (hd_g // 4)
    h_res = _ps_rows(tn["L0.o"])
    gm = lambda name: tn[name]["offset"]  # noqa: E731
    act_mode = NORM_SWIGLU if sp.get("use_swiglu", True) else NORM_GEGLU
    v_norm = int(bool(sp.get("has_v_norm", False)))
    first_shared = sp["num_layers"] - kv_sh_n
    layer_k_eq_v = man.get("layer_k_eq_v", [bool(sp.get("k_eq_v_global", False) and _is_global(sp, l)) for l in range(sp["num_layers"])])
    layer_scalars = man.get("layer_scalars_bf16", [])
    last_ns_local = max((l for l in range(first_shared) if not _is_global(sp, l)), default=0)
    last_ns_global = max((l for l in range(first_shared) if _is_global(sp, l)), default=0)

    ops: List[Op] = [("COPYIN", 0, 0, 0, d4)]
    if n_kv == 1 and n_q == 4:
        ops.append(("COPYIN", 2, QKV_BASE, io_rope_s, 2 * rot_s_b))
        if rot_g_b:
            ops.append(("COPYIN", 2, QKV_GLOBAL_BASE, io_rope_g, 2 * rot_g_b))
    elif n_kv == 1 and n_q == 8:
        for bank in (2, 3):
            ops.append(("COPYIN", bank, QKV_BASE, io_rope_s, 2 * rot_s_b))
            if rot_g_b:
                ops.append(("COPYIN", bank, QKV_GLOBAL_BASE, io_rope_g, 2 * rot_g_b))
    else:
        for bank in (2, 3):
            for g in range(n_kv // 2):
                ops.append(("COPYIN", bank, QKV_BASE + g * gb_s, io_rope_s, 2 * rot_s_b))
                if rot_g_b:
                    ops.append(("COPYIN", bank, QKV_GLOBAL_BASE + g * gb_g, io_rope_g, 2 * rot_g_b))

    if d_ple > 0:
        d_ple4 = d_ple // 4
        h_pmp = _ps_rows(tn["ple_model_proj"])
        ops.append(("LOADACT", 0, 0, d // 128))
        ops += _gemv(tn["ple_model_proj"], SUB_PROJ, (2, 0, 2, h_pmp // 4))
        ops.append(("COPYIN", 3, 0, io_ple, n_layers * d_ple4))
        for l in range(n_layers):
            gm_ppn = gm(f"L{l}.ple_proj_norm") if f"L{l}.ple_proj_norm" in tn else gm("ple_proj_norm")
            ops.append(("NORM", NORM_RMS, d_ple, 2, l * d_ple4, 0, 0, 1, 0, gm_ppn, 0))
            ops.append(("NORM", NORM_POST_SCALE, d_ple, 3, l * d_ple4, 1, 0, 0, AUX_BASE + l * d_ple4, -1, 0, BF16_INV_SQRT2, 0))

    res_bank = 0
    for l in range(n_layers):
        other = res_bank ^ 1
        is_glob = _is_global(sp, l)
        hd = hd_g if is_glob else hd_s
        hd4 = hd // 4
        rot_p = (rot_g if (is_glob and rot_g > 0) else rot_s)
        rot_b = rot_p // 4
        win_base = QKV_GLOBAL_BASE if (is_glob and rot_g > 0) else QKV_BASE
        gb = gb_g if (is_glob and rot_g > 0) else gb_s
        is_shared = int(l >= first_shared)
        k_eq_v = int(bool(layer_k_eq_v[l]))
        kv_src = (last_ns_global if is_glob else last_ns_local) if is_shared else l
        scale_val = sp.get("attn_scale", 0.0) or (1.0 / math.sqrt(hd))
        scale_q12 = int(round(scale_val * 4096.0))
        d_ff_l = int((sp.get("d_ff_shared") or sp["d_ff"]) if is_shared else sp["d_ff"])

        ops.append(("NORM", NORM_RMS, d, res_bank, 0, 0, 0, other, 0, gm(f"L{l}.input_norm"), 1))

        def _qk_norm(bank: int, body_off: int, n_real_q: int, do_k: bool) -> None:
            if not has_qk:
                return
            for qi in range(n_real_q):
                ops.append(("NORM", NORM_RMS, hd, bank, body_off + qi * hd4, 0, 0, bank, body_off + qi * hd4, gm(f"L{l}.q_norm"), 0))
            if do_k:
                ops.append(("NORM", NORM_RMS, hd, bank, body_off + 4 * hd4, 0, 0, bank, body_off + 4 * hd4, gm(f"L{l}.k_norm"), 0))

        def _gqa_op(h: int, qb: int, qo: int, ob: int, oo: int, sh: int) -> Op:
            return ("GQA", l, h, qb, qo, ob, oo, hd, scale_q12, v_norm, k_eq_v, sh, rot_p, kv_src, h)

        if n_kv == 1 and n_q == 4:
            t_qkv = tn[f"L{l}.qkv"]
            body = win_base + 2 * rot_b
            ops += _gemv(t_qkv, SUB_PROJ, (2, body, 2, body + _ps_rows(t_qkv) // 4))
            _qk_norm(2, body, 4, not is_shared)
            ops.append(_gqa_op(0, 2, win_base, other, 0, is_shared))
            ops.append(("WAIT",))
        elif n_kv == 1 and n_q == 8:
            t0, t1 = tn[f"L{l}.qkv_p0"], tn[f"L{l}.qkv_p1"]
            body = win_base + 2 * rot_b
            ops += _gemv(t0, SUB_PROJ, (2, body, 2, body + _ps_rows(t0) // 4))
            ops += _gemv(t1, SUB_PROJ, (3, body, 3, body + _ps_rows(t1) // 4))
            _qk_norm(2, body, 4, not is_shared)
            _qk_norm(3, body, 4, False)
            ops.append(_gqa_op(0, 2, win_base, other, 0, is_shared))
            ops.append(("WAIT",))
            ops.append(_gqa_op(0, 3, win_base, other, 4 * hd4, 1))
            ops.append(("WAIT",))
        else:
            for g in range(n_kv // 2):
                body = win_base + g * gb + 2 * rot_b
                ops += _gemv(tn[f"L{l}.qkv_g{g}"], SUB_PROJ, (2, body, 3, body))
                if g > 0 and has_qk:
                    ops.append(("WAIT",))
                _qk_norm(2, body, 4, not is_shared)
                _qk_norm(3, body, 4, not is_shared)
                for h, bank in ((g, 2), (g + n_kv // 2, 3)):
                    ops.append(_gqa_op(h, bank, win_base + g * gb, other, h * 4 * hd4, is_shared))
            ops.append(("WAIT",))

        ops.append(("LOADACT", other, 0, (n_q * hd) // 128))
        if has_post:
            ops += _gemv(tn[f"L{l}.o"], SUB_PROJ, (2, 0, 2, h_res // 4))
            ops.append(("NORM", NORM_RMS, d, 2, 0, 0, 0, 3, 0, gm(f"L{l}.post_attn_norm"), 0))
            ops.append(("NORM", NORM_RESADD, d, res_bank, 0, 3, 0, other, 0, -1, 0))
        else:
            ops += _gemv(tn[f"L{l}.o"], SUB_PROJ, (2, 0, 3, 0))
            ops.append(("NORM", NORM_RESADD, h_res, res_bank, 0, 2, 0, other, 0, -1, 0))
            ops.append(("NORM", NORM_RESADD, d - h_res, res_bank, h_res // 4, 3, 0, other, h_res // 4, -1, 0))
        res_bank ^= 1
        other = res_bank ^ 1

        ffn_in_norm = f"L{l}.pre_ffn_norm" if has_post else f"L{l}.post_attn_norm"
        ops.append(("NORM", NORM_RMS, d, res_bank, 0, 0, 0, other, 0, gm(ffn_in_norm), 1))
        ops += _gemv(tn[f"L{l}.gate_up"], SUB_PROJ, (2, 0, 3, 0))
        ops.append(("NORM", act_mode, d_ff_l, 2, 0, 3, 0, other, 0, -1, 1))
        if has_post:
            ops += _gemv(tn[f"L{l}.down"], SUB_PROJ, (2, 0, 2, h_res // 4))
            ops.append(("NORM", NORM_RMS, d, 2, 0, 0, 0, 3, 0, gm(f"L{l}.post_ffn_norm"), 0))
            if d_ple == 0 and layer_scalars:
                ops.append(("NORM", NORM_POST_SCALE, d, res_bank, 0, 3, 0, other, 0, -1, 0, layer_scalars[l], 0))
            else:
                ops.append(("NORM", NORM_RESADD, d, res_bank, 0, 3, 0, other, 0, -1, 0))
        else:
            ops += _gemv(tn[f"L{l}.down"], SUB_PROJ, (2, 0, 3, 0))
            ops.append(("NORM", NORM_RESADD, h_res, res_bank, 0, 2, 0, other, 0, -1, 0))
            ops.append(("NORM", NORM_RESADD, d - h_res, res_bank, h_res // 4, 3, 0, other, h_res // 4, -1, 0))
        res_bank ^= 1
        other = res_bank ^ 1

        if d_ple > 0:
            d_ple4 = d_ple // 4
            h_pg = _ps_rows(tn[f"L{l}.ple_gate"])
            ops.append(("LOADACT", res_bank, 0, d // 128))
            ops += _gemv(tn[f"L{l}.ple_gate"], SUB_PROJ, (2, 0, 2, h_pg // 4))
            ops.append(("NORM", NORM_GEGLU, d_ple, 2, 0, 0, AUX_BASE + l * d_ple4, 3, 0, -1, 1))
            ops += _gemv(tn[f"L{l}.ple_proj"], SUB_PROJ, (2, 0, 2, h_res // 4))
            ops.append(("NORM", NORM_RMS, d, 2, 0, 0, 0, 3, 0, gm(f"L{l}.post_ple_norm"), 0))
            sc = layer_scalars[l] if layer_scalars else 0x3F80
            ops.append(("NORM", NORM_POST_SCALE, d, res_bank, 0, 3, 0, other, 0, -1, 0, sc, 0))
            res_bank ^= 1
            other = res_bank ^ 1

    ops.append(("NORM", NORM_RMS, d, res_bank, 0, 0, 0, other, 0, gm("final_norm"), 1))
    ops += _gemv(tn["lm_head"], SUB_ARGMAX, (0, 0, 0, 0))
    assert_lane_disjoint(ops)
    eps_1e5 = int(sp["rms_eps"] >= 5e-6)
    softcap_x100 = int(round(sp.get("logit_softcap", 0.0) * 100.0))
    q_dim_s = n_q * hd_s
    header = [d, q_dim_s, n_layers, n_kv, hd_s, sp["vocab_size"], eps_1e5, man["ps_btt_log2"]]
    if hd_g != hd_s or hd_s != 128 or rot_g > 0 or d_ple > 0 or softcap_x100 > 0:
        header += [hd_g, rot_s, rot_g, d_ple, softcap_x100]
    return header, ops


def rope_table(theta: float, ctx_cap: int, head_dim: int = HD, rot_pairs: int = 0) -> np.ndarray:
    """`(ctx_cap, 2 * rot_pairs)` int16: Q1.14 cos then sin of `pos * theta^(-2p / head_dim)`."""
    rp = rot_pairs or (head_dim // 2)
    p = np.arange(rp, dtype=np.float64)
    ang = np.arange(ctx_cap, dtype=np.float64)[:, None] * (1.0 / theta ** (2.0 * p / head_dim))[None, :]
    q = lambda v: np.clip(np.rint(v * 16384.0), -32768, 32767).astype(np.int16)  # noqa: E731
    return np.concatenate([q(np.cos(ang)), q(np.sin(ang))], axis=1)


def write_plan(pkg: Path, ctx_cap: int = 4096, n_layers: int = -1) -> Path:
    man = json.loads((pkg / "manifest.json").read_text())
    sp = man["spec"]
    header, ops = build_plan(man, n_layers)
    model_line = header[:8] + [ctx_cap] + header[8:]
    lines = ["SLLMPLAN 1", "MODEL " + " ".join(map(str, model_line))]
    lines += [" ".join(map(str, op)) for op in ops]
    (pkg / "plan.txt").write_text("\n".join(lines) + "\n")
    rot_s, rot_g = _rope_params(sp)
    tab = rope_table(sp["rope_theta_local"], ctx_cap, sp["head_dim_sliding"], rot_s)
    if rot_g > 0:
        tab_g = rope_table(sp["rope_theta_global"], ctx_cap, sp["head_dim_global"], rot_g)
        tab = np.concatenate([tab, tab_g], axis=1)
    tab.tofile(pkg / "rope.bin")
    return pkg / "plan.txt"


def attn_scale_q12() -> int:
    return int(round(4096.0 / math.sqrt(HD)))


if __name__ == "__main__":
    import sys

    print(write_plan(Path(sys.argv[1]), *(int(v) for v in sys.argv[2:4])))
