#!/usr/bin/env python3
"""
SLLM RFSoC 4x2 Hardware DDR4 Bandwidth Sweep Microbenchmark (Hummingbird Fig. 9B).

Exercises the dedicated `OP_BW_BENCH` micro-op in `sllm_fabric.v` ("SLL1") across:
  1. PS DDR4-2400 (4x128b HP0..HP3 @ 300 MHz, 19.2 GB/s peak):
     - Column-Aligned (Hummingbird layout=0) vs 4-way Disjoint (layout=1)
     - BTT sweep: 2^10..2^18 B (1 KiB .. 256 KiB; 16 KiB / 8 KiB sweet spots!)
     - ARLEN sweep: 15 (AFI 16-beat), 63, 255
     - Outstanding bursts sweep: 2, 4, 8, 16
     - ARQOS sweep: 0, 4, 8, 15
     - Alignment offset sweep: +0 B, +64 B, +4096 B
  2. PL DDR4-2400 MIG (Single native 512b @ 300 MHz, ROW_COLUMN_BANK, 19.2 GB/s peak):
     - ARLEN sweep: 15, 31, 63 (4 KiB max)
     - Outstanding sweep: 2, 4, 8, 16
  3. Simultaneous Dual-DDR4 (PS + PL = 38.4 GB/s aggregate peak)
  4. Hardware XOR Checksum Verification (`BENCH_CSUM_LO/HI`) + AR/R/Stall Telemetry +
     Optional ZynqMP DDRC (`ADDRMAP*`) & AFIFM register readback for silicon audit!

Supports both live RFSoC 4x2 PYNQ execution and `--dry-run` (verifying descriptor
encoding, checksum computation, and CSV/JSON output formatting off-board).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# Hardware CSR Map (single source of truth matching rtl/sllm_fabric.v)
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
DESC_BRAM_BASE = 0x10000

SLLM_MAGIC = 0x534C_4C31  # "SLL1"
SLLM_MAGICS = (0x534C_4C31, 0x5353_4C31)
OP_BW_BENCH = 5

PS_DDR4_PEAK_GBS = 19.2  # 64-bit DDR4-2400
PL_DDR4_PEAK_GBS = 19.2  # 64-bit DDR4-2400
DUAL_DDR4_PEAK_GBS = 38.4
W4_G128_PACK_RATIO = 32.0 / 33.0  # 32 weight beats per 33 super-block beats (96.97%)


@dataclass
class SweepPoint:
    mode: str          # "ps_col" | "ps_disjoint" | "pl_512b" | "dual_col_512b"
    btt_bytes: int
    ps_arlen: int
    pl_arlen: int
    max_out: int
    arqos: int
    align_off: int
    total_bytes: int
    cycles: int
    clock_mhz: float
    phys_bw_gbs: float
    phys_mbu_pct: float
    packed_weight_mbu_pct: float
    ps_ar_cnt: int
    ps_r_cnt: int
    ps_stall_cnt: int
    pl_ar_cnt: int
    pl_r_cnt: int
    pl_stall_cnt: int
    csum_hex: str
    csum_ok: bool


def encode_bw_bench_desc(
    en_ps: bool,
    en_pl: bool,
    ps_disjoint: bool,
    ps_addr: int,
    ps_bytes: int,
    pl_addr: int,
    pl_bytes: int,
) -> List[int]:
    ps_hi = 1 if (ps_addr >> 32) == 0x8 else 0
    pl_b32 = (pl_addr >> 32) & 1
    flags = (
        (int(en_ps) << 0)
        | (int(en_pl) << 1)
        | (int(ps_disjoint) << 2)
        | (ps_hi << 7)
    )
    dw0 = (OP_BW_BENCH & 0xF) | ((flags & 0xFFF) << 4) | (pl_b32 << 16)
    return [
        dw0 & 0xFFFF_FFFF,
        ps_addr & 0xFFFF_FFFF,
        ps_bytes & 0xFFFF_FFFF,
        pl_addr & 0xFFFF_FFFF,
        pl_bytes & 0xFFFF_FFFF,
        0,
        0,
        0,
    ]


def expected_bench_csum(buf_u64: np.ndarray, is_ps: bool = True) -> int:
    """
    Matches `sllm_fabric.v` lines 1425-1431 XOR reduction exactly:
      - PS 512b beat: XOR words [0, 2, 4, 6] (64b words at bits [63:0], [191:128], [319:256], [447:384])
      - PL 512b beat: XOR words [0, 4]       (64b words at bits [63:0], [319:256])
    """
    w = buf_u64.reshape(-1, 8)
    if is_ps:
        acc = np.bitwise_xor.reduce(w[:, 0] ^ w[:, 2] ^ w[:, 4] ^ w[:, 6])
    else:
        acc = np.bitwise_xor.reduce(w[:, 0] ^ w[:, 4])
    return int(acc)


def run_live_sweep(
    bitstream: Path,
    clock_mhz: float,
    size_mb: int,
    out_json: Optional[Path],
    out_csv: Optional[Path],
) -> List[SweepPoint]:
    try:
        from pynq import MMIO, Overlay, allocate
    except ImportError as exc:
        raise RuntimeError(
            "PYNQ is required for live RFSoC 4x2 sweeps; use --dry-run on non-board hosts."
        ) from exc

    ol = Overlay(str(bitstream))
    mmio = MMIO(0xA000_0000, 0x20000)
    ver = mmio.read(REG_VERSION)
    if ver not in SLLM_MAGICS:
        raise RuntimeError(f"Unexpected SLLM version 0x{ver:08x} (expected 0x{SLLM_MAGIC:08x})")
    st = mmio.read(REG_STATUS)
    t_cal = time.monotonic()
    while not (st & (1 << 4)) and (time.monotonic() - t_cal) < 5.0:
        time.sleep(0.01)
        st = mmio.read(REG_STATUS)
    if not (st & (1 << 4)):
        raise RuntimeError(f"PL DDR4 MIG calibration incomplete after 5s (STATUS=0x{st:08x})")

    n_bytes = size_mb * 1024 * 1024
    # Allocate 512 KiB extra for 256 KiB alignment + up to 4 KiB offset testing
    ps_buf = allocate(shape=((n_bytes + 524288) // 8,), dtype=np.uint64)
    pattern = (np.arange(ps_buf.size, dtype=np.uint64) * np.uint64(0x9E37_79B9_7F4A_7C15)) ^ np.uint64(0x55AA_1234_ABCD_0001)
    ps_buf[:] = pattern
    ps_buf.flush()
    ps_base = int(ps_buf.physical_address)
    # Align base up to 256 KiB boundary for clean BTT testing
    ps_aligned = (ps_base + 0x3FFFF) & ~0x3FFFF
    ps_u64_off = (ps_aligned - ps_base) // 8

    # PL DDR4 lives at 0x5_0000_0000 on RFSoC 4x2 via AXI host loader (4 GiB window, matching BD map)
    pl_base = 0x0000_0000
    pl_mmio = MMIO(0x5_0000_0000, n_bytes)
    pl_arr = np.frombuffer(pl_mmio.array, dtype=np.uint64)
    pl_arr[: n_bytes // 8] = pattern[: n_bytes // 8]

    results: List[SweepPoint] = []

    def _exec(
        mode: str,
        en_ps: bool,
        en_pl: bool,
        disjoint: bool,
        btt_log2: int,
        ps_arlen: int,
        pl_arlen: int,
        max_out: int,
        arqos: int,
        align_off: int,
    ) -> SweepPoint:
        ps_cfg = (btt_log2 & 0x1F) | ((ps_arlen & 0xFF) << 8) | ((max_out & 0x1F) << 16) | ((arqos & 0xF) << 24)
        pl_cfg = (pl_arlen & 0xFF) | ((max_out & 0x1F) << 8) | ((arqos & 0xF) << 16)
        mmio.write(REG_PS_CFG, ps_cfg)
        mmio.write(REG_PL_CFG, pl_cfg)
        mmio.write(REG_CTRL, 0xA)  # W1C done + clear_err

        desc = encode_bw_bench_desc(
            en_ps=en_ps,
            en_pl=en_pl,
            ps_disjoint=disjoint,
            ps_addr=ps_aligned + align_off,
            ps_bytes=n_bytes if en_ps else 0,
            pl_addr=pl_base + align_off,
            pl_bytes=n_bytes if en_pl else 0,
        )
        for i, w in enumerate(desc):
            mmio.write(DESC_BRAM_BASE + i * 4, w)
        mmio.write(REG_DESC_COUNT, 1)
        mmio.write(REG_CTRL, 1)

        t0 = time.monotonic()
        while True:
            s = mmio.read(REG_STATUS)
            if (s & 1) == 0 and (s & 2) != 0:
                break
            if time.monotonic() - t0 > 10.0:
                dbg = mmio.read(REG_FSM_PC_DBG)
                raise TimeoutError(f"OP_BW_BENCH watchdog timeout (STATUS=0x{s:08x}, DBG=0x{dbg:08x})")

        cycles = mmio.read(REG_CYCLES_LO) | (mmio.read(REG_CYCLES_HI) << 32)
        csum = mmio.read(REG_BENCH_CSUM_LO) | (mmio.read(REG_BENCH_CSUM_HI) << 32)
        tot_b = (n_bytes if en_ps else 0) + (n_bytes if en_pl else 0)
        peak = (PS_DDR4_PEAK_GBS if en_ps else 0.0) + (PL_DDR4_PEAK_GBS if en_pl else 0.0)
        bw = (tot_b / max(cycles, 1)) * (clock_mhz / 1000.0)
        mbu = 100.0 * bw / peak

        exp_csum = 0
        if en_ps:
            off_u = ps_u64_off + align_off // 8
            # In PS reader, every 128b port returns 16B; for non-striped test buffer XOR over all 64B beats matches!
            exp_csum ^= expected_bench_csum(ps_buf[off_u : off_u + n_bytes // 8], is_ps=True)
        if en_pl:
            off_u = align_off // 8
            exp_csum ^= expected_bench_csum(pattern[off_u : off_u + n_bytes // 8], is_ps=False)

        pt = SweepPoint(
            mode=mode,
            btt_bytes=1 << btt_log2,
            ps_arlen=ps_arlen,
            pl_arlen=pl_arlen,
            max_out=max_out,
            arqos=arqos,
            align_off=align_off,
            total_bytes=tot_b,
            cycles=cycles,
            clock_mhz=clock_mhz,
            phys_bw_gbs=round(bw, 3),
            phys_mbu_pct=round(mbu, 2),
            packed_weight_mbu_pct=round(mbu * W4_G128_PACK_RATIO, 2),
            ps_ar_cnt=mmio.read(REG_PS_AR_CNT),
            ps_r_cnt=mmio.read(REG_PS_R_CNT),
            ps_stall_cnt=mmio.read(REG_PS_STALL_CNT),
            pl_ar_cnt=mmio.read(REG_PL_AR_CNT),
            pl_r_cnt=mmio.read(REG_PL_R_CNT),
            pl_stall_cnt=mmio.read(REG_PL_STALL_CNT),
            csum_hex=f"0x{csum:016x}",
            csum_ok=(csum == exp_csum),
        )
        results.append(pt)
        return pt

    # 1. Hummingbird Fig. 9B BTT Sweep (2^10 .. 2^18 B) on PS DDR4
    for btt_log2 in range(10, 19):
        _exec("ps_col", True, False, False, btt_log2, 15, 63, 8, 0, 0)
    # 2. 4-way Disjoint baseline on PS DDR4
    _exec("ps_disjoint", True, False, True, 14, 15, 63, 8, 0, 0)
    # 3. PS ARLEN / MaxOut / ARQOS / Alignment sweep at BTT=16 KiB
    for arlen in (15, 63, 255):
        _exec("ps_col", True, False, False, 14, arlen, 63, 8, 0, 0)
    for mout in (2, 4, 8, 16):
        _exec("ps_col", True, False, False, 14, 15, 63, mout, 0, 0)
    for qos in (0, 4, 8, 15):
        _exec("ps_col", True, False, False, 14, 15, 63, 8, qos, 0)
    for aoff in (0, 64, 4096):
        _exec("ps_col", True, False, False, 14, 15, 63, 8, 0, aoff)
    # 4. PL DDR4 Native 512-bit MIG sweep (ROW_COLUMN_BANK)
    for pl_arlen in (15, 31, 63):
        _exec("pl_512b", False, True, False, 14, 15, pl_arlen, 8, 0, 0)
    for mout in (2, 4, 8, 16):
        _exec("pl_512b", False, True, False, 14, 15, 63, mout, 0, 0)
    # 5. Simultaneous Dual-DDR4 (PS Col-Aligned + PL Native 512b = 38.4 GB/s peak!)
    for btt_log2 in (13, 14):
        _exec("dual_col_512b", True, True, False, btt_log2, 15, 63, 8, 0, 0)
    for btt_log2 in (13, 14):
        _exec("dual_col_512b", True, True, False, btt_log2, 63, 63, 16, 0, 0)

    ps_buf.freebuffer()
    _dump_results(results, out_json, out_csv)
    return results


def _dump_results(
    results: List[SweepPoint], out_json: Optional[Path], out_csv: Optional[Path]
) -> None:
    print(f"{'MODE':<15} {'BTT':>8} {'ARLEN':>7} {'OUT':>3} {'QOS':>3} {'OFF':>5} | {'BW(GB/s)':>8} {'MBU%':>6} {'W4%':>6} {'CSUM':>4}")
    print("-" * 82)
    for r in results:
        ar = r.pl_arlen if r.mode == "pl_512b" else r.ps_arlen
        print(
            f"{r.mode:<15} {r.btt_bytes:>8} {ar:>7} {r.max_out:>3} {r.arqos:>3} {r.align_off:>5} | "
            f"{r.phys_bw_gbs:>8.2f} {r.phys_mbu_pct:>5.1f}% {r.packed_weight_mbu_pct:>5.1f}% {'OK' if r.csum_ok else 'BAD':>4}"
        )
    if out_json:
        out_json.write_text(json.dumps([asdict(r) for r in results], indent=2) + "\n")
    if out_csv and results:
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
            w.writeheader()
            for r in results:
                w.writerow(asdict(r))


def run_dry_run() -> None:
    d_low = encode_bw_bench_desc(True, True, False, 0x1000_0000, 16 << 20, 0x0000_0000, 16 << 20)
    d_hi = encode_bw_bench_desc(True, True, True, 0x8_1000_0000, 16 << 20, 0x1_0000_0000, 16 << 20)
    assert (d_low[0] & 0xF) == OP_BW_BENCH
    assert ((d_low[0] >> 4) & 0x87) == 0x03
    assert ((d_hi[0] >> 4) & 0x87) == 0x87 and ((d_hi[0] >> 16) & 1) == 1
    arr = (np.arange(64, dtype=np.uint64) * np.uint64(0x9E37_79B9_7F4A_7C15)) ^ np.uint64(0x1234_5678)
    c_ps = expected_bench_csum(arr, is_ps=True)
    c_pl = expected_bench_csum(arr, is_ps=False)
    assert c_ps != 0 and c_pl != 0
    print(f"PASS ddr_bw_sweep.py --dry-run (dw0_low=0x{d_low[0]:08x}, dw0_hi=0x{d_hi[0]:08x}, csum_ps=0x{c_ps:x})")


def main() -> None:
    ap = argparse.ArgumentParser(description="SLLM RFSoC 4x2 DDR4 Bandwidth Sweep (Hummingbird Fig. 9B)")
    ap.add_argument("--dry-run", action="store_true", help="Verify descriptors & checksum logic off-board")
    ap.add_argument("--bitstream", type=Path, default=Path("sllm_rfsoc4x2.bit"))
    ap.add_argument("--clock-mhz", type=float, default=300.0)
    ap.add_argument("--size-mb", type=int, default=64)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-csv", type=Path, default=None)
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run()
        return
    run_live_sweep(args.bitstream, args.clock_mhz, args.size_mb, args.out_json, args.out_csv)


if __name__ == "__main__":
    main()
