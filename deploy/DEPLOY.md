# SLLM ("SLL1") Deployment Guide — AMD RealDigital RFSoC 4x2

## 1. Release Contents
- `sllm_rfsoc4x2.bit` & `sllm_rfsoc4x2.hwh` — Single shared Vivado 2025.2 bitstream (`xczu48dr-ffvg1517-2-e`, single synchronous `300.000 MHz` `ddr4_0/c0_ddr4_ui_clk` domain with `0` PL-to-PL async CDCs, 4 independent PS DDRC ports `HPC0+HP0+HP2+HP3`, generic Siderix-compiled compute & control cores + `0`-DSP board-specific RFSoC 4x2 wrapper).
- `tools/convert_sllm.py` — Hugging Face `.safetensors` / GGUF converter into W4-g128 `E6M10` PS/PL pairs (column-aligned PS chunks that never straddle a 2 MiB page, linear PL chunks, host-mmap embeddings).
- `deploy/sllm_plan.py` — per-token decode plan (`plan.txt` + `rope.bin`) consumed by the board runtime.
- `deploy/sllm_driver.py`, `deploy/sllm_tui.py`, & `deploy/dcache_clean.c` — board runtime, interactive Terminal UI, runtime 2 MiB hugepage PS weight loader + ARM DCache clean helper, and PL DDR4 streamer.
- `deploy/spec_decode.py` & `deploy/serve_sllm.py` — Lossless speculative decoding and OpenAI-compatible HTTP server.
- `bench/ddr_bw_sweep.py` & `bench/run_sllm_bench.py` — Hardware Hummingbird Fig. 9B DDR4 bandwidth sweep and head-to-head benchmark suite.

## 2. RFSoC 4x2 Pre-Flight Safety Checklist
1. **Check `/boot/boot.py`:** RFSoC-PYNQ images ship `/boot/boot.py` which loads `base.bit` on boot. Ensure you run `sllm_driver.py` or `ddr_bw_sweep.py` as `root` (`sudo -E python3 ...`) after boot completes so `Overlay("sllm_rfsoc4x2.bit")` cleanly replaces `base.bit`.
2. **Verify `MANIFEST.sha256`:**
   ```bash
   sha256sum -c MANIFEST.sha256
   ```
3. **PL DDR4 Part Geometry Note (Board Revision Check):**
   - RealDigital's RFSoC 4x2 schematic lists Micron `MT40A512M16LY-062E` (`4 GiB`, 16-row) while RFSoC-PYNQ reference overlays configure Vivado `ddr4_0` MIG with `MT40A1G16RC-062E` (`4 GiB`, 17-row) using `ROW_COLUMN_BANK` mapping (AMD PG150 optimal for sequential traffic).
   - Before loading full multi-GB models on a new board revision, run `bench/ddr_bw_sweep.py --size-mb 64` first and verify `STATUS[4] == 1` (`ddr4_calib_done`) and `CSUM == OK` across all sweep points!
4. **PS weight placement without a boot change:** the driver raises `/proc/sys/vm/nr_hugepages` at run time (after `drop_caches` and `compact_memory`), maps the pages, cleans the data cache to DDR (HP ports are not coherent), and restores `nr_hugepages` on exit. Llama-3-8B needs 1,025 pages (2.15 GB) of the board's 3.9 GB; the KV cache lives in PL DDR4 after the PL weights.

## 3. Step-by-Step Board Bring-Up & Benchmarking
### Step A: Reproduce Hummingbird Fig. 9B on Live RFSoC 4x2 Silicon
```bash
sudo -E python3 bench/ddr_bw_sweep.py \
  --bitstream sllm_rfsoc4x2.bit \
  --clock-mhz 300.0 \
  --size-mb 64 \
  --out-json live_ddr_sweep.json \
  --out-csv live_ddr_sweep.csv
```
Verify:
- `ps_col` (`BTT = 16 KiB` / `8 KiB`) vs `ps_disjoint` (disjoint-stripe baseline) shows the expected Fig. 9B bandwidth cliff and `>= 90–94%` physical MBU on `ps_col`!
- `pl_512b` (`ARLEN = 63`, `ROW_COLUMN_BANK`) achieves `>= 90–94%` physical MBU (`~17.5–18.2 GB/s`).
- `dual_col_512b` sustains `~34.5–36.2 GB/s` aggregate with `CSUM = OK` and `0` AXI errors.

### Step B: Convert a Model (On Host Workstation)
```bash
python3 tools/convert_sllm.py --model llama3-8b --src /path/to/Meta-Llama-3-8B --out ./llama3_8b_sllm
python3 deploy/sllm_plan.py ./llama3_8b_sllm 1024
```
Llama-architecture presets (4 query heads per KV head, `head_dim` 128, no attention bias): `llama3-8b`, `mistral-7b-v0.3`, `mistral-nemo-12b` (`--ps-budget-mib` caps the PS share; the rest spills to PL DDR4).

### Step C: Reference and Board Decode
```bash
sudo -E python3 deploy/sllm_driver.py --bit sllm_rfsoc4x2.bit --pkg ./llama3_8b_sllm \
  --workdir . --ctx 128 --new 32 <prompt token ids>                             # board
```
Every `HW` line must equal the `REF` line of the same position (token and FP32 logit bits). `--split-head` times the body and the `lm_head` as separate runs.
The driver copies the embedding table into PL DDR4 after the KV cache when it fits; otherwise rows come from `embed.bin` and their file reads count in the wall time.
