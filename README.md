# SLLM: Serving LLM from FPGA Powered by Siderix

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg" alt="License: GPL-3.0-or-later"></a>
  <img src="https://img.shields.io/badge/Board-RFSoC_4x2_(XCZU48DR)-D55E00.svg" alt="AMD RFSoC 4x2 XCZU48DR">
  <img src="https://img.shields.io/badge/Llama_3-8B-009E73.svg" alt="Llama 3 | 8B">
  <img src="https://img.shields.io/badge/Mistral-7B_%C2%B7_Nemo_12B-009E73.svg" alt="Mistral | 7B · Nemo 12B">
  <img src="https://img.shields.io/badge/Qwen_3-4B_%C2%B7_8B-009E73.svg" alt="Qwen 3 | 4B · 8B">
  <img src="https://img.shields.io/badge/Gemma_4-E2B_%C2%B7_E4B-009E73.svg" alt="Gemma 4 | E2B · E4B">
  <a href="https://siderix.io"><img src="https://img.shields.io/badge/Compiled_with-Siderix-black.svg" alt="Compiled with Siderix"></a>
</p>

**SLLM** (*Siderix LLM*) is an open-source FPGA LLM inference accelerator for the **AMD RFSoC 4x2**, streaming W4-g128 (`E6M10`) weights concurrently across PS and PL DDR4. **Powered by [Siderix](https://siderix.io)**, SLLM was designed, compiled, and verified on physical silicon end-to-end in **3 days** through agentic hardware/software development with **Antigravity** (using Gemini).

The design separates reusable compute and control cores compiled to Verilog by [Siderix](https://siderix.io) from a thin RFSoC 4x2 board wrapper (`rtl/sllm_fabric.v`), and includes Vivado 2025.2 build scripts, XSim testbenches, a Hugging Face model converter, and an interactive RFSoC 4x2 runtime and Terminal UI.

<p align="center">
  <img src="docs/sllm_tui_demo.webp" alt="SLLM interactive Terminal UI running live on AMD RFSoC 4x2" width="100%">
</p>
<p align="center">
  <em>Live recording on AMD RFSoC 4x2: 7-model catalog, PS + PL DDR4 weight loading, greedy (<code>ARGMAX</code>) and hardware <code>TOPK64</code> sampling with live dual-DDR4 telemetry.</em>
</p>

## Benchmarks

Evaluated on AMD RFSoC 4x2 (single shared bitstream across all 7 models):
- Official Hugging Face checkpoints quantized to W4-g128 (`E6M10` scales) with an INT8 KV cache.
- Greedy decoding (`B = 1`, 32 prompt + 32 generated tokens, `ps_arlen = 63`, `pl_arlen = 63`) with the full `lm_head` running on the FPGA and included in every reported latency.
- Output tokens and FP32 logits match the quantized reference decoder across all evaluated positions.

| Model | Prefill (Fabric / Wall) | Decode Latency (Fabric / Wall) | Decode Throughput (Fabric / Wall) |
| :--- | ---: | ---: | ---: |
| **Llama 3 \| 8B** | 8.89 / 8.86 tok/s | 112.66 / 112.97 ms | **8.88 / 8.85 tok/s** |
| **Mistral \| 7B v0.3** | 9.39 / 9.33 tok/s | 107.16 / 107.54 ms | **9.33 / 9.30 tok/s** |
| **Mistral \| Nemo 12B** | 4.67 / 4.49 tok/s | 214.65 / 218.39 ms | **4.66 / 4.58 tok/s** |
| **Qwen 3 \| 4B** | 15.94 / 15.74 tok/s | 63.23 / 64.05 ms | **15.82 / 15.61 tok/s** |
| **Qwen 3 \| 8B** | 8.71 / 8.64 tok/s | 115.23 / 116.15 ms | **8.68 / 8.61 tok/s** |
| **Gemma 4 \| E2B** | 26.38 / 23.99 tok/s | 38.48 / 42.27 ms | **25.99 / 23.66 tok/s** |
| **Gemma 4 \| E4B** | 13.42 / 11.26 tok/s | 75.16 / 85.32 ms | **13.31 / 11.72 tok/s** |

- **Dual-DDR4 memory bandwidth (64 MiB/ch):** PS DDR4 **`18.20 GB/s`** (`94.8%` of `19.2 GB/s`), PL DDR4 **`17.82 GB/s`** (`92.8%`), simultaneous PS + PL **`35.64 GB/s`** (`92.8%` of `38.4 GB/s`).

### Comparison with Hummingbird

Hummingbird results are cited from Hummingbird (ICCAD '25, `arXiv:2507.03308`), Table V (`B = 1`, `32:32`, W4 `Llama-3-8B`).

| System | Device and Memory | Clock | LUT / FF / DSP / BRAM36 / URAM | Weights (KV Cache) | Context | tok/s | Norm.Perf |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: |
| **SLLM (RFSoC 4x2)** | XCZU48DR, PS + PL DDR4-2400 (38.4 GB/s) | 300 MHz | **73.5K / 83.7K / 400 / 161.5 / 32** | W4-g128 `E6M10` (INT8) | 32:32, `lm_head` on FPGA | **8.85** *(8.88 fabric)* | **10.11** *(10.15)* |
| Hummingbird-ZCU104 | XCZU7EV, PS DDR4-2133 + PL DIMM (34.1 GB/s) | 266 MHz | 66K / 92K / 362 / 133 / 40 | W4 GPTQ (INT8) | 32:32 | 8.6 | 9.83 |
| Hummingbird-KV260 | XCZU5EV, PS DDR4-2400 (19.2 GB/s) | 300 MHz | 26K / 35K / 179 / 59 / 18 | W4 GPTQ (INT8) | 32:32 | 4.8 | 5.48 |
| Hummingbird-U250 | Alveo U250, 4× DDR4-2400 (76.8 GB/s) | 300 MHz | 168K / 218K / 771 / 361 / 76 | W4 GPTQ (INT8) | 32:32 | 19.4 | 22.17 |

- `Norm.Perf = tok/s × (8 / 7)` (7B-normalized dense W4 metric from `arXiv:2507.03308`).
- SLLM reports end-to-end wall-clock throughput (with fabric-only in parentheses) and runs the full `128,256`-vocab `lm_head` on the FPGA; Hummingbird keeps embeddings off-chip and does not state whether `lm_head` is included in `8.6 tok/s`.
- All resource figures are post-route Vivado counts; SLLM's `73.5K` LUT includes the `13.9K`-LUT AMD PL DDR4 MIG controller and `1.2K`-LUT PS/debug support.

See [`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md) for DDR4 sweep tables, XSim verification summaries, and architectural notes.

## FPGA Implementation

Built with Vivado 2025.2 targeting `xczu48dr-ffvg1517-2-e` on a single synchronous `300.0 MHz` clock domain (`ddr4_0/c0_ddr4_ui_clk`):

- **Timing & Signoff:** All timing checks pass (`WNS = +0.062 ns`, `WHS = +0.010 ns`, `WPWS = +0.039 ns`) with `0` routing, DRC, or unsafe CDC errors.
- **Utilization:** `73,490` LUT (`17.28%`), `83,673` FF (`9.84%`, `0` latches), `400` DSP48E2 (`9.36%`), `161.5` BRAM36 (`14.95%`), `32` URAM288 (`40.00%`).

| Block | Role | LUT | DSP48E2 |
| :--- | :--- | ---: | ---: |
| `sllm_gemv_512` (×2, PS + PL) | Compute core (Siderix) | 22,981 | 268 |
| `sllm_gqa_rope` | Compute core (Siderix) | 15,689 | 120 |
| `sllm_vec_norm` | Compute core (Siderix) | 8,772 | 8 |
| `sllm_ctl` (attention lane + merge) | Control core (Siderix) | 3,150 | 1 |
| `sllm_fabric` | RFSoC 4x2 board wrapper | 7,823 | 0 |
| `ddr4_0` (AMD MIG) | PL DDR4-2400 controller (AMD IP) | 13,889 | 3 |
| PS8 interconnect / resets / debug | Platform support | 1,186 | 0 |
| **Total** | | **73,490** | **400** |

*Implementation notes: external `ddr4_pl_reset_n` has no output delay constraint, and Vivado reports 4 debug-hub CE CDC warnings and 6 LUT-driven async reset warnings inherited from platform IP.*

## Architecture Overview

1. **Generic Siderix-compiled cores (`rtl/sllm_{gemv_512,vec_norm,gqa_rope,ctl}.v`):**
   - Two `sllm_gemv_512` W4-g128 matrix-vector engines (one per DDR4 channel) with fused `ARGMAX` and `TOPK64` emission.
   - `sllm_vec_norm` supporting RMSNorm (`eps = 1e-5 / 1e-6`, `gamma` or `no_gamma`), SwiGLU (`SiLU`), GeGLU (`GeLU`), residual add, and post-scale.
   - `sllm_gqa_rope` supporting `head_dim = 128 / 256 / 512`, proportional RoPE, weightless `v_norm`, `k_eq_v`, `kv_shared`, and shared 4-head online softmax.
   - `sllm_ctl` running the attention lane and `lm_head` reduction concurrently alongside the main GEMV lane.
2. **Board-specific RFSoC 4x2 wrapper (`rtl/sllm_fabric.v`, `0` DSP):**
   - 4-port PS DDR4 column-striped AXI4 reader (`HPC0`, `HP0`, `HP2`, `HP3`) keeping all four 128-bit stripes of each 16 KiB tile inside the same open DRAM row (`18.20 GB/s`, `94.8%` MBU).
   - Native 512-bit PL DDR4 MIG AXI4 arbiter (`17.82 GB/s`, `92.8%` MBU) sharing one 300 MHz clock domain with zero PL-to-PL async CDCs.
   - 4 × 32K × 64-bit zero-cascade `URAM288` activation scratchpads, W4 512-bit stream demux, AXI-Lite CSR/descriptor interface, and main-lane descriptor sequencer.
3. **Declarative per-token schedule (`deploy/sllm_plan.py`):**
   - Generates `plan.txt` + `rope.bin` once per converted checkpoint; `deploy/sllm_driver.py` lowers descriptors into `IO_BRAM` once at load time and patches only position fields per token.

## Repository Layout

```text
sllm/
├── rtl/                  # Compiled Siderix RTL (sllm_{gemv_512,vec_norm,gqa_rope,ctl}.v) + sllm_fabric.v
├── foundry/              # Standalone Vivado 2025.2 build scripts (build_rfsoc4x2.tcl, vivado/*.tcl), XDC
├── deploy/               # Board driver (sllm_driver.py), TUI (sllm_tui.py), planner (sllm_plan.py), DEPLOY.md
├── tools/                # Hugging Face W4-g128 converter (convert_sllm.py), release packager
├── bench/                # DDR4 sweep, Vivado XSim testbenches (kernels, full SoC, golden vectors)
└── docs/                 # BENCHMARK_REPORT.md, DESIGN_REPORT.md
```

Prebuilt RFSoC 4x2 bitstreams (`sllm_rfsoc4x2.bit` and `.hwh`) are available on the [Latest Release](https://github.com/siderix/sllm/releases/latest) page.

## Quickstart

### 1. Simulate & Build (Vivado 2025.2)
```bash
bash bench/run_xsim_kernels.sh   # 27 kernel tests
bash bench/run_xsim_soc.sh       # full SoC, ideal & modeled JEDEC DDR4
vivado -mode batch -source foundry/build_rfsoc4x2.tcl -tclargs ./build/vivado bitstream
```

### 2. Convert a Model and Decode on RFSoC 4x2
See [`deploy/DEPLOY.md`](deploy/DEPLOY.md) for board setup, then:
```bash
python3 tools/convert_sllm.py --model llama3-8b --src /path/to/Meta-Llama-3-8B --out ./llama3_8b_sllm
python3 deploy/sllm_plan.py ./llama3_8b_sllm 1024
sudo -E python3 deploy/sllm_driver.py --bit sllm_rfsoc4x2.bit --pkg ./llama3_8b_sllm \
  --workdir . --ctx 128 --new 32 --ps-arlen 63 --pl-arlen 63 <prompt token ids>

# Or launch the interactive Terminal UI (model picker, weight loader, mode switcher, live tok/s HUD):
sudo -E python3 deploy/sllm_tui.py --bit sllm_rfsoc4x2.bit --models-dir ./models --ctx 1024
```
Model weights are not distributed with SLLM. Download them under their own licenses.

## Acknowledgments

- We gratefully acknowledge the authors of **Hummingbird** (ICCAD '25), whose dual-channel DDR4 LLM accelerator architecture inspired SLLM's memory-system design and evaluation methodology.
- We thank [Dr. Yanying Lin](https://yanyinglin.github.io/) for helpful discussions.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [`LICENSE`](LICENSE).
Copyright (c) 2026 [Wuqiong Zhao](https://wqzhao.org) `<wqzhao@ucsd.edu>`.
