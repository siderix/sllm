# SLLM Benchmark Report (AMD RFSoC 4x2)

**Board:** RealDigital RFSoC 4x2 (`xczu48dr-ffvg1517-2-e`): 4 GiB PS DDR4-2400 (64-bit, 19.2 GB/s) + 4 GiB PL DDR4-2400 (64-bit, 19.2 GB/s), 38.4 GB/s aggregate peak.

**Bitstream Signoff (Vivado 2025.2, single synchronous `300.000 MHz` clock `ddr4_0/c0_ddr4_ui_clk`):**
- **Timing:** Setup **`WNS = +0.062 ns`** (`0 / 320,175` failing), Hold **`WHS = +0.010 ns`** (`0 / 319,425` failing), Pulse Width **`WPWS = +0.039 ns`** (`0 / 102,625` failing), Bus Skew min margin **`+12.616 ns`** (`4/4` met). All timing checks pass.
- **Signoff:** `168,085 / 168,085` routable nets cleanly routed, `0` DRC errors, `0` unsafe clock/CDC crossings, `0` critical methodology warnings.
- **Utilization:** `73,490` LUT (`17.28%`), `83,673` FF (`9.84%`, `0` latches), `400` DSP48E2 (`9.36%`), `161.5` BRAM36 (`156` RAMB36 + `11` RAMB18), `32` URAM288 (`40.00%`).

Every figure below is explicitly tagged by provenance:
- **measured:** live execution on physical RFSoC 4x2 silicon;
- **Vivado:** post-route Vivado 2025.2 implementation signoff;
- **XSim:** cycle-accurate Vivado 2025.2 RTL simulation;
- **cited:** Hummingbird (ICCAD '25, `arXiv:2507.03308`), Table V.

---

## 1. Board Decode Benchmarks

Setup:
- Published Hugging Face checkpoints converted to W4 with group size 128 (`E6M10` block scales) and INT8 KV cache.
- Greedy decoding, `B = 1`, 32 prompt tokens + 32 generated tokens (`32:32`), `ps_arlen = 63`, `pl_arlen = 63`, `max_out = 8`.
- The full `lm_head` executes on the FPGA and is included in every latency measurement.
- Every position's output token and FP32 logit bits match our quantized reference model (`0 / 63` mismatches on every model).
- *Fabric* uses the hardware cycle counter (`REG_CYCLES / 300 MHz`). *Wall* measures full host end-to-end time per token including embedding lookup, descriptor position patching, and result readback.

| Model | Prefill Fabric / Wall | Decode Fabric (Mean / Med) | Decode Wall | Decode Throughput (Fabric / Wall) |
| :--- | ---: | ---: | ---: | ---: |
| **Llama 3 \| 8B** | 112.43 / 112.88 ms (8.89 / 8.86 tok/s) | 112.66 / 112.61 ms | 112.97 ms | **8.88 / 8.85 tok/s** |
| **Mistral \| 7B v0.3** | 106.52 / 107.21 ms (9.39 / 9.33 tok/s) | 107.16 / 107.03 ms | 107.54 ms | **9.33 / 9.30 tok/s** |
| **Mistral \| Nemo 12B** | 214.10 / 222.79 ms (4.67 / 4.49 tok/s) | 214.65 / 214.62 ms | 218.39 ms | **4.66 / 4.58 tok/s** |
| **Qwen 3 \| 4B** | 62.72 / 63.55 ms (15.94 / 15.74 tok/s) | 63.23 / 63.21 ms | 64.05 ms | **15.82 / 15.61 tok/s** |
| **Qwen 3 \| 8B** | 114.76 / 115.69 ms (8.71 / 8.64 tok/s) | 115.23 / 115.20 ms | 116.15 ms | **8.68 / 8.61 tok/s** |
| **Gemma 4 \| E2B** | 37.91 / 41.69 ms (26.38 / 23.99 tok/s) | 38.48 / 38.31 ms | 42.27 ms | **25.99 / 23.66 tok/s** |
| **Gemma 4 \| E4B** | 74.50 / 88.82 ms (13.42 / 11.26 tok/s) | 75.16 / 75.17 ms | 85.32 ms | **13.31 / 11.72 tok/s** |

Notes:
- **Same unmodified bitstream across all models:** Every row above (Llama 3, Mistral, Qwen 3, and Gemma 4 — including Gemma 4's `262,144`-vocab tied `lm_head`, GeGLU, `head_dim = 256 / 512`, `v_norm`, KV-shared layers, `p = 0.25` proportional RoPE, per-layer embeddings, and `layer_scalar`) ran on the exact same `300 MHz` RFSoC 4x2 bitstream with zero RTL rebuilds.
- **Host embedding / PLE wall delta:** On Mistral Nemo 12B (`pl_weights.bin` = `3.5 GiB` of `4 GiB` PL DDR4), `embed.bin` (`1.3 GiB`) is served from host storage (`3.74 ms` fabric-to-wall gap vs. `0.31 ms` on Llama 3 8B). On Gemma 4 E2B and E4B, per-layer embedding (PLE) row lookups over HTTP Range (`ple_range_server.py`) account for the `3.79 ms` (E2B) and `10.16 ms` (E4B) fabric-to-wall deltas.
- **Attention-lane concurrency (`sllm_ctl`):** Overlapping GQA attention and `lm_head` reduction with the main GEMV lane reduced Llama 3 8B decode latency from `122.20 ms` (earlier non-overlapped build) to `112.66 ms` (`+8.5%` fabric / `+9.1%` wall speedup).

### Comparison with Hummingbird

Conditions for both: `B = 1`, `Llama-3-8B`, `32:32` short context.

| System | Device & Memory | Peak BW | Clock | LUT / FF / DSP / BRAM36 / URAM | Weights (KV Cache) | tok/s | Norm.Perf | BW.Eff |
| :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| **SLLM (RFSoC 4x2)** | XCZU48DR, PS + PL DDR4-2400 | 38.4 GB/s | 300 MHz | **73.5K / 83.7K / 400 / 161.5 / 32** | W4-g128, `E6M10` (INT8) | **8.85** *(8.88 fabric)* | **10.11** *(10.15)* | **89.2%** |
| Hummingbird-ZCU104 (cited) | XCZU7EV, PS DDR4-2133 + PL DIMM | 34.1 GB/s | 266 MHz | 66K / 92K / 362 / 133 / 40 | W4 GPTQ, symmetric (INT8) | 8.6 | 9.83 | 93% |
| Hummingbird-KV260 (cited) | XCZU5EV, PS DDR4-2400 | 19.2 GB/s | 300 MHz | 26K / 35K / 179 / 59 / 18 | W4 GPTQ, symmetric (INT8) | 4.8 | 5.48 | 94% |
| Hummingbird-U250 (cited) | Alveo U250, 4× DDR4-2400 | 76.8 GB/s | 300 MHz | 168K / 218K / 771 / 361 / 76 | W4 GPTQ, symmetric (INT8) | 19.4 | 22.17 | 91% |

Definitions:
- `Norm.Perf = tok/s × (8 / 7)`.
- `SLLM BW.Eff = (3.87 GB/tok × 8.85 tok/s) / 38.4 GB/s = 89.2%` end-to-end across all layers including `lm_head`, GQA attention, RoPE, and RMSNorm/SwiGLU (raw dual-channel streaming MBU is `92.8%`).
- SLLM executes the `128,256`-vocab `lm_head` on the FPGA and counts it in `8.85 tok/s`; Hummingbird keeps embeddings off-chip and does not report whether `lm_head` is included.

---

## 2. Dual-DDR4 Memory Bandwidth Sweep

Executed on RFSoC 4x2 via `bench/ddr_bw_sweep.py --clock-mhz 300.0 --size-mb 64` (`64 MiB`/ch, `128 MiB` simultaneous dual-channel, **35 / 35 sweep points passed hardware XOR checksum**):

| Mode | Tile (B) | ARLEN | MaxOut | Measured BW | Physical MBU | Packed W4 MBU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ps_col` (4 ports, column-aligned) | 16,384 | 63 | 8 | **18.20 GB/s** | **94.8%** | **91.9%** |
| `ps_col` (4 ports, column-aligned) | 16,384 | 15 | 8 | 18.17 GB/s | 94.6% | 91.8% |
| `ps_disjoint` (4 ports, disjoint) | 16,384 | 15 | 8 | 11.46 GB/s | 59.7% | 57.9% |
| `pl_512b` (native 512-bit MIG) | 16,384 | 63 | 8 | **17.82 GB/s** | **92.8%** | **90.0%** |
| `dual_col_512b` (PS + PL simultaneous) | 16,384 | 15 | 8 | **35.64 GB/s** | **92.8%** | **90.0%** |
| `dual_col_512b` (PS + PL simultaneous) | 16,384 | 63 | 16 | **35.63 GB/s** | **92.8%** | **90.0%** |

---

## 3. Resource Breakdown (Vivado 2025.2 Post-Route)

From Vivado 2025.2 post-route hierarchical utilization:

| Block | Category | LUT | FF | DSP48E2 | BRAM36 (equiv.) | URAM288 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `sllm_gemv_512` (×2, PS + PL) | Generic core (Siderix Rust) | 22,981 | 33,557 | 268 | 67.0 | 0 |
| `sllm_gqa_rope` | Generic core (Siderix Rust) | 15,689 | 12,373 | 120 | 0.0 | 0 |
| `sllm_vec_norm` | Generic core (Siderix Rust) | 8,772 | 5,656 | 8 | 5.0 | 0 |
| `sllm_ctl` | Generic core (Siderix Rust) | 3,150 | 4,573 | 1 | 1.0 | 0 |
| `sllm_fabric` | Board-specific RFSoC 4x2 wrapper | 7,823 | 8,112 | 0 | 63.0 | 32 |
| `ddr4_0` (AMD MIG) | PL DDR4-2400 controller | 13,889 | 17,741 | 3 | 25.5 | 0 |
| PS8 / AXI control / debug | Platform support | 1,186 | 1,661 | 0 | 0.0 | 0 |
| **Total** | | **73,490** | **83,673** | **400** | **161.5** | **32** |

---

## 4. Simulation Verification (Vivado 2025.2 XSim)

| Suite | Scope | Result |
| :--- | :--- | :--- |
| Kernel XSim (`bench/run_xsim_kernels.sh`) | 17 GEMV + 13 VecNorm + 8 GQA + 3 long-context GQA (`pos = 0 / 1023 / 4095`) | **41 / 41 PASS (0 mismatches)** |
| Stalled-sink VecNorm XSim (`bench/tb_norm_stall.sv`) | 13 cases, 7,178 transfers, 4,956 blocked clocks (49 on last beats) | **PASS (0 mismatches)** |
| Full-SoC XSim (`bench/run_xsim_soc.sh`) | `REALISTIC_DDR=0` & `REALISTIC_DDR=1` + 11 DDR4 bandwidth sweeps | **PASS both modes (0 mismatches)** |
| End-to-end multi-model plan XSim | `llama-tiny`, `qwen3-tiny` (MODE 0/1), `gemma4-e2b-tiny` (MODE 0/1), `gemma4-e4b-tiny` (1-seg & 7-seg) | **7 / 7 PASS (0 mismatches)** |

---

## 5. Architectural Notes & Limitations

1. **Long-context KV scaling & Gemma 4 sliding window:** The KV cache lives in PL DDR4 and is read 64 bits at a time by the single 4-head `sllm_gqa_rope` core (~`35.0` cycles/KV-token/head in XSim), so decode latency grows linearly at multi-kilotoken contexts. On Gemma 4, sliding-window attention (`sliding_window = 512`) is bit-exact for `pos < 512`; beyond `pos = 512` the current core attends linearly over `[0..pos]` rather than masking older tokens.
2. **Gemma 4 logit soft-capping:** Hardware `ARGMAX` compares and reports the pre-softcap logit; greedy token selection is mathematically identical because `30 * tanh(x / 30)` is strictly monotonic. When sampling via `TOPK64`, the host applies exact soft-capping before softmax.
3. **Board-specific wrapper boundary:** `rtl/sllm_fabric.v` (`7,823` LUTs, `0` DSPs) is handwritten Verilog providing the 4-port PS DDR4 column reader, native 512-bit MIG arbiter, URAM banks, W4 stream demux, and main-lane descriptor sequencer; shrinking the wrapper further by migrating the W4 demux and main-lane sequencer into Siderix Rust (matching `sllm_ctl`) is planned for a subsequent release.
4. **Header comment sanitization:** The four Siderix-generated RTL files in `rtl/` are functionally identical to the routed netlist; only the generator profile header comment was sanitized from the internal profile name to `rfsoc4x2 (xczu48dr-ffvg1517-2-e)`.
5. **Minor Vivado warnings:** External `ddr4_pl_reset_n` has no output delay constraint, and Vivado reports 4 debug-hub clock-enable CDC warnings and 6 LUT-driven async reset warnings inherited from the platform IP (`0` DRC errors, `0` critical methodology warnings, `0` unsafe CDC pairs).
