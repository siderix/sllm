# Contributing to SLLM

Thank you for your interest in contributing to **SLLM** (*Siderix SLM*).

## Licensing of Contributions

- **Outbound repository license:** Pure-`no_std` Rust compute kernels, RTL, testbenches, build scripts, constraints, host runtime/tools, and documentation are distributed under **`GPL-3.0-or-later`** (see [LICENSE](LICENSE)).
- **Headers:** Every authored source file must include:
  - `SPDX-License-Identifier: GPL-3.0-or-later`
  - `Copyright (c) 2026 Wuqiong Zhao <wqzhao@ucsd.edu>`
- **Inbound contributions:** Include a [DCO 1.1](https://developercertificate.org/) `Signed-off-by` trailer (`git commit -s`) certifying your right to submit the contribution.
- **No generated binary blobs:** Do not commit Vivado `.bit`, `.hwh`, `.xsa`, `.dcp` artifacts, proprietary AMD/Xilinx generated IP netlists, model weight checkpoints, or personal workstation paths.

## Before Opening a Pull Request

1. Run the Python driver, converter, speculative-decode, API server, and Fig. 9B sweep self-tests:
   ```bash
   python3 deploy/sllm_driver.py --self-test
   python3 tools/convert_sllm.py --self-test
   python3 deploy/spec_decode.py --self-test
   python3 deploy/serve_sllm.py --self-test
   python3 bench/ddr_bw_sweep.py --dry-run
   ```
2. Run Vivado 2025.2 Xsim (`22/22` kernel golden tests + `9/9` full-SoC dual-DDR4 tests across `REALISTIC_DDR=0` and `1`):
   ```bash
   bash bench/run_xsim_kernels.sh
   bash bench/run_xsim_soc.sh
   ```
3. Preserve all architectural and timing invariants: keep neural compute in pure `no_std` Rust (`0` DSPs in `rtl/sllm_fabric.v`), preserve the single synchronous `300.000 MHz` `ddr4_0/c0_ddr4_ui_clk` domain with `0` unsafe CDCs, `WNS >= 0`, `WHS >= 0`, `0` DRC errors, and `0` Methodology errors/Critical Warnings.
