# Security Policy

## Reporting a Vulnerability

Please report security issues responsibly via GitHub Security Advisories at <https://github.com/siderix/sllm/security/advisories> or by emailing `wqzhao@ucsd.edu`. Include reproduction steps and affected file paths rather than posting exploit details in a public issue.

## Deployment Notes

- `deploy/sllm_driver.py`, `bench/ddr_bw_sweep.py`, and `bench/live_silicon_verify.py` use `pynq.Overlay` and `/dev/mem` MMIO restricted to the `sllm_fabric` AXI4-Lite control window (`0xA000_0000`, `128 KiB`) and the PL DDR4 weight window (`0x5_0000_0000`), verifying hardware `VERSION == 0x534C4C31` (`"SLL1"`) and `ddr4_calib_done == 1` before issuing DMA descriptors.
- `deploy/serve_sllm.py` binds to the configured host/port without built-in authentication; place it behind a trusted LAN or reverse proxy when exposing outside localhost.
- On RFSoC 4x2 PYNQ boards connected to a network, change the default `xilinx` password before exposing SSH or Jupyter services.
