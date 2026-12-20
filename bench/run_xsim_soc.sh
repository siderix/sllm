#!/usr/bin/env bash
# Full-SoC 2-Core Dual-DDR4 Vivado 2025.2 Xsim Verification Runner
# Runs BOTH REALISTIC_DDR=0 (zero-latency functional) AND REALISTIC_DDR=1
# (cycle-accurate JEDEC DDR4-2400 PS+PL models + Hummingbird Fig. 9B BTT sweep).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIVADO_BIN="${VIVADO_BIN:-/eda/AMD/2025.2/Vivado/bin}"
RTL_DIR="${RTL_DIR:-$HERE/rtl}"
WORK="${WORK:-/tmp/sllm_soc_xsim}"
FABRIC="${FABRIC:-$HERE/rtl/sllm_fabric.v}"
rm -rf "$WORK"
mkdir -p "$WORK"
cd "$WORK"  # snapshots (xsim.dir) and journals stay per run, so runs can go in parallel
"$VIVADO_BIN/xvlog" --sv -d SIMULATION --work soc_lib="$WORK/lib" --log "$WORK/xvlog.log" \
    "$FABRIC" \
    "$RTL_DIR/sllm_gemv_512.v" \
    "$RTL_DIR/sllm_vec_norm.v" \
    "$RTL_DIR/sllm_gqa_rope.v" \
    "$RTL_DIR/sllm_ctl.v" \
    "$HERE/bench/tb_sllm_soc.sv"

if [ -n "${PROG:-}" ]; then  # decode-plan replay only
    "$VIVADO_BIN/xelab" -L soc_lib="$WORK/lib" -generic_top "REALISTIC_DDR=${MODE:-0}" \
        -generic_top "PROG_PATH=$PROG" soc_lib.tb_sllm_soc -s sim_prog --log "$WORK/xelab_prog.log"
    exec "$VIVADO_BIN/xsim" sim_prog -R --log "$WORK/xsim_prog.log"
fi
for MODE in ${MODES:-0 1}; do
    echo "=== Elaborating & Running Full-SoC Xsim (REALISTIC_DDR=$MODE) ==="
    "$VIVADO_BIN/xelab" -L soc_lib="$WORK/lib" \
        -generic_top "REALISTIC_DDR=$MODE" -generic_top "VEC_PATH=${VEC_PATH:-$HERE/bench/vectors/soc_vectors.txt}" \
        soc_lib.tb_sllm_soc -s "sim_soc_$MODE" --log "$WORK/xelab_$MODE.log"
    "$VIVADO_BIN/xsim" "sim_soc_$MODE" -R --log "$WORK/xsim_$MODE.log"
done
