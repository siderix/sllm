#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$HERE/.." && pwd)"
VIVADO_BIN="/eda/AMD/2025.2/Vivado/bin"
RTL_DIR="${RTL_DIR:-$BASE/rtl}"
VEC_DIR="${VEC_DIR:-$BASE/bench/vectors}"
XSIM_BASE="${XSIM_BASE:-$BASE/build/xsim_kernels}"
rm -rf "$XSIM_BASE"
mkdir -p "$XSIM_BASE"

run_k() {
    local name="$1" def="$2" rtl="$3" vec="$4"
    local d="$XSIM_BASE/$name"
    mkdir -p "$d"
    (
        cd "$d"
        "$VIVADO_BIN/xvlog" -sv -d "$def" "$rtl" "$HERE/tb_sllm_kernels.sv"
        "$VIVADO_BIN/xelab" --relax tb_sllm_kernels -s "sim_$name" \
            -generic_top "VEC_PATH=$vec"
        "$VIVADO_BIN/xsim" "sim_$name" --runall
    )
}

run_k gemv DUT_GEMV_512 "$RTL_DIR/sllm_gemv_512.v" "$VEC_DIR/vec_gemv_512.txt" > "$XSIM_BASE/gemv.log" 2>&1 & P1=$!
run_k norm DUT_VEC_NORM "$RTL_DIR/sllm_vec_norm.v" "$VEC_DIR/vec_vec_norm.txt" > "$XSIM_BASE/norm.log" 2>&1 & P2=$!
run_k gqa  DUT_GQA_ROPE "$RTL_DIR/sllm_gqa_rope.v" "$VEC_DIR/vec_gqa_rope.txt" > "$XSIM_BASE/gqa.log"  2>&1 & P3=$!

RC=0
wait "$P1" || RC=1
wait "$P2" || RC=1
wait "$P3" || RC=1

echo "=== sllm_gemv_512 Xsim ==="
grep -E "XSIM_|PASS|FAIL|MISMATCH" "$XSIM_BASE/gemv.log" || cat "$XSIM_BASE/gemv.log"
echo "=== sllm_vec_norm Xsim ==="
grep -E "XSIM_|PASS|FAIL|MISMATCH" "$XSIM_BASE/norm.log" || cat "$XSIM_BASE/norm.log"
echo "=== sllm_gqa_rope Xsim ==="
grep -E "XSIM_|PASS|FAIL|MISMATCH" "$XSIM_BASE/gqa.log"  || cat "$XSIM_BASE/gqa.log"
exit "$RC"
