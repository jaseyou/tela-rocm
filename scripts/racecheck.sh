#!/usr/bin/env bash
set -euo pipefail
export LC_NUMERIC=C

usage() {
  cat >&2 <<EOF
Usage: $0 [build_dir]
       $0 --build-dir <dir>

Run fast multi-warp GPU compute-sanitizer (--tool synccheck and --tool racecheck)
checks across key L0 kernel test binaries.
EOF
}

BUILD_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      if [[ $# -lt 2 ]]; then
        echo "error: --build-dir requires a directory argument" >&2
        usage
        exit 2
      fi
      BUILD_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      if [[ -z "${BUILD_DIR}" ]]; then
        BUILD_DIR="$1"; shift
      else
        echo "error: unexpected argument: $1" >&2
        usage
        exit 2
      fi ;;
  esac
done

if [[ -z "${BUILD_DIR}" ]]; then
  if [[ -d build ]]; then
    BUILD_DIR="build"
  else
    BUILD_DIR="native/build"
  fi
fi

SANITIZER="$(command -v compute-sanitizer || true)"
if [[ -z "${SANITIZER}" && -x /usr/local/cuda/bin/compute-sanitizer ]]; then
  SANITIZER="/usr/local/cuda/bin/compute-sanitizer"
fi
if [[ -z "${SANITIZER}" ]]; then
  echo "error: compute-sanitizer not found in PATH or /usr/local/cuda/bin" >&2
  exit 1
fi

TESTS=(
  "test_kernels_norm --fast"
  "test_text_encoder_kernels"
  "test_nn_primitives"
  "test_kernels_linear_int8 --fast"
  "test_kernels_linear_calibrate_int4 --fast"
  "test_kernels_linear_int4 --fast"
  "test_kernels_linear_w4a8 --fast"
  "test_kernels_linear_norm --fast"
  "test_kernels_linear_bf16 --fast"
  "test_kernels_flash --fast"
  "test_kernels_attn_quad_overflow --fast"
  "test_kernels_attn_reblock_large --fast"
  "test_vae_dec_attn --fast"
  "test_head_group_attn --fast"
  "test_lora_fold_universal"
  "test_lora_branch_universal"
  "test_lora_h3_lifecycle"
  "test_basis_head"
  "test_nvfp4_bf16_dequant"
  "test_kernels_hessian_gptq"
  "test_model_branch_heap"
  "test_kernels_linear_nvfp4"
  "test_kernels_attn_fp4"
  "test_seedvr2_ops"
  "test_seedvr2_color_fix"
  "test_seedvr2_vae --fast"
  "test_seedvr2_dit_and_graph"
  "test_kernels_attn_window2d --fast"
  "test_relayvsr_ops"
  "test_relayvsr_dit_and_flash_vae"
  "test_h3_latent_upscaler"
  "test_kernels_controlnet"
  "test_guidance_kernels"
)

START_S=$(date +%s.%N)
PASSED=0
SKIPPED=0
FAILED=0

for entry in "${TESTS[@]}"; do
  read -r -a parts <<< "${entry}"
  bin="${BUILD_DIR}/${parts[0]}"
  args=("${parts[@]:1}")
  if [[ ! -x "${bin}" ]]; then
    echo "error: missing test binary: ${bin} (build with -DTELA_TESTS=ON)" >&2
    exit 1
  fi

  for tool in synccheck racecheck; do
    t0=$(date +%s.%N)
    set +e
    out=$("${SANITIZER}" --tool "${tool}" --error-exitcode 1 "${bin}" "${args[@]}" 2>&1)
    rc=$?
    set -e
    t1=$(date +%s.%N)
    dt=$(awk -v a="${t0}" -v b="${t1}" 'BEGIN { printf "%.2fs", b - a }')
    summary=$(printf "%s\n" "${out}" | grep -E "ERROR SUMMARY|RACECHECK SUMMARY" | tail -n 1 || true)

    if [[ ${rc} -eq 0 ]]; then
      PASSED=$((PASSED + 1))
      printf "PASS  %-38s %-10s %7s  %s\n" "${entry}" "${tool}" "${dt}" "${summary}"
    elif [[ ${rc} -eq 77 ]]; then
      SKIPPED=$((SKIPPED + 1))
      printf "SKIP  %-38s %-10s %7s  %s\n" "${entry}" "${tool}" "${dt}" "${summary}"
    else
      FAILED=$((FAILED + 1))
      printf "FAIL  %-38s %-10s %7s  rc=%d\n" "${entry}" "${tool}" "${dt}" "${rc}" >&2
      printf "%s\n" "${out}" >&2
    fi
  done
done

END_S=$(date +%s.%N)
TOTAL=$(awk -v a="${START_S}" -v b="${END_S}" 'BEGIN { printf "%.2fs", b - a }')
echo ""
echo "racecheck summary: ${PASSED} passed, ${SKIPPED} skipped, ${FAILED} failed in ${TOTAL}"
[[ ${FAILED} -eq 0 ]]
