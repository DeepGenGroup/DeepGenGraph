#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./GenCubin.sh <input.ll> <opt_level> <output.cubin>
#
# Examples:
#   ./GenCubin.sh ./final.ll 0 ./kernel.cubin
#   ./GenCubin.sh ./final.ll 3 ./kernel.cubin
#
# Environment variables (auto-detected if unset):
#   NVCC          Path to nvcc (used to locate ptxas and libdevice.10.bc)
#   CUDA_HOME     CUDA toolkit root (derived from NVCC if unset)
#   PTXAS         Path to ptxas
#   LIBDEVICE_BC  Path to libdevice.10.bc
#   LLVM_DIR      Directory containing llvm-link, opt, llc
#   GPU_ARCH      Target cubin SM architecture, e.g. sm_90 or sm_80
#   PTX_CPU       Target SM architecture for LLVM NVPTX backend (default: sm_80)
#   PTX_FEATURES  Extra LLVM -mattr flags (default: +ptx80)

LL_FILE=${1:-finalLLVMText.ll}
OPT_LEVEL=${2:-3}
KERNEL_FILE=${3:-kernel.cubin}

if [[ ! -f "${LL_FILE}" ]]; then
    echo "Error: input LLVM IR file not found: ${LL_FILE}" >&2
    exit 1
fi

case "${OPT_LEVEL}" in
    0|1|2|3)
        ;;
    *)
        echo "Error: opt_level must be 0, 1, 2, or 3." >&2
        echo "Usage: $0 <input.ll> <opt_level> <output.cubin>" >&2
        exit 1
        ;;
esac

# Locate nvcc -> CUDA_HOME -> ptxas + libdevice.10.bc
if [[ -z "${NVCC:-}" ]]; then
    for candidate in \
        "/data2/xsl/miniconda3/envs/heddle/bin/nvcc" \
        "${CUDA_HOME:-}/bin/nvcc" \
        "/usr/local/cuda/bin/nvcc" \
        "$(command -v nvcc 2>/dev/null || true)"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            NVCC="${candidate}"
            break
        fi
    done
fi

if [[ -z "${CUDA_HOME:-}" && -n "${NVCC:-}" ]]; then
    CUDA_HOME="$(cd "$(dirname "${NVCC}")/.." && pwd)"
fi

if [[ -z "${PTXAS:-}" ]]; then
    for candidate in \
        "${CUDA_HOME:-}/bin/ptxas" \
        "/data2/xsl/miniconda3/envs/heddle/bin/ptxas" \
        "/usr/local/cuda/bin/ptxas" \
        "$(command -v ptxas 2>/dev/null || true)"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            PTXAS="${candidate}"
            break
        fi
    done
fi

if [[ -z "${LIBDEVICE_BC:-}" ]]; then
    for candidate in \
        "${CUDA_HOME:-}/nvvm/libdevice/libdevice.10.bc" \
        "/data2/xsl/miniconda3/envs/heddle/nvvm/libdevice/libdevice.10.bc" \
        "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"; do
        if [[ -f "${candidate}" ]]; then
            LIBDEVICE_BC="${candidate}"
            break
        fi
    done
fi

if [[ -z "${LLVM_DIR:-}" ]]; then
    for candidate in \
        "/data2/xsl/install/bin" \
        "$(dirname "$(command -v llc 2>/dev/null || true)")"; do
        if [[ -n "${candidate}" && -x "${candidate}/llc" && -x "${candidate}/opt" ]]; then
            LLVM_DIR="${candidate}"
            break
        fi
    done
fi

if [[ -z "${GPU_ARCH:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:].')
        if [[ -n "${CAP}" && "${CAP}" =~ ^[0-9]+$ ]]; then
            GPU_ARCH="sm_${CAP}"
        fi
    fi
    GPU_ARCH=${GPU_ARCH:-sm_80}
fi

PTX_CPU=${PTX_CPU:-sm_80}
PTX_FEATURES=${PTX_FEATURES:-+ptx80}
PTX_TRIPLE=${PTX_TRIPLE:-nvptx64-nvidia-cuda-shortptr}

if [[ -z "${LLVM_DIR:-}" || ! -x "${LLVM_DIR}/llc" || ! -x "${LLVM_DIR}/opt" ]]; then
    echo "Error: LLVM_DIR with opt/llc not found (LLVM_DIR=${LLVM_DIR:-})" >&2
    exit 1
fi
if [[ -z "${PTXAS:-}" || ! -x "${PTXAS}" ]]; then
    echo "Error: ptxas not found (PTXAS=${PTXAS:-}, NVCC=${NVCC:-})" >&2
    exit 1
fi

IR_OPT_PIPELINE="default<O${OPT_LEVEL}>"
LLVM_CODEGEN_OPT="-O${OPT_LEVEL}"

echo "========================================"
echo " LLVM IR      : ${LL_FILE}"
echo " Optimization : O${OPT_LEVEL}"
echo " PTX CPU      : ${PTX_CPU} (${PTX_FEATURES})"
echo " Cubin arch   : ${GPU_ARCH}"
echo " Output       : ${KERNEL_FILE}"
echo " Input SHA256 : $(sha256sum -- "${LL_FILE}" | cut -d ' ' -f 1)"
echo " LLVM tools   : ${LLVM_DIR}"
echo " NVCC         : ${NVCC:-<unset>}"
echo " PTXAS        : ${PTXAS}"
echo " Libdevice    : ${LIBDEVICE_BC:-<none>}"
echo "========================================"
"${LLVM_DIR}/llc" --version | head -n 4
"${PTXAS}" --version

# ------------------------------------------------------------
# 1. Optionally link CUDA libdevice if __nv_* calls are present
# ------------------------------------------------------------
if grep -q "__nv_" "${LL_FILE}" && [[ -n "${LIBDEVICE_BC:-}" && -f "${LIBDEVICE_BC}" ]]; then
    "${LLVM_DIR}/llvm-link" "${LL_FILE}" --only-needed "${LIBDEVICE_BC}" -o merged.bc
else
    "${LLVM_DIR}/opt" -passes="verify" "${LL_FILE}" -o merged.bc
fi

# ------------------------------------------------------------
# 2. LLVM IR optimization
# ------------------------------------------------------------
"${LLVM_DIR}/opt" \
    --strip-debug \
    -mtriple="${PTX_TRIPLE}" \
    -mcpu="${PTX_CPU}" \
    -mattr="${PTX_FEATURES}" \
    -passes="${IR_OPT_PIPELINE}" \
    merged.bc \
    -o opt.bc

# ------------------------------------------------------------
# 3. LLVM IR -> PTX assembly
# ------------------------------------------------------------
"${LLVM_DIR}/llc" \
    -mtriple="${PTX_TRIPLE}" \
    -mcpu="${PTX_CPU}" \
    -mattr="${PTX_FEATURES}" \
    "${LLVM_CODEGEN_OPT}" \
    -filetype=asm \
    opt.bc \
    -o "${KERNEL_FILE}.ptx"

# ------------------------------------------------------------
# 4. PTX -> CUBIN via ptxas
# ------------------------------------------------------------
"${PTXAS}" \
    -arch="${GPU_ARCH}" \
    "-O${OPT_LEVEL}" \
    -v \
    "${KERNEL_FILE}.ptx" \
    -o "${KERNEL_FILE}"

echo
echo "---- Generated ${KERNEL_FILE} and ${KERNEL_FILE}.ptx from ${LL_FILE}, Opt=O${OPT_LEVEL} ----"
sha256sum -- "${KERNEL_FILE}" "${KERNEL_FILE}.ptx"
