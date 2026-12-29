#!/usr/bin/env bash
# flash8 Linux build and test helper (auto-detects CUDA architecture via nvidia-smi).
# Usage: ./scripts/build.sh [configure|build|test|clean]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"

CUDA_ARCH="${F8_CUDA_ARCH:-}"
if [[ -z "${CUDA_ARCH}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')"
    if [[ -n "${CC}" ]]; then
        CUDA_ARCH="${CC}"
    fi
fi
CUDA_ARCH="${CUDA_ARCH:-89}"

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
    GENERATOR_ARGS=(-G Ninja)
fi

configure() {
    cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" "${GENERATOR_ARGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DF8_WITH_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
}

ARG="${1:-build}"
case "${ARG}" in
    configure)
        configure
        ;;
    build)
        if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
            configure
        fi
        cmake --build "${BUILD_DIR}" -j "$(nproc)"
        ;;
    test)
        if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
            configure
        fi
        cmake --build "${BUILD_DIR}" -j "$(nproc)"
        ctest --test-dir "${BUILD_DIR}" --output-on-failure
        ;;
    clean)
        rm -rf "${BUILD_DIR}"
        ;;
    *)
        echo "Usage: $0 [configure|build|test|clean]" >&2
        exit 1
        ;;
esac
