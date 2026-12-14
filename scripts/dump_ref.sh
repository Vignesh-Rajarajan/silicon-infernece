#!/usr/bin/env bash
# Builds and runs tools/dump_ref.c against Homebrew's libllama/libggml (CPU-only).
#
# Examples:
#   ./scripts/dump_ref.sh -m /path/to/model.gguf -p "The capital of France is"
#   SILICON_INFER_MODEL=/path/to/model.gguf ./scripts/dump_ref.sh --greedy 32
#   SILICON_INFER_MODEL=/path/to/model.gguf ./scripts/dump_ref.sh --filter "l_out-*,ffn_moe_*,attn_*"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/tools/dump_ref.c"
BIN="${REPO_ROOT}/tools/dump_ref"

BREW_PREFIX="${BREW_PREFIX:-$(brew --prefix 2>/dev/null || echo /opt/homebrew)}"
LLAMA_INC="${LLAMA_INC:-${BREW_PREFIX}/include}"
LLAMA_LIB="${LLAMA_LIB:-${BREW_PREFIX}/lib}"

# Recompile only if binary is missing or source is newer.
if [[ ! -x "${BIN}" || "${SRC}" -nt "${BIN}" ]]; then
    echo "Compiling ${SRC} -> ${BIN} ..." >&2
    cc -O2 -std=c11 -Wall -Wextra \
        -I"${LLAMA_INC}" \
        "${SRC}" \
        -L"${LLAMA_LIB}" \
        -Wl,-rpath,"${LLAMA_LIB}" \
        -lllama -lggml -lggml-base -lm \
        -o "${BIN}"
fi

cd "${REPO_ROOT}"
exec "${BIN}" "$@"
