#!/usr/bin/env bash
# Builds and runs tools/dump_ref.c against Homebrew's libllama/libggml (CPU-only).
#
# Examples:
#   ./scripts/dump_ref.sh -m /path/to/model.gguf -p "The capital of France is"
#   INKLING_MODEL=/path/to/model.gguf ./scripts/dump_ref.sh --greedy 32
#   INKLING_MODEL=/path/to/model.gguf ./scripts/dump_ref.sh --filter "l_out-*,ffn_moe_*,attn_*"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${REPO_ROOT}/tools/dump_ref.c"
BIN="${REPO_ROOT}/tools/dump_ref"

BREW_INC="/opt/homebrew/include"
BREW_LIB="/opt/homebrew/lib"

# Recompile only if binary is missing or source is newer.
if [[ ! -x "${BIN}" || "${SRC}" -nt "${BIN}" ]]; then
    echo "Compiling ${SRC} -> ${BIN} ..." >&2
    cc -O2 -std=c11 -Wall -Wextra \
        -I"${BREW_INC}" \
        "${SRC}" \
        -L"${BREW_LIB}" \
        -Wl,-rpath,"${BREW_LIB}" \
        -lllama -lggml -lggml-base -lm \
        -o "${BIN}"
fi

cd "${REPO_ROOT}"
exec "${BIN}" "$@"
