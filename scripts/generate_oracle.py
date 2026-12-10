#!/usr/bin/env python3
"""
Milestone 3 Test Oracle Generator (`inkling-rs`)

Uses the official `gguf` Python package (`pip install gguf numpy`) to dequantize
the first 2 rows of one representative tensor for EVERY quantization type found
in `Inkling-2-Mini-UD-IQ1_S.gguf`, and writes the exact float32 reference outputs
into `golden/` so `cargo test` can verify our Rust dequantizers to <= 1e-6.

Usage:
    pip install gguf numpy
    python3 scripts/generate_oracle.py
    cargo test --release
"""

import os
import sys
import numpy as np
import gguf

DEFAULT_MODEL = "/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "golden")


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Reading GGUF via gguf.GGUFReader: {model_path}")
    reader = gguf.GGUFReader(model_path, mode="r")

    seen = set()
    manifest_lines = []

    for tensor in reader.tensors:
        qtype = tensor.tensor_type
        if qtype in seen:
            continue
        seen.add(qtype)

        name = tensor.name
        row_len = int(tensor.shape[0])
        # Compute how many rows we can safely extract (up to 2 rows)
        total_rows = int(np.prod(tensor.shape[1:])) if len(tensor.shape) > 1 else 1
        n_rows = min(2, total_rows)

        # Slice just the first `n_rows` raw bytes so we don't dequantize 200 MB tensors in Python
        block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
        row_bytes = (row_len // block_size) * type_size
        raw_slice = np.asarray(tensor.data).view(np.uint8)[: n_rows * row_bytes]

        try:
            ref = gguf.quants.dequantize(raw_slice, qtype).astype(np.float32).reshape(n_rows, row_len)
        except Exception as e:
            print(f"  [SKIP] {qtype.name:10s} ({name}): gguf python dequantize unsupported ({e})")
            continue

        out_file = f"{qtype.name}.bin"
        out_path = os.path.join(OUT_DIR, out_file)
        ref.tofile(out_path)
        manifest_lines.append(f"{qtype.name}\t{name}\t{n_rows}\t{row_len}\t{out_file}")
        print(f"  [OK]   {qtype.name:10s} <- {name:36s} ({n_rows}x{row_len}) -> golden/{out_file}")

    manifest_path = os.path.join(OUT_DIR, "manifest.txt")
    with open(manifest_path, "w") as f:
        f.write("\n".join(manifest_lines) + "\n")

    print(f"\nWrote {len(manifest_lines)} golden oracle files to {OUT_DIR}/")
    print("Now run: cargo test --release")


if __name__ == "__main__":
    main()
