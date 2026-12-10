#!/usr/bin/env python3
"""
Milestone 3 Test Oracle Generator (`inkling-rs`)

Parses the GGUF header directly (so newer types like Q2_0=42 or NVFP4=40 don't crash
older `gguf.GGUFReader` enum checks), then calls `gguf.quants.dequantize` on every
quantization type supported by the installed `gguf` package, writing golden float32
reference vectors into `golden/` for `cargo test`.

Usage:
    .venv/bin/python scripts/generate_oracle.py
    cargo test --release -- --nocapture
"""

import os
import struct
import sys
import numpy as np
import gguf

DEFAULT_MODEL = "/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "golden")


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_val(f, t):
    if t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t in (10, 11, 12):
        f.seek(8, 1)
    elif t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in (0, 1, 7):
            f.seek(cnt, 1)
        elif et in (2, 3):
            f.seek(cnt * 2, 1)
        elif et in (4, 5, 6):
            f.seek(cnt * 4, 1)
        elif et in (10, 11, 12):
            f.seek(cnt * 8, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        raise ValueError(f"Unknown GGUF value type: {t}")


def parse_gguf_tensors(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Invalid magic: {magic}"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vt)

        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, ttype, offset))

        data_offset = ((f.tell() + alignment - 1) // alignment) * alignment
    return data_offset, tensors


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    os.makedirs(OUT_DIR, exist_ok=True)

    print(f"Scanning GGUF tensors: {model_path}")
    data_offset, tensors = parse_gguf_tensors(model_path)

    seen = set()
    manifest_lines = []

    with open(model_path, "rb") as f:
        for name, dims, ttype, offset in tensors:
            if ttype in seen:
                continue
            seen.add(ttype)

            try:
                qtype = gguf.GGMLQuantizationType(ttype)
            except ValueError:
                print(f"  [SKIP] type_id={ttype:<3d} ({name}): not in installed gguf enum yet")
                continue

            if qtype not in gguf.GGML_QUANT_SIZES:
                print(f"  [SKIP] {qtype.name:10s} ({name}): no block size in gguf")
                continue

            row_len = int(dims[0])
            total_rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
            n_rows = min(2, total_rows)

            block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
            row_bytes = (row_len // block_size) * type_size
            f.seek(data_offset + offset)
            raw_bytes = f.read(n_rows * row_bytes)
            raw_arr = np.frombuffer(raw_bytes, dtype=np.uint8)

            try:
                ref = gguf.quants.dequantize(raw_arr, qtype).astype(np.float32).reshape(n_rows, row_len)
            except Exception as e:
                print(f"  [SKIP] {qtype.name:10s} ({name}): dequantize unsupported ({e})")
                continue

            out_file = f"{qtype.name}.bin"
            out_path = os.path.join(OUT_DIR, out_file)
            ref.tofile(out_path)
            manifest_lines.append(f"{qtype.name}\t{name}\t{n_rows}\t{row_len}\t{out_file}")
            print(f"  [OK]   {qtype.name:10s} <- {name:36s} ({n_rows}x{row_len}) -> golden/{out_file}")

    manifest_path = os.path.join(OUT_DIR, "manifest.txt")
    with open(manifest_path, "w") as mf:
        mf.write("\n".join(manifest_lines) + "\n")

    print(f"\nWrote {len(manifest_lines)} golden oracle files to {OUT_DIR}/")
    print("Now run: cargo test --release -- --nocapture")


if __name__ == "__main__":
    main()
