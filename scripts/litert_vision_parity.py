#!/usr/bin/env python3
"""Compare our vision path with Google's LiteRT interpreter on identical patch inputs.

  pip install ai-edge-litert numpy
  cargo run --release --example litertlm_vision_dump -- MODEL IMAGE DIR 280
  python scripts/litert_vision_parity.py MODEL DIR 280
"""
import mmap
import os
import struct
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def sections(path):
    """Yield each TFLite section of a .litertlm file as (signature keys, interpreter factory)."""
    f = open(path, "rb")
    m = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
    u32 = lambda p: struct.unpack_from("<I", m, p)[0]

    def field(t, i):
        vt = t - struct.unpack_from("<i", m, t)[0]
        if 4 + 2 * i >= struct.unpack_from("<H", m, vt)[0]:
            return 0
        off = struct.unpack_from("<H", m, vt + 4 + 2 * i)[0]
        return t + off if off else 0

    root = 32 + u32(32)
    p = field(root, 1)
    p = field(p + u32(p), 0)
    vec = p + u32(p)
    for i in range(u32(vec)):
        e = vec + 4 + 4 * i
        t = e + u32(e)
        b, end = (struct.unpack_from("<Q", m, field(t, k))[0] if field(t, k) else 0 for k in (1, 2))
        # The vision sections are small; the multi-GB ones are never needed here.
        if m[b + 4 : b + 8] == b"TFL3" and end - b < 300_000_000:
            yield m[b:end]


def find(path, key):
    for content in sections(path):
        if key.encode() in content:
            it = Interpreter(
                model_content=content,
                num_threads=8,
                experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
                if "--no-xnnpack" in sys.argv
                else OpResolverType.AUTO,
            )
            if key in it.get_signature_list():
                return it.get_signature_runner(key)
    sys.exit(f"signature {key} not found")


def report(name, ours, ref):
    ours, ref = ours.astype(np.float64), ref.astype(np.float64)
    cos = (ours * ref).sum(-1) / (np.linalg.norm(ours, axis=-1) * np.linalg.norm(ref, axis=-1))
    rel = np.linalg.norm(ours - ref) / np.linalg.norm(ref)
    print(f"{name}: cosine min {cos.min():.6f} mean {cos.mean():.6f} | relative error {rel:.5f}")


model, d = sys.argv[1:3]
budget = int(sys.argv[3]) if len(sys.argv) > 3 else 280
images = np.fromfile(f"{d}/images.f32", "<f4").reshape(1, -1, 768)
positions = np.fromfile(f"{d}/positions.i32", "<i4").reshape(1, -1, 2)
ours = np.fromfile(f"{d}/embeddings.f32", "<f4").reshape(-1, 1536)

enc = find(model, f"vision_{budget}")(images=images, positions_xy=positions)
n = int(enc["mask"].sum())
print(f"soft tokens: ours {len(ours)}, LiteRT {n}")
features = enc["features"]
if os.path.exists(f"{d}/features.f32"):
    report("features", np.fromfile(f"{d}/features.f32", "<f4").reshape(-1, 768)[:n], features[0][:n])
adapter = lambda feats: next(iter(find(model, f"vision_adapter_{budget}")(soft_tokens=feats).values()))[0]
ref = adapter(features)
report("embeddings", ours[:n], ref[: len(ours)])
if os.path.exists(f"{d}/features.f32"):
    # Our adapter output against LiteRT's adapter on our features isolates adapter error.
    report("adapter only", ours, adapter(np.fromfile(f"{d}/features.f32", "<f4").reshape(features.shape))[:n])
report("eoi", np.fromfile(f"{d}/eoi.f32", "<f4")[None], next(iter(find(model, "eoi")().values())).reshape(1, -1))
ref[: len(ours)].astype("<f4").tofile(f"{d}/litert_embeddings.f32")
