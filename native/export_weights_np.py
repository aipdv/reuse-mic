"""Same output as export_weights.py, but reads model.safetensors with numpy only (no torch).
Usage: uv run --no-project --with numpy python export_weights_np.py model.safetensors [reuse_rt.bin]"""
import json, struct, sys
import numpy as np

src, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "reuse_rt.bin")
raw = open(src, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
hdr = json.loads(raw[8:8 + n]); base = 8 + n
T = {}
for k, m in hdr.items():
    if k == "__metadata__" or k.startswith(("mask_decoder.", "phase_decoder.")):
        continue
    assert m["dtype"] == "F32", (k, m["dtype"])
    a, b = m["data_offsets"]
    v = np.frombuffer(raw, "<f4", (b - a) // 4, base + a).reshape(m["shape"])
    if k.endswith("A_log"):
        k, v = k[:-5] + "A", -np.exp(v)
    elif v.ndim == 4:
        v = v.transpose(2, 3, 1, 0)
    elif v.ndim == 2 and "proj" in k:
        v = v.T
    elif v.ndim == 3:
        v = v[:, 0, :]
    T[k] = np.ascontiguousarray(v, "<f4")
with open(out, "wb") as f:
    f.write(b"RUSE" + struct.pack("<I", len(T)))
    for k, v in T.items():
        nm = k.encode()
        f.write(struct.pack("<I", len(nm)) + nm + struct.pack("<I", v.ndim) + struct.pack(f"<{v.ndim}I", *v.shape) + v.tobytes())
print(out, len(T), "tensors", sum(v.nbytes for v in T.values()) // 1024, "KiB")
