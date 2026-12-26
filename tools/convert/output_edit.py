#!/usr/bin/env python3
"""Writes an output edit (include/basalt/core/output_edit_file.hpp) from a published low-rank edit of a model.

  output_edit.py nano EDIT.safetensors PACK.basalt OUT       B.<block> [n_embd][r], s.<block> [r]: W' = W - B diag(s) B^T W
                                                                     on every matrix of a block that writes the residual
  output_edit.py glimmer LORA.gguf SCALE OUT                         a rank-1 LoRA whose A is -b^T W (checked against its own metadata)

Only numpy is needed. A LoRA is only an output edit when A = -B^T W, which the file alone cannot show: compare against the
model's weights before trusting one (docs/linux-amd.md)."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_safetensors(path):
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    meta = head.pop("__metadata__", {})
    out = {}
    for k, t in head.items():
        if t["dtype"] != "F32":
            sys.exit(f"{k}: {t['dtype']}, not F32")
        a, b = t["data_offsets"]
        out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], "<f4").reshape(t["shape"])
    return out, meta


def write(path, arch, sites, source):
    head, blobs, at = {"__metadata__": {"format": "basalt output edit v1", "arch": arch, "source": source}}, [], 0
    for name, (b, s) in sites.items():
        for suffix, v in ((".b", b), (".s", s)):
            raw = np.ascontiguousarray(v, "<f4").tobytes()
            head[name + suffix] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [at, at + len(raw)]}
            blobs.append(raw)
            at += len(raw)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    print(f"{path}: {len(sites)} sites, {(at + len(h)) / 1e6:.1f} MB")


def nano(src, pack, out):
    from model_file import ModelFile
    pattern = json.loads(ModelFile(pack).read("meta"))["gguf_kv"]["mistral5.layer_pattern"]
    t, meta = read_safetensors(src)
    sites, block = {}, -1   # a published block is a mixer and what follows it (experts or a dense MLP)
    for i, c in enumerate(pattern):
        block += c in "M*"
        if f"B.{block}" not in t:
            continue
        # the experts are named after their mixer's place, a dense MLP after its own
        name = f"blk.{i}.attn" if c in "M*" else f"blk.{i}.ffn" if c == "-" else f"blk.{i - 1}.ffn"
        sites[name] = (t[f"B.{block}"].T, t[f"s.{block}"])
    used = {int(k[2:]) for k in t if k.startswith("B.")}
    if max(used) > block:
        sys.exit(f"the edit names block {max(used)}, the model has {block + 1}")
    write(out, "mistral5", sites, json.dumps(meta))


def glimmer(src, scale, out):
    from gguf import GGUFReader
    r = GGUFReader(src)
    t = {x.name: np.array(x.data, dtype=np.float32).reshape(-1) for x in r.tensors}
    names = {"attn_output": "attn", "ffn_down": "ffn"}
    sites = {}
    for n, v in t.items():
        if not n.endswith(".weight.lora_b"):
            continue
        base = n[:-len(".weight.lora_b")]
        if v.size != 6656 or abs(float(np.linalg.norm(v)) - 1) > 1e-3:
            sys.exit(f"{n}: not one unit direction of the residual stream")
        if base == "token_embd":
            name = "embd"
        else:
            _, l, m = base.split(".")
            name = f"blk.{l}.{names[m]}"
        sites[name] = (v[None, :], np.array([scale], np.float32))
    write(out, "museglimmer", sites, f"{src.rsplit('/', 1)[-1]} at {scale}")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in ("nano", "glimmer"):
        sys.exit(__doc__)
    if sys.argv[1] == "nano":
        nano(*sys.argv[2:])
    else:
        glimmer(sys.argv[2], float(sys.argv[3]), sys.argv[4])
