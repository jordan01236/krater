#!/usr/bin/env python3
"""museglimmer_gguf.py BASE.basalt MODEL.gguf OUT.basalt [--check | --go]

A Muse Glimmer pack whose projections, embedding and head are a GGUF's own blocks (k-quants and i-quants, bit for bit),
for cards the release's NVFP4 pack does not fit.  BASE is the NVFP4 pack: its norms, drafter, image encoder, tokenizer and
settings are kept.  The blocks go into the section `ggml`; a tensor's `type_id` is its ggml type and `row_bytes` its
stride.  A layer's q, k and v rows are one matrix (`attn_qkv`, rows q then k then v, in the release's order: a GGUF interleaves
the halves of a head), its attention gate another (`attn_qgate`).

--check compares every GGUF matrix with BASE's (cosine of a few rows): the row order, the scale and the names.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent)]
from model_file import ModelFile, ModelWriter  # noqa: E402

BLOCK = {12: (256, 144), 13: (256, 176), 18: (256, 98), 21: (256, 110), 22: (256, 82)}   # type: values, bytes
NAMES = {12: "Q4_K", 13: "Q5_K", 18: "IQ3_XXS", 21: "IQ3_S", 22: "IQ2_S"}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    """(kv, {name: (type, dims, absolute offset)}) of a GGUF file."""
    with open(path, "rb") as f:
        num = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        text = lambda: f.read(num("<Q")).decode("utf8", "replace")

        def value(t):
            if t == 8:
                return text()
            if t == 9:
                e, n = num("<I"), num("<Q")
                return [value(e) for _ in range(n)]
            return num(_SCALAR[t])
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        num("<I")
        n_t, n_kv = num("<Q"), num("<Q")
        kv = {}
        for _ in range(n_kv):
            k = text()
            kv[k] = value(num("<I"))
        ts = {}
        for _ in range(n_t):
            n = text()
            d = [num("<Q") for _ in range(num("<I"))]
            while len(d) > 1 and d[-1] == 1:
                d.pop()
            ts[n] = (num("<I"), d, num("<Q"))
        al = kv.get("general.alignment", 32)
        base = (f.tell() + al - 1) // al * al
    return kv, {n: (t, d, base + o) for n, (t, d, o) in ts.items()}


def row_bytes(t, k):
    b, n = BLOCK[t]
    if k % b:
        raise SystemExit(f"a row of {k} values is not whole blocks of {NAMES[t]}")
    return k // b * n


def release_row(g, name):
    """The release's row of a GGUF's row g: llama.cpp's converters interleave the two halves of a q or k head."""
    if not name.endswith(("attn_q", "attn_k")):
        return g
    return g // 128 * 128 + g % 2 * 64 + g % 128 // 2


def nvfp4_rows(f, off, rows, K, scale, want):
    """Rows `want` of a planes matrix as fp32."""
    E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    g = np.arange(K // 16)
    out = []
    for r in want:
        f.seek(off + r * (K // 2))
        c = np.frombuffer(f.read(K // 2), np.uint8)
        v = np.empty(K, np.float32)
        v[0::2], v[1::2] = E2[c & 15], E2[c >> 4]
        tile = off + rows * K // 2 + (r // 128) * (K // 64) * 512
        f.seek(tile)
        s = np.frombuffer(f.read(K // 64 * 512), np.uint8)[(g // 4) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (g & 3)].astype(np.int32)
        e, m = (s >> 3) & 15, s & 7
        x = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7))
        out.append(v * np.repeat(x, 16).astype(np.float32) * scale)
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base"), ap.add_argument("gguf"), ap.add_argument("out", nargs="?")
    ap.add_argument("--check", action="store_true"), ap.add_argument("--go", action="store_true")
    ap.add_argument("--gguf-py", help="llama.cpp's gguf-py directory (--check decodes with it)")
    a = ap.parse_args()
    base = ModelFile(a.base)
    meta = json.loads(base.read("meta"))
    bt, gk = meta["tensors"], meta["gguf_kv"]
    kv, gt = read_gguf(a.gguf)
    L, E, F = (gk["museglimmer." + k] for k in ("block_count", "embedding_length", "feed_forward_length"))
    qd = gk["museglimmer.attention.head_count"] * 128
    kd = gk["museglimmer.attention.head_count_kv"] * 128
    V = len(gk["tokenizer.ggml.tokens"])
    if kv.get("tokenizer.ggml.tokens") != gk["tokenizer.ggml.tokens"]:
        raise SystemExit("the two files' vocabularies differ")
    # new name -> [(GGUF tensor, rows)], K, and where the rows are in the base's matrix
    plan = {"token_embd": ([("token_embd", V)], E, ("token_embd", [0])), "output": ([("output", V)], E, ("output", [0]))}
    for l in range(L):
        b = f"blk.{l}."
        q, k, v = gt[b + "attn_q.weight"][0], gt[b + "attn_k.weight"][0], gt[b + "attn_v.weight"][0]
        if not q == k == v:
            raise SystemExit(f"layer {l}: q, k and v have different types")
        plan[b + "attn_qkv"] = ([(b + "attn_q", qd), (b + "attn_k", kd), (b + "attn_v", kd)], E, (b + "attn_qgkv", [0, 2 * qd, 2 * qd + kd]))
        plan[b + "attn_qgate"] = ([(b + "attn_gate", qd)], E, (b + "attn_qgkv", [qd]))
        plan[b + "attn_output"] = ([(b + "attn_output", E)], qd, (b + "attn_output", [0]))
        for m, r, c in (("ffn_gate", F, E), ("ffn_up", F, E), ("ffn_down", E, F)):
            plan[b + m] = ([(b + m, r)], c, (b + m, [0]))
    used = set()
    for name, (parts, K, _) in plan.items():
        for g, rows in parts:
            t, d, _o = gt[g + ".weight"]
            if t not in BLOCK or d != [K, rows]:
                raise SystemExit(f"{g}: type {t} shape {d}, expected [{K}, {rows}] of one of {sorted(NAMES.values())}")
            used.add(g + ".weight")
    print("GGUF tensors not used:", sorted({n.split(".", 2)[-1] if n.startswith("blk.") else n for n in gt if n not in used}))
    if a.check:
        sys.path.insert(0, a.gguf_py)
        from gguf import GGMLQuantizationType as Q
        from gguf.quants import dequantize
        rng = np.random.default_rng(1)
        goff = base.section("gguf")[0]
        worst = {}
        with open(a.gguf, "rb") as f, open(a.base, "rb") as h:
            for name, (parts, K, (bn, at)) in plan.items():
                x = bt[bn + ".weight"]
                h.seek(goff + bt[bn + ".scale"]["offset"])
                sc = struct.unpack("<f", h.read(4))[0]
                for (g, rows), r0 in zip(parts, at):
                    t, d, o = gt[g + ".weight"]
                    rb = row_bytes(t, K)
                    want = sorted(rng.integers(0, rows, 6).tolist())
                    raw = []
                    for r in want:
                        f.seek(o + r * rb)
                        raw.append(np.frombuffer(f.read(rb), np.uint8))
                    A = dequantize(np.stack(raw), Q(t)).astype(np.float64)
                    B = nvfp4_rows(h, goff + x["offset"], x["shape"][1], K, sc, [release_row(r, g) + r0 for r in want]).astype(np.float64)
                    cos = (A * B).sum() / np.sqrt((A * A).sum() * (B * B).sum())
                    gain = (A * B).sum() / (B * B).sum()
                    key = g.split(".")[-1]
                    w = worst.setdefault(key, [2., 9., -9., 0])
                    w[0], w[1], w[2], w[3] = min(w[0], cos), min(w[1], gain), max(w[2], gain), w[3] + 1
        for k, w in worst.items():
            print(f"{k:12} matrices {w[3]:3}  lowest cosine {w[0]:.4f}  gain {w[1]:.3f} .. {w[2]:.3f}")
        # the norms the pack keeps against the GGUF's
        gap = 0.
        for l in range(L):
            for m in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
                n = f"blk.{l}.{m}.weight"
                if n not in gt:
                    print("no", n)
                    continue
                t, d, o = gt[n]
                with open(a.gguf, "rb") as f, open(a.base, "rb") as h:
                    f.seek(o), h.seek(goff + bt[n]["offset"])
                    A = np.frombuffer(f.read(E * (4 if t == 0 else 2)), "<f4" if t == 0 else "<f2" if t == 1 else "<u2")
                    B = (np.frombuffer(h.read(E * 2), "<u2").astype(np.uint32) << 16).view("<f4") + 1
                    gap = max(gap, float(np.abs(A - B).max()))
        print(f"norms: largest difference of the GGUF's from 1 + w: {gap:.2e}")
        return
    if not a.go:
        return
    out = a.out
    w = ModelWriter(out, exclusive=True)
    try:
        for n, (o, s, _d) in base.sections.items():
            if n.startswith("tokenizer/"):
                w.add_file(n, a.base, o, s)
        goff = base.section("gguf")[0]
        gone = {f"{bn}.{s}" for _n, (_p, _k, (bn, _r)) in plan.items() for s in ("weight", "scale")}
        keep = [n for n in bt if n not in gone]
        offs = w.add_parts("gguf", [(a.base, goff + bt[n]["offset"], bt[n]["bytes"]) for n in keep])
        tensors = {n: {**bt[n], "offset": o} for n, o in zip(keep, offs)}
        parts, at = [], []
        for name, (ps, K, _b) in plan.items():
            for g, rows in ps:   # rows of one matrix follow each other: whole blocks, no padding between them
                t, _d, o = gt[g + ".weight"]
                parts.append((name, g, a.gguf, o, rows * row_bytes(t, K)))

        def joined():
            from model_file import Stream
            for name, (ps, K, _b) in plan.items():
                own = [p[1:] for p in parts if p[0] == name]

                def chunks(own=own):
                    for g, src, o, size in own:
                        with open(src, "rb") as s:
                            s.seek(o)
                            if g.endswith(("attn_q", "attn_k")):
                                n = gt[g + ".weight"][1][1]
                                x = np.frombuffer(s.read(size), np.uint8).reshape(n, -1)
                                y = np.empty_like(x)
                                y[[release_row(i, g) for i in range(n)]] = x
                                yield y.tobytes()
                                continue
                            while size:
                                b = s.read(min(size, 64 << 20))
                                if not b:
                                    raise IOError("short read")
                                size -= len(b)
                                yield b
                yield Stream(sum(p[3] for p in own), chunks())
        offs = w.add_parts("ggml", joined())
        for (name, (ps, K, _b)), o in zip(plan.items(), offs):
            t = gt[ps[0][0] + ".weight"][0]
            rb, rows = row_bytes(t, K), sum(r for _g, r in ps)
            tensors[name + ".weight"] = {"type": NAMES[t], "type_id": t, "shape": [K, rows], "bytes": rb * rows, "row_bytes": rb,
                                         "offset": o, "section": "ggml", "how": "gguf_blocks"}
        meta["tensors"] = tensors
        meta["name"] = f"{gk.get('museglimmer.name', 'Muse Glimmer 1.5 30B')} {Path(a.gguf).stem}"
        gk["general.name"] = meta["name"]
        src = meta.get("sources")
        rec = {"file": Path(a.gguf).name, "bytes": os.path.getsize(a.gguf), "used_for": "projections, embedding and head"}
        meta["sources"] = (src if isinstance(src, list) else [src] if src else []) + [rec]
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
        w.close()
    except BaseException:
        w.f.close()
        os.unlink(out)
        raise
    print("wrote", out, f"{os.path.getsize(out) / 2**30:.2f} GiB")


main()
