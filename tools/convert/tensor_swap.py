#!/usr/bin/env python3
"""Writes a tensor swap (include/basalt/core/output_edit_file.hpp): the tensors of an edited GGUF that differ from a DeepSeek-V4.1
pack's own, to be loaded in their place, so that the edited model needs no pack of its own.

  tensor_swap.py PACK.basalt OUT EDITED-00001-of-0000N.gguf [more shards...]

The edited model must be quantized as the pack is. Shards without a changed tensor can be left out. Experts are not compared: the
pack holds them in another layout, and a swap cannot replace them. An edit that changes them needs a pack of its own."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile  # noqa: E402


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    pack_path, out_path, shards = sys.argv[1], sys.argv[2], sys.argv[3:]
    pack = ModelFile(pack_path)
    meta = json.loads(pack.read("meta"))
    if meta.get("arch") != "deepseek41":
        sys.exit(f"{pack_path} holds {meta.get('arch')}: only DeepSeek-V4.1 packs take a tensor swap")
    base, own = pack.section("gguf")[0], meta["tensors"]
    never = {"token_embd.weight", "per_layer_token_embd.weight"}
    found, same, skipped = [], 0, 0
    with open(pack_path, "rb") as p:
        for shard in shards:
            g = GGUFFile(Path(shard))
            with open(shard, "rb") as f:
                for t in g.tensors:
                    e = own.get(t.name)
                    if e is None:
                        skipped += 1
                        continue
                    if e["type_id"] != t.type_id or e["shape"] != list(t.shape):
                        sys.exit(f"{t.name}: {t.type_name} {t.shape}, the pack holds {e['type']} {e['shape']}")
                    p.seek(base + e["offset"])
                    f.seek(g.data_start + t.offset)
                    new = f.read(e["bytes"])
                    if new == p.read(e["bytes"]):
                        same += 1
                    elif t.name in never:
                        sys.exit(f"{t.name} differs: a swap cannot replace it")
                    else:
                        found.append((t.name, e, shard, g.data_start + t.offset))
    print(f"{len(found)} tensors differ, {same} are the pack's own, {skipped} not compared (experts and tables)")
    if not found:
        sys.exit("nothing to write")
    head, at = {"__metadata__": {"format": "basalt tensor swap v1", "arch": "deepseek41"}}, 0
    for name, e, _, _ in found:
        head[name] = {"dtype": "U8", "shape": [e["bytes"]], "data_offsets": [at, at + e["bytes"]], "type": e["type_id"], "dims": e["shape"]}
        at += e["bytes"]
    raw = json.dumps(head, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 4096)
    with open(out_path, "wb") as o:
        o.write(struct.pack("<Q", len(raw)) + raw)
        for _, e, shard, off in found:
            with open(shard, "rb") as f:
                f.seek(off)
                o.write(f.read(e["bytes"]))
    print(f"{out_path}: {at / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
