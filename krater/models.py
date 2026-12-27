"""Download the models Krater was tuned on, build its drafters, check every file and write krater/config.json.

    .venv\\Scripts\\python.exe krater\\models.py qwen4 [mistral] [glimmer] [glimmer-original] [glimmer-16gb] [qwen4-uncensored]
        [--models DIR]      where the model files go (default: models\\ in this repository)
        [--port 8085]       port written to the config
        [--no-hash]         skip the SHA-256 checks of files that are already there
        [--plain]           Qwen4 with the drafter its pack comes with: no merged copy, half the disk space (krater/start.sh takes either)

Sources are pinned to the exact Hugging Face revisions used for the benchmarks. A second run downloads nothing that is
already there. The config lists every model found in DIR, so models can be added one at a time.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# repository, revision, file, bytes, sha256
PACKS = {
    "qwen4": ("jesdga/Qwen4-35B-A3B-Basalt", "e986e975935d96b01f491dd9f9bf4ca9dce112d5", "Qwen4-35B-A3B-NVFP4.basalt",
              34384266513, "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"),
    "mistral": ("jesdga/Mistral-5-Nano-Basalt", "3a5683425369909fd2b9cb48fb8793567c6e156b",
                "Mistral-5-Nano-Preview-MXFP4.basalt", 59214119810,
                "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"),
    "glimmer": ("L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt", "7a76cb63845bf6b93fea1a45476dec3cf44d18c1",
                "Muse-Glimmer-1.5-30B-Heretic-NVFP4.basalt", 19307681320,
                "701c8a5589af114b01a430cfc47d290a4d06b0a90427db566b431a96e5f5b9af"),
    "glimmer-original": ("jesdga/Muse-Glimmer-1.5-Basalt", "cc9927ff66a17699b784c3840ca2537e61a841d3",
                         "Muse-Glimmer-1.5-30B-NVFP4.basalt", 19307681408,
                         "81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e"),
    "qwen4-uncensored": ("Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt",
                         "980382d2e7966d51293b9203a314ca99e92a7a09",
                         "Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4.basalt", 44624659673,
                         "7d0334d1168797fa8bd3431ed785814d078e9229da99906251ed3a465fc119bc"),
}
# "glimmer-16gb" is made here from two files: the blocks of a 3-bit GGUF in the frame of the 4-bit pack (drafter, image encoder)
GLIMMER_16GB = ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "3fd47b689ebdc2e160b537717cae869a85e1811a",
                "Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf", 13124419872,
                "918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1")
# the Qwen4 drafter: repository, revision, weight in the average, sha256 of model.safetensors (the first gives the layout)
QWEN4_DRAFTERS = [
    ("quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent", "f262c6699cda57acbd9230e90fd079b458ce2e50", 0.33,
     "8cee149f1f954958cba8750652266c45e9f6e18d73b5f0606b650bde41ac1255"),
    ("dari-ai/Qwen4-35B-A3B-DFlash2-Agent", "3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9", 0.34,
     "c2f9f5cf51477acd210f79da64de2cba8053b784979bc8e3d4995cefc96e8b39"),
    ("omkardamame/Qwen4-35B-A3B-DFlash2-v3", "4c7e1c7a86dfa934d8f7b74081807740d4adf964", 0.33,
     "2d323b4646c98f394ac182c3b47642cad2fda632d5828adfa711ee6ae901a5f2"),
]
QWEN4_DRAFTER_SHA = "bf14aaa6af0e4a1a5c804812b9c6aceae33375ba1adc4e34c50c3df2d5d28081"
MISTRAL_DRAFTER = ("andginja/Mistral-5-Nano-95B-A7B-EAGLE3-3Tap", "e325da650245f97866c5aa6b0e2398cf08d0e470",
                   "eagle3_v9_stock_20k.safetensors", 219652592,
                   "832b1e550724982006aa0948703ab527f526ca9f4460af170e388ee103422bff")
MISTRAL_MTP_SHA = "3b78b1a8bc861c356971cd98f3c1fed3f95a49c9c3f6a32bc77ba27ac2e19fd0"

COMMON = {"gpu": "0", "vision": "dynamic", "idle-unload": 600, "fit-max-tokens": True, "vram-reserve-mib": 700,
          "prompt-cache": 6, "checkpoint-pool-mib": 2048, "conversation-cache-mib": 2048, "conversation-cache-slots": 2,
          "conversation-cache-disk-mib": 6144}
K128, K256 = {"max-context": 131072}, {"max-context": 262144}
GLIMMER = {"temperature": 0.6, "top-p": 0.95, "top-k": 40}
PRESETS = {   # what is served from which file; "-busy" leaves more VRAM to a desktop with other programs on the card
    "qwen4": {"qwen4-128k": {"kv": "int8", **K128}, "qwen4-256k": {"kv": "nvfp4", **K256},
              "qwen4-128k-busy": {"kv": "int8", **K128, "vram-reserve-mib": 1500}},
    "mistral": {"mistral5-nano-128k": {**K128, "stall-seconds": 300}, "mistral5-nano-256k": {**K256, "stall-seconds": 300}},
    "glimmer": {"glimmer-128k": {**K128, **GLIMMER}, "glimmer-256k": {**K256, **GLIMMER}},
    "glimmer-original": {"glimmer-original-128k": {**K128, **GLIMMER}, "glimmer-original-256k": {**K256, **GLIMMER}},
    "qwen4-uncensored": {"qwen4-uncensored-128k": {"kv": "int8", **K128}, "qwen4-uncensored-256k": {"kv": "nvfp4", **K256}},
}


def sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path: Path, want: str) -> None:
    print(f"  checking {path.name} ...", flush=True)
    if (got := sha256(path)) != want:
        sys.exit(f"{path} is damaged or another version (SHA-256 {got}, expected {want}). Delete it and run this again.")


def need_space(folder: Path, size: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < size + (5 << 30):
        sys.exit(f"{folder} has {free >> 30} GiB free; this step needs {(size >> 30) + 5} GiB.")


def fetch(repo: str, revision: str, name: str, folder: Path, want: str, size: int, verify: bool) -> Path:
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fresh = not path.exists()
    if fresh:
        need_space(folder, size)
        print(f"  downloading {repo}/{name} ({size / 1e9:.1f} GB)", flush=True)
        hf_hub_download(repo, name, revision=revision, local_dir=folder)
    if (fresh or verify) and want:
        check(path, want)
    return path


def with_drafter(pack: Path) -> Path:
    return pack.with_name(pack.stem + "-krater.basalt")


def qwen4_drafter(work: Path, verify: bool) -> Path:
    from qwen4_drafter import merge
    out = work / "qwen4-drafter"
    if not (out / "model.safetensors").exists():
        parts = []
        for repo, revision, weight, digest in QWEN4_DRAFTERS:
            folder = work / repo.split("/")[1]
            fetch(repo, revision, "config.json", folder, "", 0, verify)
            fetch(repo, revision, "model.safetensors", folder, digest, 790326352, verify)
            parts.append((folder, weight))
        print("  merging the three drafters", flush=True)
        merge(out, parts)
    check(out / "model.safetensors", QWEN4_DRAFTER_SHA)
    return out


def setup(key: str, models: Path, verify: bool, plain: bool = False) -> None:
    repo, revision, name, size, digest = PACKS[key]
    print(f"{key}:", flush=True)
    if key.startswith("qwen4") and with_drafter(models / name).exists():
        print("  ready")
        return
    pack = fetch(repo, revision, name, models, digest, size, verify)
    work = models / "drafters"
    if plain and key.startswith("qwen4"):
        print("  ready")
    elif key.startswith("qwen4"):
        drafter = qwen4_drafter(work, verify)
        need_space(models, size)
        out = with_drafter(pack)
        print(f"  writing {out.name}: the pack with the merged drafter", flush=True)
        subprocess.run([sys.executable, str(REPO / "tools/convert/convert.py"), "--splice", str(pack), "--drafter", str(drafter),
                        "--out", str(out)], check=True)   # appears under its name only when it is whole
        print(f"  ready. {pack.name} is no longer needed; delete it to get {size / 1e9:.0f} GB back.")
    elif key == "mistral":
        mtp = Path(str(pack) + ".mtp")   # the engine looks for exactly this name beside the pack
        if not mtp.exists():
            from mistral_drafter import build
            repo, revision, name, size, digest = MISTRAL_DRAFTER
            weights = fetch(repo, revision, name, work, digest, size, verify)
            print(f"  building {mtp.name}", flush=True)
            build(pack, mtp, weights)
        check(mtp, MISTRAL_MTP_SHA)
        print("  ready")
    else:
        print("  ready")


def glimmer_16gb(models: Path, verify: bool) -> None:
    print("glimmer-16gb:", flush=True)
    out = models / (Path(GLIMMER_16GB[2]).stem + ".basalt")
    if not out.exists():
        repo, revision, name, size, digest = PACKS["glimmer-original"]
        base = fetch(repo, revision, name, models, digest, size, verify)
        repo, revision, name, size, digest = GLIMMER_16GB
        blocks = fetch(repo, revision, name, models, digest, size, verify)
        need_space(models, 17 << 30)
        print(f"  writing {out.name}", flush=True)
        part = out.with_suffix(".part")
        part.unlink(missing_ok=True)
        subprocess.run([sys.executable, str(REPO / "tools/convert/museglimmer_gguf.py"), str(base), str(blocks), str(part), "--go"], check=True)
        part.rename(out)
        print(f"  {base.name} and {blocks.name} are no longer needed; delete them to get 32 GB back.")
    print("  ready. RX 9000 only: krater/start.sh glimmer-16gb")


def write_config(models: Path, port: int, plain: bool = False) -> Path:
    entries = []
    for key, presets in PRESETS.items():
        pack = models / PACKS[key][2]
        if key.startswith("qwen4") and not (plain and not with_drafter(pack).exists()):
            pack = with_drafter(pack)
        if not pack.exists() or (key == "mistral" and not Path(str(pack) + ".mtp").exists()):
            continue
        for alias, own in presets.items():
            cache = (REPO / "conversations" / alias).as_posix()
            entries.append({"alias": alias, "model": pack.as_posix(), **COMMON, "conversation-cache-dir": cache, **own})
    config = {"version": 2, "engine": {"resident-experts": True, "ple-io": "ram"},
              "server": {"host": "127.0.0.1", "port": port, "lazy": True}, "models": entries}
    path = HERE / "config.json"
    path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {', '.join(e['alias'] for e in entries)}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", choices=[*PACKS, "glimmer-16gb"], metavar="MODEL", help=", ".join([*PACKS, "glimmer-16gb"]))
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--no-hash", action="store_true")
    ap.add_argument("--plain", action="store_true")
    a = ap.parse_args()
    a.models = a.models.resolve()
    a.models.mkdir(parents=True, exist_ok=True)
    for n in dict.fromkeys(a.names):
        if n == "glimmer-16gb":
            glimmer_16gb(a.models, not a.no_hash)
        else:
            setup(n, a.models, not a.no_hash, a.plain)
    write_config(a.models, a.port, a.plain)
