# Setting Krater up on Linux

For a Radeon RX 7000 (`gfx1100` to `gfx1102`) or RX 9000 (`gfx1200`, `gfx1201`). Built and used on an RX 7900 XT (20 GB) and an RX 9070 XT (16 GB) with Ubuntu 26.04; other cards and distributions are untested. All commands run from the repository folder, and everything lands in it: `.rocm` (AMD's compiler and libraries), `.venv` (server packages), `build-*`, `bin`, `models`, `conversations`. Deleting the folder removes it all. No ROCm installation is needed or used.

## 1. What you need

| | |
| :-- | :-- |
| Card | 16 GB of video memory or more |
| RAM | Qwen4: 48 GB (it takes about 26 GB, up to 31 GB with saved chats). Mistral 5 Nano: 64 GB. Glimmer: 32 GB, and a card of 20 GB or more; with 16 GB `glimmer-16gb` |
| Disk | 13 GB for the compiler, 2 GB for the build, plus the model: Qwen4 35 GB, Mistral 60 GB, Glimmer 20 GB (`glimmer-16gb`: 50 GB while it is made, 17 GB afterwards) |
| System | A current kernel with the `amdgpu` driver, Python 3.12 or newer |

```sh
sudo apt install build-essential cmake ninja-build git python3-venv
sudo usermod -aG render,video $USER      # access to the card; log out and in again afterwards
```

## 2. Compiler, packages and build

```sh
git clone -b rdna4 https://github.com/jordan01236/krater.git
cd krater
krater/install.sh
```

It finds the card, installs AMD's ROCm 7.13.0 wheels for it into `.rocm`, the server's Python packages into `.venv`, and builds `bin/basalt`. The compiler prints many warnings; only `error:` counts. If the PC runs out of memory while building, use `JOBS=6 krater/install.sh`. After a code change, run `krater/build.sh`.

## 3. A model

```sh
.venv/bin/python krater/models.py --plain qwen4
```

| Name | Model | Download |
| :-- | :-- | --: |
| `qwen4` | Qwen4-35B-A3B, 4-bit | 35 GB |
| `mistral` | Mistral 5 Nano 95B-A7B, 4-bit | 60 GB |
| `glimmer-original` | Muse Glimmer 1.5 30B, 4-bit | 20 GB |
| `glimmer-16gb` | Muse Glimmer 1.5 30B, 3-bit (UD-IQ3_XXS), for RX 9000 cards with 16 GB. Made on your PC from two downloads | 32 GB |
| `glimmer` | Muse Glimmer 1.5 30B Heretic, an uncensored version | 20 GB |

The script checks every file's SHA-256, and an interrupted download continues when you run it again. `--models DIR` stores the files elsewhere; then give the start script `MODELS=DIR`. Without `--plain`, Qwen4 gets upstream's merged drafter, which needs twice the disk space during setup; the speeds below are without it.

## 4. Start

```sh
krater/start.sh qwen4
```

Open <http://127.0.0.1:8085> for the web chat, or use any OpenAI-compatible client with the base URL `http://127.0.0.1:8085/v1`, any key and the model name `qwen4`:

```sh
curl http://127.0.0.1:8085/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen4", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Ctrl+C stops the server. To measure it: `.venv/bin/python krater/bench.py qwen4`.

```sh
CTX=131072 krater/start.sh qwen4                                   # a shorter context leaves more video memory to the model
HOST=0.0.0.0 krater/start.sh qwen4 --api-key-file mykey.txt        # reachable from other devices, with a key
DEVICE=1 krater/start.sh qwen4                                     # the second card
```

Close other programs that use the card before a model loads. Qwen4 fills the card on purpose: free video memory holds experts, and the chat takes it back as it grows. `--vram-reserve-mib 1500` leaves more to a desktop.

Conversations are saved **unencrypted** in `conversations/`, up to 4 GB a model, so that a long chat need not be read again. `--conversation-cache-disk-mib 0` turns that off.

## Uncensored versions without a second model

An "abliteration" published as a small low-rank edit can run on the unchanged pack, at the same speed: convert it once, then start with `EDIT`. The edits are other people's work and are not part of this repository.

```sh
.venv/bin/python tools/convert/output_edit.py -h
EDIT=glimmer.edit krater/start.sh glimmer-original      # or glimmer-16gb, mistral
```

## When something goes wrong

| What you see | What to do |
| :-- | :-- |
| `access to the card (/dev/kfd)` | `sudo usermod -aG render,video $USER`, then log out and in |
| `No supported Radeon card found` | The card is older than RX 7000, or `amdgpu` is not loaded. With several cards, set `DEVICE=N` |
| `lower --max-context` | Another program holds video memory. Close it, or start with a smaller `CTX` |
| `glimmer-16gb` does not start, or only with less context | It needs 15 GB of the card. Use the desktop on the integrated graphics, close programs, or start with `CTX=131072` |
| Qwen4 is slow | Not every expert fits. Close other programs on the card and start it again: the split is decided at loading |
| Mistral cannot pin its experts, or runs at a few tokens/s | Linux lets the driver pin half of the RAM. For 48 GiB, add `ttm.pages_limit=12582912` to the kernel's command line and reboot |
| A build error after changing the ROCm version | Delete `build-*` and run `krater/build.sh` |

`krater/start.sh` uses only the libraries in `.rocm`, whatever ROCm the system has.

What this branch changes in the engine, all switches and the settings for DeepSeek-V4.1-Flash are in [docs/linux-amd.md](../docs/linux-amd.md).
