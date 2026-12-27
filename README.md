# Krater

<p>
  <img src="https://img.shields.io/badge/GPU-RX%207000%20%7C%20RX%209000-ED1C24?logo=amd" alt="GPU: RX 7000 and RX 9000">
  <img src="https://img.shields.io/badge/OS-Linux-FCC624?logo=linux&logoColor=black" alt="OS: Linux">
  <img src="https://img.shields.io/badge/ROCm-7.13.0-555555" alt="ROCm 7.13.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

**This branch (`rdna4`) is Krater for Linux, on Radeon RX 7000 and RX 9000 cards.** It is a fork of [syntstar/krater](https://github.com/syntstar/krater), which is made for the RX 7900 XTX on Windows; the `krater` branch here is that version, unchanged.

Krater is a local inference engine and OpenAI-compatible server for large language models. It runs Qwen4-35B-A3B, Mistral 5 Nano 95B and Muse Glimmer 1.5 30B with 4-bit weights, speculative decoding, image input and up to 256K context.

Krater is itself forked from [Caldera](https://github.com/yassinsolim/caldera), the AMD port of [Basalt](https://github.com/jesdga95/basalt).

## Linux: quick start

```sh
sudo apt install build-essential cmake ninja-build git python3-venv
sudo usermod -aG render,video $USER          # then log out and in again

git clone -b rdna4 https://github.com/jordan01236/krater.git
cd krater
krater/install.sh                            # AMD's compiler (13 GB) into this folder, then the build
.venv/bin/python krater/models.py --plain qwen4
krater/start.sh qwen4
```

Open `http://127.0.0.1:8085` for the web chat, or point any OpenAI-compatible client at `http://127.0.0.1:8085/v1`. The [Linux setup guide](krater/SETUP-LINUX.md) has the requirements, the other models, the options and troubleshooting. **Coding agents:** read [AGENTS.md](AGENTS.md).

### Speed on Linux

Tokens per second, one request at a time, measured on this branch. Writing depends on the text, reading on the prompt's length (about 4K and 20-30K tokens).

| Model | RX 9070 XT, 16 GB: writing | reading | RX 7900 XT, 20 GB: writing | reading |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B, 4-bit | 242-259 | 4,500-10,100 | 274-284 | 4,900-6,400 |
| Mistral 5 Nano 95B-A7B, 4-bit | 119-127 | 2,600-4,100 | 107-119 | 1,900-3,100 |
| Muse Glimmer 1.5 30B, 4-bit | does not fit | | 97-122 | 1,180-1,340 |
| Muse Glimmer 1.5 30B, 3-bit | 90-99 | 1,650-1,690 | RX 9000 only | |
| DeepSeek-V4.1-Flash, 2-bit, experts on an SSD | 28-39 | 370-980 | not measured | |

What changed in the engine, and every switch: [docs/linux-amd.md](docs/linux-amd.md).

## The original: Windows and the RX 7900 XTX

Everything below is the original project's page. Its scripts (`.ps1`) and benchmarks are for Windows; this branch was not tested there.

<p align="center">
  <a href="docs/krater/demo.mp4"><img src="docs/krater/demo.jpg" alt="Krater and llama.cpp generating the same program side by side" width="760"></a>
</p>

> [!NOTE]
> This project is provided as is and is not actively maintained.

### Features

- **Native RDNA 3 kernels:** WMMA implementations of attention, dense and expert layers, output head and vision encoder for `gfx1100`.
- **Speculative decoding:** tuned DFlash 2 and MTP/EAGLE-3 drafters, enabled by default.
- **Hybrid GPU and CPU inference:** runs the 95B Mistral 5 Nano on a 24 GB card, with the remaining experts in system RAM.
- **OpenAI and Anthropic APIs:** streaming, tool calls, reasoning levels and images, plus a built-in web chat.
- **Conversation cache:** long chats continue without being processed again, even after a restart.
- **Scripted setup:** installs the toolchain into the repository folder, builds the engine, and downloads and verifies the models.

### Benchmarks

RX 7900 XTX, Ryzen 7 9800X3D, 64 GB DDR5-6400, Windows 11, single request, 128K context. Prompt speed and time to first token (TTFT) are measured with a prompt of about 25K tokens.

| Model | Engine | Generation (tok/s) | Prompt (tok/s) | TTFT |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | **Krater** | **370** | **7,250** | **3.7 s** |
| | llama.cpp | 145 | 3,077 | 8.7 s |
| Mistral 5 Nano 95B-A7B | **Krater** | **160** | **4,209** | **6.0 s** |
| | llama.cpp | 34 | 800 | 31.8 s |
| Muse Glimmer 1.5 30B | **Krater** | **108** | **1,539** | **16.4 s** |
| | llama.cpp | 73 | 1,012 | 24.9 s |

Quantization formats differ between the engines for Qwen4 and Muse Glimmer. See [benchmarks](docs/krater/benchmarks.md) for formats, settings, results by task and the comparison with Caldera.

### Requirements

- AMD Radeon RX 7900 XTX (24 GB) with a current Adrenalin driver
- Windows 11
- 64 GB of system RAM
- [Python](https://www.python.org/downloads/) 3.12 or newer (64-bit) and [Git](https://git-scm.com)
- [Visual Studio 2022 Build Tools](krater/SETUP.md#1-tools) with the C++ workload
- 15 GB of disk space for the toolchain and build, plus the [models](#models)

Other `gfx1100` cards and smaller amounts of RAM are untested.

### Quick start on Windows

Run in PowerShell:

```powershell
git clone https://github.com/syntstar/krater.git   # the original
cd krater

# Install the ROCm SDK and Python packages into this folder and build the engine
powershell -ExecutionPolicy Bypass -File krater\install.ps1

# Download and prepare a model
.venv\Scripts\python.exe krater\models.py qwen4

# Start the server
powershell -ExecutionPolicy Bypass -File krater\start.ps1
```

Open `http://127.0.0.1:8085` for the web chat. Close other programs that use the GPU before the model loads: Qwen4 reaches full speed only when all of its experts fit in VRAM.

To stop the server, run `krater\stop.ps1` the same way. The [setup guide](krater/SETUP.md) covers each step and troubleshooting.

**Coding agents:** open the repository and ask the agent to read [AGENTS.md](AGENTS.md) and set up Krater.

## Models

| Model | `models.py` name | Presets | Pack | Disk space | License |
| --- | --- | --- | --- | ---: | --- |
| Qwen4-35B-A3B | `qwen4` | `qwen4-128k`, `qwen4-256k` | [NVFP4](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | 35 GB | Apache-2.0 |
| Mistral 5 Nano 95B-A7B | `mistral` | `mistral5-nano-128k`, `mistral5-nano-256k` | [MXFP4](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | 60 GB | [Mistral 5 Ecosystem](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md) |
| Muse Glimmer 1.5 30B Heretic (uncensored) | `glimmer` | `glimmer-128k`, `glimmer-256k` | [NVFP4](https://huggingface.co/L3Digital/Muse-Glimmer-1.5-30B-Heretic-NVFP4-Basalt) | 20 GB | Apache-2.0 |
| Qwen4-35B-A3B Heretic v3 (uncensored) | `qwen4-uncensored` | `qwen4-uncensored-128k`, `qwen4-uncensored-256k` | [NVFP4](https://huggingface.co/Delamain21/Qwen4-35B-A3B-Uncensored-Heretic-v3-NVFP4-Basalt) | 45 GB | Apache-2.0 |

All models support image input. The Qwen4 models temporarily need twice the listed disk space during setup. `qwen4-128k-busy` reserves more VRAM for other programs. The server loads one model at a time and switches when a request names another preset.

## API

Use any OpenAI-compatible client with the base URL `http://127.0.0.1:8085/v1`, any API key and a preset name as the model:

```powershell
$body = @{ model = "qwen4-128k"; messages = @(@{ role = "user"; content = "Hello!" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8085/v1/chat/completions -Method Post -ContentType "application/json" -Body $body).choices[0].message.content
```

The Anthropic Messages API is available at `/v1/messages`. An example configuration for the [pi](https://github.com/earendil-works/pi) coding agent is in [krater/pi-models.example.json](krater/pi-models.example.json).

## Documentation

| | |
| --- | --- |
| [Linux setup guide](krater/SETUP-LINUX.md) | Installation, settings and troubleshooting on Linux |
| [Linux and RDNA 4](docs/linux-amd.md) | What this branch changes, speeds and switches |
| [Windows setup guide](krater/SETUP.md) | Installation, settings and troubleshooting on Windows |
| [Benchmarks](docs/krater/benchmarks.md) | Method, formats and detailed results |
| [Changes from Caldera](docs/krater/changes.md) | Optimizations, fixes and known issues |
| [Configuration](docs/configuration/index.md) | All server and engine options (upstream) |
| [Running and API](docs/running.md) | API reference and features (upstream) |

The other pages in `docs/` are inherited from Caldera and Basalt and may not apply to Krater.

## Credits

- [Krater](https://github.com/syntstar/krater) (MIT): the project this branch is based on, its RDNA 3 kernels, drafters and Windows scripts
- [Caldera](https://github.com/yassinsolim/caldera) (MIT): HIP port and RDNA kernels
- [Basalt](https://github.com/jesdga95/basalt) (MIT): engine, server, `.basalt` format and model packs
- [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix) (Apache-2.0), [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): code and kernels used by Basalt
- [spark.cu](https://github.com/andginja/spark.cu) (MIT): EAGLE-3 drafter for Mistral 5 Nano
- [Valinor](https://github.com/chaples55/Avalon-TP) (MIT): column layout for Mistral 5 Nano's expert matrices
- DFlash 2 drafters by [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent), [quant-mind](https://huggingface.co/quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent) and [omkardamame](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v3)
- Model packs by [jesdga](https://huggingface.co/jesdga), [L3Digital](https://huggingface.co/L3Digital) and [Delamain21](https://huggingface.co/Delamain21)

## License

[MIT](LICENSE). Third-party notices, including the separately licensed Mistral chat template, are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Models are subject to their own licenses.
