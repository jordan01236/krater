# Linux on AMD: what this branch changes

Built and run with the ROCm 7.13 wheels on an RX 7900 XT (`gfx1100`) and an RX 9070 XT (`gfx1201`):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCHES=gfx1100 \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 "-DBASALT_MODELS=mistral5;museglimmer;qwen4exp;deepseek41"
```

- **Link error in `basalt-device`:** `mxfp4_rows_to_cols` is host code that the loader (`core`) calls, but it lived in `kernels`, which
  links `core`. It is now in `src/core/mxfp4_rows_to_cols.cpp`.
- **DeepSeek-V4.1-Flash stopped at the first prompt of 48 tokens or more** (`mqa_tc_fused: invalid argument`): the prompt attention
  kernel asked for 77.7 KB of shared memory, and AMD's limit is 64 KB. On HIP a block now takes 16 heads instead of 32 (55.6 KB). The
  layout on other backends is unchanged. Against the scalar kernel the difference is 3.3e-4 relative RMS (`ds41_prefill_attn_parity`).
- **DeepSeek and `HSA_USERPTR_FOR_PAGED_MEM=0`:** leave it unset. With it set, the driver kept restoring the pinned expert tier and
  decode fell from about 12 to under 1 token/s.

- **Mistral 5 Nano failed on `gfx1201`** (GPU page faults, then wrong experts after a prompt): the sample stage read rows past the
  end of a short candidate list, a 16 GB card never got its prompt buffers, and the card kept old address translations when a range
  was mapped again. All three are fixed; the engine now has the driver flush the translations.
- **RDNA4 (`gfx1201`):** the kernels written for `gfx11`'s matrix units now run on `gfx12`, in that card's own operand layout
  (`kr_*` in `include/basalt/gpu/runtime.hpp`).
- **One stream:** on HIP the decode work that was split over two GPU streams runs on one. Two streams at once cost the RX 9070 XT a
  third of Nano's speed (78 against 116 tokens/s) and make no difference on the RX 7900 XT. `BASALT_KRATER_FORK=1` splits them again.
- **Prompt reading:** the products of every quantized format, the BF16 product and DeepSeek's sparse prompt attention use the matrix
  units directly instead of emulating CUDA's tiles.
- **Experts in RAM on 2 MiB pages:** the engine used only the large pages that were free when it started. With a full page cache up to
  18 GB of Nano's experts stayed on 4 KB pages, and a CPU visit took 0.60 instead of 0.35 ms. The expert memory is now gathered into
  large pages before it is pinned; the log says "experts in RAM: X of Y GiB on huge pages". `BASALT_KRATER_HUGE=0` turns it off.
- **Qwen4's elastic KV on Linux:** a session starts with VRAM behind the first 4,096 cells of its KV, experts use the rest, and the
  KV takes it back as the conversation grows. This needs a HIP runtime that returns unmapped VRAM: 7.13 does, 7.0.2 does not. The
  engine tests this at start and otherwise backs the whole KV as before.
- **Copies over several mappings:** HIP refuses a copy or fill whose range spans more than one mapping. Such calls are now repeated
  mapping by mapping, or by a small kernel for 2-D copies inside the card.
- **Prompt reading with experts in RAM (Nano):** a prompt's rows are shared out between the card and the CPU, with copies on a thread
  of their own, from 64 rows on.
- **Prompt reading with experts on the SSD (DeepSeek):** guided reads, unbuffered expert reads, 12,288-row chunks and faster IQ1_M rows
  on the CPU.
- **CPUs without AVX-512:** the MXFP4 column kernel has an AVX2 version.

## Output edits (Mistral 5 Nano, Muse Glimmer)

A low-rank edit W' = W - B diag(s) B^T W of every matrix that writes the residual stream is the same as y' = y - B diag(s) B^T y on what
those matrices write. `BASALT_KRATER_EDIT=FILE` does that while the model runs: the pack stays as it is, nothing is quantized again, and
one pack serves with and without the edit. `tools/convert/output_edit.py` writes the file from a published edit (`B.<block>`, `s.<block>`)
or from a rank-1 LoRA whose A is -b^T W. It covers every row the model reads or writes, prompts and batch windows too; the drafters are
left alone, as the model checks their drafts. Saved conversations of an edited model are kept apart from the plain model's.
`GET /lora-adapters` lists the edit as llama.cpp lists its adapters. One card only; other models refuse to start with it.

## Settings for DeepSeek with experts on the SSD

| Variable | Effect |
| --- | --- |
| `BASALT_KRATER_BUS=1` | the GPU reads part of the RAM experts over PCIe while the CPU computes the others; same answers |
| `BASALT_KRATER_DISK_SKIP=0.2` | a written token leaves out an expert that only the file has when it carries less than this share of the token's routing weight. **This changes the answers.** Off by default |
| `BASALT_KRATER_AHEAD_PAIRS=N` | tokens x experts per token from which a prompt reads its file experts ahead across layers (12000 on AMD) |

## Switches for comparisons

`BASALT_KRATER_HUGE=0`, `BASALT_KRATER_ELASTIC_KV=0` (or `=N` cells backed at start), `BASALT_KRATER_GUIDED=0`,
`BASALT_KRATER_DIRECT=0`, `BASALT_KRATER_IQ1M=0` and `BASALT_KRATER_SPLIT_ELASTIC=0` each turn one of the changes above off.
`BASALT_KRATER_MAIN_PRIO=1` gives the main stream a high priority; it is off because it slowed Nano from about 120 to 74 tokens/s.

## Speed

Tokens per second, greedy, one request at a time. The RX 9070 XT sits in a Ryzen 7 9800X3D machine on PCIe 4.0 x8, the RX 7900 XT in a
Ryzen 7 5700X machine on PCIe 3.0 x16. Reading depends on the prompt's length.

| Model | RX 9070 XT write | read, ~4K / ~30K prompt | RX 7900 XT write | read, ~4K / ~30K prompt |
| --- | --- | --- | --- | --- |
| Qwen4 35B-A3B NVFP4, 256K context | 249-259 | 5,050 / 9,926 | 284 | 5,938 / 6,295 |
| Mistral 5 Nano MXFP4 | 121-127 | 3,276 / 4,126 | 112-119 | 2,339 / 2,971 |
| Muse Glimmer 1.5 30B NVFP4 | | | 105-122 | 1,163 / 1,148 |
| DeepSeek-V4.1-Flash IQ2_XXS, `BUS=1` and `DISK_SKIP=0.2` | 31-33 | 441-483 / 836-883 | | |

DeepSeek's prompt speed is set by the SSD (6.9 GB/s). Source code reads slower than plain text, as it asks for more
different experts: 583 at 8K and 755 at 18K, against 609-653 at 9-10K and 836-883 at 26-28K. On the RX 7900 XT, Qwen4 ran with the HIP 7.13 runtime; Glimmer and Nano ran with
7.0.2, because Glimmer crashed twice when the 7.13 runtime was combined with the 7.0.2 libraries.

## Known

- `ds41_prefill_attn_parity` and `ds41_prefill_index_parity` fail their packed (`fp8`) cases against the CPU reference on both cards.
  Those cases agree with the scalar kernel (3.5e-4 relative RMS), and the fp16 cases pass. DeepSeek was only run with `--kv fp16`.
- `window_gemm_parity` and `dec_gdn_parity` fail on `gfx1100`: the FP8 rows' last digits depend on how many tokens run at once.
- `mistral5_sdsa_parity` fails 6 checks on both cards.
