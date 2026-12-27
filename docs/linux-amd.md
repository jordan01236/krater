# Linux on AMD: what this branch changes

How to install and start it: [krater/SETUP-LINUX.md](../krater/SETUP-LINUX.md). `krater/build.sh` builds the engine; without it, with the
ROCm 7.13 wheels, for an RX 7900 XT (`gfx1100`; an RX 9070 XT is `gfx1201`):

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
- **Glimmer aborted every few minutes with HIP 7.13** ("unhandled exception", or SIGSEGV, in `hipStreamSynchronize`) under a mix of
  pictures and long prompts. That runtime shares hardware queues between streams and, to see whether one is idle, reads the last signal of
  every other stream, which may be freed by then. Glimmer now starts with `DEBUG_HIP_DYNAMIC_QUEUES=0`, at no cost in speed. The other
  models keep the default: they never showed it, and Nano wrote 15% slower without the sharing on the RX 9070 XT.
- **Glimmer's prompt kernels kept their operands in scratch memory:** arrays that a lambda captured by reference were written to and read
  from video memory at every step. Out of it, Glimmer reads 7 to 10% faster on the RX 7900 XT. Worth a look in any HIP kernel:
  `llvm-readelf --notes` on the code object, `.private_segment_fixed_size` should be 0 in a hot one.
- **Prompt products of Q4_K, Q5_K, Q5_1, Q8_0, IQ2_XXS and IQ3_XXS (`mmq`):** the same flaw from another side: all of a tile's scales were
  loaded at once, more than a thread's registers hold. They now come a group at a time: 1.4 to 6 times the speed from 64 rows on, on both
  cards, and the same bits. DeepSeek reads 25% faster on the RX 9070 XT.
- **CPUs without AVX-512:** the MXFP4 column kernel has an AVX2 version.

## Glimmer on 16 GB: a GGUF's own blocks

The 4-bit pack needs a card of 20 GB. On RDNA 4 the engine also runs the blocks of a llama.cpp GGUF as they are (Q4_K, Q5_K, IQ2_S,
IQ3_XXS and IQ3_S, bit for bit), so a UD-IQ3_XXS file fits 16 GB with 192K of context, the drafter and pictures:

```sh
.venv/bin/python krater/models.py glimmer-16gb      # downloads both files and converts, or by hand:
.venv/bin/python tools/convert/museglimmer_gguf.py Muse-Glimmer-1.5-30B-NVFP4.basalt Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf OUT.basalt --go
```

The NVFP4 pack gives the norms, drafter, image encoder and tokenizer. Start it with `--kv nvfp4 --vram-reserve-mib 200 --max-context 196608`.
On the same file, llama.cpp (Vulkan, DFlash 2) wrote 59-61 and read about 1,160 tokens/s on the RX 9070 XT; this writes 90-99 and reads
1,650-1,690. HumanEval at low effort: 164 of 164, llama.cpp 162. `tests/kernels/gg_dense_check.cpp` holds the kernels' check.

## Output edits (Mistral 5 Nano, Muse Glimmer)

A low-rank edit W' = W - B diag(s) B^T W of every matrix that writes the residual stream is the same as y' = y - B diag(s) B^T y on what
those matrices write. `BASALT_KRATER_EDIT=FILE` does that while the model runs: the pack stays as it is, nothing is quantized again, and
one pack serves with and without the edit. `tools/convert/output_edit.py` writes the file from a published edit (`B.<block>`, `s.<block>`)
or from a rank-1 LoRA whose A is -b^T W. It covers every row the model reads or writes, prompts and batch windows too; the drafters are
left alone, as the model checks their drafts. Saved conversations of an edited model are kept apart from the plain model's.
`GET /lora-adapters` lists the edit as llama.cpp lists its adapters. One card only; other models refuse to start with it.

DeepSeek-V4.1 takes a **tensor swap** through the same variable instead: whole tensors read from the file in place of the pack's (all
but the experts, the token embedding and the Engram table), of the same type and shape. An edited model that changes 82 tensors is then a
1.7 GB file beside the pack instead of a second pack of 258 GB, at the same speed. `tools/convert/tensor_swap.py` writes it from the edited
GGUF's shards.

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
| Qwen4 35B-A3B NVFP4, 256K context | 242-259 | 4,470-5,050 / 10,000 | 274-284 | 4,860-5,940 / 6,300-6,420 |
| Mistral 5 Nano MXFP4 | 119-127 | 2,580-3,280 / 3,160-4,130 | 107-119 | 1,900-2,340 / 2,940-3,070 |
| Muse Glimmer 1.5 30B NVFP4 | | | 97-122 | 1,210-1,345 / 1,180-1,290 |
| Muse Glimmer 1.5 30B UD-IQ3_XXS | 90-99 | 1,650 / 1,690 (1,180 at 148K) | | |
| DeepSeek-V4.1-Flash IQ2_XXS, `BUS=1` and `DISK_SKIP=0.2` | 28-39 | 372-386 / 968-977 | | |

DeepSeek read a text with much source code, which asks for more different experts than prose: 372-386 at 4K, 700-707 at 8K and 968-977
at 28K tokens. Most of what is left is waiting for the SSD (6.9 GB/s). All models run with the 7.13 wheels alone; on the RX 7900 XT some of
Glimmer's and Nano's figures come from the 7.0.2 runtime, which is as fast.

## Known

- `ds41_prefill_attn_parity` and `ds41_prefill_index_parity` fail their packed (`fp8`) cases against the CPU reference on both cards.
  Those cases agree with the scalar kernel (3.5e-4 relative RMS), and the fp16 cases pass. DeepSeek was only run with `--kv fp16`.
- `window_gemm_parity` and `dec_gdn_parity` fail on `gfx1100`: the FP8 rows' last digits depend on how many tokens run at once.
- `mistral5_sdsa_parity` fails 6 checks on both cards.
