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

## Settings for DeepSeek with experts on the SSD

| Variable | Effect |
| --- | --- |
| `BASALT_KRATER_BUS=1` | the GPU reads part of the RAM experts over PCIe while the CPU computes the others; same answers |
| `BASALT_KRATER_DISK_SKIP=0.2` | a written token leaves out an expert that only the file has when it carries less than this share of the token's routing weight. **This changes the answers.** Off by default |
| `BASALT_KRATER_AHEAD_PAIRS=N` | tokens x experts per token from which a prompt reads its file experts ahead across layers (12000 on AMD) |

## Speed

Tokens per second, greedy, one request at a time (Ryzen 7 9800X3D with the 9070 XT on PCIe 4.0 x8):

| Model | RX 9070 XT write | RX 7900 XT write |
| --- | --- | --- |
| Qwen4 35B-A3B NVFP4 | 268 | 303 |
| Mistral 5 Nano MXFP4 | 116 | 87 |
| Muse Glimmer 1.5 30B NVFP4 | | 122 |
| DeepSeek-V4.1-Flash IQ2_XXS, both settings above | 31 | |

DeepSeek on the RX 9070 XT reads a 3.8K-token prompt at about 255 tokens/s and a 25K one at about 650; its SSD (6.9 GB/s) sets the pace.

## Known

- `ds41_prefill_attn_parity` and `ds41_prefill_index_parity` fail their packed (`fp8`) cases against the CPU reference on both cards.
  Those cases agree with the scalar kernel (3.5e-4 relative RMS), and the fp16 cases pass. DeepSeek was only run with `--kv fp16`.
- `window_gemm_parity` and `dec_gdn_parity` fail on `gfx1100`: the FP8 rows' last digits depend on how many tokens run at once.
- `mistral5_sdsa_parity` fails 6 checks on both cards.
