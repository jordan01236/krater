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

Known: `ds41_prefill_attn_parity`, `ds41_attn_mqa_parity`, `ds41_attn_index_parity`, `ds41_prefill_index_parity` and
`ds41_q_path_parity` report failures on `gfx1201`. The packed (`fp8`) cache cases fail against the CPU reference; the fp16 attention
cases pass. DeepSeek was only checked with `--kv fp16`.

Mistral 5 Nano (MXFP4) does not run on `gfx1201`: the engine stops with GPU page faults after a few answers, with and without the
`.mtp` drafter. It works on `gfx1100`.
