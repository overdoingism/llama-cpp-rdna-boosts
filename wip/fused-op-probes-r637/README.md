# wip/fused-op-probes-r637: Gemma 4 with KV-shared layers keeps the packed kq mask; a fused-op probe graph is at most one ubatch

*Written by Claude (an AI model).*

Two independent `git am` files, made and tested on **`v20-9c6a37dab-r637`** (applied tree `ffbbd6f1`). Both touch only
`llama_context::resolve_fused_ops()` in `src/llama-context.cpp`. They also apply unchanged on r638 (trees `b35ad95764`, `8fb83755f0`; not built there).

| file | sha256 | tree after `git am` on r637 |
|---|---|---|
| `0001-context-no-derived-kq-mask-for-Gemma-4-with-KV-share.patch` | `45143e6c1be6d398300fb845d08d4c1f49f1782ecfcf860c8c7e5effd5ccfd4f` | `68324dca85` |
| `0002-context-a-fused-op-probe-graph-is-at-most-one-ubatch.patch` | `783d2efc3f451ebba4b725acd24b66b638f7113ddd692562599c430b46c0bb46` | `3312a538a5` |

## 0001: no derived kq mask for Gemma 4 with KV-shared layers

- **Defect.** `TODO.md` #498: `llm_graph_input_gemma4_prune::set_input` (upstream #32342) packs the rows of the kq mask that belong
  to the outputs, and reads the full mask on the host for that. The derived mask leaves the packed mask without a consumer in the
  graph, the allocator skips it, and `GGML_ASSERT(full->buffer && ...)` fails.
- **When it happens.** `llama_kv_cache::kq_mask_derivable()` takes ubatches of more than 8 tokens, and `copy_mask` returns early when
  the ubatch has no output. So it needs an output in a ubatch of more than 8 tokens. `llama-server` puts the last tokens of a prompt
  into a ubatch of their own for its context checkpoints, which hides the defect at the default settings; `llama-bench`,
  `--ctx-checkpoints 0` and the test reach it.
- **Fix.** Option (c) of the row: the derived mask is off for this shape. The predicate is
  `arch == LLM_ARCH_GEMMA4 && 0 < n_layer_kv_from_start < n_layer`, the condition under which the graph prunes. The context logs
  `derived kq mask disabled (Gemma 4 reads the packed mask on the host to prune KV-shared layers)`.
- **Not changed.** Gemma 4 sizes without KV-shared layers (the 12B, for example) and every other architecture keep the derived mask.
- **No new switch.** `LLAMA_KQ_MASK_DERIVED=0` already gives the same graph for every model.
- **Cost.** The packed mask is back in the compute buffer for these models. Gemma 4 E2B, `-c 8192 -ub 512`, one slot: device
  58.96 -> 68.81 MiB, host 32.59 -> 41.55 MiB. With several slots and separate KV streams the derived mask was already off.

## 0002: a probe graph is at most one ubatch

- **Defect.** A probe asks for `n_tokens_per_seq * n_seqs` tokens; the derived mask's asks for 64 per sequence. With experts in a
  buffer that is not host memory, `llama_moe_cache::build_lookup()` throws for a graph of more than 32 tokens, during the probe.
- **Fix.** `min(n_tokens_per_seq, n_ubatch / n_seqs)`, at least 1.
- **Reach.** Only upstream's MoE cache with a small `n_ubatch`, which the delivery's command line does not enable (C API and
  `test-llama-archs` only).

## Checks (1 x R9700, gfx1201, Linux, ROCm 10.2.0, `GGML_HIP_NO_VMM=OFF`)

| | stock r637 | with both commits |
|---|---|---|
| Gemma 4 E2B UD-Q4_K_XL, `llama-bench -p 64,512 -n 0` | aborts at `gemma4.cpp:654` | runs |
| the same, `llama-cli --ctx-checkpoints 0`, about 150 tokens | aborts at `gemma4.cpp:654` | answers |
| the same, `llama-server` at its defaults, 3 greedy answers | answers; same text as with `LLAMA_KQ_MASK_DERIVED=0` | the same text |
| `test-llama-archs -a gemma4` | aborts at the first row | 6 rows, all OK |
| `test-llama-archs -a '^deepseek2$'` | stops at "MoE cache, non-host" | 7 rows, all OK |
| `test-llama-archs`, 192 architectures, one process each | not run | all pass, 0 FAIL |

The programs are built from the patched tree and run with either build's libraries. Each process needs its own `TMPDIR` when several
run at once: the test writes `test-llama-archs-<n>.gguf` under fixed names.

Greedy text (temperature 0, 3 prompts, 200 tokens, `ROCBLAS_USE_HIPBLASLT=0`), stock r637 against r637 with this and the `wip/q8-1-key-offset-view-r637` fix
applied together: identical on Qwen3.8-27B UD-Q4_K_XL, Qwen3.6-35B-A3B UD-Q4_K_M and Gemma 4 12B UD-Q4_K_XL.

## Not tested

- Gemma 4 E4B (only the E2B was run).
- Several GPUs, `-sm tensor`, Windows, RDNA3 / RDNA3.5.
- Whether the smaller probe changes a verdict: the probe checks that the node exists and where it is placed, not its size. No fused
  op changed its state in the runs above.
