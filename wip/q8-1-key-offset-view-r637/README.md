# wip/q8-1-key-offset-view-r637: the Q8_1 cache keys a view with an offset on itself (follow-up to #218)

*Written by Claude (an AI model).*

Two `git am` files, made and tested on **`v20-9c6a37dab-r637`** (applied tree `ffbbd6f1`). They also apply
unchanged on r638 (trees `75ec1715dc`, `3ca71b8305`; not built there).

| file | sha256 | tree after `git am` on r637 |
|---|---|---|
| `0001-q8_1-cache-stop-the-key-walk-before-a-view-that-has-.patch` (the fix, +6/-6) | `92dd600319d4c5f85dde834a780b8608f060bcf04c00cf77830f23cf25c4369d` | `05f1271c1a` |
| `0002-tests-MUL_MAT-of-two-views-that-differ-only-in-their.patch` (the test, +53) | `cf85314ceda602c0dc6c88bfe2c13011f9bf13716d82b07c3047e5ded8f25cd0` | `04f324bc42` |

## The defect

#218 found that the cache was keyed on the root tensor while the rows were quantized from the view's pointer, and added a pointer
check to the walk (`GREEDY-PURITY.md` §55). The check compares `src1->data` with the key the walk already stands on. That is `src1`
itself on the first turn, so the first step is always taken:

| `src1` | the walk before | the walk now |
|---|---|---|
| a tensor | itself | itself |
| a view without an offset | the root | the root |
| a view with an offset | **its parent** | itself |
| a view without an offset of a view with one | the offset view's parent | the offset view |

Two offset views of one parent with the same `q8_1_rows_canon` layout then share an entry. The second `MUL_MAT` finds the entry
filled and computes with the rows of the first.

## The fix

`src1_key->view_src->data` instead of `src1_key->data` in the loop condition: `mmvq.cu` (4), `unary.cu` (2). No new switch:
`GGML_CUDA_Q8_1_CACHE_EXACT` is about the row layout and does not avoid this.

`GREEDY-PURITY.md` §55 states the rule with the old expression. Proposed text:
`while (key->view_src && src->data == key->view_src->data) key = key->view_src;`

## Checks (1 x R9700, gfx1201, Linux, ROCm 10.2.0, `GGML_HIP_NO_VMM=OFF`)

| | stock r637 | with the fix |
|---|---|---|
| `test-backend-ops -o MUL_MAT_OFFSET_VIEWS` (new, 24 cases) | 0/24 pass | 24/24 pass |
| `test-backend-ops -o MUL_MAT` | not run | 3785/3785 |

Greedy text (temperature 0, 3 prompts, 200 tokens, `ROCBLAS_USE_HIPBLASLT=0`), stock r637 against r637 with this and the `wip/fused-op-probes-r637` commits
applied together: identical on Qwen3.8-27B UD-Q4_K_XL, Qwen3.6-35B-A3B UD-Q4_K_M and Gemma 4 12B UD-Q4_K_XL.

## Not tested

- A model that shows the defect: I do not know one. The graphs I looked at give a `MUL_MAT` either a whole tensor or a view without
  an offset.
- Speed: the change is one pointer comparison on the host. A model with offset views as `src1` would quantize once per view, which it
  has to.
- Several GPUs, Windows, RDNA3 / RDNA3.5.
