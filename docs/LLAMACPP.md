# llama.cpp on Vulkan, gfx1030

Engine-level measurements on the RX 6800 XT: which build to run, where decode time goes, what
the quantization format costs, whether speculative decoding pays, and how HIP compares. Model
serving configuration is in [INKLING.md](INKLING.md); raw tables are in [../RESULTS.md](../RESULTS.md).

## Builds

Same weights (`Inkling-2-Mini-UD-Q3_K_XL.gguf`) and flags. Sessions differ because the server and
the bench cannot hold the card at the same time:

| llama.cpp | measured | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| e6d624b | 2026-11-25 | 537.87 | 27.40 |
| **b12669** (served) | 2026-11-28 | 815.96 | 54.70 |
| v1.1.0 (`1715275`) | 2026-11-28 | 841.52 | 58.85 |
| master (`115deee`) | 2026-11-28 | 27.62 | 10.23 |

Within the 2026-11-28 session, v1.1.0 is +3% prompt and +8% generation over b12669. The larger
step from e6d624b to b12669 is the 2026-11-25 pair: +50.7% prompt and +90.4% generation. That
run went 537.87 to 810.33 tok/s prompt and 27.40 to 52.17 generation, so read cross-session
ratios as approximate.

v1.1.0 loses at depth: at 96K with a 30k-token prompt it prefills at 203 tok/s and decodes at
27, against 252 and 36 for b12669, and it peaks 1.3 GiB higher. The unit exists for long
context, so it stays on b12669.

Master is a 30x regression for this model and is not a backend problem: `hy_v3` on the same two
builds is identical (1577/118 against 1583/118). The fault is in the `inkling2_loop` graph,
most likely the `mix()` change that puts the routing scores in `src0` and leaves quantized
expert weights in `src1`.

Reproduce with [`bench/build-llama-vulkan.sh`](../bench/build-llama-vulkan.sh) and
[`bench/bench.sh`](../bench/bench.sh). Install with an explicit prefix and swap directories;
the build strips RUNPATH, so every run needs `LD_LIBRARY_PATH=<prefix>/lib`.

## Where the decode time goes

Fitting `llama-bench -p N -n 0` gives the per-graph cost of this backend:

| model | fixed per graph | per token |
|---|---:|---:|
| Inkling 2 Mini | 12.5 ms | 4.8 ms |
| 1.8B dense | 4.0 ms | 0.29 ms |

A single-token decode is 17.3 ms, about 72% of it fixed. A batch-of-4 forward pass costs 31.1 ms
(7.8 ms per token), batch-of-8 50.8 ms (6.35). This model explains three results. Batching
amortizes well, speculative drafting cannot pay on this card, and a small model costs far less
per graph.

`GGML_VK_PERF_LOGGER=1` counted 7,408 Vulkan dispatches in one decode graph. Instrumented, that
graph takes 31.7 ms against 17.3 uninstrumented, because each timestamp query serialises. The
profiled run itself decoded at 26 tok/s. Use the counts and shares, not the sums.

Dividing the real 17.3 ms by 7,408 gives about 2.3 us per dispatch. Most are 1.5-4 us elementwise
ops, and they dominate:

| op | count | total |
|---|---:|---:|
| ADD | 487 | 1.25 ms |
| MUL | 744 | 1.90 ms |
| SCALE | 629 | 1.81 ms |
| CONCAT | 548 | 1.49 ms |
| CONT | 480 | 1.23 ms |
| CPY | 289 | 1.17 ms |
| TANH | 289 | 0.63 ms |
| REPEAT | 208 | 0.60 ms |

The GEMVs are the minority: expert `MUL_MAT_ID` about 5.5 ms, dense `MUL_MAT_VEC` about 5.3 ms,
`FLASH_ATTN_EXT` only 0.29 ms.

The fixed cost is GPU-side, not CPU launch. Disabling the async path changes nothing (54.73
against 54.18 tok/s), so a CUDA-graph style replay would not help. Only fewer fused ops per token
would, and that is upstream graph work. Of the backend's own switches, none helps: fusion off
53.08, descriptor reuse off 54.58, graph optimisation off 48.34.

## The quantization format matters per FLOP

The `UD-Q3_K_XL` file mixes formats, including nvfp4 expert tensors. On gfx1030, which has no
FP4 hardware, nvfp4 is the slowest expert format in the same run:

| expert op type | GFLOPS/s |
|---|---:|
| nvfp4 | 980-1041 |
| iq3_xxs | 1665 |
| q3_K | 1691 |
| iq2_s | 1732 |

A file with more nvfp4 blocks will decode slower here than its bits-per-weight suggests. Prefer
K-quant and IQ expert blocks when choosing a GGUF for this card.

## Speculative decoding (DSpark), measured

b12669 exposes `--spec-type draft-dspark`; the drafter that loads is the llama.cpp-shaped
`dspark-333M.gguf` on a v1.1.0 build. Through the server, 8K f16 KV, a 541-token prompt, 48
tokens out:

| setup | decode t/s | vs baseline | acceptance |
|---|---:|---:|---:|
| no drafter | **56.1** | | |
| drafter, `n-max 3` | 31.0 | -45% | 0.458 |
| drafter, `n-max 2` | 38.4 | -32% | 0.675 |
| drafter, `n-max 1` | 34.7 | -38% | 0.679 |

Drafting is a net loss at every window. A draft step is a full graph (about 14 ms) and the
verified batch only saves the per-token term. `--spec-draft-ngl` defaults to 0, so without an
explicit flag the drafter runs on the CPU; that changes throughput by about 3% here, which
confirms the drafter math is not the bottleneck.

## HIP versus Vulkan

A community ROCm 7.14 container image (llama.cpp base from late 2026, about 72 commits behind
b12669) runs on this card through the container's own runtime. It cannot load `inkling2_loop`,
so the Inkling comparison is impossible with it. On a 27B ternary model at 32K it prefilled at
355 tok/s on a 541-token prompt. The Vulkan fork reached 500 on pp512, and decode was 40 against
44.8.

The two runs used different prompt sizes, so read that as a direction, not a ratio. The patch
set targets RDNA3/RDNA4 matrix cores, which this card does not have, so Vulkan remains the
backend here.
