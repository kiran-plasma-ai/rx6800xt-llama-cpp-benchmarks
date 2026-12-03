# llama.cpp on Vulkan, gfx1030

Engine-side measurements: which build to run, where decode time goes, what quantization costs,
whether speculative decoding pays, and how HIP compares. Model serving is in
[INKLING.md](INKLING.md); raw tables are in [../RESULTS.md](../RESULTS.md).

## Builds

The original Inkling unit is on b12669. The Huihui production unit uses d4adfb47, which is much
faster at long context on that file: at 64K it reaches 381.1 / 55.5 tok/s against 105.2 / 35.2
for b12669, and it completes 96K and 128K where b12669 spills. Those depth numbers are in
[INKLING.md](INKLING.md).

The shallow table below compares the older Inkling file across b12669, e6d624b, v1.1.0 and the
old master snapshot. It is not the current Huihui result. Sessions differ because the server and
the bench cannot hold the card at once:

| llama.cpp | measured | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| e6d624b | 2026-11-25 | 537.87 | 27.40 |
| **b12669** (original Inkling) | 2026-11-28 | 815.96 | 54.70 |
| v1.1.0 (`1715275`) | 2026-11-28 | 841.52 | 58.85 |
| master (`115deee`) | 2026-11-28 | 27.62 | 10.23 |

Within the 2026-11-28 session, v1.1.0 is +3% prompt and +8% generation over b12669. The
e6d624b pair is from 2026-11-25: +50.7% prompt and +90.4% generation to b12669, from 537.87 to
810.33 and 27.40 to 52.17. Read cross-session ratios as approximate.

v1.1.0 loses at depth: at 96K with a 30k-token prompt it prefills at 203 tok/s and decodes at
27, against 252 and 36 for b12669, and it peaks 1.3 GiB higher. The original unit stays on
b12669; the Huihui unit uses d4adfb47.

The old master snapshot at `115deee` was a 30x regression for this model; it is not a backend
problem (`hy_v3` on the same builds is identical: 1577/118 against 1583/118). That regression
does not describe d4adfb47, which is the build now used for the Huihui long-context result.

Reproduce with [`bench/build-llama-vulkan.sh`](../bench/build-llama-vulkan.sh) and
[`bench/bench.sh`](../bench/bench.sh). Install under an explicit prefix and swap directories;
RUNPATH is stripped, so every run needs `LD_LIBRARY_PATH=<prefix>/lib`.

## Where the decode time goes

Decode is 72% fixed cost, which bounds what batching and drafting can buy. Fitting
`llama-bench -p N -n 0` gives the per-graph cost of this backend:

| model | fixed per graph | per token |
|---|---:|---:|
| Inkling 2 Mini | 12.5 ms | 4.8 ms |
| 1.8B dense | 4.0 ms | 0.29 ms |

A single-token decode is 17.3 ms. A batch-of-4 forward pass costs 31.1 ms (7.8 ms per token),
batch-of-8 50.8 ms (6.35). This model explains three results. Batching amortizes well,
speculative drafting cannot pay on this card, and a small model costs far less per graph.

`GGML_VK_PERF_LOGGER=1` counted 7,408 Vulkan dispatches in one decode graph. Instrumented, that
graph takes 31.7 ms against 17.3 uninstrumented, because each timestamp query serialises; the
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
against 54.18 tok/s), so a CUDA-graph style replay would not help. Only fewer fused ops per
token would, and that is upstream graph work. Of the backend's own switches, none helps: fusion
off 53.08, descriptor reuse off 54.58, graph optimisation off 48.34.

## The quantization format matters per FLOP

On this card the format matters as much as the size: nvfp4 expert tensors run 1.6x slower per
FLOP than iq3_xxs in the same file. The `UD-Q3_K_XL` file mixes formats, and gfx1030 has no FP4
hardware:

| expert op type | GFLOPS/s |
|---|---:|
| nvfp4 | 980-1041 |
| iq3_xxs | 1665 |
| q3_K | 1691 |
| iq2_s | 1732 |

A file with more nvfp4 blocks will decode slower here than its bits-per-weight suggests. Prefer
K-quant and IQ expert blocks when choosing a GGUF for this card.

## Speculative decoding (DSpark), measured

Drafting loses at every window: the draft step costs more than the verified batch saves.
b12669 exposes `--spec-type draft-dspark`, and the drafter that loads is the llama.cpp-shaped
`dspark-333M.gguf` on a v1.1.0 build. Through the server, 8K f16 KV, a 541-token prompt, 48
tokens out:

| setup | decode t/s | vs baseline | acceptance |
|---|---:|---:|---:|
| no drafter | **56.1** | | |
| drafter, `n-max 3` | 31.0 | -45% | 0.458 |
| drafter, `n-max 2` | 38.4 | -32% | 0.675 |
| drafter, `n-max 1` | 34.7 | -38% | 0.679 |

A draft step is a full graph (about 14 ms) while the verified batch only saves the per-token
term. `--spec-draft-ngl` defaults to 0, so without an explicit flag the drafter runs on the CPU;
that changes throughput by about 3% here, which confirms the drafter math is not the bottleneck.

## HIP versus Vulkan

HIP cannot load this model, and the patch set targets hardware this card lacks. A community
ROCm 7.14 container image (llama.cpp base from late 2026, about 72 commits behind b12669) runs
on this card through the container's own runtime, but it cannot load `inkling2_loop`. On a 27B
ternary model at 32K it prefilled at 355 tok/s on a 541-token prompt. The Vulkan fork reached
500 on pp512, and decode was 40 against 44.8.

The two runs used different prompt sizes, so read that as a direction, not a ratio. The patch
set targets RDNA3/RDNA4 matrix cores, which this card does not have, so Vulkan remains the
backend here.
