# RX 6800 XT llama.cpp Vulkan benchmarks

![llama.cpp](https://img.shields.io/badge/llama.cpp-d4adfb47%20%2F%20b12973-blue)
![backend](https://img.shields.io/badge/backend-Vulkan%20%2FRADV-red)
![GPU](https://img.shields.io/badge/GPU-RX%206800%20XT%2016%20GB-orange)

**A 26B-class Inkling model writes 55.5 tokens a second at 64K context, 52.5 at 96K, and 49.7 at
128K on the d4adfb47 build.**

**Qwen4-35B-A3B generates 73.5 tokens a second on a 129,001-token prompt, with 964 t/s
prefill and 0.080 Wh per 1k prompt tokens gross.**

**The Huihui unit serves 96K of context on a 2020 consumer card through Vulkan, next to a running
compositor. No ROCm, no CUDA, no cloud.**

On a 16 GB card the question is not whether the model fits, but whether it fits with a desktop
running. This repository measures llama.cpp throughput, memory and GPU energy for Inkling 2 Mini,
its Huihui abliterated variant, and Qwen4-35B-A3B on an RX 6800 XT 16 GB (RDNA2, `gfx1030`).

**Hardware:** Ryzen 5 5600X, 31 GiB RAM, AMD Radeon RX 6800 XT 16 GB.

**Models:** Huihui-Inkling-2-Mini-abliterated GSQ-RCO IQ3_S (10.64 GiB), Inkling 2 Mini
UD-Q3_K_XL (12.68 GiB), and IQ4_NL (16.41 GiB). Qwen4-35B-A3B UD-IQ2_S (14.02 GB plus an
11.52 GB PLE/engram shard).

**Software:** llama.cpp d4adfb47 for the Huihui long-context unit, b12973 for Qwen4-35B-A3B,
b12669 for the original Inkling unit, and e6d624b as the older baseline. `GGML_VULKAN=ON`,
Vulkan/RADV. HIP is disabled: ROCm 10.1 segfaults on `hipStreamCreate` here, and Vulkan does
not need it.

## Headline

The current build is dramatically faster at long context on the Huihui file. Values are
`pp512` / `tg128` tok/s from model-only `llama-bench`, q4_0 KV, `-fa on`, `ub512`, one run per
depth, with no vision projector:

| llama.cpp | model | context | pp512 | tg128 |
|---|---|---:|---:|---:|
| b12669 | Huihui IQ3_S | 64K | 105.2 | 35.2 |
| **d4adfb47** | **Huihui IQ3_S** | **64K** | **381.1** | **55.5** |
| **d4adfb47** | **Huihui IQ3_S** | **96K** | **297.4** | **52.5** |
| **d4adfb47** | **Huihui IQ3_S** | **128K** | **242.1** | **49.7** |

b12669 did not complete the 96K run: it spilled about 8.6 GiB into GTT and never produced a
row. The 128K row was not attempted on b12669 after that failure. The d4adfb47 result is an
engine gain, not a DSpark result; no drafter was used.

The older e6d624b-to-b12669 rebuild that nearly doubled shallow throughput is kept in
[RESULTS.md](RESULTS.md) as a historical baseline.

## Qwen4-35B-A3B, 128K text service

Qwen4 has a different shape: 35B total, 3B active, and a separate 20B ngram table that stays
on CPU/disk. It runs on the same card at 128K with IQ2_S and q4 KV, leaving about 0.6 GiB free
at peak. This unit is **text only**: no vision projector and no MTP head.

`llama-bench` cannot load the separate PLE shard in b12973 (`--ple` is not registered for
`LLAMA_EXAMPLE_BENCH`), so these are `llama-server` `/completion` measurements, not a
`llama-bench` row.

| workload | prefill | generation | GPU energy |
|---|---:|---:|---:|
| 481 input / 128 output, median of 3 | 1,588 t/s | 98.4 t/s | 0.648 Wh/1k generated (0.540 net) |
| 4,091 input / 1 output, one warmed run | 1,938 t/s | — | 0.041 Wh/1k prompt (0.037 net) |
| 63,501 input / 1 output, one cold run | 1,183 t/s | — | 0.066 Wh/1k prompt (0.059 net) |
| **129,001 input / 128 output, one cold run** | **964 t/s** | **73.5 t/s** | **0.080 Wh/1k prompt (0.071 net)** |

Peak VRAM was 15.34 GiB at 129K; the short run peaked at 14.9 GiB. No run used prefix cache.
Energy is whole-request GPU PPT from `power1_average`, sampled every 100 ms; the gross figure
includes the prompt and the 31.1 W idle floor, and net subtracts the idle floor.

Real 128K llamaperf report: https://llamaperf.com/report/f5b9da82-b292-4503-87f7-534b93a77c73

The Qwen 63,501-token prompt at 1,183 t/s and the Huihui 128K `pp512` row at 242.1 t/s are not
the same measurement. The older llm-visuals mixed-traffic aggregate of 2.31 Wh/1k generated is
also not a matched comparison; the Qwen rows use fixed prompts and no prefix cache.

[Full Qwen4 measurements and caveats](RESULTS.md#qwen4-35b-a3b-and-the-llamaperf-measurement-method-2026-12-04).

## Context and memory with the desktop running

This section describes the original Inkling unit on b12669. 96K of context fits with 1.49 GiB
to spare on top of the compositor's 0.8 GiB. Measured with a 30,021-token prompt on 2026-11-28:

| context | KV, batch | peak VRAM | free at peak | prefill | decode |
|---|---:|---:|---:|---:|---:|
| 131,072 | `q8_0`, 512 | 15.95 | 0.03 GiB | 73-85 at 45k | |
| 65,536 | `q8_0`, 512 | 15.50 | 0.48 GiB | 254 | 36 |
| **98,304** | **`q4_0`, 256** | **14.49** | **1.49 GiB** | **252** | **36** |

The served configuration sizes the KV cache for the full 96K at load, so its 14.49 GiB covers
the whole context. That leaves three times the margin of the old 64K unit, which peaked at
15.50 GiB and starved the compositor.

The 131072 row loads with a pinned-memory warning and was exercised with a 45.4k-token prompt,
not the 30k used for the others. A browser or video call will eat most of the 1.49 GiB. The
viability measured here is a compositor, not a working desktop, and the deepest request tested
on this unit is 30k tokens.

## The two parts

Each part has its own document:

| part | document | contents |
|---|---|---|
| Inkling 2 Mini, model side | [docs/INKLING.md](docs/INKLING.md) | serving budget, cache quality, reasoning effort, Huihui variant, long-context build shift |
| llama.cpp, engine side | [docs/LLAMACPP.md](docs/LLAMACPP.md) | build comparison, per-op profile, quantization format costs, DSpark, HIP |
| raw data | [RESULTS.md](RESULTS.md) | `llama-bench` tables, Qwen4 server measurements, energy and the expert-offload study |
| operations | [docs/SETUP-NOTES.md](docs/SETUP-NOTES.md) | build/install layout, unit install, pitfalls |

The engine side explains the fixed per-graph cost and why expert offload loses on a resident
file.

## Reproduce

Rebuild and bench with the same scripts. They set the runtime path that installs strip.

```sh
# Inkling/Huihui: build and run llama-bench
bench/build-llama-vulkan.sh b12669 ~/.local/share/llama.cpp
bench/bench.sh ~/models/inkling2/Inkling-2-Mini-UD-Q3_K_XL.gguf

# Qwen4: build b12973 and serve the IQ2_S model plus PLE shard
bench/build-llama-vulkan.sh b12973 ~/.local/share/llama.cpp-qwen4
LD_LIBRARY_PATH=~/.local/share/llama.cpp-qwen4/lib \
  ~/.local/share/llama.cpp-qwen4/bin/llama-server \
  -m ~/models/qwen4/iq2_s/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --ple ~/models/qwen4/iq2_s/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf \
  -ngl 999 -fit off -ot 'per_layer_token_embd=CPU' \
  -c 131072 -ctk q4_0 -ctv q4_0 -np 1 -ub 512 --jinja -fa on \
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 8882
```

Qwen4 must be measured through the server because llama-bench cannot load the PLE shard.
For energy, sample `power1_average` every 100 ms while the three fixed requests run; the
exact request and reduction are in [RESULTS.md](RESULTS.md).

The build script fetches Vulkan headers into `/tmp` when the distro has none, clones
`--depth 1 --branch <tag>`, configures `-G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
-DLLAMA_CURL=OFF`, and installs under an explicit prefix. RUNPATH is stripped, so binaries need
`LD_LIBRARY_PATH=<prefix>/lib`.

## Scope

This is one machine, two model families, one GPU; the served units use no per-tensor overrides
or thread tuning. On RDNA3/RDNA4 the matrix cores change these numbers substantially. The long
context tables are one run per depth and have no variance estimate.

## License

[MIT](LICENSE)
