# RX 6800 XT llama.cpp Vulkan benchmarks

![llama.cpp](https://img.shields.io/badge/llama.cpp-d4adfb47-blue)
![backend](https://img.shields.io/badge/backend-Vulkan%20%2FRADV-red)
![GPU](https://img.shields.io/badge/GPU-RX%206800%20XT%2016%20GB-orange)

**A 26B-class Inkling model writes 55.5 tokens a second at 64K context, 52.5 at 96K, and 49.7 at
128K on the d4adfb47 build.**
**The production Huihui unit serves 96K of context on a 2020 consumer card through Vulkan, next to
a running compositor. No ROCm, no CUDA, no cloud.**

On a 16 GB card the question is not whether the model fits, but whether it fits with a desktop
running. This repository measures llama.cpp throughput and memory for Inkling 2 Mini and its
Huihui abliterated variant on an RX 6800 XT 16 GB (RDNA2, `gfx1030`).

**Hardware:** Ryzen 5 5600X, 32 GB RAM, AMD Radeon RX 6800 XT 16 GB.

**Models:** Huihui-Inkling-2-Mini-abliterated GSQ-RCO IQ3_S (10.64 GiB), Inkling 2 Mini
UD-Q3_K_XL (12.68 GiB), and IQ4_NL (16.41 GiB).
**Software:** llama.cpp d4adfb47 for the Huihui production unit, b12669 for the original Inkling
unit, and e6d624b as the older baseline. `GGML_VULKAN=ON`, Vulkan/RADV. HIP is disabled: ROCm
10.1 segfaults on `hipStreamCreate` here, and Vulkan does not need it.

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

## Live Huihui session

![llm-visuals view of the Huihui unit after 242 requests](docs/images/llm-visuals-huihui-rx6800xt-2026-12-03-20-21-23.png)

The `llm-visuals` view of the Huihui unit on 2026-12-03 is live-session telemetry, not a
controlled benchmark. It covers 242 requests, 103,397 generated tokens, and 701,507 prefilled
tokens. GPU energy is 396.4 Wh, and VRAM use is 14.0 of 16 GB.
Mean decode falls from 59.6 t/s at 8K to 48.9 t/s at 96-101K.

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
| raw data | [RESULTS.md](RESULTS.md) | `llama-bench` tables and the expert-offload study |
| operations | [docs/SETUP-NOTES.md](docs/SETUP-NOTES.md) | build/install layout, unit install, pitfalls |

The engine side explains the fixed per-graph cost and why expert offload loses on a resident
file.

## Reproduce

Rebuild and bench with two scripts; both set the runtime path that installs strip.

```sh
# build llama.cpp with Vulkan into ~/.local/share/llama.cpp
bench/build-llama-vulkan.sh b12669 ~/.local/share/llama.cpp

# bench every GGUF with the same flags, keeping the full log
bench/bench.sh ~/models/inkling2/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

The build script fetches Vulkan headers into `/tmp` when the distro has none, clones
`--depth 1 --branch <tag>`, configures `-G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
-DLLAMA_CURL=OFF`, and installs under an explicit prefix. RUNPATH is stripped, so binaries need
`LD_LIBRARY_PATH=<prefix>/lib`.

## Scope

This is one machine, one model family, one GPU; the served unit uses no per-tensor overrides or
thread tuning. On RDNA3/RDNA4 the matrix cores change these numbers substantially. The long
context table is one run per depth and has no variance estimate.

## License

[MIT](LICENSE)
