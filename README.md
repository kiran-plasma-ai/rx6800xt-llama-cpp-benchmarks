# RX 6800 XT llama.cpp Vulkan benchmarks

![llama.cpp](https://img.shields.io/badge/llama.cpp-b12669-blue)
![backend](https://img.shields.io/badge/backend-Vulkan%20%2FRADV-red)
![GPU](https://img.shields.io/badge/GPU-RX%206800%20XT%2016%20GB-orange)

**A 26.4B Mixture-of-Experts model writes 52 tokens a second at shallow depth and 30-36 with a
long context.**
**It serves 96K of context on a 2020 consumer card through Vulkan, next to a running compositor.
No ROCm, no CUDA, no cloud.**

On a 16 GB card the question is not whether the model fits, but whether it fits with a desktop
running. This repository measures both: llama.cpp throughput for Inkling 2 Mini (26.4B MoE, 3.4B
active) on an RX 6800 XT 16 GB (RDNA2, `gfx1030`), and the memory that 96K of context costs.

**Hardware:** Ryzen 5 5600X, 32 GB RAM, AMD Radeon RX 6800 XT 16 GB.
**Models:** Inkling 2 Mini UD-Q3_K_XL (12.68 GiB, 26.07B in the GGUF header) and IQ4_NL
(16.41 GiB), Unsloth Dynamic.
**Software:** llama.cpp b12669 and e6d624b, `GGML_VULKAN=ON`, Vulkan/RADV. HIP disabled:
ROCm 10.1 segfaults on `hipStreamCreate` here, and Vulkan does not need it.

## Headline

One engine rebuild nearly doubled throughput at identical weights and flags (same session,
2026-11-25):

| llama.cpp | model | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| e6d624b | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | 537.87 | 27.40 |
| **b12669** | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | **810.33** | **52.17** |

**+50.7% prompt processing, +90.4% generation.** The 16.41 GiB IQ4_NL does not fit in 16 GB; the
driver spills and prefill collapses to 114.73 t/s.

## Context and memory with the desktop running

96K of context fits with 1.49 GiB to spare on top of the compositor's 0.8 GiB. Measured with a
30,021-token prompt on 2026-11-28:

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
| Inkling 2 Mini, model side | [docs/INKLING.md](docs/INKLING.md) | 96K serving budget, KV-cache quality, reasoning effort, vision, second engine |
| llama.cpp, engine side | [docs/LLAMACPP.md](docs/LLAMACPP.md) | build comparison, per-op profile, quantization format costs, DSpark, HIP |
| raw data | [RESULTS.md](RESULTS.md) | `llama-bench` tables and the expert-offload study |
| operations | [docs/SETUP-NOTES.md](docs/SETUP-NOTES.md) | build/install layout, unit install, pitfalls |

The engine side explains the 12.5 ms fixed cost per graph, the 7,408 Vulkan dispatches behind
it, and why expert offload loses on a resident file.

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
thread tuning. On RDNA3/RDNA4 the matrix cores change these numbers substantially.

## License

[MIT](LICENSE)
