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
**Software:** llama.cpp e6d624b and b12669 for the original Inkling benchmarks. The new Huihui
and long-context tests use **llama.cpp 1.1.0-dev, build 1, git commit
[`d4adfb47`](https://github.com/ggml-org/llama.cpp/commit/d4adfb478e8f217a971686ed37a8cedd7c9cc7dd)**.
All use `GGML_VULKAN=ON`, Vulkan/RADV. HIP disabled: ROCm 10.1 segfaults on `hipStreamCreate`
here, and Vulkan does not need it.

## Headline

One engine rebuild nearly doubled throughput at identical weights and flags (same session,
2026-11-25):

| llama.cpp | model | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| e6d624b | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | 537.87 | 27.40 |
| **b12669** | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | **810.33** | **52.17** |

**+50.7% prompt processing, +90.4% generation.** The 16.41 GiB IQ4_NL does not fit in 16 GB; the
driver spills and prefill collapses to 114.73 t/s.

## Huihui and the newer llama.cpp build

The Huihui Inkling 2 Mini abliterated IQ3_S file passed a static audit before loading: its
SHA-256 matched the Hugging Face LFS object, the GGUF contains 704 tensors with data ending
exactly at the file end, and its chat template contains no script or network calls. The audit
and model details are in [docs/INKLING.md](docs/INKLING.md#huihui-abliterated-variant-and-llamacpp-d4adfb47).
Refusal behavior and general model quality were not evaluated.

On the same b12669 build, Huihui and Caveling IQ3_S are within run-to-run noise. These are
`llama-bench` results with q4_0 KV, `-fa on`, `ub512`, 512 prompt / 128 generated tokens, one run:

| model | pp512 t/s | tg128 t/s | pp512 @ 32K t/s | tg128 @ 32K t/s |
|---|---:|---:|---:|---:|
| Huihui IQ3_S | 808.8 | 58.3 | 314.4 | 49.0 |
| Caveling IQ3_S | 814.6 | 56.6 | 319.6 | 47.9 |

The newer engine is the substantial result. Values are `pp512 / tg128` tok/s with q4_0 KV,
`-fa on`, `ub512`, model-only `llama-bench` without the vision projector, one run per depth:

| llama.cpp git version | 64K | 96K | 128K |
|---|---:|---:|---:|
| b12669 | 105.2 / 35.2 | not completed | not attempted |
| **d4adfb47** | **381.1 / 55.5** | **297.4 / 52.5** | **242.1 / 49.7** |

The b12669 96K attempt spilled about 8.6 GiB into GTT and had no row after 8+ minutes, so 128K
was not attempted on that build. d4adfb47 completed all three depths. The production Huihui
unit uses d4adfb47 at 96K. The 128K result is model-only and does not validate a 128K service
with vision.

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
| Inkling 2 Mini, model side | [docs/INKLING.md](docs/INKLING.md) | 96K serving budget, KV-cache quality, reasoning effort, vision, Huihui, 128K build comparison |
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
