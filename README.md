# RX 6800 XT llama.cpp Vulkan benchmarks

![llama.cpp](https://img.shields.io/badge/llama.cpp-b12669-blue)
![backend](https://img.shields.io/badge/backend-Vulkan%20%2FRADV-red)
![GPU](https://img.shields.io/badge/GPU-RX%206800%20XT%2016%20GB-orange)

**A 26.4B Mixture-of-Experts model writing 52 tokens a second at 96K context on a 2020 consumer
card, through Vulkan, next to a live desktop. No ROCm, no CUDA, no cloud.**

Measured llama.cpp benchmarks for Inkling 2 Mini (26.4B MoE, 3.4B active) on an AMD RX 6800 XT
16 GB (RDNA2, `gfx1030`), split into the model side and the engine side.

**Hardware:** Ryzen 5 5600X, 32 GB RAM, AMD Radeon RX 6800 XT 16 GB.
**Models:** Inkling 2 Mini UD-Q3_K_XL (12.68 GiB) and IQ4_NL (16.41 GiB), Unsloth Dynamic.
**Software:** llama.cpp b12669 and e6d624b, `GGML_VULKAN=ON`, Vulkan/RADV. HIP disabled:
ROCm 10.1 segfaults on `hipStreamCreate` here, and Vulkan does not need it.

## Headline

Same weights, same flags, two engine builds:

| llama.cpp | model | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| e6d624b | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | 537.87 | 27.40 |
| **b12669** | Inkling 2 Mini UD-Q3_K_XL, 12.68 GiB | **810.33** | **52.17** |

**+50.7% prompt processing, +90.4% generation from the rebuild alone.** The 16.41 GiB IQ4_NL
does not fit in 16 GB; the driver spills and prefill collapses to 114.73 t/s.

## Context and memory next to a live desktop

The card has 15.98 GiB; the compositor holds about 0.8 GiB. Measured with a 30,021-token prompt:

| context | KV, batch | peak VRAM | free at peak | prefill | decode |
|---|---:|---:|---:|---:|---:|
| 131,072 | `q8_0`, 512 | 15.95 | allocation failed | | |
| 65,536 | `q8_0`, 512 | 15.50 | 0.48 GiB | 254 | 36 |
| **98,304** | **`q4_0`, 256** | **14.49** | **1.49 GiB** | **252** | **36** |

The served configuration runs 96K of context with 1.5 GiB to spare for the desktop. It is as
fast as the old 64K unit, which peaked at 15.50 GiB and starved the compositor. That is the
real-world constraint on a 16 GB card: not whether the model fits, but whether it fits with a
session open.

## The two parts

| part | document | contents |
|---|---|---|
| Inkling 2 Mini, model side | [docs/INKLING.md](docs/INKLING.md) | 96K serving budget, KV-cache quality, reasoning effort, vision, second engine |
| llama.cpp, engine side | [docs/LLAMACPP.md](docs/LLAMACPP.md) | build comparison, per-op profile, quantization format costs, DSpark, HIP |
| raw data | [RESULTS.md](RESULTS.md) | `llama-bench` tables and the expert-offload study |
| operations | [docs/SETUP-NOTES.md](docs/SETUP-NOTES.md) | build/install layout, unit install, pitfalls |

The engine side answers why the card behaves the way it does: about 7,000 Vulkan dispatches
per token, a 12.5 ms fixed cost per graph, and expert offload losing on a resident file.

## Reproduce

```sh
# build llama.cpp with Vulkan into ~/.local/share/llama.cpp
bench/build-llama-vulkan.sh b12669 ~/.local/share/llama.cpp

# bench every GGUF with the same flags, keeping the full log
bench/bench.sh ~/models/inkling2/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

The build script fetches Vulkan headers into `/tmp` when the distro has none, clones
`--depth 1 --branch <tag>`, configures `-G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
-DLLAMA_CURL=OFF`, and installs. Installs strip RUNPATH, so binaries need
`LD_LIBRARY_PATH=<prefix>/lib`; both scripts set it.

## Scope

One machine, one model family, one GPU, no per-tensor overrides or thread tuning. These are
not claims about other cards; on RDNA3/RDNA4 the matrix cores change the picture substantially.

## License

[MIT](LICENSE)
