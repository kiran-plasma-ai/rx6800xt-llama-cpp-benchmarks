# RX 6800 XT llama.cpp Vulkan benchmarks

![llama.cpp](https://img.shields.io/badge/llama.cpp-b12669-blue)
![backend](https://img.shields.io/badge/backend-Vulkan%20%2F%20RADV-red)
![GPU](https://img.shields.io/badge/GPU-RX%206800%20XT%2016%20GB-orange)

**A 26.4B Mixture-of-Experts model writing 52 tokens a second on a 2020 consumer card,
through Vulkan. No ROCm, no CUDA, no cloud.**

Measured llama.cpp Vulkan benchmarks for Inkling 2 Mini (26.4B MoE, 3.4B active) on an AMD
RX 6800 XT 16 GB (RDNA2, `gfx1030`): what the engine build is worth, which quantization fits,
and why the usual "offload experts to CPU" recipe loses on this card. Raw `llama-bench` logs
included.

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

**+50.7% prompt processing, +90.4% generation from the rebuild alone.** One engine upgrade
nearly doubled what the silicon does.

The 16.41 GiB IQ4_NL does not fit in 16 GB; the driver spills to system RAM and prefill
collapses to 114.73 t/s. On a 16 GB card the 12.68 GiB file is the one that stays resident.
Full tables, method and caveats: [RESULTS.md](RESULTS.md).

## The expert-offload recipe, measured

A published recipe for 12–16 GB cards keeps the looped expert blocks on the GPU and pushes
only the prelude experts to the CPU (`-ot "blk\.([0-5])\.ffn_.*_exps.*=CPU"`). Measured here:

- On the file that **doesn't fit** (IQ4_NL): +13% generation, −13% prefill versus letting the
  driver spill. Marginal.
- On the file that **already fits** (Q3_K_XL): a straight loss, prefill −26%, generation
  −35%. Do not CPU-offload experts on a 16 GB card with a resident 12.68 GiB model.
- The recipe's headline number (46 t/s with a 16.6 GB file) does not reproduce on RDNA2.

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

## Serve it

[`systemd/llama-server-inkling.service`](systemd/llama-server-inkling.service) is a systemd
user unit: OpenAI-compatible endpoint on port 8882, `-ngl 99`, `-c 98304` with `q4_0` KV cache
and a 256 micro-batch, `--jinja`, and the vision projector. It binds `127.0.0.1` because
llama-server has no authentication.

The memory budget is the constraint, not the model. Weights take 12.39 GiB of the card's
15.98 GiB, and the desktop compositor holds about 0.8 GiB before any application asks for VRAM.
Measured with a 30,021-token prompt:

| context, KV, batch | steady | peak during prefill | free at peak | prefill | decode |
|---|---:|---:|---:|---:|---:|
| 64K, `q8_0`, ub 512 | 15.23 | 15.50 | 0.48 GiB | 254 tok/s | 36 tok/s |
| **96K, `q4_0`, ub 256** | **14.48** | **14.49** | **1.49 GiB** | **252 tok/s** | **36 tok/s** |
| 96K, `q4_0`, ub 512 | 14.85 | 15.94 | 0.04 GiB | 195 tok/s | 45 tok/s |
| 96K, `q4_0`, ub 128 | 15.74 | 15.75 | 0.23 GiB | 300 tok/s | 40 tok/s |

So 96K with `q4_0` KV and a 256 micro-batch is 50% more context than before while leaving
three times the headroom, at the same prefill and decode speed. The micro-batch matters more than
the KV type: it is what keeps the prefill spike down. `-fit on -fitt 2048` was tried and rejected,
because it keeps the margin by pushing expert layers to the CPU and drops prefill to 75 tok/s and
decode to 4 tok/s.

At the old `-c 131072` with `q8_0` KV the same model used 15.95 GiB, logged
`Failed to allocate pinned memory` at load, and read a 45.4k-token prompt at 73-85 tok/s. Decode
is flat across depth (53.3 shallow, 28.8 at 8k, 29.9 at 60k), so context costs prefill, not
generation.

The cheaper cache did not cost measurable quality. One document with ten planted registration
codes, twelve invoice amounts, a rare word repeated seven times and one verbatim sentence was
tested at two sizes, `q4_0` against `q8_0`, temperature 0 with a fixed seed:

| test | 24k-token document | 53k-token document |
|---|---|---|
| ten codes, recorded in order | 10/10 both | 10/10 both |
| sum of twelve invoice amounts | exact both | not asked |
| verbatim quote of the sentence | exact both | not asked |
| count of the rare word (truth 7) | 6 with `q4_0`, 5 with `q8_0` | not asked |

The only failure is the counting task, and the more precise cache did worse on it, so that is a
model limitation rather than a cache effect. The comparison covers retrieval, exactness and
numeric aggregation, not prose style.

[`systemd/rustingstrata-inkling.service`](systemd/rustingstrata-inkling.service) is the same model
on the [RustingStrata](https://github.com/RustingStudio/RustingStrata) engine, port 8899, also at
64K. The two units carry `Conflicts=` on each other because one card cannot hold both, so
switching is `systemctl --user start` on the other.

On the same 62,438-token prompt it reads at 234 tok/s
(267 s) against this unit's 145 tok/s (431 s), and decodes at the same ~30 tok/s. It has no
vision projector for this model.

## Reasoning effort

The chat template defaults to `reasoning_effort` 0.9, and that default spends tokens on thinking
instead of answering: with a 3000-token budget a hard question came back with empty `content`.
The unit now passes `--chat-template-kwargs '{"reasoning_effort":"medium"}'`, so clients get a
sane default without setting anything. Measured on five short checkable tasks (duration, fraction
comparison, primes, a small function, translation), temperature 0, one seed:

| effort | correct | reasoning chars | generated tokens |
|---|---|---:|---:|
| `low` | 4/5 | 2119 | 809 |
| **`medium` (default now)** | **5/5** | **3035** | **1091** |
| 0.9 (template default, the old behaviour) | 4/5 | 5543 | 1789 |

Medium is the only setting that answers all five, and it does so with 60% of the tokens the old
default burned. Its answers are the same length as before; the saving is pure reasoning churn.
A request can still override the effort with `chat_template_kwargs` when a task needs more.

Inkling-specific flags and the dead ends (the stripped-RUNPATH "build failure", the empty
`llama-bench | grep`, gated model repos, why Strata does not help on RDNA2) are in
[docs/SETUP-NOTES.md](docs/SETUP-NOTES.md).

## Next

llama.cpp b12669 exposes `--spec-type draft-dspark` and Inkling 2 Mini ships a small DSpark
drafter (`dspark-*.gguf`). Speculative drafting is the obvious next multiplier on top of
52 t/s, untested here so far.

## Scope

One machine, one model family, one GPU, no per-tensor overrides or thread tuning. These are
not claims about other cards; on RDNA3/RDNA4 the matrix cores and a hipBLASLt or Vulkan
tuning table change the picture substantially.

## License

[MIT](LICENSE)
