# Inkling 2 Mini on a 16 GB card

Model-side notes: what the weights and the cache cost in VRAM, what the cheaper cache costs in
accuracy, and which settings to serve. Engine-level findings are in [LLAMACPP.md](LLAMACPP.md);
raw `llama-bench` tables are in [../RESULTS.md](../RESULTS.md).

## Model shape

Inkling 2 Mini is a 26.4B MoE with 3.4B active parameters. Its 24 blocks are not run once each.
Blocks 6-17 (0-based) run three times on shared weights; blocks 0-5 form the prelude and blocks
18-23 the output.

- 128 experts, 8 active per token, 1M context, tokenizer 200058 with a padded vocab of 201024.
- Files used here: `Inkling-2-Mini-UD-Q3_K_XL.gguf` (12.68 GiB) with the Q8_0 vision
  projector, and `Inkling-2-Mini-IQ4_NL.gguf` (16.41 GiB, which spills on a 16 GB card).
- The chat template defaults `reasoning_effort` to 0.9 (`high`). Template support needs
  llama.cpp b12633 or newer.

## Serving configuration

The unit runs 96K of context with a `q4_0` KV cache and a 256 micro-batch, the largest of the
tested configurations that leaves the desktop alone.

[../systemd/llama-server-inkling.service](../systemd/llama-server-inkling.service) uses port
8882, `-ngl 99`, `-ub 256`, `--jinja` and the vision projector, bound to `127.0.0.1` because
llama-server has no authentication. VRAM in GiB of the card's 15.98, measured with a
30,021-token prompt:

| context, KV, batch | steady | peak | free at peak | prefill | decode |
|---|---:|---:|---:|---:|---:|
| 64K, `q8_0`, ub 512 | 15.23 | 15.50 | 0.48 | 254 | 36 |
| **96K, `q4_0`, ub 256** | **14.48** | **14.49** | **1.49** | **252** | **36** |
| 96K, `q4_0`, ub 512 | 14.85 | 15.94 | 0.04 | 195 | 45 |
| 96K, `q4_0`, ub 128 | 15.74 | 15.75 | 0.23 | 300 | 40 |

The 96K row gives 50% more context than the old 64K unit with three times the headroom, at the
same 252 prefill and 36 decode. The micro-batch, not the KV quantization, sets the prefill
spike.

Shallow decode is 53.3 tok/s with `q8_0` KV. The served configuration decodes at 36 after a
30k-token prompt; the 64K unit runs near 30 at 61k depth, so the rate is roughly flat once the
prompt passes 8k.

All rows ran with the compositor holding about 0.8 GiB and nothing else loaded. The free column
is unallocated headroom on top of that, which is the number that matters on a 16 GB card.

## Tuning attempts that lost

Four settings were tried and rejected with numbers:

- `-fit on -fitt 2048`: prefill 75-78 tok/s, decode 4-5.
- Prelude-expert offload (`-ot "blk\.([0-5])\.ffn_.*_exps.*=CPU"`) on the resident 12.68 GiB
  file: prefill -26%, decode -35%. The spill case and the full table are in [../RESULTS.md](../RESULTS.md).
- Offloading blocks 0 and 23 only: 0.05 GiB, inside run-to-run noise.
- `-c 131072` with `q8_0` KV: 15.95 GiB used and a `Failed to allocate pinned memory` warning at
  load. It runs, leaving 0.03 GiB, and prefills at 73-85 tok/s on a 45.4k-token prompt.

## The cheaper cache kept the facts

The `q4_0` cache returned every planted fact the `q8_0` cache did. One document carried ten
registration codes, twelve invoice amounts, a rare word repeated seven times, and one verbatim
sentence; it was tested at two sizes, at temperature 0 with a fixed seed:

| test | 24k-token document | 53k-token document |
|---|---|---|
| ten codes, recorded in order | 10/10 both | 10/10 both |
| sum of twelve invoice amounts | exact both | not asked |
| verbatim quote | exact both | not asked |
| count of the rare word (truth 7) | 6 with `q4_0`, 5 with `q8_0` | not asked |

The only failure is counting, where the more precise cache did worse, so it is a model
limitation rather than a cache effect. The test covers retrieval, exactness and arithmetic, not
prose quality. Ask for 6000 completion tokens: the template spends a lot on reasoning and a
small budget returns empty `content`.

## Reasoning effort

Medium is the only effort setting that answered all five. The tasks were short and checkable;
temperature 0, one seed:

| effort | correct | reasoning chars | generated tokens |
|---|---|---:|---:|
| `low` | 4/5 | 2119 | 809 |
| **`medium` (server default now)** | **5/5** | **3035** | **1091** |
| 0.9 (template default) | 4/5 | 5543 | 1789 |

Medium answered all five using 60% of the tokens the old default burned. The unit passes it via
`--chat-template-kwargs`, and a request can still override it. Thinking arrives in
`reasoning_content`, the answer in `content`.

## Vision

The unit loads the Q8_0 projector, so the endpoint accepts images alongside text. The text-only
community re-quantizations have no vision tower: drop `--mmproj` for those.

## Second engine for the same weights

RustingStrata serves the same GGUF on port 8899 at 64K, text only, via
[../systemd/rustingstrata-inkling.service](../systemd/rustingstrata-inkling.service). It reads
a 62,438-token prompt at 234 tok/s against this unit's 145 tok/s; both decode at about 30 tok/s.

The units carry `Conflicts=` on each other because one card cannot hold both. The full
head-to-head is in [../RESULTS.md](../RESULTS.md).
