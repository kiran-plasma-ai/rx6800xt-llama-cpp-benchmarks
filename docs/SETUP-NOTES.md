# Setup notes

Operational notes from building this stack. They are here so a later session does not
rediscover them; the numbers live in [../RESULTS.md](../RESULTS.md).

## Hardware and backend

- Ryzen 5 5600X (12 threads), 32 GB RAM, AMD RX 6800 XT 16 GB (NAVI21, RDNA2, `gfx1030`).
- Backend is **Vulkan/RADV only**. HIP was deliberately disabled: ROCm 10.1 segfaults on
  `hipStreamCreate` here. llama.cpp's Vulkan backend needs no ROCm.
- No cmake and no Vulkan headers in the distro packages on this machine; both are installed
  per-user (see below).

## llama.cpp install layout

| Path | Meaning |
|---|---|
| `~/.local/share/llama.cpp` | active install (`bin/`, `lib/`, `include/`) |
| `~/.local/share/llama.cpp-current` | symlink → `llama.cpp`, referenced by scripts |
| `~/.local/share/llama.cpp-<oldcommit>` | previous install, kept as rollback |
| `~/.local/bin/llama-{server,cli,bench,quantize}` | symlinks → `llama.cpp-current/bin/<name>` |

CMake strips RUNPATH on install ("Set non-toolchain portion of runtime path ... to ''"), so
every invocation needs `LD_LIBRARY_PATH=~/.local/share/llama.cpp/lib`. A missing value shows
up as `libllama-server-impl.so: cannot open shared object file`, which looks like a build
failure and is not one.

## Rebuild

```sh
bench/build-llama-vulkan.sh b12669 ~/.local/share/llama.cpp-new
```

Build with an install prefix, then swap: move the old install aside, `mv llama.cpp-new
llama.cpp`, repoint `llama.cpp-current` and the four `~/.local/bin` symlinks at
`llama.cpp-current/bin/<name>`.

cmake came from `uv tool install cmake` (4.4.5). Vulkan headers are cloned to
`/tmp/Vulkan-Headers` and SPIRV-Headers built into `/tmp/spirv-headers-install`; both are
temporary and must be re-created after a reboot; the script does that.

## Service

`systemd/llama-server-inkling.service` is a user unit on port 8882. Install it at
`~/.config/systemd/user/`, then:

```sh
systemctl --user daemon-reload
systemctl --user enable --now llama-server-inkling
curl -sf http://127.0.0.1:8882/health   # ~30 s to load; prints {"status":"ok"}
```

- It binds `127.0.0.1` on purpose: llama-server has **no authentication**, so a `0.0.0.0`
  bind exposes the model to anything that can route to the host. Put it behind an
  authenticating proxy before widening the bind.
- `enable` is a separate decision from `start`. Without it the unit does not come back at
  login or reboot.
- Rollback is starting the unit again on a known-good model file.

## Inkling 2 Mini specifics

- Arch `inkling2_loop`: 26.4B MoE, 3.4B active, 24 layers with layers 6–17 looped three
  times, 128 experts (8 active), up to 1M context.
- The chat template defaults `reasoning_effort` to 0.9 (`high`). Pass
  `--chat-template-kwargs '{"reasoning_effort": "low"}'` or a request-level
  `chat_template_kwargs`; support in llama.cpp is recent (b12633+).
- Thinking comes back in `reasoning_content`, the answer in `content`. A small `max_tokens`
  can be eaten entirely by reasoning, leaving `content` empty; that is not a broken server.
- Text-only re-quantizations (some community builds drop them) have no vision tower and no
  MTP drafter: drop `--mmproj` and any `dspark` argument for those.

## Pitfalls

- **Do not benchmark with the server running.** Model + KV cache hold the VRAM; a second
  load either fails or spills to the CPU and measures the wrong thing. Stop the unit, bench,
  restart. `llama-bench --list-devices` shows free VRAM.
- **`llama-bench` output and pipes.** The results table is printed at the end of the run;
  piping it through `grep` has come back empty. Redirect the full output to a log and grep
  the log (`bench/bench.sh` does this).
- **Context size is not free, and the micro-batch sets the peak.** A 30k-token prompt at
  `-c 65536` with `q8_0` KV held 15.23 GiB and peaked at 15.50 GiB of the card's 15.98 GiB,
  leaving 0.48 GiB for the desktop. At 96K with `q4_0` KV and `-ub 256` the same prompt sits at
  14.48 GiB steady and peaks at 14.49 GiB, so 1.49 GiB stays free at the worst moment. Keep the
  micro-batch at 256: at 512 the prefill spike reached 15.94 GiB, and at 128 the steady figure rose
  to 15.74 GiB. `-c 131072` with `q8_0` KV used 15.95 GiB and logged `Failed to allocate pinned
  memory`, so it does not fit. Decode barely moves with context (53.3 shallow, 28.8 at 8k, 29.9 at
  60k), so a larger `-c` costs prefill, not generation.
- **`-fit` is not a way out.** `-fit on -fitt 2048` keeps the margin by pushing expert layers to the
  CPU; measured at both 96K and 128K it dropped prefill to 75-78 tok/s and decode to 4-5 tok/s.
- **`-ot` on two blocks freed nothing.** Offloading `blk.0` and `blk.23` experts to the CPU changed
  steady VRAM by 0.05 GiB, inside run-to-run noise, and the pattern did not reduce the model buffer.
- **The q4_0 cache measured equal to q8_0 on objective tasks.** On a 24k-token document both returned
  the ten planted codes in order, the exact invoice total and the exact verbatim quote; at 53k tokens
  both still returned 10/10 in order. Both miscounted a word repeated seven times (`q4_0` 6, `q8_0` 5),
  which is a model limitation. Test harness: build a document with planted facts, ask at temperature 0
  with a fixed seed, score exact strings; give the model 6000 completion tokens because the template
  spends a lot on reasoning and a small budget returns empty `content`.
- **Reasoning effort defaults to 0.9 and wastes the budget.** The template default spent 5543 chars of
  reasoning across five short tasks and still got one wrong; `medium` answered all five with 1091
  generated tokens. The unit now passes `--chat-template-kwargs '{"reasoning_effort":"medium"}'`, and a
  request can still override it. With a small `max_tokens` the default can spend the whole budget on
  thinking and return an empty `content`, which is easy to misread as a quality failure.
- **The two engines cannot share the card.** `llama-server-inkling` and `rustingstrata-inkling`
  carry `Conflicts=` on each other; each needs ~13-16 GiB. Use one at a time.
- **Gated model repositories.** Some quant repositories are gated. `README.md` is readable
  without approval; the `.gguf` files return `403 GatedRepo` until the account clicks *Agree
  and access repository* in a browser. There is no API route for that click
  (`/api/models/<repo>/ask-access` and friends return 404), so it cannot be automated.
- **Strata** (the HIP/CUDA engine) does not help on this card: no Vulkan backend, the
  `gfx1030` path has no matrix cores or hipBLASLt kernels (its prompt GEMMs fall back to
  generic rocBLAS, ~6.6x slower), and its own Inkling row for RDNA2 is an RX 6700 XT at
  17.8 tok/s decode. See [../RESULTS.md](../RESULTS.md#engines-considered).
