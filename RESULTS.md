# Results

Numbers in the tables below were measured on the machine described in the [README](README.md),
on 2026-11-25 unless a section says otherwise, with an idle GPU (no server process holding VRAM).

## Method

- `llama-bench -m <gguf> -ngl 99 -p 512 -n 128 -r 3`, i.e. full offload, 512-token prompt
  processing, 128-token generation, 3 repetitions; `±` is llama-bench's own standard
  deviation across repetitions.
- Same GGUF files for both builds; only the engine changed.
- One model family (Inkling 2 Mini), one GPU, one quant set. No per-tensor overrides, no
  thread tuning, no `--no-mmap`.

## Inkling 2 Mini, llama.cpp Vulkan, RX 6800 XT 16 GB

| llama.cpp | model | size | pp512 t/s | tg128 t/s |
|---|---|---|---:|---:|
| e6d624b | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 12.68 GiB | 537.87 ± 3.69 | 27.40 ± 0.04 |
| **b12669** | `Inkling-2-Mini-UD-Q3_K_XL.gguf` | 12.68 GiB | **810.33 ± 4.17** | **52.17 ± 0.31** |
| **b12669** | `Inkling-2-Mini-IQ4_NL.gguf` | 16.41 GiB | 114.73 ± 0.49 | 29.62 ± 0.02 |

Same weights, same flags: **+50.7% prompt, +90.4% generation** from the engine upgrade.

`IQ4_NL` is 16.41 GiB, larger than the card's 16 GB, so the driver spills to system RAM and
prompt processing collapses (114.73 vs 810.33 tok/s). Generation loses less because it is
bandwidth-bound rather than compute-bound. On a 16 GB card the 12.68 GiB file is the one that
stays resident.

Raw logs: [bench/logs](bench/logs/). Re-run with [`bench/bench.sh`](bench/bench.sh).

Run-to-run spread on this box is a few percent between sessions (an earlier run of the same
two configurations gave 780.69 / 44.94 for b12669 and 552.89 / 27.11 for e6d624b). Compare
numbers from one session, not across sessions.

## Selective expert offload (the "only the prelude on CPU" trick)

Inkling 2 Mini loops the middle layers: blocks 6–17 (0-based) run three times on shared weights,
blocks 0–5 (prelude) and 18–23 (output) run once. A published recipe for 12–16 GB cards keeps the
looped experts on the GPU and pushes only the prelude experts to the CPU:

```sh
-ot "blk\.([0-5])\.ffn_.*_exps.*=CPU"     # plus --no-op-offload --no-mmproj-offload on the server
```

Measured here, same flags as above:

| model | configuration | pp512 t/s | tg128 t/s |
|---|---|---:|---:|
| IQ4_NL 16.41 GiB | default (`-ngl 99`, driver spills) | 114.73 ± 0.49 | 29.62 ± 0.02 |
| IQ4_NL 16.41 GiB | prelude experts on CPU | 99.28 ± 0.67 | 33.46 ± 0.82 |
| Q3_K_XL 12.68 GiB | prelude experts on CPU | 596.71 ± 3.37 | 33.94 ± 1.79 |
| Q3_K_XL 12.68 GiB | default (fully resident) | 810.33 ± 4.17 | 52.17 ± 0.31 |

Reading:

- For the file that does not fit (IQ4_NL), the recipe buys **+13% generation and costs 13% of
  prefill**. Keeping the looped blocks on the GPU is the right idea; on RDNA2 the CPU-resident
  experts cost more per token than the driver's own spill does.
- For the file that already fits (Q3_K_XL), the same flags are a straight loss: prefill −26%,
  generation −35%. Do not offload experts to the CPU on a 16 GB card with a 12.68 GiB file.
- `--no-op-offload` made no difference on the server path here (25 vs 26 tok/s for 128 tokens,
  same prompt, 8k context).

The recipe's headline number (46 tok/s on a 16 GB card with a 16.6 GB file) does not reproduce on
this card. The resident 12.68 GiB file runs at 52 tok/s against 33 for the 16.41 GiB one, so the
choice here is speed versus the higher-bit weights, not whether to offload. The engine advice in
that thread, updating past b12649, is what this repository measures as the +90% generation gain
above.

## Engines considered

**Strata** (HIP/CUDA engine, own `.strata` packs, built-in DSpark speculative drafting) was
checked and rejected for this hardware:

- No Vulkan backend; AMD means HIP, which needs ROCm 7+. ROCm 10.1 on this machine
  segfaults on `hipStreamCreate`.
- Its RDNA2 path (`gfx1030`) has no matrix cores and no hipBLASLt kernels: the prompt path's
  FP16-in/FP32-out and BF16 GEMMs fall back to generic rocBLAS kernels, which its own docs
  put at ~6.6x slower. Measured RDNA2 prefill in its documentation: 246 tok/s at 2K and
  330–339 tok/s at 8K on an RX 6900 XT, against 810 tok/s here on Vulkan.
- Its Inkling numbers on AMD: RX 6700 XT 12 GB at 17.8 tok/s decode / 68.5 prompt; RX 7900 XT
  at 54.7 / 2,685; R9700 at 99–106 / 3,982. There is no RX 6800/6900 row.
- Its large wins over llama.cpp come from CPU-spill regimes (70 GiB models on 12–16 GB
  cards, where llama.cpp managed ~9 tok/s). With the model fully resident that regime does
  not apply.

The one idea worth borrowing is speculative drafting. llama.cpp b12669 exposes
`--spec-type draft-dspark` and Inkling 2 Mini ships a small DSpark drafter (`dspark-*.gguf`).
It was measured later and loses at every window on this card; see
[docs/LLAMACPP.md](docs/LLAMACPP.md).

## Qwen4-35B-A3B and the llamaperf measurement method (2026-12-04)

This section records a server measurement for llamaperf. It is not a `llama-bench` row. The
distinction matters because Qwen4 needs a separate PLE/engram shard, and `llama-bench` in
llama.cpp b12973 does not load that shard.

### Why `llama-bench` has no `--ple`

`--ple` and its alias `--shard` are common command-line options for extra GGUF shards. In
b12973, `common/arg.cpp` registers the option for `COMMON`, `EXPORT_LORA`, `DOWNLOAD`, and
`TOKENIZE`, but not for `BENCH`. `llama-bench` also loads one `-m` path through
`llama_model_load_from_file` and does not thread a shard list into that call.

This is not a reduced build and not a Vulkan limitation. The same b12973 build exposes `--ple`
in `llama-server`, which is how the Qwen4 service runs. `llama-bench` is a narrow synthetic
harness; it has no server-only PLE, chat-template, vision or MTP path. Adding `--ple` there
would require a tool change: expose the option for `LLAMA_EXAMPLE_BENCH` and pass the shard
list to the model loader. A rebuild alone cannot add it.

### Measurement method

- Build: llama.cpp `b12973`, `1.1.0-dev`, commit `59b7165`, Vulkan, RADV Mesa 26.3.1.
- Engine path: `llama-server` with 131,072-token context, q8_0 KV cache, `-ub 512`,
  `-fa on`, `-fit off`, `-ngl 999`.
- Model: Qwen4-35B-A3B, 35B total and 3B active, plus a 20B ngram table and a 2B MTP head.
  MTP and vision are not loaded.
- Quant: UD-IQ2_XXS model file plus IQ4_NL engram file.
- Offload: all transformer layers on the GPU. The engram/PLE table stays on CPU/disk with
  `--ple` and `-ot per_layer_token_embd=CPU`.
- Request: `/completion` with a fixed 481-token prompt, 128 generated tokens, `ignore_eos`,
  `cache_prompt: false`, temperature 0, top-k 1, top-p 1, min-p 0, seed 42.
- Warmup: one identical request, discarded.
- Repetitions: three, sequential, with no other requests.
- Cached input: zero for every run. The server reported `cache_n = 0`.
- Memory: total card VRAM sampled every 100 ms. Peak was 13.79 GiB of 15.98 GiB.
- Loading time: excluded; the server was already loaded.
- Time to first token: unmeasured; the requests were non-streaming.

The fixed prompt was 48 copies of `The quick brown fox jumps over the lazy dog.` The actual
token count came from the server, not from the requested prompt length.

```sh
prompt=$(for i in $(seq 1 48); do
  printf 'The quick brown fox jumps over the lazy dog. '
done)

jq -n --arg prompt "$prompt" '{
  prompt: $prompt,
  n_predict: 128,
  ignore_eos: true,
  cache_prompt: false,
  temperature: 0,
  top_k: 1,
  top_p: 1,
  min_p: 0,
  seed: 42,
  stream: false
}' > request.json

curl -sS http://127.0.0.1:8882/completion \
  -H 'Content-Type: application/json' \
  --data-binary @request.json
```

### Result

| Run | Uncached prefill t/s | Generation t/s | Wall clock |
|---|---:|---:|---:|
| 1 | 1,654.25 | 101.47 | 1.565 s |
| 2 | 1,662.81 | 101.81 | 1.559 s |
| 3 | 1,689.12 | 101.35 | 1.560 s |
| **Median** | **1,662.81** | **101.47** | **1.560 s** |

Median is reported; the ranges are 1,654.25-1,689.12 t/s prefill and 101.35-101.81 t/s
generation.

### Publication caveats

- The 481-token input is shallow. The 128K context was allocated but not filled with a long
  prompt, so this is not a long-context prefill result.
- The quant is aggressive. UD-IQ2_XXS is a 1-bit-class file; quality was not benchmarked.
- The measurement is a server request, not a `llama-bench` synthetic run. Submit it with that
  label and the raw timing objects, not as a `llama-bench` row.
- The GPU ran with the desktop compositor active; no other model was loaded.
- Model revision `7912e0a28be23d641d95c0fafb9ffaf423312395`. File SHA-256:
  `514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295` and
  `da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b`.

### Docker benchmark setup

A container cannot reach a model server bound only to `127.0.0.1`. Inside the container,
`127.0.0.1` is the container itself. The host is reached through the Docker bridge gateway,
normally `172.17.0.1`.

A UFW rule alone is not enough. The server must also listen on `0.0.0.0` or on the bridge
gateway. No socat relay and no curl container are needed.

The setup script is `bench/swebench-docker-setup.sh`:

```sh
bench/swebench-docker-setup.sh 8882
```

It starts Docker if needed, discovers the bridge gateway, adds the UFW rule when UFW is
active and the rule is missing, checks the listener, and verifies health through both
`127.0.0.1` and the gateway. Docker is started but not enabled at boot.

The matching Harbor invocation is:

```sh
cd SWE-bench_Pro-os
PYTHONPATH=v2/tooling harbor run -p local-tasks \
  -i <task-id> -e docker -n 1 \
  -a locked_mini_swe:LockedMiniSwe \
  -m openai/qwen4-35b-a3b \
  --ak config_file=/absolute/path/v2/tooling/configs/mini_toolcall.yaml \
  --ae OPENAI_API_BASE=http://172.17.0.1:8882/v1 \
  --ae OPENAI_API_KEY=dummy \
  --allow-agent-host 172.17.0.1 \
  --effort high \
  --agent-timeout-multiplier 4 \
  --job-name qwen4-nodebb-8168 \
  --yes
```

Use `local-tasks` for the public-network task copy; the Harbor egress sidecar can cut long
local-model streams. Binding `0.0.0.0` exposes the port to other interfaces, so keep the UFW
rule and do not remove it while a benchmark is running.

### Live Qwen4 configuration after the benchmarks

The Qwen4 unit was moved from the measured IQ2_XXS 128K/q8 configuration to UD-IQ2_S.
At 96K, IQ2_S with q8 KV left only 0.56 GiB free; q4 KV left 1.15 GiB. The live service now
runs IQ2_S at 128K with q4_0 KV, using 15.34 GiB at peak and leaving 0.64 GiB free; tool calling works.

The llamaperf speed rows were measured on IQ2_XXS at 128K/q8. They are historical
measurements, not the current IQ2_S 128K/q4 service. The HARD-51 pilot ran at 96K before the
final move to 128K.

#### llamaperf rerun: IQ2_S at 128K

The same fixed 481-token request was rerun against the live IQ2_S 128K/q4 service. One
warmup was discarded; three runs had `cache_n = 0`.

| run | uncached prefill t/s | generation t/s | wall |
|---|---:|---:|---:|
| 1 | 1,480.62 | 97.21 | 1.658 s |
| 2 | 1,509.77 | 97.57 | 1.647 s |
| 3 | 1,511.51 | 97.23 | 1.652 s |
| **Median** | **1,509.77** | **97.23** | **1.652 s** |

Peak VRAM was 15.11 GiB. The model is `unsloth/Qwen4-35B-A3B-GGUF` revision
`85a51187d937d87d799be9a10fa30732ee31432c`; the IQ2_S shards are 14.02 GB and 11.52 GB.
Input was 481 tokens and output was 128 tokens per run. The 128K context was allocated but
not filled.

Real 128K report: https://llamaperf.com/report/f5b9da82-b292-4503-87f7-534b93a77c73
Earlier shallow report: https://llamaperf.com/report/8bb05178-da4a-47f2-96b3-1ca3d22e506d

#### PPT energy

GPU PPT was read from `power1_average` every 100 ms. The idle floor was 31.1 W. Gross energy
includes that floor; net energy subtracts it.

| workload | prefill | mean GPU power | gross energy | net energy |
|---|---:|---:|---:|---:|
| 481 input / 128 output, 3 runs | 1,588 t/s | 186.5 W | 0.648 Wh/1k generated | 0.540 Wh/1k generated |
| 4,091 input / 1 output | 1,938 t/s | 276.4 W | 0.041 Wh/1k prompt | 0.037 Wh/1k prompt |
| 63,501 input / 1 output | 1,183 t/s | 285.6 W | 0.066 Wh/1k prompt | 0.059 Wh/1k prompt |
| **129,001 input / 128 output, cold** | **964 t/s** | **280.0 W** | **0.080 Wh/1k prompt (10.35 Wh total)** | **0.071 Wh/1k prompt** |

The short and 4K runs used no prefix cache; the 4K prompt had a warmup, the 64K and 129K prompts
did not. Peak VRAM was 14.69 GiB for the short runs, 14.91 GiB at 64K, and 15.34 GiB at 129K.
The old llm-visuals aggregate was 2.31 Wh/1k generated tokens over mixed local traffic, so this
is a lower-energy workload, not a matched measurement.

### Real-world task: NodeBB-8168c6c4 (2026-12-04)

The Qwen4 pack ran the same SWE-bench Pro V2 HARD-51 task as the earlier Bonsai run. The
locked mini-swe-agent scaffold used 128K context, high reasoning effort and the public-network
task copy.

| model | wall | patch | required tests | missing | reward |
|---|---:|---:|---:|---|---:|
| Bonsai 2.5 Q2_0-mtp | 24m18s | 6.4 KiB | 310 / 311 | profile-image cleanup on account deletion | 0.0 |
| **Qwen4-35B-A3B UD-IQ2_XXS** | **8m38s** | **7.4 KiB** | **310 / 311** | same test | **0.0** |

Qwen4 used 2.48M input tokens, 2.44M cached, and 29,342 output tokens. The missing test was
`test/user.js | User socket methods should clean profile images after account deletion`.

The all-or-nothing reward hides that both models produced a near-complete patch. Qwen4 was
2.8x faster in wall time and matched Bonsai's test count on this one task. This is one task,
not a solve-rate estimate.

### HARD-51 five-task pilot, IQ2_S at 96K (2026-12-04)

The live IQ2_S 96K service ran the first five HARD-51 tasks with the same locked scaffold and
high reasoning effort. The first four ran in one Harbor job; the fifth was rerun after the
Harbor wrapper timed out, leaving its agent orphaned. There were no harness exceptions.

| task | reward | wall |
|---|---:|---:|
| NodeBB-8168c6c4 | **1.0** | 9m23s |
| Ansible-40ade1 | **1.0** | 17m15s |
| Ansible-b748ed | 0.0 | 5m57s |
| Ansible-c1f2df | **1.0** | 8m40s |
| Ansible-d33bed | **1.0** | 15m45s |

**Score: 4/5, mean 0.8.** Total tokens were about 10.3M input, 10.1M cached and 177.7k output.

The NodeBB result changed from 0.0 on IQ2_XXS at 128K to **1.0** on IQ2_S at 96K. That is
consistent with the missing profile-image cleanup being a quantization-sensitive detail, not
a context or harness problem, though one task cannot prove the cause.

This is a five-task pilot, not a HARD-51 solve rate. The failed Ansible task is the next one
to inspect for a repeatable failure mode.

