# RX 6800 XT llama.cpp benchmarks

Vulkan-only llama.cpp results on one RX 6800 XT 16 GB with the desktop running.

## Headline

Qwen4-35B-A3B processed a **129,001-token prompt at 964 t/s** and decoded 128 tokens at
**73.5 t/s**. The run used **10.35 Wh** of GPU energy, or **0.080 Wh per 1k prompt tokens**,
and peaked at **15.34 GiB VRAM**.

That is a real 128K prompt, not a 128K context allocation. It is one cold run with no prefix
cache.

## Results

| model | workload | prefill | generation | GPU energy |
|---|---|---:|---:|---:|
| **Qwen4 IQ2_S** | 129,001 in / 128 out | **964 t/s** | **73.5 t/s** | **0.080 Wh/1k prompt** |
| Qwen4 IQ2_S | 63,501 in / 1 out | 1,183 t/s | — | 0.066 Wh/1k prompt |
| Qwen4 IQ2_S | 4,091 in / 1 out | 1,938 t/s | — | 0.041 Wh/1k prompt |
| Huihui IQ3_S | `pp512` at 128K | 242.1 t/s | 49.7 t/s | unknown |
| Huihui IQ3_S | `pp512` at 64K | 381.1 t/s | 55.5 t/s | unknown |

The Qwen rows use `llama-server` `/completion`. `llama-bench` cannot load Qwen4's separate PLE
shard. The Huihui rows use `llama-bench`, so the two model families are not directly comparable.
The 4K Qwen row is one warmed run; the 63K and 129K rows are one cold run each.

## Setup

**Qwen4-35B-A3B:** 35B total, 3B active, UD-IQ2_S. The model file is 14.02 GB and the separate
PLE/engram shard is 11.52 GB. The PLE table stays on CPU/disk. Context is 131,072 with q4 KV on
Vulkan, using llama.cpp b12973. Text only; no vision and no MTP.

**Huihui-Inkling-2-Mini:** IQ3_S, 10.64 GiB, llama.cpp d4adfb47, q4 KV. Measured with
`llama-bench` at 64K and 128K.

**Hardware:** Ryzen 5 5600X, 31 GiB RAM, Radeon RX 6800 XT 16 GB. Vulkan/RADV, no ROCm or CUDA.

## Energy

GPU PPT comes from `power1_average`, sampled every 100 ms. The 31.1 W idle floor is included in
the gross figure and subtracted from the net figure. Energy covers the whole request, including
prompt processing and idle time.

The 128K run peaked at 15.34 GiB VRAM, leaving 0.64 GiB free with the compositor running.

## Read more

- [RESULTS.md](RESULTS.md): raw runs, energy method, Qwen4 llamaperf link and HARD-51 results.
- [docs/INKLING.md](docs/INKLING.md): Inkling and Huihui serving notes.
- [docs/LLAMACPP.md](docs/LLAMACPP.md): build and engine measurements.
- [docs/SETUP-NOTES.md](docs/SETUP-NOTES.md): build and unit setup.

## Reproduce

Build Qwen4 with the Vulkan script:

```sh
bench/build-llama-vulkan.sh b12973 ~/.local/share/llama.cpp-qwen4
```

The exact server command, prompt, request and energy sampling are in
[RESULTS.md](RESULTS.md).

## Limits

One GPU, one machine, one cold 128K run. UD-IQ2_S is an aggressive 2-bit-class quant. The Qwen
service is text only. Run-to-run spread is a few percent, and the desktop is active.

## License

[MIT](LICENSE)
