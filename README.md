# LLM VRAM & NVIDIA GB10 Benchmark Dataset (`vram.shellnav.com`)

Open, machine-readable LLM VRAM & KV-cache specification dataset—33 curated local dense, MoE, and hybrid models, 22 GPU/Apple Silicon hardware profiles, and zero-interference NVIDIA DGX Spark GB10 `llama-bench` telemetry from **[vram.shellnav.com](https://vram.shellnav.com)**.

- **Interactive LLM VRAM Calculator**: [https://vram.shellnav.com](https://vram.shellnav.com)
- **Zero-Download GGUF VRAM Estimator**: [https://vram.shellnav.com/gguf-vram-estimator](https://vram.shellnav.com/gguf-vram-estimator)
- **NVIDIA GB10 7-Model Real Benchmarks**: [https://vram.shellnav.com/gb10-small-model-benchmarks](https://vram.shellnav.com/gb10-small-model-benchmarks)
- **Machine-Readable Site Index (`llms.txt`)**: [https://vram.shellnav.com/llms.txt](https://vram.shellnav.com/llms.txt)

---

## NVIDIA DGX Spark GB10 Real Hardware Benchmarks (7 Models)

![NVIDIA GB10 7-Model Benchmark](charts/gb10-benchmark-chart.png)

**Test Environment (2026-12-28):**
- **Hardware**: NVIDIA GB10 (Blackwell SM 12.1, VMM: yes), 20-core Grace ARM (`10× Cortex-X925 + 10× Cortex-A725`, `aarch64`), 119 GiB Unified LPDDR5X (`122,543 MiB` total, ~108.5 GiB clean free)
- **Stack**: Driver `580.126.09`, CUDA `13.0`, Linux `6.17.0-1008-nvidia` (Ubuntu `aarch64`), `llama.cpp b8211-a0ed91a44`
- **Idle Baseline**: `38°C` · `0%` GPU util · `4.78W`
- **Commands**: `llama-bench -m <model> -p 512 -n 128 -r 3 -ngl 99 -o json` and `-p 2048 -n 128 -r 2 -ngl 99 -o json` with 0.25s `nvidia-smi` CUDA VMM and `/proc/meminfo` `MemAvailable` polling
- **Key Finding**: `Qwen3-Coder 30B-A3B` (MoE, 3B active) reaches **78.75 tok/s** (`tg128`) at `54°C / 66.42W` — **2.35× faster** than `Qwen3.5 9B` Dense (`33.47 tok/s`), while all 7 models remain within `50–56°C` and `55.5–78.0W`.

| Model | Architecture | GGUF File | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | `tg128 @ 2048` (tok/s) | CUDA Peak | UMA Delta | Peak Temp / Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 1.7B (`Q8_0`) | Dense 1.7B | 1.71 GiB | 9520.44 ± 814.91 | 7028.87 ± 60.66 | **106.07 ± 0.55** | 105.84 | 2.45 GiB | +3.27 GiB | 50°C / 55.48W |
| Ministral-3 3B Instruct (`Q4_K_M`) | Dense 3B | 2.00 GiB | 5422.44 ± 175.12 | 3989.94 ± 17.41 | **83.27 ± 0.23** | 83.07 | 2.72 GiB | +3.55 GiB | 53°C / 68.49W |
| Qwen3-Coder 30B-A3B Instruct (`Q4_K_M`) | MoE 30B (3B active) | 17.28 GiB | 2074.27 ± 26.63 | 1658.95 ± 2.08 | **78.75 ± 0.22** | 79.78 | 17.86 GiB | +19.00 GiB | 54°C / 66.42W |
| Nemotron-3-Nano 30B-A3B (`Q4_K_M`) | MoE 30B (3B active) | 22.89 GiB | 2137.39 ± 37.46 | 2097.75 ± 10.40 | **72.68 ± 0.50** | 71.23 | 23.24 GiB | +24.51 GiB | 56°C / 76.92W |
| Qwen3 4B Instruct 2507 (`Q4_K_M`) | Dense 4B | 2.33 GiB | 4100.05 ± 113.88 | 2957.60 ± 4.64 | **71.91 ± 0.29** | 70.14 | 3.16 GiB | +3.99 GiB | 54°C / 68.55W |
| Nemotron-Edge 4B (`Q4_K_M`) | Dense 4B | 2.64 GiB | 3722.96 ± 86.73 | 3638.24 ± 37.09 | **69.24 ± 0.71** | 68.43 | 3.03 GiB | +3.83 GiB | 56°C / 78.01W |
| Qwen3.5 9B (`Q4_K_M`) | Dense 9B | 5.46 GiB | 2101.67 ± 99.22 | 2005.30 ± 2.94 | **33.47 ± 0.38** | 33.51 | 5.75 GiB | +7.08 GiB | 56°C / 69.10W |

*Source: [`data/gb10-benchmarks.json`](data/gb10-benchmarks.json) and [`data/gb10-benchmarks.csv`](data/gb10-benchmarks.csv).*

---

## VRAM & KV-Cache Estimation Formulas

All calculations published on [vram.shellnav.com](https://vram.shellnav.com) operate strictly in bytes and report binary `GiB` (`1 GiB = 1,073,741,824 bytes`). Memory-bandwidth decode estimates convert `GiB` traffic to decimal `GB` before dividing hardware `GB/s`.

### Weight Footprint Calibration (bits per weight)

| Format | Calibrated `bpw` | Notes |
|---|---:|---|
| `FP16` | 16.00 | Unquantized 16-bit weights |
| `FP8` | 8.00 | 8-bit floating point (Hopper / Blackwell / Ada) |
| `Q6_K` | 6.56 | GGUF K-quant with block scales |
| `Q5_K_M` | 5.70 | GGUF K-quant with block scales |
| `Q4_K_M` | 4.85 | Calibrated to real GGUF K-quant block scales + higher-precision output/embedding tensors |
| `NVFP4` | 4.50 | Blackwell native FP4 |
| `IQ4_XS` / `FP4` | 4.25 | Ultra-compact 4-bit quantization |
| `Q3_K_M` | 3.90 | 3-bit K-quant |

### KV-Cache Formulas by Attention Architecture

- **Grouped-Query Attention (GQA)**:
  $$\text{KV}_{\text{bytes}} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{context} \times \text{batch} \times \text{kv\_bytes\_per\_elem}$$
- **DeepSeek Multi-Head Latent Attention (MLA)**:
  $$\text{KV}_{\text{bytes}} = \text{layers} \times 576 \times \text{context} \times \text{batch} \times \text{kv\_bytes\_per\_elem}$$
  *(~93% KV-cache reduction compared to standard MHA)*
- **Gemma 3 Hybrid Sliding-Window Attention (SWA 5:1)**:
  $$\text{KV}_{\text{bytes}} = 2 \times \text{kv\_heads} \times \text{head\_dim} \times \left(\text{global\_layers} \times \text{context} + \text{local\_layers} \times \min(\text{context}, \text{window})\right) \times \text{batch} \times \text{kv\_bytes\_per\_elem}$$
- **Hybrid Mamba / Gated DeltaNet** (e.g., `Qwen3.5 9B`, `Nemotron-3-Nano 30B-A3B`, `Nemotron-Edge 4B`):
  $$\text{KV}_{\text{bytes}} = 2 \times \text{attention\_layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{context} \times \text{batch} \times \text{kv\_bytes\_per\_elem}$$
  *(only full-attention layers allocate token-scaling KV cache)*

### KV-Cache Quantization (`bytesPerElement`, GGML Block Scales Included)

- `FP16`: `2.0` B/elem
- `FP8`: `1.0` B/elem
- `Q8_0`: `1.0625` B/elem
- `Q4_0`: `0.5625` B/elem

### Unified Memory Caps

- **Apple Silicon** (`M4` / `M4 Pro` / `M4 Max` / `M3 Ultra`): `usableRatio: 0.75` (macOS default ~75% wired GPU memory cap)
- **NVIDIA DGX Spark GB10**: `usableRatio: 0.88` (~88% Linux UMA availability, `273 GB/s` LPDDR5X bandwidth)

---

## Repository Contents & Data Schema

| File | Description |
|---|---|
| [`data/models.json`](data/models.json) | 33 curated models (`deepseek`, `qwen`, `llama`, `other` families across `gqa`, `mla`, `swa`, `hybrid` KV types), 22 GPU/Mac hardware profiles (`consumer`, `apple`, `cloud`), 8 weight quantization calibrations, 4 KV quantizations, and 3 runtime presets (`ollama`, `llama.cpp`, `vllm`). |
| [`data/gb10-benchmarks.json`](data/gb10-benchmarks.json) | Complete structured JSON for the 7-model NVIDIA DGX Spark GB10 `llama-bench` dataset including environment metadata, highlights, and per-model throughput/memory/thermal telemetry. |
| [`data/gb10-benchmarks.csv`](data/gb10-benchmarks.csv) | Flat 23-column CSV generated directly from `data/gb10-benchmarks.json` for instant ingestion into pandas, DuckDB, R, Excel, or LLM context windows. |
| [`charts/gb10-benchmark-chart.png`](charts/gb10-benchmark-chart.png) | Visual summary comparing all 7 models' `tg128` decode speed, CUDA peak memory, and power draw on NVIDIA GB10. |
| [`CITATION.cff`](CITATION.cff) | CFF v1.2.0 citation metadata. |
| [`LICENSE`](LICENSE) | MIT License (dataset distributions also carry CC BY 4.0 attribution metadata in JSON). |

### Quick Python Example

```python
import json, pandas as pd

# Load flat GB10 benchmark table
df = pd.read_csv("data/gb10-benchmarks.csv")
print(df[["short_label", "arch", "tg128_avg_toks", "cuda_peak_gib", "peak_power_w"]])

# Load 33 models + 22 hardware specs
with open("data/models.json", encoding="utf-8") as f:
    catalog = json.load(f)
print(f"Models: {catalog['modelCount']}, Hardware: {catalog['hardwareCount']}")
```

---

## Interactive Web Tools

This repository publishes the open datasets and benchmark telemetry only. For the full interactive client-side VRAM estimator, zero-download Hugging Face GGUF header inspector, multi-GPU comparison tables, and validated `ollama` / `vllm` / `llama-server` command generators, visit:

- **[vram.shellnav.com](https://vram.shellnav.com)** — All-Models LLM VRAM Calculator
- **[vram.shellnav.com/gguf-vram-estimator](https://vram.shellnav.com/gguf-vram-estimator)** — Browser-side GGUF Header & Offload Estimator
- **[vram.shellnav.com/deepseek-vram-calculator](https://vram.shellnav.com/deepseek-vram-calculator)** — DeepSeek-V3 / R1 MLA VRAM Calculator
- **[vram.shellnav.com/qwen-vram-calculator](https://vram.shellnav.com/qwen-vram-calculator)** — Qwen 3 / Qwen3-Coder / Qwen3.5 VRAM Calculator
- **[vram.shellnav.com/llama-vram-calculator](https://vram.shellnav.com/llama-vram-calculator)** — Llama 4 Scout/Maverick & Llama 3.3 VRAM Calculator
- **[vram.shellnav.com/gb10-vram-calculator](https://vram.shellnav.com/gb10-vram-calculator)** — NVIDIA DGX Spark GB10 vs RTX 5090 / M4 Max Calculator
