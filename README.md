# LLM VRAM & NVIDIA GB10 Benchmark Dataset (`vram.shellnav.com`)

[![Verify Datasets](https://github.com/xiaobaiworld/llm-vram-benchmarks/actions/workflows/verify-datasets.yml/badge.svg)](https://github.com/xiaobaiworld/llm-vram-benchmarks/actions/workflows/verify-datasets.yml)

Open, machine-readable LLM VRAM & KV-cache specification dataset—33 curated local dense, MoE, and hybrid models, 22 theoretical GPU/Apple Silicon hardware bandwidth profiles, live 5-model Hugging Face HTTP 206 Range validation, estimated-vs-measured memory accuracy audits, and zero-interference NVIDIA DGX Spark GB10 `llama-bench` telemetry from **[vram.shellnav.com](https://vram.shellnav.com)**.

- **Interactive LLM VRAM Calculator**: [https://vram.shellnav.com](https://vram.shellnav.com)
- **GGUF VRAM Estimator (No Full Model Download Required)**: [https://vram.shellnav.com/gguf-vram-estimator](https://vram.shellnav.com/gguf-vram-estimator)
- **GGUF Estimator HTTP 206 & GB10 Accuracy Validation**: [https://vram.shellnav.com/gguf-estimator-validation](https://vram.shellnav.com/gguf-estimator-validation)
- **VRAM Calculator vs. `huggingface-estimate` & `oobabooga`**: [https://vram.shellnav.com/vram-calculator-vs-huggingface-estimate](https://vram.shellnav.com/vram-calculator-vs-huggingface-estimate)
- **NVIDIA GB10 7-Model Real Benchmarks**: [https://vram.shellnav.com/gb10-small-model-benchmarks](https://vram.shellnav.com/gb10-small-model-benchmarks)
- **Machine-Readable Site Index (`llms.txt`)**: [https://vram.shellnav.com/llms.txt](https://vram.shellnav.com/llms.txt)
- **Full Methodology & Provenance Policy**: [`METHODOLOGY.md`](METHODOLOGY.md)

---

## Live 5-Model Hugging Face HTTP 206 Range Validation (`2026-12-29`)

Every row below was executed live against public Hugging Face GGUF repositories pinned to immutable 40-character commit SHAs (`data/gguf-validation.json`, `data/gguf-validation.csv`). All 5 repositories returned HTTP `206 Partial Content` with exact `Content-Range` total verification.

- **Stage 1 (`256 KiB` initial Range)**: Parses core architecture fields (`block_count`, `embedding_length`, `head_count`, `head_count_kv`, `context_length`) in `0.0006%–0.0105%` of total file size.
- **Stage 2 (bounded `8,192 KiB` / `8.00 MiB` cap)**: Modern `128K–152K` vocabularies place `5.66–7.46 MiB` of tokenizer strings *before* `split.count`. Expanding up to `8 MiB` (`0.02%–0.34%` of full model size) verifies the complete GGUF header (`headerComplete = true`) and multi-part `split.count` with zero multi-GB weight downloads.

| Category | Hugging Face Repo & Commit SHA | File (Full Size) | HTTP 206 Transferred (% of File) | Actual Header | Parsed Arch / Layers / KVH / Vocab | Est. VRAM @ 8K (F16 KV / Q8_0 KV) |
|---|---|---:|---:|---:|---|---:|
| Small Dense (4B) | [`Qwen/Qwen3-4B-GGUF`](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) (`bc640142...`) | `Qwen3-4B-Q4_K_M.gguf` (`2.33 GiB`) | `8,192 KiB` (`0.3359%`) | `5,793.8 KiB` | `qwen3` · 36L · 8 KVH · 151,936 vocab · `Q4_K_M` | **4.12 GiB** / **3.59 GiB** |
| MoE (30B-A3B) | [`unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/b17cb02dd882d5b6ab62fc777ad2995f19668350) (`b17cb02d...`) | `Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` (`17.28 GiB`) | `8,192 KiB` (`0.0452%`) | `5,797.6 KiB` | `qwen3moe` · 48L · 4 KVH · 128E/8A · 151,936 vocab · `Q4_K_M` | **19.14 GiB** / **18.79 GiB** |
| Large Dense (70B) | [`bartowski/Llama-3.3-70B-Instruct-GGUF`](https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/tree/b6c5c9f176f3279204034e1d16d393105e95cb88) (`b6c5c9f1...`) | `Llama-3.3-70B-Instruct-Q4_K_M.gguf` (`39.60 GiB`) | `8,192 KiB` (`0.0197%`) | `7,640.6 KiB` | `llama` · 80L · 8 KVH · 128,256 vocab · `Q4_K_M` | **43.99 GiB** / **42.82 GiB** |
| Multi-Part Split (`split.count=2`) | [`Qwen/Qwen2.5-7B-Instruct-GGUF`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) (`bb5d59e0...`) | `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf` (`4.36 GiB` across 2 shards) | `8,192 KiB` (`0.1791%`) | `5,795.1 KiB` | `qwen2` · 28L · 4 KVH · 152,064 vocab · `split.count=2` · `Q4_K_M` | **5.55 GiB** / **5.34 GiB** |
| Large Vocab (152K Qwen2.5) | [`bartowski/Qwen2.5-14B-Instruct-GGUF`](https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/tree/05244aa5d871c661c80082a15d3bce44714d068d) (`05244aa5...`) | `Qwen2.5-14B-Instruct-Q4_K_M.gguf` (`8.37 GiB`) | `8,192 KiB` (`0.0933%`) | `5,795.8 KiB` | `qwen2` · 48L · 8 KVH · 152,064 vocab · `Q4_K_M` | **10.77 GiB** / **10.06 GiB** |

*Full 40-character commit SHAs and raw `Content-Range` headers are stored in [`data/gguf-validation.json`](data/gguf-validation.json) and [`data/gguf-validation.csv`](data/gguf-validation.csv).*

---

## Estimated vs. Real Measured Memory Accuracy on NVIDIA GB10 (7 Models)

Comparing `vram.shellnav.com`'s GGUF Estimator (`calculateGgufVram`, full `-ngl 99` offload, `2048` context, `F16` KV, Flash Attention on) against real `llama-bench` (`llama.cpp b8211-a0ed91a44`, CUDA `13.0`) **CUDA VMM Peak (`nvidia-smi`)** on idle NVIDIA DGX Spark GB10 (`119 GiB` unified memory):

- **Median Absolute % Error**: **`3.92%`** (Mean: `5.16%`)
- **Maximum Absolute % Error**: **`9.39%`** (`Nemotron-Edge 4B`, `+0.28 GiB`)
- **Signed Error Range**: **`+2.62%` to `+9.39%`** — **0 OOM underestimates** (all 7 estimates sit `+0.08` to `+0.91 GiB` above measured CUDA VMM peak).
- **CUDA VMM vs. Host UMA Delta**: Linux `/proc/meminfo MemAvailable` delta (`sys_mem_delta_gib`) is consistently `+0.80` to `+1.33 GiB` above CUDA VMM peak due to host process RSS, `mmap` page cache, and CUDA driver host buffers.

| Model | GGUF File | Est. GPU VRAM (`2K`, F16 KV) | Measured CUDA Peak | Signed Error (vs. CUDA) | Measured Host UMA Delta |
|---|---:|---:|---:|---:|---:|
| Qwen3 1.7B (`Q8_0`) | 1.71 GiB | 2.54 GiB | 2.45 GiB | **+3.65%** (+0.09 GiB) | +3.27 GiB |
| Ministral-3 3B Instruct (`Q4_K_M`) | 2.00 GiB | 2.83 GiB | 2.72 GiB | **+3.94%** (+0.11 GiB) | +3.55 GiB |
| Qwen3-Coder 30B-A3B (`Q4_K_M`) | 17.28 GiB | 18.55 GiB | 17.86 GiB | **+3.84%** (+0.69 GiB) | +19.00 GiB |
| Nemotron-3-Nano 30B-A3B (`Q4_K_M`) | 22.89 GiB | 24.15 GiB | 23.24 GiB | **+3.92%** (+0.91 GiB) | +24.51 GiB |
| Qwen3 4B Instruct 2507 (`Q4_K_M`) | 2.33 GiB | 3.24 GiB | 3.16 GiB | **+2.62%** (+0.08 GiB) | +3.99 GiB |
| Nemotron-Edge 4B (`Q4_K_M`) | 2.64 GiB | 3.31 GiB | 3.03 GiB | **+9.39%** (+0.28 GiB) | +3.83 GiB |
| Qwen3.5 9B (`Q4_K_M`) | 5.46 GiB | 6.26 GiB | 5.75 GiB | **+8.78%** (+0.51 GiB) | +7.08 GiB |

*Source: [`data/gb10-memory-accuracy.csv`](data/gb10-memory-accuracy.csv) and [`data/gguf-validation.json`](data/gguf-validation.json).*

---

## NVIDIA DGX Spark GB10 Real Hardware Benchmarks (`measurement_type: llama-bench`)

![NVIDIA GB10 7-Model Benchmark](charts/gb10-benchmark-chart.png)

**Test Environment (`2026-12-28`):**
- **Hardware**: NVIDIA GB10 (Blackwell SM 12.1, VMM: yes), 20-core Grace ARM (`10× Cortex-X925 + 10× Cortex-A725`, `aarch64`), 119 GiB Unified LPDDR5X (`273 GB/s`, ~108.5 GiB clean free)
- **Stack**: Driver `580.126.09`, CUDA `13.0`, Linux `6.17.0-1008-nvidia` (Ubuntu `aarch64`), `llama.cpp b8211-a0ed91a44`
- **Idle Baseline**: `38°C` · `0%` GPU util · `4.78W`
- **Key Finding**: `Qwen3-Coder 30B-A3B` (MoE, 3B active) reaches **78.75 tok/s** (`tg128`) at `54°C / 66.42W` — **2.35× faster** than `Qwen3.5 9B` Dense (`33.47 tok/s`), while all 7 models stay within `50–56°C` and `55.5–78.0W`.

| Model | Architecture | GGUF File | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | `tg128 @ 2048` (tok/s) | CUDA Peak | UMA Delta | Peak Temp / Power |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3 1.7B (`Q8_0`) | Dense 1.7B | 1.71 GiB | 9520.44 ± 814.91 | 7028.87 ± 60.66 | **106.07 ± 0.55** | 105.84 | 2.45 GiB | +3.27 GiB | 50°C / 55.48W |
| Ministral-3 3B Instruct (`Q4_K_M`) | Dense 3B | 2.00 GiB | 5422.44 ± 175.12 | 3989.94 ± 17.41 | **83.27 ± 0.23** | 83.07 | 2.72 GiB | +3.55 GiB | 53°C / 68.49W |
| Qwen3-Coder 30B-A3B Instruct (`Q4_K_M`) | MoE 30B (3B active) | 17.28 GiB | 2074.27 ± 26.63 | 1658.95 ± 2.08 | **78.75 ± 0.22** | 79.78 | 17.86 GiB | +19.00 GiB | 54°C / 66.42W |
| Nemotron-3-Nano 30B-A3B (`Q4_K_M`) | MoE 30B (3B active) | 22.89 GiB | 2137.39 ± 37.46 | 2097.75 ± 10.40 | **72.68 ± 0.50** | 71.23 | 23.24 GiB | +24.51 GiB | 56°C / 76.92W |
| Qwen3 4B Instruct 2507 (`Q4_K_M`) | Dense 4B | 2.33 GiB | 4100.05 ± 113.88 | 2957.60 ± 4.64 | **71.91 ± 0.29** | 70.14 | 3.16 GiB | +3.99 GiB | 54°C / 68.55W |
| Nemotron-Edge 4B (`Q4_K_M`) | Dense 4B | 2.64 GiB | 3722.96 ± 86.73 | 3638.24 ± 37.09 | **69.24 ± 0.71** | 68.43 | 3.03 GiB | +3.83 GiB | 56°C / 78.01W |
| Qwen3.5 9B (`Q4_K_M`) | Dense 9B | 5.46 GiB | 2101.67 ± 99.22 | 2005.30 ± 2.94 | **33.47 ± 0.38** | 33.51 | 5.75 GiB | +7.08 GiB | 56°C / 69.10W |

*Source: [`data/gb10-benchmarks.json`](data/gb10-benchmarks.json) and [`data/gb10-benchmarks.csv`](data/gb10-benchmarks.csv). Single-turn `llama-cli` observations live separately in `cliObservations`, and theoretical specs for other GPUs (RTX 4090/5090, M4 Max, H100/B200) live strictly in [`data/hardware-bandwidth-reference.csv`](data/hardware-bandwidth-reference.csv) labeled `theoretical_estimate`.*

---

## Repository Contents & Data Schema

| File | Provenance | Description |
|---|---|---|
| [`data/gguf-validation.json`](data/gguf-validation.json) | Live HF HTTP 206 + GB10 `llama-bench` | Complete JSON for 5-model HTTP 206 Range transfer validation (40-char SHAs) + 7-model GB10 estimated-vs-measured memory accuracy. |
| [`data/gguf-validation.csv`](data/gguf-validation.csv) | Live HF HTTP 206 | Flat CSV of the 5 real Hugging Face GGUF models, commit SHAs, HTTP 206 bytes transferred, parsed headers, and 8K VRAM estimates. |
| [`data/gb10-memory-accuracy.csv`](data/gb10-memory-accuracy.csv) | GB10 `llama-bench` | Flat CSV comparing GGUF Estimator & Catalog formulas against measured GB10 CUDA VMM peak & Host UMA delta across all 7 models. |
| [`data/gb10-benchmarks.json`](data/gb10-benchmarks.json) | GB10 `llama-bench` / `llama-cli` | Structured JSON for all 7 idle-hardware GB10 `llama-bench` models + 2 separate `llama-cli` observations with full provenance fields. |
| [`data/gb10-benchmarks.csv`](data/gb10-benchmarks.csv) | GB10 `llama-bench` | Flat 26-column CSV with `hardware`, `memory_bandwidth_gbps`, `runtime_engine`, `runtime_build`, `cuda_version`, and `measurement_type`. |
| [`data/hardware-bandwidth-reference.csv`](data/hardware-bandwidth-reference.csv) | `theoretical_estimate` | Strictly separated manufacturer memory capacity & bandwidth reference table for 22 GPUs and Apple Silicon Macs (not physically measured here). |
| [`data/models.json`](data/models.json) | Curated Model Specs | 33 curated models (`gqa`, `mla`, `swa`, `hybrid` KV types), 22 hardware specs, 8 weight quantizations, and 4 KV quantizations. |
| [`METHODOLOGY.md`](METHODOLOGY.md) | Documentation | Full formulas, HTTP 206 Range protocol, CUDA vs. UMA distinction, and reproduction instructions. |
| [`tests/verify_datasets.py`](tests/verify_datasets.py) | CI Verification | Automated JSON/CSV parity, non-negative metrics, 40-char SHA, provenance, and leak-prevention validator. |
| [`CITATION.cff`](CITATION.cff) | Citation | CFF v1.2.0 dataset citation metadata (`v1.1.0`). |

### Verify Locally

```bash
python3 tests/verify_datasets.py
```

### Quick Python Example

```python
import pandas as pd

# Load 5-model live HTTP 206 Range validation
http206 = pd.read_csv("data/gguf-validation.csv")
print(http206[["repo_id", "full_size_gib", "total_transferred_kib", "pct_of_full_file_downloaded"]])

# Load 7-model GB10 estimated-vs-measured memory accuracy
acc = pd.read_csv("data/gb10-memory-accuracy.csv")
print(acc[["model", "gguf_estimator_gpu_gib", "measured_cuda_peak_gib", "gguf_vs_cuda_signed_err_pct"]])
```

---

## Interactive Web Tools

This repository publishes the open datasets, empirical validation logs, and CI tests only. For the full interactive client-side VRAM estimator, Hugging Face GGUF header inspector, multi-GPU comparison tables, and validated `ollama` / `vllm` / `llama-server` command generators, visit:

- **[vram.shellnav.com](https://vram.shellnav.com)** — All-Models LLM VRAM Calculator
- **[vram.shellnav.com/gguf-vram-estimator](https://vram.shellnav.com/gguf-vram-estimator)** — Browser-side GGUF Header & Offload Estimator
- **[vram.shellnav.com/gguf-estimator-validation](https://vram.shellnav.com/gguf-estimator-validation)** — Live 5-Model HTTP 206 & 7-Model GB10 Accuracy Validation
- **[vram.shellnav.com/vram-calculator-vs-huggingface-estimate](https://vram.shellnav.com/vram-calculator-vs-huggingface-estimate)** — Objective Comparison vs. `huggingface-estimate` & `oobabooga`
- **[vram.shellnav.com/gb10-small-model-benchmarks](https://vram.shellnav.com/gb10-small-model-benchmarks)** — NVIDIA GB10 7-Model Real Benchmarks
