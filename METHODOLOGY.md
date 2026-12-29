# Methodology & Empirical Provenance (`llm-vram-benchmarks v1.1.0`)

This document specifies how every dataset in [`xiaobaiworld/llm-vram-benchmarks`](https://github.com/xiaobaiworld/llm-vram-benchmarks) is measured, calculated, separated by provenance, and verified in CI.

---

## 1. Strict Provenance Separation Policy

We enforce a hard boundary between three distinct data classes so readers and automated agents never conflate real hardware telemetry with analytical formulas:

| `measurement_type` | Dataset File(s) | Meaning |
|---|---|---|
| `llama-bench` | `data/gb10-benchmarks.json` (`results`), `data/gb10-benchmarks.csv`, `data/gb10-memory-accuracy.csv` | Physically executed on idle NVIDIA DGX Spark GB10 hardware (`llama.cpp b8211-a0ed91a44`, CUDA `13.0`, Driver `580.126.09`, 119 GiB unified LPDDR5X) using repeatable `llama-bench` flags (`-p 512 -n 128 -r 3 -ngl 99` and `-p 2048 -n 128 -r 2 -ngl 99`) with 0.25s `nvidia-smi` + `/proc/meminfo` polling. |
| `llama-cli` | `data/gb10-benchmarks.json` (`cliObservations`) | Single-turn interactive `llama-cli` memory breakdown (`llama_memory_breakdown_print`) and generation speed captured on the same GB10 machine with default large context allocation. Always stored separately from `llama-bench` multi-repetition means. |
| `theoretical_estimate` | `data/hardware-bandwidth-reference.csv` | Manufacturer-published memory capacity and bus bandwidth specifications for 22 consumer, Apple Silicon, and data center GPUs used for bandwidth-bound `Est. tok/s` calculations. **Never mixed with physically benchmarked hardware rows.** |

---

## 2. Two-Stage Bounded HTTP 206 Range GGUF Validation

Published in `data/gguf-validation.json` and `data/gguf-validation.csv` (validated on `2026-12-29`):

1. **Immutable Commit Pinning**: Resolve the Hugging Face branch (`main`) to its exact 40-character commit SHA via `/api/models/{owner}/{repo}/revision/main`, then list files from `/tree/{commit_sha}?recursive=true`. All subsequent Range reads pin to `/resolve/{commit_sha}/{file_path}` so upstream branch updates cannot cause header/size drift.
2. **Stage 1 — Initial `256 KiB` Range Read (`bytes=0-262143`)**:
   - Verifies HTTP `206 Partial Content` and confirms `Content-Range: bytes 0-262143/{total}` matches the pinned tree file size byte-for-byte.
   - Across all 5 tested Hugging Face repositories, core transformer architecture metadata (`block_count`, `embedding_length`, `attention.head_count`, `attention.head_count_kv`, `context_length`) is already present inside the opening `256 KiB` (`0.0006%` to `0.0105%` of total file size).
3. **Stage 2 — Bounded Expansion up to `8 MiB` (`bytes=262144-8388607`)**:
   - Modern LLMs with `128K–152K` vocabularies store `tokenizer.ggml.tokens` (typically `5.66–7.46 MiB` of strings) *before* trailing GGUF keys such as `split.count`.
   - When `headerComplete` is false after `256 KiB` and `split.count` has not yet been seen, the inspector reads up to an `8 MiB` (`8,192 KiB`) hard cap so multi-part split verification (`split.count >= 2`) is proven from the binary header rather than guessed from filenames.
   - Total bytes transferred (`8,192 KiB`) represent only **`0.0197%` to `0.3359%`** of full model weight size (`2.33 GiB` to `39.60 GiB`) — zero multi-GB weight tensors are downloaded.

### Reproducing an HTTP 206 Range Check with `curl`

```bash
# Example: Llama-3.3-70B-Instruct-Q4_K_M.gguf (39.60 GiB) pinned to commit SHA
curl -sSL -D - -r 0-262143 -o /dev/null \
  "https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/b6c5c9f176f3279204034e1d16d393105e95cb88/Llama-3.3-70B-Instruct-Q4_K_M.gguf" \
  | grep -iE '^(HTTP/|content-range:|content-length:)'
# Expected: HTTP/2 206, content-length: 262144, content-range: bytes 0-262143/42520398816
```

---

## 3. Exact VRAM, KV-Cache, and Offload Formulas

All calculations operate strictly in bytes and report binary `GiB` (`1 GiB = 1,073,741,824 bytes`).

### 3.1 Model Weights

- **GGUF Estimator mode (exact file bytes)**: Uses the exact summed byte size across all verified GGUF shards (`totalWeightBytes / 1024^3`), eliminating parametric `bpw` errors on hybrid architectures whose SSM/router tensors stay at higher precision (e.g., `Nemotron-3-Nano 30B-A3B Q4_K_M` is `22.89 GiB` on disk vs `19.32 GiB` naive `4.85 bpw`).
- **Parametric Catalog mode**: `Weights (GiB) = Total_Params × (bpw / 8) / 1024^3`, overridden with exact measured GGUF file size whenever a verified `gb10Measured` entry matches the selected quantization.

### 3.2 KV Cache by Attention Architecture

- **Standard GQA**: `KV_bytes = 2 × layers × kv_heads × head_dim × context × batch × kv_bytes_per_elem`
- **Asymmetric K/V GGUF Header**: `KV_bytes = attention_layers × kv_heads × (key_length + value_length) × context × kv_bytes_per_elem`
- **DeepSeek MLA (with Flash Attention)**: `KV_bytes = layers × (kv_lora_rank + qk_rope_head_dim) × context × batch × kv_bytes_per_elem` (`512 + 64 = 576` dims/layer)
- **Gemma 3 Hybrid SWA (5:1)**: `KV_bytes = 2 × kv_heads × head_dim × (global_layers × context + local_layers × min(context, window)) × batch × kv_bytes_per_elem`
- **Hybrid Mamba / Gated DeltaNet** (`Qwen3.5 9B`, `Nemotron-3-Nano 30B-A3B`, `Nemotron-Edge 4B`): Only full-attention layers allocate token-scaling KV cache (`attention_layers` instead of `total_layers`).

GGML KV quantization block sizes include the 2-byte FP16 scale factor per 32 elements:
- `f16`: `2.0000 B/elem`
- `fp8`: `1.0000 B/elem`
- `q8_0`: `34 / 32 = 1.0625 B/elem` (~46.9% smaller than `f16`)
- `q4_0`: `18 / 32 = 0.5625 B/elem` (~71.9% smaller than `f16`; requires Flash Attention in `llama.cpp`)

### 3.3 Runtime & Compute Graph Overhead (GGUF Estimator)

For full GPU offload (`gpuLayers = blockCount`), `calculateGgufVram` models CUDA/Metal runtime context plus `ggml` compute graph scratchpad as:

```
runtimeOverheadGiB = 0.55 + (gpuWeightsGiB * 0.03) + min(2.5, (embeddingLength * min(context, 32768) * 4 / 1024^3) * (flashAttention ? 0.6 : 1.0))
```

---

## 4. Estimated-vs-Measured Memory Accuracy on NVIDIA GB10

To validate accuracy against real hardware, we compared `calculateGgufVram` (exact GGUF weight bytes, `context = 2048` matching the `llama-bench -p 2048 -n 128` run, `f16` KV cache, Flash Attention enabled, full `-ngl 99` offload) against all 7 physically measured models on NVIDIA DGX Spark GB10 (`data/gb10-memory-accuracy.csv`).

### Distinguishing GPU CUDA VMM Peak vs. Host Unified Memory Delta

On Linux Unified Memory Architecture (UMA) systems like NVIDIA DGX Spark GB10 (`119 GiB` shared LPDDR5X):
- **`measured_cuda_peak_gib`** (`nvidia-smi` CUDA VMM compute allocation) measures the GPU-allocated weights, KV cache, and CUDA compute buffers. This is the apples-to-apples target for a GPU VRAM estimator.
- **`measured_uma_delta_gib`** (`/proc/meminfo MemAvailable` delta) additionally includes host process RSS, `mmap` page cache, tokenizer tables, and CUDA driver host allocations (`+0.80 GiB` to `+1.33 GiB` above CUDA peak; compare the `Host` row in `llama_memory_breakdown_print`).

### Real Error Summary (7 Models, `llama.cpp b8211`, CUDA 13.0)

- **Median Absolute % Error (GGUF Estimator vs. CUDA VMM Peak)**: **`3.92%`** (Mean: `5.16%`)
- **Maximum Absolute % Error**: **`9.39%`** (`Nemotron-Edge 4B` hybrid SSM: estimated `3.31 GiB` vs measured `3.03 GiB`, `+0.28 GiB`)
- **Signed Error Range**: **`+2.62%` to `+9.39%`** — 7 of 7 models are conservatively overestimated by `+0.08 GiB` to `+0.91 GiB`, yielding **zero OOM underestimates**.

---

## 5. Automated CI Verification

Run the dataset integrity and privacy check locally at any time:

```bash
python3 tests/verify_datasets.py
```

The script verifies JSON/CSV row-by-row parity, non-negative metrics, valid 40-character hexadecimal commit SHAs, strict provenance labels (`llama-bench` vs `theoretical_estimate`), and zero leaked private paths, internal IPs, or secrets across all tracked files.
