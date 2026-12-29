#!/usr/bin/env python3
"""Automated integrity, provenance, and leak-prevention checks for llm-vram-benchmarks."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
FORBIDDEN_PATTERNS = [
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "macOS local home path leak"),
    (re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b"), "RFC1918 192.168.* internal IP"),
    (re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "Tailscale/CGNAT 100.* IP"),
    (re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.108\b"), "Internal .108 host IP"),
    (re.compile(r"\blexai\b", re.IGNORECASE), "Internal service name leak"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}"), "Potential secret/token leak"),
]

ALLOWED_GB10_MEASUREMENT_TYPES = {"llama-bench", "llama-cli"}


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def assert_non_negative(value: float, label: str) -> None:
    if not isinstance(value, (int, float)) or value < 0:
        fail(f"Expected non-negative number for {label}, got {value!r}")


def verify_gb10_benchmarks() -> None:
    json_path = DATA / "gb10-benchmarks.json"
    csv_path = DATA / "gb10-benchmarks.csv"
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    with csv_path.open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    results = doc["results"]
    if doc["modelCount"] != len(results) or len(results) != 7:
        fail(f"Expected 7 GB10 benchmark rows, found {len(results)}")
    if len(csv_rows) != len(results):
        fail(f"GB10 CSV row count ({len(csv_rows)}) != JSON count ({len(results)})")

    engine_commit = doc["environment"].get("engineCommit", "")
    if not SHA40_RE.match(engine_commit):
        fail(f"Invalid engineCommit SHA: {engine_commit!r}")

    for j_row, c_row in zip(results, csv_rows):
        if j_row["id"] != c_row["id"]:
            fail(f"GB10 ID mismatch: JSON {j_row['id']} vs CSV {c_row['id']}")
        if j_row.get("measurementType") != "llama-bench" or c_row.get("measurement_type") != "llama-bench":
            fail(f"GB10 benchmark row {j_row['id']} must be labeled measurement_type=llama-bench")
        for field in ("hardware", "runtimeEngine", "runtimeBuild", "cudaVersion"):
            if not j_row.get(field):
                fail(f"Missing provenance field {field} on {j_row['id']}")
        assert_non_negative(j_row["memoryBandwidthGbps"], f"{j_row['id']}.memoryBandwidthGbps")
        for metric in ("fileGib", "pp512Avg", "pp2048Avg", "tg128Avg", "cudaPeakGib", "sysMemDeltaGib", "peakTempC", "peakPowerW"):
            assert_non_negative(j_row[metric], f"{j_row['id']}.{metric}")
        if abs(float(c_row["tg128_avg_toks"]) - j_row["tg128Avg"]) > 1e-6:
            fail(f"tg128 mismatch for {j_row['id']}")
        if abs(float(c_row["cuda_peak_gib"]) - j_row["cudaPeakGib"]) > 1e-6:
            fail(f"cuda_peak_gib mismatch for {j_row['id']}")

    for cli in doc.get("cliObservations", []):
        if cli.get("measurementType") != "llama-cli":
            fail(f"CLI observation {cli.get('id')} must have measurementType=llama-cli")
        assert_non_negative(cli["generationToks"], f"{cli['id']}.generationToks")

    print(f"[PASS] gb10-benchmarks JSON/CSV verified ({len(results)} llama-bench rows + {len(doc.get('cliObservations', []))} llama-cli observations)")


def verify_gguf_validation() -> None:
    val_json = json.loads((DATA / "gguf-validation.json").read_text(encoding="utf-8"))
    with (DATA / "gguf-validation.csv").open(encoding="utf-8") as f:
        p1_csv = list(csv.DictReader(f))
    with (DATA / "gb10-memory-accuracy.csv").open(encoding="utf-8") as f:
        p2_csv = list(csv.DictReader(f))

    p1_json = val_json["http206RangeValidation"]
    p2_json = val_json["gb10MemoryAccuracy"]

    if len(p1_json) != 5 or len(p1_csv) != 5:
        fail(f"Expected 5 HTTP 206 validation rows, got JSON={len(p1_json)}, CSV={len(p1_csv)}")
    if len(p2_json) != 7 or len(p2_csv) != 7:
        fail(f"Expected 7 GB10 accuracy rows, got JSON={len(p2_json)}, CSV={len(p2_csv)}")

    has_split_model = False
    for jr, cr in zip(p1_json, p1_csv):
        if jr["repo_id"] != cr["repo_id"]:
            fail(f"HTTP 206 repo mismatch: {jr['repo_id']} vs {cr['repo_id']}")
        if not SHA40_RE.match(jr["commit_sha"]) or jr["commit_sha"] != cr["commit_sha"]:
            fail(f"Invalid 40-char commit SHA for {jr['repo_id']}: {jr['commit_sha']!r}")
        if jr["http_status_initial"] != 206:
            fail(f"Expected HTTP 206 initial status for {jr['repo_id']}, got {jr['http_status_initial']}")
        if not jr["content_range_matches_tree_size"]:
            fail(f"Content-Range total size verification failed for {jr['repo_id']}")
        if not jr["header_complete"] or jr["confidence"] != "exact":
            fail(f"Expected complete exact header parse for {jr['repo_id']}")
        if jr["split_count_header"] >= 2 and jr["shard_count"] >= 2:
            has_split_model = True
        for k in ("full_size_bytes", "total_transferred_bytes", "pct_of_full_file_downloaded",
                  "layers", "kv_heads", "vocab_size", "est_vram_8k_f16_kv_gib", "est_vram_8k_q8_kv_gib"):
            assert_non_negative(jr[k], f"{jr['repo_id']}.{k}")
        if jr["est_vram_8k_q8_kv_gib"] > jr["est_vram_8k_f16_kv_gib"]:
            fail(f"Q8 KV estimate should not exceed F16 KV estimate for {jr['repo_id']}")

    if not has_split_model:
        fail("Expected at least one verified multi-part split GGUF (split.count >= 2)")

    abs_errors = []
    for jr, cr in zip(p2_json, p2_csv):
        if jr["id"] != cr["id"]:
            fail(f"Accuracy row ID mismatch: {jr['id']} vs {cr['id']}")
        if cr["measurement_type"] not in ALLOWED_GB10_MEASUREMENT_TYPES:
            fail(f"Invalid measurement_type on accuracy row {jr['id']}: {cr['measurement_type']!r}")
        for k in ("file_gib", "measured_cuda_peak_gib", "measured_uma_delta_gib",
                  "gguf_estimator_gpu_gib", "gguf_vs_cuda_abs_err_pct"):
            assert_non_negative(jr[k], f"accuracy.{jr['id']}.{k}")
        abs_errors.append(jr["gguf_vs_cuda_abs_err_pct"])

    sorted_abs = sorted(abs_errors)
    expected_median = sorted_abs[len(sorted_abs) // 2]
    summary = val_json["gb10MemoryAccuracySummary"]["gguf_estimator_vs_cuda_peak"]
    if abs(summary["median_abs_err_pct"] - expected_median) > 0.02:
        fail(f"Median error mismatch: summary={summary['median_abs_err_pct']} vs computed={expected_median}")
    if abs(summary["max_abs_err_pct"] - max(abs_errors)) > 0.02:
        fail(f"Max error mismatch: summary={summary['max_abs_err_pct']} vs computed={max(abs_errors)}")

    print(f"[PASS] gguf-validation JSON/CSV & gb10-memory-accuracy CSV verified (5 HTTP 206 models + 7 GB10 accuracy rows)")


def verify_hardware_reference() -> None:
    models_doc = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
    with (DATA / "hardware-bandwidth-reference.csv").open(encoding="utf-8") as f:
        hw_rows = list(csv.DictReader(f))

    if len(hw_rows) != len(models_doc["hardware"]):
        fail(f"Hardware reference count ({len(hw_rows)}) != models.json hardware count ({len(models_doc['hardware'])})")

    for row in hw_rows:
        if row["measurement_type"] != "theoretical_estimate":
            fail(f"Hardware reference row {row['id']} must have measurement_type=theoretical_estimate, got {row['measurement_type']!r}")
        assert_non_negative(float(row["vram_gb"]), f"hw.{row['id']}.vram_gb")
        assert_non_negative(float(row["memory_bandwidth_gbps"]), f"hw.{row['id']}.memory_bandwidth_gbps")

    print(f"[PASS] hardware-bandwidth-reference.csv verified ({len(hw_rows)} theoretical_estimate specs)")


def verify_no_leaks() -> None:
    text_exts = {".json", ".csv", ".md", ".cff", ".yml", ".yaml", ".py", ".txt"}
    checked = 0
    for path in sorted(ROOT.rglob("*")):
        if ".git" in path.parts or not path.is_file():
            continue
        if path.suffix.lower() not in text_exts and path.name != "LICENSE":
            continue
        # Skip scanning the regex pattern definitions inside this verification script itself
        if path.resolve() == Path(__file__).resolve():
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        checked += 1
        for regex, label in FORBIDDEN_PATTERNS:
            m = regex.search(content)
            if m:
                fail(f"{label} detected in {path.relative_to(ROOT)}: {m.group(0)!r}")
    print(f"[PASS] Security & privacy leak scan clean ({checked} files checked)")


def main() -> None:
    verify_gb10_benchmarks()
    verify_gguf_validation()
    verify_hardware_reference()
    verify_no_leaks()
    print("[ALL CHECKS PASSED]")


if __name__ == "__main__":
    main()
