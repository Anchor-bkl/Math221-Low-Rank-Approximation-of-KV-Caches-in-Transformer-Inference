"""Build an auditable English report from completed experiment artifacts.

This module reads existing results; it never reruns extraction or experiments.
Run ``python -m src.report_results --output-dir results --data-dir data``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    """Hash a file without retaining its entire contents in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    """Make strict JSON, preserving infinite sequence sharing explicitly."""
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return "infinity" if value == math.inf else "-infinity" if value == -math.inf else None
    return value


def write_json(path: Path, value: dict) -> None:
    """Write portable, readable JSON without nonstandard NaN tokens."""
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small table without requiring the optional tabulate package."""
    def fmt(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            return "infinity" if value == math.inf else "" if math.isnan(value) else f"{value:.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines.extend("| " + " | ".join(fmt(item) for item in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def record(frame: pd.DataFrame) -> list[dict]:
    """Convert a result table into JSON-ready named records."""
    return clean(frame.to_dict(orient="records"))


def build_report(output_dir: str | Path = "results", data_dir: str | Path = "data") -> dict:
    """Validate inputs, summarize findings, and inventory reproducibility data."""
    output, data = Path(output_dir).resolve(), Path(data_dir).resolve()
    tables = output / "tables"
    syn = pd.read_csv(tables / "exp1_synthetic_summary.csv")
    real = pd.read_csv(tables / "exp2_gpt2_summary.csv")
    spectra = pd.read_csv(tables / "exp2_gpt2_spectra.csv")
    steps = pd.read_csv(tables / "exp2_gpt2_per_step_bounds.csv.gz")
    cost = pd.read_csv(tables / "exp3_cost_summary.csv")
    runtime = pd.read_csv(tables / "exp3_cost_runtime_cases.csv")
    extraction = json.loads((data / "extraction_metadata.json").read_text())
    cost_audit = json.loads((tables / "exp3_cost_audit.json").read_text())
    synthetic_metadata = json.loads((tables / "exp1_synthetic_metadata.json").read_text())
    pipeline_test_log = output / "logs" / "04_sanity_after_extraction.log"
    test_log_path = pipeline_test_log if pipeline_test_log.exists() else output / "logs" / "tests.log"
    test_log = test_log_path.read_text(encoding="utf-8")
    matched_tests = re.findall(r"(\d+) passed(?:, ([^\n]+))?", test_log)
    if not matched_tests:
        raise ValueError("The test log contains no successful pytest summary")
    if re.search(r"\b[1-9]\d* failed\b|\bERROR collecting\b", test_log):
        raise ValueError("The test log records a failing test run")
    if real["bound_violations"].sum() != 0:
        raise ValueError("Experiment 2 records bound violations")
    violations = int((steps["actual"] > steps["bound"] + 1e-5).sum())
    if violations or float(steps["tightness"].max()) > 1 + 1e-6:
        raise ValueError("The per-step bound audit failed")
    if int(real["bound_steps_checked"].sum()) != len(steps):
        raise ValueError("Per-step and summary bound-check counts differ")

    syn16 = syn[(syn["study"] == "decay") & (syn["rank"] == 16)][
        ["spectrum", "k_rel_fro", "v_rel_fro", "attn_abs_mean", "attn_abs_max"]]
    outlier = syn[syn["study"] == "outlier"][["residual_distribution", "v_rel_fro", "v_max_row", "attn_abs_max"]]
    energy = spectra[(spectra["split"] == "test") & (spectra["component"] == 16)].groupby(
        ["layer_head", "cache"], as_index=False)["cumulative_energy"].mean()
    spectrum_lengths = sorted(spectra.loc[spectra["split"] == "test", "T"].unique().tolist())
    selected = real[(real["T"] == 256) & (real["rank"] == 16)]
    both = selected[selected["mode"] == "both"]
    metrics = ["k_rel_fro", "v_rel_fro", "attn_abs_mean", "attn_rel_mean"]
    aggregated = both.groupby("algorithm", as_index=False)[metrics].mean()
    algorithm_means = aggregated.set_index("algorithm")
    aggregate_gap = {"A2_minus_A1_mean_absolute_error": float(algorithm_means.loc["A2", "attn_abs_mean"] - algorithm_means.loc["A1", "attn_abs_mean"]),
                     "A2_over_A1_mean_absolute_error": float(algorithm_means.loc["A2", "attn_abs_mean"] / algorithm_means.loc["A1", "attn_abs_mean"])}
    by_head = both.groupby(["layer_head", "algorithm"], as_index=False)["attn_abs_mean"].mean()
    pivot = by_head.pivot(index="layer_head", columns="algorithm", values="attn_abs_mean")
    pivot["A2_minus_A1"] = pivot["A2"] - pivot["A1"]
    gaps = pivot.reset_index()
    sensitivity = selected.groupby(["algorithm", "mode"], as_index=False)[["attn_abs_mean", "attn_rel_mean"]].mean()
    first_v = steps[(steps["step"] == 1) & (steps["mode"] == "V-only")]
    bound_stats = {"steps_checked": len(steps), "violations": violations,
                   "mean_tightness": float(steps["tightness"].mean()),
                   "maximum_tightness": float(steps["tightness"].max()),
                   "first_token_v_only_cases": len(first_v),
                   "first_token_v_only_tight_cases": int(np.isclose(first_v["actual"], first_v["bound"], atol=1e-10, rtol=1e-10).sum())}
    cost16 = cost[(cost["T"] == 256) & (cost["rank"] == 16) & (cost["comparison"] == "matched_rank") &
                  (cost["served_sequences"] == 16) & (cost["bytes_per_entry"] == 4)]
    cost_columns = ["algorithm", "storage_ratio", "stored_bytes_kv_per_sequence", "compression_ms", "compression_iqr_ms",
                    "online_total_ms", "online_total_iqr_ms", "baseline_attention_ms", "attn_abs_mean"]
    cost_summary = cost16[cost_columns]
    baseline = runtime[(runtime["T"] == 256) & (runtime["algorithm"] == "baseline") &
                       (runtime["stage"] == "baseline_attention")]
    baseline_stats = {"cases": len(baseline), "mean_of_case_medians_ms": float(baseline["median_ms"].mean()),
                      "mean_of_case_iqrs_ms": float(baseline["iqr_ms"].mean())}
    storage = cost[(cost["T"] == 256) & (cost["comparison"] == "matched_storage") &
                   (cost["bytes_per_entry"] == 4)][["served_sequences", "budget_fraction", "algorithm", "rank",
                                                        "storage_ratio", "attn_abs_mean", "online_total_ms"]].sort_values(
                                                            ["served_sequences", "budget_fraction", "algorithm"])
    storage16 = storage[storage["served_sequences"] == 16]
    limitations = [
        "Five held-out sequences and four selected heads from the same Austen corpus are a limited sample; disjoint calibration/test spans do not establish cross-domain generalization.",
        "A1 uses the entire sequence as an offline oracle; A2 uses a fixed, reusable basis calibrated on separate sequences.",
        "Eckart-Young optimality concerns cache Frobenius error, not attention-output error. A1 need not win on attention for every head.",
        "No perplexity, generated-text quality, end-to-end generation latency, or decode throughput was measured.",
        "Runtime reconstructs dense K/V before dense causal attention. It is not a compressed-attention kernel benchmark.",
        "Memory ratios count K/V coefficients and bases only, excluding model weights and dense attention temporaries; fp16/fp32 byte conversions are analytical, not quantization tests.",
        "Timing statistics average per-case medians and per-case IQRs; the reported IQR is not a pooled confidence interval.",
        "Lengths are nested prefixes of the same held-out sequences, so length-specific cases are not independent samples.",
    ]
    timestamp = datetime.now(timezone.utc)
    findings = {"generated_at_utc": timestamp.isoformat(), "tests_passed": int(matched_tests[-1][0]),
                "synthetic_rank16": record(syn16), "synthetic_outlier": record(outlier),
                "test_spectrum_energy_rank16": record(energy), "test_spectrum_lengths": spectrum_lengths,
                "gpt2_T256_rank16_both": record(aggregated), "gpt2_T256_rank16_head_gaps": record(gaps),
                "gpt2_T256_rank16_aggregate_gap": aggregate_gap,
                "gpt2_T256_rank16_sensitivity": record(sensitivity), "gpt2_bound_audit": bound_stats,
                "cost_T256_rank16_N16_fp32": record(cost_summary), "baseline_T256": baseline_stats,
                "matched_storage_T256_fp32": record(storage), "limitations": limitations}
    write_json(output / "key_findings.json", findings)

    figures = sorted((output / "figures").glob("*.png"))
    sections = ["# KV low-rank compression: measured results", "",
        f"Generated {timestamp.isoformat()} (local calendar date {timestamp.astimezone(ZoneInfo('America/New_York')).date()}, America/New_York).", "",
        f"Sanity checks: **{findings['tests_passed']} passed**, including real pretrained GPT-2 cache checks. "
        f"Experiment 2 contains {len(real):,} summary cases and {len(steps):,} audited causal time steps; bound violations: **{violations}**.", "",
        "## Synthetic study", "", "At rank 16 with fixed isotropic query norm 8:", "", markdown_table(syn16), "",
        "The outlier comparison holds residual Frobenius energy fixed. A deliberately concentrated first-token value residual produces a large causal-output spike; it is an engineered worst case, not a typical-data claim.",
        "", markdown_table(outlier), "",
        "## GPT-2 cache spectra and accuracy", "",
        f"Rank-16 cumulative singular-value energy, averaged across held-out sequences at T={spectrum_lengths}:", "", markdown_table(energy), "",
        "Both caches compressed, T=256 and rank=16; unweighted mean over the selected heads and held-out sequences:", "", markdown_table(aggregated), "",
        f"Aggregate A2−A1 mean absolute attention-error gap: {aggregate_gap['A2_minus_A1_mean_absolute_error']:.6g}; A2/A1 ratio: {aggregate_gap['A2_over_A1_mean_absolute_error']:.6g}.", "",
        "Attention-output gaps by head (positive A2−A1 means A1 has lower mean absolute attention error):", "", markdown_table(gaps), "",
        "A1 minimizes Frobenius reconstruction error at a fixed rank, but does not necessarily minimize attention-output error; use the signed per-head gaps to see the exceptions.", "",
        "Compression sensitivity at T=256 and rank=16:", "", markdown_table(sensitivity), "",
        f"Across all {len(steps):,} audited steps, mean per-step actual/bound is {bound_stats['mean_tightness']:.6g} and maximum is {bound_stats['maximum_tightness']:.6g}. "
        f"For V-only compression at the first token, {bound_stats['first_token_v_only_tight_cases']}/{bound_stats['first_token_v_only_cases']} cases attain the bound within numerical tolerance: the attention distribution contains one token.", "",
        "## Memory and CPU trade-off", "",
        "T=256, rank=16, N=16 served sequences, analytical fp32 cache storage. Times are milliseconds; each reported median/IQR is averaged over the per-head timing cases:", "", markdown_table(cost_summary), "",
        f"Uncompressed baseline: {baseline_stats['mean_of_case_medians_ms']:.6g} ms (mean of {baseline_stats['cases']} case medians), "
        f"mean within-case IQR {baseline_stats['mean_of_case_iqrs_ms']:.6g} ms. Offline calibration is separately reported in exp3_cost_calibration_runtime.csv.", "",
        "Matched storage at 25% and 50% budgets, T=256, N=16, fp32:", "", markdown_table(storage16), "",
        "The JSON and cost CSV additionally include N=1 and infinite-N sharing limits. Budget-fitting ranks are integers; achieved storage can be below the target budget.", "",
        "## Scope and limitations", "", *[f"- {item}" for item in limitations], "",
        "## Figures", "", "All figures are saved at 300 DPI. Exact absolute paths:", "",
        *[f"- `{path.resolve()}`" for path in figures], "",
        "Reproducibility details, package versions, source/artifact hashes, image dimensions, and corpus/model provenance are in run_manifest.json. Machine-readable numerical findings are in key_findings.json.", ""]
    (output / "RESULTS.md").write_text("\n".join(sections), encoding="utf-8")

    versions = {}
    for package in ("numpy", "torch", "transformers", "datasets", "matplotlib", "pandas", "pytest", "safetensors", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    sources = sorted(set((PROJECT_ROOT / "src").glob("*.py")) | set((PROJECT_ROOT / "tests").rglob("*.py")) |
                     set(PROJECT_ROOT.glob("*.py")) | set(PROJECT_ROOT.glob("*.sh")))
    artifact_inventory = []
    for path in sorted(output.rglob("*")):
        # Runner logs can still change while this child executes.
        if not path.is_file() or path.suffix == ".log" or path.name in {"run_manifest.json", "pipeline_manifest.json"}:
            continue
        artifact_inventory.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)})
    image_inventory = []
    for path in figures:
        with Image.open(path) as image:
            image_inventory.append({"path": str(path), "width_pixels": image.width,
                                    "height_pixels": image.height, "dpi": image.info.get("dpi")})
    row_counts = {}
    for path in sorted(tables.glob("*.csv*")):
        row_counts[path.name] = sum(len(chunk) for chunk in pd.read_csv(path, chunksize=100000))
    artifact_path = Path(cost_audit.get("artifact", str(data / "extracted.pt")))
    manifest = {"generated_at_utc": timestamp.isoformat(), "local_calendar_date": str(timestamp.astimezone(ZoneInfo("America/New_York")).date()),
                "local_timezone": "America/New_York", "python": sys.version, "python_executable": sys.executable,
                "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
                "logical_cpu_count": os.cpu_count(), "packages": versions,
                "synthetic_settings": synthetic_metadata, "cost_settings": cost_audit,
                "extraction_metadata": extraction,
                "extracted_artifact": {"path": str(artifact_path.resolve()), "sha256": sha256(artifact_path), "bytes": artifact_path.stat().st_size},
                "test_result": {"passed": findings["tests_passed"], "log": str(test_log_path), "log_sha256": sha256(test_log_path), "actual_log_text": test_log},
                "source_files": [{"path": str(path.resolve()), "sha256": sha256(path)} for path in sources],
                "artifacts": artifact_inventory, "table_row_counts": row_counts, "figures": image_inventory,
                "manifest_notes": "Artifact hashes exclude this manifest, pipeline_manifest.json, and live runner logs. The completed test log is hashed separately. Existing pipeline_manifest.json is preserved."}
    write_json(output / "run_manifest.json", manifest)
    print(f"Wrote {output / 'RESULTS.md'}, key_findings.json, and run_manifest.json")
    return findings


def main() -> None:
    """Parse report locations and summarize completed experimental outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    build_report(args.output_dir, args.data_dir)


if __name__ == "__main__":
    main()
