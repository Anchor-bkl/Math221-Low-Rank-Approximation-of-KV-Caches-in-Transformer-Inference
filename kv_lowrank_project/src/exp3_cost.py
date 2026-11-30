"""Measure cache accuracy, analytical storage, and actual CPU runtime.

All accuracy cases use pretrained tensors from an existing extracted.pt file.
Cache storage excludes model weights and temporary reconstruction/score tensors.
The measured attention pipeline explicitly reconstructs dense caches; compressed
storage alone therefore does not imply faster attention or lower peak memory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .algorithms import Factorization, a1_compress, a2_compress, fit_basis
from .attention import causal_attention, evaluate_approximation
from .common import PALETTE, configure, results_dirs, save_figure, setup_plot_style


LENGTHS = (128, 256, 512)
RANKS = (8, 16, 32)
SHARING = (1.0, 16.0, math.inf)
BUDGETS = (0.25, 0.50)


def storage_accounting(T: int, d: int, rank: int, algorithm: str, sequences: float, bytes_per_entry: int) -> dict[str, float]:
    """Return amortized storage for a K+V pair, including both basis matrices.

    A1 owns two per-sequence bases. A2 shares two bases across N sequences.
    The infinite-N case is the limiting per-sequence storage, not a finite
    deployment. Byte conversions describe hypothetical fp16/fp32 cache storage;
    experiments use the dtype in the extracted artifact (normally fp32).
    """
    if algorithm not in {"A1", "A2"} or T < 1 or d < 1 or not 0 <= rank <= min(T, d):
        raise ValueError("invalid algorithm, matrix dimensions, or rank")
    if sequences < 1 or bytes_per_entry not in {2, 4}:
        raise ValueError("N must be >=1 and bytes_per_entry must be 2 or 4")
    baseline = 2 * T * d
    basis_entries = 2 * rank * d
    basis_per_sequence = basis_entries if algorithm == "A1" else basis_entries / sequences
    entries = 2 * T * rank + basis_per_sequence
    return {
        "baseline_entries_kv": float(baseline),
        "stored_entries_kv_per_sequence": float(entries),
        "coefficient_entries_kv_per_sequence": float(2 * T * rank),
        "basis_entries_kv": float(basis_entries),
        "basis_entries_kv_per_sequence": float(basis_per_sequence),
        "baseline_bytes_kv": float(baseline * bytes_per_entry),
        "stored_bytes_kv_per_sequence": float(entries * bytes_per_entry),
        "storage_ratio": float(entries / baseline),
        "dense_reconstruction_temporary_bytes_kv": float(baseline * bytes_per_entry),
        "dense_score_matrix_bytes": float(T * T * bytes_per_entry),
    }


def budget_rank(T: int, d: int, budget: float, algorithm: str, sequences: float) -> int:
    """Choose the largest integer rank within an amortized per-cache budget."""
    if algorithm not in {"A1", "A2"} or budget < 0 or sequences < 1:
        raise ValueError("invalid algorithm, budget, or number of served sequences")
    denominator = T + d if algorithm == "A1" else T + d / sequences
    rank = min(T, d, math.floor(budget * T * d / denominator))
    # Correct a potential floating-point floor edge without admitting overspend.
    while rank > 0 and rank * denominator > budget * T * d:
        rank -= 1
    while rank < min(T, d) and (rank + 1) * denominator <= budget * T * d:
        rank += 1
    return rank


def _ranks(T: int, d: int) -> list[int]:
    return sorted(set(RANKS) | {
        budget_rank(T, d, budget, method, N)
        for budget in BUDGETS for method in ("A1", "A2") for N in SHARING
    })


def _measure(operation: Callable[[], object], warmups: int, repeats: int) -> dict[str, float]:
    """Time a CPU operation using perf_counter after explicit warm-up calls."""
    for _ in range(warmups):
        operation()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000)
    q25, median, q75 = np.quantile(samples, (0.25, 0.50, 0.75))
    return {
        "median_ms": float(median), "q25_ms": float(q25), "q75_ms": float(q75),
        "iqr_ms": float(q75 - q25), "min_ms": float(min(samples)),
        "repeats": repeats, "warmups": warmups,
    }


def _compress_pair(K: Tensor, V: Tensor, rank: int, method: str, Wk: Tensor, Wv: Tensor) -> tuple[Factorization, Factorization]:
    if method == "A1":
        return a1_compress(K, rank), a1_compress(V, rank)
    return a2_compress(K, Wk[:, :rank]), a2_compress(V, Wv[:, :rank])


def _reconstruct_pair(factors: tuple[Factorization, Factorization]) -> tuple[Tensor, Tensor]:
    return factors[0].reconstruct(), factors[1].reconstruct()


def _pipeline(Q: Tensor, K: Tensor, V: Tensor, rank: int, method: str, Wk: Tensor, Wv: Tensor) -> Tensor:
    Kh, Vh = _reconstruct_pair(_compress_pair(K, V, rank, method, Wk, Wv))
    return causal_attention(Q, Kh, Vh)


def _plot_memory(summary: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2), sharey=True)
    selected = summary[(summary["T"] == 256) & (summary["bytes_per_entry"] == 4)]
    for ax, N, title in zip(axes, SHARING, ("One served sequence (N=1)", "Shared basis across N=16", "Fully amortized basis (N→∞)")):
        subset = selected[selected["served_sequences"] == N]
        for method, color, marker in (("A1", PALETTE[0], "o"), ("A2", PALETTE[1], "s")):
            ranked = subset[(subset["algorithm"] == method) & (subset["comparison"] == "matched_rank")].sort_values("storage_ratio")
            ax.plot(100 * ranked["storage_ratio"], ranked["attn_abs_mean"], marker=marker, color=color, label=f"{method}: ranks 8, 16, 32")
            matched = subset[(subset["algorithm"] == method) & (subset["comparison"] == "matched_storage")]
            ax.scatter(100 * matched["storage_ratio"], matched["attn_abs_mean"], marker="D", s=55, facecolors="white", edgecolors=color, linewidths=1.6, zorder=4, label=f"{method}: budget-matched")
            for _, row in matched.iterrows():
                ax.annotate(
                    f"r={int(row['rank'])}",
                    (100 * row["storage_ratio"], row["attn_abs_mean"]),
                    xytext=(-6, 10) if method == "A1" else (6, -15),
                    ha="right" if method == "A1" else "left",
                    textcoords="offset points", color=color, fontsize=8,
                )
        for budget in BUDGETS:
            ax.axvline(100 * budget, color="0.55", linestyle=":", linewidth=0.9)
        ax.set(title=title, xlabel="Stored K+V entries (% of full cache)")
    axes[0].set_ylabel("Mean causal output L2 error")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("Accuracy versus cache storage · GPT-2, T=256")
    fig.text(0.5, 0.005, "Accuracy averages all held-out sequences and selected heads; dotted lines denote 25% and 50% budgets.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    save_figure(fig, destination)


def _plot_runtime(timings: pd.DataFrame, calibration: pd.DataFrame, destination: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17.4, 4.6))
    stages = (("compression", "SVD / projection", PALETTE[0]), ("reconstruction", "Reconstruct caches", PALETTE[1]), ("dense_attention", "Dense causal attention", PALETTE[2]))
    for ax, T in zip(axes[:3], LENGTHS):
        subset = timings[timings["T"] == T]
        x = np.arange(6)
        labels = [f"{method}\nr={rank}" for rank in RANKS for method in ("A1", "A2")]
        bottom = np.zeros(6)
        for stage, label, color in stages:
            heights = []
            for rank in RANKS:
                for method in ("A1", "A2"):
                    rows = subset[(subset["rank"] == rank) & (subset["algorithm"] == method) & (subset["stage"] == stage)]
                    heights.append(float(rows["median_ms"].mean()))
            ax.bar(x, heights, bottom=bottom, color=color, label=label, width=0.75)
            bottom += np.asarray(heights)
        totals = [float(subset[(subset["rank"] == rank) & (subset["algorithm"] == method) & (subset["stage"] == "online_total")]["median_ms"].mean()) for rank in RANKS for method in ("A1", "A2")]
        ax.plot(x, totals, "ko", markersize=3, label="Measured complete pipeline")
        baseline = float(subset[subset["stage"] == "baseline_attention"]["median_ms"].mean())
        ax.axhline(baseline, color="0.25", linestyle="--", linewidth=1.2, label="Uncompressed attention")
        ax.set_xticks(x, labels, fontsize=8)
        ax.set(title=f"T={T}", ylabel="CPU time (ms)")
    offline = calibration.groupby("head", sort=False)[["median_ms", "iqr_ms"]].mean()
    axes[3].bar(np.arange(len(offline)), offline["median_ms"], color=PALETTE[3], yerr=offline["iqr_ms"] / 2, capsize=3)
    axes[3].set_xticks(np.arange(len(offline)), offline.index, rotation=30, ha="right", fontsize=8)
    axes[3].set(title="A2 offline calibration (K+V)", ylabel="CPU time (ms; separate scale)")
    axes[3].text(0.02, 0.98, "Full basis fitted once;\nreused across ranks and sequences", transform=axes[3].transAxes, va="top", fontsize=8)
    axes[3].set_ylim(top=max(float(offline["median_ms"].max()) * 1.35, 0.001))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Measured CPU costs · mean of case medians, repeated trials")
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    save_figure(fig, destination)


@torch.no_grad()
def run_experiment(data_dir: str | Path = "data", output_dir: str | Path = "results", repeats: int = 15, warmups: int = 3, threads: int = 1, timing_sequences: int = 1, seed: int = 221) -> pd.DataFrame:
    """Run accuracy on all held-out cases and repeated CPU stage measurements.

    Timing uses the first timing_sequences held-out examples for every head.
    Accuracy uses every held-out sequence. Per-case timings retain median and
    IQR; aggregate timings are the mean of per-case medians, not a pooled median.
    """
    if repeats < 1 or warmups < 0 or timing_sequences < 1:
        raise ValueError("repeats and timing_sequences must be positive; warmups nonnegative")
    configure(seed, threads)
    setup_plot_style()
    artifact_path = Path(data_dir) / "extracted.pt"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Run src.gpt2_extract first; real pretrained artifact required: {artifact_path}")
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    test = artifact["test"]
    calibration = artifact["calibration"]
    if not test:
        raise ValueError("extraction artifact contains no held-out data")
    heads = list(test[0])
    if any(set(case) != set(heads) for case in test):
        raise ValueError("all held-out sequences must contain identical selected heads")
    d = test[0][heads[0]]["k"].shape[1]
    if d != 64:
        raise ValueError(f"Expected GPT-2-small head dimension 64, received {d}")
    if any(case[head]["k"].shape[0] < max(LENGTHS) for case in test for head in heads):
        raise ValueError("all held-out sequences must have at least 512 extracted tokens")
    figures, tables = results_dirs(output_dir)
    bases: dict[str, tuple[Tensor, Tensor]] = {}
    calibration_rows: list[dict] = []
    for head in heads:
        Kcal, Vcal = calibration[head]["k"], calibration[head]["v"]
        def calibrate() -> tuple[Tensor, Tensor]:
            return fit_basis(Kcal, d), fit_basis(Vcal, d)
        bases[head] = calibrate()
        row = {"head": head, "stage": "offline_full_basis_svd_kv", "calibration_tokens": len(Kcal), "d": d, "dtype": str(Kcal.dtype), **_measure(calibrate, warmups, repeats)}
        calibration_rows.append(row)
        print(f"Calibration timing: {head}, {row['median_ms']:.3f} ms", flush=True)
    accuracy_rows: list[dict] = []
    timing_rows: list[dict] = []
    max_tightness = 0.0
    for sequence_index, sequence in enumerate(test):
        for head in heads:
            Wk, Wv = bases[head]
            for T in LENGTHS:
                Q, K, V = (sequence[head][key][:T] for key in ("q", "k", "v"))
                # Reuse a full factorization to evaluate nested oracle ranks;
                # runtime below measures the actual per-sequence SVD separately.
                full_k, full_v = a1_compress(K, d), a1_compress(V, d)
                case = {"sequence": sequence_index, "head": head, "T": T, "d": d, "dtype": str(Q.dtype)}
                if sequence_index < timing_sequences:
                    timing_rows.append({**case, "algorithm": "baseline", "rank": d, "stage": "baseline_attention", **_measure(lambda: causal_attention(Q, K, V), warmups, repeats)})
                for rank in _ranks(T, d):
                    # Rank-specific basis packing is offline. Timed projection
                    # uses the same compact d-by-r storage counted analytically.
                    Wkr = Wk[:, :rank].contiguous()
                    Wvr = Wv[:, :rank].contiguous()
                    for method in ("A1", "A2"):
                        if method == "A1":
                            # Match the compact rank-r layouts returned by the
                            # actual a1_compress pipeline before stage timing.
                            factors = (
                                Factorization(full_k.coefficients[:, :rank].contiguous(), full_k.basis[:, :rank].contiguous()),
                                Factorization(full_v.coefficients[:, :rank].contiguous(), full_v.basis[:, :rank].contiguous()),
                            )
                        else:
                            factors = _compress_pair(K, V, rank, method, Wkr, Wvr)
                        Kh, Vh = _reconstruct_pair(factors)
                        metrics = evaluate_approximation(Q, K, V, Kh, Vh)
                        if metrics["tightness_max"] > 1 + 1e-6 or not np.isfinite(metrics["tightness_max"]):
                            raise AssertionError(f"Bound violation: {case}, {method}, r={rank}, {metrics}")
                        max_tightness = max(max_tightness, metrics["tightness_max"])
                        accuracy_rows.append({**case, "algorithm": method, "rank": rank, **metrics})
                        if sequence_index < timing_sequences:
                            operations = {
                                "compression": lambda: _compress_pair(K, V, rank, method, Wkr, Wvr),
                                "reconstruction": lambda: _reconstruct_pair(factors),
                                "dense_attention": lambda: causal_attention(Q, Kh, Vh),
                                "reconstruction_attention": lambda: causal_attention(Q, *_reconstruct_pair(factors)),
                                "online_total": lambda: _pipeline(Q, K, V, rank, method, Wkr, Wvr),
                            }
                            for stage, operation in operations.items():
                                timing_rows.append({**case, "algorithm": method, "rank": rank, "stage": stage, **_measure(operation, warmups, repeats)})
            print(f"Cost cases complete: sequence {sequence_index + 1}/{len(test)}, {head}", flush=True)
    accuracy_df = pd.DataFrame(accuracy_rows)
    timings_df = pd.DataFrame(timing_rows)
    calibration_df = pd.DataFrame(calibration_rows)
    accuracy_df.to_csv(tables / "exp3_cost_accuracy_cases.csv", index=False)
    timings_df.to_csv(tables / "exp3_cost_runtime_cases.csv", index=False)
    calibration_df.to_csv(tables / "exp3_cost_calibration_runtime.csv", index=False)
    summary_rows = []
    for T in LENGTHS:
        for N in SHARING:
            for byte_count in (2, 4):
                comparisons = [("matched_rank", rank, math.nan) for rank in RANKS] + [("matched_storage", None, budget) for budget in BUDGETS]
                for comparison, fixed_rank, budget in comparisons:
                    for method in ("A1", "A2"):
                        rank = fixed_rank if fixed_rank is not None else budget_rank(T, d, budget, method, N)
                        cases = accuracy_df[(accuracy_df["T"] == T) & (accuracy_df["rank"] == rank) & (accuracy_df["algorithm"] == method)]
                        timing_cases = timings_df[(timings_df["T"] == T) & (timings_df["rank"] == rank) & (timings_df["algorithm"] == method)]
                        row = {
                            "T": T, "d": d, "algorithm": method, "comparison": comparison,
                            "rank": rank, "rank_fraction": rank / d, "budget_fraction": budget,
                            "served_sequences": N, "bytes_per_entry": byte_count,
                            "accuracy_cases": len(cases), "timing_cases": len(timing_cases[timing_cases["stage"] == "online_total"]),
                            **storage_accounting(T, d, rank, method, N, byte_count),
                        }
                        for metric in ("k_rel_fro", "v_rel_fro", "k_max_row", "v_max_row", "attn_abs_mean", "attn_rel_mean", "bound_mean", "tightness_mean"):
                            row[metric] = float(cases[metric].mean())
                            row[f"{metric}_std_across_cases"] = float(cases[metric].std(ddof=0))
                        for metric in ("attn_abs_max", "attn_rel_max", "bound_max", "tightness_max"):
                            row[metric] = float(cases[metric].max())
                        for stage in ("compression", "reconstruction", "dense_attention", "reconstruction_attention", "online_total"):
                            stage_cases = timing_cases[timing_cases["stage"] == stage]
                            row[f"{stage}_ms"] = float(stage_cases["median_ms"].mean())
                            row[f"{stage}_iqr_ms"] = float(stage_cases["iqr_ms"].mean())
                        row["stage_sum_ms"] = row["compression_ms"] + row["reconstruction_ms"] + row["dense_attention_ms"]
                        row["baseline_attention_ms"] = float(timings_df[(timings_df["T"] == T) & (timings_df["stage"] == "baseline_attention")]["median_ms"].mean())
                        row["online_speedup_vs_baseline"] = row["baseline_attention_ms"] / row["online_total_ms"]
                        row["offline_calibration_ms"] = float(calibration_df["median_ms"].mean()) if method == "A2" else 0.0
                        row["offline_calibration_amortized_ms"] = row["offline_calibration_ms"] / N
                        row["total_with_amortized_calibration_ms"] = row["online_total_ms"] + row["offline_calibration_amortized_ms"]
                        row["runtime_aggregation"] = "mean of per-case medians; IQR is mean of per-case IQRs"
                        row["runtime_dtype"] = str(test[0][heads[0]]["q"].dtype)
                        row["storage_dtype_is_hypothetical"] = True
                        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(tables / "exp3_cost_summary.csv", index=False)
    _plot_memory(summary, figures / "fig3a_accuracy_vs_memory.png")
    _plot_runtime(timings_df, calibration_df, figures / "fig3b_cpu_runtime_breakdown.png")
    audit = {
        "artifact": str(artifact_path.resolve()),
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "torch_version": torch.__version__, "platform": platform.platform(),
        "seed": seed, "threads": threads, "repeats": repeats, "warmups": warmups,
        "accuracy_sequences": len(test), "timing_sequences": min(timing_sequences, len(test)),
        "heads": heads, "accuracy_cases": len(accuracy_df), "timing_case_stages": len(timings_df),
        "maximum_per_step_tightness": max_tightness,
        "bound_check": "Every evaluated time step must have actual/bound <= 1+1e-6.",
        "timing_reduction": "Within-case median and IQR; figures and summary average per-case statistics.",
        "memory_scope": "K+V coefficients and bases only; excludes model weights, inputs, Q, dense reconstruction and attention temporaries. The separately reported T*T score storage excludes softmax/mask/additional workspaces and is not a peak-memory measurement.",
        "storage_dtype": "fp16 and fp32 are analytical byte conversions, not quantization experiments; accuracy and timings use artifact dtype.",
        "a2_calibration": "One full right-singular basis per K/V/head, sliced for each rank; repeated calibration only for profiling. Shared across served sequences.",
        "attention_implementation": "Reconstruct both dense caches then compute dense causal attention. No factorized kernel or speedup assumed.",
    }
    (tables / "exp3_cost_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Experiment 3 complete: {len(summary)} summary rows; max bound ratio={max_tightness:.6g}", flush=True)
    return summary


def main() -> None:
    """Parse reproducible experiment settings and run the cost comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timing-sequences", type=int, default=1)
    parser.add_argument("--seed", type=int, default=221)
    args = parser.parse_args()
    run_experiment(**vars(args))


if __name__ == "__main__":
    main()
