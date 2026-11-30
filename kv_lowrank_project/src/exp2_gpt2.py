"""Experiment 2: oracle versus calibrated compression of real GPT-2 caches."""
from __future__ import annotations

import argparse
import gzip
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .algorithms import a1_compress, a2_compress, fit_basis
from .attention import attention_error_details, evaluate_approximation
from .common import configure, results_dirs, save_figure, setup_plot_style
from .gpt2_extract import add_extraction_arguments, extract_or_load, extraction_kwargs


def _spectra(artifact: dict) -> pd.DataFrame:
    rows = []
    for key in artifact["calibration"]:
        for split, sequences in (("calibration", [artifact["calibration"]]), ("test", artifact["test"])):
            for sequence, sample in enumerate(sequences):
                for cache in ("k", "v"):
                    x = sample[key][cache].double()
                    s = torch.linalg.svdvals(x)
                    normalized, energy = s / s[0], s.square().cumsum(0) / s.square().sum()
                    for j in range(len(s)):
                        rows.append(dict(layer_head=key, split=split, sequence=sequence, cache=cache.upper(),
                                         T=len(x), component=j + 1, singular_value=float(s[j]),
                                         normalized_singular_value=float(normalized[j]), cumulative_energy=float(energy[j])))
    return pd.DataFrame(rows)


def _figures(summary: pd.DataFrame, spectra: pd.DataFrame, figure_dir: Path, scatter: list[dict]) -> None:
    keys = list(summary.layer_head.unique())
    fig, axes = plt.subplots(len(keys), 2, figsize=(11, 2.8 * len(keys)), squeeze=False, constrained_layout=True)
    for row, key in enumerate(keys):
        for cache in ("K", "V"):
            data = spectra[(spectra.layer_head == key) & (spectra.split == "test") & (spectra.cache == cache)]
            grouped = data.groupby("component").mean(numeric_only=True)
            axes[row, 0].semilogy(grouped.index, grouped.normalized_singular_value, label=cache)
            axes[row, 1].plot(grouped.index, grouped.cumulative_energy, label=cache)
        axes[row, 0].set(title=f"{key}: normalized singular values", ylabel=r"$\sigma_j/\sigma_1$", xlabel="Component j")
        axes[row, 1].set(title=f"{key}: cumulative squared singular values", ylabel="Fraction of energy", xlabel="Retained rank", ylim=(0, 1.03))
        for ax in axes[row]:
            ax.legend(loc="best")
    fig.suptitle("GPT-2 K versus V spectra | mean over held-out 512-token sequences" if summary["T"].max() == 512 else "GPT-2 K versus V spectra | mean over held-out sequences")
    save_figure(fig, figure_dir / "fig2a_gpt2_kv_spectra.png")

    selected_length = 256 if 256 in summary["T"].unique() else int(summary["T"].max())
    selected = summary[(summary["T"] == selected_length) & (summary["mode"] == "both")].copy()
    selected["max_cache_row"] = selected[["k_max_row", "v_max_row"]].max(axis=1)
    metrics = [("k_rel_fro", "K relative Frobenius error"), ("v_rel_fro", "V relative Frobenius error"),
               ("max_cache_row", "Max row error across K and V"), ("attn_abs_mean", "Mean attention-output error")]
    fig, axes = plt.subplots(len(keys), 4, figsize=(16, 2.6 * len(keys)), squeeze=False, constrained_layout=True)
    for row, key in enumerate(keys):
        for col, (metric, label) in enumerate(metrics):
            for algorithm, marker in (("A1", "o"), ("A2", "s")):
                data = selected[(selected.layer_head == key) & (selected.algorithm == algorithm)].groupby("rank")[metric].mean()
                axes[row, col].plot(data.index, data.values, marker=marker, label=algorithm)
            axes[row, col].set(title=f"{key}: {label}", xlabel="Rank r", ylabel="Error")
            axes[row, col].legend()
    fig.suptitle(f"GPT-2 rank versus error | both caches compressed | T={selected_length} | held-out mean")
    save_figure(fig, figure_dir / "fig2b_gpt2_rank_vs_error.png")

    cols = min(2, len(keys)); nrows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(12, 4 * nrows), squeeze=False, constrained_layout=True)
    colors = {"K-only": "#0072B2", "V-only": "#D55E00", "both": "#009E73"}
    for ax, key in zip(axes.flat, keys):
        for mode in ("K-only", "V-only", "both"):
            for algorithm, linestyle in (("A1", "-"), ("A2", "--")):
                data = summary[(summary.layer_head == key) & (summary["T"] == selected_length) &
                               (summary["mode"] == mode) & (summary.algorithm == algorithm)].groupby("rank").attn_abs_mean.mean()
                ax.plot(data.index, data.values, marker="o", linestyle=linestyle, color=colors[mode], label=f"{algorithm}: {mode}")
        ax.set(title=key, xlabel="Rank r", ylabel="Mean absolute attention-output error")
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(keys):]: ax.set_visible(False)
    fig.suptitle(f"GPT-2 K versus V compression sensitivity | T={selected_length}")
    save_figure(fig, figure_dir / "fig2c_gpt2_k_vs_v_sensitivity.png")

    fig, axes = plt.subplots(nrows, cols, figsize=(11, 4.3 * nrows), squeeze=False, constrained_layout=True)
    points = pd.DataFrame(scatter)
    for ax, key in zip(axes.flat, keys):
        data = points[points.layer_head == key]
        for algorithm in ("A1", "A2"):
            subset = data[data.algorithm == algorithm]
            ax.scatter(subset.bound, subset.actual, s=7, alpha=0.3, label=algorithm, rasterized=True)
        lower = max(float(min(data.bound.min(), data.actual.min())), 1e-10)
        upper = float(max(data.bound.max(), data.actual.max())) * 1.1
        ax.plot([lower, upper], [lower, upper], "k--", linewidth=1, label="Actual = bound")
        ax.set(xscale="log", yscale="log", xlim=(lower, upper), ylim=(lower, upper), title=key,
               xlabel="Theoretical upper bound at step t", ylabel="Measured absolute error at step t")
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(keys):]: ax.set_visible(False)
    fig.suptitle(f"GPT-2 per-step bound validity | both caches | T={selected_length} | all tested ranks")
    save_figure(fig, figure_dir / "fig2d_gpt2_bound_vs_actual.png")


def run_experiment(artifact: dict, output_dir: str | Path = "results", ranks: tuple[int, ...] = (8, 16, 32),
                   lengths: tuple[int, ...] = (128, 256, 512)) -> pd.DataFrame:
    """Evaluate every layer/head, held-out sequence, length, rank, mode, and step."""
    setup_plot_style()
    figure_dir, table_dir = results_dirs(output_dir)
    available = min(len(next(iter(sample.values()))["q"]) for sample in artifact["test"])
    if any(t > available or t < 1 for t in lengths):
        raise ValueError(f"Evaluation lengths must be positive and at most {available}")
    spectra = _spectra(artifact)
    spectra.to_csv(table_dir / "exp2_gpt2_spectra.csv", index=False)
    basis = {key: {cache: fit_basis(x[cache].double(), max(ranks)) for cache in ("k", "v")}
             for key, x in artifact["calibration"].items()}
    rows, scatter = [], []
    selected_length = 256 if 256 in lengths else max(lengths)
    step_path = table_dir / "exp2_gpt2_per_step_bounds.csv.gz"
    with gzip.open(step_path, "wt", newline="") as stream:
        fieldnames = ["layer_head", "sequence", "T", "rank", "algorithm", "mode", "step", "actual", "bound", "relative", "tightness"]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for sequence, sample in enumerate(artifact["test"]):
            for key, qkv in sample.items():
                layer, head = (int(part[1:]) for part in key.split("_"))
                for length in lengths:
                    q, k, v = (qkv[name][:length].double() for name in ("q", "k", "v"))
                    for rank in ranks:
                        for algorithm in ("A1", "A2"):
                            khat = (a1_compress(k, rank) if algorithm == "A1" else a2_compress(k, basis[key]["k"][:, :rank])).reconstruct()
                            vhat = (a1_compress(v, rank) if algorithm == "A1" else a2_compress(v, basis[key]["v"][:, :rank])).reconstruct()
                            for mode in ("K-only", "V-only", "both"):
                                ka, va = (k if mode == "V-only" else khat), (v if mode == "K-only" else vhat)
                                identifiers = dict(layer_head=key, sequence=sequence, T=length, rank=rank, algorithm=algorithm, mode=mode)
                                details = attention_error_details(q, k, v, ka, va)
                                # Validate ALL t, not just an aggregate or plotted sample.
                                assert bool(torch.all(details["actual"] <= details["bound"] + 1e-5)), identifiers
                                assert bool(torch.all(details["tightness"] <= 1 + 1e-6)), identifiers
                                metrics = evaluate_approximation(q, k, v, ka, va)
                                rows.append({**identifiers, "layer": layer, "head": head, **metrics,
                                             "bound_steps_checked": length, "bound_violations": 0, "evaluation_dtype": "float64"})
                                detail_lists = {name: values.tolist() for name, values in details.items()}
                                for t in range(length):
                                    point = {**identifiers, "step": t + 1, **{name: values[t] for name, values in detail_lists.items()}}
                                    writer.writerow(point)
                                    if length == selected_length and mode == "both":
                                        scatter.append(point)
            print(f"GPT-2 evaluation: completed held-out sequence {sequence + 1}/{len(artifact['test'])}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(table_dir / "exp2_gpt2_summary.csv", index=False)
    _figures(summary, spectra, figure_dir, scatter)
    print(f"Validated {int(summary.bound_steps_checked.sum()):,} per-step bounds; maximum tightness={summary.tightness_max.max():.6g}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_extraction_arguments(parser)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--ranks", default="8,16,32")
    parser.add_argument("--lengths", default="128,256,512")
    args = parser.parse_args()
    configure(args.seed, args.threads)
    artifact = extract_or_load(**extraction_kwargs(args))
    run_experiment(artifact, args.output_dir, tuple(map(int, args.ranks.split(","))), tuple(map(int, args.lengths.split(","))))


if __name__ == "__main__":
    main()
