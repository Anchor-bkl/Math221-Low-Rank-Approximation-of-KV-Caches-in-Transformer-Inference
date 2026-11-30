"""Controlled float64 synthetic cache compression experiments on CPU.

Run with ``python -m src.exp1_synthetic``. Rank curves hold queries fixed;
alignment and query-norm curves hold rank fixed. The outlier comparison holds
the total residual energy fixed and changes its distribution across token rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .algorithms import a1_compress
from .attention import attention_error_details, evaluate_approximation
from .common import configure, results_dirs, save_figure, setup_plot_style

T, D = 256, 64
RANKS = (4, 8, 16, 32, 48)
DTYPE = torch.float64


def orthogonal(rows: int, columns: int) -> torch.Tensor:
    """Generate an orthonormal column frame using a thin Gaussian QR."""
    q, r = torch.linalg.qr(torch.randn(rows, columns, dtype=DTYPE))
    signs = torch.where(r.diag() < 0, -1.0, 1.0)
    return q * signs


def make_cache(u: torch.Tensor, w: torch.Tensor, regime: str) -> torch.Tensor:
    """Use one-indexed specified singular spectra with fixed singular vectors."""
    j = torch.arange(1, D + 1, dtype=DTYPE)
    singular = torch.exp(-0.15 * j) if regime == "fast" else j.pow(-0.7)
    return (u * singular) @ w.T


def query_directions(noise: torch.Tensor, w: torch.Tensor, rank: int,
                     alignment: str) -> torch.Tensor:
    """Normalize each projected Gaussian query to unit Euclidean norm."""
    if alignment == "top":
        basis = w[:, :rank]
        q = (noise @ basis) @ basis.T
    elif alignment == "tail":
        basis = w[:, rank:]
        q = (noise @ basis) @ basis.T
    elif alignment == "isotropic":
        q = noise
    else:
        raise ValueError(f"Unknown alignment: {alignment}")
    return q / torch.linalg.vector_norm(q, dim=1, keepdim=True)


def write_csv(rows: list[dict], path: Path) -> None:
    """Write heterogeneous records with a consistent union of field names."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def measure(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
            kh: torch.Tensor, vh: torch.Tensor, **metadata) -> dict:
    """Record all requested errors and reject a violated stepwise bound."""
    metrics = evaluate_approximation(q, k, v, kh, vh)
    details = attention_error_details(q, k, v, kh, vh)
    violation = (details["actual"] - details["bound"]).max().item()
    if violation > 1e-10 or details["tightness"].max().item() > 1 + 1e-6:
        raise AssertionError(f"Synthetic bound violated: {violation}")
    return {"experiment": "synthetic", "algorithm": "A1", "T": T,
            "d": D, "dtype": "float64", **metadata, **metrics,
            "bound_violation_max": max(0.0, violation)}


def plot_decay(rows: list[dict], figures: Path) -> None:
    """Summarize fixed-query rank curves for both spectra."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    panels = [("k_rel_fro", "v_rel_fro", "Relative Frobenius error"),
              ("k_max_row", "v_max_row", "Maximum row residual"),
              ("attn_abs_mean", "attn_abs_max", "Attention-output error"),
              ("bound_mean", "bound_max", "Theoretical upper bound")]
    for ax, (first, second, title) in zip(axes.flat, panels):
        for regime, color in [("fast", "#0072B2"), ("slow", "#D55E00")]:
            selected = [row for row in rows if row["study"] == "decay" and row["spectrum"] == regime]
            names = ("K", "V") if first.startswith("k_") else ("mean", "max")
            for key, linestyle, name in zip((first, second), ("-", "--"), names):
                ax.semilogy([row["rank"] for row in selected], [row[key] for row in selected],
                            marker="o", markersize=4, linestyle=linestyle,
                            color=color, label=f"{regime.title()} / {name}")
        ax.set(title=title, xlabel="Rank r", ylabel="Error (log scale)", xticks=RANKS)
        ax.legend(fontsize=8)
    fig.suptitle("Synthetic spectra: fixed isotropic queries, ||q|| = 8")
    save_figure(fig, figures / "fig1a_synthetic_decay_vs_error.png")


def plot_alignment(rows: list[dict], figures: Path) -> None:
    """Show actual error and bound under paired query-norm sweeps."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for column, regime in enumerate(("fast", "slow")):
        for alignment, color in zip(("top", "tail", "isotropic"), ("#0072B2", "#D55E00", "#009E73")):
            selected = [row for row in rows if row["study"] == "alignment" and
                        row["spectrum"] == regime and row["alignment"] == alignment]
            norms = [row["query_norm"] for row in selected]
            axes[0, column].loglog(norms, [row["attn_abs_mean"] for row in selected],
                                  "o-", color=color, label=f"{alignment}: actual")
            axes[0, column].loglog(norms, [row["bound_mean"] for row in selected],
                                  "--", color=color, label=f"{alignment}: bound")
            axes[1, column].semilogx(norms, [row["tightness_mean"] for row in selected],
                                    "o-", color=color, label=alignment)
        axes[0, column].set(title=f"{regime.title()} spectrum", ylabel="Mean error / bound (log scale)")
        axes[1, column].set(ylabel="Mean per-step error / bound")
        for ax in axes[:, column]:
            ax.set_xlabel("Query norm ||q|| (same for every row)")
            ax.legend(fontsize=8, ncol=2 if ax is axes[0, column] else 1)
    fig.suptitle("Query alignment and norm: fixed rank r = 16, compress both K and V")
    save_figure(fig, figures / "fig1b_synthetic_query_alignment.png")


def outlier_study(k: torch.Tensor, q: torch.Tensor, figures: Path,
                  tables: Path, seed: int) -> list[dict]:
    """Compare equal-energy rank-one residuals with diffuse/concentrated rows.

    The first value row is zero in the rank-r component. A unit residual on
    that row has a unit causal-output error at t=1, despite relative Frobenius
    error below 2%. This deliberately constructed worst case is not a claim
    about typical Gaussian caches or typical late-token attention behavior.
    """
    rank = 16
    u = torch.zeros(T, rank, dtype=DTYPE)
    u[1:] = orthogonal(T - 1, rank)
    w = orthogonal(D, D)
    base = (20 * u) @ w[:, :rank].T
    outlier = torch.zeros(T, dtype=DTYPE)
    outlier[0] = 1
    diffuse = torch.randn(T, dtype=DTYPE)
    diffuse -= u @ (u.T @ diffuse)
    diffuse /= torch.linalg.vector_norm(diffuse)
    summary, steps = [], []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for spatial, vector in (("diffuse", diffuse), ("outlier", outlier)):
        v = base + vector[:, None] @ w[:, rank:rank + 1].T
        vh = a1_compress(v, rank).reconstruct()
        row = measure(q, k, v, k, vh, study="outlier", spectrum="constructed",
                      alignment="isotropic", rank=rank, query_norm=D ** 0.5,
                      norm_scale=1.0, residual_distribution=spatial,
                      compression_mode="V-only", seed=seed)
        summary.append(row)
        details = attention_error_details(q, k, v, k, vh)
        residual = torch.linalg.vector_norm(v - vh, dim=1)
        for t in range(T):
            steps.append({"case": spatial, "step": t + 1,
                          "value_row_residual": residual[t].item(),
                          "actual": details["actual"][t].item(),
                          "bound": details["bound"][t].item()})
        axes[0].plot(range(1, T + 1), residual.numpy(), label=spatial)
        axes[1].plot(range(1, T + 1), details["actual"].numpy(), label=spatial)
    axes[0].set(title="Equal Frobenius residual, different row concentration", ylabel="Value-row residual norm")
    axes[1].set(title="Causal output: outlier spike at the first token", ylabel="Absolute attention-output error")
    for ax in axes:
        ax.set_xlabel("Causal query step t")
        ax.legend()
    fig.suptitle("Controlled outlier: same residual energy, fixed keys and queries")
    save_figure(fig, figures / "fig1c_synthetic_outlier_row.png")
    write_csv(steps, tables / "exp1_synthetic_outlier_steps.csv")
    return summary


def run(output_dir: str | Path = "results", seed: int = 221,
        threads: int = 1) -> list[dict]:
    """Execute all paired synthetic studies and save CSV, figures, metadata."""
    configure(seed, threads)
    setup_plot_style()
    figures, tables = results_dirs(output_dir)
    uk, wk, uv, wv = orthogonal(T, D), orthogonal(D, D), orthogonal(T, D), orthogonal(D, D)
    noise = torch.randn(T, D, dtype=DTYPE)
    q_fixed = query_directions(noise, wk, 16, "isotropic") * D ** 0.5
    rows = []
    with torch.no_grad():
        for regime in ("fast", "slow"):
            k, v = make_cache(uk, wk, regime), make_cache(uv, wv, regime)
            for rank in RANKS:
                kh, vh = a1_compress(k, rank).reconstruct(), a1_compress(v, rank).reconstruct()
                rows.append(measure(q_fixed, k, v, kh, vh, study="decay", spectrum=regime,
                                    alignment="isotropic", rank=rank, query_norm=D ** 0.5,
                                    norm_scale=1.0, compression_mode="both", seed=seed))
            rank = 16
            kh, vh = a1_compress(k, rank).reconstruct(), a1_compress(v, rank).reconstruct()
            for alignment in ("top", "tail", "isotropic"):
                direction = query_directions(noise, wk, rank, alignment)
                for scale in (0.25, 1.0, 4.0, 16.0, 64.0):
                    norm = D ** 0.5 * scale
                    rows.append(measure(direction * norm, k, v, kh, vh, study="alignment",
                                        spectrum=regime, alignment=alignment, rank=rank,
                                        query_norm=norm, norm_scale=scale,
                                        compression_mode="both", seed=seed))
        rows.extend(outlier_study(k, q_fixed, figures, tables, seed))
    write_csv(rows, tables / "exp1_synthetic_summary.csv")
    plot_decay(rows, figures)
    plot_alignment(rows, figures)
    metadata = {"seed": seed, "threads": threads, "dtype": "float64", "device": "cpu",
                "T": T, "d": D, "ranks": RANKS, "torch_version": torch.__version__,
                "spectra": {"fast": "exp(-0.15*j)", "slow": "j**(-0.7)", "index_start": 1},
                "design": "Paired singular vectors across spectra; fixed queries across ranks; alignment sweep at rank 16.",
                "outlier": "Equal-energy V residuals; fixed K/Q; constructed early-token worst case, not a typical-data claim."}
    (tables / "exp1_synthetic_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Synthetic experiment: {len(rows)} summary rows; figures in {figures}; tables in {tables}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=221)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    run(args.output_dir, args.seed, args.threads)


if __name__ == "__main__":
    main()
