"""Shared reproducibility and plotting utilities for the three experiments."""
from __future__ import annotations

from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def configure(seed: int = 221, threads: int = 1) -> None:
    """Seed CPU generators and explicitly control intra-operation threads."""
    if threads < 1:
        raise ValueError("threads must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def results_dirs(output_dir: str | Path = "results") -> tuple[Path, Path]:
    """Create and return figure and table directories under an output root."""
    root = Path(output_dir)
    figures, tables = root / "figures", root / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return figures, tables


def setup_plot_style() -> None:
    """Set a compact, colorblind-friendly style for report figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "figure.titlesize": 14, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.22, "grid.linestyle": ":",
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def style() -> None:
    """Alias for setup_plot_style."""
    setup_plot_style()


def save_figure(fig: plt.Figure, path: str | Path) -> None:
    """Save a high-resolution figure and release its resources."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
