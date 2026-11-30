"""Oracle SVD (A1) and a reusable, offline-calibrated basis (A2).

A1 sees the entire evaluated sequence and is an oracle baseline, not a causal
online compressor. A2 is causal when its basis is fitted on separate calibration
data and held fixed: each coefficient row depends only on the matching input row.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


def _matrix(X: Tensor, name: str = "X") -> None:
    """Validate the nonempty floating-point matrix contract."""
    if X.ndim != 2 or min(X.shape) < 1:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if not X.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")


def _rank(r: int, maximum: int) -> None:
    if isinstance(r, bool) or not isinstance(r, int) or not 0 <= r <= maximum:
        raise ValueError(f"rank must be an integer between 0 and {maximum}")


@dataclass(frozen=True)
class Factorization:
    """Store coefficients [T, r] and column basis [d, r].

    A1 owns both factors for each sequence. A2 references a shared basis and
    stores only coefficients per sequence. Reconstruction materializes T*d
    entries; these transient entries are excluded from compressed storage.
    """

    coefficients: Tensor
    basis: Tensor

    @property
    def rank(self) -> int:
        """Number of retained basis vectors (including a valid zero rank)."""
        return self.basis.shape[1]

    def reconstruct(self) -> Tensor:
        """Materialize the approximate matrix with its original [T, d] shape."""
        return self.coefficients @ self.basis.mT


def a1_compress(X: Tensor, r: int) -> Factorization:
    """Return the Eckart–Young optimal rank-r approximation using thin SVD.

    Stored entries are r*(T+d). This sequence-dependent basis may depend on
    future rows and must not be interpreted as an online causal compressor.
    """
    _matrix(X)
    _rank(r, min(X.shape))
    if r == 0:
        return Factorization(X.new_empty((X.shape[0], 0)), X.new_empty((X.shape[1], 0)))
    U, singular_values, Vh = torch.linalg.svd(X, full_matrices=False)
    return Factorization(
        (U[:, :r] * singular_values[:r]).contiguous(),
        Vh[:r].mT.contiguous(),
    )


def fit_basis(X_cal: Tensor, r: int) -> Tensor:
    """Fit orthonormal top right singular vectors [d, r] on calibration data.

    Call only on disjoint calibration sequences and reuse the returned matrix
    unchanged for held-out sequences. The caller controls the data split.
    """
    _matrix(X_cal, "X_cal")
    _rank(r, min(X_cal.shape))
    if r == 0:
        return X_cal.new_empty((X_cal.shape[1], 0))
    _, _, Vh = torch.linalg.svd(X_cal, full_matrices=False)
    return Vh[:r].mT.contiguous()


def a2_compress(X: Tensor, basis: Tensor) -> Factorization:
    """Project rows onto a fixed orthonormal calibration basis.

    The basis is expected to come from fit_basis (orthonormal columns). No SVD,
    refitting, or dependence on other sequence rows occurs during projection.
    Per-sequence storage is T*r plus d*r entries shared across sequences.
    """
    _matrix(X)
    if basis.ndim != 2 or basis.shape[0] != X.shape[1] or basis.shape[1] > X.shape[1]:
        raise ValueError("basis must have shape [X.shape[1], r] with r <= d")
    if basis.dtype != X.dtype or basis.device != X.device:
        raise ValueError("X and basis must have the same dtype and device")
    return Factorization(X @ basis, basis)
