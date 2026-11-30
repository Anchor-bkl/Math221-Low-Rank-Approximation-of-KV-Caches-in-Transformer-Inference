"""Causal single-head attention, approximation metrics, and a prefix bound."""

import math

import torch
from torch import Tensor


def _compatible(*matrices: Tensor) -> None:
    first = matrices[0]
    if first.ndim != 2 or min(first.shape) < 1 or not first.is_floating_point():
        raise ValueError("attention inputs must be nonempty floating-point [T, d] matrices")
    for matrix in matrices[1:]:
        if matrix.shape != first.shape or matrix.dtype != first.dtype or matrix.device != first.device:
            raise ValueError("all inputs must share shape, dtype, and device")


def _honest_ratio(numerator: Tensor, denominator: Tensor) -> Tensor:
    """Divide without epsilon bias: define 0/0 as 0 and positive/0 as inf."""
    result = numerator / denominator
    return torch.where((numerator == 0) & (denominator == 0), torch.zeros_like(result), result)


def relative_frobenius(X: Tensor, X_hat: Tensor) -> float:
    """Return relative Frobenius error, with explicit zero-denominator handling."""
    _compatible(X, X_hat)
    return float(_honest_ratio(torch.linalg.vector_norm(X - X_hat), torch.linalg.vector_norm(X)))


def causal_attention(Q: Tensor, K: Tensor, V: Tensor) -> Tensor:
    """Compute softmax(q_t K[:t+1]^T / sqrt(d)) V[:t+1] for every t.

    Vectorized dense attention uses a strict upper-triangle -infinity mask.
    This implementation reconstructs caches before attention; it does not claim
    a factorized attention kernel or compressed compute savings.
    """
    _compatible(Q, K, V)
    T, d = Q.shape
    logits = (Q @ K.mT) / math.sqrt(d)
    future = torch.ones((T, T), dtype=torch.bool, device=Q.device).triu(1)
    probabilities = torch.softmax(logits.masked_fill(future, -torch.inf), dim=-1)
    return probabilities @ V


def attention_error_details(Q: Tensor, K: Tensor, V: Tensor, K_hat: Tensor, V_hat: Tensor) -> dict[str, Tensor]:
    """Return per-step actual, bound, relative, and tightness tensors [T].

    Bound(t) = max_{j<=t} ||V_j - Vhat_j||_2
      + ||q_t||_2/sqrt(d) * max_{j<=t} ||K_j-Khat_j||_2
        * max_{j<=t} ||Vhat_j||_2.
    All maxima are prefix maxima, never full-sequence maxima. Ratios use zero
    for 0/0 and infinity for positive/0, rather than hiding zero denominators.
    """
    _compatible(Q, K, V, K_hat, V_hat)
    exact = causal_attention(Q, K, V)
    approximate = causal_attention(Q, K_hat, V_hat)
    actual = torch.linalg.vector_norm(exact - approximate, dim=1)
    delta_k = torch.linalg.vector_norm(K - K_hat, dim=1).cummax(dim=0).values
    delta_v = torch.linalg.vector_norm(V - V_hat, dim=1).cummax(dim=0).values
    reconstructed_v = torch.linalg.vector_norm(V_hat, dim=1).cummax(dim=0).values
    bound = delta_v + torch.linalg.vector_norm(Q, dim=1) / math.sqrt(Q.shape[1]) * delta_k * reconstructed_v
    return {
        "actual": actual,
        "bound": bound,
        "relative": _honest_ratio(actual, torch.linalg.vector_norm(exact, dim=1)),
        "tightness": _honest_ratio(actual, bound),
    }


def evaluate_approximation(Q: Tensor, K: Tensor, V: Tensor, K_hat: Tensor, V_hat: Tensor) -> dict[str, float]:
    """Summarize cache reconstruction and causal output errors as Python floats."""
    details = attention_error_details(Q, K, V, K_hat, V_hat)
    metrics = {
        "k_rel_fro": relative_frobenius(K, K_hat),
        "v_rel_fro": relative_frobenius(V, V_hat),
        "k_max_row": float(torch.linalg.vector_norm(K - K_hat, dim=1).max()),
        "v_max_row": float(torch.linalg.vector_norm(V - V_hat, dim=1).max()),
    }
    for name, key in (("attn_abs", "actual"), ("attn_rel", "relative"), ("bound", "bound"), ("tightness", "tightness")):
        metrics[f"{name}_mean"] = float(details[key].mean())
        metrics[f"{name}_max"] = float(details[key].max())
    return metrics
