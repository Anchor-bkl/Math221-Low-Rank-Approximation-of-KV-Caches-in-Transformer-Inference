"""Low-rank key/value-cache experiments with explicit causal attention."""

from .algorithms import Factorization, a1_compress, a2_compress, fit_basis
from .attention import (
    attention_error_details,
    causal_attention,
    evaluate_approximation,
    relative_frobenius,
)

__all__ = [
    "Factorization", "a1_compress", "a2_compress", "fit_basis",
    "attention_error_details", "causal_attention", "evaluate_approximation",
    "relative_frobenius",
]
