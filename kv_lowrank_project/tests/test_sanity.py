"""Float64 mathematical checks; cached pretrained GPT-2 checks when available."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.algorithms import a1_compress, a2_compress, fit_basis
from src.attention import attention_error_details, causal_attention, evaluate_approximation, relative_frobenius


@pytest.fixture
def data():
    generator = torch.Generator().manual_seed(221)
    return tuple(torch.randn(31, 8, generator=generator, dtype=torch.float64) for _ in range(5))


@pytest.mark.parametrize("method", ["A1", "A2"])
def test_full_rank_exactness(data, method):
    Q, K, V, Kcal, Vcal = data
    if method == "A1":
        Kh, Vh = (a1_compress(X, 8).reconstruct() for X in (K, V))
    else:
        Kh, Vh = (a2_compress(X, fit_basis(C, 8)).reconstruct() for X, C in ((K, Kcal), (V, Vcal)))
    metrics = evaluate_approximation(Q, K, V, Kh, Vh)
    assert metrics["k_rel_fro"] < 1e-5
    assert metrics["v_rel_fro"] < 1e-5
    assert metrics["attn_abs_max"] < 1e-5


@pytest.mark.parametrize("rank", [0, 1, 3, 7, 8])
def test_eckart_young_optimality_and_tail_energy(data, rank):
    _, X, _, calibration, _ = data
    a1 = a1_compress(X, rank)
    basis = fit_basis(calibration, rank)
    a2 = a2_compress(X, basis)
    error1 = torch.linalg.vector_norm(X - a1.reconstruct())
    error2 = torch.linalg.vector_norm(X - a2.reconstruct())
    singular_values = torch.linalg.svdvals(X)
    assert error1 <= error2 + 1e-6
    torch.testing.assert_close(error1.square(), singular_values[rank:].square().sum(), atol=1e-20, rtol=1e-12)
    torch.testing.assert_close(basis.mT @ basis, torch.eye(rank, dtype=X.dtype), atol=1e-12, rtol=1e-12)
    assert a1.rank == a2.rank == rank
    assert a1.coefficients.numel() + a1.basis.numel() == rank * sum(X.shape)
    assert a2.basis is basis
    assert a2.coefficients.numel() == X.shape[0] * rank


@pytest.mark.parametrize("method", ["A1", "A2"])
@pytest.mark.parametrize("mode", ["K", "V", "KV"])
@pytest.mark.parametrize("rank", [0, 1, 4, 8])
def test_bound_validity_and_tightness(data, method, mode, rank):
    Q, K, V, Kcal, Vcal = data
    def compress(X, C):
        return (a1_compress(X, rank) if method == "A1" else a2_compress(X, fit_basis(C, rank))).reconstruct()
    Kh = compress(K, Kcal) if "K" in mode else K
    Vh = compress(V, Vcal) if "V" in mode else V
    details = attention_error_details(Q, K, V, Kh, Vh)
    assert bool(torch.all(details["actual"] <= details["bound"] + 1e-5))
    assert bool(torch.all(details["tightness"] <= 1 + 1e-6))


def test_bound_uses_prefix_maxima_and_correct_v(data):
    Q, K, V, _, _ = data
    Kh, Vh = K * 0.9, V * 0.8
    details = attention_error_details(Q, K, V, Kh, Vh)
    for t in range(len(Q)):
        bound = torch.linalg.vector_norm(V[:t+1] - Vh[:t+1], dim=1).max()
        bound += Q[t].norm() / (Q.shape[1] ** 0.5) * torch.linalg.vector_norm(K[:t+1] - Kh[:t+1], dim=1).max() * torch.linalg.vector_norm(Vh[:t+1], dim=1).max()
        torch.testing.assert_close(details["bound"][t], bound)


def test_causal_mask_and_fixed_basis_future_independence(data):
    Q, K, V, Kcal, Vcal = data
    Wk, Wv = fit_basis(Kcal, 3), fit_basis(Vcal, 3)
    cutoff = 12
    Qchanged, Kchanged, Vchanged = (X.clone() for X in (Q, K, V))
    for X in (Qchanged, Kchanged, Vchanged):
        X[cutoff+1:] = 100 * X[cutoff+1:] + 200
    original_k, changed_k = a2_compress(K, Wk), a2_compress(Kchanged, Wk)
    original_v, changed_v = a2_compress(V, Wv), a2_compress(Vchanged, Wv)
    for original, changed in ((original_k, changed_k), (original_v, changed_v)):
        torch.testing.assert_close(original.coefficients[:cutoff+1], changed.coefficients[:cutoff+1], atol=0, rtol=0)
        torch.testing.assert_close(original.reconstruct()[:cutoff+1], changed.reconstruct()[:cutoff+1], atol=0, rtol=0)
    exact = causal_attention(Q, K, V)
    exact_changed = causal_attention(Qchanged, Kchanged, Vchanged)
    approximate = causal_attention(Q, original_k.reconstruct(), original_v.reconstruct())
    approximate_changed = causal_attention(Qchanged, changed_k.reconstruct(), changed_v.reconstruct())
    torch.testing.assert_close(exact[:cutoff+1], exact_changed[:cutoff+1], atol=0, rtol=0)
    torch.testing.assert_close(approximate[:cutoff+1], approximate_changed[:cutoff+1], atol=0, rtol=0)


def test_attention_matches_explicit_prefix_definition(data):
    Q, K, V, _, _ = data
    expected = torch.stack([torch.softmax(Q[t] @ K[:t+1].mT / (Q.shape[1] ** 0.5), dim=-1) @ V[:t+1] for t in range(len(Q))])
    torch.testing.assert_close(causal_attention(Q, K, V), expected, atol=1e-14, rtol=1e-13)


def test_zero_norm_metrics_are_honest():
    zeros = torch.zeros(4, 3, dtype=torch.float64)
    ones = torch.ones_like(zeros)
    assert relative_frobenius(zeros, zeros) == 0
    assert relative_frobenius(zeros, ones) == float("inf")
    details = attention_error_details(zeros, zeros, zeros, zeros, zeros)
    assert all(bool((value == 0).all()) for value in details.values())
    nonzero = attention_error_details(zeros, zeros, zeros, zeros, ones)
    assert bool(torch.isinf(nonzero["relative"]).all())
    torch.testing.assert_close(nonzero["tightness"], torch.ones(4, dtype=torch.float64))


@pytest.mark.parametrize("rank", [-1, 9, 1.5, True])
def test_invalid_ranks_are_rejected(data, rank):
    with pytest.raises(ValueError):
        a1_compress(data[0], rank)
    with pytest.raises(ValueError):
        fit_basis(data[0], rank)


def test_wide_matrix_thin_svd():
    X = torch.randn(4, 9, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    assert relative_frobenius(X, a1_compress(X, 4).reconstruct()) < 1e-12
    with pytest.raises(ValueError):
        a1_compress(X, 5)


@pytest.mark.parametrize("method", ["A1", "A2"])
def test_cached_pretrained_gpt2_bound_and_exactness(method):
    """Check real cached heads; extraction must precede a non-skipped run.

    Covers every selected head, all requested ranks/modes on the first held-out
    sequence, and full-rank exactness. Experiment 2 additionally checks every
    held-out sequence and every evaluated prefix length.
    """
    artifact_path = Path(__file__).resolve().parents[1] / "data" / "extracted.pt"
    if not artifact_path.exists():
        pytest.skip("Pretrained GPT-2 tensors not extracted yet; rerun after extraction")
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    assert artifact["test"], "extraction artifact has no held-out sequences"
    for head, sequence in artifact["test"][0].items():
        Q, K, V = (sequence[key][:128].to(torch.float64) for key in ("q", "k", "v"))
        Kcal, Vcal = (artifact["calibration"][head][key].to(torch.float64) for key in ("k", "v"))
        for rank in (8, 16, 32, K.shape[1]):
            if method == "A1":
                Kh, Vh = (a1_compress(X, rank).reconstruct() for X in (K, V))
            else:
                Kh, Vh = (a2_compress(X, fit_basis(C, rank)).reconstruct() for X, C in ((K, Kcal), (V, Vcal)))
            for compressed_k, compressed_v in ((Kh, V), (K, Vh), (Kh, Vh)):
                details = attention_error_details(Q, K, V, compressed_k, compressed_v)
                assert bool(torch.all(details["actual"] <= details["bound"] + 1e-5)), (head, rank)
                assert bool(torch.all(details["tightness"] <= 1 + 1e-6)), (head, rank)
            if rank == K.shape[1]:
                assert relative_frobenius(K, Kh) < 1e-5
                assert relative_frobenius(V, Vh) < 1e-5
                assert float(details["actual"].max()) < 1e-5


def test_storage_accounting_and_largest_budget_ranks():
    """Check sharing overhead and integer-budget feasibility independently."""
    from src.exp3_cost import budget_rank, storage_accounting
    for T in (128, 256, 512):
        for N in (1, 16, float("inf")):
            for budget in (0.25, 0.50):
                r1 = budget_rank(T, 64, budget, "A1", N)
                r2 = budget_rank(T, 64, budget, "A2", N)
                assert r2 >= r1
                if N == 1:
                    assert r1 == r2
                for method, rank in (("A1", r1), ("A2", r2)):
                    stats = storage_accounting(T, 64, rank, method, N, 4)
                    assert stats["storage_ratio"] <= budget
                    if rank < 64:
                        assert storage_accounting(T, 64, rank + 1, method, N, 4)["storage_ratio"] > budget
                    half = storage_accounting(T, 64, rank, method, N, 2)
                    assert stats["stored_bytes_kv_per_sequence"] == 2 * half["stored_bytes_kv_per_sequence"]
                    overhead = 2 * rank * 64 / (1 if method == "A1" else N)
                    assert stats["stored_entries_kv_per_sequence"] == 2 * T * rank + overhead


def test_cached_pretrained_split_provenance():
    """Verify disjoint source windows and the recorded pretrained extraction."""
    path = Path(__file__).resolve().parents[1] / "data" / "extracted.pt"
    if not path.exists():
        pytest.skip("Pretrained GPT-2 tensors not extracted yet; rerun after extraction")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    metadata = artifact["metadata"]
    calibration, heldout = metadata["calibration_sequences"], metadata["test_sequences"]
    assert not {x["token_sha256"] for x in calibration} & {x["token_sha256"] for x in heldout}
    for windows in (calibration, heldout):
        assert all(a["token_stop"] <= b["token_start"] for a, b in zip(windows, windows[1:]))
    if "calibration_char_span" in metadata["corpus"]:
        assert metadata["corpus"]["calibration_char_span"][1] <= metadata["corpus"]["test_char_span"][0]
    assert len(metadata["model_weights_sha256"]) == 64
    assert metadata["eval_mode"] is True and metadata["device"] == "cpu"
