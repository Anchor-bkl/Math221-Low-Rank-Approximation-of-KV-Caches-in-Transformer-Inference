# KV low-rank compression: measured results

Generated 2026-11-30T06:17:18.178602+00:00 (local calendar date 2026-11-30, America/New_York).

Sanity checks: **44 passed**, including real pretrained GPT-2 cache checks. Experiment 2 contains 1,080 summary cases and 322,560 audited causal time steps; bound violations: **0**.

## Synthetic study

At rank 16 with fixed isotropic query norm 8:

| spectrum | k_rel_fro | v_rel_fro | attn_abs_mean | attn_abs_max |
| --- | --- | --- | --- | --- |
| fast | 0.0907179 | 0.0907179 | 0.00112663 | 0.0134956 |
| slow | 0.360561 | 0.360561 | 0.00447751 | 0.0446787 |

The outlier comparison holds residual Frobenius energy fixed. A deliberately concentrated first-token value residual produces a large causal-output spike; it is an engineered worst case, not a typical-data claim.

| residual_distribution | v_rel_fro | v_max_row | attn_abs_max |
| --- | --- | --- | --- |
| diffuse | 0.012499 | 0.181032 | 0.0205209 |
| outlier | 0.012499 | 1 | 1 |

## GPT-2 cache spectra and accuracy

Rank-16 cumulative singular-value energy, averaged across held-out sequences at T=[512]:

| layer_head | cache | cumulative_energy |
| --- | --- | --- |
| L0_H0 | K | 0.846963 |
| L0_H0 | V | 0.797474 |
| L0_H5 | K | 0.705026 |
| L0_H5 | V | 0.757253 |
| L11_H0 | K | 0.783918 |
| L11_H0 | V | 0.803554 |
| L11_H5 | K | 0.79524 |
| L11_H5 | V | 0.619388 |

Both caches compressed, T=256 and rank=16; unweighted mean over the selected heads and held-out sequences:

| algorithm | k_rel_fro | v_rel_fro | attn_abs_mean | attn_rel_mean |
| --- | --- | --- | --- | --- |
| A1 | 0.432486 | 0.472663 | 0.889762 | 0.440371 |
| A2 | 0.50134 | 0.531192 | 1.05754 | 0.461313 |

Aggregate A2−A1 mean absolute attention-error gap: 0.167779; A2/A1 ratio: 1.18857.

Attention-output gaps by head (positive A2−A1 means A1 has lower mean absolute attention error):

| layer_head | A1 | A2 | A2_minus_A1 |
| --- | --- | --- | --- |
| L0_H0 | 0.218282 | 0.266813 | 0.048531 |
| L0_H5 | 0.641726 | 0.732711 | 0.0909847 |
| L11_H0 | 1.37278 | 2.04367 | 0.670894 |
| L11_H5 | 1.32627 | 1.18697 | -0.139295 |

A1 minimizes Frobenius reconstruction error at a fixed rank, but does not necessarily minimize attention-output error; use the signed per-head gaps to see the exceptions.

Compression sensitivity at T=256 and rank=16:

| algorithm | mode | attn_abs_mean | attn_rel_mean |
| --- | --- | --- | --- |
| A1 | K-only | 0.675969 | 0.33571 |
| A1 | V-only | 0.606007 | 0.306509 |
| A1 | both | 0.889762 | 0.440371 |
| A2 | K-only | 0.701462 | 0.326093 |
| A2 | V-only | 0.838125 | 0.367629 |
| A2 | both | 1.05754 | 0.461313 |

Across all 322,560 audited steps, mean per-step actual/bound is 0.0746036 and maximum is 1. For V-only compression at the first token, 360/360 cases attain the bound within numerical tolerance: the attention distribution contains one token.

## Memory and CPU trade-off

T=256, rank=16, N=16 served sequences, analytical fp32 cache storage. Times are milliseconds; each reported median/IQR is averaged over the per-head timing cases:

| algorithm | storage_ratio | stored_bytes_kv_per_sequence | compression_ms | compression_iqr_ms | online_total_ms | online_total_iqr_ms | baseline_attention_ms | attn_abs_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.3125 | 40960 | 0.989052 | 0.042745 | 1.40607 | 0.0290416 | 0.410354 | 0.889762 |
| A2 | 0.253906 | 33280 | 0.0243227 | 0.000166649 | 0.44825 | 0.00750495 | 0.410354 | 1.05754 |

Uncompressed baseline: 0.410354 ms (mean of 4 case medians), mean within-case IQR 0.0114529 ms. Offline calibration is separately reported in exp3_cost_calibration_runtime.csv.

Matched storage at 25% and 50% budgets, T=256, N=16, fp32:

| served_sequences | budget_fraction | algorithm | rank | storage_ratio | attn_abs_mean | online_total_ms |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.25 | A1 | 12 | 0.234375 | 0.985132 | 1.40789 |
| 16 | 0.25 | A2 | 15 | 0.238037 | 1.06915 | 0.461542 |
| 16 | 0.5 | A1 | 25 | 0.488281 | 0.692587 | 1.4396 |
| 16 | 0.5 | A2 | 31 | 0.491943 | 0.731869 | 0.485177 |

The JSON and cost CSV additionally include N=1 and infinite-N sharing limits. Budget-fitting ranks are integers; achieved storage can be below the target budget.

## Scope and limitations

- Five held-out sequences and four selected heads from the same Austen corpus are a limited sample; disjoint calibration/test spans do not establish cross-domain generalization.
- A1 uses the entire sequence as an offline oracle; A2 uses a fixed, reusable basis calibrated on separate sequences.
- Eckart-Young optimality concerns cache Frobenius error, not attention-output error. A1 need not win on attention for every head.
- No perplexity, generated-text quality, end-to-end generation latency, or decode throughput was measured.
- Runtime reconstructs dense K/V before dense causal attention. It is not a compressed-attention kernel benchmark.
- Memory ratios count K/V coefficients and bases only, excluding model weights and dense attention temporaries; fp16/fp32 byte conversions are analytical, not quantization tests.
- Timing statistics average per-case medians and per-case IQRs; the reported IQR is not a pooled confidence interval.
- Lengths are nested prefixes of the same held-out sequences, so length-specific cases are not independent samples.

## Figures

All figures are saved at 300 DPI. Exact absolute paths:

- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig1a_synthetic_decay_vs_error.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig1b_synthetic_query_alignment.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig1c_synthetic_outlier_row.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig2a_gpt2_kv_spectra.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig2b_gpt2_rank_vs_error.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig2c_gpt2_k_vs_v_sensitivity.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig2d_gpt2_bound_vs_actual.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig3a_accuracy_vs_memory.png`
- `/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project/results/figures/fig3b_cpu_runtime_breakdown.png`

Reproducibility details, package versions, source/artifact hashes, image dimensions, and corpus/model provenance are in run_manifest.json. Machine-readable numerical findings are in key_findings.json.
