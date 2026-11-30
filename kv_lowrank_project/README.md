# Low-Rank Approximation of KV Caches in Transformer Inference

Accuracy–Memory Trade-offs — UCB Math 221 final project.

This repository implements the algorithms and experiments in the supplied proposal.
All runs use CPU, fixed seeds, separate calibration and held-out text, and English
figure and table labels. The complete mathematical specifications, experimental
methodology and exact reproduction commands are documented below. Measured
findings are written to `results/RESULTS.md`; `results/run_manifest.json` records
the environment and artifact hashes, and `results/pipeline_manifest.json`
records execution phases.

Complete project report: [HTML](report/_output/report.html) ·
[PDF](report/_output/report.pdf) · [Quarto source](report/report.qmd).
The report integrates the proposal's motivation and theory, A1/A2 algorithms,
source-derived code excerpts, all nine figures, and the measured trade-offs.

## 1. Project structure and step-by-step reproduction

```text
kv_lowrank_project/
├── README.md
├── requirements.txt             # Supported dependency ranges
├── requirements-tested.txt      # Tested Python 3.11 versions
├── run_experiments.py           # Ordered end-to-end reproduction
├── src/                        # Algorithms, extraction, experiments, results report
├── tests/test_sanity.py
├── data/                       # Extracted tensors and pretrained-model cache
├── report/
│   ├── _quarto.yml              # Quarto project configuration
│   ├── report.qmd               # Complete theory, implementation, and results report
│   └── prepare_report.py        # Generate report inputs from stored result tables
└── results/
    ├── RESULTS.md              # Generated numerical findings
    ├── run_manifest.json       # Environment, provenance, and artifact hashes
    ├── pipeline_manifest.json  # Commands, phase status, and elapsed time
    ├── logs/                   # Console output for each pipeline phase
    ├── figures/                # Nine 300 DPI PNGs
    └── tables/                 # CSVs and bound-audit data
```

### Step 1 — Obtain the project and enter its directory

Clone or download and unpack the project, then enter the directory containing
`run_experiments.py` and `requirements-tested.txt`. On the current machine:

```bash
cd "/Users/xiaoxiaoyang/Math221/Final project/kv_lowrank_project"
```

On another machine, replace the quoted path with the location of your copy.
Keep the quotes if the path contains spaces. All commands below assume this
project directory and a macOS/Linux shell. Windows users can use WSL, or adapt
virtual-environment activation and environment-variable syntax to their shell.

### Step 2 — Choose a Python environment

**Clean clone/download:** install Python 3.11, then create an isolated environment
and install the tested package versions:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-tested.txt
python --version
```

Use Python 3.11 for the tested reproduction route. The source requires Python
3.10 or later; `requirements.txt` lists broader supported package ranges, but
installing those instead can resolve newer versions and is not the pinned
reproduction environment. Package installation requires internet access.
The locally tested Anaconda PyTorch build reports `2.1.0.post100`; the portable
pinned list uses its corresponding PyPI release, `2.1.0`. The clean environment
installs packages itself and does not require Anaconda.

**Existing project on the current machine:** its `.venv` already inherits
scientific packages from the Python 3.11 Anaconda installation and adds
`safetensors` locally. Activate that environment instead of recreating it:

```bash
source .venv/bin/activate
python --version
```

Alternatively, use `.venv/bin/python` wherever the instructions say `python`.
Do not copy this local virtual environment to a new machine: create a fresh
one there. The current machine's `/usr/bin/python3` does not contain the
required scientific packages.

### Step 3 — Run the complete pipeline

For the first run on a new machine, allow the pretrained-model download:

```bash
python run_experiments.py
```

This one command performs the required order automatically:

1. Run mathematical sanity tests before the experiments.
2. Run Experiment 1, the controlled synthetic study.
3. Download/load GPT-2, extract calibration and held-out Q/K/V, and run Experiment 2.
4. Run sanity tests again, now including the real extracted GPT-2 tensors.
5. Run Experiment 3, the accuracy/storage/CPU-cost study.
6. Generate `results/RESULTS.md`, numerical findings, and the reproducibility manifest.

Defaults are seed **221**, **one CPU thread**, the bundled `fallback` text,
**3 warm-up calls**, **15 measured timing repeats**, and **one timing sequence**
per selected head. Accuracy still uses all five held-out sequences. The runner
sets thread/cache environment variables for its child processes, streams
phase output to the console and `results/logs/`, and stops on a failed phase.
`results/pipeline_manifest.json` records the commands, return codes, phase
status, and durations, including failures or interruptions. Re-running updates
the result files and logs; copy them elsewhere first if preserving an earlier
measurement is important.

After the first successful run, reuse the local caches without model downloads:

```bash
python run_experiments.py --offline
```

For clarity, the same cached run with every pipeline setting explicit is:

```bash
python run_experiments.py --offline --seed 221 --threads 1 \
  --text-source fallback --warmups 3 --repeats 15 --timing-sequences 1
```

A completed cached run on the submitted machine took **39.22 seconds**, as
recorded in `results/pipeline_manifest.json`. This is a machine-specific
observation, not a runtime guarantee. A clean first run additionally installs
packages, downloads model files, and extracts tensors; it should not be
expected to finish in 39.22 seconds. CPU timings also vary with hardware,
thread libraries, thermal state, and other running processes.

### Step 4 — Understand downloads and reusable caches

The first extraction downloads **pretrained GPT-2 small weights (approximately
550 MB)** plus its tokenizer and configuration. No model weights are bundled
in the source code. The default corpus is a built-in, public-domain excerpt
of Jane Austen's *Pride and Prejudice*, so **no dataset download is needed**.
The `fallback` name refers only to this text source; the model is always real
pretrained GPT-2, never a randomly initialized substitute.

The pipeline uses these writable locations inside the project:

| Location | Purpose |
|---|---|
| `data/hf_cache/` | Hugging Face model/tokenizer downloads (`HF_HOME`) |
| `data/extracted_<settings-hash>.pt` | Reusable extraction keyed by model, corpus, and extraction settings |
| `data/extracted.pt` | Current extracted tensor artifact consumed by tests and Experiment 3 |
| `data/extraction_metadata.json` | Model identity, corpus provenance, split information, and hashes |
| `.mplconfig/` | Matplotlib and auxiliary cache (`MPLCONFIGDIR`, `XDG_CACHE_HOME`) |

A matching settings-specific tensor cache lets Experiment 2 skip model loading
and extraction. If no matching tensor cache exists, an offline run requires
all model/tokenizer files to be present locally so extraction can run. Changing
layers, heads, corpus, or sequence settings can require a new extraction.
Keep both the model cache and extracted artifacts for convenient offline reuse.
Only load trusted `.pt` files.

`--text-source wikitext` requests Wikitext; `auto` attempts it before using the
bundled text. Those alternatives can require a dataset download and change the
numerical results. Use `fallback` and the supplied default settings to reproduce
the delivered study. The pipeline's `--offline` flag prevents model downloads;
it is not a general network prohibition for a separately requested Wikitext
source.

### Step 5 — Run individual stages when needed

Skip this step if the full pipeline has already completed. For manual execution,
activate the environment and set the same caches and thread limits first:

```bash
export HF_HOME="$PWD/data/hf_cache"
export MPLCONFIGDIR="$PWD/.mplconfig"
export XDG_CACHE_HOME="$PWD/.mplconfig"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
mkdir -p "$HF_HOME" "$MPLCONFIGDIR" results/logs
set -o pipefail

# Always test the mathematics before running experiments.
python -m pytest -q tests/test_sanity.py | tee results/logs/tests.log

# Experiment 1: synthetic spectra, query alignment, and row outliers.
python -m src.exp1_synthetic --threads 1 --seed 221 --output-dir results

# Experiment 2: first online extraction, then oracle/fixed-basis comparisons.
python -m src.exp2_gpt2 --threads 1 --seed 221 --text-source fallback \
  --layers 0,11 --heads 0,5 --calibration-sequences 12 \
  --test-sequences 5 --max-length 512 --lengths 128,256,512 \
  --ranks 8,16,32 --data-dir data --output-dir results

# Repeat tests after extraction to include real GPT-2 checks.
python -m pytest -q tests/test_sanity.py | tee results/logs/04_sanity_after_extraction.log

# Experiment 3: run timings serially, without another heavy experiment.
python -m src.exp3_cost --threads 1 --seed 221 --warmups 3 --repeats 15 \
  --timing-sequences 1 --data-dir data --output-dir results

# Regenerate the numerical summary and manifest from stored artifacts.
python -m src.report_results --output-dir results
```

For an offline manual Experiment 2 rerun, append `--local-files-only` to its
command. The other listed experimental stages use local data. Individual
commands preserve the pytest evidence needed by numerical reporting, but do not
create the full runner's pipeline manifest or its remaining phase logs.
Use `python -m src.exp2_gpt2 --help`, `python -m src.exp3_cost --help`, or
`python run_experiments.py --help` to inspect the available settings.

### Step 6 — Verify the delivered outputs

Before extraction, the test suite explicitly skips tests requiring real GPT-2
artifacts. After extraction, the expected default result is **44 passed with
no skips**. Check the final test log and confirm the pipeline manifest says
`"status": "completed"` and `"returncode": 0`.

The default grid should produce:

| Artifact/check | Expected result |
|---|---:|
| Post-extraction sanity tests | 44 passed, no skips |
| `results/tables/exp2_gpt2_summary.csv` | 1,080 cases |
| `results/tables/exp2_gpt2_per_step_bounds.csv.gz` | 322,560 audited causal steps |
| Experiment 2 bound violations | 0 |
| `results/tables/exp3_cost_summary.csv` | 180 rows |
| `results/figures/*.png` | 9 figures |

For a quick structural check after the default pipeline:

```bash
python - <<'PYVERIFY'
import json
from pathlib import Path
import pandas as pd

root = Path("results")
manifest = json.loads((root / "pipeline_manifest.json").read_text())
assert manifest["status"] == "completed" and manifest["returncode"] == 0
expected = {
    "exp2_gpt2_summary.csv": 1080,
    "exp2_gpt2_per_step_bounds.csv.gz": 322560,
    "exp3_cost_summary.csv": 180,
}
for name, count in expected.items():
    actual = len(pd.read_csv(root / "tables" / name))
    assert actual == count, (name, actual, count)
    print(f"{name}: {actual:,} rows")
figures = list((root / "figures").glob("*.png"))
assert len(figures) == 9, len(figures)
print("Pipeline completed; all expected table and figure counts match.")
PYVERIFY
```

This count check complements the mathematical tests; it does not replace them.
Read `results/RESULTS.md` for the numerical findings and bound audit, and
`results/run_manifest.json` for environment versions, provenance, and artifact
hashes. Compare accuracy metrics using the same corpus/settings and suitable
floating-point tolerances; wall-clock timing results need not match exactly.

The comparison has an important interpretation: **A1 is a retrospective
per-sequence SVD oracle**, whose basis can depend on future tokens; **A2 uses a
fixed calibration basis** and supports causal per-token coefficient updates.
Causal masking of the attention operation does not turn A1 into a causal
online compression algorithm. Sections 2–6 spell out the mathematical scope.

### Step 7 — Build the complete Quarto report

The complete report source is `report/report.qmd`; project configuration is
`report/_quarto.yml`. It combines the proposal's theory with the implemented
algorithms, code references, experiments, numerical results, and limitations.
`report/prepare_report.py` reads the stored result CSVs and generates report
includes and variables, so rendering the report does not rerun GPT-2 or the
CPU timing experiments.

With the result artifacts available, install the Quarto CLI if needed, then
run these commands from the project root:

```bash
.venv/bin/python report/prepare_report.py
quarto render report --to html
```

Open `report/_output/report.html` to read the rendered report. After rerunning
experiments, rerun both preparation and rendering to refresh its figures,
tables, and quoted values. Quarto is a separate application, not a package
installed by `requirements-tested.txt`.

For an optional PDF, a working TeX distribution is also required:

```bash
.venv/bin/python report/prepare_report.py
quarto render report --to pdf
```

The PDF is written to `report/_output/report.pdf`. If TeX is absent, install it
once with `quarto install tinytex` before rendering the PDF. Initial TeX setup
or missing-package installation may require internet access. The supplied report
is tested with Quarto 1.8.21; the HTML embeds figures and styles and uses native
MathML, so it can be read offline without a separate JavaScript math download.

The HTML route does not require TeX. See `report/_quarto.yml` for the configured
render formats and output directory.

## 2. Mathematical specifications and algorithms

### Causal attention and precision

For one layer and attention head, let $Q,K,V\in\mathbb R^{T\times d}$, with row
vectors $q_t,k_t,v_t$ and one-based indices $t=1,\ldots,T$. Every reported output
uses the exact prefix mask:

$$
p_t=\operatorname{softmax}\left(q_t K_{1:t}^{\mathsf T}/\sqrt d\right),
\qquad o_t=p_t V_{1:t}.
$$

`src/attention.py` evaluates all prefixes with a strict upper-triangular
$-\infty$ mask before softmax. Synthetic SVD and bound checks use float64.
The pretrained model and extracted tensors use float32 on CPU. Any conversion
to float64 for mathematical validation is explicit; byte accounting for fp16
is analytical and is not an fp16 CPU timing claim.

### A1: per-sequence truncated SVD, an oracle baseline

For each $X\in\{K,V\}$, independently compute a thin SVD
$X=U\Sigma W^{\mathsf T}$, with $p=\min(T,d)$ singular values in descending order:

$$
\widetilde X_{A1}=U_r\Sigma_r W_r^{\mathsf T}=A_r B_r,
\quad A_r\in\mathbb R^{T\times r},\quad B_r\in\mathbb R^{r\times d}.
$$

The implementation stores `coefficients = U_r * singular_values[:r]` and a
column-oriented `basis = W_r`; reconstruction is `coefficients @ basis.T`.
The two factors contain $r(T+d)$ entries. Eckart–Young gives

$$
\min_{\operatorname{rank}(Y)\le r}\|X-Y\|_F^2
=\|X-\widetilde X_{A1}\|_F^2=\sum_{j=r+1}^p\sigma_j^2.
$$

This optimizes reconstruction, **not** attention-output error. Because the SVD
uses the full evaluated sequence, its basis can depend on future tokens. A1 is
a retrospective oracle benchmark and is not a causal cache update rule, even
though attention computed from its factors is causally masked.

### A2: offline calibrated reusable basis

For each selected layer/head and separately for keys and values, concatenate
only calibration sequences to obtain $X_{\rm cal}\in\mathbb R^{T_{\rm cal}\times d}$.
Fit its top right singular vectors $W_r\in\mathbb R^{d\times r}$ once, so that
$W_r^{\mathsf T}W_r=I_r$. On unseen test text:

$$
Z=XW_r,\qquad \widetilde X_{A2}=ZW_r^{\mathsf T}=(XW_r)W_r^{\mathsf T}.
$$

Only $Tr$ coefficient entries vary per sequence; $dr$ basis entries are shared.
The basis is uncentered: centering would require a mean vector and different
storage/error formulas. Separate K and V bases are never interchanged. For a
fixed basis, coefficient row $z_t=x_tW_r$ depends only on row $x_t$; consequently
future-token changes leave earlier reconstructed rows and causal outputs
unchanged. The implementation fits a complete calibration basis and slices it
for nested ranks; all fitting cost is counted offline.

### Error metrics, zeros, and the theoretical bound

For $\Delta X=X-\widetilde X$, report relative Frobenius error
$\|\Delta X\|_F/\|X\|_F$, full-sequence maximum row error
$\max_{j\le T}\|\Delta X_j\|_2$, and prefix maxima
$\epsilon_X(t)=\max_{j\le t}\|\Delta X_j\|_2$ used in the bound. Output errors are

$$
e_t=\|o_t-\widetilde o_t\|_2,\qquad
e_t^{\rm rel}=e_t/\|o_t\|_2.
$$

Both mean and maximum over **all** $t$ are saved, including $t=1$. Relative errors
can be large when the exact output norm is small. No epsilon is silently added:
the explicit conventions are $0/0=0$ and a positive numerator divided by zero
equals $+\infty$. Raw tensors remain available to examine such cases.

The specified prefix bound is

$$
B_t=\epsilon_V(t)+\frac{\|q_t\|_2}{\sqrt d}
\epsilon_K(t)\max_{j\le t}\|\widetilde V_j\|_2,
\qquad e_t\le B_t.
$$

To derive it, write
$o_t-\widetilde o_t=p_t\Delta V_{1:t}+(p_t-\widetilde p_t)\widetilde V_{1:t}$.
The first term is bounded by $\epsilon_V(t)$ because $p_t$ is a probability
vector. For logits $a,a'$, softmax satisfies
$\|\operatorname{softmax}(a)-\operatorname{softmax}(a')\|_1\le\|a-a'\|_\infty$.
Indeed, its Jacobian applied to a vector $h$ has L1 norm
$\sum_i p_i|h_i-\sum_jp_jh_j|\le\sqrt{\operatorname{Var}_p(h)}\le\|h\|_\infty$;
integrate along the line between the logits. Cauchy–Schwarz gives
$\|a-a'\|_\infty\le\|q_t\|_2\epsilon_K(t)/\sqrt d$, yielding the second term.

Every evaluated prefix checks the inequality, and the reported tightness is
$e_t/B_t$, with the same zero convention. It must not exceed $1+10^{-6}$
(an additional absolute tolerance of $10^{-5}$ is used in sanity checks).
The bound is an absolute bound; it is not a bound on relative error or on
end-to-end language-model quality.

## 3. Experiment 1: controlled synthetic matrices

`src/exp1_synthetic.py` fixes $T=256$, $d=64$, seed 221 and ranks
$r\in\{4,8,16,32,48\}$. QR decompositions of Gaussian matrices provide
orthonormal $U,W$. Keys and values have controlled singular values:

- Fast decay: $\sigma_j=\exp(-0.15j)$, $j=1,\ldots,d$.
- Slow decay: $\sigma_j=j^{-0.7}$.

The rank/decay comparison holds the query matrix fixed while changing rank.
The alignment experiment holds rank fixed at 16 and compares queries in the
top key singular subspace, the tail subspace, and isotropic Gaussian directions.
Each direction is normalized before the query-norm sweep. Keeping these
controls fixed avoids confusing a rank change with a query-distribution change.
The CSV records the alignment, scale, decay, and rank explicitly. Both K and V
are compressed; tail alignment alone therefore need not increase total error
because the value residual also contributes.

An additional outlier experiment holds the residual Frobenius norm constant
while changing its concentration across rows. The dominant value singular
values are 20, the discarded singular value is 1, and rank is 16, so relative
Frobenius error is $1/\sqrt{6401}\approx0.012499$. Concentrating the residual
on the first row makes the first causal output expose it directly. This is a
deliberately constructed worst case, not a claim about typical natural text.
It demonstrates why a small *global* Frobenius error does not exclude a large
*local* output error, and why the bound uses prefix maximum row errors.

Outputs:

- `results/figures/fig1a_synthetic_decay_vs_error.png`
- `results/figures/fig1b_synthetic_query_alignment.png`
- `results/figures/fig1c_synthetic_outlier_row.png` (supplemental)
- `results/tables/exp1_synthetic_summary.csv`
- A per-step outlier CSV and a metadata JSON for tracing the construction.

## 4. Experiment 2: real GPT-2 small KV caches

### Data, disjointness, and exact Q/K/V extraction

The pretrained model is `gpt2`, pinned to checkpoint revision
`607a30d783dfa663caf39e06633721c8d4cfcd7e`: 12 layers, 12 heads, head dimension 64, hidden
dimension 768. Defaults select layers **0 and 11** and heads **0 and 5**
(zero-based), for four layer/head combinations. Run in `eval()` mode on CPU
with gradients disabled. For every selected layer, a forward hook reads the
output of `transformer.h[layer].attn.c_attn`; this projection receives
`ln_1(hidden_states)` inside the real model. Split its last axis into Q, K, V,
reshape the hidden dimension into 12 heads of width 64, then select the same
layer/head for all three matrices. No surrogate projection or cross-layer
mixing is used. Positional embeddings and all preceding blocks are those of
the pretrained model. GPT-2's eager attention path keeps this extraction
independent of fused-kernel internals.

Calibration defaults to **12 sequences of 512 tokens**; held-out evaluation
uses **5 different sequences of 512 tokens**, each evaluated at prefixes
$T\in\{128,256,512\}$. The shorter prefixes are nested within their respective
test sequence; they are not additional independent observations. The held-out
source region is disjoint from the calibration source region and token windows
do not overlap within a region. Hashes and source offsets make the split
auditable. Sharing English words or common phrases across splits is expected
and is not source-span leakage.

The built-in offline text is a public-domain excerpt of Jane Austen's
*Pride and Prejudice*, with provenance included alongside the excerpt.
Wikitext is another supported source. Corpus choice affects the numerical
results; use the same cached tensors or the same explicit text-source flag to
reproduce the supplied figures. No GPT-2 weights are bundled in source code.

`data/extracted.pt` stores float32 tensors, calibration/test identifiers,
token hashes, model identity and split metadata. A settings-specific cache
prevents silently reusing tensors extracted with different layer/head or
sequence settings. Only load `.pt` files you trust.

### Measurements and interpretation

Test $r\in\{8,16,32\}$ and independently evaluate K-only, V-only, and both-KV
compression. For K-only, retain V exactly; for V-only, retain K exactly. Fit
each A2 basis once from its matching calibration layer/head/cache type and
never refit it on a test prefix. A1 instead recomputes the best-rank-$r$ SVD
for each test prefix. For each matrix, save normalized spectra
$\sigma_j/\sigma_1$ and cumulative energy
$\sum_{j\le r}\sigma_j^2/\sum_j\sigma_j^2$. These are uncentered cache spectra,
not centered PCA variances. Save both Frobenius errors, both max-row errors,
mean/max absolute and relative causal output errors, mean/max bounds, and
mean/max tightness for every layer/head/test/length/rank/mode/method. Experiment 2
converts the extracted float32 activations to float64 before factorization and
error evaluation so that bound tests are not confounded by float32 arithmetic;
Experiment 3 profiles and evaluates the float32 path and labels that precision.

Per-sequence metrics are aggregated with equal weight in the figures. Early
and late heads may behave differently, so raw per-head rows remain in the
CSVs. Low reconstruction error does not imply that K and V have equal
attention sensitivity, nor does A1's Frobenius optimality imply that its
attention error always beats A2.

Outputs:

- `results/figures/fig2a_gpt2_kv_spectra.png` — normalized spectra and energy.
- `results/figures/fig2b_gpt2_rank_vs_error.png` — A1/A2 rank/error comparison.
- `results/figures/fig2c_gpt2_k_vs_v_sensitivity.png` — K-only, V-only, both.
- `results/figures/fig2d_gpt2_bound_vs_actual.png` — measured errors and bounds.
- `results/tables/exp2_gpt2_summary.csv` plus the detailed spectra table.

## 5. Experiment 3: accuracy, memory, and CPU cost

### Exact persistent-cache storage accounting

For **one** of K or V, sequence length $T$, head dimension $d$, and $N$
simultaneously served sequences using the same calibrated basis:

| Method | Total entries for N sequences | Amortized entries per sequence | Storage ratio |
|---|---:|---:|---:|
| Full cache | $NTd$ | $Td$ | $1$ |
| A1 | $Nr(T+d)$ | $r(T+d)$ | $r/d+r/T$ |
| A2 | $NTr+rd$ | $Tr+rd/N$ | $r/d+r/(NT)$ |
| A2, $N\to\infty$ | — | $Tr$ | $r/d$ |

For both K and V, multiply entries and bytes by two; the ratio is unchanged.
Multiply by $b=2$ bytes for hypothetical fp16 storage or $b=4$ for fp32. Report
$N=1$, $N=16$, and the infinite-amortization limit separately. At $N=1$,
A1 and A2 have the **same** storage for matched rank. Never omit A2's basis
overhead while charging A1 for its basis. The full-model KV expression is
$2LBH_{kv}Tdb$ bytes; the experiment measures selected heads rather than
extrapolating timing to every layer of the model.

These formulas count persistent numerical factors only. They exclude model
weights, Python/Tensor metadata, temporary SVD workspaces, reconstructed dense
caches, $T\times T$ attention scores, and output arrays. The reference attention
implementation reconstructs caches before dense attention, so analytical
storage reductions must not be presented as measured peak resident-memory
reductions. fp16 bytes are storage estimates, not quantization-accuracy tests.

### Matched rank and matched storage

Matched rank uses $r=8,16,32$ for both methods. For a target fraction
$\gamma\in\{0.25,0.50\}$ of full storage, choose the largest integers that fit:

$$
r_{A1}=\left\lfloor\frac{\gamma Td}{T+d}\right\rfloor,
\qquad
r_{A2}(N)=\left\lfloor\frac{\gamma Td}{T+d/N}\right\rfloor,
$$

clamped to valid matrix/basis ranks. For $N=\infty$, $r_{A2}=\lfloor\gamma d\rfloor$.
The floors matter: at $T=256,d=64$, budgets 25%/50% give A1 ranks 12/25,
A2 ranks 15/31 at $N=16$, and A2 ranks 16/32 in the limit. At $N=1$, the
ranks coincide. Actual achieved storage may sit below the budget because
ranks are integers. Figures use achieved storage, and tables retain target
budgets, chosen ranks, and amortization assumptions.

### CPU timing protocol

Use `time.perf_counter()` on CPU with fixed thread count, **3 warm-up calls**
and **15 measured repeats** per timed operation. Save medians and first/third
quartiles (IQR = Q3 − Q1). Timings measure the two-cache pair for one selected
layer/head. Accuracy uses all held-out sequences; the default timing subset
uses the first held-out sequence for each selected head. Run timing serially
without concurrent model extraction or other heavy experiments.

Report separately:

- Full-cache baseline: exact dense causal attention.
- A1 online cost: per-sequence SVDs of K and V, then reconstruction/attention.
- A2 offline cost: calibration SVDs of K and V, reported as a one-time cost.
- A2 online cost: projections $KW_{K,r}$ and $VW_{V,r}$, then reconstruction/attention.

Separate end-to-end online measurements include compression and
reconstruction/attention in one timed call; they need not equal the sum of
separately timed medians. Exclude model downloads, tokenization, tensor
extraction, plotting and disk I/O from the kernel timing. Calibration has
additional cost $C_{\rm cal}/N$ if amortized over a finite number of served
sequences. A2 saves per-sequence SVD work, but a reconstruction-based dense
implementation need not beat uncompressed attention. These are full-prefix
attention microbenchmarks, **not** autoregressive decode latency or throughput.

Outputs:

- `results/figures/fig3a_accuracy_vs_memory.png`
- `results/figures/fig3b_cpu_runtime_breakdown.png`
- `results/tables/exp3_cost_summary.csv` and detailed timing/calibration tables.

## 6. Mandatory mathematical sanity checks

Run `python -m pytest -q tests/test_sanity.py` before the experiments and again
after extraction. Checks include:

1. **Full-rank exactness:** at $r=d$ and sufficient calibration rows, A1 and A2
   have Frobenius and attention-output errors below $10^{-5}$.
2. **Eckart–Young:** A1 residual does not exceed the A2 residual plus $10^{-6}$;
   squared A1 residual matches the discarded squared singular-value sum.
3. **Bound validity:** every tested time step satisfies $e_t\le B_t+10^{-5}$
   and tightness at most $1+10^{-6}$ on synthetic and real extracted GPT-2 data.
4. **Causal masking:** perturbing future rows has no effect on earlier exact
   outputs or A2 outputs with the same fixed calibration basis. The A1 basis
   is excluded from this causal-compressor assertion for the reason in §2.

Additional tests cover prefix-by-prefix attention equivalence, all three
compression modes, rank validation, zero denominators, and factor shapes.
Before real tensors exist, GPT-2-specific tests report explicit skips rather
than pretending to validate random weights. The final post-extraction run
must include those tests with no GPT-2 skips. Experiments also validate the
bound across their complete evaluation grids rather than relying solely on
a small unit-test sample.

## 7. Execution, delivery, and reporting

All source modules include docstrings and type hints. Every plot title, axis,
legend and CSV header is in English. PNGs use 300 DPI, consistent typography,
colorblind-friendly colors and gridlines. Results are saved under `results/`;
tensor/model caches under `data/` are reusable and are not result tables.

The required run order is tests → synthetic experiment → real GPT-2 experiment
→ tests with real data → CPU cost experiment. The exact settings, environment
and numerical findings for the delivered run are recorded in the generated
results report and manifest. Raw CSVs allow changing plot aggregation without
rerunning GPT-2. Re-running CPU timings can change wall-clock measurements due
to hardware, thermal state and operating-system scheduling; mathematical
metrics use fixed data and deterministic seeds.

The work implements the proposal's third section. It does not establish an
end-to-end perplexity guarantee or generation-quality result. The model uses
absolute positional embeddings; generalization to RoPE models, randomized SVD,
incremental A1 updates, and production GPU kernels remain separate extensions.
