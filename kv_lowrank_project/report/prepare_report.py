"""Build deterministic report includes from cached artifacts; never run experiments.

Run with Python >= 3.9 from any working directory. Only the standard library is
used. A changed/missing cached artifact fails the audit instead of silently
mixing results from different runs. All writes stay inside this report folder.
"""
from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
RESULTS = ROOT / 'results'
TABLES = RESULTS / 'tables'
GENERATED = REPORT / 'generated'
INPUTS = {}
OUTPUTS = {}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def track(path):
    if not path.is_file():
        raise ValueError('Missing report input: ' + str(path))
    INPUTS[str(path.relative_to(ROOT))] = digest(path)
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def write(path, content):
    if not path.exists() or path.read_text(encoding='utf-8') != content:
        path.write_text(content, encoding='utf-8')
    OUTPUTS[str(path.relative_to(REPORT))] = digest(path)


def number(value):
    return format(float(value), '.6g')


def pct(value):
    return number(100 * float(value))


def avg(rows, key):
    if not rows:
        raise ValueError('Empty aggregation: ' + key)
    return mean(float(row[key]) for row in rows)


def select(rows, **criteria):
    return [r for r in rows if all(r[k] == str(v) for k, v in criteria.items())]


def table(name, headers, rows, caption, label=None):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    content = '| ' + ' | '.join(headers) + ' |\n'
    content += '| ' + ' | '.join('---' for _ in headers) + ' |\n'
    content += ''.join('| ' + ' | '.join(cell(v) for v in row) + ' |\n' for row in rows)
    content += '\n: ' + caption + ' {#tbl-' + (label or name.replace('_', '-')) + '}\n'
    write(GENERATED / (name + '.qmd'), content)


def load_csv(name, keys):
    path = track(TABLES / name)
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in seen:
            raise ValueError('Duplicate case in ' + name + ': ' + str(key))
        seen.add(key)
        for column, value in row.items():
            if not value:
                continue
            try:
                numeric = float(value)
            except ValueError:
                continue
            if column != 'served_sequences' and not (-float('inf') < numeric < float('inf')):
                raise ValueError('Nonfinite metric in ' + name + ': ' + column)
            if column in ('median_ms', 'compression_ms', 'online_total_ms') and numeric <= 0:
                raise ValueError('Nonpositive runtime in ' + name)
    return rows


def source_excerpt(filename, names, output):
    path = track(ROOT / 'src' / filename)
    source = path.read_text(encoding='utf-8')
    nodes = {node.name: node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)}
    fragments = [ast.get_source_segment(source, nodes[name]) for name in names]
    content = '\n\n'.join('```python\n' + fragment + '\n```' for fragment in fragments) + '\n'
    write(GENERATED / output, content)
    return {name: hashlib.sha256(fragment.encode()).hexdigest() for name, fragment in zip(names, fragments)}


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    track(Path(__file__).resolve())
    manifest = read_json(RESULTS / 'run_manifest.json')
    pipeline = read_json(RESULTS / 'pipeline_manifest.json')
    metadata = read_json(ROOT / 'data' / 'extraction_metadata.json')
    audit = read_json(TABLES / 'exp3_cost_audit.json')
    # Resolve old absolute provenance paths against this checkout's root.
    def local_path(old_path):
        parts = Path(old_path).parts
        return ROOT.joinpath(*parts[parts.index(ROOT.name) + 1:])
    for item in manifest['artifacts'] + manifest['source_files'] + [manifest['extracted_artifact']]:
        path = local_path(item['path'])
        if digest(track(path)) != item['sha256']:
            raise ValueError('Cached-run SHA256 mismatch: ' + str(path))
    log = local_path(manifest['test_result']['log'])
    log_text = track(log).read_text(encoding='utf-8')
    if digest(log) != manifest['test_result']['log_sha256'] or '44 passed' not in log_text:
        raise ValueError('Cached pytest evidence does not match its manifest')
    if pipeline['status'] != 'completed' or pipeline['returncode'] != 0:
        raise ValueError('Cached pipeline did not complete')

    specs = {
        'exp1_synthetic_summary.csv': ['study', 'spectrum', 'alignment', 'rank', 'norm_scale', 'residual_distribution'],
        'exp1_synthetic_outlier_steps.csv': ['case', 'step'],
        'exp2_gpt2_summary.csv': ['layer_head', 'sequence', 'T', 'rank', 'algorithm', 'mode'],
        'exp2_gpt2_spectra.csv': ['layer_head', 'split', 'sequence', 'cache', 'component'],
        'exp3_cost_summary.csv': ['T', 'algorithm', 'comparison', 'rank', 'served_sequences', 'bytes_per_entry'],
        'exp3_cost_accuracy_cases.csv': ['sequence', 'head', 'T', 'algorithm', 'rank'],
        'exp3_cost_runtime_cases.csv': ['sequence', 'head', 'T', 'algorithm', 'rank', 'stage'],
        'exp3_cost_calibration_runtime.csv': ['head', 'stage'],
    }
    data = {name: load_csv(name, keys) for name, keys in specs.items()}
    counts = {name: len(rows) for name, rows in data.items()}
    bounds_file = track(TABLES / 'exp2_gpt2_per_step_bounds.csv.gz')
    step_keys = set()
    token_tightness_sum = 0.0
    with gzip.open(bounds_file, 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ['layer_head', 'sequence', 'T', 'rank', 'algorithm', 'mode', 'step'])
            if key in step_keys:
                raise ValueError('Duplicate per-step bound case: ' + str(key))
            step_keys.add(key)
            metrics = [float(row[k]) for k in ['actual', 'bound', 'relative', 'tightness']]
            if any(not (0 <= x < float('inf')) for x in metrics) or metrics[-1] > 1 + 1e-6:
                raise ValueError('Invalid per-step bound metrics: ' + str(key))
            token_tightness_sum += metrics[-1]
        counts[bounds_file.name] = len(step_keys)
    del step_keys
    if counts != manifest['table_row_counts']:
        raise ValueError('CSV row counts do not match cached-run manifest')
    synthetic = data['exp1_synthetic_summary.csv']
    exp2 = data['exp2_gpt2_summary.csv']
    cost = data['exp3_cost_summary.csv']
    spectra = data['exp2_gpt2_spectra.csv']
    calibration = data['exp3_cost_calibration_runtime.csv']
    steps = sum(int(r['bound_steps_checked']) for r in exp2)
    violations = sum(int(r['bound_violations']) for r in exp2)
    maximum = max(float(r['tightness_max']) for r in exp2)
    if steps != 322560 or counts[bounds_file.name] != steps or violations or maximum > 1 + 1e-6:
        raise ValueError('Per-step bound audit failed')
    if len(exp2) != 1080 or len(synthetic) != 42 or len(data['exp3_cost_accuracy_cases.csv']) != 840:
        raise ValueError('Unexpected experimental case counts')
    heads = sorted(set(r['layer_head'] for r in exp2))
    settings = metadata['settings']
    table('setup', ['Setting', 'Synthetic study', 'Pretrained GPT-2 study'], [
        ['Seed; CPU threads', '221; 1', '221; 1'],
        ['Head dimension', '64', str(metadata['head_dimension'])],
        ['Sequence length', '256', '128, 256, 512 (nested prefixes)'],
        ['Main ranks', '4, 8, 16, 32, 48', '8, 16, 32'],
        ['Selected heads', 'Constructed single head', ', '.join(heads)],
        ['Data', 'Paired synthetic singular vectors', 'Pride and Prejudice; disjoint character spans'],
        ['Calibration / test sequences', 'Not applicable', '12 / 5, each 512 tokens'],
        ['Arithmetic', 'float64', 'float64 for error/bound audit; float32 for cost study'],
        ['Timing protocol', 'Not timed', '3 warmups; 15 repeats; 1 sequence × 4 heads'],
    ], 'Experimental setup from cached metadata. Cost measurements use CPU, one thread; storage dtype conversions do not constitute quantization experiments.')
    decay = select(synthetic, study='decay', rank='16')
    table('synthetic', ['Spectrum', 'K relative Frobenius', 'V relative Frobenius', 'Mean output error', 'Maximum output error'],
          [[r['spectrum'].capitalize()] + [number(r[k]) for k in ['k_rel_fro', 'v_rel_fro', 'attn_abs_mean', 'attn_abs_max']] for r in decay],
          'Synthetic rank-16 decay comparison; paired singular vectors and fixed queries isolate spectral decay.')
    outliers = select(synthetic, study='outlier')
    table('outlier', ['Residual distribution', 'V relative Frobenius', 'Maximum row residual', 'Maximum output error'],
          [[r['residual_distribution'].capitalize()] + [number(r[k]) for k in ['v_rel_fro', 'v_max_row', 'attn_abs_max']] for r in outliers],
          'Constructed equal-energy value residuals at rank 16. Fixed K/Q expose an early-token worst case, not a typical-data claim.')
    spectral_rows = []
    for head in heads:
        spectral_rows.append([head] + [number(avg(select(spectra, layer_head=head, split='test', cache=cache, component='16'), 'cumulative_energy')) for cache in ['K', 'V']])
    table('spectra', ['Head', 'K cumulative energy', 'V cumulative energy'], spectral_rows,
          'Rank-16 cumulative squared-singular-value energy, averaged over five test sequences at T = 512. These spectra are not computed at T = 256.')
    fixed = select(exp2, T='256', rank='16')
    both = select(fixed, mode='both')
    alg_rows = {a: select(both, algorithm=a) for a in ['A1', 'A2']}
    table('accuracy', ['Method', 'K relative Frobenius', 'V relative Frobenius', 'Mean absolute output error', 'Mean relative output error'],
          [[a] + [number(avg(rows, k)) for k in ['k_rel_fro', 'v_rel_fro', 'attn_abs_mean', 'attn_rel_mean']] for a, rows in alg_rows.items()],
          'T = 256, r = 16, both caches compressed. Equal weighting of 20 sequence/head cases; each case first averages over tokens. Error/bound evaluation uses float64.')
    head_rows = []
    for head in heads:
        a1 = avg(select(alg_rows['A1'], layer_head=head), 'attn_abs_mean')
        a2 = avg(select(alg_rows['A2'], layer_head=head), 'attn_abs_mean')
        head_rows.append([head, number(a1), number(a2), number(a2-a1)])
    table('head_gaps', ['Head', 'A1 mean absolute error', 'A2 mean absolute error', 'A2 − A1'], head_rows,
          'Head-specific output error at T = 256 and r = 16, both caches compressed; each entry averages five held-out sequences.')
    table('sensitivity', ['Method', 'Compressed cache', 'Mean absolute output error', 'Mean relative output error'],
          [[a, mode, number(avg(select(fixed, algorithm=a, mode=mode), 'attn_abs_mean')), number(avg(select(fixed, algorithm=a, mode=mode), 'attn_rel_mean'))] for a in ['A1', 'A2'] for mode in ['K-only', 'V-only', 'both']],
          'K-only, V-only, and joint compression at T = 256, r = 16; equal weighting of 20 sequence/head cases per row.')
    bound_rows = []
    for a in ['A1', 'A2']:
        for mode in ['K-only', 'V-only', 'both']:
            rows = select(exp2, algorithm=a, mode=mode)
            bound_rows.append([a, mode, len(rows), f"{sum(int(r['bound_steps_checked']) for r in rows):,}", number(avg(rows, 'tightness_mean')), number(max(float(r['tightness_max']) for r in rows)), sum(int(r['bound_violations']) for r in rows)])
    table('bounds', ['Method', 'Mode', 'Cases', 'Token steps', 'Mean tightness', 'Maximum tightness', 'Violations'], bound_rows,
          'Complete float64 bound audit across all lengths and ranks: 322,560 token steps. Mean tightness equally weights each case’s token-mean actual/bound ratio (not all tokens globally); maximum is over every token. Zero divided by zero is defined as zero.')
    runtime = select(cost, T='256', comparison='matched_rank', rank='16', served_sequences='16.0', bytes_per_entry='4')
    runtime = sorted(runtime, key=lambda r: r['algorithm'])
    if len(runtime) != 2:
        raise ValueError('Expected exactly two fixed-rank runtime rows')
    base = float(runtime[0]['baseline_attention_ms'])
    table('runtime', ['Method', 'Storage (%)', 'Storage (KiB)', 'Compression (ms)', 'Compression IQR', 'Online total (ms)', 'Online IQR'],
          [[r['algorithm'], pct(r['storage_ratio']), number(float(r['stored_bytes_kv_per_sequence'])/1024)] + [number(r[k]) for k in ['compression_ms', 'compression_iqr_ms', 'online_total_ms', 'online_total_iqr_ms']] for r in runtime],
          'T = 256, r = 16, N = 16, fp32 accounting. Dense baseline attention = ' + number(base) + ' ms and dense K/V storage = 128 KiB. Times are means of four case medians; IQR columns are means of case IQRs, not pooled uncertainty. Online total includes compression, dense reconstruction, and dense causal attention; A2 offline calibration is excluded.')
    matched = select(cost, T='256', comparison='matched_storage', served_sequences='16.0', bytes_per_entry='4')
    matched.sort(key=lambda r: (float(r['budget_fraction']), r['algorithm']))
    table('matched_storage', ['Budget (%)', 'Method', 'Rank', 'Achieved storage (%)', 'Mean output error', 'Online total (ms)'],
          [[pct(r['budget_fraction']), r['algorithm'], r['rank'], pct(r['storage_ratio']), number(r['attn_abs_mean']), number(r['online_total_ms'])] for r in matched],
          'Matched storage at T = 256, N = 16, fp32 accounting, using the largest feasible integer rank. Accuracy averages 20 cases; timing averages four case medians. Cost-study errors use float32.')
    sharing = []
    for n in ['1.0', '16.0', 'inf']:
        for a in ['A1', 'A2']:
            rows = select(cost, T='256', comparison='matched_rank', rank='16', served_sequences=n, bytes_per_entry='4', algorithm=a)
            if len(rows) != 1:
                raise ValueError('Missing sharing row')
            r = rows[0]
            sharing.append(['∞' if n == 'inf' else str(int(float(n))), a, number(r['coefficient_entries_kv_per_sequence']), number(r['basis_entries_kv_per_sequence']), number(r['stored_entries_kv_per_sequence']), pct(r['storage_ratio'])])
    table('sharing', ['Served sequences N', 'Method', 'Coefficient entries', 'Basis entries / sequence', 'Total entries / sequence', 'Storage (%)'], sharing,
          'Basis sharing at T = 256, r = 16. Counts include both K and V; the dense baseline contains 32,768 entries. A1 owns a basis per sequence; A2 amortizes a fixed calibration basis over N sequences. Infinity denotes the N → ∞ limit.')
    test_source = track(ROOT / 'tests' / 'test_sanity.py').read_text(encoding='utf-8')
    test_names = {node.name for node in ast.parse(test_source).body if isinstance(node, ast.FunctionDef)}
    requirements = [
        ('Full-rank exactness', 'test_full_rank_exactness'),
        ('Eckart–Young optimality and tail energy', 'test_eckart_young_optimality_and_tail_energy'),
        ('Bound validity across algorithms, ranks and modes', 'test_bound_validity_and_tightness'),
        ('Prefix maxima and reconstructed-value term', 'test_bound_uses_prefix_maxima_and_correct_v'),
        ('Causal mask and fixed-basis future independence', 'test_causal_mask_and_fixed_basis_future_independence'),
        ('Explicit prefix attention agreement', 'test_attention_matches_explicit_prefix_definition'),
        ('Honest zero-norm ratios', 'test_zero_norm_metrics_are_honest'),
        ('Invalid-rank rejection', 'test_invalid_ranks_are_rejected'),
        ('Wide-matrix thin SVD', 'test_wide_matrix_thin_svd'),
        ('Cached pretrained exactness and bounds', 'test_cached_pretrained_gpt2_bound_and_exactness'),
        ('Storage accounting and largest feasible budget rank', 'test_storage_accounting_and_largest_budget_ranks'),
        ('Disjoint pretrained split provenance', 'test_cached_pretrained_split_provenance'),
    ]
    if any(name not in test_names for _, name in requirements):
        raise ValueError('A documented test is absent')
    table('tests', ['Covered requirement', 'Test function'], [[description, '`'+name+'`'] for description, name in requirements],
          'Cached pytest evidence: 44 passed, 1 warning in 1.82 s, from logs/04_sanity_after_extraction.log. Parameterization produces 44 cases from these 12 test functions; report preparation does not rerun pytest.')
    inventory = [[name, f'{count:,}', 'CSV rows (header excluded)'] for name, count in sorted(counts.items())]
    inventory += [['results/figures/*.png', str(len(manifest['figures'])), 'Cached figure files'], ['data/extracted.pt', number(manifest['extracted_artifact']['bytes']), 'Bytes; hash verified'], ['results/run_manifest.json', '1', 'Environment, source and artifact hashes'], ['results/pipeline_manifest.json', '1', 'Completed cached-run phase log']]
    table('inventory', ['Artifact', 'Count', 'Interpretation'], inventory,
          'Cached artifact inventory. CSV row counts and SHA256 hashes are verified during report preparation, including the streamed compressed per-step table.', label='artifacts')
    environment = [['Python (experiment environment)', manifest['python']], ['Platform', manifest['platform']], ['Machine / logical CPUs', manifest['machine'] + ' / ' + str(manifest['logical_cpu_count'])]]
    environment += [[name, version] for name, version in manifest['packages'].items()]
    environment += [['CPU threads', str(manifest['cost_settings']['threads'])], ['Seed', str(manifest['cost_settings']['seed'])], ['Cached pipeline wall time (s)', number(pipeline['duration_seconds'])], ['Cached run generated at UTC', manifest['generated_at_utc']]]
    table('environment', ['Component', 'Recorded value'], environment,
          'Exact cached experiment environment from run_manifest.json; report generation uses only the Python standard library and may run under a different interpreter.')
    excerpts = {}
    excerpts.update(source_excerpt('attention.py', ['causal_attention', 'attention_error_details'], 'implementation_attention.qmd'))
    excerpts.update(source_excerpt('algorithms.py', ['a1_compress', 'fit_basis', 'a2_compress'], 'implementation_algorithms.qmd'))
    a1, a2 = runtime
    a1_error, a2_error = [avg(alg_rows[a], 'attn_abs_mean') for a in ['A1', 'A2']]
    outlier_by_kind = {r['residual_distribution']: r for r in outliers}
    variables = {
        'tests_passed': manifest['test_result']['passed'], 'bound_steps': f'{steps:,}',
        'exp2_cases': len(exp2), 'exp3_cases': len(data['exp3_cost_accuracy_cases.csv']), 'synthetic_cases': len(synthetic),
        'exp3_summary_cases': len(cost),
        'a1_abs': number(a1_error), 'a2_abs': number(a2_error), 'a2_gap_pct': number(100*(a2_error/a1_error-1)),
        'tightness_mean': number(avg(exp2, 'tightness_mean')), 'tightness_max': number(maximum),
        'tightness_token_mean': number(token_tightness_sum / steps),
        'tightness_mean_global': number(token_tightness_sum / steps),
        'tightness_mean_case': number(avg(exp2, 'tightness_mean')),
        'a1_storage_pct': pct(a1['storage_ratio']), 'a2_storage_pct': pct(a2['storage_ratio']),
        'a1_online_ms': number(a1['online_total_ms']), 'a2_online_ms': number(a2['online_total_ms']), 'baseline_ms': number(base),
        'a2_vs_baseline_pct': number(100 * (float(a2['online_total_ms']) / base - 1)),
        'a1_full_bytes': int(float(a1['baseline_bytes_kv'])),
        'baseline_cache_kib': number(float(a1['baseline_bytes_kv']) / 1024),
        'projection_speed_ratio': number(float(a1['compression_ms'])/float(a2['compression_ms'])),
        'online_a1_over_a2': number(float(a1['online_total_ms'])/float(a2['online_total_ms'])),
        'outlier_amplification': number(float(outlier_by_kind['outlier']['attn_abs_max'])/float(outlier_by_kind['diffuse']['attn_abs_max'])),
        'offline_calibration_ms': number(avg(calibration, 'median_ms')),
        'model_revision': settings['revision'], 'calibration_sequences': settings['calibration_sequences'],
        'test_sequences': settings['test_sequences'], 'calibration_tokens': sum(r['token_stop']-r['token_start'] for r in metadata['calibration_sequences']),
        'platform': manifest['platform'], 'cache_runtime_seconds': number(pipeline['duration_seconds']),
        'bound_violations': violations, 'a1_compression_ms': number(a1['compression_ms']), 'a2_compression_ms': number(a2['compression_ms']),
    }
    write(REPORT / '_variables.yml', '# Generated by prepare_report.py from cached artifacts.\n' + ''.join(key + ': ' + json.dumps(value, ensure_ascii=False) + '\n' for key, value in variables.items()))
    provenance = {
        'schema': 1, 'purpose': 'Deterministic cached-results report inputs; no experiment rerun',
        'cached_run_generated_at_utc': manifest['generated_at_utc'], 'cached_pipeline_status': pipeline['status'],
        'input_sha256': dict(sorted(INPUTS.items())), 'generated_sha256': dict(sorted(OUTPUTS.items())),
        'source_excerpt_sha256': excerpts, 'table_row_counts': counts,
        'checks': {'case_keys_unique': True, 'numeric_metrics_finite': True, 'timings_positive': True,
                   'manifest_hashes_match': True, 'bound_steps': steps, 'bound_violations': violations,
                   'bound_maximum_tightness': maximum, 'cached_tests_passed': manifest['test_result']['passed']},
        'aggregation': 'Equal weight to sequence/head cases; timing means of case medians and means of case IQRs; bound mean equally weights per-case token means.',
        'variables': variables,
    }
    write(GENERATED / 'report_inputs.json', json.dumps(provenance, indent=2, ensure_ascii=False, sort_keys=True) + '\n')
    print('Prepared 14 tables and 2 source excerpts; verified 322,560 bound steps, 44 cached tests, and cached input SHA256 hashes.')


if __name__ == '__main__':
    main()
