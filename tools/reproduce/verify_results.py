"""Recompute aggregate metrics from existing predictions; never changes source files."""
from pathlib import Path
import hashlib
import json
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'validation'
OUT.mkdir(exist_ok=True)
PAPER = ROOT / 'ecg-af-prognosis-AAAI-2027'
SNAP = ROOT / 'ecg-image-modeling/outputs/version_snapshots/2026-06-04_current_best'


def h(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def row(group, task, modality, df, path, declared=None, label='label', score='score', filter_test=True):
    if filter_test and 'split' in df:
        df = df[df['split'].eq('test')]
    if 'eligible' in df:
        df = df[df['eligible'].eq(1)]
    return {'group': group, 'task': task, 'modality': modality,
            'n': len(df), 'positives': int(df[label].sum()),
            'auroc': roc_auc_score(df[label], df[score]),
            'auprc': average_precision_score(df[label], df[score]),
            'paper_auroc': declared,
            'path': str(path.relative_to(ROOT)), 'sha256': h(path)}


def main():
    results, provenance = [], []
    reg = PAPER / 'experiments/results/formal_predictions'
    data = pd.read_csv(reg / 'predictions.csv', dtype={'subject_id': str}, low_memory=False)
    claims = pd.read_csv(reg / 'metrics_recomputed.csv')
    for (cohort, task, modality), df in data.groupby(['cohort', 'task', 'modality']):
        claim = claims[(claims.cohort == cohort) & (claims.task == task) & (claims.modality == modality)].iloc[0]
        result = row(cohort, task, modality, df, reg / 'predictions.csv', float(claim.paper_auroc_declared), filter_test=False)
        result['source_path'] = df.source_file.iloc[0]
        source = ROOT / result['source_path']
        result['source_hash_matches_registry'] = source.exists() and set(df.source_sha256) == {h(source)}
        results.append(result)
    af = PAPER / 'experiments/results/ukb_af_three_task_predictions'
    expected = {'T1': {'clinical': .765, 'ecg': .785, 'fusion': .865},
                'T2': {'clinical': .755, 'ecg': .774, 'fusion': .840},
                'T3': {'clinical': .653, 'ecg': .733, 'fusion': .778}}
    for _, record in pd.read_csv(af / 'manifest.csv').iterrows():
        task, mod = record.task[:2], record.modality
        p = af / record.file
        results.append(row('UKB_AF', task, mod, pd.read_csv(p), p, expected[task][mod]))
    artifacts = SNAP / 'best_model_artifacts'
    for p in sorted(artifacts.glob('*/metrics.json')):
        obj = json.loads(p.read_text())
        sources = obj.get('source_files', [])
        provenance.append({'artifact': p.parent.name, 'model_name': obj.get('model_name'),
                           'source_files': sources,
                           'source_exists': {s: (ROOT / s).exists() for s in sources},
                           'notes': obj.get('notes', []),
                           'snapshot_test': obj.get('direct_metrics_from_predictions', {}).get('test')})
    pd.DataFrame(results).to_csv(OUT / 'verified_results.csv', index=False)
    (OUT / 'snapshot_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    pred = ROOT / 'ecg-image-modeling/outputs/predictions'
    blend = pd.read_csv(pred / 'score_head_blend_task_specific_optimal_predictions.csv')
    stacked = pd.read_csv(pred / 'score_head_logistic_stacked_predictions.csv')
    gated = pd.read_csv(pred / 'score_head_gated_all_sources_s010_predictions.csv')
    checks = []
    for disease, coefficient in [('IHD', .80), ('AF', .55)]:
        col = f'{disease}_prevalent_score'
        merged = blend[['eid', 'split', col]].merge(
            stacked[['eid', 'split', col]], on=['eid', 'split'], suffixes=('_blend', '_stacked'), validate='one_to_one')
        merged = merged.merge(gated[['eid', 'split', col]], on=['eid', 'split'], validate='one_to_one')
        merged = merged[merged.split.eq('test')]
        error = (merged[f'{col}_blend'] - coefficient * merged[f'{col}_stacked'] - (1-coefficient) * merged[col]).abs()
        checks.append({'disease': disease, 'lambda_stacked': coefficient,
                       'test_n': len(merged), 'max_absolute_error': float(error.max()),
                       'matches_at_1e_minus_7': bool((error < 1e-7).all())})
    (OUT / 'fusion_blend_checks.json').write_text(json.dumps(checks, indent=2))
    significance = json.loads((PAPER / 'experiments/results/significance_tests/fact_vs_baselines_paired_bootstrap.json').read_text())
    summary = []
    for setting in significance:
        for key, value in setting.items():
            if not key.startswith('fusion_vs_'):
                continue
            summary.append({'cohort': setting['cohort'], 'task': setting['task'], 'comparison': key,
                            'n': value['n'], 'positives': value['positives'],
                            'delta': value['delta_point'], 'bootstrap_p': value['bootstrap_p_value'],
                            'delong_p': value.get('delong', {}).get('p_value'),
                            'significant': value['significant_excludes_zero']})
    pd.DataFrame(summary).to_csv(OUT / 'existing_significance_summary.csv', index=False)
    comparison = PAPER / 'experiments/results/comparison_predictions'
    index = pd.read_csv(comparison / '00_all_prediction_file_index.csv')
    selected = index[((index.model_name.eq('PULSE-7B_zero-shot')) & index.modality.eq('ecg'))
                     | index.model_name.isin(['RF-CL_missing-input_sensitivity', 'RF-CL_proxy'])]
    baselines = []
    for _, record in selected.iterrows():
        p = comparison / 'individual_complete' / record.filename
        record_df = pd.read_csv(p, dtype={'subject_id': str}, low_memory=False)
        entry = row(record.cohort, record.task, record.modality, record_df, p,
                    float(record.paper_auroc_declared), filter_test=False)
        entry['model'] = record.model_name
        baselines.append(entry)
    pd.DataFrame(baselines).to_csv(OUT / 'verified_baselines.csv', index=False)
    print(json.dumps({'recomputed_cells': len(results), 'snapshot_artifacts_traced': len(provenance),
                      'blend_checks': checks, 'existing_significance_comparisons': len(summary),
                      'recomputed_baseline_cells': len(baselines)}))


if __name__ == '__main__':
    main()
