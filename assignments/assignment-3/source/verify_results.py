"""Reconcile every final measurement with predictions, manifests and checkpoints."""
import collections
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from data import load_manifest, validate_manifest
from utils import file_hash, save_json

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify(root=ROOT):
    config = json.loads((root / 'configs/default.json').read_text())
    rows = load_manifest(root / 'manifests/split_manifest.csv')
    validate_manifest(rows, config['classes'])
    manifest_hash = file_hash(root / 'manifests/split_manifest.csv')
    assert manifest_hash == json.loads((root / 'manifests/reproducibility_metadata.json').read_text())['manifest_sha256']
    test = {r['item_id']: r for r in rows if r['split'] == 'test'}
    groups = collections.defaultdict(set)
    for r in rows:
        for key in ['sha256', 'pixel_sha256', 'group_id']:
            groups[(key, r[key])].add(r['split'])
    assert all(len(s) == 1 for s in groups.values()), 'Duplicate/entity leakage'
    by_id = {r['item_id']: r for r in rows}
    for edge in read(root / 'manifests/perceptual_duplicates.csv'):
        if edge['left'] in by_id and edge['right'] in by_id:
            assert by_id[edge['left']]['split'] == by_id[edge['right']]['split'], 'Perceptual candidate crosses splits'
    summaries = read(root / 'results/comparison_runs.csv')
    assert len(summaries) == len(config['models']) * len(config['seeds']) == 15
    assert {(r['Model'], int(r['Seed'])) for r in summaries} == {(k, s) for k in config['models'] for s in config['seeds']}
    for result in summaries:
        directory = root / 'results/runs' / result['Run_ID']
        run = json.loads((directory / 'run.json').read_text())
        assert run['provenance']['manifest_sha256'] == manifest_hash
        assert run['checkpoint_sha256'] == result['Checkpoint_SHA256']
        assert file_hash(root / run['checkpoint']) == run['checkpoint_sha256']
        history = read(directory / 'history.csv')
        assert len(history) == config['epochs']
        selected = max(history, key=lambda r: (float(r['val_f1']), -float(r['val_loss']), -int(r['epoch'])))
        assert int(selected['epoch']) == int(result['Best_Epoch'])
        predictions = read(directory / 'predictions.csv')
        assert len(predictions) == len(test) and {r['item_id'] for r in predictions} == set(test)
        for p in predictions:
            assert p['true_label'] == test[p['item_id']]['label']
            probabilities = [float(p['p_' + c]) for c in config['classes']]
            assert abs(sum(probabilities) - 1) < 1e-5
            assert config['classes'][int(np.argmax(probabilities))] == p['pred_label']
        truth, pred = [r['true_label'] for r in predictions], [r['pred_label'] for r in predictions]
        assert abs(accuracy_score(truth, pred) - float(result['Test_Acc'])) < 1e-10
        assert abs(f1_score(truth, pred, labels=config['classes'], average='macro', zero_division=0) - float(result['Test_Macro_F1'])) < 1e-10
        per_class = read(directory / 'per_class_metrics.csv')
        assert sum(int(r['Support']) for r in per_class) == len(test)
        assert abs(np.mean([float(r['F1']) for r in per_class]) - float(result['Test_Macro_F1'])) < 1e-10
    for aggregate in read(root / 'results/comparison_aggregate.csv'):
        values = [float(r[aggregate['Metric']]) for r in summaries if r['Model'] == aggregate['Model']]
        assert abs(float(aggregate['Mean']) - np.mean(values)) < 1e-10
        assert abs(float(aggregate['Std']) - np.std(values, ddof=1)) < 1e-10
    interactions = read(root / 'results/modality_interaction_summary.csv')
    assert sum(int(r['Count']) for r in interactions) == len(test)
    for result in [r for r in summaries if int(r['Seed']) == 42]:
        predictions = read(root / 'results/runs' / result['Run_ID'] / 'predictions.csv')
        errors = sum(p['true_label'] != p['pred_label'] for p in predictions)
        taxonomy = read(root / 'results' / ('error_taxonomy_' + result['Model'] + '.csv'))
        assert sum(int(r['Count']) for r in taxonomy) == errors
    compute = read(root / 'results/compute_summary.csv')
    assert {r['Model'] for r in compute} == set(config['models'])
    assert all(float(r['End_to_End_ms_Per_Pair']) > 0 for r in compute)
    attribution_file = root / 'results/interpretability/metadata.json'
    if attribution_file.exists():
        metadata = json.loads(attribution_file.read_text())
        assert metadata['model_states_unchanged'] and not metadata['training_performed']
        assert not metadata['parameter_gradients_accumulated']
        for path, expected in metadata['protected_artifact_sha256'].items():
            assert file_hash(root / path) == expected, ('Changed protected artifact', path)
        selected = read(root / 'results/interpretability/selection.csv')
        assert len({r['item_id'] for r in selected}) == len(selected)
        primary_gated = next(r for r in summaries if r['Model'] == 'gated' and int(r['Seed']) == 42)
        gated_predictions = {r['item_id']: r for r in read(root / 'results/runs' / primary_gated['Run_ID'] / 'predictions.csv')}
        for r in selected:
            assert r['item_id'] in test and r['split'] == 'test'
            assert r['target'] == gated_predictions[r['item_id']]['pred_label']
        attrib = json.loads((root / 'results/interpretability/attribution_summary.json').read_text())
        assert len(attrib) == 4 * len(selected)
        token_rows = read(root / 'results/interpretability/token_attributions.csv')
        with np.load(root / 'results/interpretability/raw_maps.npz') as maps:
            for r in attrib:
                if r['method'] == 'Integrated gradients':
                    assert abs(r['completeness_residual']) <= r['completeness_tolerance']
                    values = [float(t['attribution']) for t in token_rows if t['item_id'] == r['item_id'] and t['model'] == r['model']]
                    assert abs(sum(values) - r['attribution_sum']) < 1e-4
                    raw = maps[r['item_id'] + '__' + r['model'] + '__token_ig']
                    np.testing.assert_allclose(raw, values, atol=1e-6)
                else:
                    cam = maps[r['item_id'] + '__' + r['model'] + '__cam']
                    assert cam.shape == (224, 224) and np.isfinite(cam).all()
                    assert cam.min() >= 0 and cam.max() <= 1
        from PIL import Image
        for name in ['gradcam_comparison.png', 'token_attribution_comparison.png']:
            with Image.open(root / 'results' / name) as image:
                image.verify()
    deliverables = {
        'Final report PDF': (root.parent / 'report/assignment-3-final-report.pdf').is_file(),
        'Presentation slides PDF': (root.parent / 'slide/assignment-3-presentation-slides.pdf').is_file(),
        'YouTube presentation link': (root.parent / 'video/README.md').is_file()
            and 'https://youtu.be/' in (root.parent / 'video/README.md').read_text(),
    }
    report = dict(status='Automated implementation/results checks passed; final review and submission pending',
        paired_samples=len(rows), test_samples=len(test), configurations=len(config['models']), runs=len(summaries),
        completed=['Pair/data audit', 'Leakage-aware split', 'Two unimodal baselines', 'Simple and improved fusion',
            'Gate ablation', 'Three seeds', 'Accuracy/macro-F1', 'Per-class metrics/curves/confusion matrices',
            'Qualitative predictions', 'Modality interactions', 'Missing-modality diagnostics', 'Compute cost',
            'Source/configuration/checkpoint/log provenance', 'Reconstruction instructions'],
        available_deliverables=[name for name, available in deliverables.items() if available],
        pending=['Final student verification', 'LMS submission: MobyDick_A3_Report.pdf']
            + [name for name, available in deliverables.items() if not available],
        note='Website build, link checks and unit tests have separate execution records; no publication or submission is implied.')
    if attribution_file.exists():
        report['completed'].append('Post-training image Grad-CAM and text integrated-gradients attribution')
    save_json(root / 'results/handbook_check.json', report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    verify()
