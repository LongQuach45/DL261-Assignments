"""CO3133 A3: prepare -> extract -> train -> evaluate -> analyze -> interpret."""
import argparse
import json
import subprocess
from pathlib import Path

import torch
from huggingface_hub import model_info

from data import prepare, load_manifest, validate_manifest, extract, feature_key, restore_media
from models import Encoders
from trainer import train, evaluate
from utils import device_for, environment, file_hash, revision, save_json, write_csv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'extract', 'train', 'evaluate', 'analyze', 'interpret', 'all'], default='all')
    parser.add_argument('--milestone', choices=['m2', 'm3', 'all'], default='all')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/default.json')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--attribution-steps', type=int, default=64, help='Initial integrated-gradients quadrature points')
    parser.add_argument('--attribution-max-steps', type=int, default=512, help='Maximum adaptive IG quadrature points')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    device = device_for(args.device)
    torch.set_num_threads(4)
    suffix = '_debug' if args.debug else ''
    results, checkpoints = ROOT / ('results' + suffix), ROOT / ('checkpoints' + suffix)
    manifests = ROOT / 'manifests'
    results.mkdir(exist_ok=True)
    stages = ['prepare', 'extract', 'train', 'evaluate', 'analyze'] if args.stage == 'all' else [args.stage]
    if args.stage == 'all' and args.milestone != 'm2':
        stages.append('interpret')
    if 'prepare' in stages:
        if args.debug:
            raise ValueError('Prepare/freeze full data first, then run --debug --stage extract/train/evaluate/analyze')
        if (manifests / 'split_manifest.csv').exists():
            metadata_record = json.loads((manifests / 'reproducibility_metadata.json').read_text())
            if file_hash(manifests / 'split_manifest.csv') != metadata_record['manifest_sha256']:
                raise ValueError('Frozen manifest checksum changed')
            restore_media(load_manifest(manifests / 'split_manifest.csv'), args.data_root)
            print('Using frozen audited manifest; move manifests aside explicitly to prepare a new revision', flush=True)
        else:
            prepare(config, args.data_root, manifests)
        if stages == ['prepare']:
            return
    manifest = manifests / 'split_manifest.csv'
    rows = load_manifest(manifest)
    validate_manifest(rows, config['classes'])
    if args.debug:
        rows = [r for c in config['classes'] for s in ['train', 'validation', 'test']
                for r in sorted((r for r in rows if r['label'] == c and r['split'] == s), key=lambda r: r['item_id'])[:(10 if s == 'train' else 3)]]
        config['epochs'], config['seeds'] = 2, [42]
    if args.milestone == 'm2':
        config['models'] = config['models'][:3]
    if args.stage == 'interpret':
        if args.milestone == 'm2':
            raise ValueError('Multimodal interpretability requires the M3 gated-fusion checkpoint')
        from interpretability import run_interpretability
        run_interpretability(rows, config, device, args.data_root, results,
            steps=args.attribution_steps, max_steps=args.attribution_max_steps)
        return
    resolved_path = ROOT / 'cache/resolved_encoders.json'
    if resolved_path.exists():
        resolved = json.loads(resolved_path.read_text())
        if resolved['text_model'] != config['text_model']:
            raise ValueError('Encoder cache model mismatch')
        if config['text_revision'] not in ('main', resolved['text_revision']):
            raise ValueError('Requested encoder revision differs from the resolved cache; archive cache before changing encoders')
        config['text_revision'] = resolved['text_revision']
    elif 'extract' in stages:
        config['text_revision'] = model_info(config['text_model'], revision=config['text_revision']).sha
        save_json(resolved_path, dict(text_model=config['text_model'], text_revision=config['text_revision']))
    else:
        raise RuntimeError('Extract encoder features before training/evaluation')
    encoders = None
    if 'extract' in stages:
        encoders = Encoders(config)
        features = extract(rows, config, args.data_root, ROOT / 'cache', encoders, device)
        image_params = sum(p.numel() for p in encoders.image.parameters())
        text_params = sum(p.numel() for p in encoders.text.parameters())
        save_json(ROOT / 'cache/encoder_metadata.json', dict(image_params=image_params, text_params=text_params,
            image_weights=config['image_weights'], image_weights_url='https://download.pytorch.org/models/resnet18-f37072fd.pth',
            image_state_sha256=__import__('utils').digest(b''.join(p.detach().cpu().numpy().tobytes() for p in encoders.image.state_dict().values())),
            text_revision=config['text_revision']))
    else:
        features = torch.load(ROOT / 'cache' / f'{feature_key(rows, config)}.pt', map_location='cpu', weights_only=True)
    assert features['ids'] == [r['item_id'] for r in rows], 'Feature/manifest order mismatch'
    encoder_metadata = json.loads((ROOT / 'cache/encoder_metadata.json').read_text())
    provenance = dict(commit=revision(), manifest_sha256=file_hash(manifest), feature_key=features['key'], config=config,
        environment=environment(device), encoders=encoder_metadata)
    if 'train' in stages:
        dirty = subprocess.check_output(['git', 'diff', '--name-only', '--', str(ROOT)], text=True).strip()
        if dirty and not args.debug:
            raise RuntimeError('Commit measured source changes before training: ' + dirty)
        records = []
        for seed in config['seeds']:
            for kind in config['models']:
                records.append(train(kind, seed, features, config, device, results, checkpoints, provenance))
        save_json(results / 'run_index.json', records)
    if 'evaluate' in stages:
        records = json.loads((results / 'run_index.json').read_text())
        for r in records:
            assert r['provenance']['feature_key'] == features['key'], 'Run/data provenance mismatch'
            assert r['provenance']['config'] == config, 'Run/config mismatch'
        params = {k: (encoder_metadata['image_params'] if k == 'image_only' else encoder_metadata['text_params'] if k == 'text_only' else encoder_metadata['image_params'] + encoder_metadata['text_params']) for k in config['models']}
        summaries = [evaluate(r, features, rows, config, device, results, params) for r in records]
        write_csv(results / 'comparison_runs.csv', summaries)
        write_csv(results / 'comparison_summary.csv', [r for r in summaries if r['Seed'] == 42])
        save_json((results if args.debug else ROOT) / 'reproducibility.json', dict(schema_version=1, assignment='CO3133 Assignment 3',
            provenance=provenance, dataset=dict(name='Amazon Berkeley Objects', source=__import__('data').BASE,
                license='CC BY 4.0', samples=len(rows), split_counts={s: sum(r['split'] == s for r in rows) for s in ['train', 'validation', 'test']},
                manifest='manifests/split_manifest.csv'), training=config, environment=environment(device),
            artifacts=dict(checkpoints_committed=False, reconstruction_commands=['python main.py --stage all --device mps'],
                runs='results/run_index.json', comparison='results/comparison_runs.csv')))
    if 'analyze' in stages:
        from analysis import analyze
        analyze(rows, features, config, device, args.data_root, results, encoders)
    if 'interpret' in stages:
        from interpretability import run_interpretability
        run_interpretability(rows, config, device, args.data_root, results,
            steps=args.attribution_steps, max_steps=args.attribution_max_steps, encoders=encoders)


if __name__ == '__main__':
    main()
