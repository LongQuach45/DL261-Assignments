"""Checkpoint-based Grad-CAM and conditional text integrated gradients."""
import csv
import hashlib
import json
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize

from data import image_tensor
from models import Encoders, masked_mean
from trainer import load_checkpoint
from utils import environment, file_hash, revision, save_json, seed_all, write_csv

METHODS = {
    'gradcam': 'https://arxiv.org/abs/1610.02391',
    'integrated_gradients': 'https://arxiv.org/abs/1703.01365',
}


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def state_hash(module):
    h = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def select_examples(rows, interactions, predictions):
    """Fixed diagnostic rules, independent of attribution values."""
    lookup = {r['item_id']: r for r in rows if r['split'] == 'test'}
    candidates = sorted(interactions, key=lambda r: r['item_id'])
    rules = [
        ('agreement', lambda v: v['group'] == 'both_correct_fusion_correct'),
        ('text_rescues_image', lambda v: v['group'] == 'disagreement_fusion_correct' and v['image_prediction'] != v['true_label']),
        ('image_rescues_text', lambda v: v['group'] == 'disagreement_fusion_correct' and v['text_prediction'] != v['true_label']),
        ('fusion_failure_seating', lambda v: v['fusion_prediction'] != v['true_label'] and 'swatch' not in lookup[v['item_id']]['title'].casefold()),
        ('fusion_failure_swatch', lambda v: v['fusion_prediction'] != v['true_label'] and 'swatch' in lookup[v['item_id']]['title'].casefold()),
    ]
    chosen, used = [], set()
    for kind, predicate in rules:
        match = next((v for v in candidates if v['item_id'] in lookup and v['item_id'] not in used and predicate(v)), None)
        if match is None:
            continue
        item_id = match['item_id']
        used.add(item_id)
        pred = predictions[item_id]
        chosen.append(dict(lookup[item_id], case=kind, target=pred['pred_label']))
    if not chosen:
        raise ValueError('No matching diagnostic examples; evaluate the seed-42 models first')
    return chosen


def gradcam(score_forward, layer, pixels):
    """Positive target-logit Grad-CAM; input gradients enable frozen CNN graphs."""
    activation = []
    handle = layer.register_forward_hook(lambda module, args, output: activation.append(output))
    try:
        with torch.enable_grad():
            score = score_forward(pixels.detach().clone().requires_grad_(True)).sum()
            gradient, = torch.autograd.grad(score, activation[0])
        raw = (gradient.mean(dim=(-2, -1), keepdim=True) * activation[0]).sum(1, keepdim=True).relu()
        raw = torch.nn.functional.interpolate(raw, size=pixels.shape[-2:], mode='bilinear', align_corners=False).detach()[0, 0]
        scale = raw.max()
        normalized = raw / scale if scale.item() > 0 else torch.zeros_like(raw)
        return normalized.cpu().numpy(), float(scale.cpu())
    finally:
        handle.remove()


def integrated_gradients(score_forward, inputs, baseline, steps=64, chunk_size=8):
    """Gauss–Legendre quadrature of gradients with respect to word embeddings."""
    if steps < 2 or chunk_size < 1 or inputs.shape != baseline.shape or inputs.shape[0] != 1:
        raise ValueError('IG needs matching single-example inputs/baseline, steps >=2 and positive chunk size')
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    alphas = torch.tensor((nodes + 1) / 2, dtype=inputs.dtype, device=inputs.device)
    weights = torch.tensor(weights / 2, dtype=inputs.dtype, device=inputs.device)
    difference = inputs.detach() - baseline.detach()
    integral = torch.zeros_like(inputs)
    for start in range(0, steps, chunk_size):
        alpha = alphas[start:start + chunk_size].reshape(-1, 1, 1)
        scaled = (baseline.detach() + alpha * difference).requires_grad_(True)
        with torch.enable_grad():
            scores = score_forward(scaled)
            gradient, = torch.autograd.grad(scores.sum(), scaled)
        integral += (gradient * weights[start:start + chunk_size, None, None]).sum(0, keepdim=True).detach()
    attribution = difference * integral
    with torch.no_grad():
        actual = float(score_forward(inputs).item())
        reference = float(score_forward(baseline).item())
    delta = actual - reference
    residual = float(attribution.sum().item()) - delta
    if not torch.isfinite(attribution).all():
        raise ValueError('Nonfinite integrated gradients')
    return attribution.detach(), dict(steps=steps, input_logit=actual, baseline_logit=reference,
        logit_difference=delta, attribution_sum=float(attribution.sum().item()), completeness_residual=residual)


def baseline_token_ids(ids, mask, special_ids, pad_id):
    special = torch.zeros_like(ids, dtype=torch.bool)
    for value in special_ids:
        special |= ids == value
    ordinary = mask.bool() & ~special
    return torch.where(ordinary, torch.full_like(ids, pad_id), ids)


def word_scores(title, offsets, attributions):
    words = []
    for match in re.finditer(r'\S+', title):
        indices = [i for i, (start, end) in enumerate(offsets) if end > start and max(start, match.start()) < min(end, match.end())]
        if indices:
            words.append((match.group(), float(sum(attributions[i] for i in indices))))
    return words


def draw_words(ax, words):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    renderer = ax.figure.canvas.get_renderer()
    width = ax.get_window_extent(renderer=renderer).width
    line_height = (11 * ax.figure.dpi / 72 * 1.7) / ax.get_window_extent(renderer=renderer).height
    scale = max((abs(v) for _, v in words), default=1.0) or 1.0
    x, y = .02, .82
    for word, value in words:
        artist = ax.text(0, 0, word, fontsize=11)
        word_width = (artist.get_window_extent(renderer=renderer).width + 14) / width
        artist.remove()
        if x + word_width > .98:
            x, y = .02, y - line_height
        normalized = value / scale
        color = plt.get_cmap('RdBu_r')(.5 + .5 * normalized)
        ax.text(x, y, word, fontsize=11, va='center', transform=ax.transAxes,
            color='white' if abs(normalized) > .65 else '#132233',
            bbox=dict(facecolor=color, edgecolor='white', boxstyle='round,pad=0.28'))
        x += word_width


def plot_attributions(examples, maps, tokens, predictions, classes, results):
    n = len(examples)
    fig, axes = plt.subplots(n, 3, figsize=(13, 3.8 * n), squeeze=False)
    for i, row in enumerate(examples):
        item_id = row['item_id']
        pixels = maps[item_id + '__rgb']
        axes[i, 0].imshow(pixels)
        title = '\n'.join(textwrap.wrap(row['title'], 42))
        axes[i, 0].set_title(f'{row["case"].replace("_", " ")} · {item_id}\nTrue: {row["label"]}; target: {row["target"]}\n{title}', fontsize=9)
        for column, kind in [(1, 'image_only'), (2, 'gated')]:
            cam = maps[item_id + '__' + kind + '__cam']
            prediction = predictions[kind][item_id]
            axes[i, column].imshow(pixels)
            if cam.max() > 0:
                axes[i, column].imshow(cam, cmap='jet', alpha=.42, vmin=0, vmax=1)
            target_probability = float(prediction['p_' + row['target']])
            axes[i, column].set_title(f'{"Image only" if kind == "image_only" else "Gated fusion"}\nPred: {prediction["pred_label"]} ({float(prediction["confidence"]):.3f}) · P(target)={target_probability:.3f}' + ('\nNo positive CAM' if cam.max() == 0 else ''), fontsize=10)
        for ax in axes[i]:
            ax.axis('off')
    fig.suptitle('Grad-CAM: image-only vs. gated fusion\nShared target per row = fusion prediction; text held fixed for fusion\nImages © Amazon.com / ABO / CC BY 4.0; resized and annotated', fontsize=13)
    fig.tight_layout(rect=[0, .025, 1, .96], h_pad=3)
    bar_ax = fig.add_axes([.34, .013, .32, .007])
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap='jet'), cax=bar_ax, orientation='horizontal', label='Positive target evidence · independently normalized per map')
    fig.savefig(Path(results) / 'gradcam_comparison.png', dpi=160, bbox_inches='tight'); plt.close(fig)

    fig, axes = plt.subplots(n, 2, figsize=(14, 2.1 * n + 1), squeeze=False)
    fig.subplots_adjust(left=.04, right=.98, top=.85, bottom=.14, hspace=.7, wspace=.12)
    fig.canvas.draw()
    for i, row in enumerate(examples):
        for column, kind in enumerate(['text_only', 'gated']):
            chosen = [t for t in tokens if t['item_id'] == row['item_id'] and t['model'] == kind]
            offsets = [(int(t['start']), int(t['end'])) for t in chosen]
            values = [float(t['attribution']) for t in chosen]
            draw_words(axes[i, column], word_scores(row['title'], offsets, values))
            prediction = predictions[kind][row['item_id']]
            axes[i, column].set_title(f'{row["case"].replace("_", " ")} · {row["item_id"]}\n{"Text only" if kind == "text_only" else "Gated fusion"}: {prediction["pred_label"]} ({float(prediction["confidence"]):.3f})\nTrue: {row["label"]}; shared target: {row["target"]}', fontsize=10)
    fig.suptitle('Title-token integrated gradients: text-only vs. gated fusion\nPadding-word-embedding baseline; attention mask/positions fixed; image held fixed for fusion', fontsize=13)
    bar_ax = fig.add_axes([.32, .065, .36, .012])
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap='RdBu_r'), cax=bar_ax, orientation='horizontal', label='Signed target-logit contribution · blue negative / red positive · relative within panel')
    fig.text(.5, .008, 'Titles © Amazon.com / ABO / CC BY 4.0; highlighting and annotations added', ha='center', fontsize=9)
    fig.savefig(Path(results) / 'token_attribution_comparison.png', dpi=160, bbox_inches='tight'); plt.close(fig)


def render_saved_attributions(results):
    """Regenerate figures from saved maps/scores without encoder or gradient execution."""
    results = Path(results)
    output = results / 'interpretability'
    metadata = json.loads((output / 'metadata.json').read_text())
    primary = {r['model']: r for r in json.loads((results / 'run_index.json').read_text()) if r['seed'] == 42}
    predictions = {kind: {p['item_id']: p for p in read_csv(results / 'runs' / primary[kind]['run_id'] / 'predictions.csv')}
        for kind in ['image_only', 'text_only', 'gated']}
    with np.load(output / 'raw_maps.npz') as archive:
        maps = {key: archive[key] for key in archive.files}
    plot_attributions(read_csv(output / 'selection.csv'), maps, read_csv(output / 'token_attributions.csv'), predictions, metadata['classes'], results)
    metadata['figure_render_source_sha256'] = file_hash(__file__)
    metadata['figure_rendered_at_utc'] = datetime.now(timezone.utc).isoformat()
    save_json(output / 'metadata.json', metadata)


def run_interpretability(rows, config, device, data_root, results, steps=64, max_steps=512, encoders=None):
    if steps < 2 or max_steps < steps:
        raise ValueError('Require 2 <= attribution steps <= maximum steps')
    seed_all(42)
    results = Path(results)
    source = Path(__file__).resolve().parent
    output = results / 'interpretability'
    output.mkdir(exist_ok=True)
    records = json.loads((results / 'run_index.json').read_text())
    primary = {r['model']: r for r in records if r['seed'] == 42}
    kinds = ['image_only', 'text_only', 'gated']
    if not set(kinds) <= primary.keys():
        raise ValueError('Interpretability requires completed image-only, text-only and gated seed-42 runs')
    protected = [source / 'manifests/split_manifest.csv', results / 'run_index.json', *results.glob('comparison_*.csv'),
        *results.glob('ablation_*.csv'), *results.glob('compute_summary.csv'), *results.glob('runs/*/predictions.csv')]
    protected += [source / r['checkpoint'] for r in records]
    before_files = {str(p.relative_to(source)): file_hash(p) for p in protected}
    for r in primary.values():
        if r['provenance']['manifest_sha256'] != file_hash(source / 'manifests/split_manifest.csv'):
            raise ValueError('Run/manifest checksum mismatch')
    recorded_config = primary['gated']['provenance']['config']
    for key in ['classes', 'image_size', 'max_tokens', 'text_model', 'text_revision', 'image_weights', 'hidden_dim']:
        if config[key] != recorded_config[key]:
            raise ValueError('Interpretability configuration differs from trained checkpoint: ' + key)
    predictions = {kind: {p['item_id']: p for p in read_csv(results / 'runs' / primary[kind]['run_id'] / 'predictions.csv')} for kind in kinds}
    examples = select_examples(rows, read_csv(results / 'modality_interaction_cases.csv'), predictions['gated'])
    encoders = (encoders or Encoders(recorded_config)).to(device).eval()
    encoders.requires_grad_(False)
    heads = {kind: load_checkpoint(primary[kind], device).requires_grad_(False).eval() for kind in kinds}
    before_states = {'encoders': state_hash(encoders), **{k: state_hash(v) for k, v in heads.items()}}
    maps, token_records, summaries = {}, [], []
    for row in examples:
        item_id = row['item_id']
        path = Path(data_root) / 'images/original' / row['path']
        if file_hash(path) != row['sha256']:
            raise ValueError('Selected source image changed: ' + item_id)
        print(f'Attributing {row["case"]}: {item_id}', flush=True)
        pixels = image_tensor(path, config['image_size']).unsqueeze(0).to(device)
        encoded = encoders.tokenizer(row['title'], max_length=config['max_tokens'], truncation=True,
            return_offsets_mapping=True, return_tensors='pt')
        offsets = encoded.pop('offset_mapping')[0].tolist()
        tokens = {k: v.to(device) for k, v in encoded.items()}
        target = config['classes'].index(row['target'])
        with torch.no_grad():
            image_feature = encoders.image(pixels)
            text_feature = masked_mean(encoders.text(**tokens).last_hidden_state, tokens['attention_mask'])
            for kind, head in heads.items():
                probabilities = head(image_feature, text_feature).softmax(-1)[0].cpu()
                expected = torch.tensor([float(predictions[kind][item_id]['p_' + c]) for c in config['classes']])
                torch.testing.assert_close(probabilities, expected, atol=1e-4, rtol=1e-3)
                if config['classes'][probabilities.argmax()] != predictions[kind][item_id]['pred_label']:
                    raise ValueError('Prediction changed when reconnecting encoders: ' + item_id + '/' + kind)
        rgb = pixels[0].cpu() * torch.tensor([.229, .224, .225])[:, None, None] + torch.tensor([.485, .456, .406])[:, None, None]
        maps[item_id + '__rgb'] = rgb.permute(1, 2, 0).clamp(0, 1).numpy()
        for kind in ['image_only', 'gated']:
            def score_image(value):
                return heads[kind](encoders.image(value), text_feature.expand(len(value), -1))[:, target]
            cam, positive_scale = gradcam(score_image, encoders.image.layer4[-1], pixels)
            maps[item_id + '__' + kind + '__cam'] = cam
            summaries.append(dict(item_id=item_id, case=row['case'], model=kind, method='Grad-CAM', target=row['target'], positive_cam_max=positive_scale))
        ids, mask = tokens['input_ids'], tokens['attention_mask']
        baseline_ids = baseline_token_ids(ids, mask, encoders.tokenizer.all_special_ids, encoders.tokenizer.pad_token_id)
        with torch.no_grad():
            embeddings = encoders.text.get_input_embeddings()(ids).detach()
            baseline = encoders.text.get_input_embeddings()(baseline_ids).detach()
        for kind in ['text_only', 'gated']:
            def score_text(value):
                expanded_mask = mask.expand(len(value), -1)
                text_value = masked_mean(encoders.text(inputs_embeds=value, attention_mask=expanded_mask).last_hidden_state, expanded_mask)
                return heads[kind](image_feature.expand(len(value), -1), text_value)[:, target]
            count = steps
            while True:
                attribution, details = integrated_gradients(score_text, embeddings, baseline, count)
                tolerance = .01 + .01 * abs(details['logit_difference'])
                if abs(details['completeness_residual']) <= tolerance:
                    break
                if count >= max_steps:
                    raise ValueError(f'IG completeness did not converge: {item_id}/{kind}: {details}')
                count = min(count * 2, max_steps)
            values = attribution.sum(-1)[0].cpu().numpy()
            maps[item_id + '__' + kind + '__token_ig'] = values
            token_strings = encoders.tokenizer.convert_ids_to_tokens(ids[0].tolist())
            for i, (token, (start, end), value) in enumerate(zip(token_strings, offsets, values)):
                token_records.append(dict(item_id=item_id, case=row['case'], model=kind, target=row['target'],
                    index=i, token=token, start=start, end=end, attention_mask=int(mask[0, i]), attribution=float(value)))
            summaries.append(dict(item_id=item_id, case=row['case'], model=kind, method='Integrated gradients',
                target=row['target'], **details, completeness_tolerance=tolerance))
    after_states = {'encoders': state_hash(encoders), **{k: state_hash(v) for k, v in heads.items()}}
    if before_states != after_states or any(p.grad is not None for m in [encoders, *heads.values()] for p in m.parameters()):
        raise ValueError('Model state or accumulated parameter gradients changed during attribution')
    if before_files != {str(p.relative_to(source)): file_hash(p) for p in protected}:
        raise ValueError('A protected experiment artifact changed during attribution')
    write_csv(output / 'selection.csv', examples, ['item_id', 'case', 'label', 'target', 'title', 'image', 'split'])
    write_csv(output / 'token_attributions.csv', token_records)
    save_json(output / 'attribution_summary.json', summaries)
    np.savez_compressed(output / 'raw_maps.npz', **maps)
    plot_attributions(examples, maps, token_records, predictions, config['classes'], results)
    save_json(output / 'metadata.json', dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), source_commit=revision(),
        source_sha256=file_hash(__file__), environment=environment(device), classes=config['classes'], seed=42,
        encoder_revision=config['text_revision'], encoder_state_sha256=before_states['encoders'],
        checkpoint_sha256={k: primary[k]['checkpoint_sha256'] for k in kinds}, protected_artifact_sha256=before_files,
        model_states_unchanged=True, prediction_reconciliation='Passed against saved probabilities and labels',
        parameter_gradients_accumulated=False, training_performed=False,
        selection='First test ID for agreement, text rescue, image rescue, non-swatch failure and swatch failure, without repetition',
        target='Fusion predicted-class logit shared across methods/models within each row',
        gradcam_layer='ResNet-18 layer4[-1]; positive CAM normalized independently per panel',
        text_baseline='PAD word embeddings for ordinary tokens; special embeddings, attention mask and positions fixed',
        ig_quadrature='Gauss–Legendre; adaptive doubling up to maximum steps', methods=METHODS,
        limitations='Conditional on companion modality, target and baseline; panel color scales are relative, not cross-modality contribution magnitudes'))
    print('Attribution complete; checkpoints, metrics, predictions and model states unchanged.', flush=True)
