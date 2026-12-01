"""Recorded metrics, multimodal interaction, qualitative evidence and timing."""
import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from data import image_tensor
from models import Encoders
from trainer import load_checkpoint, predict, scores
from utils import save_json, timed, write_csv


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def grid(records, root, path, title, limit=9):
    if not records:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.axis('off')
        ax.text(.5, .5, 'No observed cases in this evaluation subset', ha='center', va='center')
        ax.set_title(title)
        save_plot(fig, path)
        return
    records = records[:limit]
    fig, axes = plt.subplots((len(records) + 2) // 3, 3, figsize=(15, 4.6 * ((len(records) + 2) // 3)), squeeze=False)
    import textwrap
    for ax in axes.flat:
        ax.axis('off')
    for ax, r in zip(axes.flat, records):
        with Image.open(Path(root) / 'images/original' / r['path']) as im:
            ax.imshow(im.convert('RGB'))
        text = '\n'.join(textwrap.wrap(r['title'], 46)[:3])
        ax.set_title(f'{r["item_id"]}\n{text}', fontsize=9)
        ax.text(0.5, -0.03, r.get('annotation', r['label']), transform=ax.transAxes, ha='center', va='top', fontsize=9)
    fig.suptitle(title + '\nImages © Amazon.com / ABO / CC BY 4.0', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_plot(fig, path)


def interaction_examples(rows, interaction, name):
    paired = list(zip(rows, interaction))
    if name == 'support':
        # Show agreement plus rescue in both directions instead of only the first common class.
        predicates = [lambda v: v['group'] == 'both_correct_fusion_correct',
            lambda v: v['group'] == 'disagreement_fusion_correct' and v['image_prediction'] != v['true_label'],
            lambda v: v['group'] == 'disagreement_fusion_correct' and v['text_prediction'] != v['true_label']]
        chosen = [pair for condition in predicates for pair in [p for p in paired if condition(p[1])][:3]]
    else:
        chosen = [p for p in paired if p[1]['group'] in {'disagreement_fusion_wrong', 'both_correct_fusion_failure'}][:9]
    return [dict(r, annotation=f'True {v["true_label"]}; image {v["image_prediction"]}\nText {v["text_prediction"]}; fusion {v["fusion_prediction"]}') for r, v in chosen]


def error_taxonomy(rows, predictions):
    groups = collections.defaultdict(list)
    for row, pred in zip(rows, predictions):
        if pred['true_label'] == pred['pred_label']:
            continue
        group = 'title_contains_swatch' if 'swatch' in row['title'].casefold() else ('other_seating_confusion' if {pred['true_label'], pred['pred_label']} <= {'CHAIR', 'SOFA'} else 'other_confusion')
        groups[group].append(row['item_id'])
    total = sum(len(ids) for ids in groups.values())
    return [dict(Group=g, Count=len(ids), Rate_All_Test=len(ids) / len(rows), Rate_All_Errors=len(ids) / total,
        Example_IDs='|'.join(ids[:5])) for g, ids in sorted(groups.items())]


def analyze(rows, features, config, device, root, results, encoders=None):
    results = Path(results)
    classes = config['classes']
    counts = [dict(Class=c, **{s: sum(r['label'] == c and r['split'] == s for r in rows) for s in ['train', 'validation', 'test']}) for c in classes]
    write_csv(results / 'eda_class_counts.csv', counts)
    samples = [next(r for r in rows if r['label'] == c and r['split'] == 'train') for c in classes]
    from report_figures import plot_training_pairs, plot_conflict_pairs
    plot_training_pairs(samples, root, results / 'eda_samples.png')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist([int(r['width']) for r in rows], bins=30); axes[0].set_xlabel('Image width (pixels)')
    axes[1].hist([int(r['width']) / int(r['height']) for r in rows], bins=30); axes[1].set_xlabel('Width / height')
    axes[2].hist(features['token_lengths'], bins=30); axes[2].set_xlabel('Title token count (special tokens included)')
    save_plot(fig, results / 'eda_dimensions.png')
    fig, axes = plt.subplots(1, 5, figsize=(15, 4))
    for ax, r in zip(axes, samples):
        pixel = image_tensor(Path(root) / 'images/original' / r['path'])
        restored = pixel * torch.tensor([0.229, 0.224, 0.225])[:, None, None] + torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        ax.imshow(restored.permute(1, 2, 0).clamp(0, 1)); ax.set_title(r['label']); ax.axis('off')
    fig.suptitle('Preprocessed batch: RGB 3×224×224, white padding; images © Amazon.com, CC BY 4.0')
    save_plot(fig, results / 'preprocessed_batch.png')
    lengths = np.asarray(features['token_lengths'])
    save_json(results / 'eda_summary.json', dict(paired_samples=len(rows), title_token_min=int(lengths.min()),
        title_token_median=float(np.median(lengths)), title_token_max=int(lengths.max()), truncated_titles=int((lengths > config['max_tokens']).sum()),
        selected_image_bytes=sum(int(r['bytes']) for r in rows),
        pair_quality='All images decoded; titles nonempty and image IDs join the same product. Semantic review is sampled, not exhaustive.',
        raw_image_missing_policy='Fetch retries then exclusion logged before splitting',
        feature_extraction_seconds=features['extraction_seconds']))
    records = json.loads((results / 'run_index.json').read_text())
    all_runs = read_csv(results / 'comparison_runs.csv')
    aggregates = []
    for kind in config['models']:
        group = [r for r in all_runs if r['Model'] == kind]
        for metric in ['Best_Val_F1', 'Test_Acc', 'Test_Macro_F1', 'Train_Time_s']:
            values = [float(r[metric]) for r in group]
            aggregates.append(dict(Model=kind, Metric=metric, Runs=len(values), Mean=float(np.mean(values)), Std=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0))
    write_csv(results / 'comparison_aggregate.csv', aggregates)
    primary = {r['model']: r for r in records if r['seed'] == 42}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    predictions = {}
    test_rows = [r for r in rows if r['split'] == 'test']
    for kind, record in primary.items():
        directory = results / 'runs' / record['run_id']
        history = read_csv(directory / 'history.csv')
        for ax, key in zip(axes, ['train_loss', 'val_loss', 'val_f1']):
            ax.plot([int(r['epoch']) for r in history], [float(r[key]) for r in history], label=kind)
            ax.set_xlabel('Epoch'); ax.set_ylabel(key)
        prediction = read_csv(directory / 'predictions.csv')
        predictions[kind] = prediction
        true = [classes.index(r['true_label']) for r in prediction]
        pred = [classes.index(r['pred_label']) for r in prediction]
        cm = confusion_matrix(true, pred, labels=list(range(len(classes))))
        figure, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=[c.title() for c in classes]).plot(ax=ax, colorbar=False, xticks_rotation=25)
        ax.set_title(kind + ': seed 42 test predictions')
        save_plot(figure, results / f'cm_{kind}.png')
        enriched = [dict(r, annotation=f'True: {p["true_label"]}; predicted: {p["pred_label"]}\nConfidence: {float(p["confidence"]):.3f}') for r, p in zip(test_rows, prediction)]
        correct = [(r, p) for r, p in zip(enriched, prediction) if p['true_label'] == p['pred_label']]
        failures = [(r, p) for r, p in zip(enriched, prediction) if p['true_label'] != p['pred_label']]
        chosen = [r for r, _ in sorted(correct, key=lambda v: -float(v[1]['confidence']))[:3]]
        chosen += [r for r, _ in sorted(correct, key=lambda v: float(v[1]['confidence']))[:3]]
        chosen += [r for r, _ in sorted(failures, key=lambda v: -float(v[1]['confidence']))[:3]]
        grid(chosen, root, results / f'examples_{kind}.png', f'{kind}: confident correct / difficult correct / failures')
        errors = collections.Counter((p['true_label'], p['pred_label']) for p in prediction if p['true_label'] != p['pred_label'])
        write_csv(results / f'top_confused_pairs_{kind}.csv', [dict(True_Class=t, Predicted_Class=p, Count=n, Rate_All_Test=n / len(prediction)) for (t, p), n in errors.most_common()], ['True_Class', 'Predicted_Class', 'Count', 'Rate_All_Test'])
        write_csv(results / f'error_taxonomy_{kind}.csv', error_taxonomy(test_rows, prediction), ['Group', 'Count', 'Rate_All_Test', 'Rate_All_Errors', 'Example_IDs'])
    axes[-1].legend(fontsize=8)
    save_plot(fig, results / 'all_models_curves.png')
    if {'image_only', 'text_only', 'gated'} <= predictions.keys():
        interaction = []
        for i, r in enumerate(test_rows):
            a, b, f = [predictions[k][i]['pred_label'] for k in ['image_only', 'text_only', 'gated']]
            truth = r['label']
            if a == b == truth:
                group = 'both_correct_fusion_correct' if f == truth else 'both_correct_fusion_failure'
            elif a != b:
                group = 'disagreement_fusion_correct' if f == truth else 'disagreement_fusion_wrong'
            else:
                group = 'both_wrong_fusion_rescue' if f == truth else 'both_wrong_fusion_wrong'
            interaction.append(dict(item_id=r['item_id'], true_label=truth, image_prediction=a, text_prediction=b, fusion_prediction=f, group=group))
        write_csv(results / 'modality_interaction_cases.csv', interaction)
        frequency = collections.Counter(r['group'] for r in interaction)
        write_csv(results / 'modality_interaction_summary.csv', [dict(Group=g, Count=n, Rate=n / len(interaction)) for g, n in sorted(frequency.items())])
        for name in ['support', 'conflict']:
            chosen = interaction_examples(test_rows, interaction, name)
            if name == 'conflict':
                plot_conflict_pairs(chosen, interaction, root, results / 'modality_conflict.png')
            else:
                grid(chosen, root, results / f'modality_{name}.png', f'Modality {name}: prediction-level evidence (not semantic ground truth)')
    test_ids = torch.tensor([i for i, r in enumerate(rows) if r['split'] == 'test'])
    diagnostics = []
    for kind in ['concat', 'gated', 'fixed_gate']:
        if kind not in primary:
            continue
        model = load_checkpoint(primary[kind], device)
        for remove in ['image', 'text']:
            logits = predict(model, features, test_ids, device, config['batch_size'], remove)
            diagnostics.append(dict(Model=kind, Removed_Modality=remove, **scores(features['labels'][test_ids], logits.argmax(1), len(classes))))
    write_csv(results / 'modality_removal_diagnostics.csv', diagnostics, ['Model', 'Removed_Modality', 'accuracy', 'macro_f1'])
    write_csv(results / 'ablation_gate_summary.csv', [r for r in all_runs if r['Model'] in ['gated', 'fixed_gate']], list(all_runs[0]))
    benchmark(primary, rows, config, device, root, results, encoders)


def benchmark(primary, rows, config, device, root, results, encoders=None):
    encoders = encoders or Encoders(config)
    encoders.to(device).eval()
    sample = [r for r in rows if r['split'] == 'test'][:config['batch_size']]
    paths = [Path(root) / 'images/original' / r['path'] for r in sample]
    titles = [r['title'] for r in sample]
    measurements = []
    for kind, record in primary.items():
        model = load_checkpoint(record, device)
        def inputs():
            image = torch.stack([image_tensor(p) for p in paths]).to(device) if kind != 'text_only' else torch.empty(len(sample), 3, 224, 224, device=device)
            tokens = encoders.tokenizer(titles, max_length=config['max_tokens'], padding=True, truncation=True, return_tensors='pt') if kind != 'image_only' else None
            return image, {k: v.to(device) for k, v in tokens.items()} if tokens is not None else None
        def forward(image, tokens):
            a = encoders.image(image) if kind != 'text_only' else torch.zeros(len(sample), 512, device=device)
            if kind != 'image_only':
                from models import masked_mean
                b = masked_mean(encoders.text(**tokens).last_hidden_state, tokens['attention_mask'])
            else:
                b = torch.zeros(len(sample), 768, device=device)
            return model(a, b)
        pixels, tokens = inputs()
        with torch.no_grad():
            model_ms = timed(lambda: forward(pixels, tokens), device)
            e2e_ms = timed(lambda: forward(*inputs()), device)
        measurements.append(dict(Model=kind, Batch_Size=len(sample), Model_ms_Batch=model_ms,
            Model_ms_Per_Pair=model_ms / len(sample), End_to_End_ms_Batch=e2e_ms,
            End_to_End_ms_Per_Pair=e2e_ms / len(sample), Warmup=5, Repeats=20,
            MPS_Current_Allocated_MB=torch.mps.current_allocated_memory() / 2**20 if device.type == 'mps' else None,
            Memory_Note='Live MPS allocation after timing; not peak; shared encoders loaded',
            Timing_Note='End-to-end includes cached-disk decode, resize, tokenization, transfer, encoders, classifier; excludes network download'))
    write_csv(results / 'compute_summary.csv', measurements)
