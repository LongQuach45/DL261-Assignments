"""Validation-selected frozen-feature experiments with complete run provenance."""
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch import nn

from models import Classifier
from utils import digest, file_hash, save_json, seed_all, synchronize, timed, write_csv


def scores(target, pred, classes=5):
    return dict(accuracy=float(accuracy_score(target, pred)),
                macro_f1=float(f1_score(target, pred, labels=list(range(classes)), average='macro', zero_division=0)))


def better(candidate, best):
    # Max F1, min validation loss, min epoch.
    return best is None or (candidate['val_f1'], -candidate['val_loss'], -candidate['epoch']) > (best['val_f1'], -best['val_loss'], -best['epoch'])


def class_weights(labels, classes):
    counts = torch.bincount(labels, minlength=classes)
    if (counts == 0).any():
        raise ValueError('Missing training class')
    return len(labels) / (classes * counts.float())


@torch.no_grad()
def predict(model, features, indices, device, batch_size=32, remove=None):
    model.eval()
    logits = []
    for offset in range(0, len(indices), batch_size):
        ids = indices[offset:offset + batch_size]
        logits.append(model(features['image'][ids].to(device), features['text'][ids].to(device), remove=remove).cpu())
    return torch.cat(logits)


def weighted_loss(logits, targets, weights):
    # Aggregate globally, rather than incorrectly averaging batch-normalized weighted losses.
    return nn.functional.cross_entropy(logits, targets, weight=weights).item()


def train(kind, seed, features, config, device, results, checkpoints, provenance):
    seed_all(seed)
    run_id = f'{kind}_seed{seed}_{digest(json.dumps(provenance, sort_keys=True))[:10]}'
    directory = Path(results) / 'runs' / run_id
    directory.mkdir(parents=True, exist_ok=True)
    model = Classifier(kind, len(config['classes']), config['hidden_dim']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    train_ids = torch.tensor([i for i, s in enumerate(features['splits']) if s == 'train'])
    val_ids = torch.tensor([i for i, s in enumerate(features['splits']) if s == 'validation'])
    weights = class_weights(features['labels'][train_ids], len(config['classes']))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    generator = torch.Generator().manual_seed(seed)
    checkpoint = Path(checkpoints) / f'{kind}_seed{seed}_best.pth'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best, history = None, []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        order = train_ids[torch.randperm(len(train_ids), generator=generator)]
        numerator = denominator = 0.0
        for offset in range(0, len(order), config['batch_size']):
            ids = order[offset:offset + config['batch_size']]
            target = features['labels'][ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(features['image'][ids].to(device), features['text'][ids].to(device))
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            mass = weights[features['labels'][ids]].sum().item()
            numerator += loss.item() * mass
            denominator += mass
        logits = predict(model, features, val_ids, device, config['batch_size'])
        metrics = scores(features['labels'][val_ids], logits.argmax(1), len(config['classes']))
        row = dict(epoch=epoch, train_loss=numerator / denominator,
            val_loss=weighted_loss(logits, features['labels'][val_ids], weights), val_acc=metrics['accuracy'], val_f1=metrics['macro_f1'])
        history.append(row)
        if better(row, best):
            best = row
            torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, kind=kind,
                seed=seed, config=config, run_id=run_id, provenance=provenance, best=best), checkpoint)
        write_csv(directory / 'history.csv', history)
        print(f'{kind} seed={seed} epoch={epoch:02} val_F1={row["val_f1"]:.4f}', flush=True)
    synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None
    record = dict(run_id=run_id, model=kind, seed=seed, best=best, train_time_s=elapsed,
        trainable_params=sum(p.numel() for p in model.parameters()), checkpoint=str(Path(checkpoint.parent.name) / checkpoint.name),
        checkpoint_sha256=file_hash(checkpoint), provenance=provenance, peak_gpu_allocated_mb=peak,
        peak_memory_note='CUDA allocator peak' if peak is not None else 'Allocator peak unavailable on MPS; live memory sampled separately',
        process_rss_mb=psutil.Process().memory_info().rss / 2**20)
    save_json(directory / 'run.json', record)
    return record


def load_checkpoint(record, device):
    checkpoint = Path(record['checkpoint'])
    if not checkpoint.is_absolute():
        checkpoint = Path(__file__).resolve().parent / checkpoint
    if file_hash(checkpoint) != record['checkpoint_sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = Classifier(saved['kind'], len(saved['config']['classes']), saved['config']['hidden_dim']).to(device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    return model


def evaluate(record, features, rows, config, device, results, encoder_params):
    model = load_checkpoint(record, device)
    test_ids = torch.tensor([i for i, s in enumerate(features['splits']) if s == 'test'])
    logits = predict(model, features, test_ids, device, config['batch_size'])
    second = predict(load_checkpoint(record, device), features, test_ids, device, config['batch_size'])
    torch.testing.assert_close(logits, second, atol=1e-6, rtol=1e-5)
    probs = logits.softmax(1).numpy()
    target = features['labels'][test_ids].numpy()
    predictions = probs.argmax(1)
    metrics = scores(target, predictions, len(config['classes']))
    directory = Path(results) / 'runs' / record['run_id']
    output = []
    for j, index in enumerate(test_ids.tolist()):
        output.append(dict(item_id=rows[index]['item_id'], true_label=config['classes'][target[j]],
            pred_label=config['classes'][predictions[j]], confidence=float(probs[j].max()),
            **{f'p_{c}': float(probs[j, k]) for k, c in enumerate(config['classes'])}))
    write_csv(directory / 'predictions.csv', output)
    precision, recall, f1, support = precision_recall_fscore_support(target, predictions, labels=list(range(len(config['classes']))), zero_division=0)
    write_csv(directory / 'per_class_metrics.csv', [dict(Class=c, Precision=float(precision[i]), Recall=float(recall[i]), F1=float(f1[i]), Support=int(support[i])) for i, c in enumerate(config['classes'])])
    batch = test_ids[:config['batch_size']]
    image, text = features['image'][batch].to(device), features['text'][batch].to(device)
    with torch.no_grad():
        latency = timed(lambda: model(image, text), device)
    result = dict(Model=record['model'], Seed=record['seed'], Run_ID=record['run_id'],
        Best_Epoch=record['best']['epoch'], Best_Val_Acc=record['best']['val_acc'], Best_Val_F1=record['best']['val_f1'],
        Test_Acc=metrics['accuracy'], Test_Macro_F1=metrics['macro_f1'],
        Total_Params=record['trainable_params'] + encoder_params[record['model']], Trainable_Params=record['trainable_params'],
        Train_Time_s=record['train_time_s'], Feature_Extraction_s=features['extraction_seconds'],
        Head_Latency_ms_Batch=latency, Timing_Batch_Size=len(batch), Head_Latency_ms_Per_Pair=latency / len(batch),
        Peak_GPU_Allocated_MB=record['peak_gpu_allocated_mb'], Checkpoint_SHA256=record['checkpoint_sha256'])
    save_json(directory / 'evaluation.json', result)
    return result
