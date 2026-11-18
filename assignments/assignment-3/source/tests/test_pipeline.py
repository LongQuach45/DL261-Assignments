import copy
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from data import canonicalize, family_groups, feature_key, image_tensor, select_split, validate_manifest, restore_media, PairedDataset
from models import Classifier, masked_mean
from trainer import better, class_weights, predict, scores, train, weighted_loss
from utils import file_hash, seed_all


def row(item, label='CHAIR', **kwargs):
    return dict(item_id=item, label=label, domain='amazon.com', title=item, image=item,
                images=[item], brand='', model_values=[], **kwargs)


def test_canonical_marketplace_and_conflicts():
    us, uk = row('a'), row('a')
    uk['domain'] = 'amazon.co.uk'
    other = row('b'); conflict = row('b', 'SOFA')
    kept, excluded = canonicalize([uk, conflict, other, us])
    assert kept == [us] and excluded[0]['item_id'] == 'b'


def test_transitive_entity_groups():
    a, b, c = row('a'), row('b'), row('c')
    b['images'] = ['a']; c['title'] = '  B '
    assert len(family_groups([a, b, c])) == 1


def test_generic_models_do_not_merge():
    a, b = row('a'), row('b')
    for r in [a, b]:
        r['brand'], r['model_values'] = 'Example', ['generic', 'Example', '0']
    assert len(family_groups([a, b])) == 2
    a['model_values'] = b['model_values'] = ['specific-123']
    assert len(family_groups([a, b])) == 1


def test_extra_duplicate_edges():
    assert len(family_groups([row('a'), row('b')], [('a', 'b')])) == 1


def test_validation_rejects_leakage_and_missing_class():
    records = [dict(row(str(i)), group_id='shared', split=s) for i, s in enumerate(['train', 'validation', 'test'])]
    with pytest.raises(AssertionError, match='Family leakage'):
        validate_manifest(records, ['CHAIR'], minimum=0)
    records[1]['group_id'], records[2]['group_id'] = 'b', 'c'
    validate_manifest(records, ['CHAIR'], minimum=0)
    with pytest.raises(AssertionError):
        validate_manifest(records, ['CHAIR', 'SOFA'], minimum=0)


def test_stratified_family_split_reproducible():
    config = dict(classes=['CHAIR', 'GROCERY', 'RUG', 'SHOES', 'SOFA'], grocery_cap=3000, split_seed=42)
    groups = [[row(f'{c}-{i}', c)] for c in config['classes'] for i in range(1100)]
    first = select_split(copy.deepcopy(groups), config)
    second = select_split(copy.deepcopy(groups[::-1]), config)
    assert [(r['item_id'], r['split']) for r in first] == [(r['item_id'], r['split']) for r in second]


def test_padding_pooling():
    states = torch.tensor([[[2., 4.], [4., 6.], [999., 999.]]])
    assert torch.equal(masked_mean(states, torch.tensor([[1, 1, 0]])), torch.tensor([[3., 5.]]))
    assert torch.equal(masked_mean(states, torch.tensor([[0, 0, 0]])), torch.zeros(1, 2))


def test_preprocessing_aspect_padding(tmp_path):
    path = tmp_path / 'wide.png'
    Image.new('RGB', (200, 50), (255, 0, 0)).save(path)
    tensor = image_tensor(path)
    assert tensor.shape == (3, 224, 224) and torch.isfinite(tensor).all()
    restored = tensor * torch.tensor([.229, .224, .225])[:, None, None] + torch.tensor([.485, .456, .406])[:, None, None]
    torch.testing.assert_close(restored[:, 0, 0], torch.ones(3))
    torch.testing.assert_close(restored[:, 112, 112], torch.tensor([1., 0., 0.]))


def test_dataset_preserves_text_image_identity(tmp_path):
    path = tmp_path / 'images/original/a.png'
    path.parent.mkdir(parents=True)
    Image.new('RGB', (24, 24), 'red').save(path)
    dataset = PairedDataset([dict(path='a.png', title='original title', item_id='product-a')], tmp_path)
    image, title, item = dataset[0]
    assert len(dataset) == 1 and title == 'original title' and item == 'product-a'
    assert image.shape == (3, 224, 224)


@pytest.mark.parametrize('kind', ['image_only', 'text_only', 'concat', 'gated', 'fixed_gate'])
def test_heads_and_gradient(kind):
    model = Classifier(kind)
    output = model(torch.randn(3, 512), torch.randn(3, 768))
    assert output.shape == (3, 5)
    output.sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError, match='abstain'):
        model(torch.zeros(1, 512), torch.zeros(1, 768), remove='both')


def test_fixed_gate_is_equal_weight_and_diagnostics_bypass_bias():
    model = Classifier('fixed_gate')
    a, b = torch.randn(2, 512), torch.randn(2, 768)
    expected = model.head(.5 * model.image_projection(a) + .5 * model.text_projection(b))
    torch.testing.assert_close(model(a, b), expected)
    torch.testing.assert_close(model(a, b, remove='image'), model.head(model.text_projection(b)))
    assert model.gate is None


def test_gate_ablation_shared_initialization():
    seed_all(42); learned = Classifier('gated')
    seed_all(42); fixed = Classifier('fixed_gate')
    for name, value in fixed.state_dict().items():
        torch.testing.assert_close(value, learned.state_dict()[name])
    assert sum(p.numel() for p in learned.parameters()) - sum(p.numel() for p in fixed.parameters()) == 131328


def test_checkpoint_selection_ties():
    best = dict(val_f1=.8, val_loss=.4, epoch=3)
    assert better(dict(val_f1=.8, val_loss=.3, epoch=4), best)
    assert not better(dict(val_f1=.8, val_loss=.4, epoch=4), best)
    assert not better(dict(val_f1=.7, val_loss=.1, epoch=1), best)


def test_class_weights_and_global_weighted_loss():
    labels = torch.tensor([0, 0, 0, 1])
    weights = class_weights(labels, 2)
    torch.testing.assert_close(weights, torch.tensor([2/3, 2.]))
    logits = torch.tensor([[2., 0.], [0., 2.], [1., 0.], [0., 1.]])
    expected = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
    assert weighted_loss(logits, labels, weights) == expected.item()
    with pytest.raises(ValueError):
        class_weights(labels, 3)


def test_cache_identity_tracks_pair_and_preprocessing():
    records = [dict(item_id='x', sha256='abc', title='a chair', split='train')]
    config = dict(image_weights='IMAGENET1K_V1', text_model='distilbert', text_revision='a', image_size=224, max_tokens=64)
    original = feature_key(records, config)
    for field, value in [('title', 'different'), ('split', 'test'), ('sha256', 'changed')]:
        changed = copy.deepcopy(records); changed[0][field] = value
        assert feature_key(changed, config) != original
    assert feature_key(records, dict(config, text_revision='b')) != original


def test_restore_rejects_changed_source_bytes(tmp_path):
    path = tmp_path / 'images/original/a.png'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'changed source')
    with pytest.raises(ValueError, match='Source image changed'):
        restore_media([dict(item_id='a', path='a.png', sha256='not-the-hash')], tmp_path)


def test_unimodal_does_not_consume_other_features():
    image, text = torch.randn(2, 512), torch.randn(2, 768)
    a, b = Classifier('image_only'), Classifier('text_only')
    torch.testing.assert_close(a(image, text), a(image, text + 100))
    torch.testing.assert_close(b(image, text), b(image + 100, text))


def test_cpu_training_checkpoint_roundtrip(tmp_path):
    seed_all(42)
    labels = torch.tensor(list(range(5)) * 12)
    features = dict(image=torch.randn(60, 512), text=torch.randn(60, 768), labels=labels,
        splits=['train'] * 40 + ['validation'] * 10 + ['test'] * 10)
    config = dict(classes=['CHAIR', 'GROCERY', 'RUG', 'SHOES', 'SOFA'], hidden_dim=256, learning_rate=.001, weight_decay=.0001, epochs=2, batch_size=10)
    # Absolute temp paths are valid for isolated tests; public run records use portable source-relative paths.
    from trainer import load_checkpoint
    record = train('gated', 42, features, config, torch.device('cpu'), tmp_path / 'results', tmp_path / 'checkpoints', {'test': True})
    record['checkpoint'] = str(tmp_path / 'checkpoints' / Path(record['checkpoint']).name)
    model = load_checkpoint(record, torch.device('cpu'))
    indices = torch.arange(50, 60)
    first = predict(model, features, indices, torch.device('cpu'))
    second = predict(load_checkpoint(record, torch.device('cpu')), features, indices, torch.device('cpu'))
    torch.testing.assert_close(first, second)
    assert len(list((tmp_path / 'results' / 'runs').glob('*/history.csv'))) == 1
    assert record['checkpoint_sha256'] == file_hash(record['checkpoint'])


def test_frozen_encoder_train_and_buffers(monkeypatch):
    import models.encoders as module
    class TinyImage(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.bn = torch.nn.BatchNorm1d(4); self.fc = torch.nn.Identity()
    monkeypatch.setattr(module, 'resnet18', lambda **kw: TinyImage())
    monkeypatch.setattr(module.AutoTokenizer, 'from_pretrained', lambda *a, **kw: object())
    monkeypatch.setattr(module.AutoModel, 'from_pretrained', lambda *a, **kw: torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(.5)))
    model = module.Encoders(dict(image_weights='IMAGENET1K_V1', text_model='fake', text_revision='fake'))
    before = model.image.bn.running_mean.clone()
    model.train()
    assert not model.training and not model.image.bn.training and not model.text.training
    assert all(not p.requires_grad for p in model.parameters())
    model.image.bn(torch.ones(3, 4))
    torch.testing.assert_close(before, model.image.bn.running_mean)
