import copy

import numpy as np
import pytest
import torch

from interpretability import baseline_token_ids, gradcam, integrated_gradients, select_examples, state_hash, word_scores


def test_integrated_gradients_linear_completeness():
    weights = torch.tensor([[[1., -2.], [3., 4.]]])
    value = torch.tensor([[[2., 3.], [1., -1.]]])
    baseline = torch.zeros_like(value)
    score = lambda x: (x * weights).sum((1, 2))
    attr, details = integrated_gradients(score, value, baseline, steps=8, chunk_size=3)
    torch.testing.assert_close(attr, value * weights)
    assert abs(details['completeness_residual']) < 1e-5
    assert details['steps'] == 8
    assert not attr.requires_grad


def test_ig_zero_difference_and_outer_no_grad():
    value = torch.tensor([[[1., 2.]]])
    with torch.no_grad():
        attr, details = integrated_gradients(lambda x: x.square().sum((1, 2)), value, value, steps=4)
    torch.testing.assert_close(attr, torch.zeros_like(value))
    assert details['logit_difference'] == details['completeness_residual'] == 0


def test_ig_rejects_invalid_configuration():
    value = torch.ones(1, 2, 3)
    for steps, chunk in [(1, 8), (4, 0)]:
        with pytest.raises(ValueError):
            integrated_gradients(lambda x: x.sum((1, 2)), value, value, steps, chunk)


def test_text_baseline_preserves_specials_mask_and_positions():
    ids = torch.tensor([[101, 2000, 2001, 102, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 0]])
    original = ids.clone()
    result = baseline_token_ids(ids, mask, [0, 101, 102], 0)
    assert result.tolist() == [[101, 0, 0, 102, 0]]
    torch.testing.assert_close(ids, original)


def test_wordpiece_aggregation_preserves_signed_contributions():
    title = 'Wooden chair!'
    offsets = [(0, 0), (0, 4), (4, 6), (7, 12), (12, 13), (0, 0)]
    result = word_scores(title, offsets, [0, .5, -.2, .3, -.1, 0])
    assert [v[0] for v in result] == ['Wooden', 'chair!']
    np.testing.assert_allclose([v[1] for v in result], [.3, .2])


class ToyImage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 2, 1, bias=False)
        torch.nn.init.constant_(self.conv.weight, 1.)
        self.requires_grad_(False)

    def forward(self, pixels):
        return self.conv(pixels).mean((1, 2, 3))


def test_gradcam_frozen_model_and_state_preservation():
    model = ToyImage().eval()
    before = state_hash(model)
    pixels = torch.arange(48).reshape(1, 3, 4, 4).float()
    cam, scale = gradcam(model, model.conv, pixels)
    assert cam.shape == (4, 4) and np.isfinite(cam).all()
    assert cam.min() >= 0 and cam.max() == 1 and scale > 0
    assert state_hash(model) == before
    assert all(p.grad is None for p in model.parameters())
    assert len(model.conv._forward_hooks) == 0


def test_gradcam_no_positive_evidence_and_cleanup_after_failure():
    model = ToyImage().eval()
    pixels = torch.ones(1, 3, 4, 4)
    cam, scale = gradcam(lambda x: -model(x), model.conv, pixels)
    assert not cam.any() and scale == 0
    def failing(x):
        model(x)
        raise RuntimeError('deliberate failure')
    with pytest.raises(RuntimeError, match='deliberate failure'):
        gradcam(failing, model.conv, pixels)
    assert len(model.conv._forward_hooks) == 0


def test_selection_is_deterministic_and_uses_test_pairs_only():
    cases = ['agreement', 'text', 'image', 'failure_seating', 'failure_swatch']
    rows = [dict(item_id=str(i), split='test', title='swatch' if i == 4 else 'chair') for i in range(5)]
    interactions = []
    for i, kind in enumerate(cases):
        truth = 'CHAIR'
        interactions.append(dict(item_id=str(i), true_label=truth,
            group='both_correct_fusion_correct' if i == 0 else 'disagreement_fusion_correct' if i < 3 else 'disagreement_fusion_wrong',
            image_prediction='SOFA' if i == 1 else truth,
            text_prediction='SOFA' if i == 2 else truth,
            fusion_prediction='SOFA' if i >= 3 else truth))
    predictions = {str(i): dict(pred_label=v['fusion_prediction']) for i, v in enumerate(interactions)}
    before = copy.deepcopy(rows)
    first = select_examples(rows, interactions, predictions)
    second = select_examples(rows[::-1], interactions[::-1], predictions)
    assert [r['item_id'] for r in first] == [r['item_id'] for r in second] == ['0', '1', '2', '3', '4']
    assert len({r['item_id'] for r in first}) == 5
    assert rows == before
