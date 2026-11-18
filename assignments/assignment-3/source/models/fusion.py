"""Trainable heads for frozen image/text representations."""
import torch
from torch import nn


class Classifier(nn.Module):
    def __init__(self, kind, classes=5, hidden=256, image_dim=512, text_dim=768):
        super().__init__()
        if kind not in {'image_only', 'text_only', 'concat', 'gated', 'fixed_gate'}:
            raise ValueError(kind)
        self.kind = kind
        if kind == 'image_only':
            self.head = nn.Linear(image_dim, classes)
        elif kind == 'text_only':
            self.head = nn.Linear(text_dim, classes)
        elif kind == 'concat':
            self.head = nn.Sequential(nn.Linear(image_dim + text_dim, hidden), nn.ReLU(), nn.Linear(hidden, classes))
        else:
            self.image_projection = nn.Sequential(nn.Linear(image_dim, hidden), nn.Tanh())
            self.text_projection = nn.Sequential(nn.Linear(text_dim, hidden), nn.Tanh())
            self.head = nn.Linear(hidden, classes)
            # Shared projections/classifier initialize identically for each paired ablation seed.
            self.gate = nn.Linear(hidden * 2, hidden) if kind == 'gated' else None

    def forward(self, image, text, remove=None):
        if remove == 'both':
            raise ValueError('Both modalities absent: abstain')
        if self.kind == 'image_only':
            return self.head(image)
        if self.kind == 'text_only':
            return self.head(text)
        if self.kind == 'concat':
            image = torch.zeros_like(image) if remove == 'image' else image
            text = torch.zeros_like(text) if remove == 'text' else text
            return self.head(torch.cat([image, text], dim=-1))
        image, text = self.image_projection(image), self.text_projection(text)
        if remove == 'image':
            fused = text
        elif remove == 'text':
            fused = image
        else:
            gate = torch.sigmoid(self.gate(torch.cat([image, text], dim=-1))) if self.gate is not None else 0.5
            fused = gate * image + (1 - gate) * text
        return self.head(fused)
