"""Library pretrained encoders; no backbone parameters or buffers are updated."""
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from transformers import AutoModel, AutoTokenizer


def masked_mean(states, mask):
    weights = mask.unsqueeze(-1).to(states.dtype)
    return (states * weights).sum(1) / weights.sum(1).clamp_min(1)


class Encoders(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image = resnet18(weights=ResNet18_Weights[config['image_weights']])
        self.image.fc = nn.Identity()
        self.tokenizer = AutoTokenizer.from_pretrained(config['text_model'], revision=config['text_revision'])
        self.text = AutoModel.from_pretrained(config['text_model'], revision=config['text_revision'])
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, images, tokens):
        return self.image(images), masked_mean(self.text(**tokens).last_hidden_state, tokens['attention_mask'])
