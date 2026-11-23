"""Frozen local DINOv3-web + metadata-selected head, aligned with baseline.py:1-6.

Reuse the project's encoder and probe forward implementations, as used by
scripts/train_refiner.py:frozen_draft. No image processor resizes inputs, no
repository-id lookup occurs and inference never opens an annotation file.
"""
import json
from pathlib import Path
import sys

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from looproad.encoders.huggingface import DinoV3WebViTL16Encoder
from looproad.models.linear_probe import LinearProbe

ENCODER_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')


def probe_from_metadata(metadata):
    """Build only known frozen heads; absent metadata preserves legacy BN math."""
    head_type = metadata.get('head', 'bn_linear')
    if head_type == 'bn_linear':
        return LinearProbe(1024, head_type='bn_linear')
    if head_type == 'conv_up':
        config = json.loads(metadata['head_config'])
        if config != dict(in_channels=1024, input_layers=1, draft_layers='last'):
            raise ValueError('Submission conv_up supports only the A1-i last-layer configuration')
        from looproad.models.draft_head import ConvUpDraftHead
        return ConvUpDraftHead(config['in_channels'], config['input_layers'])
    raise ValueError(f'Unsupported frozen draft head: {head_type}')



def d4_transform(array, code, inverse=False):
    """Research order: rotate then flip; inverse flip then inverse rotation."""
    if code not in range(8):
        raise ValueError("D4 code must be in 0..7")
    if inverse:
        if code >= 4:
            array = array.flip((-1,))
        return array.rot90(-(code % 4), (-2, -1))
    rotated = array.rot90(code % 4, (-2, -1))
    return rotated.flip((-1,)) if code >= 4 else rotated


@torch.no_grad()
def draft_features(encoder, probe, images, draft_tta="none"):
    """Eight encoder calls for d4; retain only original-view refiner features."""
    if draft_tta not in ("none", "d4"):
        raise ValueError("draft_tta must be none or d4")
    features = encoder(images)
    logits = probe(features).float()
    if draft_tta == "d4":
        logits = logits.clone()
        for code in range(1, 8):
            view = d4_transform(images, code).contiguous()
            answer = probe(encoder(view)).float()
            logits.add_(d4_transform(answer, code, inverse=True))
        logits.div_(8)
    return features, logits


def load_probe(checkpoint):
    """Tensor-only head load including BN buffers; no pickle at inference."""
    with safe_open(str(checkpoint), framework='pt', device='cpu') as reader:
        metadata = reader.metadata() or {}
    probe = probe_from_metadata(metadata)
    probe.load_state_dict(load_file(str(checkpoint), device='cpu'), strict=True)
    probe.draft_tta = metadata.get('draft_tta', 'none')
    if probe.draft_tta not in ('none', 'd4'):
        raise ValueError('Unsupported draft_tta metadata')
    return probe.requires_grad_(False).eval()


class FrozenBaseline(nn.Module):
    feature_channels = 1024

    def __init__(self, encoder, probe):
        super().__init__()
        self.encoder, self.probe = encoder, probe
        self.draft_tta = getattr(probe, "draft_tta", "none")
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Freeze BN running statistics even when a caller invokes train().
        super().train(False)
        return self

    def forward(self, images):
        if images.shape[1:] != (3, 1024, 1024):
            raise ValueError('The submitted model requires full 1024x1024 RGB images; no resizing is applied')
        with torch.no_grad():
            features, initial_logits = draft_features(self.encoder, self.probe, images, self.draft_tta)
        if features.shape[1:] != (1024, 64, 64) or initial_logits.shape != (images.shape[0], 1, 1024, 1024):
            raise ValueError('Frozen baseline output shape violates the feature/logit contract')
        return features, initial_logits


def load_baseline(checkpoint, encoder_dir, device):
    """Load only explicitly supplied files, including normalization statistics."""
    directory = Path(encoder_dir).resolve(strict=True)
    if not directory.is_dir() or any(not (directory/name).is_file() for name in ENCODER_FILES):
        raise FileNotFoundError('Encoder directory must contain config.json, preprocessor_config.json and model.safetensors')
    processor = json.loads((directory/'preprocessor_config.json').read_text())
    mean, std = processor['image_mean'], processor['image_std']
    if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
        raise ValueError('Invalid three-channel normalization configuration')
    backbone = AutoModel.from_pretrained(str(directory), local_files_only=True, attn_implementation='sdpa')
    encoder = DinoV3WebViTL16Encoder(backbone, mean, std, autocast_bf16=True)
    if encoder.out_channels != 1024 or encoder.patch_size != 16:
        raise ValueError('Expected DINOv3 ViT-L/16 features with 1024 channels')
    probe = load_probe(checkpoint)
    return FrozenBaseline(encoder, probe).to(device).eval()
