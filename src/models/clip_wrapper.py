from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer


class FrozenCLIP(nn.Module):
    """CLIP with every parameter frozen and the backbone pinned to eval mode."""

    def __init__(self, clip: CLIPModel, tokenizer: CLIPTokenizer) -> None:
        super().__init__()
        self.clip = clip.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.context_length: int = clip.config.text_config.max_position_embeddings  # L = 77

    def train(self, mode: bool = True) -> "FrozenCLIP":
        super().train(mode)
        self.clip.eval()
        return self

    @property
    def device(self) -> torch.device:
        return self.clip.logit_scale.device

    @property
    def logit_scale(self) -> torch.Tensor:
        return self.clip.logit_scale.exp()

    def tokenize(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            list(texts),
            padding="max_length",
            max_length=self.context_length,
            truncation=True,
            return_tensors="pt",
        )
        return tokens["input_ids"].to(self.device)  # (C, L)

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.clip.get_image_features(pixel_values=pixel_values.to(self.device))  # (N, D)
        return F.normalize(feats, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        # No padding mask: under causal attention, pads after [EOS] cannot affect the pooled [EOS] state.
        feats = self.clip.get_text_features(input_ids=self.tokenize(texts))  # (C, D)
        return F.normalize(feats, dim=-1)

    def class_embeddings(self, classnames: Sequence[str], templates: Sequence[str]) -> torch.Tensor:
        """Prompt-ensembled classifier: mean of per-template unit vectors, re-projected to the sphere."""
        per_template = torch.stack(
            [self.encode_text([t.format(c) for c in classnames]) for t in templates]
        )  # (T, C, D)
        return F.normalize(per_template.mean(dim=0), dim=-1)  # (C, D)


def build_frozen_clip(name: str, device: torch.device | str = "cpu") -> FrozenCLIP:
    return FrozenCLIP(CLIPModel.from_pretrained(name), CLIPTokenizer.from_pretrained(name)).to(device)
