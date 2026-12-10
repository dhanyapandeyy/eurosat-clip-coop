from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer


def build_causal_mask(batch_size: int, seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Additive mask: finfo.min strictly above the diagonal (token i attends to j <= i), 0 elsewhere."""
    mask = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device).triu(diagonal=1)
    return mask[None, None].expand(batch_size, 1, seq_len, seq_len)  # (K, 1, L, L)


def encode_text_from_embeds(clip: CLIPModel, prompts: torch.Tensor, eot_indices: torch.Tensor) -> torch.Tensor:
    """CLIPTextTransformer.forward driven by token embeddings instead of input_ids; returns unit-norm (K, D)."""
    text_model = clip.text_model
    num_prompts, seq_len, _ = prompts.shape
    hidden = text_model.embeddings(inputs_embeds=prompts)  # (K, L, W), adds positional embeddings
    causal_mask = build_causal_mask(num_prompts, seq_len, hidden.dtype, hidden.device)  # (K, 1, L, L)
    hidden = text_model.encoder(inputs_embeds=hidden, causal_attention_mask=causal_mask).last_hidden_state
    hidden = text_model.final_layer_norm(hidden)  # (K, L, W)
    pooled = hidden[torch.arange(num_prompts, device=hidden.device), eot_indices]  # (K, W)
    return F.normalize(clip.text_projection(pooled), dim=-1)  # (K, D)


class PromptLearner(nn.Module):
    """Unified context [SOS] v_1 .. v_M [CLASS] . [EOS] shared by all classes (Zhou et al., 2022)."""

    def __init__(
        self,
        clip: CLIPModel,
        tokenizer: CLIPTokenizer,
        classnames: Sequence[str],
        n_ctx: int = 16,
        ctx_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        width = clip.config.text_config.hidden_size  # W: text transformer width, not projection dim
        self.n_ctx = n_ctx
        self.context_length: int = clip.config.text_config.max_position_embeddings  # L = 77
        self.ctx = nn.Parameter(torch.empty(n_ctx, width))  # (M, W)
        nn.init.normal_(self.ctx, std=ctx_init_std)
        self.set_classnames(clip, tokenizer, classnames)

    @torch.no_grad()
    def set_classnames(self, clip: CLIPModel, tokenizer: CLIPTokenizer, classnames: Sequence[str]) -> None:
        """(Re)build frozen [SOS] / [CLASS . EOS PAD] embeddings; ctx is untouched, enabling novel-class transfer."""
        placeholder = " ".join(["X"] * self.n_ctx)
        texts = [f"{placeholder} {name}." for name in classnames]
        input_ids = tokenizer(
            texts,
            padding="max_length",
            max_length=self.context_length,
            truncation=True,
            return_tensors="pt",
        )["input_ids"].to(clip.logit_scale.device)  # (K, L)
        eot_indices = input_ids.argmax(dim=-1)  # (K,) EOS has the largest id; argmax returns its first occurrence
        placeholder_ids = input_ids[:, 1:1 + self.n_ctx]  # (K, M)
        if not (placeholder_ids == placeholder_ids[:, :1]).all() or (input_ids[:, 1 + self.n_ctx] == placeholder_ids[:, 0]).any():
            raise ValueError("Placeholder 'X' must map to exactly one token per context slot")
        if not torch.all(eot_indices > self.n_ctx + 1):
            raise ValueError("Prompt has no class-name tokens before [EOS]")
        embeds = clip.text_model.embeddings.token_embedding(input_ids).to(self.ctx)  # (K, L, W), ctx device/dtype
        eot_indices = eot_indices.to(self.ctx.device)

        # Non-persistent: state_dict() holds only ctx, so checkpoints transfer across class sets.
        self.register_buffer("token_prefix", embeds[:, :1].clone(), persistent=False)  # (K, 1, W)
        self.register_buffer("token_suffix", embeds[:, 1 + self.n_ctx:].clone(), persistent=False)  # (K, L-1-M, W)
        self.register_buffer("eot_indices", eot_indices, persistent=False)  # (K,)
        self.num_classes = len(classnames)

    def forward(self) -> torch.Tensor:
        ctx = self.ctx.unsqueeze(0).expand(self.num_classes, -1, -1)  # (K, M, W)
        return torch.cat([self.token_prefix, ctx, self.token_suffix], dim=1)  # (K, L, W)


class CoOp(nn.Module):
    def __init__(
        self,
        clip: CLIPModel,
        tokenizer: CLIPTokenizer,
        classnames: Sequence[str],
        n_ctx: int = 16,
        ctx_init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.clip = clip.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.prompt_learner = PromptLearner(clip, tokenizer, classnames, n_ctx, ctx_init_std).to(
            clip.logit_scale.device
        )

    def train(self, mode: bool = True) -> "CoOp":
        super().train(mode)
        self.clip.eval()
        return self

    def set_classnames(self, classnames: Sequence[str]) -> None:
        self.prompt_learner.set_classnames(self.clip, self.tokenizer, classnames)

    @torch.no_grad()
    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.clip.get_image_features(pixel_values=pixel_values), dim=-1)  # (B, D)

    def text_features(self) -> torch.Tensor:
        # Deliberately outside no_grad: gradients must flow through the frozen text encoder into ctx.
        return encode_text_from_embeds(self.clip, self.prompt_learner(), self.prompt_learner.eot_indices)  # (K, D)

    def forward(self, image_feats: torch.Tensor) -> torch.Tensor:
        """image_feats: precomputed unit-norm (B, D) features; returns scaled cosine logits (B, K)."""
        return self.clip.logit_scale.exp() * image_feats @ self.text_features().t()
