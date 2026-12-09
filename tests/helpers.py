import torch
from transformers import CLIPConfig, CLIPModel

VOCAB_SIZE = 64
BOS_ID = VOCAB_SIZE - 2
EOS_ID = VOCAB_SIZE - 1  # also PAD, as in OpenAI CLIP; EOS is the largest id so argmax finds it


class ToyTokenizer:
    """Whitespace tokenizer with CLIPTokenizer's call signature: [SOS] w_1 .. w_n [EOS] [PAD] .. [PAD]."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def _token_id(self, word: str) -> int:
        if word not in self.vocab:
            if len(self.vocab) >= BOS_ID - 1:
                raise ValueError("toy vocabulary exhausted")
            self.vocab[word] = len(self.vocab) + 1
        return self.vocab[word]

    def __call__(
        self,
        texts: list[str],
        padding: str = "max_length",
        max_length: int = 77,
        truncation: bool = True,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        rows, masks = [], []
        for text in texts:
            words = text.replace(".", " .").split()[: max_length - 2]
            ids = [BOS_ID] + [self._token_id(w) for w in words] + [EOS_ID]
            rows.append(ids + [EOS_ID] * (max_length - len(ids)))
            masks.append([1] * len(ids) + [0] * (max_length - len(ids)))
        return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(masks)}  # (B, L) each


def tiny_clip(seed: int = 0) -> CLIPModel:
    text_config = dict(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=77,
        bos_token_id=BOS_ID,
        eos_token_id=EOS_ID,
        pad_token_id=EOS_ID,
    )
    vision_config = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=32,
        patch_size=16,
    )
    config = CLIPConfig(text_config=text_config, vision_config=vision_config, projection_dim=16)
    torch.manual_seed(seed)
    return CLIPModel(config)
