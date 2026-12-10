import math

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask

from src.eval.metrics import accuracy
from src.models.clip_wrapper import FrozenCLIP
from src.models.coop import CoOp, build_causal_mask, encode_text_from_embeds
from src.train.train_coop import minibatch_indices, predict, train_and_evaluate, warmup_cosine_lambda
from tests.helpers import ToyTokenizer, tiny_clip

CLASSNAMES = ["annual crop land", "forest", "river", "sea or lake"]
NOVEL = ["highway or road", "pasture land", "residential buildings"]
N_CTX = 16
L = 77


def make_coop(seed: int = 0) -> CoOp:
    torch.manual_seed(seed)
    return CoOp(tiny_clip(), ToyTokenizer(), CLASSNAMES, n_ctx=N_CTX, ctx_init_std=0.02)


def hf_text_features(coop: CoOp, texts: list[str]) -> torch.Tensor:
    input_ids = coop.tokenizer(texts, max_length=L)["input_ids"]
    with torch.no_grad():
        return F.normalize(coop.clip.get_text_features(input_ids=input_ids), dim=-1)


def test_causal_mask_matches_hf() -> None:
    ours = build_causal_mask(3, L, torch.float32, torch.device("cpu"))
    ref = _create_4d_causal_attention_mask((3, L), torch.float32, torch.device("cpu"))
    assert ours.shape == (3, 1, L, L) and torch.equal(ours, ref)


def test_manual_text_forward_matches_hf() -> None:
    coop = make_coop()
    texts = [f"a centered satellite photo of {c}." for c in CLASSNAMES]
    input_ids = coop.tokenizer(texts, max_length=L)["input_ids"]  # (K, L)
    with torch.no_grad():
        embeds = coop.clip.text_model.embeddings.token_embedding(input_ids)  # (K, L, W)
        manual = encode_text_from_embeds(coop.clip, embeds, input_ids.argmax(dim=-1))
    assert torch.allclose(manual, hf_text_features(coop, texts), atol=1e-5)


def test_prompt_learner_shapes_and_slicing() -> None:
    coop = make_coop()
    pl = coop.prompt_learner
    K, W = len(CLASSNAMES), coop.clip.config.text_config.hidden_size
    assert pl.ctx.shape == (N_CTX, W)
    assert pl.token_prefix.shape == (K, 1, W)
    assert pl.token_suffix.shape == (K, L - 1 - N_CTX, W)
    assert pl.eot_indices.shape == (K,)
    assert pl().shape == (K, L, W)

    # With ctx set to the "X" embedding, the learned prompt must reproduce the tokenized template exactly.
    x_id = coop.tokenizer.vocab["X"]
    with torch.no_grad():
        pl.ctx.copy_(coop.clip.text_model.embeddings.token_embedding.weight[x_id].expand(N_CTX, -1))
        texts = [" ".join(["X"] * N_CTX) + f" {c}." for c in CLASSNAMES]
        input_ids = coop.tokenizer(texts, max_length=L)["input_ids"]
        assert torch.equal(pl(), coop.clip.text_model.embeddings.token_embedding(input_ids))
        assert torch.equal(pl.eot_indices, input_ids.argmax(dim=-1))
        assert torch.allclose(coop.text_features(), hf_text_features(coop, texts), atol=1e-5)


def test_gradient_flows_only_into_ctx() -> None:
    coop = make_coop()
    coop.train()
    assert not coop.clip.training
    assert [n for n, p in coop.named_parameters() if p.requires_grad] == ["prompt_learner.ctx"]

    image_feats = F.normalize(torch.randn(8, coop.clip.config.projection_dim), dim=-1)  # (B, D)
    labels = torch.randint(0, len(CLASSNAMES), (8,))
    logits = coop(image_feats)  # (B, K)
    assert logits.shape == (8, len(CLASSNAMES)) and logits.requires_grad
    F.cross_entropy(logits, labels).backward()

    grad = coop.prompt_learner.ctx.grad
    assert grad is not None and grad.shape == (N_CTX, coop.clip.config.text_config.hidden_size)
    assert grad.abs().sum() > 0 and torch.isfinite(grad).all()
    assert all(p.grad is None for p in coop.clip.parameters())


def test_logits_are_scaled_cosine_similarities() -> None:
    coop = make_coop().eval()
    image_feats = F.normalize(torch.randn(5, coop.clip.config.projection_dim), dim=-1)
    with torch.no_grad():
        text = coop.text_features()
        logits = coop(image_feats)
    assert torch.allclose(text.norm(dim=-1), torch.ones(len(CLASSNAMES)), atol=1e-6)
    assert torch.allclose(logits, coop.clip.logit_scale.exp() * image_feats @ text.t(), atol=1e-5)
    assert logits.abs().max() <= coop.clip.logit_scale.exp() + 1e-4


def test_novel_class_substitution_keeps_ctx() -> None:
    coop = make_coop()
    ctx_before = coop.prompt_learner.ctx
    snapshot = ctx_before.detach().clone()
    assert list(coop.prompt_learner.state_dict()) == ["ctx"]
    coop.set_classnames(NOVEL)
    assert coop.prompt_learner.ctx is ctx_before and torch.equal(coop.prompt_learner.ctx, snapshot)
    assert coop.prompt_learner().shape[0] == len(NOVEL)
    assert coop(F.normalize(torch.randn(2, coop.clip.config.projection_dim), dim=-1)).shape == (2, len(NOVEL))


def test_warmup_cosine_schedule_matches_dassl() -> None:
    base_lr, warmup_lr, epochs = 0.002, 1e-5, 10
    multiplier = warmup_cosine_lambda(base_lr, 1, warmup_lr, epochs)
    lrs = [base_lr * multiplier(e) for e in range(epochs)]
    assert math.isclose(lrs[0], warmup_lr) and math.isclose(lrs[1], base_lr)

    # Epochs >= 1 must equal torch's CosineAnnealingLR(T_max=epochs), started one epoch late.
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=base_lr)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    reference = []
    for _ in range(epochs - 1):
        reference.append(opt.param_groups[0]["lr"])
        opt.step()
        cosine.step()
    assert np.allclose(lrs[1:], reference, rtol=1e-9)


def test_minibatches_follow_dassl_drop_last() -> None:
    g = torch.Generator().manual_seed(0)
    assert [b.numel() for b in minibatch_indices(10, 32, g)] == [10]
    assert [b.numel() for b in minibatch_indices(160, 32, g)] == [32] * 5
    assert [b.numel() for b in minibatch_indices(70, 32, g)] == [32, 32]


def test_small_sgd_step_on_ctx_decreases_loss() -> None:
    coop = make_coop().train()
    image_feats = F.normalize(torch.randn(16, coop.clip.config.projection_dim), dim=-1)
    labels = torch.randint(0, len(CLASSNAMES), (16,))
    optimizer = torch.optim.SGD(coop.prompt_learner.parameters(), lr=1e-3)
    loss_before = F.cross_entropy(coop(image_feats), labels)
    loss_before.backward()
    optimizer.step()
    with torch.no_grad():
        loss_after = F.cross_entropy(coop(image_feats), labels)
    assert loss_after < loss_before


def test_train_and_evaluate_restores_best_ctx() -> None:
    torch.manual_seed(0)
    clip = FrozenCLIP(tiny_clip(), ToyTokenizer())
    K, D = len(CLASSNAMES), clip.clip.config.projection_dim

    def sample(n_per_class: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.arange(K).repeat_interleave(n_per_class)
        return F.normalize(torch.randn(y.numel(), D), dim=-1), y

    hp = dict(n_ctx=4, ctx_init_std=0.02, lr=0.002, momentum=0.9, weight_decay=5e-4,
              warmup_epochs=1, warmup_lr=1e-5, batch_size=32)
    train, val, test = sample(16), sample(4), sample(10)
    coop, run = train_and_evaluate(clip, CLASSNAMES, train, val, test, epochs=5, hp=hp, seed=0)
    assert run["epochs"] == 5 and 0 <= run["best_epoch"] < 5
    assert run["num_train"] == 64 and run["num_val"] == 16
    assert run["test_acc"] == accuracy(predict(coop, test[0]), test[1])  # returned model carries the best-val ctx
    assert all(p.grad is None for p in coop.clip.parameters())

    coop_again, run_again = train_and_evaluate(clip, CLASSNAMES, train, val, test, epochs=5, hp=hp, seed=0)
    assert run_again == run
    assert torch.equal(coop_again.prompt_learner.ctx, coop.prompt_learner.ctx)
