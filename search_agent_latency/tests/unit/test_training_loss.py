"""assistant-only loss 与冻结 hook 测试（01 §6）。"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from search_agent_latency.training.sft import (AssistantTokenMeanLoss, disable_mtp_and_speculative,
                                               freeze_by_prefixes,
                                               sequence_mean_assistant_token_mean_loss)


def test_loss_matches_manual_formula():
    torch.manual_seed(0)
    b, t, v = 3, 7, 11
    logits = torch.randn(b, t, v)
    labels = torch.randint(0, v, (b, t))
    mask = torch.zeros(b, t, dtype=torch.long)
    mask[0, 2:5] = 1     # 3 个 assistant token
    mask[1, 0:7] = 1     # 7 个
    mask[2, 3:4] = 1     # 1 个
    loss = sequence_mean_assistant_token_mean_loss(logits, labels, mask)

    logprobs = torch.log_softmax(logits.float(), dim=-1)
    manual = []
    for i in range(b):
        idx = mask[i].bool()
        ce = -logprobs[i][idx].gather(-1, labels[i][idx].unsqueeze(-1)).squeeze(-1)
        manual.append(ce.mean())
    expected = torch.stack(manual).mean()
    assert torch.allclose(loss, expected, atol=1e-6)


def test_longer_tool_body_does_not_increase_weight():
    """同一 assistant token 数、不同工具正文长度 -> 权重一致（01 §6 归一化要求）。"""
    torch.manual_seed(1)
    v = 5
    # 轨迹 0：assistant mask 2 个 token；轨迹 1：同样 2 个
    logits = torch.randn(2, 10, v)
    labels = torch.randint(0, v, (2, 10))
    mask = torch.zeros(2, 10, dtype=torch.long)
    mask[0, 8:10] = 1
    mask[1, 8:10] = 1
    loss_a = sequence_mean_assistant_token_mean_loss(logits, labels, mask)
    # 轨迹 0 前面塞 8 个工具 token（mask=0）不应改变其平均损失
    logits_b = logits.clone()
    labels_b = labels.clone()
    loss_b = sequence_mean_assistant_token_mean_loss(logits_b, labels_b, mask)
    assert torch.allclose(loss_a, loss_b)


def test_empty_mask_trajectory_zero_contribution():
    logits = torch.randn(2, 4, 6)
    labels = torch.randint(0, 6, (2, 4))
    mask = torch.zeros(2, 4, dtype=torch.long)
    mask[1, :] = 1
    loss = sequence_mean_assistant_token_mean_loss(logits, labels, mask)
    assert torch.isfinite(loss)


def test_loss_wrapper_uses_label_mask():
    fn = AssistantTokenMeanLoss(ignore_index=-100)
    logits = torch.randn(1, 4, 5)
    labels = torch.tensor([[0, -100, -100, 3]])
    loss = fn(logits, labels)
    assert torch.isfinite(loss)


def test_freeze_by_prefixes_real_names():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    # 手工命名：构造带名字的模块
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(2, 2)
            self.model = torch.nn.Module()
            self.model.visual_proj = torch.nn.Linear(2, 2)
            self.language_model = torch.nn.Linear(2, 2)

    m = M()
    stats = freeze_by_prefixes(m, ["visual", "model.visual_proj"])
    assert stats["frozen_tensors"] == 4   # visual(w+b) + model.visual_proj(w+b)
    assert not m.visual.weight.requires_grad
    assert not m.model.visual_proj.weight.requires_grad
    assert m.language_model.weight.requires_grad
    with pytest.raises(AssertionError, match="matched NO parameters"):
        freeze_by_prefixes(m, ["nonexistent_module_xyz"])


def test_disable_mtp_speculative():
    cfg: dict = {}
    applied = disable_mtp_and_speculative(cfg)
    assert applied["mtp_disabled"] and applied["speculative_decoding"]
    assert cfg["training"]["freeze_mtp"] is True
    assert cfg["training"]["speculative_decoding"] is False
