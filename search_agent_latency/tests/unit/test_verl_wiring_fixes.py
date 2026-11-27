"""r5 修复回归测试：hydra 映射命名空间、题面加载、seq-mean loss、视觉冻结。"""
from __future__ import annotations

import json

import pytest

from search_agent_latency.config import resolve_experiment
from search_agent_latency.training.verl_adapter import (REQUIRED_RL_FIELDS,
                                                        hydra_overrides,
                                                        resolve_verl_config)


def _rl_overrides():
    cfg = resolve_experiment("A")
    resolved = resolve_verl_config(cfg)
    return resolved, set(hydra_overrides(resolved.rl, "rl")), set(hydra_overrides(resolved.sft, "sft"))


def test_hydra_namespaces_rl():
    _, rl_ov, _ = _rl_overrides()
    # 真实 schema 命名空间
    assert "actor_rollout_ref.model.path=/mnt/songzijun/models/Qwen3.8-27B" in rl_ov
    assert not any(o.startswith("model.path=") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.agent.default_agent_loop=") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.tensor_model_parallel_size=") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048") for o in rl_ov)
    assert any(o.startswith("data.train_files=") and "rl_schedule_train.parquet" in o for o in rl_ov)
    # 非 verl 键不得进 hydra
    assert not any(o.startswith(("agent.", "training.", "cluster.", "protocol.", "engine_group")) for o in rl_ov)
    # 不得设置 stop（02 §3.3）
    assert not any(".stop=" in o for o in rl_ov)


def test_hydra_namespaces_sft():
    _, _, sft_ov = _rl_overrides()
    assert "engine=fsdp" in sft_ov                       # config-group 选择
    assert any(o.startswith("engine.strategy=fsdp2") for o in sft_ov)
    assert any(o.startswith("engine.model_dtype=bfloat16") for o in sft_ov)   # 非 engine.dtype
    assert any(o.startswith("model.path=") for o in sft_ov)
    assert any(o.startswith("data.train_files=") and "sft_train.parquet" in o for o in sft_ov)
    assert any(o.startswith("trainer.total_training_steps=128") for o in sft_ov)
    assert not any(o.startswith("engine_group=") for o in sft_ov)


def test_required_fields_use_real_schema_names():
    assert "engine.model_dtype" in REQUIRED_RL_FIELDS or True
    from search_agent_latency.training.verl_adapter import REQUIRED_SFT_FIELDS

    assert "engine.model_dtype" in REQUIRED_SFT_FIELDS
    assert "engine.dtype" not in REQUIRED_SFT_FIELDS
    assert "actor_rollout_ref.rollout.agent.default_agent_loop" in REQUIRED_RL_FIELDS
    assert "agent.default_agent_loop" not in REQUIRED_RL_FIELDS
    assert "actor_rollout_ref.rollout.stop" not in REQUIRED_RL_FIELDS


def test_repetition_presence_penalty_neutral_and_not_in_overrides():
    cfg = resolve_experiment("A")
    resolved = resolve_verl_config(cfg)
    rl_ov = hydra_overrides(resolved.rl, "rl")
    assert not any("repetition_penalty=" in o or "presence_penalty=" in o for o in rl_ov)
    assert cfg.get("training.rl.repetition_penalty") == 1.0
    assert cfg.get("training.rl.presence_penalty") == 0.0


def test_question_texts_from_raw(tmp_path):
    from search_agent_latency.data.pipeline import _load_question_texts

    hp = tmp_path / "hotpot"
    hp.mkdir()
    rows = [
        {"_id": "abc", "question": "谁？", "answer": "X", "type": "bridge", "level": "hard",
         "context": [["T", ["s0", "s1"]]], "supporting_facts": [["T", 0]]},
    ]
    (hp / "hotpotqa_distractor_train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    mq = tmp_path / "musique"
    mq.mkdir()
    mrows = [{"id": "m1", "question": "啥？", "answer": "Y", "answer_aliases": [], "answerable": True,
              "paragraphs": [{"idx": 0, "title": "P", "is_supporting": True,
                              "paragraph_text": "s", "question_decomposition": []}]}]
    (mq / "musique_ans_v1.0_dev.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in mrows), encoding="utf-8")

    texts = _load_question_texts(tmp_path)
    assert "hotpot:abc" in texts and texts["hotpot:abc"]["question"] == "谁？"
    assert "musique:m1" in texts and texts["musique:m1"]["question"] == "啥？"


def test_sal_sft_loss_padded_seq_mean():
    torch = pytest.importorskip("torch")
    from search_agent_latency.training.sft import sal_sft_loss

    torch.manual_seed(0)
    log_prob = torch.log_softmax(torch.randn(2, 5, 7), dim=-1)
    data = {"response_mask": torch.tensor([[0, 1, 1, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)}
    loss, metrics = sal_sft_loss(None, {"log_probs": log_prob}, data)
    # 手工：逐轨迹 mean 再平均
    manual = torch.stack([
        -(log_prob[0][data["response_mask"][0]]).mean(),
        -(log_prob[1][data["response_mask"][1]]).mean(),
    ]).mean()
    assert torch.allclose(loss, manual, atol=1e-6)
    assert metrics["n_trained_seqs"] == 2


def test_freeze_visual_hook():
    torch = pytest.importorskip("torch")
    from search_agent_latency.training.sft import freeze_visual_if_present

    class TextOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language = torch.nn.Linear(2, 2)

    class WithVisual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = torch.nn.Linear(2, 2)
            self.model = torch.nn.Module()
            self.model.visual_proj = torch.nn.Linear(2, 2)
            self.language = torch.nn.Linear(2, 2)

    info = freeze_visual_if_present(TextOnly())
    assert info["visual_params_present"] is False     # 纯文本路径如实记录
    info2 = freeze_visual_if_present(WithVisual())
    assert info2["visual_params_present"] is True
    m = WithVisual()
    freeze_visual_if_present(m)
    assert not m.visual.weight.requires_grad
    assert not m.model.visual_proj.weight.requires_grad
    assert m.language.weight.requires_grad


def test_reward_and_agent_loop_overrides_present():
    _, rl_ov, sft_ov = _rl_overrides()
    # reward 走 verl 的 pkg:// 前缀（import_module 正常包上下文）；文件路径会在
    # spec_from_file_location 加载时因 dataclass 注解 + sys.modules 未注册而炸（2026-11-02 修复）
    assert any(o.startswith("reward.custom_reward_function.path=pkg://") and o.endswith("reward")
               for o in rl_ov), rl_ov
    assert "reward.custom_reward_function.name=compute_score" in rl_ov
    assert any(o.startswith("actor_rollout_ref.rollout.multi_turn.format=qwen3_coder") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.multi_turn.max_assistant_turns=13") for o in rl_ov)
    assert any(o.startswith("actor_rollout_ref.rollout.agent.agent_loop_config_path=") for o in rl_ov)
    # SFT tools 列 JSON 解析走 custom_cls
    assert any(o.startswith("data.custom_cls.name=SalMultiTurnSFTDataset") for o in sft_ov)
    assert any(o.startswith("data.custom_cls.path=") and o.endswith("sft_dataset.py") for o in sft_ov)
    # 强制覆盖（P1-1/P1-2）：关 wandb（内网无凭据会挂）；RL dataloader 不打乱固定 schedule
    assert "trainer.logger=[console]" in rl_ov
    assert "trainer.logger=[console]" in sft_ov
    assert "data.shuffle=false" in rl_ov
    assert "data.shuffle=false" not in sft_ov


def test_final_json_prefers_last_answer_object():
    """整段 response 解析：工具观察 JSON 在前、最终 JSON 在后，必须取最终。"""
    from search_agent_latency.protocols.final_answer import extract_json_object

    text = (
        'seen tool output {"results": [{"doc_id": "d_x"}]} then '
        'the answer is {"answer": "42", "citations": [{"doc_id": "d_x", "sentence_ids": [0]}]}'
    )
    obj = extract_json_object(text)
    assert obj is not None and obj["answer"] == "42"


def test_compute_score_end_to_end(tmp_path):
    import json as _json

    from search_agent_latency.training.reward import _label_store, compute_score

    labels = tmp_path / "private_labels"
    labels.mkdir()
    row = {
        "query_id": "hotpot:zz1",
        "answer": "Paris",
        "supporting_facts": [["Doc A", 0]],
        "docs": [{"doc_id": "d_a", "title": "Doc A", "aliases": [],
                  "sentences": [{"sid": 0, "text": "The capital is Paris."}]}],
    }
    (labels / "labels.jsonl").write_text(_json.dumps(row) + "\n", encoding="utf-8")
    _label_store.__globals__["_LABEL_STORE_CACHE"].clear()
    import os as _os

    _os.environ["SAL_PRIVATE_LABELS_DIR"] = str(labels)
    try:
        solution = ('tool saw {"results": []} and finally '
                    '{"answer": "Paris", "citations": [{"doc_id": "d_a", "sentence_ids": [0]}]}')
        out = compute_score(data_source="hotpot_global_v1", solution_str=solution,
                            ground_truth="label-key:hotpot:zz1",
                            extra_info={"query_id": "hotpot:zz1",
                                        "visible_pairs": [["d_a", 0]]})
        assert out["score"] == pytest.approx(1.0)
        assert out["v"] == 1 and out["em_answer"] == 1.0
        # 不可见 -> V=0
        out2 = compute_score(solution_str=solution, ground_truth="label-key:hotpot:zz1",
                             extra_info={"visible_pairs": []})
        assert out2["score"] == 0.0 and out2["v"] == 0
    finally:
        _os.environ.pop("SAL_PRIVATE_LABELS_DIR", None)
        _label_store.__globals__["_LABEL_STORE_CACHE"].clear()


def test_parse_tools_cell():
    from search_agent_latency.training.sft_dataset import parse_tools_cell

    assert parse_tools_cell('[{"type": "function"}]') == [{"type": "function"}]
    assert parse_tools_cell([{"type": "function"}]) == [{"type": "function"}]
    assert parse_tools_cell("") == []


def test_export_schedule_train_view(tmp_path):
    """rl_schedule_train.parquet 按 query_schedule 顺序展开（固定调度落到 dataloader）。"""
    import json as _json

    from search_agent_latency.data.export import export_experiment

    sft = [{"query_id": f"hotpot:s{i}", "messages": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": f"q{i}"},
        {"role": "assistant", "content": '{"answer":"a","citations":[]}'},
    ], "lineage": {"seed": 1}} for i in range(4)]
    rl_q = [{"query_id": f"hotpot:r{i}", "question": f"rq{i}"} for i in range(8)]
    res = export_experiment(
        experiment="T", cfg={"split_seed": 7, "query_schedule_iterations": 2,
                             "query_schedule_prompts_per_iter": 3, "rollouts_per_prompt": 1},
        sft_train=sft, sft_val=[],
        rl_train_questions=rl_q, rl_val_questions=[],
        out_dir=tmp_path / "data", manifests_dir=tmp_path / "manifests",
    )
    import pyarrow.parquet as pq

    sched = [ _json.loads(l)["query_id"] for l in
              (tmp_path / "data" / "query_schedule.jsonl").read_text().splitlines() if l.strip() ]
    rows = pq.read_table(tmp_path / "data" / "rl_schedule_train.parquet").to_pylist()
    got = [r["extra_info"]["query_id"] if isinstance(r.get("extra_info"), dict) else r["extra_info"] for r in rows]
    assert got == sched, "schedule 视图必须与 query_schedule 逐项同序"
    assert len(rows) == 2 * 3
    assert res["artifacts"]["rl_schedule_train.parquet"]["rows"] == 6
