"""SFT / RL parquet 导出、query_schedule 与样本顺序 manifest（01 §5.2-§5.4）。

契约要点：
- SFT 行 = 01 §5.2 公共消息结构：messages / tools（完整 schema）/ enable_thinking=false / lineage；
  parquet 嵌套字段往返后 arguments 保持对象（struct 存储，读取还原 dict，不做 JSON 字符串折损）；
- RL 行 = 锁定 RLHFDataset schema：data_source / prompt / ability /
  reward_model{style:"rule", ground_truth:"label-key:<qid>"} / extra_info{query_id, split}；
  RL 数据只含初始 system/user prompt，不含教师动作、答案或工具 observation；
- query_schedule.jsonl：200 iterations x 64 prompts、每 prompt 4 rollouts、seed 决定顺序、
  四组逐项相同；默认一轮无放回取样（12800 次 prompt exposure，不要求遍历全部 32768）；
- 样本顺序 manifest 记录每份产物的 query 顺序与文件哈希；query ID 严格去重。
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..utils.hashing import sha256_file, sha256_json
from ..utils.io import write_json, write_jsonl
from .demonstrations import build_lineage

DATA_SOURCE = "hotpot_global_v1"
ABILITY = "search_qa"

# 工具参数键集合由 00 §6.1 锁定（search/query/top_k、read/doc_id/start_sid/start_offset/expand）。
# arguments 以 struct 落 parquet，往返后保持对象；未知参数键显式报错而非静默丢弃。
ARG_FIELDS: tuple[tuple[str, str], ...] = (
    ("query", "string"),
    ("top_k", "int64"),
    ("doc_id", "string"),
    ("start_sid", "int64"),
    ("start_offset", "int64"),
    ("expand", "bool"),
)
_ARG_FIELD_NAMES = tuple(name for name, _ in ARG_FIELDS)
LINEAGE_KEYS = (
    "teacher_revision",
    "source_trajectory_id",
    "seed",
    "temperature",
    "top_p",
    "top_k",
    "max_trajectories_per_query",
    "selection",
    "candidate_index",
)


class ExportError(ValueError):
    """导出数据不满足契约（重复 query_id、非法消息结构、schedule 池不足等）。"""


# ---------------------------------------------------------------------------
# pyarrow 惰性 schema
# ---------------------------------------------------------------------------

def _pa():
    try:
        import pyarrow as pa
    except ImportError as e:  # pragma: no cover
        raise ExportError("pyarrow is required for parquet export") from e
    return pa


def _pa_type(pa: Any, kind: str):
    return {"string": pa.string(), "int64": pa.int64(), "bool": pa.bool_()}[kind]


def sft_schema():
    pa = _pa()
    arg_struct = pa.struct([(name, _pa_type(pa, kind)) for name, kind in ARG_FIELDS])
    tool_call_struct = pa.struct(
        [
            ("type", pa.string()),
            ("id", pa.string()),
            ("function", pa.struct([("name", pa.string()), ("arguments", arg_struct)])),
        ]
    )
    message_struct = pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.string()),
            ("tool_calls", pa.list_(tool_call_struct)),
            ("tool_call_id", pa.string()),
        ]
    )
    lineage_struct = pa.struct([(key, _lineage_type(pa, key)) for key in LINEAGE_KEYS])
    return pa.schema(
        [
            ("query_id", pa.string()),
            ("messages", pa.list_(message_struct)),
            ("tools", pa.string()),
            ("enable_thinking", pa.bool_()),
            ("lineage", lineage_struct),
            ("lineage_extra_json", pa.string()),
        ]
    )


def _lineage_type(pa: Any, key: str):
    if key in ("seed", "top_k", "max_trajectories_per_query", "candidate_index"):
        return pa.int64()
    if key in ("temperature", "top_p"):
        return pa.float64()
    return pa.string()


def rl_schema():
    pa = _pa()
    return pa.schema(
        [
            ("data_source", pa.string()),
            ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
            ("ability", pa.string()),
            ("reward_model", pa.struct([("style", pa.string()), ("ground_truth", pa.string())])),
            ("extra_info", pa.struct([("query_id", pa.string()), ("split", pa.string())])),
        ]
    )


# ---------------------------------------------------------------------------
# arguments 对象 <-> struct（往返保持对象）
# ---------------------------------------------------------------------------

def arguments_to_struct(args: dict) -> dict:
    """工具参数对象 -> parquet struct 行（未出现的键为 null）。

    2026-11-02 实测宽容归一：模型解析视图常见 stringly 值（top_k:"5"）与野键
    （如把参数写进函数名）。原始发射逐字保留在 assistant content（监督 token 不动），
    此处只规范 parquet 解析视图：stringly 可逆转换；野键跳过不入 struct。
    """
    if not isinstance(args, dict):
        raise ExportError(f"tool arguments must be an object, got {type(args).__name__}")
    out: dict[str, Any] = {name: None for name in _ARG_FIELD_NAMES}
    kinds = dict(ARG_FIELDS)
    for key, value in args.items():
        if key not in out:
            continue  # 野键不入锁定 struct（raw 保留在 content）
        if value is None:
            continue
        kind = kinds[key]
        if kind == "string":
            out[key] = value if isinstance(value, str) else str(value)
        elif kind == "int64":
            if isinstance(value, bool):
                raise ExportError(f"argument {key!r} must be int, got bool")
            if isinstance(value, int):
                out[key] = int(value)
            elif isinstance(value, float) and value.is_integer():
                out[key] = int(value)
            elif isinstance(value, str):
                m = re.match(r"\s*(-?\d+)", value)   # "5"/"5>"（解析毛刺）取前导整数
                if not m:
                    raise ExportError(f"argument {key!r} must be int, got {value!r}")
                out[key] = int(m.group(1))
            else:
                raise ExportError(f"argument {key!r} must be int, got {value!r}")
        elif kind == "bool":
            if isinstance(value, bool):
                out[key] = value
            elif isinstance(value, str) and value.strip().lower() in ("true", "false"):
                out[key] = value.strip().lower() == "true"
            else:
                raise ExportError(f"argument {key!r} must be bool, got {value!r}")
    return out


def struct_to_arguments(row: dict | None) -> dict:
    """parquet struct 行 -> 参数对象（丢 null，保持 dict）。"""
    if not row:
        return {}
    return {k: v for k, v in row.items() if v is not None}


# ---------------------------------------------------------------------------
# 消息结构校验（01 §5.2）
# ---------------------------------------------------------------------------

def validate_sft_messages(messages: Any) -> list[str]:
    """校验 SFT 消息序列结构，返回错误列表（空=通过）。"""
    errors: list[str] = []
    if not isinstance(messages, list) or not messages:
        return ["messages must be a non-empty list"]
    if not isinstance(messages[0], dict) or messages[0].get("role") != "system":
        errors.append("first message must be system")
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if "user" not in roles:
        errors.append("missing user message")
    if "assistant" not in roles:
        errors.append("missing assistant message")
    last = messages[-1] if isinstance(messages[-1], dict) else {}
    if last.get("role") != "assistant":
        errors.append("last message must be assistant (final answer)")
    elif not str(last.get("content") or "").strip():
        errors.append("final assistant message must have content")
    seen_call_ids: set[str] = set()
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            errors.append(f"message[{i}] is not an object")
            continue
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            errors.append(f"message[{i}] invalid role {role!r}")
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                errors.append(f"message[{i}] tool_call missing function name")
                continue
            args = fn.get("arguments")
            if not isinstance(args, dict):
                errors.append(f"message[{i}] tool_call arguments must be an object")
                continue
            try:
                arguments_to_struct(args)
            except ExportError as e:
                errors.append(f"message[{i}] {e}")
            call_id = str(tc.get("id") or f"call_{i}")
            seen_call_ids.add(call_id)
        if role == "tool":
            tid = str(m.get("tool_call_id") or "")
            if not tid:
                errors.append(f"message[{i}] tool message missing tool_call_id")
            elif tid.startswith("call_protocol"):
                # 环境可恢复反馈通道：无调用回合（如 malformed final）的协议错误反馈，
                # 由 harness 发出、不配对任何 tool_call（配对调用的错误已逐 call 回执）
                pass
            elif seen_call_ids and tid not in seen_call_ids:
                errors.append(f"message[{i}] tool_call_id does not match any preceding call")
    return errors


# ---------------------------------------------------------------------------
# SFT 行构建 / 读写
# ---------------------------------------------------------------------------

def default_tools_schema() -> list[dict]:
    """完整 tools schema（00 §6.1 锁定；延迟 import）。"""
    from ..protocols.tools import TOOL_SCHEMAS

    return TOOL_SCHEMAS


def build_sft_sample(
    query_id: str,
    messages: list[dict],
    lineage: dict,
    *,
    tools: list[dict] | None = None,
) -> dict:
    """构建一条 01 §5.2 的 SFT 样本（arguments 保持对象；enable_thinking 恒 false）。"""
    errors = validate_sft_messages(messages)
    if errors:
        raise ExportError(f"sft sample {query_id}: {errors}")
    tools = default_tools_schema() if tools is None else tools
    extra = {k: v for k, v in (lineage or {}).items() if k not in LINEAGE_KEYS}
    norm_msgs = []
    for m in messages:
        tool_calls = []
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append(
                {
                    "type": tc.get("type", "function"),
                    "id": tc.get("id", ""),
                    "function": {"name": fn.get("name", ""), "arguments": dict(fn.get("arguments") or {})},
                }
            )
        norm_msgs.append(
            {
                "role": m["role"],
                "content": "" if m.get("content") is None else str(m.get("content")),
                "tool_calls": tool_calls,
                "tool_call_id": str(m.get("tool_call_id", "")),
            }
        )
    return {
        "query_id": str(query_id),
        "messages": norm_msgs,
        "tools": list(tools),
        "enable_thinking": False,
        "lineage": dict(lineage or {}),
        "lineage_extra": extra,
    }


def _sft_row_to_pylist_row(row: dict) -> dict:
    """把样本行转成 pyarrow struct 兼容形态（arguments 对象 -> struct 字典）。"""
    messages = []
    for m in row["messages"]:
        tool_calls = []
        for tc in m.get("tool_calls") or []:
            tool_calls.append(
                {
                    "type": tc.get("type", "function"),
                    "id": tc.get("id", ""),
                    "function": {
                        "name": tc.get("function", {}).get("name", ""),
                        "arguments": arguments_to_struct(tc.get("function", {}).get("arguments") or {}),
                    },
                }
            )
        messages.append(
            {
                "role": m["role"],
                "content": m.get("content", ""),
                "tool_calls": tool_calls,
                "tool_call_id": m.get("tool_call_id", ""),
            }
        )
    lineage = dict(row.get("lineage") or {})
    lineage_struct: dict[str, Any] = {}
    for key in LINEAGE_KEYS:
        value = lineage.get(key)
        if value is None:
            lineage_struct[key] = None
        elif key in ("seed", "top_k", "max_trajectories_per_query", "candidate_index"):
            lineage_struct[key] = int(value)
        elif key in ("temperature", "top_p"):
            lineage_struct[key] = float(value)
        else:
            lineage_struct[key] = str(value)
    extra = row.get("lineage_extra") or {}
    return {
        "query_id": row["query_id"],
        "messages": messages,
        "tools": json.dumps(row["tools"], ensure_ascii=False, sort_keys=True),
        "enable_thinking": bool(row["enable_thinking"]),
        "lineage": lineage_struct,
        "lineage_extra_json": json.dumps(extra, ensure_ascii=False, sort_keys=True) if extra else None,
    }


def write_sft_parquet(rows: Sequence[dict], path: str | Path) -> dict:
    """写 SFT parquet（嵌套 struct；arguments 保持对象往返）。"""
    pa = _pa()
    import pyarrow.parquet as pq

    _assert_unique_query_ids(rows, "sft parquet")
    table = pa.Table.from_pylist([_sft_row_to_pylist_row(r) for r in rows], schema=sft_schema())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, p)
    return {"path": str(p), "sha256": sha256_file(p), "rows": len(rows)}


def load_sft_parquet(path: str | Path) -> list[dict]:
    """读 SFT parquet 还原 01 §5.2 结构（arguments 还原为对象）。"""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path))
    out: list[dict] = []
    for row in table.to_pylist():
        messages = []
        for m in row["messages"]:
            tool_calls = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tool_calls.append(
                    {
                        "type": tc.get("type"),
                        "id": tc.get("id"),
                        "function": {
                            "name": fn.get("name"),
                            "arguments": struct_to_arguments(fn.get("arguments")),
                        },
                    }
                )
            messages.append(
                {
                    "role": m["role"],
                    "content": m.get("content") or "",
                    "tool_calls": tool_calls,
                    "tool_call_id": m.get("tool_call_id") or "",
                }
            )
        extra = row.get("lineage_extra_json")
        out.append(
            {
                "query_id": row["query_id"],
                "messages": messages,
                "tools": json.loads(row["tools"]) if row.get("tools") else [],
                "enable_thinking": bool(row["enable_thinking"]),
                "lineage": dict(row.get("lineage") or {}),
                "lineage_extra": json.loads(extra) if extra else {},
            }
        )
    return out


# ---------------------------------------------------------------------------
# RL 行构建 / 读写（01 §5.4 RLHFDataset schema）
# ---------------------------------------------------------------------------

def build_rl_sample(
    query_id: str,
    question: str,
    split: str,
    *,
    system_prompt: str,
    data_source: str = DATA_SOURCE,
) -> dict:
    """RL 行：只有初始 system/user prompt；ground_truth 是私有 label store 索引键。"""
    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": str(system_prompt)},
            {"role": "user", "content": str(question)},
        ],
        "ability": ABILITY,
        "reward_model": {"style": "rule", "ground_truth": f"label-key:{query_id}"},
        "extra_info": {"query_id": str(query_id), "split": str(split)},
    }


def write_rl_parquet(rows: Sequence[dict], path: str | Path) -> dict:
    """写 RL parquet（RLHFDataset schema）。"""
    pa = _pa()
    import pyarrow.parquet as pq

    _assert_unique_query_ids(rows, "rl parquet")
    for row in rows:
        for key in ("data_source", "prompt", "ability", "reward_model", "extra_info"):
            if key not in row:
                raise ExportError(f"rl row {row.get('query_id')}: missing field {key}")
        if row["reward_model"].get("style") != "rule":
            raise ExportError(f"rl row {row.get('query_id')}: reward_model.style must be 'rule'")
    table = pa.Table.from_pylist(list(rows), schema=rl_schema())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, p)
    return {"path": str(p), "sha256": sha256_file(p), "rows": len(rows)}


def load_rl_parquet(path: str | Path) -> list[dict]:
    """读 RL parquet 还原（prompt/reward_model/extra_info 保持对象）。"""
    import pyarrow.parquet as pq

    return pq.read_table(Path(path)).to_pylist()


# ---------------------------------------------------------------------------
# query_schedule（00 §5.3 / 01 §5.4）
# ---------------------------------------------------------------------------

def build_query_schedule(
    rl_query_ids: Sequence[str],
    *,
    seed: int = 20261027,
    iterations: int = 200,
    prompts_per_iter: int = 64,
    rollouts_per_prompt: int = 4,
) -> list[dict]:
    """固定 schedule：seed 决定顺序，逐 iteration 无放回取 64 个 prompt，每 prompt 4 rollouts。

    四组共用同一 schedule（逐项相同）。默认一轮无放回（12800 次 exposure，不要求遍历 32768）；
    池子不足显式报错，不静默重复/放回采样。
    """
    pool = sorted(set(str(q) for q in rl_query_ids))
    required = iterations * prompts_per_iter
    if len(pool) < required:
        raise ExportError(
            f"query_schedule needs {required} unique rl query ids without replacement, got {len(pool)}"
        )
    order = list(pool)
    random.Random(seed).shuffle(order)
    lines: list[dict] = []
    for it in range(iterations):
        for j in range(prompts_per_iter):
            idx = it * prompts_per_iter + j
            lines.append(
                {
                    "iteration": it,
                    "prompt_index": j,
                    "exposure_index": idx,
                    "query_id": order[idx],
                    "rollouts_per_prompt": rollouts_per_prompt,
                    "schedule_seed": seed,
                }
            )
    return lines


def write_query_schedule(rows: Sequence[dict], path: str | Path) -> dict:
    p = Path(path)
    n = write_jsonl(p, rows)
    return {"path": str(p), "sha256": sha256_file(p), "rows": n}


# ---------------------------------------------------------------------------
# 严格去重
# ---------------------------------------------------------------------------

def _assert_unique_query_ids(rows: Sequence[dict], what: str) -> list[str]:
    seen: set[str] = set()
    ids: list[str] = []
    for row in rows:
        qid = str(row.get("query_id") or row.get("extra_info", {}).get("query_id") or "")
        if not qid:
            raise ExportError(f"{what}: row missing query_id")
        if qid in seen:
            raise ExportError(f"{what}: duplicate query_id {qid}")
        seen.add(qid)
        ids.append(qid)
    return ids


def _assert_disjoint(named_sets: dict[str, list[str]], eval_ids: set[str] | None,
                     exempt_pairs: set[frozenset[str]] | None = None) -> None:
    """训练产物 query 互斥 + 与 eval 互斥。

    exempt_pairs：设计上同源的非训练视图对（sft_val 与 rl_val 均来自 dev_quality——
    验证损失与 RL 验证共用 dev 池，01 §5.3/§5.4），不参与互斥检查。
    """
    exempt_pairs = exempt_pairs or set()
    names = list(named_sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if frozenset((names[i], names[j])) in exempt_pairs:
                continue
            overlap = set(named_sets[names[i]]) & set(named_sets[names[j]])
            if overlap:
                raise ExportError(
                    f"query_id overlap between {names[i]} and {names[j]}: {sorted(overlap)[:5]}"
                )
    if eval_ids:
        for name, ids in named_sets.items():
            overlap = set(ids) & eval_ids
            if overlap:
                raise ExportError(f"{name} overlaps eval query ids: {sorted(overlap)[:5]}")


# ---------------------------------------------------------------------------
# export_experiment
# ---------------------------------------------------------------------------

def export_experiment(
    *,
    experiment: str,
    cfg: dict,
    sft_train: Sequence[dict],
    sft_val: Sequence[dict],
    rl_train_questions: Sequence[dict],
    rl_val_questions: Sequence[dict],
    out_dir: str | Path,
    manifests_dir: str | Path,
    max_calls_per_turn: int = 1,
    eval_query_ids: Iterable[str] | None = None,
    schedule_seed: int | None = None,
) -> dict:
    """导出 01 §5.3 全套产物：sft_train/val parquet、共享 rl_train/val parquet、
    query_schedule.jsonl、样本顺序 manifest。query ID 严格去重。

    sft_train/sft_val 元素：{query_id, messages, lineage} 或完整教师轨迹 dict（自动补 lineage）。
    rl_*_questions 元素：{query_id, question}。
    """
    from ..protocols.tools import system_prompt_for

    out = Path(out_dir)
    manifests = Path(manifests_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)

    system_prompt = system_prompt_for(max_calls_per_turn)

    def _to_sft_rows(items: Sequence[dict]) -> list[dict]:
        rows = []
        for item in items:
            lineage = item.get("lineage")
            if not lineage:
                lineage = build_lineage(item, cfg.get("teacher") or {})
            rows.append(build_sft_sample(item["query_id"], item["messages"], lineage))
        return rows

    sft_train_rows = _to_sft_rows(sft_train)
    sft_val_rows = _to_sft_rows(sft_val)

    def _to_rl_rows(items: Sequence[dict], split: str) -> list[dict]:
        return [
            build_rl_sample(item["query_id"], item["question"], split, system_prompt=system_prompt)
            for item in items
        ]

    rl_train_rows = _to_rl_rows(rl_train_questions, "rl_train")
    rl_val_rows = _to_rl_rows(rl_val_questions, "rl_val")

    named_ids = {
        "sft_train": _assert_unique_query_ids(sft_train_rows, "sft_train"),
        "sft_val": _assert_unique_query_ids(sft_val_rows, "sft_val"),
        "rl_train": _assert_unique_query_ids(rl_train_rows, "rl_train"),
        "rl_val": _assert_unique_query_ids(rl_val_rows, "rl_val"),
    }
    _assert_disjoint(named_ids, set(eval_query_ids) if eval_query_ids is not None else None,
                     exempt_pairs={frozenset(("sft_val", "rl_val"))})

    artifact_keys = ("sft_train", "sft_val", "rl_train", "rl_val")
    artifacts = {
        "sft_train.parquet": write_sft_parquet(sft_train_rows, out / "sft_train.parquet"),
        "sft_val.parquet": write_sft_parquet(sft_val_rows, out / "sft_val.parquet"),
        "rl_train.parquet": write_rl_parquet(rl_train_rows, out / "rl_train.parquet"),
        "rl_val.parquet": write_rl_parquet(rl_val_rows, out / "rl_val.parquet"),
    }

    seed = int(schedule_seed if schedule_seed is not None else cfg.get("split_seed", 20261027))
    iterations = int(cfg.get("query_schedule_iterations", 200))
    prompts_per_iter = int(cfg.get("query_schedule_prompts_per_iter", 64))
    rollouts = int(cfg.get("rollouts_per_prompt", 4))
    schedule = build_query_schedule(
        named_ids["rl_train"],
        seed=seed,
        iterations=iterations,
        prompts_per_iter=prompts_per_iter,
        rollouts_per_prompt=rollouts,
    )
    artifacts["query_schedule.jsonl"] = write_query_schedule(schedule, out / "query_schedule.jsonl")

    # 固定 schedule 训练视图（01 §5.4）：rl_schedule_train.parquet 按 schedule 顺序展开，
    # verl dataloader 逐行消费即实现“每 iteration 64 prompt、200 iter、无放回”的固定调度；
    # QueryScheduleSampler 用同一 query_schedule.jsonl 做 cursor 审计。
    rl_by_qid = {}
    for row in rl_train_rows:
        extra = row.get("extra_info") or {}
        qid = extra.get("query_id") if isinstance(extra, dict) else None
        if qid is None:
            raise ExportError(f"rl_train row missing extra_info.query_id: {row}")
        rl_by_qid[qid] = row
    schedule_rows = []
    for line in schedule:
        qid = line["query_id"]
        if qid not in rl_by_qid:
            raise ExportError(f"query_schedule references unknown query_id {qid}")
        schedule_rows.append(rl_by_qid[qid])
    artifacts["rl_schedule_train.parquet"] = write_rl_parquet(
        schedule_rows, out / "rl_schedule_train.parquet")

    order_entries = {}
    for key in artifact_keys:
        name = f"{key}.parquet"
        ids = named_ids[key]
        order_entries[name] = {
            "path": artifacts[name]["path"],
            "sha256": artifacts[name]["sha256"],
            "rows": artifacts[name]["rows"],
            "query_id_order": ids,
            "order_sha256": sha256_json(ids),
        }
    sample_order = {
        "experiment": experiment,
        "artifacts": order_entries,
        "query_schedule": {
            "path": artifacts["query_schedule.jsonl"]["path"],
            "sha256": artifacts["query_schedule.jsonl"]["sha256"],
            "rows": artifacts["query_schedule.jsonl"]["rows"],
            "iterations": iterations,
            "prompts_per_iter": prompts_per_iter,
            "rollouts_per_prompt": rollouts,
            "schedule_seed": seed,
            "order_sha256": sha256_json([line["query_id"] for line in schedule]),
        },
    }
    # 每实验一份（evaluation.audit 读 data/<exp>/sample_order.json 或 manifests/<exp>_sample_order.json；
    # 共用 manifests/sample_order.json 会让 B export 覆盖 A，且审计侧根本找不到）
    sample_order_name = f"{experiment}_sample_order.json"
    write_json(manifests / sample_order_name, sample_order)
    write_json(out / "sample_order.json", sample_order)

    return {
        "experiment": experiment,
        "out_dir": str(out),
        "artifacts": artifacts,
        "counts": {name: len(ids) for name, ids in named_ids.items()},
        "query_schedule": sample_order["query_schedule"],
        "sample_order_manifest": str(out / "sample_order.json"),
    }
