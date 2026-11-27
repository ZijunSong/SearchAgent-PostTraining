"""transforms/compress.py —— 实验 D：工具结果轻量压缩（04 §3/§5）。

契约要点（04）：
- `render_observation(raw_result, public_question, originating_search_query, visible_state,
  compression_config)` 返回 RenderedObservation；抽取实现**委托**
  retrieval.renderer.select_extractive_sentences，保持单一确定性实现。
- 压缩输入严格限于公开问题、当前工具参数、当前工具原始返回、此前模型可见状态；
  签名不接受 gold 标签、原始最终答案或未公开的未来 query（04 §2）。
- 去重仅对**当前上下文已完整出现**的同一 (doc_id, sid)（04 §3.3）；此前原文仍在上下文中，
  visibility 保留；不做跨文档模糊去重。
- expand=true 返回与 standard **逐字一致** 的标准原文窗口（04 §4）；expand 是真实工具动作，
  计时计调用，不在 renderer 后台偷偷补证据。
- 元数据（hash/token 统计）放 compression_meta / 日志，不进 prompt（04 §3.2）。
"""
from __future__ import annotations

from typing import Any

from ..protocols.visibility import VisibilityState
from ..retrieval.renderer import (DEFAULT_COMPRESSION_CONFIG, RenderedObservation,
                                  render_standard_window, select_extractive_sentences)

__all__ = [
    "DEFAULT_COMPRESSION_CONFIG",
    "RenderedObservation",
    "render_observation",
    "render_expand",
    "visible_pairs_from_state",
]


def visible_pairs_from_state(visible_state: Any) -> set[tuple[str, int]]:
    """从可见性状态（VisibilityState / snapshot dict / None）取当前上下文完整可见句对。"""
    if visible_state is None:
        return set()
    if isinstance(visible_state, VisibilityState):
        return set(visible_state.visible_pairs())
    if isinstance(visible_state, dict):
        snap = visible_state.get("visible_sentences", visible_state)
        out: set[tuple[str, int]] = set()
        for pair in snap or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out.add((str(pair[0]), int(pair[1])))
        return out
    raise TypeError(f"unsupported visible_state type: {type(visible_state)!r}")


def _normalize_window(raw_result: Any) -> dict:
    """raw_result -> 标准原文窗口 dict（server /read 或 fit_sentence_window 同构）。"""
    if not isinstance(raw_result, dict):
        raise TypeError("raw_result must be a dict (standard read window)")
    window = raw_result.get("window") if isinstance(raw_result.get("window"), dict) else raw_result
    if "sentences" not in window:
        raise ValueError("raw_result must contain 'sentences' (standard read window)")
    return window


def render_observation(
    raw_result: Any,
    public_question: str,
    originating_search_query: str,
    visible_state: Any,
    compression_config: dict | None,
    *,
    counter: Any = None,
    expand: bool = False,
) -> RenderedObservation:
    """D 模式工具观察渲染（04 §2/§3）。

    - raw_result：当前工具原始返回（标准原文窗口）；仅用于产生真实 observation，
      RL actor 上下文 / 轨迹 mask / 奖励可见性都用返回的 rendered 版本（04 §2）。
    - public_question / originating_search_query：仅公开信息，供确定性词法选句；
      签名不接受 gold / 原始最终答案 / 未公开未来 query。
    - visible_state：此前模型可见状态；去重只针对其中**完整可见**的同一 (doc_id, sid)。
    - compression_config：04 §3.2 冻结参数（mode/预算/邻句/去重等）；非法项由 renderer 拒绝。
    - counter：模型 tokenizer 计数器（预算按 tokenizer tokens，不按字符估算）；
      缺省加载真实 Qwen tokenizer（测试必须显式注入替身或真实计数器）。
    - expand=true：返回与 standard **逐字一致** 的标准原文窗口（04 §4）。
    """
    if counter is None:
        from ..utils.tokens import get_token_counter

        counter = get_token_counter()
    window = _normalize_window(raw_result)
    cfg = dict(DEFAULT_COMPRESSION_CONFIG)
    if compression_config:
        cfg.update(compression_config)

    if expand:
        # expand=true 与 standard 逐字一致；只在 compression_meta 标注（04 §4）
        obs = render_standard_window(window, counter)
        obs.compression_meta["raw_read_body_budget"] = int(cfg["raw_read_body_budget"])
        obs.compression_meta["expand"] = True
        return obs

    pairs = visible_pairs_from_state(visible_state)
    return select_extractive_sentences(
        window,
        str(public_question or ""),
        str(originating_search_query or ""),
        cfg,
        counter,
        visible_pairs=pairs,
    )


def render_expand(
    raw_result: Any,
    compression_config: dict | None = None,
    *,
    counter: Any = None,
) -> RenderedObservation:
    """read(expand=true) 的观察渲染：与 C 的 standard 窗口逐字一致（04 §4）。

    expand 是模型可见的真实工具动作：本函数只负责渲染，调用方必须照常计时、计原子调用。
    """
    return render_observation(
        raw_result,
        public_question="",
        originating_search_query="",
        visible_state=None,
        compression_config=compression_config,
        counter=counter,
        expand=True,
    )
