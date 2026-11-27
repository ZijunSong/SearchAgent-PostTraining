# 实施契约（供并行实现者共享）

工程根：`/mnt/songzijun/SearchAgent-PostTraining/search_agent_latency`
运行：`cd <工程根> && SAL_ROOT=$PWD PYTHONPATH=src python3 ...`（Python 3.12.13）
规格文档：`../instruction_markdown_files/0{0..5}_*.md`（实现前先读自己负责的那几份）

## 已完成的共享脊柱（只读，勿改；发现问题先报告）

- `src/search_agent_latency/config.py`：`load_common()` / `resolve_experiment(name)` -> `ResolvedConfig`
  （`.data` dict、`.get("a.b")`、`.budget`、`.assert_budget_contract()`、`config_diff`、`parse_overrides`）。
- `src/search_agent_latency/utils/`：`hashing`（sha256_file/text/json/short_hash）、`io`（read/write json/jsonl/yaml、
  atomic_write_text、iter_jsonl）、`tokens`（`get_token_counter(dir)` 真实 Qwen tokenizer 计数；
  `fit_sentence_window(counter, sentences, max_tokens, start_sid, start_offset)` 返回
  `{sentences:[{sid,text,start_offset,end_offset,is_complete}], window_start, next_cursor, token_count}`，
  offset 为 Unicode code-point）。
- `src/search_agent_latency/protocols/`：
  - `messages.py`：`Message/ToolCall/Conversation`（OpenAI 风格 dict、arguments 恒为对象）、
    `parse_tool_calls_qwen3_coder(text)->(calls,errors)`、`render_tool_call_qwen3_coder`、
    `split_assistant_response(text)->(preamble,calls,errors,is_final_candidate)`、`make_tool_result`。
  - `tools.py`：`TOOL_SCHEMAS`、`system_prompt_for(max_calls_per_turn)`、`coerce_arguments`、
    `validate_tool_call(name,args,discovered_docs=...,remaining_atomic_calls=...)->ToolValidation`、
    `ToolError/serialize_error`（结构化可恢复错误 JSON）。
  - `final_answer.py`：`parse_final_answer(text)`、`check_citation_visibility`、`parse_and_check(text, visibility)`。
  - `visibility.py`：`VisibilityState`（note_search_hit(query,doc_ids,call_index,batch_id)、
    note_read_window(doc_id, sentence_texts, fragments)、is_sentence_fully_visible、visible_pairs、snapshot）、
    `EpisodeState`（attempted_calls/atomic_calls/tool_batches/assistant_turns/generated_tokens/
    termination_reason/budget_forced_final/events/to_dict）。
- `src/search_agent_latency/evaluation/metrics.py`：官方 Hotpot normalize/EM/F1、supporting-fact/joint、
  MuSiQue 段落级 support、`grounded_success(...)`。

## 各模块对外 API（跨模块集成按此签名实现）

### data/corpus.py
- `canonical_text(sentences: list[str]) -> str`；`doc_id_for(title, canonical) -> str`（`d_`+sha256[:16]）
- `build_corpus(sources_cfg, out_dir) -> dict`（写 `public_corpus/docs.jsonl` + `private_labels/labels.jsonl` + 返回 manifest dict）
  文档行：`{doc_id,title,sentences:[{sid,text}],source_dataset,content_sha256}`
- `load_docs(corpus_dir) -> dict[doc_id, dict]`、`load_labels(private_dir) -> dict[query_id, gold]`

### data/splits.py
- `build_splits(questions, cfg) -> dict`（写 `manifests/splits.json`；split_seed=20261027；
  集合：sft_candidates 24576 / rl_train 32768 / dev_quality 1024 / dev_latency 256 / smoke_train 32 /
  hotpot_eval=官方 validation 全量 / musique_eval=官方 answerable dev 全量；去重分组按规范化问题）

### data/hotpot.py / data/musique.py
- `download(out_dir) -> dict(路径+sha256)`、`verify(...) -> bool`、`load_questions(path) -> list[dict]`

### retrieval/index.py
- `build_index(docs: list[dict], index_dir) -> dict`（bm25s；写 corpus/index hashes）
- `class BM25Index: load(index_dir); search(query, top_k=5) -> list[{doc_id,title,rank,score,preview_text}]`
  （tie 用 doc_id 打破；preview 用文档开头原文，<=128 tokenizer tokens，标 preview）

### retrieval/server.py
- `create_app(index_dir, corpus_dir, cfg) -> FastAPI app`：`/healthz /version /search /read`
  （同步 BM25 走线程池；返回 corpus/index hashes、bm25 参数、服务版本）
- `read` 支持 `start_sid/start_offset/expand`；未知 doc_id 返回结构化错误（不自动 search）

### retrieval/client.py
- `class RetrievalClient(base_url, timeout_s=10.0)`：async `search(query)` / `read(doc_id,start_sid,start_offset,expand)`
  / `health()` / `version()`；httpx.AsyncClient

### retrieval/renderer.py
- `render_search(...)`：标题+doc_id+原序排名+preview（预览不计完整句证据）
- `render_read_standard(doc, start_sid, start_offset, counter, max_tokens=1024)`：
  返回 `{window_start, next_cursor, sentences:[{sid,text,start_offset,end_offset,is_complete}], ...}`
  —— 与 utils.tokens.fit_sentence_window 一致的原文窗口
- `render_read_extractive(...)`：D 模式（先标准窗口再选句；`mode=extractive_sentences` 配置见 configs/experiments/D.yaml）；
  expand=true 时返回与 standard **逐字一致**
- `RenderedObservation` dataclass：`payload`(模型可见 JSON 字符串)、`raw_tokens`、`visible_tokens`、
  `fragments`（供 visibility 更新）、`compression_meta`

### agent/executor.py
- `class ToolExecutor(client, cfg, mode="serial"|"parallel")`：
  `async execute_batch(calls: list[ToolCall], state: EpisodeState, batch_id: int) -> list[ToolOutcome]`
  - validate（数量<=max_calls_per_turn、schema、剩余预算、discovered_doc 约束用执行前快照）
  - serial/parallel 两 scheduler；episode 内并发上限 2；跨 episode 公共 semaphore
  - 每工具独立 timeout 10s，单项失败不取消另一项；按**模型输出顺序**返回
  - attempted vs executed 分开计数；错误返回结构化 ToolError
- `ToolOutcome`：`{call, ok, payload_str, error, start_ns, end_ns, visible_fragments}`

### agent/loop.py
- `run_episode(model_fn, question, question_id, tools_env, cfg, seed) -> EpisodeResult`（CPU 可测的
  episode controller：预算 12 原子调用/13 回合/每轮 512/全 episode 4096/上下文 16384/final-only）
- `class SearchAgentLoop`：verl AgentLoop 适配（**延迟 import verl**；未安装 verl 时仅 run_episode 可用）
- AgentLoopOutput 语义：response_mask 仅真实 assistant 生成位；工具观察位 0；reward 落最后有效生成位

### agent/termination.py
- `decide_termination(...) -> {termination_reason, budget_forced_final, final_only}`；
  原因枚举见 protocols.visibility.TERMINATION_REASONS

### agent/token_wiring.py
- `render_template(chat, tools_schema, tokenizer, enable_thinking=False) -> str`
- `build_continuous_tokens(...)`、`compare_roundtrip(...)`（真实 tokenizer 往返；不匹配必须报错）

### training/reward.py
- `compute_reward(pred_answer, pred_pairs, gold, visibility, cfg) -> RewardBreakdown`
  `R_Q = 1[V]*(0.6*EM + 0.4*F1_support)`；V = 协议正确且引用全可见；映射 (doc_id,sid)->官方 (title,sid)
  经内容哈希/源别名核对；gold 通过 `ground_truth` 键从私有 label store 查取（reward 可读 private，模型不可见）

### training/verl_adapter.py
- `resolve_verl_config(exp_cfg) -> dict`（映射到锁定 verl 字段；输出 resolved YAML 文本 + coverage 报告）
- `assert_resolved(resolved: dict)`：断言 01 §7.3 全部字段；未消费字段 -> 报错（coverage）

### training/sft.py / training/rl.py / training/checkpoint.py
- `training.sft` 可 `python -m search_agent_latency.training.sft --resolved-config <yaml>` 启动（torchrun）；
  assistant-only loss `sequence_mean_assistant_token_mean`（公式见 01 §6）
- `training.rl` Ray driver 入口；固定 query_schedule cursor
- `checkpoint.py`：`export_checkpoint(experiment, stage, step, out_dir)`（verl model merger，延迟 import）、
  `verify_export(out_dir)`、`resume_meta(...)` 校验 experiment/seed/lock/cursor

### transforms/parallelize.py（02 §4）
- `consolidate_reads(trajectory) -> transform_report`、`propose_batch(prefix, frozen_teacher)`、
  `validate_dependencies(prefix_snapshot, batch)`、`replay_and_continue(...)`、`validate_quality(...)`

### transforms/early_stop.py（03）
- `enumerate_prefixes(trajectory)`、`visible_gold_coverage(prefix, private_gold)`、
  `probe_answer(prefix_messages, frozen_teacher, seed)`、`judge_prefix(prefix, candidates, private_gold)`、
  `build_stopped_trajectory(prefix, candidate_answer)`

### transforms/compress.py（04）
- `select_extractive_sentences(window, question, search_query, cfg, counter) -> RenderedObservation`（确定性）

### evaluation/runner.py / statistics.py / audit.py
- runner：部署+episode 执行，三种时间 T_E2E/T_first_final_content/TTFT·TPOT；trace.jsonl 事件（05 §8）
- statistics：paired bootstrap（10,000 次、seed 固定）、Bonferroni 检验族、noninferiority
- audit：`audit_experiment_matrix`（05 §2 允许/禁止差异）、`audit_lineage`、`audit_datasets`

## 硬规则

1. **禁止 TODO 充当完成**；未实现不得写成已实现。失败/缺失明确抛错或返回 FAIL 状态。
2. 所有产出必须基于真实执行；不得伪造 metrics/日志/哈希。测试必须在报告前真实跑通。
3. 无 GPU 机器：GPU/多节点相关代码要完整实现，但测试用 mock/小型替身，且显式标 `requires_gpu`。
4. 可选依赖（verl/vllm/bm25s/fastapi/httpx/transformers）一律延迟 import 或模块内 try/except，
   保证 `PYTHONPATH=src python3 -c "import search_agent_latency.xxx"` 在裸 Python 下成功。
5. 写文件内容里**不要出现字面的工具协议闭合标记**（如 angle-bracket 包裹的 parameter/function/tool_call
   闭合标签）；需要时用字符串拼接在运行时构造（参考 protocols/messages.py 的做法）。
6. 测试放 `tests/unit/`，命名 `test_<area>_<topic>.py`；共享 fixture 放 `tests/conftest.py`（若需）。
   真实 Qwen tokenizer：`/mnt/songzijun/models/Qwen3.8-27B`（tokenizer 已验证可加载）。
   用 `pytest -q tests/unit/<你的文件>` 必须全绿。
8. 风格：`from __future__ import annotations`、dataclass、类型标注、中文注释说明契约依据。
9. 只写自己负责的文件；发现脊柱 bug 在最终报告中说明，不要顺手大改。
