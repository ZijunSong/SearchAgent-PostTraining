"""evaluation/statistics.py —— 配对 bootstrap、多重性校正与报告产物（05 §9/§11）。

契约要点：
- query 配对 bootstrap：同一 query 的两系统指标配对，按 query 重采样；固定 seed=20261027、
  默认 10,000 次（测试可配小值）；多训练 seed 时按训练 seed 与 query 分层/聚类，
  不把同一题的重复时延当独立新题。
- 时延报比值及置信区间；质量报绝对百分点差。
- “完全不损质量”严格门槛：B/C/D 相对 A 的质量差 CI 下界>=0；否则输出 inconclusive/degraded，
  不把 p>0.05 当证明相等。预登记非劣界 -1pp 只能表述为“在预设 1pp 容差内非劣”。
- 6 项检验族（3 比较 x 2 主指标 EM/grounded success）Bonferroni：每项单侧 1-0.05/6 下置信界，
  与 0 或 -1pp 比较；保存普通区间与调整后区间。相邻增量 B−A、C−B、D−C 另报。
- 阈值必须在测试前写入 manifest；无数据表格留空/NOT_RUN，不填模拟值；图只画真实记录。
"""
from __future__ import annotations

import datetime
import json
import random
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..utils.hashing import sha256_file, sha256_text
from ..utils.io import atomic_write_text, write_json, write_jsonl

# ---- 预登记常量（测试前写入 manifest，不得按 test 收益调整） ----
DEFAULT_BOOTSTRAP_SEED = 20261027
DEFAULT_RESAMPLES = 10000
FAMILY_ALPHA = 0.05
N_TESTS = 6                      # B/C/D vs A x (Answer EM, grounded success)
PREREGISTERED_NONINFERIORITY_MARGIN_PP = -1.0   # 预登记非劣界：-1 个百分点
CI_LEVEL = 0.95

EXPERIMENTS = ("A", "B", "C", "D")
ADJACENT_PAIRS = (("B", "A"), ("C", "B"), ("D", "C"))
VS_A_PAIRS = (("B", "A"), ("C", "A"), ("D", "A"))

QUALITY_METRICS = ("answer_em", "grounded_success")
REPORT_FILES = (
    "main_quality.csv", "main_latency.csv", "training_budget.csv",
    "data_preparation_cost.csv", "mechanism_ablation.csv", "failures.jsonl",
    "summary.md", "reproducibility_manifest.json",
)


# ---------------------------------------------------------------------------
# 配对 bootstrap
# ---------------------------------------------------------------------------

@dataclass
class BootstrapResult:
    """单个比较的 bootstrap 结果（保存分布供 Bonferroni 下界使用）。"""

    statistic: str                     # "mean_diff_pp" | "mean_ratio"
    point: float
    ci_low: float
    ci_high: float
    ci_level: float
    seed: int
    resamples: int
    n_queries: int
    samples: list[float] = field(default_factory=list)
    dropped_ids: list[str] = field(default_factory=list)

    def to_dict(self, include_samples: bool = False) -> dict:
        out = {
            "statistic": self.statistic,
            "point": self.point,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_level": self.ci_level,
            "seed": self.seed,
            "resamples": self.resamples,
            "n_queries": self.n_queries,
            "dropped_ids": list(self.dropped_ids),
        }
        if include_samples:
            out["samples"] = list(self.samples)
        return out


def _quantile(sorted_xs: Sequence[float], q: float) -> float:
    if not sorted_xs:
        raise ValueError("empty sample list")
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    pos = (len(sorted_xs) - 1) * max(0.0, min(1.0, q))
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return float(sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac)


def paired_bootstrap(
    values_a: Mapping[str, float] | Sequence[float],
    values_b: Mapping[str, float] | Sequence[float],
    *,
    statistic: str = "mean_diff_pp",
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    alpha: float = 1 - CI_LEVEL,
    cluster_ids: Mapping[str, str] | None = None,
) -> BootstrapResult:
    """query 配对 bootstrap（05 §9）。

    - values_a / values_b：{query_id: 指标值} 或已对齐序列；dict 形态按交集配对，
      单侧出现的 query 记 dropped_ids（不悄悄补齐）。
    - statistic="mean_diff_pp"：质量绝对百分点差（(b-a)*100，输入为 0-1 比例）；
      statistic="mean_ratio"：时延比值 mean(b)/mean(a)。
    - cluster_ids：query_id -> 训练 seed/簇 id；按簇整体重采样（分层/聚类），
      同一题重复测量不当独立新题。
    """
    if statistic not in ("mean_diff_pp", "mean_ratio"):
        raise ValueError(f"unknown statistic {statistic!r}")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    dropped: list[str] = []
    if isinstance(values_a, Mapping) and isinstance(values_b, Mapping):
        keys = sorted(set(values_a) & set(values_b))
        dropped = sorted((set(values_a) ^ set(values_b)))
        a = [float(values_a[k]) for k in keys]
        b = [float(values_b[k]) for k in keys]
        ids = list(keys)
    else:
        a = [float(x) for x in values_a]
        b = [float(x) for x in values_b]
        if len(a) != len(b):
            raise ValueError("aligned sequences must have equal length")
        ids = [str(i) for i in range(len(a))]
    n = len(a)
    if n == 0:
        raise ValueError("no paired queries to bootstrap")

    def _stat(idx: Sequence[int]) -> float:
        ma = sum(a[i] for i in idx) / len(idx)
        mb = sum(b[i] for i in idx) / len(idx)
        if statistic == "mean_diff_pp":
            return (mb - ma) * 100.0
        if ma == 0:
            raise ValueError("mean of baseline is zero; ratio undefined")
        return mb / ma

    point = _stat(list(range(n)))
    rng = random.Random(seed)
    samples: list[float] = []
    if cluster_ids:
        clusters: dict[str, list[int]] = {}
        for i, qid in enumerate(ids):
            clusters.setdefault(str(cluster_ids.get(qid, qid)), []).append(i)
        cl_keys = sorted(clusters)
        for _ in range(resamples):
            idx: list[int] = []
            for _ in range(len(cl_keys)):
                idx.extend(clusters[cl_keys[rng.randrange(len(cl_keys))]])
            samples.append(_stat(idx))
    else:
        for _ in range(resamples):
            idx = [rng.randrange(n) for _ in range(n)]
            samples.append(_stat(idx))
    samples_sorted = sorted(samples)
    ci_low = _quantile(samples_sorted, alpha / 2)
    ci_high = _quantile(samples_sorted, 1 - alpha / 2)
    return BootstrapResult(
        statistic=statistic, point=point, ci_low=ci_low, ci_high=ci_high,
        ci_level=1 - alpha, seed=seed, resamples=resamples, n_queries=n,
        samples=samples, dropped_ids=dropped)


def bonferroni_lower_bound(
    samples: Sequence[float],
    *,
    n_tests: int = N_TESTS,
    alpha: float = FAMILY_ALPHA,
) -> float:
    """Bonferroni 校正的单侧下置信界（05 §9）：置信水平 1-0.05/6 的下界。

    percentile bootstrap：取 bootstrap 分布的 alpha/n_tests 分位数。
    """
    if n_tests <= 0:
        raise ValueError("n_tests must be positive")
    xs = sorted(float(s) for s in samples)
    return _quantile(xs, alpha / n_tests)


def classify_quality_gate(
    ci_low: float,
    ci_high: float,
    *,
    margin_pp: float = PREREGISTERED_NONINFERIORITY_MARGIN_PP,
) -> str:
    """质量 gate 分级（05 §9）。

    - ci_low >= 0：pass_strict_no_loss（严格无损门槛通过）
    - ci_low >= margin_pp：pass_noninferior_within_margin（仅“在预设 1pp 容差内非劣”，非无损）
    - ci_high < margin_pp 或 ci_high < 0：degraded
    - 其余：inconclusive（不得把不显著当证明相等）
    """
    if ci_low >= 0:
        return "pass_strict_no_loss"
    if ci_low >= margin_pp:
        return "pass_noninferior_within_margin"
    if ci_high < 0:
        return "degraded"
    return "inconclusive"


def quality_comparison(
    values_a: Mapping[str, float] | Sequence[float],
    values_b: Mapping[str, float] | Sequence[float],
    *,
    metric: str = "answer_em",
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    margin_pp: float = PREREGISTERED_NONINFERIORITY_MARGIN_PP,
    n_tests: int = N_TESTS,
) -> dict:
    """质量比较完整报告：普通 CI + Bonferroni 单侧下界 + gate 分级。"""
    boot = paired_bootstrap(values_a, values_b, statistic="mean_diff_pp",
                            seed=seed, resamples=resamples)
    lcb = bonferroni_lower_bound(boot.samples, n_tests=n_tests)
    gate = classify_quality_gate(boot.ci_low, boot.ci_high, margin_pp=margin_pp)
    # 校正后区间下界换成 Bonferroni 单侧下界，上界沿用普通区间上界
    gate_adj = classify_quality_gate(lcb, boot.ci_high, margin_pp=margin_pp)
    return {
        "metric": metric,
        "statistic": "mean_diff_pp",
        "point_pp": boot.point,
        "ci": [boot.ci_low, boot.ci_high],
        "ci_level": boot.ci_level,
        "bonferroni": {"n_tests": n_tests, "family_alpha": FAMILY_ALPHA,
                       "one_sided_level": 1 - FAMILY_ALPHA / n_tests,
                       "lower_bound_pp": lcb},
        "gate": gate,
        "gate_bonferroni": gate_adj,
        "margin_pp": margin_pp,
        "bootstrap": boot.to_dict(),
    }


def latency_comparison(
    values_a: Mapping[str, float] | Sequence[float],
    values_b: Mapping[str, float] | Sequence[float],
    *,
    metric: str = "t_e2e_s",
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    resamples: int = DEFAULT_RESAMPLES,
) -> dict:
    """时延比较：比值 + 置信区间（05 §9）。比值 <1 表示 B 更快。"""
    boot = paired_bootstrap(values_a, values_b, statistic="mean_ratio",
                            seed=seed, resamples=resamples)
    return {
        "metric": metric,
        "statistic": "mean_ratio",
        "point_ratio": boot.point,
        "ci": [boot.ci_low, boot.ci_high],
        "ci_level": boot.ci_level,
        "bootstrap": boot.to_dict(),
    }


def adjacent_increments(points_by_pair: Mapping[str, float]) -> dict:
    """相邻增量（05 §9）：B−A、C−B、D−C，识别每项技术的贡献。

    points_by_pair 键形如 "B-A"/"C-B"/"D-C"（或传 {exp: point} 时自动求差）。
    """
    out: dict[str, float | None] = {}
    if all(k in points_by_pair for k in ("A", "B", "C", "D")):
        for hi, lo in ADJACENT_PAIRS:
            out[f"{hi}-{lo}"] = float(points_by_pair[hi]) - float(points_by_pair[lo])
        return out
    for hi, lo in ADJACENT_PAIRS:
        key = f"{hi}-{lo}"
        out[key] = float(points_by_pair[key]) if key in points_by_pair else None
    return out


# ---------------------------------------------------------------------------
# build_reports（05 §11）
# ---------------------------------------------------------------------------

def _load_results(results_dir: Path) -> dict[str, dict]:
    """从 results_dir/<exp>/{summary.json, episodes.jsonl, quality.json} 装载真实记录。"""
    out: dict[str, dict] = {}
    for exp in EXPERIMENTS:
        d = results_dir / exp
        entry: dict[str, Any] = {"status": "NOT_RUN"}
        if d.is_dir():
            summary = d / "summary.json"
            if summary.exists():
                entry["summary"] = json.loads(summary.read_text(encoding="utf-8"))
                entry["status"] = entry["summary"].get("status", "NOT_RUN")
            episodes = d / "episodes.jsonl"
            if episodes.exists():
                rows = []
                with open(episodes, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
                entry["episodes"] = rows
            quality = d / "quality.json"
            if quality.exists():
                entry["quality"] = json.loads(quality.read_text(encoding="utf-8"))
        out[exp] = entry
    return out


def _code_sha() -> str:
    """源码树内容哈希（reproducibility manifest 用）。"""
    root = Path(__file__).resolve().parents[2]
    src = root / "src"
    parts: list[str] = []
    if src.is_dir():
        for p in sorted(src.rglob("*.py")):
            parts.append(f"{p.relative_to(root)}:{sha256_file(p)}")
    return sha256_text("\n".join(parts))


def build_reports(
    out_dir: str | Path = "reports",
    *,
    results: Mapping[str, dict] | None = None,
    results_dir: str | Path | None = None,
) -> dict:
    """生成 05 §11 全部报告产物；正式结果缺失时留空/NOT_RUN，不填模拟值。

    产物：main_quality.csv / main_latency.csv / training_budget.csv /
    data_preparation_cost.csv / mechanism_ablation.csv / failures.jsonl /
    summary.md / reproducibility_manifest.json；
    quality_latency_frontier.pdf 仅在 matplotlib 可用且有真实记录时绘制，
    否则写 NOT_RUN 说明文件，不伪造图。
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    if results is None:
        rdir = Path(results_dir) if results_dir else root / "artifacts" / "eval"
        results = _load_results(rdir)
    mech_src = results.get("_mechanism") if isinstance(results, Mapping) else None
    data = {exp: dict(results.get(exp) or {"status": "NOT_RUN"}) for exp in EXPERIMENTS}

    failures: list[dict] = []
    quality_rows: list[str] = [
        "experiment,stage,metric,point_pp,ci_low_pp,ci_high_pp,lower_bound_pp,"
        "gate,gate_bonferroni,n_queries,status"]
    latency_rows: list[str] = [
        "experiment,profile,metric,p50,p90,p95,mean,n,status"]
    budget_rows: list[str] = [
        "experiment,sft_queries,sft_epochs,sft_optimizer_updates,rl_prompt_exposures,"
        "rollout_trajectories,rl_iterations,actor_optimizer_updates,assistant_loss_tokens,"
        "observed_tool_tokens,packed_train_tokens,training_gpu_hours,"
        "teacher_generation_gpu_hours,transform_cpu_hours,checkpoint_step,"
        "completed_fraction,infra_retries,status"]
    cost_rows: list[str] = ["experiment,cost_item,value,unit,status"]
    mechanism_rows: list[str] = ["config,metric,value,n,status"]

    any_data = False
    for exp in EXPERIMENTS:
        entry = data[exp]
        status = entry.get("status", "NOT_RUN")
        if entry.get("episodes"):
            any_data = True
        # main_quality：仅填真实记录；缺失 -> NOT_RUN 空值行
        q = entry.get("quality") or {}
        for metric in QUALITY_METRICS:
            if metric in q and status == "OK":
                item = q[metric]
                quality_rows.append(
                    f"{exp},{item.get('stage','')},{metric},{item.get('point_pp','')},"
                    f"{item.get('ci_low_pp','')},{item.get('ci_high_pp','')},"
                    f"{item.get('lower_bound_pp','')},{item.get('gate','')},"
                    f"{item.get('gate_bonferroni','')},{item.get('n_queries','')},OK")
            else:
                quality_rows.append(f"{exp},,{metric},,,,,,,,NOT_RUN")
        # main_latency
        summary = entry.get("summary") or {}
        timing = summary.get("timing") or {}
        if status == "OK" and timing:
            for key in ("t_e2e_s", "t_first_final_content_s", "tool_time_s"):
                stats = timing.get(key) or {}
                latency_rows.append(
                    f"{exp},{summary.get('profile','')},{key},{stats.get('p50','')},"
                    f"{stats.get('p90','')},{stats.get('p95','')},{stats.get('mean','')},"
                    f"{stats.get('n','')},OK")
        else:
            latency_rows.append(f"{exp},,,,,,,,NOT_RUN")
        # training_budget（05 §5.1 字段；无记录 -> NOT_RUN 空值）
        b = entry.get("training_budget") or {}
        if b:
            any_data = True
            budget_rows.append(
                ",".join(str(b.get(k, "")) for k in (
                    "sft_queries", "sft_epochs", "sft_optimizer_updates",
                    "rl_prompt_exposures", "rollout_trajectories", "rl_iterations",
                    "actor_optimizer_updates", "assistant_loss_tokens",
                    "observed_tool_tokens", "packed_train_tokens", "training_gpu_hours",
                    "teacher_generation_gpu_hours", "transform_cpu_hours",
                    "checkpoint_step", "completed_fraction", "infra_retries")) + ",OK")
        else:
            budget_rows.append(f"{exp}," + "," * 15 + "NOT_RUN")
        # data_preparation_cost
        costs = entry.get("data_preparation_cost") or {}
        if costs:
            any_data = True
            for item, value in sorted(costs.items()):
                cost_rows.append(f"{exp},{item},{value},,OK")
        else:
            cost_rows.append(f"{exp},,,,NOT_RUN")
        # failures.jsonl：真实失败 + NOT_RUN 明细（不得放行/不得省略）
        for fr in entry.get("failures") or []:
            failures.append(fr)
        if status != "OK":
            failures.append({"experiment": exp, "status": status or "NOT_RUN",
                             "reason": entry.get("reason") or "no formal eval records present",
                             "source": "build_reports"})

    # mechanism_ablation（05 §10 诊断配置；无记录 -> NOT_RUN）
    mech = dict(mech_src) if isinstance(mech_src, Mapping) else {}
    if mech:
        any_data = True
        for cfg_name, item in sorted(mech.items()):
            mechanism_rows.append(
                f"{cfg_name},{item.get('metric','')},{item.get('value','')},"
                f"{item.get('n','')},OK")
    else:
        for cfg_name in ("A_batch_runtime", "B_serial_executor", "C_compact_runtime",
                         "D_standard_runtime"):
            mechanism_rows.append(f"{cfg_name},,,,NOT_RUN")

    atomic_write_text(out / "main_quality.csv", "\n".join(quality_rows) + "\n")
    atomic_write_text(out / "main_latency.csv", "\n".join(latency_rows) + "\n")
    atomic_write_text(out / "training_budget.csv", "\n".join(budget_rows) + "\n")
    atomic_write_text(out / "data_preparation_cost.csv", "\n".join(cost_rows) + "\n")
    atomic_write_text(out / "mechanism_ablation.csv", "\n".join(mechanism_rows) + "\n")
    write_jsonl(out / "failures.jsonl", failures)

    # 图：只画真实记录；matplotlib 不可用或无数据 -> NOT_RUN 说明文件
    frontier_note = out / "quality_latency_frontier_NOT_RUN.txt"
    frontier_pdf = out / "quality_latency_frontier.pdf"
    plotted = False
    if any_data:
        try:
            import matplotlib  # 延迟 import；不可用不得伪造图

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xs: list[float] = []
            ys: list[float] = []
            labels: list[str] = []
            for exp in EXPERIMENTS:
                entry = data[exp]
                summary = entry.get("summary") or {}
                timing = summary.get("timing") or {}
                t_e2e = (timing.get("t_e2e_s") or {}).get("mean")
                q = (entry.get("quality") or {})
                em = q.get("answer_em")
                em_val = (em.get("point_pp") if isinstance(em, dict) else em)
                if t_e2e is not None and em_val is not None:
                    xs.append(float(t_e2e))
                    ys.append(float(em_val))
                    labels.append(exp)
            if xs:
                fig, ax = plt.subplots()
                ax.scatter(xs, ys)
                for x, y, lab in zip(xs, ys, labels):
                    ax.annotate(lab, (x, y))
                ax.set_xlabel("t_e2e_s mean")
                ax.set_ylabel("answer_em (point_pp)")
                fig.savefig(frontier_pdf)
                plt.close(fig)
                plotted = True
        except Exception as e:  # noqa: BLE001
            atomic_write_text(frontier_note,
                              "quality_latency_frontier.pdf NOT_RUN: matplotlib unavailable "
                              f"({type(e).__name__}: {e}); no fabricated figure.\n")
    if not plotted:
        reason = ("no real quality/latency records to plot"
                  if not any_data else "matplotlib unavailable or no plottable points")
        if not frontier_note.exists():
            atomic_write_text(frontier_note,
                              f"quality_latency_frontier.pdf NOT_RUN: {reason}; "
                              "no fabricated figure.\n")
        if frontier_pdf.exists():
            frontier_pdf.unlink()

    manifest = {
        "generated_at": datetime.datetime.now().isoformat(),
        "host": socket.gethostname(),
        "code_sha256": _code_sha(),
        "preregistered": {
            "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
            "bootstrap_resamples": DEFAULT_RESAMPLES,
            "family_alpha": FAMILY_ALPHA,
            "n_tests": N_TESTS,
            "one_sided_confidence": 1 - FAMILY_ALPHA / N_TESTS,
            "noninferiority_margin_pp": PREREGISTERED_NONINFERIORITY_MARGIN_PP,
            "margin_note": "非劣界只能表述为在预设 1pp 容差内非劣，不是绝对无损",
        },
        "experiments": list(EXPERIMENTS),
        "input_records_status": {exp: data[exp].get("status", "NOT_RUN") for exp in EXPERIMENTS},
        "reports_status": "OK" if any_data else "NOT_RUN",
        "note": "本研究默认固定 pooled-corpus 搜索；Web 场景需单独验证（05 §11）",
    }
    write_json(out / "reproducibility_manifest.json", manifest)

    summary_md = [
        "# 统一验收报告 summary",
        "",
        f"- 生成时间：{manifest['generated_at']}（host: {manifest['host']}）",
        f"- 整体状态：**{manifest['reports_status']}**（无正式结果的表格留空/NOT_RUN，不填模拟值）",
        f"- 预登记阈值：bootstrap seed={DEFAULT_BOOTSTRAP_SEED} / resamples={DEFAULT_RESAMPLES} / "
        f"family alpha={FAMILY_ALPHA}（{N_TESTS} 项 Bonferroni，单侧 {manifest['preregistered']['one_sided_confidence']:.6f}）/ "
        f"非劣界 {PREREGISTERED_NONINFERIORITY_MARGIN_PP}pp",
        "- 质量优先于时延排名；严格无损门槛为质量差 CI 下界>=0，否则 inconclusive/degraded。",
        "- 本研究默认是固定 pooled-corpus 搜索，Web 场景需要单独验证。",
        "",
        "## 各表状态",
    ]
    for name in REPORT_FILES:
        summary_md.append(f"- {name}: 已写入")
    summary_md.append(f"- quality_latency_frontier.pdf: "
                      f"{'已绘制' if plotted else 'NOT_RUN（见 quality_latency_frontier_NOT_RUN.txt）'}")
    summary_md.append("")
    summary_md.append("## 实验状态")
    for exp in EXPERIMENTS:
        summary_md.append(f"- {exp}: {data[exp].get('status', 'NOT_RUN')}")
    atomic_write_text(out / "summary.md", "\n".join(summary_md) + "\n")

    return {
        "status": manifest["reports_status"],
        "out_dir": str(out),
        "files": list(REPORT_FILES) + (["quality_latency_frontier.pdf"] if plotted
                                       else ["quality_latency_frontier_NOT_RUN.txt"]),
        "manifest": manifest,
        "failures": len(failures),
    }
