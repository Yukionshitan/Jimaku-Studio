"""Read-only pipeline performance & translation telemetry reporter from app logs.

Never mutates log files, `AppData/`, or `work-dir/`.
Usage:
  .\\runtime\\python.exe -B -X utf8 scripts\\report_pipeline_perf.py --log AppData\\logs\\app.log
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List

_OLD_RELISTEN_RE = re.compile(r"重听统计\b.*?\bqwen_inputs=([1-9]\d*)\s+qwen=(\d+(?:\.\d+)?)s\b")
_DIALOGUE_CHILDREN = {"dialogue_convert_stereo", "dialogue_separation_worker", "dialogue_convert_validate_publish"}
_STAGE_RE = re.compile(r"阶段耗时\s+(\{.*\})\s*$")
_TRANSLATE_METRICS_RE = re.compile(r"翻译请求指标\s+(\{.*\})\s*$")


def parse_perf_log_text(text: str) -> Dict[str, Any]:
    """Parse structured `阶段耗时` and `翻译请求指标` lines without modifying source logs."""
    stage_totals: Dict[str, float] = defaultdict(float)
    stage_counts: Dict[str, int] = defaultdict(int)
    stage_failures: Dict[str, int] = defaultdict(int)
    stage_events: List[Dict[str, Any]] = []
    translate_runs: List[Dict[str, Any]] = []

    pending_dialogue = {}
    for line in (text or "").splitlines():
        if "重听统计" in line and "stage_recorded=1" not in line:
            match = _OLD_RELISTEN_RE.search(line)
            if match:
                stage_events.append({"stage": "qwen_relisten", "seconds": float(match.group(2))})
            continue
        m_stage = _STAGE_RE.search(line)
        if m_stage:
            try:
                rec = json.loads(m_stage.group(1))
            except ValueError:
                continue
            if isinstance(rec, dict) and "stage" in rec:
                stage = str(rec["stage"])
                # Old logs put the children before the parent, with no explicit nesting.
                if "parent_stage" not in rec:
                    if stage in _DIALOGUE_CHILDREN:
                        if stage in pending_dialogue or stage == "dialogue_convert_stereo":
                            pending_dialogue.clear()
                        pending_dialogue[stage] = rec
                    elif stage == "audio_extraction":
                        for child in pending_dialogue.values():
                            child["parent_stage"] = stage
                        pending_dialogue.clear()
                    elif stage == "transcription":
                        pending_dialogue.clear()
                stage_events.append(rec)
            continue

        m_tr = _TRANSLATE_METRICS_RE.search(line)
        if m_tr:
            try:
                rec = json.loads(m_tr.group(1))
            except ValueError:
                continue
            if isinstance(rec, dict):
                translate_runs.append(rec)

    root_seconds = defaultdict(float)
    for event in stage_events:
        stage = str(event["stage"])
        try:
            secs = float(event.get("seconds", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        stage_totals[stage] += secs
        stage_counts[stage] += 1
        if not event.get("success", True):
            stage_failures[stage] += 1
        if not event.get("parent_stage"):
            root_seconds[stage] += secs
    total_stage_sec = sum(root_seconds.values())
    stages_summary: Dict[str, Dict[str, Any]] = {}
    for stage, secs in sorted(stage_totals.items(), key=lambda kv: kv[1], reverse=True):
        cnt = stage_counts[stage]
        stages_summary[stage] = {
            "count": cnt,
            "failures": stage_failures[stage],
            "total_seconds": round(secs, 3),
            "avg_seconds": round(secs / cnt, 3) if cnt else 0.0,
            "top_level_seconds": round(root_seconds[stage], 3),
            "share": round(root_seconds[stage] / total_stage_sec, 4) if total_stage_sec > 0 else 0.0,
        }

    tr_summary: Dict[str, Any] = {
        "runs": len(translate_runs),
        "total_elapsed_seconds": round(sum(float(r.get("elapsed_seconds", 0.0) or 0.0) for r in translate_runs), 3),
        "total_requests": sum(int(r.get("total_requests", 0) or 0) for r in translate_runs),
        "batch_requests": sum(int(r.get("batch_requests", 0) or 0) for r in translate_runs),
        "l3_review_requests": sum(int(r.get("l3_review_requests", 0) or 0) for r in translate_runs),
        "bisect_splits": sum(int(r.get("bisect_splits", 0) or 0) for r in translate_runs),
        "rate_limit_retries": sum(int(r.get("rate_limit_retries", 0) or 0) for r in translate_runs),
        "transient_retries": sum(int(r.get("transient_retries", 0) or 0) for r in translate_runs),
        "request_timeouts": sum(int(r.get("request_timeouts", 0) or 0) for r in translate_runs),
        "prompt_tokens": sum(int(r.get("prompt_tokens", 0) or 0) for r in translate_runs),
        "cached_prompt_tokens": sum(int(r.get("cached_prompt_tokens", 0) or 0) for r in translate_runs),
        "completion_tokens": sum(int(r.get("completion_tokens", 0) or 0) for r in translate_runs),
        "prompt_cache_reported_requests": sum(int(r.get("prompt_cache_reported_requests", 0) or 0) for r in translate_runs),
        "prompt_cache_unreported_requests": sum(int(r.get("prompt_cache_unreported_requests", 0) or 0) for r in translate_runs),
        "prompt_cache_hit_requests": sum(int(r.get("prompt_cache_hit_requests", 0) or 0) for r in translate_runs),
        "prompt_cache_miss_requests": sum(int(r.get("prompt_cache_miss_requests", 0) or 0) for r in translate_runs),
        "prompt_cache_legacy_runs": sum(
            1
            for r in translate_runs
            if "prompt_cache_reported_requests" not in r and "prompt_cache_unreported_requests" not in r
        ),
    }
    reported_reqs = tr_summary["prompt_cache_reported_requests"]
    unreported_reqs = tr_summary["prompt_cache_unreported_requests"]
    if reported_reqs > 0:
        tr_summary["prompt_cache_status"] = "reported"
    elif unreported_reqs > 0:
        tr_summary["prompt_cache_status"] = "unreported"
    elif tr_summary["prompt_cache_legacy_runs"] > 0:
        tr_summary["prompt_cache_status"] = "legacy_untracked"
    else:
        tr_summary["prompt_cache_status"] = "unreported"

    return {
        "schema_version": "pipeline-perf-v2",
        "total_stage_seconds": round(total_stage_sec, 3),
        "stage_event_count": len(stage_events),
        "stages": stages_summary,
        "translation": tr_summary,
    }


def render_perf_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# 流水线阶段耗时与翻译指标报告",
        "",
        f"共解析 **{report['stage_event_count']}** 条阶段耗时记录，顶层阶段累计 **{report['total_stage_seconds']:.2f} 秒**。",
        "",
        "子阶段耗时供定位瓶颈，只有顶层阶段计入总和及占比。并发任务的累计耗时与实际等待时间可能不同。",
        "",
        "## 各阶段耗时分布",
        "",
        "| 阶段 | 次数 | 失败 | 累计耗时 (s) | 平均耗时 (s) | 占比 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage, info in report["stages"].items():
        lines.append(
            f"| `{stage}` | {info['count']} | {info['failures']} | "
            f"{info['total_seconds']:.2f} | {info['avg_seconds']:.2f} | {info['share'] * 100:.1f}% |"
        )
    tr = report["translation"]
    lines.extend([
        "",
        "## 翻译请求汇总",
        "",
        f"- 翻译轮次：{tr['runs']}，累计耗时：{tr['total_elapsed_seconds']:.2f} s",
        f"- 总请求：{tr['total_requests']}（批请求 {tr['batch_requests']}，L3 复核 {tr['l3_review_requests']}，二分拆批 {tr['bisect_splits']}）",
        f"- 重试与超时：429 重试 {tr['rate_limit_retries']}，瞬时/5xx 重试 {tr['transient_retries']}，超时 {tr['request_timeouts']}",
        f"- Token：输入 {tr['prompt_tokens']} / 输出 {tr['completion_tokens']} / 缓存命中 {tr['cached_prompt_tokens']}",
        (
            f"- 服务端缓存统计状态：`{tr['prompt_cache_status']}`"
            + (
                f"（旧版日志共 {tr['prompt_cache_legacy_runs']} 轮，未区分服务端是否上报缓存字段）"
                if tr["prompt_cache_status"] == "legacy_untracked"
                else f"（已上报 {tr['prompt_cache_reported_requests']} 次：命中 {tr['prompt_cache_hit_requests']} / 未命中 {tr['prompt_cache_miss_requests']}；未上报 {tr['prompt_cache_unreported_requests']} 次）"
            )
        ),
    ])
    return "\n".join(lines) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("AppData/logs/app.log"))
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)

    if not args.log.is_file():
        print(f"日志文件不存在: {args.log}", file=sys.stderr)
        return 2
    report = parse_perf_log_text(args.log.read_text(encoding="utf-8", errors="replace"))
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n" if args.as_json else render_perf_markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
