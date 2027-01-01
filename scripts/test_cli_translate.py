"""Standalone real-machine test harness for `agy`, `codex`, and `claude` CLI translation.

Read-only with respect to input subtitles and `work-dir/`: never mutates source files.
Usage examples:
  .\\runtime\\python.exe -B -X utf8 scripts\\test_cli_translate.py --cli all --probe-only
  .\\runtime\\python.exe -B -X utf8 scripts\\test_cli_translate.py --cli codex --sample path\\to\\sample.srt --limit 40
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.core.subtitle_processor.local_cli import (
    SUPPORTED_CLI_DRIVERS,
    build_local_cli_url,
    probe_local_cli,
    test_local_cli_connection,
)
from app.core.subtitle_processor.translate import OpenAITranslator


_BUILTIN_SAMPLE_LINES = [
    ("おはよう、今日もよろしくね。", 0, 2200),
    ("うん、さっき駅の前で佐藤さんに会ったよ。", 2400, 5200),
    ("えっ、本当？元気そうだった？", 5400, 7800),
    ("すごく元気だったよ、来週また集まろうって。", 8000, 11000),
    ("それなら私も予定を空けておくね。", 11200, 14000),
]


def _load_sample(sample_path: str | None, limit: int) -> ASRData:
    if sample_path:
        data = ASRData.from_subtitle_file(sample_path, srt_fallback_layout="仅原文")
        segs = [
            ASRDataSeg(text=seg.text, start_time=seg.start_time, end_time=seg.end_time)
            for seg in data.segments[: max(1, limit)]
        ]
        return ASRData(segs)
    return ASRData([ASRDataSeg(text=t, start_time=s, end_time=e) for t, s, e in _BUILTIN_SAMPLE_LINES])


def _run_one(
    driver: str,
    *,
    executable: str,
    model: str,
    effort: str,
    sample: ASRData,
    batch_size: int,
    threads: int,
    timeout: float,
    probe_only: bool,
    enable_l3: bool,
    output_dir: Path | None,
) -> dict[str, Any]:
    url = build_local_cli_url(driver, executable=executable, effort=effort)
    probe = probe_local_cli(url)
    record: dict[str, Any] = {
        "driver": driver,
        "executable": probe.executable or executable,
        "available": probe.available,
        "version": probe.version,
        "probe_detail": probe.detail,
    }
    if not probe.available:
        return record
    if probe_only:
        ok, msg = test_local_cli_connection(url, model=model, timeout=min(60.0, timeout))
        record["connection_ok"] = ok
        record["connection_detail"] = msg
        return record

    started = time.perf_counter()
    translator = OpenAITranslator(
        thread_num=threads,
        batch_num=batch_size,
        target_language="简体中文",
        model=model,
        base_url=url,
        api_key="local-cli",
        use_cache=False,
        timeout=timeout,
        enable_l3_review=enable_l3,
    )
    try:
        translated = translator.translate_subtitle(ASRData([
            ASRDataSeg(text=s.text, start_time=s.start_time, end_time=s.end_time)
            for s in sample.segments
        ]))
        elapsed = round(time.perf_counter() - started, 2)
        metrics = translator.metrics.to_dict()
        non_empty = sum(1 for seg in translated.segments if (seg.translated_text or "").strip())
        record.update({
            "ok": True,
            "elapsed_sec": elapsed,
            "rows": len(translated.segments),
            "translated_rows": non_empty,
            "batch_requests": metrics.get("batch_requests", 0),
            "l3_review_requests": metrics.get("l3_review_requests", 0),
            "bisect_splits": metrics.get("bisect_splits", 0),
            "prompt_tokens": metrics.get("prompt_tokens", 0),
            "completion_tokens": metrics.get("completion_tokens", 0),
            "prompt_cache_status": metrics.get("prompt_cache_status"),
            "reported_prompt_cache_hit_ratio": metrics.get("reported_prompt_cache_hit_ratio"),
            "preview": [
                {"src": seg.text, "zh": seg.translated_text}
                for seg in translated.segments[:3]
            ],
        })
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            out_srt = output_dir / f"cli-test-{driver}.srt"
            out_srt.write_text(translated.to_srt(layout="原文在上"), encoding="utf-8")
            record["output_srt"] = str(out_srt)
    except Exception as exc:
        record.update({"ok": False, "error": str(exc), "elapsed_sec": round(time.perf_counter() - started, 2)})
    finally:
        translator.stop()
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Test local CLI translation with agy, codex, and claude.")
    parser.add_argument("--cli", choices=(*SUPPORTED_CLI_DRIVERS, "all"), default="all")
    parser.add_argument("--agy-path", default="")
    parser.add_argument("--codex-path", default="")
    parser.add_argument("--claude-path", default="")
    parser.add_argument("--agy-model", default="")
    parser.add_argument("--codex-model", default="")
    parser.add_argument("--claude-model", default="")
    parser.add_argument("--effort", default="", choices=("", "low", "medium", "high"))
    parser.add_argument("--sample", default="", help="Optional read-only SRT file path.")
    parser.add_argument("--limit", type=int, default=40, help="Max rows to take from --sample.")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--probe-only", action="store_true", help="Only probe binaries and test minimal JSON echo.")
    parser.add_argument("--no-l3", action="store_true", help="Disable L3 review during smoke timing.")
    parser.add_argument("--output-dir", default="", help="Optional directory to save translated SRT outputs.")
    args = parser.parse_args()

    drivers = list(SUPPORTED_CLI_DRIVERS) if args.cli == "all" else [args.cli]
    paths = {"agy": args.agy_path, "codex": args.codex_path, "claude": args.claude_path}
    models = {"agy": args.agy_model, "codex": args.codex_model, "claude": args.claude_model}
    sample = _load_sample(args.sample or None, args.limit)
    out_dir = Path(args.output_dir) if args.output_dir else None

    results = [
        _run_one(
            driver,
            executable=paths[driver],
            model=models[driver],
            effort=args.effort,
            sample=sample,
            batch_size=args.batch_size,
            threads=args.threads,
            timeout=args.timeout,
            probe_only=args.probe_only,
            enable_l3=not args.no_l3,
            output_dir=out_dir,
        )
        for driver in drivers
    ]
    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0 if any(r.get("ok") or r.get("connection_ok") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
