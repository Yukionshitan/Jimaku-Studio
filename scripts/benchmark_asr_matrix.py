"""Read-only ASR matrix benchmark & release-gate comparator (M4 Whisper 2x2 + M5 Scene + M6 MOSS 0.9B).

Never mutates frozen baselines, `work-dir/`, or `AppData/cache/cache.db`.
Usage examples:
  # Dry-run plan (no GPU required)
  .\\runtime\\python.exe -B -X utf8 scripts\\benchmark_asr_matrix.py --baseline benchmarks\\baseline-START-606-C --dry-run

  # Real GPU 2x2 Whisper comparison (large-v3 / large-v3-turbo x sequential / batched)
  .\\runtime\\python.exe -B -X utf8 scripts\\benchmark_asr_matrix.py ^
      --baseline benchmarks\\baseline-START-606-C ^
      --variants whisper-v3-seq whisper-v3-batched whisper-turbo-seq whisper-turbo-batched ^
      --out-dir <temp_or_scratch_dir>
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import MODEL_PATH
from app.core.bk_asr.audio_scene_analyzer import analyze_audio_scene
from app.core.bk_asr.transcribe import transcribe
from app.core.entities import (
    TranscribeConfig,
    TranscribeModelEnum,
    VadMethodEnum,
)
from scripts.eval_baseline import (
    check_release_gate,
    evaluate_run,
    render_comparison_markdown,
)


@dataclass(frozen=True)
class MatrixVariant:
    variant_id: str
    engine: str
    model: str
    decode_mode: str = "sequential"
    batch_size: int = 8
    compile_mode: str = "eager"
    recover_weak_speech: bool = False


BUILTIN_VARIANTS: dict[str, MatrixVariant] = {
    "whisper-v3-recovery": MatrixVariant("whisper-v3-recovery", "faster_whisper", "large-v3",
                                         "batched", 8, recover_weak_speech=True),
    "whisper-v3-seq": MatrixVariant("whisper-v3-seq", "faster_whisper", "large-v3", "sequential", 1),
    "whisper-v3-batched": MatrixVariant("whisper-v3-batched", "faster_whisper", "large-v3", "batched", 8),
    "whisper-turbo-seq": MatrixVariant("whisper-turbo-seq", "faster_whisper", "large-v3-turbo", "sequential", 1),
    "whisper-turbo-batched": MatrixVariant("whisper-turbo-batched", "faster_whisper", "large-v3-turbo", "batched", 8),
    "moss-eager": MatrixVariant("moss-eager", "moss", "moss-0.9b", compile_mode="eager"),
    "moss-cuda-graph": MatrixVariant("moss-cuda-graph", "moss", "moss-0.9b", compile_mode="cuda_graph"),
}


def build_variant_config(
    variant: MatrixVariant,
    *,
    language: str = "ja",
    model_dir: str = "",
    moss_model_dir: str = "",
    moss_aligner_dir: str = "",
    persistent_worker: bool = False,
) -> TranscribeConfig:
    if variant.engine == "moss":
        return TranscribeConfig(
            transcribe_model=TranscribeModelEnum.MOSS_ASR,
            transcribe_language=language,
            use_asr_cache=False,
            need_word_time_stamp=False,
            moss_model_dir=moss_model_dir,
            moss_compile_mode=variant.compile_mode,
            moss_aligner_dir=moss_aligner_dir,
            moss_persistent_worker=persistent_worker,
        )
    return TranscribeConfig(
        transcribe_model=TranscribeModelEnum.FASTER_WHISPER,
        transcribe_language=language,
        use_asr_cache=False,
        need_word_time_stamp=False,
        faster_whisper_program="faster-whisper-xxl.exe",
        faster_whisper_model=variant.model,
        faster_whisper_model_dir=model_dir or str(MODEL_PATH),
        faster_whisper_device="cuda",
        faster_whisper_vad_filter=True,
        faster_whisper_vad_threshold=0.40,
        faster_whisper_vad_method=VadMethodEnum.SILERO_V4.value,
        faster_whisper_ff_mdx_kim2=False,
        faster_whisper_ff_speechnorm=False,
        faster_whisper_one_word=False,
        faster_whisper_decode_mode=variant.decode_mode,
        faster_whisper_batch_size=variant.batch_size,
        faster_whisper_recover_weak_speech=variant.recover_weak_speech,
        faster_whisper_persistent_worker=persistent_worker,
        hallucination_filter={"enabled": True},
    )


def _resolve_baseline_audio(baseline_dir: Path, explicit_audio: Path | None) -> Path:
    if explicit_audio is not None:
        return explicit_audio.resolve()
    manifest = json.loads((baseline_dir / "baseline.json").read_text(encoding="utf-8"))
    entry = (manifest.get("audio") or {}).get("mono_16k")
    rel = entry.get("file", "") if isinstance(entry, dict) else str(entry or "")
    if not rel:
        raise ValueError("baseline.json 未指定 audio.mono_16k，请通过 --audio 指定 16kHz WAV")
    return (baseline_dir / rel).resolve()


def run_benchmark_matrix(
    baseline_dir: Path,
    variant_ids: Sequence[str],
    *,
    audio_path: Path | None = None,
    out_dir: Path | None = None,
    moss_model_dir: str = "",
    moss_aligner_dir: str = "",
    gate_baseline_id: str = "whisper-v3-seq",
    max_cer_regression: float = 0.005,
    dry_run: bool = False,
) -> dict[str, Any]:
    resolved_audio = _resolve_baseline_audio(baseline_dir, audio_path)
    variants = [BUILTIN_VARIANTS[v] for v in variant_ids]

    if dry_run:
        scene = analyze_audio_scene(resolved_audio)
        return {
            "dry_run": True,
            "baseline": str(baseline_dir),
            "audio": str(resolved_audio),
            "scene_analysis": scene.to_dict(),
            "variants": [v.variant_id for v in variants],
        }

    if gate_baseline_id not in {v.variant_id for v in variants}:
        raise ValueError(f"指定的验收基线不在运行列表中：{gate_baseline_id}")
    work_root = out_dir.resolve() if out_dir is not None else Path(tempfile.mkdtemp(prefix="asr-matrix-"))
    work_root.mkdir(parents=True, exist_ok=True)
    iso_cache = work_root / "_isolated_cache"
    iso_cache.mkdir(parents=True, exist_ok=True)
    iso_audit = iso_cache / "hallucination_audit"
    iso_audit.mkdir(parents=True, exist_ok=True)

    # Isolate SQLite cache & audit outputs inside work_root so AppData/cache/cache.db is never touched.
    import app.core.bk_asr.base as _asr_base
    import app.core.bk_asr.faster_whisper as _asr_fw
    import app.core.bk_asr.gpu_runtime as _asr_gpu

    orig_base_cache = _asr_base.CACHE_PATH
    orig_gpu_cache = _asr_gpu.CACHE_PATH
    orig_audit_dir = _asr_fw.AUDIT_DIRECTORY
    _asr_base.CACHE_PATH = iso_cache
    _asr_gpu.CACHE_PATH = iso_cache
    _asr_fw.AUDIT_DIRECTORY = iso_audit

    reports: list[dict[str, Any]] = []
    timings: dict[str, float] = {}
    try:
        scene = analyze_audio_scene(resolved_audio)
        for variant in variants:
            cfg = build_variant_config(
                variant,
                moss_model_dir=moss_model_dir,
                moss_aligner_dir=moss_aligner_dir,
            )
            run_folder = work_root / variant.variant_id
            run_folder.mkdir(parents=True, exist_ok=True)
            ja_srt = run_folder / f"{variant.variant_id}.ja.srt"
            ev_json = run_folder / f"{variant.variant_id}.evidence.json"

            t0 = time.perf_counter()
            asr_data = transcribe(str(resolved_audio), cfg, prepared_dialogue=True)
            elapsed = round(time.perf_counter() - t0, 3)
            timings[variant.variant_id] = elapsed

            asr_data.to_srt(save_path=str(ja_srt))
            ev_track = getattr(asr_data, "evidence_track", None)
            if ev_track is not None:
                ev_track.save(ev_json)

            report = evaluate_run(
                baseline_dir,
                ja_srt,
                evidence_json=ev_json if ev_json.is_file() else None,
                audio_wav=resolved_audio,
                run_id=variant.variant_id,
                verify_audio_hash=False,
            )
            report["elapsed_seconds"] = elapsed
            (run_folder / "eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            reports.append(report)
    finally:
        _asr_base.CACHE_PATH = orig_base_cache
        _asr_gpu.CACHE_PATH = orig_gpu_cache
        _asr_fw.AUDIT_DIRECTORY = orig_audit_dir

    gate_base = next(r for r in reports if r["run_id"] == gate_baseline_id)
    gates: dict[str, Any] = {}
    if gate_base is not None:
        for r in reports:
            if r["run_id"] == gate_base["run_id"]:
                continue
            gates[r["run_id"]] = check_release_gate(r, gate_base, max_cer_regression=max_cer_regression)

    md = render_comparison_markdown(
        reports,
        title="ASR 多引擎矩阵横评（M4/M5/M6）",
        gate_baseline=gate_base,
        max_cer_regression=max_cer_regression,
    )
    (work_root / "comparison.md").write_text(md, encoding="utf-8")

    summary = {
        "dry_run": False,
        "out_dir": str(work_root),
        "scene_analysis": scene.to_dict(),
        "timings_seconds": timings,
        "gates": gates,
        "comparison_md": str(work_root / "comparison.md"),
    }
    (work_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["whisper-v3-seq", "whisper-v3-batched", "whisper-turbo-seq", "whisper-turbo-batched"],
        choices=list(BUILTIN_VARIANTS.keys()),
    )
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--moss-model-dir", default="")
    parser.add_argument("--moss-aligner-dir", default="")
    parser.add_argument("--gate-baseline", default="whisper-v3-seq")
    parser.add_argument("--max-cer-regression", type=float, default=0.005)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.dry_run and args.gate_baseline not in args.variants:
        parser.error("--gate-baseline 必须包含在 --variants 中")
    result = run_benchmark_matrix(
        args.baseline,
        args.variants,
        audio_path=args.audio,
        out_dir=args.out_dir,
        moss_model_dir=args.moss_model_dir,
        moss_aligner_dir=args.moss_aligner_dir,
        gate_baseline_id=args.gate_baseline,
        max_cer_regression=args.max_cer_regression,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    if len(args.variants) == 1:
        return 0
    return 0 if result["gates"] and all(gate["passed"] for gate in result["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
