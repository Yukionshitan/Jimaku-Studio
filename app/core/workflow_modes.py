"""Unified 3-tier product workflow modes (Fast / Smart Balanced / Precision Priority).

Applies coordinated ASR + vocal separation + local-CLI batching settings in one click
while strictly preserving:
- Existing Gemini / HTTP API translation settings (never mutates HTTP `batch_size` / `thread_num`)
- L3 high-risk review & pre-export hallucination confirmation gates
- Full manual override capability in advanced settings
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from app.common.config import cfg
from app.core.bk_asr.moss_asr import resolve_moss_model_dir
from app.core.entities import (
    FasterWhisperModelEnum, VadMethodEnum,
    LOCAL_CLI_LLM_SERVICES,
    TranscribeModelEnum,
    VOCAL_SEPARATION_AUTO,
    VOCAL_SEPARATION_FULL,
    VOCAL_SEPARATION_RAW,
    WHISPER_DECODE_BATCHED,
    WHISPER_DECODE_SEQUENTIAL,
)

WORKFLOW_MODE_FAST = "极速模式"
WORKFLOW_MODE_BALANCED = "智能均衡"
WORKFLOW_MODE_PRECISION = "精度优先"
WORKFLOW_MODE_CUSTOM = "自定义"

WORKFLOW_MODE_ORDER = (
    WORKFLOW_MODE_FAST,
    WORKFLOW_MODE_BALANCED,
    WORKFLOW_MODE_PRECISION,
)


@dataclass(frozen=True)
class WorkflowModeSpec:
    mode_id: str
    badge: str
    summary: str
    asr_model: FasterWhisperModelEnum
    prefer_moss_when_installed: bool
    decode_mode: str
    batch_size: int
    persistent_worker: bool
    vocal_separation_mode: str
    legacy_ff_mdx_kim2: bool
    cli_batch_size: int
    keep_l3_review: bool = True
    keep_hallucination_gate: bool = True


WORKFLOW_MODES: Dict[str, WorkflowModeSpec] = {
    WORKFLOW_MODE_FAST: WorkflowModeSpec(
        mode_id=WORKFLOW_MODE_FAST,
        badge="极速模式",
        summary="普通对白快速出稿（MOSS 0.9B 就绪时优先，否则 large-v3 批量 + 关闭全片分离）",
        asr_model=FasterWhisperModelEnum.LARGE_V3,
        prefer_moss_when_installed=True,
        decode_mode=WHISPER_DECODE_BATCHED,
        batch_size=8,
        persistent_worker=True,
        vocal_separation_mode=VOCAL_SEPARATION_RAW,
        legacy_ff_mdx_kim2=False,
        cli_batch_size=64,
    ),
    WORKFLOW_MODE_BALANCED: WorkflowModeSpec(
        mode_id=WORKFLOW_MODE_BALANCED,
        badge="智能均衡（推荐）",
        summary="默认推荐：large-v3 批量解码 + 声学场景自动分流人声分离 + 完整质量门禁",
        asr_model=FasterWhisperModelEnum.LARGE_V3,
        prefer_moss_when_installed=False,
        decode_mode=WHISPER_DECODE_BATCHED,
        batch_size=8,
        persistent_worker=True,
        vocal_separation_mode=VOCAL_SEPARATION_AUTO,
        legacy_ff_mdx_kim2=False,
        cli_batch_size=40,
    ),
    WORKFLOW_MODE_PRECISION: WorkflowModeSpec(
        mode_id=WORKFLOW_MODE_PRECISION,
        badge="精度优先",
        summary="耳语、强背景音乐与高质量收藏：large-v3 顺序解码 + 全片 BS-RoFormer + 精细复核",
        asr_model=FasterWhisperModelEnum.LARGE_V3,
        prefer_moss_when_installed=False,
        decode_mode=WHISPER_DECODE_SEQUENTIAL,
        batch_size=1,
        persistent_worker=True,
        vocal_separation_mode=VOCAL_SEPARATION_FULL,
        legacy_ff_mdx_kim2=True,
        cli_batch_size=24,
    ),
}


def apply_workflow_mode(
    mode_id: str,
    config_obj=None,
    *,
    save: bool = True,
) -> WorkflowModeSpec:
    """Apply one of the 3 curated workflow modes without modifying Gemini/HTTP API translation settings."""
    if mode_id not in WORKFLOW_MODES:
        raise ValueError(f"不支持的处理模式: {mode_id}")
    spec = WORKFLOW_MODES[mode_id]
    target_cfg = config_obj or cfg

    use_moss = bool(
        spec.prefer_moss_when_installed
        and resolve_moss_model_dir(str(target_cfg.moss_model_dir.value or "")) is not None
    )
    target_cfg.set(target_cfg.moss_auto_fallback, use_moss, save=False)
    target_cfg.set(target_cfg.faster_whisper_model, spec.asr_model, save=False)
    if use_moss:
        target_cfg.set(target_cfg.transcribe_model, TranscribeModelEnum.MOSS_ASR, save=False)
    else:
        target_cfg.set(target_cfg.transcribe_model, TranscribeModelEnum.FASTER_WHISPER, save=False)

    target_cfg.set(target_cfg.faster_whisper_device, "cuda", save=False)
    target_cfg.set(target_cfg.faster_whisper_vad_filter, True, save=False)
    target_cfg.set(target_cfg.faster_whisper_vad_method, VadMethodEnum.SILERO_V4, save=False)
    target_cfg.set(target_cfg.faster_whisper_ff_speechnorm, False, save=False)
    target_cfg.set(target_cfg.faster_whisper_preserve_source_audio, True, save=False)
    target_cfg.set(target_cfg.faster_whisper_decode_mode, spec.decode_mode, save=False)
    target_cfg.set(target_cfg.faster_whisper_batch_size, spec.batch_size, save=False)
    target_cfg.set(target_cfg.faster_whisper_persistent_worker, spec.persistent_worker, save=False)
    target_cfg.set(target_cfg.vocal_separation_mode, spec.vocal_separation_mode, save=False)
    target_cfg.set(target_cfg.faster_whisper_ff_mdx_kim2, spec.legacy_ff_mdx_kim2, save=False)
    target_cfg.set(target_cfg.faster_whisper_preset, "自定义", save=False)

    # Only adjust CLI-only batch size when a local CLI translation service is active;
    # NEVER touch Gemini / HTTP API `batch_size` or `thread_num`.
    if target_cfg.llm_service.value in LOCAL_CLI_LLM_SERVICES:
        target_cfg.set(target_cfg.cli_batch_size, spec.cli_batch_size, save=False)

    if save:
        target_cfg.save()

    return spec


def detect_active_workflow_mode(config_obj=None) -> str:
    """Infer which of the 3 curated workflow modes matches current settings, or `自定义`."""
    target_cfg = config_obj or cfg
    engine = target_cfg.transcribe_model.value
    sep = str(target_cfg.vocal_separation_mode.value or "").strip().lower()
    decode = str(target_cfg.faster_whisper_decode_mode.value or WHISPER_DECODE_SEQUENTIAL).strip().lower()

    if engine == TranscribeModelEnum.MOSS_ASR:
        if bool(target_cfg.moss_auto_fallback.value) and sep in ("", VOCAL_SEPARATION_RAW):
            return WORKFLOW_MODE_FAST
        return WORKFLOW_MODE_CUSTOM
    if engine != TranscribeModelEnum.FASTER_WHISPER:
        return WORKFLOW_MODE_CUSTOM

    if (target_cfg.faster_whisper_device.value != "cuda"
            or not target_cfg.faster_whisper_vad_filter.value
            or target_cfg.faster_whisper_vad_method.value != VadMethodEnum.SILERO_V4
            or target_cfg.faster_whisper_ff_speechnorm.value
            or not target_cfg.faster_whisper_preserve_source_audio.value
            or not target_cfg.faster_whisper_persistent_worker.value
            or (decode == WHISPER_DECODE_BATCHED and target_cfg.faster_whisper_batch_size.value != 8)):
        return WORKFLOW_MODE_CUSTOM
    model = target_cfg.faster_whisper_model.value
    if model == FasterWhisperModelEnum.LARGE_V3:
        if decode == WHISPER_DECODE_BATCHED and sep == VOCAL_SEPARATION_AUTO:
            return WORKFLOW_MODE_BALANCED
        if decode == WHISPER_DECODE_BATCHED and sep == VOCAL_SEPARATION_RAW:
            return WORKFLOW_MODE_FAST
        if decode == WHISPER_DECODE_SEQUENTIAL and (
            sep == VOCAL_SEPARATION_FULL or (not sep and bool(target_cfg.faster_whisper_ff_mdx_kim2.value))
        ):
            return WORKFLOW_MODE_PRECISION
    return WORKFLOW_MODE_CUSTOM
