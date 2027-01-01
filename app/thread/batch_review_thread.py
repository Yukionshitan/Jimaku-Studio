"""Prepare review evidence for a staged subtitle without opening the Home editor."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import pyqtSignal

from app.application.project_service import ProjectService
from app.components.subtitle_table_model import SubtitleTableModel
from app.core.bk_asr.audio_clips import audio_source_signature, resolve_project_audio, review_transcribe_config
from app.core.bk_asr.row_retranscriber import (
    QWEN_FAST_MODE, apply_multipass_context_ranking, extract_glossary_source_terms,
    multipass_retranscribe_rows, relisten_span_key,
)
from app.core.entities import SubtitleConfig, TranscribeConfig
from app.core.subtitle_processor.review_detection import plan_audio_checks, timing_evidence, validated_audio_checks
from app.core.subtitle_processor.review_policy import PRIORITY_LOW
from app.core.subtitle_processor.semantic_review import scan_subtitles, semantic_readings, serialize_semantic_report
from app.core.subtitle_processor.translation_context import ProjectTranslationContext, review_context_hash
from app.core.subtitle_processor.translation_state import ProjectTranslationState, StateConflictError, project_file_lock
from app.core.subtitle_workspace import SubtitleWorkspace
from app.core.utils.cancellation import check_cancelled
from app.core.utils.logger import setup_logger
from app.thread.cancellable_thread import CancellableThread, cancellable_run

logger = setup_logger("batch_review")


@dataclass
class BatchReviewJob:
    """Only plain project data crosses stage boundaries. No editor objects are shared."""

    source: str
    output: str
    media: Optional[str]
    snapshot: tuple
    config: SubtitleConfig
    transcribe_config: Optional[TranscribeConfig]
    shadow: object = None
    signature: Optional[list] = None
    context_hash: str = ""
    prompt: str = ""
    payload: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    incomplete: bool = False

    def _check_project(self):
        check_cancelled()
        state, path = ProjectTranslationState.load(self.source, self.media)
        if ((path, state.state_revision) != self.snapshot
                or state.reviewed_output_for(Path(self.source)) != Path(self.output).resolve()):
            raise StateConflictError("字幕或工程已改变，请重新打开审校")
        if self.context_hash:
            context, _ = ProjectTranslationContext.load(self.source, self.media)
            if (review_context_hash(context) != self.context_hash
                    or audio_source_signature(self.source, self.media) != self.signature):
                raise StateConflictError("工程语境或音频已改变，请重新体检")
        return state

    def verify(self, progress):
        self._check_project()
        self.signature = audio_source_signature(self.source, self.media)
        progress(0, "正在核查原声证据")
        try:
            self.shadow = ProjectService.compute_shadow_verifier(self.source, self.media).report
            if self.shadow and self.shadow.telemetry.get("secondary_pending"):
                self.notes.append("部分原声证据待复核")
                self.incomplete = True
        except Exception:
            check_cancelled()
            logger.exception("批量原声核查失败，继续语义体检")
            self.notes.append("原声核查未完成")
            self.incomplete = True

    def scan(self, progress):
        progress(0, "正在准备语义体检")
        ws = SubtitleWorkspace(model=SubtitleTableModel({}))
        service = ws.project_service
        service.load_subtitle_project(self.source, video_path=self.media, work_output_path=self.output)
        if ws.has_unsaved_changes or ws.state_snapshot != self.snapshot or ws.audition_media_path != self.media:
            raise StateConflictError("字幕草稿或媒体关联已改变，请打开审校")
        ws.set_shadow_report(self.shadow)
        self.context_hash = review_context_hash(ws.active_project_context)
        state = self._check_project()
        rows = list(ws.model._data.values())
        cache = service.load_relisten_cache(media_path=self.media) if self.signature else {}
        stretched, boundary = timing_evidence(rows, getattr(self.shadow, "evidence", ()))
        report = scan_subtitles(
            rows, language=ws.effective_target_language() or "简体中文",
            context=ws.active_project_context, readings=semantic_readings(rows, cache),
            config=self.config, previous=ws.semantic_report, cache_scope=self.source,
            stretched_words=stretched, boundary_words=boundary, progress=progress,
        )
        # Commit only the report before waiting for the GPU. Never save the
        # working table, freeze rows, clear drafts or overwrite review decisions.
        path = self.snapshot[0]
        with state.saving(path):
            self._check_project()
            service.check_loaded_subtitle_inputs(self.source)
            service._check_reviewed_output_inputs(self.output)
            state.semantic_review = serialize_semantic_report(report)
        self.snapshot = (path, state.state_revision)
        ws.semantic_report = report
        items = ws.review_service.build_queue(scope="all")
        visible = [it for it in items if it.source == "semantic" and not it.is_dismissed]
        weak = sum(it.priority == PRIORITY_LOW for it in visible)
        self.notes.append(f"语义覆盖 {report.scanned}/{report.total} 行，疑点 {len(visible) - weak} 行")
        if weak:
            self.notes.append(f"疑点归属未确认 {weak} 行（弱提示）")
        if report.scanned < report.total:
            self.incomplete = True
            self.notes.append("回复格式无效，仍有行待补扫" if "回复格式无效" in report.warning else "语义体检待补扫")
        elif report.warning:
            self.notes.append("体检报告已保存，部分断点未写入")
        planned = plan_audio_checks(items, ws.model._data, ws.pending_audio_review, ws.agent_advisories)
        if not planned:
            self.notes.append("无需自动重听")
            return
        if not self.signature:
            self.incomplete = True
            self.notes.append("未关联原声，已跳过快听")
            return
        self.prompt = ws.custom_prompt_text
        self.payload = [
            target for target in planned
            if f"{QWEN_FAST_MODE}|{relisten_span_key(*target[2:])}" not in cache
        ]
        if len(planned) > len(self.payload):
            self.notes.append(f"复用千问 {len(planned) - len(self.payload)} 段")

    def listen(self, progress):
        self._check_project()
        audio = resolve_project_audio(self.source, self.media)
        if not audio or audio.signature() != self.signature:
            raise StateConflictError("原声已改变，请重新快听")
        progress(0, f"千问快听 {len(self.payload)} 段")
        results = multipass_retranscribe_rows(
            audio.path, self.payload, review_transcribe_config(audio, self.transcribe_config), progress=progress,
            include_merged=False, include_wide=False, qwen_only=True,
        )
        check_cancelled()
        ws = SubtitleWorkspace()
        ws.subtitle_path = self.source
        ws.set_shadow_report(self.shadow)
        service = ws.project_service
        terms = extract_glossary_source_terms(self.prompt)
        ranked = [apply_multipass_context_ranking(mp, protected_terms=terms) for mp in results]
        valid, _ = validated_audio_checks(self.payload, ranked, service.relisten_verification_spans(self.media))
        with project_file_lock(self.snapshot[0]):
            self._check_project()
            saved = service.save_relisten_results(
                valid, mode=QWEN_FAST_MODE, media_path=self.media, audio_signature=self.signature,
            )
        self.notes.append(f"千问新听 {saved}/{len(self.payload)} 段")
        if saved < len(self.payload):
            self.incomplete = True


class BatchReviewThread(CancellableThread):
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    @cancellable_run
    def run(self):
        self.operation(self.progress.emit)
        check_cancelled()
        self.finished.emit(self.operation)
