# -*- coding: utf-8 -*-
"""Multi-pass relisten, auto-split, Chinese comparison, gap scan, and Shadow diagnostics for SubtitleReviewInterface."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from typing import List, Optional, TYPE_CHECKING, Tuple

from PyQt5.QtCore import QModelIndex, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon as FIF,
    InfoBarPosition,
    PushButton,
    TransparentPushButton,
    setFont,
)

from app.common.config import cfg
from app.components.gap_review_dialog import GapReviewThread
from app.components.page_style import COMPACT_CONTROL_HEIGHT
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_verifier import deduplicate_against_gap_review
from app.core.bk_asr.gap_review import replace_gap_scan_records
from app.core.bk_asr.row_retranscriber import (
    MultiPassRowResult,
    QWEN_FAST_MODE,
    RELISTEN_DISPLAY_MODES,
    RowRetranscribeResult,
    relisten_span_key,
    with_verification_spans,
)
from app.core.subtitle_processor.review_assistant import (
    CATEGORY_ALIGNMENT,
    CATEGORY_RECOGNITION,
    CATEGORY_TRANSLATION,
    PRIORITY_HIGH,
    PRIORITY_MEDIUM,
    PRIORITY_ORDER,
    ReviewQueueItem,
    comparison_context,
    is_chinese_target_language,
)
from app.core.subtitle_processor.review_detection import audio_observation
from app.core.task_factory import TaskFactory
from app.thread.review_threads import (
    AutoSplitCueThread,
    CompareCandidatesThread,
    MultiPassRetranscribeThread,
)


_CURRENT_AUDIO = object()

if TYPE_CHECKING:
    from app.view.subtitle_review_actions import SubtitleRowActions
    from app.view.subtitle_review_interface import SubtitleReviewInterface


class RelistenController(QObject):
    """Relisten panel/cache, Chinese comparison, gap scan, Shadow verifier, and auto-split methods."""

    row_focus_requested = pyqtSignal(QModelIndex)

    def __init__(
        self, view: SubtitleReviewInterface, *,
        row_actions: SubtitleRowActions,
    ):
        super().__init__(view)
        self.view = view
        self.row_actions = row_actions
        self.workspace = view.workspace
        self.model = view.model
        self.review_service = view.review_service
        self.project_service = view.project_service
        self.edit_service = view.edit_service
        self.auto_gap_cache = {}
        self.compare_cache: dict[str, tuple[tuple, str]] = {}
        self.persisted_compare_cache: dict[str, str] = {}
        self.compare_request: Optional[tuple[str, tuple, str, str]] = None
        self.compare_worker: Optional[CompareCandidatesThread] = None
        self.multipass_cache: dict[int, tuple[tuple, MultiPassRowResult]] = {}
        self.persisted_relisten_cache: dict[str, MultiPassRowResult | RowRetranscribeResult] = {}
        self.multipass_target: Optional[tuple[int, tuple]] = None
        self.multipass_audio_signature = None
        self.notify_shadow = False
        self.split_write_guards = None
        self.split_target_item_id: str = ""
        self.persisted_relisten_audio = None
        self._persisted_revision = None
        self.split_audio_signature = None

    def reset_for_project(self) -> None:
        self.notify_shadow = False
        self.stop_comparison()
        self.compare_cache.clear()
        self.persisted_compare_cache = {}
        self.multipass_cache.clear()
        self.persisted_relisten_cache = {}
        self.persisted_relisten_audio = None
        self._persisted_revision = None
        self.auto_gap_cache.clear()
        self.multipass_target = None
        self.multipass_audio_signature = None
        self.split_write_guards = None
        self.split_target_item_id = ""
        self.split_audio_signature = None

    def persisted_for_audio(self, signature):
        return self.persisted_relisten_cache if signature == self.persisted_relisten_audio else {}

    def ensure_audio_loaded(self, signature):
        if (signature != self.persisted_relisten_audio or
                (self.workspace.subtitle_path and self._persisted_revision != self.project_service.relisten_cache_revision())):
            self.reload_persisted_relisten_cache(refresh_inspector=False)

    def gap_reading(self, start, end, signature):
        key = f"{QWEN_FAST_MODE}|{relisten_span_key(start, end, '')}"
        cached = self.auto_gap_cache.get(key)
        if cached and cached[0] == signature:
            if not self.workspace.subtitle_path:
                # Untitled projects have no disk revision to reload. Validate
                # the session reading directly instead of clearing it on access.
                from app.core.bk_asr.relisten_cache import expected_acoustic_backend
                from app.core.bk_asr.row_retranscriber import acoustic_cache_compatible
                if not acoustic_cache_compatible(cached[1], expected_acoustic_backend()):
                    return None
            return cached[1]
        return self.persisted_for_audio(signature).get(key)

    def cache_detection_results(self, valid, signature):
        for mp in valid:
            if mp.row_index < 0:
                key = f"{QWEN_FAST_MODE}|{relisten_span_key(mp.start_ms, mp.end_ms, '')}"
                self.auto_gap_cache[key] = (signature, mp)
            else:
                self.multipass_cache[mp.row_index] = (self.multipass_key(mp.row_index, signature), mp)

    def clear_multipass_panel(self) -> None:
        while self.view.multipass_layout.count():
            child = self.view.multipass_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def multipass_key(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple]:
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return None
        if audio_signature is _CURRENT_AUDIO:
            audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        context = tuple(
            (seg.get("original_subtitle"), seg.get("translated_subtitle"))
            for i in range(max(0, row_index - 2), min(self.model.rowCount(), row_index + 3))
            if (seg := self.model._data.get(str(i + 1))) is not None
        )
        return (
            self.workspace.project_generation, self.workspace.audition_media_path,
            row.get("segment_id"), row["start_time"], row["end_time"], context,
            self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
            audio_signature,
        )

    def reload_persisted_relisten_cache(self, *_args, refresh_inspector: bool = True) -> None:
        revision = self.project_service.relisten_cache_revision()
        signature = self.project_service.relisten_audio_signature()
        if revision != self._persisted_revision or self.persisted_relisten_audio != signature:
            self.auto_gap_cache.clear()
            self.multipass_cache.clear()
        self._persisted_revision = revision
        self.persisted_relisten_audio = signature
        self.persisted_relisten_cache = self.project_service.load_relisten_cache()
        self.persisted_compare_cache = self.project_service.load_compare_cache()
        if self.persisted_relisten_cache:
            for row_idx in list(self.multipass_cache.keys()):
                row = self.model._data.get(str(row_idx + 1))
                if row is None or self.multipass_cache[row_idx][0] != self.multipass_key(row_idx, self.persisted_relisten_audio):
                    self.multipass_cache.pop(row_idx, None)
                    continue
                span_key = relisten_span_key(
                    int(row["start_time"]),
                    int(row["end_time"]),
                    str(row.get("original_subtitle") or ""),
                    is_merged=False,
                )
                if any(
                    f"{mode}|{span_key}" in self.persisted_relisten_cache
                    for mode in RELISTEN_DISPLAY_MODES
                ):
                    self.multipass_cache.pop(row_idx, None)
        if refresh_inspector and self.view._selected_item is not None and len(self.view._selected_queue_items()) <= 1:
            self.view._update_inspector(self.view._selected_item, keep_gap_text=True)

    def resolve_multipass_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple[tuple, MultiPassRowResult]]:
        if audio_signature is _CURRENT_AUDIO:
            audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
            self.ensure_audio_loaded(audio_signature)
        current_key = self.multipass_key(row_index, audio_signature)
        if current_key is None:
            return None
        cached = self.multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key:
            return cached
        if not self.persisted_relisten_cache or self.persisted_relisten_audio != current_key[-1]:
            return None
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return None
        span_key = relisten_span_key(
            int(row["start_time"]),
            int(row["end_time"]),
            str(row.get("original_subtitle") or ""),
            is_merged=False,
        )
        hit = None
        for mode in RELISTEN_DISPLAY_MODES:
            entry = self.persisted_relisten_cache.get(f"{mode}|{span_key}")
            if entry is not None:
                hit = entry
                break
        if hit is None:
            return None
        # ProjectService already restored and ranked the cached readings.
        # Rebind only the row coordinates; preserve single-pass agreement notes.
        mp = hit if isinstance(hit, MultiPassRowResult) else hit.to_multipass_result()
        rebound = replace(mp, row_index=row_index, row_key=str(row_index + 1), source_rows=(row_index,))
        self.multipass_cache[row_index] = (current_key, rebound)
        return (current_key, rebound)

    def render_multipass_panel(self, item: Optional[ReviewQueueItem], row_seg: Optional[dict]) -> None:
        self.clear_multipass_panel()
        if item is None or row_seg is None:
            self.view.multipass_panel.hide()
            return
        cached = self.resolve_multipass_for_row(item.row_index)
        if cached is None:
            self.view.multipass_panel.hide()
            return
        cache_key, mp = cached

        header_bar = QWidget(self.view.multipass_panel)
        header_row = QHBoxLayout(header_bar)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        header = CaptionLabel(f"重听候选：{mp.status_note}", header_bar)
        header.setObjectName("ReviewMultiPassHeader")
        header.setWordWrap(True)
        header_row.addWidget(header, 1)
        if not mp.whisper_text:
            deep_btn = TransparentPushButton(FIF.HEADPHONE, self.view.tr("加跑 Whisper 扩窗"), header_bar)
            deep_btn.setFixedHeight(24)
            setFont(deep_btn, 11)
            deep_btn.setToolTip(self.view.tr("当前为千问单模快听结果；如怀疑千问抽风或边界截断，可点此对本行补跑 Whisper 扩窗±1s"))
            deep_btn.clicked.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=True))
            header_row.addWidget(deep_btn)
        self.view.multipass_layout.addWidget(header_bar)

        for cand in mp.candidates[:5]:
            card = QFrame(self.view.multipass_panel)
            card.setObjectName("ReviewMultiPassCard")
            card.setAttribute(Qt.WA_StyledBackground, True)
            c_layout = QVBoxLayout(card)
            c_layout.setContentsMargins(8, 6, 8, 6)
            c_layout.setSpacing(4)

            if cand.chinese_gloss:
                fit_part = f"（{cand.fit_note}）" if cand.fit_note else ""
                main_text = (
                    f"【与当前旧文相同】中文：{cand.chinese_gloss}{fit_part}"
                    if cand.matches_rejected
                    else f"中文：{cand.chinese_gloss}{fit_part}"
                )
            else:
                main_text = (
                    f"【与当前旧文相同】{cand.text}"
                    if cand.matches_rejected
                    else f"新候选：{cand.text}"
                )

            gloss_lbl = BodyLabel(main_text, card)
            gloss_lbl.setObjectName("ReviewMultiPassMuted" if cand.matches_rejected else "ReviewMultiPassGloss")
            gloss_lbl.setWordWrap(True)
            gloss_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            c_layout.addWidget(gloss_lbl)

            src_lbl = CaptionLabel(f"来源：{cand.source_label}  ｜  原文：{cand.text}", card)
            src_lbl.setObjectName("ReviewMultiPassMuted")
            src_lbl.setWordWrap(True)
            src_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            c_layout.addWidget(src_lbl)

            if not cand.matches_rejected:
                btn_row = QHBoxLayout()
                btn_row.setContentsMargins(0, 2, 0, 0)
                btn_row.setSpacing(6)
                can_reuse_gloss = bool(cand.reusable_gloss) and is_chinese_target_language(
                    self.workspace.effective_target_language() or "简体中文"
                )
                if can_reuse_gloss:
                    adopt_with_gloss = PushButton(FIF.ACCEPT, self.view.tr("采用原文+译文"), card)
                    adopt_with_gloss.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_with_gloss, 11)
                    adopt_with_gloss.setToolTip(
                        self.view.tr("直接写入新原文和上方中文参考译文，无需再次调用翻译 API")
                    )
                    adopt_with_gloss.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, g=cand.chinese_gloss, key=cache_key: self.adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False, translated_text=g
                        )
                    )
                    adopt_retrans = TransparentPushButton(FIF.SYNC, self.view.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self.adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.EDIT, self.view.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self.adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_with_gloss)
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                else:
                    adopt_retrans = PushButton(FIF.SYNC, self.view.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self.adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.ACCEPT, self.view.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self.adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                btn_row.addStretch(1)
                c_layout.addLayout(btn_row)

            self.view.multipass_layout.addWidget(card)

        self.view.multipass_panel.show()

    # ------------------------------------------------------------------ Chinese comparison

    def comparison_state(self, item: ReviewQueueItem, context) -> tuple[bool, str]:
        key = self.comparison_key(item, context)
        cached = self.compare_cache.get(item.item_id)
        text = cached[1] if cached and cached[0] == key else ""
        if not text:
            text = self.persisted_compare_cache.get(self.persisted_compare_key(key), "")
            if text:
                self.compare_cache[item.item_id] = (key, text)
        active = self.compare_request is not None and self.compare_request[:2] == (item.item_id, key)
        return active, text

    def comparison_key(self, item: ReviewQueueItem, context) -> tuple:
        return (
            self.workspace.project_generation, item.start_ms, item.end_ms,
            item.official_text, context["current_translation"], item.candidate_a_label, item.candidate_a_text,
            item.candidate_b_label, item.candidate_b_text, tuple(context["before"]), tuple(context["after"]),
            self.workspace.custom_prompt_text,
        )

    @staticmethod
    def persisted_compare_key(comparison_key: tuple) -> str:
        # Exclude volatile project_generation (index 0) so cache survives app restarts on the same content.
        raw = json.dumps(comparison_key[1:], ensure_ascii=False, default=str)
        return "compare|" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def compare_selected_item_in_chinese(self) -> None:
        item = self.view._selected_item
        if item is None or self.view.is_processing or self.compare_worker is not None:
            return

        label_a = item.candidate_a_label or ("当前原文" if item.official_text else "候选原文")
        text_a = item.candidate_a_text if item.is_verification_region else item.candidate_a_text or item.official_text
        label_b = item.candidate_b_label or ""
        text_b = item.candidate_b_text or ""
        if not text_a and text_b:
            label_a, text_a, label_b, text_b = label_b, text_b, "", ""
        if not text_a and not text_b:
            return

        context = comparison_context(self.model._data, item)
        try:
            sub_cfg = TaskFactory.create_subtitle_config()
            worker = CompareCandidatesThread({
                "label_a": label_a,
                "text_a": text_a,
                "label_b": label_b,
                "text_b": text_b,
                "current_translation": context["current_translation"],
                "before_context": context["before"],
                "after_context": context["after"],
                "subtitle_config": sub_cfg,
                "custom_prompt": self.workspace.custom_prompt_text,
            })
            self.compare_worker = worker
            self.compare_request = (item.item_id, self.comparison_key(item, context), label_a, label_b)
            worker.ready.connect(self.view._on_compare_ready)
            worker.error.connect(self.view._on_compare_error)
            self.view.compare_chinese_btn.setEnabled(False)
            self.view._update_inspector(item, keep_gap_text=True)
            worker.start()
        except Exception as error:
            self.stop_comparison()
            self.view.compare_result_label.setText(self.view.tr("中文语境对比未能完成：") + str(error))

    def stop_comparison(self) -> None:
        if self.compare_worker is not None:
            self.compare_worker.stop()
        self.compare_worker = None
        self.compare_request = None
        self.view.compare_chinese_btn.setEnabled(True)

    def take_comparison_request(self) -> Optional[tuple[str, tuple, str, str]]:
        if self.compare_request is None or self.view.sender() is not self.compare_worker:
            return None
        request = self.compare_request
        self.compare_worker = None
        self.compare_request = None
        self.view.compare_chinese_btn.setEnabled(True)
        item_id, key, _, _ = request
        if self.view._queue_refresh_pending:
            self.view._refresh_queue()
        item = next((item for item in self.view._all_items if item.item_id == item_id), None)
        if item is None and self.view._selected_item is not None and self.view._selected_item.item_id == item_id:
            item = self.view._selected_item
        if item is not None and key == self.comparison_key(item, comparison_context(self.model._data, item)):
            return request
        self.view._update_inspector(self.view._selected_item, keep_gap_text=True)
        return None

    def on_compare_ready(self, result) -> None:
        request = self.take_comparison_request()
        if request is None:
            return
        item_id, key, label_a, label_b = request
        formatted = result.format_display(label_a=label_a or "候选 A", label_b=label_b or "候选 B")
        self.compare_cache[item_id] = (key, formatted)
        if getattr(result, "used_llm", False) and not getattr(result, "warning", ""):
            pkey = self.persisted_compare_key(key)
            self.persisted_compare_cache[pkey] = formatted
            self.project_service.save_compare_result(pkey, formatted)
        if self.view._selected_item and self.view._selected_item.item_id == item_id:
            self.view.compare_result_label.setText(formatted)

    def on_compare_error(self, message: str) -> None:
        request = self.take_comparison_request()
        if request and self.view._selected_item and self.view._selected_item.item_id == request[0]:
            self.view.compare_result_label.setText(self.view.tr("中文语境对比未能完成：") + message)

    # ------------------------------------------------------------------ Gap scan & Shadow verifier

    def start_gap_scan(self) -> None:
        if self.view.is_processing:
            return
        if not self.workspace.subtitle_path or self.model.rowCount() == 0:
            self.view.notifications.warning(self.view.tr("漏句复查"), self.view.tr("请先加载对应的字幕文件"), parent=self.view)
            return
        self.view._commit_subtitle_editor()
        media = self.view._resolve_audition_media()
        if not media:
            self.view._show_missing_audio()
            self.view.notifications.warning(
                self.view.tr("找不到原音视频"),
                self.view.tr("请先右键字幕行选择「关联原音视频」后再扫描漏句"),
                duration=4000,
                parent=self.view,
            )
            return
        self.view.stop_audition()
        self.view.task_progress.begin(self.view.tr("正在扫描空档语音并准备双模型复听…"))
        try:
            data = ASRData.from_json(self.model._data)
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            worker = GapReviewThread(media, data.segments, config, previous_records=self.workspace.gap_records,
                                          subtitle_path=self.workspace.subtitle_path)
            worker.status.connect(self.view._on_gap_scan_status)
            worker.ready.connect(self.view._on_gap_scan_ready)
            worker.error.connect(self.view._on_gap_scan_error)
            worker.cancelled.connect(self.view._finish_local_worker)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.view._report_local_error(self.view.tr("漏句复查失败"), str(error))

    def on_gap_scan_status(self, message: str) -> None:
        if self.view._accept_worker_update():
            self.view.status_label.setText(message)

    def on_gap_scan_ready(self, rows: list) -> None:
        if not self.view._finish_local_worker():
            return
        records = [cue.to_record() for cue in rows if hasattr(cue, "to_record")]
        current = ASRData.from_json(self.model._data).segments
        updated_records = replace_gap_scan_records(self.workspace.gap_records, records, current)
        if self.workspace.gap_records != updated_records:
            self.workspace.dirty = True
        self.workspace.set_gap_review_state(updated_records, scan_rows=rows)
        if rows:
            self.view.task_progress.finish(self.view.tr(f"漏句复查完成，共发现 {len(rows)} 处空档候选"))
            self.view._set_queue_filter("missing")
            self.view.notifications.success(
                self.view.tr("漏句扫描完成"),
                self.view.tr(f"发现 {len(rows)} 处疑似漏句，已汇入「漏句候选」清单（可试听并用中文对比）"),
                duration=4000,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )
        else:
            self.view.task_progress.finish(self.view.tr("漏句复查完成，未发现明显漏句"))
            self.view.notifications.success(
                self.view.tr("未发现漏句"),
                self.view.tr("未检测到持续人声与字幕空档重合"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )

    def on_gap_scan_error(self, message: str) -> None:
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("漏句复查失败"), message)

    def on_gap_review_changed(self) -> None:
        report = self.workspace.shadow_report
        if report is not None:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence, self.workspace.gap_records, audio_hash=getattr(report, "audio_hash", ""),
            )
        self.view._refresh_queue()

    def fill_gap_candidate(self, which: str) -> None:
        item = self.view._selected_item
        if item is None or item.source != "gap":
            return
        text = item.candidate_a_text if which == "whisper" else item.candidate_b_text
        if text:
            self.view.gap_text_edit.setText(text)

    def accept_selected_gap(self, *, translate_after: bool) -> None:
        item = self.view._selected_item
        if item is None or item.source != "gap" or self.view.is_processing:
            return
        text = self.view.gap_text_edit.text().strip()
        if not text:
            self.view.notifications.warning(self.view.tr("漏句文本为空"), self.view.tr("请先采用 Whisper / Qwen 候选或输入原文"), duration=3000, parent=self.view)
            return
        self.view._commit_subtitle_editor()
        cue = item.raw_ref
        gap_id = item.gap_id or getattr(cue, "gap_id", "")
        inserted_idx, seg_id = self.review_service.accept_gap_cue(
            cue=cue,
            text=text,
            start_ms=item.start_ms,
            end_ms=item.end_ms,
            gap_id=gap_id,
        )
        if inserted_idx >= 0:
            self.row_actions.locate_subtitle_at(item.start_ms, seg_id, row_hint=inserted_idx)
        if translate_after and inserted_idx >= 0:
            self.view.retranslate_selected_rows([inserted_idx])
        else:
            self.view.status_label.setText(self.view.tr("已加入漏句原文，可按 Ctrl+R 补翻或继续核查"))
            self.view.notifications.success(self.view.tr("已加入漏句"), self.view.tr("已按时间轴插入字幕表"), duration=2500, parent=self.view)

    def refresh_shadow_diagnostics(self, *, notify_if_missing: bool = True) -> None:
        """Request a read-only refresh without blocking the editor."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            if notify_if_missing:
                self.view.notifications.warning(self.view.tr("异常核查"), self.view.tr("请先加载对应的字幕文件"), parent=self.view)
            return
        self.notify_shadow |= notify_if_missing
        self.view._shadow_jobs.request(force=True)

    def on_shadow_result(self, shadow, error, *, current=True):
        notify, self.notify_shadow = self.notify_shadow, False
        if not current or self.view._is_tab_sleeping() or not notify:
            return
        if error:
            self.view.notifications.warning(self.view.tr("异常核查"), error, parent=self.view)
            return
        if not shadow.has_reliable_evidence or shadow.report is None:
            self.view.notifications.info(
                self.view.tr("异常核查"),
                self.view.tr("当前字幕暂无词级 ASR 证据（例如外部导入的 SRT），仍可使用「漏句复查」「重听」和译文复核"),
                duration=4000, parent=self.view,
            )
            self.view._refresh_queue()
            return
        self.view.notifications.success(
            self.view.tr("异常核查已刷新"),
            self.view.tr(f"已加载 {shadow.evidence_count} 条诊断记录（已自动按风险分级并折叠低风险项）"),
            duration=3500, position=InfoBarPosition.TOP, parent=self.view,
        )

    def open_shadow_verifier_dialog(self) -> None:
        if not self.view.is_processing:
            self.view.dialog_coordinator.open_shadow_verifier_dialog(on_locate=self.row_actions.locate_subtitle_at)

    # ------------------------------------------------------------------ Inline multipass & auto-split

    def start_inline_multipass_relisten(self, *, deep_whisper: bool = False) -> None:
        """Inline local re-listen: fast warm Qwen-only by default, or deep Whisper+wide fallback."""
        item = self.view._selected_item
        if item is None or self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        if item.region_members:
            rows = item.live_region_rows(self.model._data)
            if rows:
                self.view.retranscribe_selected_rows(rows, multipass_mode=True, deep_whisper=deep_whisper)
            return
        row_seg = self.review_service.editable_item_row(item)
        if row_seg is None:
            return
        media = self.view._resolve_audition_media()
        if not media:
            self.view._show_missing_audio()
            self.view.notifications.warning(
                self.view.tr("找不到原音视频"),
                self.view.tr("请先右键字幕行选择「关联原音视频」后再使用重听功能"),
                duration=4000,
                parent=self.view,
            )
            return
        self.view.stop_audition()
        row_idx = item.row_index
        key = str(row_idx + 1)
        orig = str(row_seg.get("original_subtitle") or "")
        rows_payload = [(row_idx, key, int(row_seg["start_time"]), int(row_seg["end_time"]), orig)]
        snapshot = deepcopy(self.model._data)
        self.workspace.audition_media_path = media
        target_key = self.multipass_key(row_idx)
        if target_key is None:
            return
        self.view.task_progress.begin(
            self.view.tr(f"正在深度补听第 {row_idx + 1} 行（Whisper + Qwen + 扩窗）…")
            if deep_whisper
            else self.view.tr(f"正在千问快听第 {row_idx + 1} 行（常驻单模）…")
        )
        try:
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            sub_cfg = TaskFactory.create_subtitle_config()
            audio = self.view.resolve_project_audio(self.workspace.subtitle_path, media)
            from app.core.bk_asr.audio_clips import review_transcribe_config
            config = review_transcribe_config(audio, config)
            audio_signature = self.project_service.relisten_audio_signature(media)
            worker = MultiPassRetranscribeThread(
                audio.path if audio else media,
                rows_payload,
                config,
                subtitle_rows=snapshot,
                subtitle_config=sub_cfg,
                custom_prompt=self.workspace.custom_prompt_text or cfg.custom_prompt_text.value,
                include_merged=False,
                include_wide=deep_whisper,
                auto_chinese_gloss=False,
                target_language=self.workspace.effective_target_language() or "简体中文",
                qwen_only=not deep_whisper,
            )
            self.multipass_target = (row_idx, target_key, "multipass_dual" if deep_whisper else QWEN_FAST_MODE)
            self.multipass_audio_signature = audio_signature
            worker.progress.connect(self.view._on_multipass_progress)
            worker.finished.connect(self.view._on_multipass_finished)
            worker.error.connect(self.view._on_multipass_error)
            worker.cancelled.connect(self.view._on_multipass_cancelled)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.multipass_target = None
            self.multipass_audio_signature = None
            self.view._report_local_error(self.view.tr("重听失败"), str(error))

    def on_multipass_progress(self, percent: int, message: str) -> None:
        if self.view._accept_worker_update():
            self.view.task_progress.update_progress(percent, message)

    def on_multipass_cancelled(self) -> None:
        if self.view._is_current_operation():
            self.multipass_target = None
            self.multipass_audio_signature = None
            self.view._finish_local_worker()

    def on_multipass_finished(self, results: list) -> None:
        if not self.view._is_current_operation():
            return
        target = self.multipass_target
        audio_signature = self.multipass_audio_signature
        self.multipass_target = None
        self.multipass_audio_signature = None
        if not self.view._finish_local_worker():
            return
        if not results:
            self.view.task_progress.finish(self.view.tr("重听完成，未返回结果"))
            return
        mp = results[0]
        if target is not None and isinstance(mp, MultiPassRowResult) and mp.decode_succeeded:
            row_idx, key = target[0], target[1]
            save_mode = target[2] if len(target) >= 3 else QWEN_FAST_MODE
            if key == self.multipass_key(row_idx):
                mp = with_verification_spans(
                    mp, self.project_service.relisten_verification_spans(self.workspace.audition_media_path),
                )
                self.multipass_cache[row_idx] = (key, mp)
                self.project_service.save_relisten_results(
                    [mp],
                    mode=save_mode,
                    media_path=self.workspace.audition_media_path,
                    audio_signature=audio_signature,
                )
        note = getattr(mp, "status_note", "完成")
        self.view.task_progress.finish(self.view.tr(f"重听完成：{note}"))
        self.view._update_inspector(self.view._selected_item, keep_gap_text=True)

    def start_auto_split_selected_cue(self) -> None:
        """Auto-split the selected overlong cue along pauses and transcribe sub-cues with local ASR."""
        item = self.view._selected_item
        if item is None or self.view.is_processing:
            return
        self.view._commit_subtitle_editor()
        row_seg = self.review_service.editable_item_row(item)
        if row_seg is None:
            return
        start_ms = int(row_seg.get("start_time", 0))
        end_ms = int(row_seg.get("end_time", 0))
        if end_ms - start_ms < 2000:
            self.view.notifications.info(self.view.tr("智能拆句"), self.view.tr("当前行不足 2 秒，无需自动拆分"), duration=2500, parent=self.view)
            return
        media = self.view._resolve_audition_media()
        if not media:
            self.view._show_missing_audio()
            self.view.notifications.warning(
                self.view.tr("找不到原音视频"),
                self.view.tr("请先右键字幕行选择「关联原音视频」后再使用智能拆句"),
                duration=4000,
                parent=self.view,
            )
            return
        self.view.stop_audition()
        row_idx = item.row_index
        if row_seg.get("review_status") in ("ignored", "frozen"):
            self.view.notifications.info(self.view.tr("智能拆句"), self.view.tr("请先解除冻结或免译状态"), parent=self.view)
            return
        self.split_audio_signature = self.project_service.relisten_audio_signature(media)
        self.split_write_guards = self.workspace.capture_write_guards([row_idx])
        self.split_target_item_id = item.item_id
        self.view.task_progress.begin(self.view.tr(f"正在分析第 {row_idx + 1} 行语音停顿并智能拆句…"))
        try:
            config = TaskFactory.create_transcribe_task(media).transcribe_config
            audio = self.view.resolve_project_audio(self.workspace.subtitle_path, media)
            worker = AutoSplitCueThread(
                audio.path if audio else media,
                row_idx,
                start_ms,
                end_ms,
                config,
            )
            worker.progress.connect(self.view._on_multipass_progress)
            worker.finished.connect(self.view._on_auto_split_finished)
            worker.error.connect(self.view._on_auto_split_error)
            worker.cancelled.connect(self.view._on_auto_split_cancelled)
            self.view._start_local_worker(worker)
        except Exception as error:
            self.split_write_guards = None
            self.split_target_item_id = ""
            self.view._report_local_error(self.view.tr("智能拆句失败"), str(error))

    def on_auto_split_cancelled(self) -> None:
        if self.view._is_current_operation():
            self.split_write_guards = None
            self.split_target_item_id = ""
            self.view._finish_local_worker()

    def on_auto_split_finished(self, row_index: int, split_cues: list) -> None:
        if not self.view._is_current_operation():
            return
        guards = self.split_write_guards
        old_item_id = self.split_target_item_id
        self.split_write_guards = None
        self.split_target_item_id = ""
        if not self.view._finish_local_worker():
            return
        if len(split_cues) < 2:
            self.view.task_progress.finish(self.view.tr("未检测到明显多句停顿，保持原单行"))
            self.view.notifications.info(
                self.view.tr("无需拆句"),
                self.view.tr("该时段内未检测到 ≥2 段独立语音停顿，请试听或手动调整时间轴"),
                duration=3500,
                parent=self.view,
            )
            return
        guard = (guards or {}).get(str(row_index + 1))
        live_key = self.workspace.validate_write_guard(guard, operation="auto_split_preview")[0] if guard else None
        if not live_key:
            self.view.task_progress.finish(self.view.tr("原字幕已变动，已放弃拆句"))
            return
        original = self.model._data[live_key]
        preview = "\n".join(f"{s / 1000:.2f}–{e / 1000:.2f} 秒  {text}" for s, e, text in split_cues)
        if not self.view.confirm_review_action(
            self.view.tr("预览智能拆句"),
            f"原文  {original.get('original_subtitle', '')}\n译文  {original.get('translated_subtitle', '')}\n\n"
            f"{preview}\n\n替换为以上 {len(split_cues)} 行并清空原译文？可撤销。",
        ):
            self.view.task_progress.finish(self.view.tr("已保留原字幕"))
            return
        if self.split_audio_signature != self.project_service.relisten_audio_signature(self.view._resolve_audition_media()):
            self.view.task_progress.finish(self.view.tr("原音已变动，已放弃拆句"))
            return
        new_rows = self.edit_service.replace_row_with_split_cues(
            row_index, split_cues, write_guards=guards
        )
        if not new_rows:
            self.view.task_progress.finish(self.view.tr("目标字幕行已变动，已放弃拆句写回"))
            return
        if old_item_id:
            self.workspace.agent_advisories.pop(old_item_id, None)
        self.view._refresh_queue()
        self.view.task_progress.finish(self.view.tr(f"已拆分为 {len(new_rows)} 行，可点击「补翻未译行」生成译文（Ctrl+Z 可撤销）"))
        self.view.notifications.success(
            self.view.tr("智能拆句完成"),
            self.view.tr(f"已将第 {row_index + 1} 行自动拆分为 {len(new_rows)} 行，可点顶部「补翻未译行」一键补译"),
            duration=4000,
            position=InfoBarPosition.BOTTOM,
            parent=self.view,
        )

    def on_auto_split_error(self, message: str) -> None:
        if not self.view._is_current_operation():
            return
        self.split_write_guards = None
        self.split_target_item_id = ""
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("智能拆句失败"), message)

    def on_multipass_error(self, message: str) -> None:
        if not self.view._is_current_operation():
            return
        self.multipass_target = None
        self.multipass_audio_signature = None
        if self.view._finish_local_worker():
            self.view._report_local_error(self.view.tr("重听失败"), message)

    def adopt_multipass_candidate(
        self,
        row_index: int,
        new_text: str,
        *,
        expected_key: tuple,
        retranslate: bool,
        translated_text: str = "",
    ) -> None:
        if self.view.is_processing or not (0 <= row_index < self.model.rowCount()):
            return
        cleaned = (new_text or "").strip()
        if not cleaned:
            return
        self.view._commit_subtitle_editor()
        if self.multipass_key(row_index) != expected_key:
            self.view.notifications.warning(self.view.tr("重听结果已过期"), self.view.tr("字幕或关联媒体已变化，请重新重听"), parent=self.view)
            return
        payload: dict = {"is_merged": False, "row_index": row_index, "text": cleaned}
        target_lang = self.workspace.effective_target_language() or "简体中文"
        reused_gloss = ""
        cached = self.resolve_multipass_for_row(row_index)
        candidate = cached[1].candidate_for(cleaned) if cached and cached[0] == expected_key else None
        if cached and cached[0] == expected_key:
            payload["relisten_choice"] = cached[1].choice_record(cleaned, explicit=True)
        if translated_text:
            retranslate = True
        if (candidate and candidate.reusable_gloss and translated_text.strip() == candidate.reusable_gloss
                and is_chinese_target_language(target_lang)):
            reused_gloss = candidate.reusable_gloss
            payload["translated_text"] = reused_gloss
            payload["translation_language"] = target_lang
        updated = self.row_actions.apply_retranscribed_rows([payload])
        if not updated:
            return
        if reused_gloss:
            self.view.notifications.success(
                self.view.tr("已采用原文与参考译文"),
                self.view.tr(f"已直接更新第 {row_index + 1} 行原文及中文译文（免重译，省 1 次 API）"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )
        elif retranslate:
            self.view.retranslate_selected_rows(updated)
        else:
            self.view.notifications.success(
                self.view.tr("已采用新候选原文"),
                self.view.tr(f"已更新第 {row_index + 1} 行原文，可按 Ctrl+R 重新翻译"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self.view,
            )

    def overlong_rows(self, min_ms: int = 7000) -> List[int]:
        rows: List[int] = []
        for idx in range(self.model.rowCount()):
            row = self.model._data.get(str(idx + 1))
            if (
                row
                and row.get("review_status") != "ignored"
                and int(row.get("end_time", 0)) - int(row.get("start_time", 0)) >= min_ms
            ):
                rows.append(idx)
        return rows

    def jump_to_next_overlong_row(self) -> None:
        if self.view.is_processing:
            return
        rows = self.overlong_rows()
        if not rows:
            self.view.notifications.info(self.view.tr("定位超长段"), self.view.tr("当前没有 ≥7 秒的超长字幕行"), duration=2200, parent=self.view)
            return
        cur = self.view._selected_item.row_index if self.view._selected_item is not None else self.row_actions.current_row()
        target = next((r for r in rows if r > cur), rows[0])
        seg = self.model._data.get(str(target + 1))
        if seg is None:
            return
        self.view._set_subtitle_table_visible(True)
        self.row_actions.locate_subtitle_at(int(seg.get("start_time", 0)), seg.get("segment_id"), row_hint=target)
        self.row_focus_requested.emit(self.model.index(target, 2))

    def quick_listen_note(self, row_index: int, source: str) -> str:
        """Only show observations backed by the active audio and fast Qwen result."""
        if not (self.multipass_cache or self.persisted_relisten_cache):
            return ""
        resolved = self.resolve_multipass_for_row(row_index)
        if not resolved or not self.cache_status_for_row(row_index, resolved[0][-1])[0]:
            return ""
        return audio_observation(source, resolved[1])

    def cache_status_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Tuple[bool, bool]:
        """Return `(has_qwen_fast_cache, has_legacy_only_cache)` for one subtitle row."""
        if audio_signature is _CURRENT_AUDIO:
            audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
            self.ensure_audio_loaded(audio_signature)
        current_key = self.multipass_key(row_index, audio_signature)
        if current_key is None:
            return False, False
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return False, False
        from app.core.bk_asr.relisten_cache import valid_fast_reading
        has_fast = False
        has_other = False
        if self.persisted_relisten_cache and self.persisted_relisten_audio == current_key[-1]:
            span_key = relisten_span_key(
                int(row["start_time"]),
                int(row["end_time"]),
                str(row.get("original_subtitle") or ""),
                is_merged=False,
            )
            has_fast = valid_fast_reading(self.persisted_relisten_cache.get(f"{QWEN_FAST_MODE}|{span_key}"))
            has_other = any(
                getattr(self.persisted_relisten_cache.get(f"{mode}|{span_key}"), "decode_succeeded", False)
                for mode in RELISTEN_DISPLAY_MODES
                if mode != QWEN_FAST_MODE
            )
        cached = self.multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key and cached[1].decode_succeeded:
            if not has_fast and not has_other:
                has_fast = (valid_fast_reading(cached[1]) and not cached[1].whisper_text and
                            not any("Whisper" in c.source_label for c in cached[1].candidates))
                has_other = not has_fast
        return has_fast, (has_other and not has_fast)

    def has_multipass_cache(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> bool:
        has_fast, has_legacy = self.cache_status_for_row(row_index, audio_signature)
        return has_fast or has_legacy

    def build_batch_relisten_candidates(self):
        """Build deduplicated editable row candidates (with per-category priority) for the scope picker."""
        from app.components.row_retranscribe_dialog import (
            RELISTEN_BUCKET_ASR,
            RELISTEN_BUCKET_OTHER,
            RELISTEN_BUCKET_TRANSLATION,
            RelistenCandidateRow,
        )

        queue_items = self.view._selected_queue_items()
        table_selected = (
            []
            if self.view.subtitle_table.isHidden()
            else sorted(
                {
                    index.row()
                    for index in self.view.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                }
            )
        )
        if len(queue_items) >= 2:
            preselected = set(self.review_service.editable_rows_from_items(queue_items))
        elif len(table_selected) >= 2:
            preselected = set(table_selected)
        else:
            preselected = set()
        for item in queue_items:
            preselected.update(item.live_region_rows(self.model._data))

        from app.core.subtitle_processor.review_policy import has_relisten_evidence, relisten_skip_reason

        audio_rows = set()
        by_row: dict[int, RelistenCandidateRow] = {}
        audio_signature = self.project_service.relisten_audio_signature(self.workspace.audition_media_path)
        self.ensure_audio_loaded(audio_signature)

        def _ensure_candidate(row_index: int) -> Optional[RelistenCandidateRow]:
            if row_index in by_row:
                return by_row[row_index]
            if not (0 <= row_index < self.model.rowCount()):
                return None
            key = str(row_index + 1)
            seg = self.model._data.get(key)
            if not seg:
                return None
            has_fast_cache, has_legacy_cache = self.cache_status_for_row(row_index, audio_signature)
            cand = RelistenCandidateRow(
                row_index=row_index,
                row_key=key,
                start_ms=int(seg.get("start_time", 0)),
                end_ms=int(seg.get("end_time", seg.get("start_time", 0))),
                original_text=str(seg.get("original_subtitle") or "").strip(),
                translated_text=str(seg.get("translated_subtitle") or "").strip(),
                is_ignored=str(seg.get("review_status") or "") == "ignored",
                is_cached=has_fast_cache,
                is_preselected=row_index in preselected,
                has_legacy_cache=has_legacy_cache,
            )
            by_row[row_index] = cand
            return cand

        for item in self.view._all_items:
            if item.is_dismissed:
                continue
            advice = self.workspace.agent_advisories.get(item.item_id, {})
            if advice.get("audio_listened") and (advice.get("action") != "needs_human"
                    or advice.get("suggestion", {}).get("kind") in ("insert", "retime", "split")):
                continue
            if item.region_members:
                for idx in item.live_region_rows(self.model._data):
                    if has_relisten_evidence(item):
                        audio_rows.add(idx)
                    cand = _ensure_candidate(idx)
                    if cand is not None and PRIORITY_ORDER.get(item.priority, 99) < PRIORITY_ORDER.get(
                        cand.category_priorities.get(RELISTEN_BUCKET_ASR), 100
                    ):
                        cand.category_priorities[RELISTEN_BUCKET_ASR] = item.priority
                        cand.category_details[RELISTEN_BUCKET_ASR] = (item.title, cand.original_text)
                continue
            if self.review_service.editable_item_row(item) is None:
                continue
            if has_relisten_evidence(item, self.model._data.get(str(item.row_index + 1))):
                audio_rows.add(item.row_index)
            cand = _ensure_candidate(item.row_index)
            if cand is None:
                continue
            if item.category == CATEGORY_TRANSLATION:
                bucket = RELISTEN_BUCKET_TRANSLATION
            elif item.category in (CATEGORY_RECOGNITION, CATEGORY_ALIGNMENT):
                bucket = RELISTEN_BUCKET_ASR
            else:
                bucket = RELISTEN_BUCKET_OTHER

            prev_prio = cand.category_priorities.get(bucket)
            if prev_prio is None or PRIORITY_ORDER.get(item.priority, 99) < PRIORITY_ORDER.get(prev_prio, 99):
                cand.category_priorities[bucket] = item.priority
                cand.category_details[bucket] = (item.title, item.preview_text())

        for row_idx in sorted(preselected):
            cand = _ensure_candidate(row_idx)
            if cand is not None:
                cand.is_preselected = True

        if not by_row:
            fallback_rows = (
                self.review_service.editable_rows_from_items(queue_items)
                or table_selected[:1]
                or ([self.view._selected_item.row_index] if self.view._selected_item and self.review_service.editable_item_row(self.view._selected_item) is not None else [])
            )
            for row_idx in fallback_rows:
                cand = _ensure_candidate(row_idx)
                if cand is not None:
                    cand.is_preselected = True
                    preselected.add(row_idx)

        for idx, candidate in by_row.items():
            candidate.skip_reason = relisten_skip_reason(
                self.model._data[candidate.row_key], has_evidence=idx in audio_rows
            )
            if self.model._data[candidate.row_key].get("segment_id") in self.workspace.pending_audio_review:
                candidate.skip_reason = "等待裁决，可在更多工具的 Agent 复核中改为本地核查"
        return list(by_row.values()), bool(preselected)

    def open_batch_relisten_picker(self) -> None:
        """Open interactive scope/row picker so the user explicitly chooses which rows to batch re-listen."""
        if self.view.is_processing or not self.model._data:
            return
        candidates, has_preselected = self.build_batch_relisten_candidates()
        if not candidates:
            self.view.notifications.info(
                self.view.tr("批量重听"),
                self.view.tr("当前没有待重听的异常行；也可以展开全片字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self.view,
            )
            return
        from app.components.row_retranscribe_dialog import BatchRelistenScopeDialog

        dialog = BatchRelistenScopeDialog(
            candidates,
            self.view,
            initial_filter=self.view._queue_filter,
            initial_high_only=self.view.high_priority_only_checkbox.isChecked(),
            has_preselected=has_preselected,
            has_gap_only_tab=(self.view._queue_filter == "missing"),
        )
        chosen_rows: List[int] = []
        try:
            if dialog.exec_():
                chosen_rows = dialog.selected_rows()
        finally:
            dialog.deleteLater()
        if chosen_rows:
            self.view.retranscribe_selected_rows(chosen_rows, multipass_mode=True, auto_chinese_gloss=False)

    def batch_retranscribe_rows(self, *, max_rows: Optional[int] = None) -> None:
        """Batch multi-pass re-listen for multi-selected queue/table rows or active anomalous queue rows."""
        if self.view.is_processing or not self.model._data:
            return
        queue_items = self.view._selected_queue_items()
        selected = (
            []
            if self.view.subtitle_table.isHidden()
            else sorted(
                set(
                    index.row()
                    for index in self.view.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                )
            )
        )
        if len(queue_items) >= 2:
            target_rows = self.review_service.editable_rows_from_items(queue_items)
        elif len(selected) >= 2:
            target_rows = list(selected)
        else:
            candidates, _ = self.build_batch_relisten_candidates()
            eligible = {c.row_index for c in candidates if not c.skip_reason and not c.is_cached}
            target_rows = list(dict.fromkeys(
                item.row_index for priority in (PRIORITY_HIGH, PRIORITY_MEDIUM)
                for item in self.view._visible_items
                if not item.is_dismissed and item.priority == priority and item.row_index in eligible
            ))
        if max_rows is not None:
            target_rows = target_rows[:max_rows]
        if not target_rows:
            self.view.notifications.info(
                self.view.tr("批量重听"),
                self.view.tr("当前没有待重听的异常行；也可以在核查清单或字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self.view,
            )
            return
        self.view.retranscribe_selected_rows(target_rows, multipass_mode=True, auto_chinese_gloss=False)
