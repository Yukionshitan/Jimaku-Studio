# -*- coding: utf-8 -*-
"""Multi-pass relisten, auto-split, Chinese comparison, gap scan, and Shadow diagnostics for SubtitleReviewInterface."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import sys
from typing import List, Optional, Tuple

from PyQt5.QtCore import Qt, pyqtSlot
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
from app.components.page_style import COMPACT_CONTROL_HEIGHT
from app.core.bk_asr.asr_data import ASRData
from app.core.bk_asr.asr_verifier import deduplicate_against_gap_review
from app.core.bk_asr.gap_review import replace_gap_scan_records
from app.core.bk_asr.row_retranscriber import (
    MultiPassRowResult,
    QWEN_FAST_MODE,
    RELISTEN_DISPLAY_MODES,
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


_CURRENT_AUDIO = object()


def _host():
    """Resolve UI/factory symbols from the page module so existing monkeypatches keep working."""
    return sys.modules["app.view.subtitle_review_interface"]


class SubtitleReviewRelistenMixin:
    """Relisten panel/cache, Chinese comparison, gap scan, Shadow verifier, and auto-split methods."""

    def _clear_multipass_panel(self) -> None:
        while self.multipass_layout.count():
            child = self.multipass_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _multipass_key(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple]:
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

    def _reload_persisted_relisten_cache(self, *_args, refresh_inspector: bool = True) -> None:
        self._persisted_relisten_audio = self.project_service.relisten_audio_signature()
        self._persisted_relisten_cache = self.project_service.load_relisten_cache()
        self._persisted_compare_cache = self.project_service.load_compare_cache()
        if self._persisted_relisten_cache:
            for row_idx in list(self._multipass_cache.keys()):
                row = self.model._data.get(str(row_idx + 1))
                if row is None or self._multipass_cache[row_idx][0] != self._multipass_key(row_idx, self._persisted_relisten_audio):
                    self._multipass_cache.pop(row_idx, None)
                    continue
                span_key = relisten_span_key(
                    int(row["start_time"]),
                    int(row["end_time"]),
                    str(row.get("original_subtitle") or ""),
                    is_merged=False,
                )
                if any(
                    f"{mode}|{span_key}" in self._persisted_relisten_cache
                    for mode in RELISTEN_DISPLAY_MODES
                ):
                    self._multipass_cache.pop(row_idx, None)
        if refresh_inspector and self._selected_item is not None and len(self._selected_queue_items()) <= 1:
            self._update_inspector(self._selected_item, keep_gap_text=True)

    def _resolve_multipass_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Optional[tuple[tuple, MultiPassRowResult]]:
        current_key = self._multipass_key(row_index, audio_signature)
        if current_key is None:
            return None
        cached = self._multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key:
            return cached
        if not self._persisted_relisten_cache or self._persisted_relisten_audio != current_key[-1]:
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
            entry = self._persisted_relisten_cache.get(f"{mode}|{span_key}")
            if entry is not None:
                hit = entry
                break
        if hit is None:
            return None
        # ProjectService already restored and ranked the cached readings.
        # Rebind only the row coordinates; preserve single-pass agreement notes.
        mp = hit if isinstance(hit, MultiPassRowResult) else hit.to_multipass_result()
        rebound = replace(mp, row_index=row_index, row_key=str(row_index + 1), source_rows=(row_index,))
        self._multipass_cache[row_index] = (current_key, rebound)
        return (current_key, rebound)

    def _render_multipass_panel(self, item: Optional[ReviewQueueItem], row_seg: Optional[dict]) -> None:
        self._clear_multipass_panel()
        if item is None or row_seg is None:
            self.multipass_panel.hide()
            return
        cached = self._resolve_multipass_for_row(item.row_index)
        if cached is None:
            self.multipass_panel.hide()
            return
        cache_key, mp = cached

        header_bar = QWidget(self.multipass_panel)
        header_row = QHBoxLayout(header_bar)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        header = CaptionLabel(f"重听候选：{mp.status_note}", header_bar)
        header.setObjectName("ReviewMultiPassHeader")
        header.setWordWrap(True)
        header_row.addWidget(header, 1)
        if not mp.whisper_text:
            deep_btn = TransparentPushButton(FIF.HEADPHONE, self.tr("加跑 Whisper 扩窗"), header_bar)
            deep_btn.setFixedHeight(24)
            setFont(deep_btn, 11)
            deep_btn.setToolTip(self.tr("当前为千问单模快听结果；如怀疑千问抽风或边界截断，可点此对本行补跑 Whisper 扩窗±1s"))
            deep_btn.clicked.connect(lambda _checked=False: self.start_inline_multipass_relisten(deep_whisper=True))
            header_row.addWidget(deep_btn)
        self.multipass_layout.addWidget(header_bar)

        for cand in mp.candidates[:5]:
            card = QFrame(self.multipass_panel)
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
                    adopt_with_gloss = PushButton(FIF.ACCEPT, self.tr("采用原文+译文"), card)
                    adopt_with_gloss.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_with_gloss, 11)
                    adopt_with_gloss.setToolTip(
                        self.tr("直接写入新原文和上方中文参考译文，无需再次调用翻译 API")
                    )
                    adopt_with_gloss.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, g=cand.chinese_gloss, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False, translated_text=g
                        )
                    )
                    adopt_retrans = TransparentPushButton(FIF.SYNC, self.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.EDIT, self.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_with_gloss)
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                else:
                    adopt_retrans = PushButton(FIF.SYNC, self.tr("采用并重译"), card)
                    adopt_retrans.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_retrans, 11)
                    adopt_retrans.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=True
                        )
                    )
                    adopt_only = TransparentPushButton(FIF.ACCEPT, self.tr("仅换原文"), card)
                    adopt_only.setFixedHeight(COMPACT_CONTROL_HEIGHT)
                    setFont(adopt_only, 11)
                    adopt_only.clicked.connect(
                        lambda _checked=False, r=item.row_index, t=cand.text, key=cache_key: self._adopt_multipass_candidate(
                            r, t, expected_key=key, retranslate=False
                        )
                    )
                    btn_row.addWidget(adopt_retrans)
                    btn_row.addWidget(adopt_only)
                btn_row.addStretch(1)
                c_layout.addLayout(btn_row)

            self.multipass_layout.addWidget(card)

        self.multipass_panel.show()

    # ------------------------------------------------------------------ Chinese comparison

    def _comparison_key(self, item: ReviewQueueItem, context) -> tuple:
        return (
            self.workspace.project_generation, item.start_ms, item.end_ms,
            item.official_text, context["current_translation"], item.candidate_a_label, item.candidate_a_text,
            item.candidate_b_label, item.candidate_b_text, tuple(context["before"]), tuple(context["after"]),
            self.workspace.custom_prompt_text,
        )

    @staticmethod
    def _persisted_compare_key(comparison_key: tuple) -> str:
        # Exclude volatile project_generation (index 0) so cache survives app restarts on the same content.
        raw = json.dumps(comparison_key[1:], ensure_ascii=False, default=str)
        return "compare|" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def compare_selected_item_in_chinese(self) -> None:
        item = self._selected_item
        if item is None or self.is_processing or self._compare_worker is not None:
            return
        host = _host()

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
            sub_cfg = host.TaskFactory.create_subtitle_config()
            worker = host.CompareCandidatesThread({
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
            self._compare_worker = worker
            self._compare_request = (item.item_id, self._comparison_key(item, context), label_a, label_b)
            worker.ready.connect(self._on_compare_ready)
            worker.error.connect(self._on_compare_error)
            self.compare_chinese_btn.setEnabled(False)
            self._update_inspector(item, keep_gap_text=True)
            worker.start()
        except Exception as error:
            self._stop_comparison()
            self.compare_result_label.setText(self.tr("中文语境对比未能完成：") + str(error))

    def _stop_comparison(self) -> None:
        if self._compare_worker is not None:
            self._compare_worker.stop()
        self._compare_worker = None
        self._compare_request = None
        self.compare_chinese_btn.setEnabled(True)

    def _take_comparison_request(self) -> Optional[tuple[str, tuple, str, str]]:
        if self._compare_request is None or self.sender() is not self._compare_worker:
            return None
        request = self._compare_request
        self._compare_worker = None
        self._compare_request = None
        self.compare_chinese_btn.setEnabled(True)
        item_id, key, _, _ = request
        if self._queue_refresh_pending:
            self._refresh_queue()
        item = next((item for item in self._all_items if item.item_id == item_id), None)
        if item is None and self._selected_item is not None and self._selected_item.item_id == item_id:
            item = self._selected_item
        if item is not None and key == self._comparison_key(item, comparison_context(self.model._data, item)):
            return request
        self._update_inspector(self._selected_item, keep_gap_text=True)
        return None

    @pyqtSlot(object)
    def _on_compare_ready(self, result) -> None:
        request = self._take_comparison_request()
        if request is None:
            return
        item_id, key, label_a, label_b = request
        formatted = result.format_display(label_a=label_a or "候选 A", label_b=label_b or "候选 B")
        self._compare_cache[item_id] = (key, formatted)
        if getattr(result, "used_llm", False) and not getattr(result, "warning", ""):
            pkey = self._persisted_compare_key(key)
            self._persisted_compare_cache[pkey] = formatted
            self.project_service.save_compare_result(pkey, formatted)
        if self._selected_item and self._selected_item.item_id == item_id:
            self.compare_result_label.setText(formatted)

    @pyqtSlot(str)
    def _on_compare_error(self, message: str) -> None:
        request = self._take_comparison_request()
        if request and self._selected_item and self._selected_item.item_id == request[0]:
            self.compare_result_label.setText(self.tr("中文语境对比未能完成：") + message)

    # ------------------------------------------------------------------ Gap scan & Shadow verifier

    def start_gap_scan(self) -> None:
        if self.is_processing:
            return
        host = _host()
        if not self.workspace.subtitle_path or self.model.rowCount() == 0:
            host.InfoBar.warning(self.tr("漏句复查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        self._commit_subtitle_editor()
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            host.InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再扫描漏句"),
                duration=4000,
                parent=self,
            )
            return
        self.stop_audition()
        self.task_progress.begin(self.tr("正在扫描空档语音并准备双模型复听…"))
        try:
            data = ASRData.from_json(self.model._data)
            config = host.TaskFactory.create_transcribe_task(media).transcribe_config
            worker = host.GapReviewThread(media, data.segments, config, previous_records=self.workspace.gap_records,
                                          subtitle_path=self.workspace.subtitle_path)
            worker.status.connect(self._on_gap_scan_status)
            worker.ready.connect(self._on_gap_scan_ready)
            worker.error.connect(self._on_gap_scan_error)
            worker.cancelled.connect(self._finish_local_worker)
            self._start_local_worker(worker)
        except Exception as error:
            self._report_local_error(self.tr("漏句复查失败"), str(error))

    @pyqtSlot(str)
    def _on_gap_scan_status(self, message: str) -> None:
        if self._accept_worker_update():
            self.status_label.setText(message)

    @pyqtSlot(list)
    def _on_gap_scan_ready(self, rows: list) -> None:
        if not self._finish_local_worker():
            return
        host = _host()
        records = [cue.to_record() for cue in rows if hasattr(cue, "to_record")]
        current = ASRData.from_json(self.model._data).segments
        updated_records = replace_gap_scan_records(self.workspace.gap_records, records, current)
        if self.workspace.gap_records != updated_records:
            self.workspace.dirty = True
        self.workspace.set_gap_review_state(updated_records, scan_rows=rows)
        if rows:
            self.task_progress.finish(self.tr(f"漏句复查完成，共发现 {len(rows)} 处空档候选"))
            self._set_queue_filter("missing")
            host.InfoBar.success(
                self.tr("漏句扫描完成"),
                self.tr(f"发现 {len(rows)} 处疑似漏句，已汇入「漏句候选」清单（可试听并用中文对比）"),
                duration=4000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        else:
            self.task_progress.finish(self.tr("漏句复查完成，未发现明显漏句"))
            host.InfoBar.success(
                self.tr("未发现漏句"),
                self.tr("未检测到持续人声与字幕空档重合"),
                duration=3000,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    @pyqtSlot(str)
    def _on_gap_scan_error(self, message: str) -> None:
        if self._finish_local_worker():
            self._report_local_error(self.tr("漏句复查失败"), message)

    def _on_gap_review_changed(self) -> None:
        report = self.workspace.shadow_report
        if report is not None:
            report.gap_dedup_summary = deduplicate_against_gap_review(
                report.evidence, self.workspace.gap_records, audio_hash=getattr(report, "audio_hash", ""),
            )
        self._refresh_queue()

    def _fill_gap_candidate(self, which: str) -> None:
        item = self._selected_item
        if item is None or item.source != "gap":
            return
        text = item.candidate_a_text if which == "whisper" else item.candidate_b_text
        if text:
            self.gap_text_edit.setText(text)

    def _accept_selected_gap(self, *, translate_after: bool) -> None:
        item = self._selected_item
        if item is None or item.source != "gap" or self.is_processing:
            return
        host = _host()
        text = self.gap_text_edit.text().strip()
        if not text:
            host.InfoBar.warning(self.tr("漏句文本为空"), self.tr("请先采用 Whisper / Qwen 候选或输入原文"), duration=3000, parent=self)
            return
        self._commit_subtitle_editor()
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
            self.locate_subtitle_at(item.start_ms, seg_id, row_hint=inserted_idx)
        if translate_after and inserted_idx >= 0:
            self.retranslate_selected_rows([inserted_idx])
        else:
            self.status_label.setText(self.tr("已加入漏句原文，可按 Ctrl+R 补翻或继续核查"))
            host.InfoBar.success(self.tr("已加入漏句"), self.tr("已按时间轴插入字幕表"), duration=2500, parent=self)

    def refresh_shadow_diagnostics(self, *, notify_if_missing: bool = True) -> None:
        """Request a read-only refresh without blocking the editor."""
        sub_path = self.workspace.subtitle_path
        if not sub_path:
            if notify_if_missing:
                _host().InfoBar.warning(self.tr("异常核查"), self.tr("请先加载对应的字幕文件"), parent=self)
            return
        self._notify_shadow |= notify_if_missing
        self._shadow_jobs.request(force=True)

    def _on_shadow_result(self, shadow, error):
        host = _host()
        notify, self._notify_shadow = self._notify_shadow, False
        if self._pending_auto_review is not None:
            task, self._pending_auto_review = self._pending_auto_review, None
            self.workspace.set_processing(self, False)
            if self.workspace.task is task and self.workspace.project_generation == self._operation_generation:
                self.start_semantic_scan(auto_listen=True, config=task.subtitle_config)
            else:
                self.task_progress.cancel(self.tr("工程已切换，已取消自动体检和快听"))
                return
        if self._is_tab_sleeping() or not notify:
            return
        if error:
            host.InfoBar.warning(self.tr("异常核查"), error, parent=self)
            return
        if not shadow.has_reliable_evidence or shadow.report is None:
            host.InfoBar.info(
                self.tr("异常核查"),
                self.tr("当前字幕暂无词级 ASR 证据（例如外部导入的 SRT），仍可使用「漏句复查」「重听」和译文复核"),
                duration=4000, parent=self,
            )
            self._refresh_queue()
            return
        host.InfoBar.success(
            self.tr("异常核查已刷新"),
            self.tr(f"已加载 {shadow.evidence_count} 条诊断记录（已自动按风险分级并折叠低风险项）"),
            duration=3500, position=InfoBarPosition.TOP, parent=self,
        )

    def open_shadow_verifier_dialog(self) -> None:
        if not self.is_processing:
            self.dialog_coordinator.open_shadow_verifier_dialog(on_locate=self.locate_subtitle_at)

    # ------------------------------------------------------------------ Inline multipass & auto-split

    def start_inline_multipass_relisten(self, *, deep_whisper: bool = False) -> None:
        """Inline local re-listen: fast warm Qwen-only by default, or deep Whisper+wide fallback."""
        item = self._selected_item
        if item is None or self.is_processing:
            return
        host = _host()
        self._commit_subtitle_editor()
        if item.region_members:
            rows = item.live_region_rows(self.model._data)
            if rows:
                self.retranscribe_selected_rows(rows, multipass_mode=True, deep_whisper=deep_whisper)
            return
        row_seg = self._editable_item_row(item)
        if row_seg is None:
            return
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            host.InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再使用重听功能"),
                duration=4000,
                parent=self,
            )
            return
        self.stop_audition()
        row_idx = item.row_index
        key = str(row_idx + 1)
        orig = str(row_seg.get("original_subtitle") or "")
        rows_payload = [(row_idx, key, int(row_seg["start_time"]), int(row_seg["end_time"]), orig)]
        snapshot = deepcopy(self.model._data)
        self.workspace.audition_media_path = media
        target_key = self._multipass_key(row_idx)
        if target_key is None:
            return
        self.task_progress.begin(
            self.tr(f"正在深度补听第 {row_idx + 1} 行（Whisper + Qwen + 扩窗）…")
            if deep_whisper
            else self.tr(f"正在千问快听第 {row_idx + 1} 行（常驻单模）…")
        )
        try:
            config = host.TaskFactory.create_transcribe_task(media).transcribe_config
            sub_cfg = host.TaskFactory.create_subtitle_config()
            audio = host.resolve_project_audio(self.workspace.subtitle_path, media)
            audio_signature = self.project_service.relisten_audio_signature(media)
            worker = host.MultiPassRetranscribeThread(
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
            self._multipass_target = (row_idx, target_key, "multipass_dual" if deep_whisper else QWEN_FAST_MODE)
            self._multipass_audio_signature = audio_signature
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_multipass_finished)
            worker.error.connect(self._on_multipass_error)
            worker.cancelled.connect(self._on_multipass_cancelled)
            self._start_local_worker(worker)
        except Exception as error:
            self._multipass_target = None
            self._multipass_audio_signature = None
            self._report_local_error(self.tr("重听失败"), str(error))

    @pyqtSlot(int, str)
    def _on_multipass_progress(self, percent: int, message: str) -> None:
        if self._accept_worker_update():
            self.task_progress.update_progress(percent, message)

    @pyqtSlot()
    def _on_multipass_cancelled(self) -> None:
        if self._is_current_operation():
            self._multipass_target = None
            self._multipass_audio_signature = None
            self._finish_local_worker()

    @pyqtSlot(list)
    def _on_multipass_finished(self, results: list) -> None:
        if not self._is_current_operation():
            return
        target = self._multipass_target
        audio_signature = self._multipass_audio_signature
        self._multipass_target = None
        self._multipass_audio_signature = None
        if not self._finish_local_worker():
            return
        if not results:
            self.task_progress.finish(self.tr("重听完成，未返回结果"))
            return
        mp = results[0]
        if target is not None and isinstance(mp, MultiPassRowResult) and mp.decode_succeeded:
            row_idx, key = target[0], target[1]
            save_mode = target[2] if len(target) >= 3 else QWEN_FAST_MODE
            if key == self._multipass_key(row_idx):
                mp = with_verification_spans(
                    mp, self.project_service.relisten_verification_spans(self.workspace.audition_media_path),
                )
                self._multipass_cache[row_idx] = (key, mp)
                self.project_service.save_relisten_results(
                    [mp],
                    mode=save_mode,
                    media_path=self.workspace.audition_media_path,
                    audio_signature=audio_signature,
                )
        note = getattr(mp, "status_note", "完成")
        self.task_progress.finish(self.tr(f"重听完成：{note}"))
        self._update_inspector(self._selected_item, keep_gap_text=True)

    def start_auto_split_selected_cue(self) -> None:
        """Auto-split the selected overlong cue along pauses and transcribe sub-cues with local ASR."""
        item = self._selected_item
        if item is None or self.is_processing:
            return
        host = _host()
        self._commit_subtitle_editor()
        row_seg = self._editable_item_row(item)
        if row_seg is None:
            return
        start_ms = int(row_seg.get("start_time", 0))
        end_ms = int(row_seg.get("end_time", 0))
        if end_ms - start_ms < 2000:
            host.InfoBar.info(self.tr("智能拆句"), self.tr("当前行不足 2 秒，无需自动拆分"), duration=2500, parent=self)
            return
        media = self._resolve_audition_media()
        if not media:
            self._show_missing_audio()
            host.InfoBar.warning(
                self.tr("找不到原音视频"),
                self.tr("请先右键字幕行选择「关联原音视频」后再使用智能拆句"),
                duration=4000,
                parent=self,
            )
            return
        self.stop_audition()
        row_idx = item.row_index
        if row_seg.get("review_status") in ("ignored", "frozen"):
            host.InfoBar.info(self.tr("智能拆句"), self.tr("请先解除冻结或免译状态"), parent=self)
            return
        self._split_audio_signature = self.project_service.relisten_audio_signature(media)
        self._split_write_guards = self.workspace.capture_write_guards([row_idx])
        self._split_target_item_id = item.item_id
        self.task_progress.begin(self.tr(f"正在分析第 {row_idx + 1} 行语音停顿并智能拆句…"))
        try:
            config = host.TaskFactory.create_transcribe_task(media).transcribe_config
            audio = host.resolve_project_audio(self.workspace.subtitle_path, media)
            worker = host.AutoSplitCueThread(
                audio.path if audio else media,
                row_idx,
                start_ms,
                end_ms,
                config,
            )
            worker.progress.connect(self._on_multipass_progress)
            worker.finished.connect(self._on_auto_split_finished)
            worker.error.connect(self._on_auto_split_error)
            worker.cancelled.connect(self._on_auto_split_cancelled)
            self._start_local_worker(worker)
        except Exception as error:
            self._split_write_guards = None
            self._split_target_item_id = ""
            self._report_local_error(self.tr("智能拆句失败"), str(error))

    @pyqtSlot()
    def _on_auto_split_cancelled(self) -> None:
        if self._is_current_operation():
            self._split_write_guards = None
            self._split_target_item_id = ""
            self._finish_local_worker()

    @pyqtSlot(int, list)
    def _on_auto_split_finished(self, row_index: int, split_cues: list) -> None:
        if not self._is_current_operation():
            return
        host = _host()
        guards = self._split_write_guards
        old_item_id = self._split_target_item_id
        self._split_write_guards = None
        self._split_target_item_id = ""
        if not self._finish_local_worker():
            return
        if len(split_cues) < 2:
            self.task_progress.finish(self.tr("未检测到明显多句停顿，保持原单行"))
            host.InfoBar.info(
                self.tr("无需拆句"),
                self.tr("该时段内未检测到 ≥2 段独立语音停顿，请试听或手动调整时间轴"),
                duration=3500,
                parent=self,
            )
            return
        guard = (guards or {}).get(str(row_index + 1))
        live_key = self.workspace.validate_write_guard(guard, operation="auto_split_preview")[0] if guard else None
        if not live_key:
            self.task_progress.finish(self.tr("原字幕已变动，已放弃拆句"))
            return
        original = self.model._data[live_key]
        preview = "\n".join(f"{s / 1000:.2f}–{e / 1000:.2f} 秒  {text}" for s, e, text in split_cues)
        prompt = host.QMessageBox(self)
        prompt.setWindowTitle(self.tr("预览智能拆句"))
        prompt.setTextFormat(Qt.PlainText)
        prompt.setText(f"原文  {original.get('original_subtitle', '')}\n译文  {original.get('translated_subtitle', '')}\n\n"
                       f"{preview}\n\n替换为以上 {len(split_cues)} 行并清空原译文？可撤销。")
        prompt.setStandardButtons(host.QMessageBox.Yes | host.QMessageBox.No)
        prompt.setDefaultButton(host.QMessageBox.No)
        if prompt.exec_() != host.QMessageBox.Yes:
            self.task_progress.finish(self.tr("已保留原字幕"))
            return
        if self._split_audio_signature != self.project_service.relisten_audio_signature(self._resolve_audition_media()):
            self.task_progress.finish(self.tr("原音已变动，已放弃拆句"))
            return
        new_rows = self.edit_service.replace_row_with_split_cues(
            row_index, split_cues, write_guards=guards
        )
        if not new_rows:
            self.task_progress.finish(self.tr("目标字幕行已变动，已放弃拆句写回"))
            return
        if old_item_id:
            self.workspace.agent_advisories.pop(old_item_id, None)
        self._refresh_queue()
        self.task_progress.finish(self.tr(f"已拆分为 {len(new_rows)} 行，可点击「补翻未译行」生成译文（Ctrl+Z 可撤销）"))
        host.InfoBar.success(
            self.tr("智能拆句完成"),
            self.tr(f"已将第 {row_index + 1} 行自动拆分为 {len(new_rows)} 行，可点顶部「补翻未译行」一键补译"),
            duration=4000,
            position=InfoBarPosition.BOTTOM,
            parent=self,
        )

    @pyqtSlot(str)
    def _on_auto_split_error(self, message: str) -> None:
        if not self._is_current_operation():
            return
        self._split_write_guards = None
        self._split_target_item_id = ""
        if self._finish_local_worker():
            self._report_local_error(self.tr("智能拆句失败"), message)

    @pyqtSlot(str)
    def _on_multipass_error(self, message: str) -> None:
        if not self._is_current_operation():
            return
        self._multipass_target = None
        self._multipass_audio_signature = None
        if self._finish_local_worker():
            self._report_local_error(self.tr("重听失败"), message)

    def _adopt_multipass_candidate(
        self,
        row_index: int,
        new_text: str,
        *,
        expected_key: tuple,
        retranslate: bool,
        translated_text: str = "",
    ) -> None:
        if self.is_processing or not (0 <= row_index < self.model.rowCount()):
            return
        host = _host()
        cleaned = (new_text or "").strip()
        if not cleaned:
            return
        self._commit_subtitle_editor()
        if self._multipass_key(row_index) != expected_key:
            host.InfoBar.warning(self.tr("重听结果已过期"), self.tr("字幕或关联媒体已变化，请重新重听"), parent=self)
            return
        payload: dict = {"is_merged": False, "row_index": row_index, "text": cleaned}
        target_lang = self.workspace.effective_target_language() or "简体中文"
        reused_gloss = ""
        cached = self._resolve_multipass_for_row(row_index)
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
        updated = self._apply_retranscribed_rows([payload])
        if not updated:
            return
        if reused_gloss:
            host.InfoBar.success(
                self.tr("已采用原文与参考译文"),
                self.tr(f"已直接更新第 {row_index + 1} 行原文及中文译文（免重译，省 1 次 API）"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )
        elif retranslate:
            self.retranslate_selected_rows(updated)
        else:
            host.InfoBar.success(
                self.tr("已采用新候选原文"),
                self.tr(f"已更新第 {row_index + 1} 行原文，可按 Ctrl+R 重新翻译"),
                duration=2500,
                position=InfoBarPosition.BOTTOM,
                parent=self,
            )

    def _overlong_rows(self, min_ms: int = 7000) -> List[int]:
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

    def _jump_to_next_overlong_row(self) -> None:
        if self.is_processing:
            return
        rows = self._overlong_rows()
        if not rows:
            _host().InfoBar.info(self.tr("定位超长段"), self.tr("当前没有 ≥7 秒的超长字幕行"), duration=2200, parent=self)
            return
        cur = self._selected_item.row_index if self._selected_item is not None else self._current_row()
        target = next((r for r in rows if r > cur), rows[0])
        seg = self.model._data.get(str(target + 1))
        if seg is None:
            return
        self._set_subtitle_table_visible(True)
        self.locate_subtitle_at(int(seg.get("start_time", 0)), seg.get("segment_id"), row_hint=target)
        self._on_subtitle_row_changed(self.model.index(target, 2))

    def _other_active_row_alerts(self, item: Optional[ReviewQueueItem]) -> int:
        if item is None or item.row_index < 0 or item.source in ("gap", "verification_region", "manual", "agent"):
            return 0
        rep_clones = set(self._same_cause_repetition_dismissals.values())
        return sum(
            1
            for other in self._all_items
            if not other.is_dismissed
            and other.row_index == item.row_index
            and other.item_id != item.item_id
            and other.source not in ("gap", "verification_region", "manual", "agent")
            and (other.dismissal_key or other.item_id) not in rep_clones
        )

    def _cache_status_for_row(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> Tuple[bool, bool]:
        """Return `(has_qwen_fast_cache, has_legacy_only_cache)` for one subtitle row."""
        current_key = self._multipass_key(row_index, audio_signature)
        if current_key is None:
            return False, False
        row = self.model._data.get(str(row_index + 1))
        if row is None:
            return False, False
        has_fast = False
        has_other = False
        if self._persisted_relisten_cache and self._persisted_relisten_audio == current_key[-1]:
            span_key = relisten_span_key(
                int(row["start_time"]),
                int(row["end_time"]),
                str(row.get("original_subtitle") or ""),
                is_merged=False,
            )
            has_fast = bool(
                getattr(self._persisted_relisten_cache.get(f"{QWEN_FAST_MODE}|{span_key}"), "decode_succeeded", False)
            )
            has_other = any(
                getattr(self._persisted_relisten_cache.get(f"{mode}|{span_key}"), "decode_succeeded", False)
                for mode in RELISTEN_DISPLAY_MODES
                if mode != QWEN_FAST_MODE
            )
        cached = self._multipass_cache.get(row_index)
        if cached is not None and cached[0] == current_key and cached[1].decode_succeeded:
            if not has_fast and not has_other:
                has_fast = (not cached[1].whisper_text and
                            not any("Whisper" in c.source_label for c in cached[1].candidates))
                has_other = not has_fast
        return has_fast, (has_other and not has_fast)

    def _has_multipass_cache(self, row_index: int, audio_signature=_CURRENT_AUDIO) -> bool:
        has_fast, has_legacy = self._cache_status_for_row(row_index, audio_signature)
        return has_fast or has_legacy

    def _build_batch_relisten_candidates(self):
        """Build deduplicated editable row candidates (with per-category priority) for the scope picker."""
        from app.components.row_retranscribe_dialog import (
            RELISTEN_BUCKET_ASR,
            RELISTEN_BUCKET_OTHER,
            RELISTEN_BUCKET_TRANSLATION,
            RelistenCandidateRow,
        )

        queue_items = self._selected_queue_items()
        table_selected = (
            []
            if self.subtitle_table.isHidden()
            else sorted(
                {
                    index.row()
                    for index in self.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                }
            )
        )
        if len(queue_items) >= 2:
            preselected = set(self._editable_rows_from_items(queue_items))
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

        def _ensure_candidate(row_index: int) -> Optional[RelistenCandidateRow]:
            if row_index in by_row:
                return by_row[row_index]
            if not (0 <= row_index < self.model.rowCount()):
                return None
            key = str(row_index + 1)
            seg = self.model._data.get(key)
            if not seg:
                return None
            has_fast_cache, has_legacy_cache = self._cache_status_for_row(row_index, audio_signature)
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

        for item in self._all_items:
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
            if self._editable_item_row(item) is None:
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
                self._editable_rows_from_items(queue_items)
                or table_selected[:1]
                or ([self._selected_item.row_index] if self._selected_item and self._editable_item_row(self._selected_item) is not None else [])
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
        if self.is_processing or not self.model._data:
            return
        candidates, has_preselected = self._build_batch_relisten_candidates()
        if not candidates:
            _host().InfoBar.info(
                self.tr("批量重听"),
                self.tr("当前没有待重听的异常行；也可以展开全片字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self,
            )
            return
        from app.components.row_retranscribe_dialog import BatchRelistenScopeDialog

        dialog = BatchRelistenScopeDialog(
            candidates,
            self,
            initial_filter=self._queue_filter,
            initial_high_only=self.high_priority_only_checkbox.isChecked(),
            has_preselected=has_preselected,
            has_gap_only_tab=(self._queue_filter == "missing"),
        )
        chosen_rows: List[int] = []
        try:
            if dialog.exec_():
                chosen_rows = dialog.selected_rows()
        finally:
            dialog.deleteLater()
        if chosen_rows:
            self.retranscribe_selected_rows(chosen_rows, multipass_mode=True, auto_chinese_gloss=False)

    def batch_retranscribe_rows(self, *, max_rows: Optional[int] = None) -> None:
        """Batch multi-pass re-listen for multi-selected queue/table rows or active anomalous queue rows."""
        if self.is_processing or not self.model._data:
            return
        queue_items = self._selected_queue_items()
        selected = (
            []
            if self.subtitle_table.isHidden()
            else sorted(
                set(
                    index.row()
                    for index in self.subtitle_table.selectedIndexes()
                    if 0 <= index.row() < self.model.rowCount()
                )
            )
        )
        if len(queue_items) >= 2:
            target_rows = self._editable_rows_from_items(queue_items)
        elif len(selected) >= 2:
            target_rows = list(selected)
        else:
            candidates, _ = self._build_batch_relisten_candidates()
            eligible = {c.row_index for c in candidates if not c.skip_reason and not c.is_cached}
            target_rows = list(dict.fromkeys(
                item.row_index for priority in (PRIORITY_HIGH, PRIORITY_MEDIUM)
                for item in self._visible_items
                if not item.is_dismissed and item.priority == priority and item.row_index in eligible
            ))
        if max_rows is not None:
            target_rows = target_rows[:max_rows]
        if not target_rows:
            _host().InfoBar.info(
                self.tr("批量重听"),
                self.tr("当前没有待重听的异常行；也可以在核查清单或字幕表按住 Ctrl/Shift 多选任意行后再批量重听"),
                duration=3500,
                parent=self,
            )
            return
        self.retranscribe_selected_rows(target_rows, multipass_mode=True, auto_chinese_gloss=False)
