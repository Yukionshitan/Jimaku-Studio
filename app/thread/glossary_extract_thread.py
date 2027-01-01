# -*- coding: utf-8 -*-
"""Background worker thread for automatic glossary extraction."""

from __future__ import annotations

from typing import Any, Sequence

from PyQt5.QtCore import pyqtSignal

from app.core.subtitle_processor.auto_glossary import build_auto_glossary
from app.core.task_factory import TaskFactory
from app.core.utils.cancellation import check_cancelled
from app.thread.cancellable_thread import CancellableThread, cancellable_run


class AutoGlossaryExtractThread(CancellableThread):
    """Run auto glossary extraction asynchronously without freezing the UI."""

    extracted = pyqtSignal(list, str, str)  # entries, status, fingerprint
    error = pyqtSignal(str)

    def __init__(
        self,
        texts: Sequence[str],
        *,
        target_language: str,
        existing_prompt: str = "",
        extraction_prompt: str = "",
        blocked_terms: Sequence[str] = (),
        do_not_translate_rules: Sequence[Any] = (),
    ):
        super().__init__()
        self.texts = list(texts or ())
        self.target_language = target_language or "简体中文"
        self.existing_prompt = existing_prompt or ""
        self.extraction_prompt = extraction_prompt or ""
        self.blocked_terms = list(blocked_terms or ())
        self.do_not_translate_rules = list(do_not_translate_rules or ())

    @cancellable_run
    def run(self):
        try:
            sub_cfg = TaskFactory.create_subtitle_config()
            res = build_auto_glossary(
                self.texts,
                target_language=self.target_language,
                existing_prompt=self.existing_prompt,
                extraction_prompt=self.extraction_prompt,
                blocked_terms=self.blocked_terms,
                do_not_translate_rules=self.do_not_translate_rules,
                model=sub_cfg.llm_model,
                base_url=sub_cfg.base_url,
                api_key=sub_cfg.api_key,
                thread_num=max(1, min(4, int(sub_cfg.thread_num or 2))),
                timeout=max(25.0, float(sub_cfg.request_timeout)) if getattr(sub_cfg, "request_timeout", None) else 25.0,
                use_cache=False,
                stop_event=self.cancel_token.event,
                allow_local_only=len(self.texts) < 40 and not self.extraction_prompt.strip(),
            )
            check_cancelled()
            self.extracted.emit(list(res.entries), str(res.status), str(res.fingerprint))
        except Exception as exc:
            check_cancelled()
            self.error.emit(str(exc))
