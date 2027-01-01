"""Stage timings contain no subtitle content or service credentials."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import json
import threading
import time
from typing import Any, Dict, List, Optional


class StageTimingCollector:
    """Thread-safe collector for structured per-stage pipeline timings (no PII/secrets)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: List[Dict[str, Any]] = []

    def record(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._records.append(dict(payload))

    def records(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._records]

    def summary(self) -> Dict[str, Any]:
        items = self.records()
        by_stage: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        failed_stages: List[str] = []
        total = 0.0
        for item in items:
            stage = str(item.get("stage") or "unknown")
            secs = float(item.get("seconds", 0.0) or 0.0)
            by_stage[stage] = round(by_stage.get(stage, 0.0) + secs, 3)
            counts[stage] = counts.get(stage, 0) + 1
            if not item.get("parent_stage"):
                total += secs
            if not item.get("success", True):
                failed_stages.append(stage)
        return {
            "total_seconds": round(total, 3),
            "stage_count": len(items),
            "by_stage_seconds": by_stage,
            "by_stage_counts": counts,
            "failed_stages": failed_stages,
            "stages": items,
        }


_CURRENT_STAGE: ContextVar[Optional[str]] = ContextVar("jimaku_stage", default=None)
_CURRENT_COLLECTOR: ContextVar[Optional[StageTimingCollector]] = ContextVar(
    "jimaku_stage_timing_collector", default=None
)


def current_stage_collector() -> Optional[StageTimingCollector]:
    return _CURRENT_COLLECTOR.get()


@contextmanager
def collect_stage_timings(collector: Optional[StageTimingCollector] = None):
    """Capture all `measure_stage` timings within the active execution context."""
    active = collector or StageTimingCollector()
    token = _CURRENT_COLLECTOR.set(active)
    try:
        yield active
    finally:
        _CURRENT_COLLECTOR.reset(token)


@contextmanager
def measure_stage(logger, stage):
    started = time.perf_counter()
    parent = _CURRENT_STAGE.get()
    token = _CURRENT_STAGE.set(stage)
    outcome = "failed"
    details: Dict[str, Any] = {}
    try:
        yield details
        outcome = "partial" if details.get("skipped_rows") else "complete"
    finally:
        _CURRENT_STAGE.reset(token)
        payload = {
            "stage": stage,
            "parent_stage": parent,
            "seconds": round(time.perf_counter() - started, 3),
            "success": outcome == "complete",
            "outcome": outcome,
            **details,
        }
        collector = _CURRENT_COLLECTOR.get()
        if collector is not None:
            collector.record(payload)
        logger.info("阶段耗时 %s", json.dumps(payload, ensure_ascii=False))
