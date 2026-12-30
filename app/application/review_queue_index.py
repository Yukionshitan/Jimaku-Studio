"""Per-page review projection. Only independent text rows can use the short path."""
import os

from app.core.subtitle_processor.review_policy import review_sort_key
from app.core.subtitle_processor.review_queue import build_review_queue


class ReviewQueueIndex:
    def __init__(self, service):
        self.service = service
        self._baseline = None
        self._items = ()
        self.shadow = os.environ.get("JIMAKU_REVIEW_SHADOW_COMPARE") == "1"

    def _signature(self, scope):
        ws = self.service.workspace
        model = self.service.model
        data = model._data
        # Cross-row proposal risks, time-indexed evidence and project reports need
        # the complete track. Never reuse an index across these transitions.
        if (ws.shadow_report is not None or ws.semantic_report is not None or ws.review_audit
                or ws.gap_records or ws.gap_scan_rows or ws.agent_advisories
                or (scope != "translation" and ws.project_service.verification_regions())
                or any(row.get("corrected_text") for row in data.values())):
            return None
        translated = any(row.get("review_status") != "ignored"
                         and (row.get("translated_subtitle") or "").strip() for row in data.values())
        return (scope, ws.project_generation, id(data), len(data), model.row_error_revision,
                frozenset(ws.dismissed_review_ids), translated)

    def refresh(self, scope, changed_rows=None):
        ws = self.service.workspace
        if ws.agent_advisories and scope != "all":
            self._baseline = None
            self._items = ()
            complete = self.service.build_queue(scope="all")
            return self.service.items_for_scope(complete, scope), complete

        signature = self._signature(scope)
        if (signature is not None and signature == self._baseline and changed_rows is not None
                and 0 <= changed_rows[0] <= changed_rows[1] < len(self.service.model._data)
                and changed_rows[1] - changed_rows[0] < 32):
            items = self._patch(scope, *changed_rows, translated=signature[-1])
            if self.shadow:
                expected = self.service.build_queue(scope=scope)
                # Full equality also checks order, priority, category and evidence keys.
                if items != expected:
                    raise AssertionError("incremental review queue differs from full rebuild")
        else:
            items = self.service.build_queue(scope=scope)
        self._baseline = signature
        self._items = tuple(items) if signature is not None else ()
        return items, None

    def _patch(self, scope, first, last, *, translated):
        model = self.service.model
        data = model._data
        start, stop = max(0, first - 1), min(len(data), last + 2)
        rows = {str(i + 1): data[str(i + 1)] for i in range(start, stop)}
        updated = build_review_queue(
            rows, row_errors=model._row_errors, error_revision=model.row_error_revision,
            dismissed_ids=self.service.workspace.dismissed_review_ids,
            track_has_translations=translated,
        )
        items = [item for item in self._items if not start <= item.row_index < stop]
        items.extend(self.service.items_for_scope(updated, scope))
        items.sort(key=review_sort_key)
        return items
