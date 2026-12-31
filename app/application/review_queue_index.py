"""Per-page review projection. Only independent text rows can use the short path."""
from dataclasses import replace
import os

from app.core.subtitle_processor.review_policy import merge_repetition_alerts, review_sort_key
from app.core.subtitle_processor.review_queue import build_review_queue


class ReviewQueueIndex:
    def __init__(self, service):
        self.service = service
        self._baseline = None
        self._items = ()
        self.same_cause_repetition_dismissals: dict[str, str] = {}
        self.shadow = os.environ.get("JIMAKU_REVIEW_SHADOW_COMPARE") == "1"

    def merge_repetitions(self, items):
        """Keep related dismissal keys per page, independent of the visible filter."""
        merged, related = merge_repetition_alerts(items, self.service.model._data)
        self.same_cause_repetition_dismissals = dict(related)
        return merged, related

    def related_dismissal_key(self, item_id):
        return self.same_cause_repetition_dismissals.get(item_id)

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

    def refresh(self, scope, changed_rows=None, *, complete=None, include_all=False):
        """Reuse the live export snapshot and keep only safe incremental baselines."""
        # Delivery filters and shared advisories need both tracks. Maintain a
        # single index for the wider scope, then project it for the active tab.
        needs_projection = scope != "all" and (include_all or bool(self.service.workspace.agent_advisories))
        indexed_scope = "all" if needs_projection else scope
        signature = self._signature(indexed_scope)
        if complete is not None:
            items = self.service.items_for_scope(complete, indexed_scope)
        elif signature is not None and signature == self._baseline and (
            bounds := self._patch_bounds(changed_rows)
        ):
            items = self._patch(indexed_scope, *bounds, translated=signature[-1])
            if self.shadow:
                expected = self.service.build_queue(scope=indexed_scope)
                # Full equality also checks order, priority, category and evidence keys.
                if items != expected:
                    raise AssertionError("incremental review queue differs from full rebuild")
        else:
            items = self.service.build_queue(scope=indexed_scope)
        self._baseline = signature
        self._items = tuple(items) if signature is not None else ()
        if needs_projection:
            # The page annotates gap readings and advisory rows. Do not feed
            # those display changes back into the full delivery snapshot.
            scoped = self.service.items_for_scope(items, scope)
            return [replace(item) for item in scoped], items
        return items, None

    def _patch_bounds(self, changed_rows):
        if changed_rows is None:
            return None
        first, last = changed_rows
        data = self.service.model._data
        if not 0 <= first <= last < len(data) or last - first >= 32:
            return None
        start, stop = max(0, first - 1), min(len(data), last + 2)
        # A full-track replace should pass through the service exactly once.
        if stop - start == len(data) or any(str(i + 1) not in data for i in range(start, stop)):
            return None
        return start, stop

    def _patch(self, scope, start, stop, *, translated):
        model = self.service.model
        data = model._data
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
