"""Run with runtime/python.exe -B -X utf8 scripts/benchmark_desktop.py [--profile]."""
import argparse
import cProfile
import hashlib
from functools import wraps
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import isolated_app_data  # noqa: F401
from qt_test_support import application
from PyQt5.QtCore import QEvent, Qt
from app.components.glossary_workbench import GlossaryEntry, GlossaryWorkbenchWidget
from app.core.bk_asr.asr_data import ASRData, ASRDataSeg
from app.view.subtitle_review_interface import SubtitleReviewInterface


def drain():
    application.processEvents()
    application.sendPostedEvents(None, QEvent.DeferredDelete)


def show(widget):
    widget.setAttribute(Qt.WA_DontShowOnScreen)
    widget.resize(1100, 720)
    widget.show()
    drain()


def glossary(n):
    page = GlossaryWorkbenchWidget()
    show(page)
    page._glossary_entries = [GlossaryEntry(f"AB{i:04d}", f"译名{i}") for i in range(n)]
    start = perf_counter()
    page.refresh_stats_only()
    drain()
    first = perf_counter() - start
    samples = []
    for query in ("A", "AB", "AB0", "AB00", "ZZZ", ""):
        start = perf_counter()
        page.glossary_search.setText(query)
        # Measure completed filtering without counting idle debounce time.
        page.glossary_table.flush_search()
        drain()
        samples.append(round((perf_counter() - start) * 1000, 2))
    print(f"terms={n} first={first * 1000:.2f} ms filter={samples} ms", flush=True)
    page.close()
    page.deleteLater()
    drain()


def trace(obj, name, times):
    fn = getattr(obj, name)

    @wraps(fn)
    def timed(*args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            times[name] = times.get(name, 0) + (perf_counter() - start) * 1000

    setattr(obj, name, timed)


def make_review_page(n):
    page = SubtitleReviewInterface()
    page.set_tab_active(True)
    show(page)
    page.model.update_all(ASRData([
        ASRDataSeg(f"テストの字幕第{i}行です", i * 2500, i * 2500 + 2000,
                   f"这是第{i}行字幕" if i % 20 else "", segment_id=f"test{i}") for i in range(n)
    ]).to_json())
    drain()
    return page


def agent_export(n):
    """Measure snapshot preparation only, without audio slicing or an external Agent."""
    page = make_review_page(n)
    try:
        for row in range(1, n + 1, 50):
            page.model._data[str(row)]["translation_note"] = "已拦截高风险校正"
        with patch("app.view.subtitle_review_interface.resolve_project_audio", return_value=object()):
            for scope in ("translation", "source", "all"):
                page._review_scope = scope
                samples = []
                builds = []
                selections = set()
                for _ in range(7):
                    page._queue_refresh_pending = True
                    service = page.review_service
                    with patch.object(service, "build_queue", wraps=service.build_queue) as build:
                        start = perf_counter()
                        options = page._prepare_agent_export(semantic_only=True)
                        samples.append((perf_counter() - start) * 1000)
                        builds.append(build.call_count)
                    selected = tuple(options["selected_item_ids"] or ())
                    selections.add(hashlib.sha256(repr(selected).encode()).hexdigest()[:16])
                    drain()
                print(
                    f"agent rows={n} scope={scope} median={statistics.median(samples[1:]):.2f} ms "
                    f"builds={sorted(set(builds))} selected={len(selected)} ordered_ids_sha256_prefix={sorted(selections)}",
                    flush=True,
                )
    finally:
        page.close()
        page.deleteLater()
        drain()


def review(n, profile):
    page = make_review_page(n)
    times = {}
    for obj, method in ((page.review_service, "build_queue"), (page.model, "review_counts"),
                        (page, "_populate_queue_table"), (page, "_refresh_queue")):
        trace(obj, method, times)
    samples = []
    profiler = cProfile.Profile()
    if profile:
        profiler.enable()
    for i in range(11):
        times.clear()
        start = perf_counter()
        page.model.setData(page.model.index(n // 2 + 1, 3), f"测试第{i}次编辑", Qt.EditRole)
        if hasattr(page, "flush_pending_refresh"):
            page.flush_pending_refresh()
        times["edit"] = (perf_counter() - start) * 1000
        times["model_and_other"] = times["edit"] - times.get("_refresh_queue", 0)
        samples.append(times.copy())
        drain()
    if profile:
        profiler.disable()
        profiler.print_stats(sort="cumulative")
    print(f"rows={n} median ms", {k: round(statistics.median(s.get(k, 0) for s in samples[1:]), 2)
                                   for k in times}, flush=True)
    page.close()
    page.deleteLater()
    drain()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--terms", type=int, nargs="*", default=[300, 1000])
    parser.add_argument("--rows", type=int, nargs="*", default=[4096, 4097, 5000])
    parser.add_argument("--agent-rows", type=int, nargs="*", default=[],
                        help="Measure semantic Agent export with a pending review refresh, e.g. --agent-rows 5000")
    args = parser.parse_args()
    for count in args.terms:
        glossary(count)
    for count in args.rows:
        review(count, args.profile)
    for count in args.agent_rows:
        agent_export(count)
