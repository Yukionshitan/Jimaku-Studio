"""Publication, restart and cache invariants for the subtitle review workflow."""
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from qt_test_support import application  # noqa: F401
from tests.test_review_detection import LANG, data, fake, response, row
from tests.test_review_recovery import weak_rows
from tests.test_weak_speech_recovery import _track
from app.core.bk_asr import row_retranscriber as rt, vocal_separator_worker as separator
from app.core.bk_asr.asr_evidence import ASRVerificationEvidence
from app.core.bk_asr.asr_verifier import ASRVerifier
from app.core.bk_asr.relisten_cache import valid_fast_reading
from app.core.entities import BatchTaskType, SubtitleConfig, SubtitleTask
from app.core.subtitle_processor import export_hallucinations as export, semantic_review as sem
from app.core.subtitle_processor.pipeline_runner import PipelineDeps, SubtitlePipelineRunner
from app.core.subtitle_processor.review_detection import attach_gap_readings, plan_audio_checks
from app.core.subtitle_processor.review_queue import build_review_queue
from app.thread.batch_process_thread import BatchProcessThread, BatchTask
from app.view.subtitle_review_interface import SubtitleReviewInterface


class PreflightTests(unittest.TestCase):
    def test_diagnostic_window_cannot_clear_a_whole_line_warning(self):
        rows, queue, cache = weak_rows()
        for item in queue:
            item.raw_ref.secondary_text = "うん"
        middle = list(cache.values())[1]
        middle.audio_metrics = {"review_windows": [(0, 2500, "うん")]}
        for middle.qwen_text in ("", middle.current_text):
            self.assertEqual(len(export.pending_hallucinations(rows, queue, load_readings=lambda: cache)), 3)
        middle.audio_metrics = {}
        self.assertFalse(export.pending_hallucinations(rows, queue, load_readings=lambda: cache))

    def test_pending_corrupt_and_mismatched_evidence_block_both_export_paths(self):
        track = _track()
        report = ASRVerifier(secondary_fn=lambda *args: {}).run_shadow(
            track, secondary_media_path="foo.mp4", targeted_only=True)
        sig = ["original", "foo.mp4", 123, 444]
        report.telemetry["audio_source"] = sig
        rows = data([dict(row(0, "忘れたよ"), segment_id="s1", end_time=1000)])
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        ui.model.update_all(rows)
        ws = ui.workspace
        ws.subtitle_path, ws.shadow_report = "demo.srt", report
        ps = ws.project_service
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            export, "audio_source_signature", return_value=sig
        ), patch.object(export, "load_project_shadow_verifier", return_value=(report, Path(tmp) / "shadow.json")), patch.object(
            ps, "relisten_audio_signature", return_value=sig
        ), patch.object(ps, "verification_regions", return_value=()):
            with self.assertRaises(export.VerificationPending):
                export.saved_review_queue(rows, "s", "m", [], track=track, verifying=True)
            self.assertTrue(report.telemetry["secondary_pending"])
            for change in ({}, {"secondary_pending": 0, "input_digest": "different"}):
                report.telemetry.update(change)
                with self.assertRaises(export.VerificationPending):
                    export.saved_hallucinations(rows, "s", "m", [], track=track)
                with self.assertRaises(export.VerificationPending):
                    ps.pending_export_hallucinations()
            broken = Path(tmp) / "evidence.json"
            broken.write_text("{", encoding="utf-8")
            with patch("app.core.bk_asr.asr_evidence.project_evidence_path", return_value=(broken, "", "", "")):
                with self.assertRaises(export.VerificationPending):
                    export.saved_hallucinations(rows, "s", "m", [])
                broken.write_text('{"asr_run_id":"bad","raw_evidence":"invalid"}', encoding="utf-8")
                with self.assertRaises(export.VerificationPending):
                    export.saved_hallucinations(rows, "s", "m", [])
            broken.write_text('{"evidence":[null]}', encoding="utf-8")
            self.assertIsNone(type(report).load(broken))
        ws.subtitle_path = ws.shadow_report = None

    def test_external_edit_supersedes_only_the_conflicting_unsaved_reading_and_refreshes_view(self):
        from app.core.bk_asr import relisten_cache as rc
        from app.core.utils.atomic_io import atomic_write_json
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        ui.workspace.subtitle_path = "clip.srt"
        ps = ui.workspace.project_service
        rows, _, cache = weak_rows()
        ui.model.update_all(rows)
        sig = ["original", "video", 100]
        for hit in cache.values():
            hit.acoustic_backend = "cpu"
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            ps, "relisten_cache_path", return_value=Path(tmp) / "reads.json"
        ) as path, patch.object(ps, "relisten_audio_signature", return_value=sig), patch.object(
            ps, "relisten_verification_spans", return_value=()
        ), patch.object(ps, "load_compare_cache", return_value={}), patch.object(
            rc, "expected_acoustic_backend", return_value="cpu"
        ) as backend:
            def save(hits):
                return ps.save_relisten_results(hits, mode=rt.QWEN_FAST_MODE, audio_signature=sig)

            self.assertEqual(save(list(cache.values())), 3)
            ui.relisten.ensure_audio_loaded(sig)
            self.assertTrue(ui.relisten.resolve_multipass_for_row(0, sig))
            backend.return_value = "gpu"
            ui.relisten.ensure_audio_loaded(sig)
            self.assertFalse(ui.relisten.resolve_multipass_for_row(0, sig))
            backend.return_value = "cpu"
            ui.relisten.ensure_audio_loaded(sig)
            atomic_write_json(path.return_value, dict(version=1, audio_source=sig, entries={}), keep_backup=False)
            ui.relisten.ensure_audio_loaded(sig)
            self.assertFalse(ui.relisten.resolve_multipass_for_row(0, sig))
            with patch("app.application.project_service.atomic_write_json", side_effect=OSError("disk full")):
                self.assertFalse(save(list(cache.values())))
            key, first = next(iter(cache.items()))
            newer = replace(first, qwen_text="外部の更新")
            records = {key: dict(kind="multipass", mode=rt.QWEN_FAST_MODE, data=newer.to_dict())}
            atomic_write_json(path.return_value, dict(version=1, audio_source=sig, entries=records), keep_backup=False)
            mixed = ps.load_relisten_cache(read_only=True)
            self.assertEqual(set(mixed), set(cache))
            self.assertEqual(mixed[key].qwen_text, newer.qwen_text)
        ui.workspace.subtitle_path = None

    def test_low_priority_collapsed_words_do_not_suppress_duration_check(self):
        track = _track()
        track.raw_evidence = type(track.raw_evidence)(words=tuple(
            replace(word, start_ms=i * 30, end_ms=i * 30 + 30, probability=0.97)
            for i, word in enumerate(track.raw_evidence.words)))
        track.subtitle_projection.cues[0].end_ms = 120
        track.derived_verification.decisions = []
        report = ASRVerifier().run_shadow(replace(track), run_secondary=False)
        rows = data([dict(row(0, "忘れたよ"), segment_id="s1", start_time=0, end_time=120)])
        queue = build_review_queue(rows, shadow_report=report)
        self.assertEqual(len(plan_audio_checks(queue, rows, {}, {})), 1)

    def test_sparse_recheck_charges_repeated_references_in_every_window(self):
        from app.core.subtitle_processor.local_cli import build_local_cli_url
        sent = []

        def collect(**kwargs):
            sent.append(json.loads(kwargs["messages"][1]["content"]))
            return response()

        rows = [dict(row(i, "次の会議は来月の火曜日に開催される予定です。資料を持ってきてください。"),
                     translated_subtitle="下次会议定在下个月的星期二举行，请携带会议所需的相关资料。") for i in range(100)]
        cfg = NS(llm_model="test", base_url=build_local_cli_url("agy"))
        with tempfile.TemporaryDirectory() as tmp, patch.object(sem.app_config, "CACHE_PATH", Path(tmp)):
            sem.scan_subtitles(rows, language=LANG, context=None, config=cfg, cache_scope="fixture",
                               client=fake(collect), recheck_only={r["segment_id"] for r in rows[::2]})
        self.assertEqual(sum(len(req["rows"]) for req in sent), 50)
        for req in sent:
            refs = sum(len(w["before"]) + len(w["after"]) for w in req.get("windows", [req]))
            self.assertLessEqual(len(req["rows"]) + refs, sem.BATCH_ROWS)
            body = {k: v for k, v in req.items() if k in ("rows", "windows", "before", "after")}
            self.assertLessEqual(len(json.dumps(body, ensure_ascii=False, separators=(",", ":"))), sem.BATCH_CHARS)

    def test_original_and_separated_signatures_use_the_workers_language_policy(self):
        track = _track()
        for language, audio, expected in [
            ("ja", "original", True), ("auto", "original", True),
            ("en", "original", False), ("en", "bs_roformer", True),
        ]:
            track.language, track.detected_language = language, "ja"
            report = ASRVerifier().run_shadow(track, run_secondary=False)
            sig = [audio, "clip", 123, 456, 789, "suspect_only"]
            report.telemetry["audio_source"] = sig if expected else None
            with self.subTest(language=language, audio=audio), patch.object(
                export, "load_project_shadow_verifier", return_value=(report, None)
            ), patch.object(export, "audio_source_signature", return_value=sig), patch.object(
                export, "build_review_queue", return_value=[]
            ) as build:
                export.saved_review_queue({}, "clip", "video", set(), track=track)
                self.assertIs(build.call_args.kwargs["shadow_report"], report)
                report.telemetry["audio_source"] = ["original", "other"]
                with self.assertRaises(export.VerificationPending):
                    export.saved_review_queue({}, "clip", "video", set(), track=track)

    def test_stale_verification_blocks_batch_even_if_missing_translations_are_waived(self):
        track = _track()
        report = ASRVerifier().run_shadow(track, run_secondary=False)
        report.telemetry["detector_policy_version"] = "stale"
        with tempfile.TemporaryDirectory() as folder, patch.object(
            export, "load_project_evidence", return_value=(track, None)
        ), patch.object(export, "load_project_shadow_verifier", return_value=(report, None)):
            src = Path(folder) / "test.srt"
            src.write_text("1\n00:00:00,000 --> 00:00:01,000\n忘れたよ\n", encoding="utf-8")
            batch = BatchTask(str(src), BatchTaskType.SUBTITLE)
            batch.subtitle_config = SubtitleConfig(need_translate=False)
            check = BatchProcessThread._find_remaining_untranslated_rows
            self.assertFalse(check(batch, str(src), include_missing=False))
            self.assertTrue(batch.verification_pending)
            self.assertFalse(batch.hallucination_rows)
            report.telemetry.update(ASRVerifier().run_shadow(track, run_secondary=False).telemetry)
            check(batch, str(src), include_missing=False)
            self.assertFalse(batch.verification_pending)

    def test_standalone_stages_without_publishing_while_report_is_obsolete(self):
        with tempfile.TemporaryDirectory() as folder:
            src, dest = Path(folder) / "raw.srt", Path(folder) / "out.srt"
            draft = Path(folder) / "draft.srt"
            src.write_text("1\n00:00:00,000 --> 00:00:01,000\n忘れたよ\n", encoding="utf-8")
            task = SubtitleTask(subtitle_path=str(src), output_path=str(dest),
                                subtitle_config=SubtitleConfig(need_translate=False, need_split=False, need_optimize=False))
            with patch("app.core.subtitle_processor.pipeline_runner.saved_hallucinations",
                       side_effect=export.VerificationPending()), patch(
                    "app.core.subtitle_processor.pipeline_runner.review_draft_path", return_value=draft):
                SubtitlePipelineRunner(deps=PipelineDeps(hallucination_enabled=False)).run(task)
            self.assertTrue(task.verification_pending and task.stage_for_review)
            self.assertTrue(draft.is_file())
            self.assertFalse(dest.exists())

    def test_fast_readings_survive_failed_save_but_not_audio_model_or_generation_change(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        ws = ui.workspace
        ws.subtitle_path = "project.srt"
        ws.target_language = LANG
        model, queue, cache = weak_rows()
        model["4"] = row(3, "行きます", corrected_text="来ます")
        ui.model.update_all(model)
        ws.shadow_report = NS(telemetry={})
        service = ws.project_service
        valid = [*cache.values(), rt.MultiPassRowResult(3, "4", 4500, 5600, "行きます", qwen_text="行きます")]
        for entry in valid:
            entry.acoustic_backend = "model"
        sig = ["original", "video", 100]
        with tempfile.TemporaryDirectory() as folder, patch.object(
            service, "relisten_cache_path", return_value=Path(folder) / "cache.json"
        ), patch.object(service, "relisten_audio_signature", return_value=sig) as audio, patch.object(
            service, "verification_regions", return_value=()
        ), patch("app.application.project_service.build_review_queue", return_value=queue), patch(
            "app.core.bk_asr.relisten_cache.expected_acoustic_backend", side_effect=lambda key: key or "model"
        ):
            with patch("app.application.project_service.atomic_write_json", side_effect=OSError("disk full")):
                self.assertFalse(service.save_relisten_results(valid, mode=rt.QWEN_FAST_MODE, audio_signature=sig))
            self.assertEqual(len(service.pending_export_hallucinations()), 3)
            self.assertEqual(ui.review_service._conflicting_proposals([3]), {3})
            self.assertFalse(service.load_relisten_cache(acoustic_backend="other"))
            audio.return_value = ["original", "changed"]
            self.assertFalse(service.pending_export_hallucinations())
            audio.return_value = sig
            ws.project_generation += 1
            self.assertFalse(service.load_relisten_cache())

    def test_cached_readings_refresh_on_file_spans_backend_and_audio_change(self):
        from app.core.bk_asr import relisten_cache
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        ws = ui.workspace
        ws.subtitle_path = "clip.srt"
        service = ws.project_service
        sig = ["original", "video", 100]
        _, _, cache = weak_rows()
        result = next(iter(cache.values()))
        result.acoustic_backend = "test"
        with tempfile.TemporaryDirectory() as folder, patch.object(
            service, "relisten_cache_path", return_value=Path(folder) / "reads.json"
        ) as path, patch.object(service, "relisten_audio_signature", return_value=sig) as audio, patch.object(
            service, "relisten_verification_spans", return_value=()
        ), patch.object(relisten_cache, "load_relisten_entries", wraps=relisten_cache.load_relisten_entries) as load:
            self.assertEqual(service.save_relisten_results([result], mode=rt.QWEN_FAST_MODE, audio_signature=sig), 1)
            load.reset_mock()
            def read(backend="test", spans=()):
                return service.load_relisten_cache(read_only=True, acoustic_backend=backend, verification_spans=spans)
            self.assertEqual(read(), read())
            self.assertEqual(load.call_count, 1)
            self.assertTrue(next(iter(read(spans=((0, 1100),)).values())).unresolved_verification)
            self.assertFalse(read("foreign"))
            audio.return_value = ["original", "other"]
            self.assertFalse(read())
            audio.return_value = sig
            self.assertTrue(read())
            external = path.return_value.with_suffix(".tmp")
            external.write_text("{}", encoding="utf-8")
            external.replace(path.return_value)
            self.assertFalse(read())

    def test_preflight_uses_language_from_current_evidence_stamp(self):
        ui = SubtitleReviewInterface(review_scope="all")
        self.addCleanup(ui.deleteLater)
        ui.model.update_all(data([row(0)]))
        ws = ui.workspace
        ws.subtitle_path = "clip.srt"
        ws.shadow_report = NS(telemetry={"audio_source": None}, evidence=[], audio_hash="")
        service = ws.project_service
        track = _track()
        track.language = "en"
        with tempfile.TemporaryDirectory() as folder, patch.object(
            service, "relisten_audio_signature", return_value=["original", "audio"]
        ), patch.object(service, "resolve_media_path", return_value="video"), patch(
            "app.application.project_service.project_evidence_path", return_value=(Path(folder) / "asr.json",)
        ) as evidence, patch("app.application.project_service.ASREvidenceTrack.load", return_value=track) as load:
            service.pending_export_hallucinations()
            service.pending_export_hallucinations()
            self.assertEqual(load.call_count, 1)
            track.language = "ja"
            evidence.return_value[0].write_text("changed", encoding="utf-8")
            with self.assertRaises(export.VerificationPending):
                service.pending_export_hallucinations()
            self.assertEqual(load.call_count, 2)

    def test_previous_report_retains_only_pending_ids_across_reopen_and_retry(self):
        rows = [row(i) for i in range(90)]
        for version in ("semantic-v20", "semantic-v21", sem.SEMANTIC_REVIEW_VERSION):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as folder, patch.object(
                sem.app_config, "CACHE_PATH", Path(folder)
            ):
                scope = "project.srt"
                first = sem.scan_subtitles(rows, language=LANG, client=fake())
                payload = sem.serialize_semantic_report(first)
                payload.update(version=version, signature=sem.scan_signature(
                    LANG, first.context_hash, None, scope, version=version)[0])
                changed = [dict(r) for r in rows]
                for i in (2, 30, 50, 75):
                    changed[i]["translated_subtitle"] = "改过了"
                reopened = sem.restore_semantic_report(payload, changed, LANG, None)
                ids = sem.changed_review_ids(reopened, changed, LANG, None, None, scope)
                self.assertTrue(ids)
                self.assertFalse(sem.changed_review_ids(reopened, changed, LANG, None, None, "foreign"))
                self.assertEqual(reopened.scanned + len(ids), 90)
                restored = sem.restore_semantic_report(sem.serialize_semantic_report(reopened), changed, LANG, None)
                self.assertEqual(set(restored.pending_ids), ids)
                sent = []
                def answer(**kwargs):
                    sent.append(json.loads(kwargs["messages"][1]["content"]))
                    return response()
                final = sem.scan_subtitles(changed, language=LANG, client=fake(answer), cache_scope=scope,
                                           previous=restored)
                self.assertEqual({f"s{r[0]-1}" for batch in sent for r in batch["rows"]}, ids)
                self.assertEqual(final.scanned, 90)
                self.assertFalse(final.pending_ids)
                self.assertTrue(any("windows" in batch for batch in sent))
                self.assertEqual(final.cache_hits, 90 - len(ids))

    def test_secondary_transcript_is_not_a_windowed_timing_check(self):
        rows = data([dict(row(0), end_time=15500)])
        ev = ASRVerificationEvidence(
            "alert", segment_id="s0", start_ms=0, end_ms=15500, primary_text="こんにちは", secondary_text="はい。",
            error_category="alignment_anomaly", suspect_type="alignment_anomaly",
            decision="shadow_candidate_alignment", reason_codes=["intra_cue_word_gap"])
        queue = build_review_queue(rows, shadow_report=NS(evidence=[ev], audio_hash=""))
        self.assertEqual(len(plan_audio_checks(queue, rows, {}, {})), 1)
        hit = rt.MultiPassRowResult(0, "1", 0, 15500, "こんにちは")
        self.assertFalse(valid_fast_reading(hit))
        hit.audio_metrics = {"review_windows": [(0, 5000, "はい"), (5000, 11000, ""), (11000, 15500, "")]}
        self.assertTrue(valid_fast_reading(hit))
        hit.audio_metrics["review_windows"].pop(1)
        self.assertFalse(valid_fast_reading(hit))
        hit.audio_metrics["review_windows"] = [(0, 15500, "はい")]
        self.assertFalse(valid_fast_reading(hit))
        hit.start_ms, hit.end_ms = 200, 220
        hit.audio_metrics["review_windows"] = [(0, 1220, "はい")]
        self.assertTrue(valid_fast_reading(hit))
        rows["1"]["review_status"] = "frozen"
        self.assertFalse(plan_audio_checks(queue, rows, {}, {}))

    def test_fused_recognition_card_retains_timing_check_independent_of_badges(self):
        rows = data([dict(row(0), end_time=15500)])
        common = dict(segment_id="s0", start_ms=0, end_ms=15500, primary_text="こんにちは",
                      secondary_text="はい。")
        recognition = ASRVerificationEvidence(
            "r", **common, error_category="recognition_error", suspect_type="hallucination",
            decision="shadow_candidate_recognition_error", reason_codes=["high_no_speech_prob"])
        alignment = ASRVerificationEvidence(
            "a", **common, error_category="alignment_anomaly", suspect_type="alignment_anomaly",
            decision="shadow_candidate_alignment", reason_codes=["intra_cue_word_gap"])
        report = NS(evidence=[recognition, alignment], audio_hash="abc")
        unmerged = build_review_queue(rows, shadow_report=report, deduplicate_asr=False)
        dismissed = {it.dismissal_key for it in unmerged if it.category == "alignment_anomaly"}
        self.assertTrue(dismissed)
        items = build_review_queue(rows, shadow_report=report)
        item, = [it for it in items if it.source == "verifier"]
        self.assertEqual(item.category, "recognition_error")
        item.meta_badges.clear()
        self.assertEqual(plan_audio_checks(items, rows, {}, {}), [(0, "1", 0, 15500, "こんにちは")])
        after = build_review_queue(rows, shadow_report=report, dismissed_ids=dismissed)
        self.assertFalse(plan_audio_checks(after, rows, {}, {}))

    def test_attaching_gap_reading_respects_suppression_and_replaces_obsolete_labels(self):
        for decision, dedup in [("shadow_logged", ""), ("shadow_noise_suppressed", ""),
                                ("shadow_logged", "covered_by_gap_review")]:
            ev = ASRVerificationEvidence(
                "test", start_ms=3000, end_ms=4300, error_category="missing_speech", suspect_type="gap",
                decision=decision, reason_codes=["secondary_not_run"], dedup_status=dedup)
            items = build_review_queue({}, shadow_report=NS(evidence=[ev], audio_hash=""))
            mp = rt.MultiPassRowResult(-1, "gap", 3000, 4300, "", candidates=[rt.MultiPassCandidate("帰りましょう。")])
            attach_gap_readings(items, lambda *_: mp)
            item, = items
            if dedup or decision == "shadow_noise_suppressed":
                self.assertEqual(item.priority, "low")
                self.assertFalse(item.candidate_b_text)
            else:
                self.assertEqual(item.priority, "high")
                self.assertNotIn("未复听", item.title)
                self.assertIn("帰りましょう", item.plain_reason)

    def test_upload_oom_keeps_cpu_input_for_all_blocks_and_propagates_other_errors(self):
        device = type("Device", (), {"type": "cuda"})()
        arch = NS(is_roformer=True, demix=Mock(), override_model_segment_size=False, overlap=2,
                  use_autocast=False, model_run=NS(parameters=lambda: iter([NS(device=device)])),
                  model_data_cfgdict=NS(inference=NS(dim_t=801), model=NS(stft_hop_length=441),
                                        training=NS(target_instrument="Vocals", instruments=["Vocals", "Other"])),
                  _roformer_chunk_starts=lambda *_: [0], overlap_add=Mock(), is_primary_stem_main_target=False)
        mix = NS(strides=(4096, 4), shape=(2, 1024), to=Mock(side_effect=RuntimeError("CUDA out of memory")))
        torch = NS(as_tensor=lambda m, dtype: m, tensor=Mock(), zeros=Mock(), float32="float32",
                   inference_mode=nullcontext, cuda=Mock())
        scipy = ModuleType("scipy")
        scipy.signal = NS(windows=NS(hamming=lambda n: None))
        with patch.dict(sys.modules, {"torch": torch, "scipy": scipy, "scipy.signal": scipy.signal}), patch.object(
            separator, "run_batched_roformer_chunks", return_value=2
        ) as batch:
            separator.install_batched_roformer_demix(NS(model_instance=arch), batch_size=2)
            torch.zeros.return_value.__iter__ = Mock(side_effect=lambda: iter([Mock()]))
            for _ in range(2):
                arch.demix(mix)
            self.assertEqual(mix.to.call_count, 1)
            self.assertEqual(batch.call_count, 2)
            self.assertTrue(all(c.args[1] is mix for c in batch.call_args_list))
            self.assertEqual(arch.jimaku_stats["oom_backoffs"], 0)
            self.assertTrue(arch.jimaku_stats["block_upload_fallback"])
            separator.install_batched_roformer_demix(NS(model_instance=arch), batch_size=2)
            mix.to.side_effect = RuntimeError("invalid CUDA device")
            with self.assertRaisesRegex(RuntimeError, "invalid CUDA"):
                arch.demix(mix)
