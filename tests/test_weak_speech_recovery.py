"""Offline regression cases for local re-decode and deferred Qwen review."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isolated_app_data  # noqa: F401
from app.core.bk_asr.asr_evidence import (
    ASREvidenceTrack, DerivedVerificationEvidence, RawASREvidence, RawWordEvidence,
    SubtitleCueProjection, SubtitleProjectionEvidence, TIMING_ORIGIN_REAL_WORD,
)
from app.core.bk_asr.asr_verifier import ASRVerifier, ASRVerifierReport, SecondaryVerificationResult
from app.core.bk_asr.whisper_rescue import _reading
from app.core.bk_asr import whisper_gpu_worker as worker


def _track():
    words = tuple(RawWordEvidence(f"w{i}", 0, w, i*250, i*250+250, p, TIMING_ORIGIN_REAL_WORD)
                  for i, (w, p) in enumerate(zip("忘れたよ", [.15, .95, .22, .85])))
    ids = [w.word_id for w in words]
    cue = SubtitleCueProjection(1, 0, 1000, "忘れたよ", "s1", TIMING_ORIGIN_REAL_WORD,
                                "exact_word_mapped", ids)
    return ASREvidenceTrack(
        "weak", language="ja", audio_duration_ms=8000, timing_origin=TIMING_ORIGIN_REAL_WORD,
        raw_evidence=RawASREvidence(words=words),
        derived_verification=DerivedVerificationEvidence(
            effective_word_ids=ids, decisions=[dict(kind="whisper_gap_recovery", decision="review_gap",
                                                    start_ms=3500, end_ms=4700, text="別の候補")]),
        subtitle_projection=SubtitleProjectionEvidence(cues=[cue]),
    )


class WeakSpeechTests(unittest.TestCase):
    def test_uncertain_gap_and_low_words_share_one_independent_batch(self):
        track = _track()
        before = copy.deepcopy(track.to_dict())
        calls = []

        def verify(candidates, path, config):
            calls.append((candidates, path))
            return {c.candidate_id: SecondaryVerificationResult(
                c.candidate_id, secondary_text="まって" if not c.primary_text else "忘れたよ",
                reading_similarity=None if not c.primary_text else 1.0) for c in candidates}

        report = ASRVerifier(secondary_fn=verify).run_shadow(
            track, secondary_media_path="original.mp4", targeted_only=True)
        self.assertEqual(len(calls), 1)
        rows, media = calls[0]
        self.assertEqual(media, Path("original.mp4"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(c.primary_text for c in rows), ["", "忘れたよ"])
        self.assertEqual(report.telemetry["secondary_pending"], 0)
        self.assertIn("shadow_candidate_missing", [e.decision for e in report.evidence])
        self.assertIn("shadow_confirmed_ok", [e.decision for e in report.evidence])
        self.assertEqual(track.to_dict(), before)
        digest = ASRVerifierReport.input_digest(track)
        track.derived_verification.decisions.clear()
        self.assertNotEqual(digest, ASRVerifierReport.input_digest(track))

    def test_high_similarity_does_not_clear_a_disputed_weak_word(self):
        def verify(candidates, path, config):
            return {c.candidate_id: SecondaryVerificationResult(
                c.candidate_id, secondary_text="忘れたね", reading_similarity=.85)
                for c in candidates if c.primary_text}

        report = ASRVerifier(secondary_fn=verify).run_shadow(
            _track(), secondary_media_path="original.mp4", targeted_only=True)
        cue, = [e for e in report.evidence if e.primary_text]
        self.assertEqual(cue.decision, "shadow_candidate_recognition_error")
        self.assertEqual(cue.suspect_type, "disagreement")

    def test_project_reuses_successful_original_track_and_retries_only_missing_clips(self):
        from app.application.project_service import ProjectService
        from app.core.bk_asr.asr_evidence import project_evidence_path
        from app.core.bk_asr.audio_clips import AudioSource
        import tempfile

        calls = []
        def verify(candidates, path, config):
            calls.append([c.candidate_id for c in candidates])
            pending = candidates[:1] if len(calls) == 1 else candidates
            return {c.candidate_id: SecondaryVerificationResult(c.candidate_id, secondary_text="確認済み")
                    for c in pending}

        with tempfile.TemporaryDirectory() as d:
            sub = str(Path(d) / "source.srt")
            Path(sub).write_text("1\\n00:00:00,000 --> 00:00:01,000\\n忘れたよ\\n", encoding="utf-8")
            media = Path(d) / "media.mp4"
            media.write_bytes(b"video")
            _track().save(project_evidence_path(sub)[0])
            source = AudioSource(str(media), "original", "raw")
            with patch("app.application.project_service.resolve_project_audio", return_value=source), \
                    patch("app.application.project_service.ASRVerifier", return_value=ASRVerifier(secondary_fn=verify)):
                first, retry, reused = [ProjectService.compute_shadow_verifier(sub, None).report for _ in range(3)]
                self.assertEqual([r.telemetry["secondary_pending"] for r in (first, retry, reused)], [1,0,0])
                self.assertEqual(calls[1:], [calls[0][1:]])
                media.write_bytes(b"rebound video")
                ProjectService.compute_shadow_verifier(sub, None)
                self.assertEqual(calls[2], calls[0])

    def test_repaired_or_occupied_gaps_are_not_requeued(self):
        track = _track()
        item = track.derived_verification.decisions[0]
        for changes in (dict(start_ms=100, end_ms=700), dict(end_ms=12000),
                        dict(decision="recovered"), dict(start_ms=-5), dict(start_ms=None)):
            track.derived_verification.decisions[:] = [dict(item, **changes)]
            report = ASRVerifier().run_shadow(track, run_secondary=False)
            self.assertFalse(any("whisper_gap_review" in e.reason_codes for e in report.evidence))

    def test_weak_review_budget_and_unanswered_are_preserved(self):
        track = _track()
        item = track.derived_verification.decisions[0]
        track.derived_verification.decisions[:] = [
            dict(item, start_ms=t, end_ms=t+500) for t in range(1500, 7000, 1000)]
        report = ASRVerifier(secondary_fn=lambda *_: {}).run_shadow(
            track, secondary_media_path="original.mp4", targeted_only=True)
        self.assertEqual(report.telemetry["secondary_pending"], 2)
        self.assertEqual(report.telemetry["weak_speech_targets"], 2)

    def test_silence_stems_fillers_invalid_words_and_high_no_speech_rejected(self):
        for text, p, end in [("ご視聴ありがとうございました", .1, 2), ("あああ", .1, 2),
                             ("おやすみなさい", .1, 2), ("大丈夫", .88, 2), ("大丈夫", .1, 2.4)]:
            sample = dict(text=text, start=1, end=2, no_speech_prob=p, avg_logprob=-.2,
                          words=[dict(word=text, probability=.95, start=1, end=end)])
            self.assertIsNone(_reading(sample, 500, 2500))

    def test_recovery_not_enabled_for_explicit_non_japanese(self):
        from scripts.benchmark_asr_matrix import BUILTIN_VARIANTS, build_variant_config
        self.assertFalse(build_variant_config(BUILTIN_VARIANTS["whisper-v3-batched"]).faster_whisper_recover_weak_speech)
        self.assertTrue(build_variant_config(BUILTIN_VARIANTS["whisper-v3-recovery"]).faster_whisper_recover_weak_speech)
        from app.core.bk_asr.faster_whisper import FasterWhisperASR
        from types import SimpleNamespace
        info = SimpleNamespace(supports=lambda flag: True, help_text="--output_format [{", fingerprint="testing")
        import tempfile
        with tempfile.TemporaryDirectory() as d, patch("app.core.bk_asr.base.CacheManager"), \
                patch("app.core.bk_asr.faster_whisper.inspect_program", return_value=info), \
                patch.object(FasterWhisperASR, "_resolve_ct2_worker_spec", return_value=("gpu", "model", "vad")):
            path = Path(d) / "sample.wav"
            path.write_bytes(b"test")
            def make(language, enabled):
                return FasterWhisperASR(str(path), sys.executable, "large-v3", d, language=language,
                                        recover_weak_speech=enabled, hallucination_filter={"enabled": True})
            self.assertFalse(make("en", True).recover_weak_speech)
            self.assertTrue(make("ja", True).recover_weak_speech)
            self.assertNotEqual(make("ja", True)._get_key(), make("ja", False)._get_key())

    def test_worker_numpy_planning_and_confirmation_offline(self):
        # Desktop has no NumPy. Exercise the real worker dependency in its own process.
        runtime = Path(__file__).resolve().parents[1] / "runtime-gpu" / "python.exe"
        if not runtime.is_file():
            self.skipTest("requires the bundled worker runtime")
        script = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import whisper_rescue as r
pcm = np.zeros(16000*15, dtype='float32')
scores = np.zeros(160)
calls = []
def decode(windows):
    calls.append(windows)
    text = '戻る' if len(calls) == 1 or agree else '帰る'
    return [dict(start=4, end=5, text=text, avg_logprob=-.4, no_speech_prob=.25,
                 words=[dict(start=4+i*.5, end=4.5+i*.5, word=ch, probability=.9)
                        for i, ch in enumerate(text)])]
assert r.recover([],pcm,scores,decode)[0] == [] and not calls
pcm[16000*3:16000*7] = .04
pcm[16000*3:16000*7:5] = .08
for i in range(34,70,3):
    pcm[1536*i:1536*(i+1)] *= .20
scores[32:72] = .28
original=[dict(start=0,end=1,text='別の声',id=1)]
for agree in (False,True):
    calls.clear()
    out,decisions,stats=r.recover(original,pcm,scores,decode)
    assert len(calls)==2 and calls[0]!=calls[1]
    assert len(out)==1+int(agree) and len(original)==1
    assert decisions[0]['decision']==('recovered' if agree else 'review_gap')
    if agree:
        assert out[1]['words'][-1]['end']==5
        assert 5000<=decisions[0]['display_end_ms']<=5200
calls.clear()
muted = pcm.copy()
muted[16000*4:16000*5] = 0
assert not r.recover(original,muted,scores,decode)[1]
calls.clear()
assert not r.recover([dict(start=0,end=14,text='発話済み')],pcm,scores,decode)[1] and not calls
"""
        result = subprocess.run([str(runtime), "-B", "-s", "-X", "utf8", "-c", script,
                                 str(Path(worker.__file__).parent)], capture_output=True, text=True,
                                encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
