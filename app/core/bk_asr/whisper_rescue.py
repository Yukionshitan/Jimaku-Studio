"""Budgeted Japanese gap recovery in the already loaded CT2 worker.

Never lower the primary VAD threshold. Search only untranscribed intervals,
and keep uncertain decodes separate from the subtitle and raw word stream.
"""
from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata

RECOVERY_VERSION = "ja-gap-v2"
_FRAME_MS = 96  # Silero v4, 1536 samples at 16 kHz
_FILLER = re.compile(r"[あぁえぇおぉんうぅはぁっふー]+$")
_OUTRO = re.compile(r"ご視聴|チャンネル登録|字幕制作|おやすみなさい|お疲れ様でした|ありがとうございました")


def plan_windows(segments, probabilities, levels, duration_ms):
    """Rank sustained, modulated activity relative to each gap's local floor."""
    import numpy as np

    if len(probabilities) != len(levels) or not len(levels):
        return []
    p = np.asarray(probabilities)
    occupied = sorted((round(s["start"] * 1000), round(s["end"] * 1000)) for s in segments)
    left = 0
    candidates = []
    for right, end in [*occupied, (duration_ms, duration_ms)]:
        gap_start = left
        left = max(left, end)
        if right - gap_start < 2400:
            continue
        i, j = math.ceil((gap_start + 240) / _FRAME_MS), (right - 240) // _FRAME_MS
        x, y = p[i:j], np.asarray(levels[i:j])
        if len(y) < 9:
            continue
        floor = float(np.percentile(y, 18))
        active = np.flatnonzero((y > max(-62, min(-39, floor + 3))) & (x > .075))
        if len(active) < 9:
            continue
        for group in np.split(active, np.flatnonzero(np.diff(active) > 8) + 1):
            if len(group) < 9 or max(x[group]) < .18:
                continue
            start, stop = int(group[0]), int(group[-1]) + 1
            if np.ptp(y[start:stop]) < 6:
                continue
            # For sustained noise or music, probe only the strongest short run.
            if stop - start > 104:
                strength = np.where((x[start:stop] > .075) & (y[start:stop] > floor + 3),
                                    np.minimum(.5, x[start:stop]), 0)
                start += int(np.argmax(np.convolve(strength, np.ones(104), mode="valid")))
                stop = start + 104
                group = group[(group >= start) & (group < stop)]
                if len(group) < 9:
                    continue
            a, b = (i + start) * _FRAME_MS, (i + stop) * _FRAME_MS
            score = min(len(group), 60) * min(1.0, (float(y[group].mean()) - floor) / 9)
            if a - gap_start < 500 or right - b < 500:
                score *= .75
            if score > 0:
                candidates.append((score, max(gap_start + 120, a - 400), min(right - 120, b + 400)))
    # Bound both the number of CT2 decoder calls and total audio per film.
    limit = min(48, math.ceil(duration_ms / 70000))
    remaining = min(360000, max(10000, duration_ms // 8))
    windows = []
    for _, a, b in sorted(candidates, reverse=True):
        if len(windows) >= limit:
            break
        if b - a > remaining or any(a < d and c < b for c, d in windows):
            continue
        windows.append((a, b))
        remaining -= b - a
    return sorted(windows)


def _key(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[\s。、！？!?…,.・]+", "", text)


def _reading(seg, a, b):
    """Reject uncertain timing, obvious silence completions and repetition."""
    text = _key(seg["text"])
    words = seg.get("words") or []
    if (not 2 <= len(text) <= 20 or not re.search(r"[ぁ-んァ-ヶ一-龯]", text)
            or _FILLER.fullmatch(text) or _OUTRO.search(text) or re.search(r"(.{1,5})\1\1", text)
            or not words or _key("".join(w["word"] for w in words)) != text
            or not (seg["no_speech_prob"] <= .75 and seg["avg_logprob"] >= -1.1)):
        return None
    start, end = round(seg["start"] * 1000), round(seg["end"] * 1000)
    if not (a <= start < end <= b and 320 <= end - start <= 4800):
        return None
    previous = start
    for w in words:
        s, e = round(w["start"] * 1000), round(w["end"] * 1000)
        if not previous <= s <= e <= end or not 0 <= w["probability"] <= 1:
            return None
        previous = e
    mean = sum(w["probability"] for w in words) / len(words)
    if mean < .40:
        return None
    strong = (mean >= .59 and words[0]["probability"] >= .25
              and seg["no_speech_prob"] <= .6 and seg["avg_logprob"] >= -.75
              and len(words) >= 2 and all(0 < w["end"] - w["start"] <= 1.6 for w in words))
    return dict(start_ms=start, end_ms=end, key=text, strong=strong, segment=seg, confidence=mean)


def _audible_tail(pcm, end_ms, limit_ms):
    """Allow a brief display hold only while the last syllable is still audible."""
    import numpy as np

    frame = 640  # 40 ms
    stop = min(end_ms + 200, limit_ms)
    samples = pcm[end_ms * 16:stop * 16]
    prev = pcm[max(0, end_ms - 200) * 16:end_ms * 16]
    if not len(prev):
        return end_ms
    floor = max(1e-6, float(np.mean(prev ** 2)) * .1)
    for i in range(0, len(samples) - frame + 1, frame):
        if np.mean(samples[i:i + frame] ** 2) < floor:
            break
        end_ms += 40
    return end_ms


def recover(segments, pcm, probabilities, decode):
    """Two independent cuts, one optional narrow confirmation pass. No primary edits."""
    import numpy as np

    n = len(pcm) // 1536
    frames = pcm[:n * 1536].reshape(-1, 1536)
    levels = 10 * np.log10(1.e-12 + np.einsum("ij,ij->i", frames, frames) / 1536)
    windows = plan_windows(segments, probabilities[:n], levels, len(pcm) // 16)
    stats = dict(windows=len(windows), audio_ms=sum(b - a for a, b in windows),
                 confirmations=0, inserted=0, pending=0)
    if not windows:
        return segments, [], stats
    readings = []
    for seg in decode(windows):
        for a, b in windows:
            if a <= seg["start"] * 1000 < b:
                row = _reading(seg, a, b)
                if not row:
                    break
                # Activity elsewhere in a long window is insufficient evidence.
                left = row["start_ms"] // _FRAME_MS
                right = math.ceil(row["end_ms"] / _FRAME_MS)
                speech = np.asarray(probabilities[left:right])[:len(levels[left:right])]
                active = (speech > .075) & (levels[left:right] > -62)
                if np.count_nonzero(active) < max(2, math.ceil(len(speech) * .20)):
                    break
                if not any(_key(s["text"]) == row["key"] and
                           s["start"] * 1000 < b + 1000 and s["end"] * 1000 > a - 1000
                           for s in segments):
                    readings.append((a, b, row))
                break
    # Never guess which utterance belongs to a clip with several competing readings.
    counts = Counter(a for a, _, _ in readings)
    singles = [(a, b, r) for a, b, r in readings if counts[a] == 1]
    confirm = [(a + 320, b - 320) for a, b, r in singles if r["strong"] and b - a > 1400]
    stats["confirmations"] = len(confirm)
    checks = []
    if confirm:
        for seg in decode(confirm):
            for a, b in confirm:
                if a <= seg["start"] * 1000 < b:
                    row = _reading(seg, a, b)
                    if row:
                        checks.append(row)
                    break
    added, records = [], []
    for a, b, row in singles:
        s, e = row["start_ms"], row["end_ms"]
        matches = [v for v in checks if a <= v["start_ms"] < b]
        accepted = (row["strong"] and len(matches) == 1 and matches[0]["strong"]
                    and matches[0]["key"] == row["key"]
                    and min(e, matches[0]["end_ms"]) - max(s, matches[0]["start_ms"]) >= (e - s) * .5
                    and abs(matches[0]["start_ms"] - s) <= 500
                    and abs(matches[0]["end_ms"] - e) <= 350)
        if accepted:
            added.append(row["segment"])
        elif e - s > 3000:
            continue
        records.append(dict(kind="whisper_gap_recovery", start_ms=s, end_ms=e,
                            decision="recovered" if accepted else "review_gap",
                            text=row["segment"]["text"], probability=round(row["confidence"], 4)))
        if accepted:
            records[-1]["display_end_ms"] = _audible_tail(pcm, e, b)
    stats.update(inserted=len(added), pending=len(records) - len(added))
    if not added:
        return segments, records, stats
    combined = sorted([*segments, *added], key=lambda s: s["start"])
    return [dict(seg, id=i) for i, seg in enumerate(combined, 1)], records, stats
