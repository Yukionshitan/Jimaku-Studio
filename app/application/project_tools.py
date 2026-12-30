"""User-initiated actions on a media project and its verified glossary."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from PyQt5.QtCore import QFile

from app.common.config import cfg
from app.core.bk_asr.vocal_separator import cached_dialogue_track
from app.core.subtitle_processor.translation_context import (
    GlossaryEntry, ProjectTranslationContext, normalize_glossary_language,
)
from app.core.subtitle_processor.translation_state import (
    ProjectTranslationState, StateConflictError, atomic_write_json, project_file_lock, saved_input_identity,
)
from app.core.task_factory import TaskFactory


def review_sources(media):
    """Offer only this media's raw/OCR inputs, never a similarly named export."""
    video = Path(media)
    if not video.is_file():
        return []
    folder = TaskFactory.work_project_dir(str(video)) / "subtitle"
    if not folder.is_dir():
        return []
    pattern = re.compile(re.escape(video.stem) + r"\.(?:raw|ocr)(?: \(\d+\))?\.srt", re.I)
    return sorted((p for p in folder.iterdir() if pattern.fullmatch(p.name) and p.is_file()),
                  key=lambda p: p.stat().st_mtime_ns, reverse=True)


_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


@dataclass(frozen=True)
class DeliveredTrack:
    media: str | None
    source: Path
    state_file: Path
    track: Path
    revision: int
    stamp: tuple
    delivery: tuple
    delivery_present: bool = True

    @property
    def size(self):
        return self.stamp[0]

    def recycle(self):
        # Revalidate both the delivery and the separator stamp after the dialog.
        if (not self.state_file.is_file() or not self.track.is_file()
                or self.track.resolve() != self.track
                or self.state_file.resolve().parent != self.track.parent.parent):
            raise ValueError("工程或人声轨已移走，请重新检查")
        with project_file_lock(self.state_file), project_file_lock(self.track.with_name("tracks.json")):
            if _verify_track(self.source, self.media, allow_moved_output=not self.delivery_present) != self:
                raise ValueError("工程或人声轨已变化，请重新检查")
            if not QFile(str(self.track)).moveToTrash():
                raise OSError("无法移入回收站，已取消清理")


def delivered_track(media):
    sources = review_sources(media)
    raw = next((p for p in sources if p.name.casefold() == f"{Path(media).stem}.raw.srt".casefold()), None)
    if not raw:
        raise ValueError("未找到语音转录工程")
    return _verify_track(raw, str(media))


def _is_published_record(record: dict, project: Path, root: Path) -> bool:
    status = record.get("status")
    if status == "published":
        return True
    if status is not None:
        return False
    # Legacy projects created before status="published"/"draft" existed only
    # count as published when the recorded output is outside the work directory.
    output = record.get("output_path")
    if not isinstance(output, str) or not output:
        return False
    try:
        resolved = Path(output).resolve()
    except OSError:
        return False
    return root not in resolved.parents and project.resolve() not in resolved.parents


def _verify_track(raw, media=None, *, allow_moved_output: bool = False):
    project = raw.parent.parent
    root = Path(cfg.work_dir.value).resolve()
    expected = root / project.name / "audio" / "dialogue_16k.wav"
    if (project.resolve() != root / project.name or raw.resolve() != project.resolve() / "subtitle" / raw.name
            or expected.resolve() != expected or expected.is_symlink() or not expected.is_file()
            or expected.with_name("tracks.json").resolve() != expected.with_name("tracks.json")
            or list(raw.parent.glob("*.raw.srt")) != [raw]
            or any((project / "review_drafts").glob("*.json"))):
        raise ValueError("工程路径不明确或仍有审校草稿，保留人声轨")
    identity = saved_input_identity(raw)
    if not identity or (media and (not Path(media).is_file() or TaskFactory.work_project_dir(media) != project)):
        raise ValueError("无法核实原始字幕与工程的关联")
    state, path = ProjectTranslationState.load(str(raw), media)
    record = state.reviewed_subtitle
    output_str = record.get("output_path") if isinstance(record, dict) else None
    source_sha = record.get("source_sha256") if isinstance(record, dict) else None
    output_sha = record.get("output_sha256") if isinstance(record, dict) else None
    if (state.recovered_from_backup or not path.is_file() or path.resolve() != project.resolve() / path.name
            or (state.project_id, state.project_label, state.media_fingerprint) != identity
            or not isinstance(record, dict) or not _is_published_record(record, project, root)
            or not isinstance(output_str, str) or not output_str
            or not isinstance(source_sha, str) or not _SHA256_RE.fullmatch(source_sha)
            or not isinstance(output_sha, str) or not _SHA256_RE.fullmatch(output_sha)
            or Path(output_str).resolve() in (raw.resolve(), expected)):
        raise ValueError("未能核实当前字幕已交付，保留人声轨")
    if hashlib.sha256(raw.read_bytes()).hexdigest() != source_sha:
        raise ValueError("原始字幕与交付记录不匹配，保留人声轨")
    output_path = Path(output_str)
    delivery_present = output_path.is_file()
    if delivery_present:
        if hashlib.sha256(output_path.read_bytes()).hexdigest() != output_sha:
            raise ValueError("未能核实当前字幕已交付，保留人声轨")
    elif not allow_moved_output or output_path.exists() or output_path.is_symlink():
        raise ValueError("未能核实当前字幕已交付，保留人声轨")
    track = cached_dialogue_track(expected.parent, state.media_fingerprint)
    if track != expected:
        raise ValueError("未找到与该视频匹配的工程人声轨")
    stat = track.stat()
    return DeliveredTrack(media, raw, path, track, state.state_revision,
                          (stat.st_size, stat.st_mtime_ns, stat.st_ino),
                          (source_sha, output_str, output_sha),
                          delivery_present=delivery_present)


def scan_delivered_tracks():
    """Read only. A moved video is optional if the saved project identity is intact."""
    root = Path(cfg.work_dir.value).resolve()
    approved = []
    found = 0
    for project in root.iterdir():
        try:
            if (not project.is_dir() or project.resolve() != project
                    or not (project / "audio" / "dialogue_16k.wav").is_file()):
                continue
            found += 1
            raw = next((project / "subtitle").glob("*.raw.srt"), None)
            if raw:
                approved.append(_verify_track(raw, allow_moved_output=True))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, StateConflictError):
            # One unreadable or incomplete project cannot prevent checking the others.
            continue
    return sorted(approved, key=lambda item: (not item.delivery_present, -item.size)), found


def save_series_template(context, language, path):
    entries = context.verified_glossary(language) if context else []
    if not entries:
        raise ValueError("当前语言没有已确认且已启用的术语")
    atomic_write_json(Path(path), {
        "format": "series-glossary-v1", "target_language": normalize_glossary_language(language),
        "glossary": [entry.to_dict() for entry in entries],
    })
    return len(entries)


def load_series_template(path, language):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("format") != "series-glossary-v1":
        raise ValueError("请使用审校页导出的系列术语表")
    return validated_series_template(data, language)


def validated_series_template(data, language):
    if (not isinstance(data, dict) or not normalize_glossary_language(language)
            or data.get("target_language") != normalize_glossary_language(language)):
        raise ValueError("系列术语表与当前翻译语言不同")
    items = data.get("glossary")
    if not isinstance(items, list) or not items or not all(isinstance(item, dict) for item in items):
        raise ValueError("系列术语表为空或无效")
    entries = [GlossaryEntry.from_dict(item) for item in items]
    if any(not e or not e.enabled or e.status != "user_verified" for e in entries):
        raise ValueError("系列术语表只能包含已确认且已启用的术语")
    return {"target_language": data["target_language"], "glossary": [e.to_dict() for e in entries]}


def apply_series_template(template, source, media, language):
    context, path = ProjectTranslationContext.load(str(source), str(media) if media else None)
    return context.merge_series_template(template, language, path)
