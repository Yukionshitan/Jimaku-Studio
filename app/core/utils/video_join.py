"""Inspect, concatenate and verify local video parts using the bundled FFmpeg."""
import os
import re
import subprocess
import tempfile
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from app.config import BIN_PATH
from app.core.utils.cancellation import check_cancelled, run_process, start_process
from app.core.utils.video_utils import _nvenc_available, _publish_video

_FFMPEG = [str(BIN_PATH / "ffmpeg.exe"), "-hide_banner", "-nostdin", "-nostats"]
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
Progress = Callable[[int, str], None]


class DirectJoinError(RuntimeError):
    """The media or muxer failed the direct path. A transcode can be offered."""


def natural_key(path: Path):
    return [int(s) if i % 2 else s for i, s in enumerate(re.split(r"([0-9]+)", path.name.casefold()))]


def default_output(paths: Sequence[Path]) -> Path:
    first = paths[0]
    prefix = os.path.commonprefix([p.stem for p in paths])
    if len(paths) > 1:
        prefix = re.sub(r"(?i)(?:part|disc|cd|pt|分段|第)?[\s._(\-]*\d*$", "", prefix)
    stem = prefix.rstrip(" ._-(") or first.stem
    suffix = ".mp4" if first.suffix.lower() in {".mp4", ".m4v", ".mov", ".ts", ".m2ts"} else ".mkv"
    return first.with_name(f"{stem}_合并{suffix}")


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@dataclass(frozen=True)
class Clip:
    path: Path
    stamp: tuple[int, int]
    duration: float
    width: int
    height: int
    fps: float
    video: str
    audio: tuple[str, ...]
    sample_rates: tuple[int, ...]
    signature: tuple
    extra_tracks: bool
    rotation: int
    duration_override: bool


def probe_clip(path: Path) -> Clip:
    """framehash exposes codec initialization bytes and time bases without ffprobe."""
    path = path.absolute()
    stamp = _stamp(path)
    result = run_process(
        [*_FFMPEG, "-i", str(path), "-map", "0:V:0", "-map", "0:a?",
         "-c", "copy", "-t", "0", "-f", "framehash", "-"],
        capture_output=True, timeout=30, creationflags=_FLAGS,
        text=True, encoding="utf-8", errors="replace",
    )
    info = result.stderr.split("Stream mapping:", 1)[0]
    duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)(?:, start: (-?[\d.]+))?", info)
    dims = re.search(r"^#dimensions 0: (\d+)x(\d+)", result.stdout, re.M)
    codecs = re.findall(r"^#codec_id \d+: (\S+)", result.stdout, re.M)
    if result.returncode or not dims or not codecs or not duration:
        raise ValueError(f"{path.name} 无法读取视频画面或时长\n{result.stderr[-600:]}")
    h, m, s, start = duration.groups()
    seconds = int(h) * 3600 + int(m) * 60 + float(s)
    # Matroska segments cut without resetting timestamps can report the
    # absolute end time. MP4 and transport streams report the span directly.
    offset = float(start or 0)
    duration_override = "Input #0, matroska,webm," in info and 0 < offset < seconds
    if duration_override:
        seconds -= offset
    if seconds <= 0:
        raise ValueError(f"{path.name} 没有有效的播放时长")
    width, height = map(int, dims.groups())
    rotation = re.search(r"rotation of (-?[\d.]+)", info)
    angle = round(float(rotation[1])) % 360 if rotation else 0
    if angle in (90, 270):
        width, height = height, width
    video_line = next(
        (line for line in info.splitlines() if "Video:" in line and "(attached pic)" not in line),
        "",
    )
    rate = re.search(r"Video: .*?, ([\d.]+) (?:fps|tbr)\b", video_line or info)
    fps = float(rate[1]) if rate else 0
    # The concat demuxer matches streams by position, before output mapping.
    layout = tuple(re.findall(r"^\s*Stream #0:\d+[^:]*: (\w+):", info, re.M))
    headers = tuple(line for line in result.stdout.splitlines() if line.startswith("#"))
    rates = tuple(map(int, re.findall(r"^#sample_rate \d+: (\d+)", result.stdout, re.M)))
    return Clip(path, stamp, seconds, width, height, fps, codecs[0], tuple(codecs[1:]),
                rates, (layout, headers), len(layout) > len(codecs), angle, duration_override)


def transcode_reason(clips: Sequence[Clip], suffix: str) -> str:
    first = clips[0]
    for index, clip in enumerate(clips[1:], 2):
        reason = ""
        if (clip.width, clip.height) != (first.width, first.height):
            reason = "分辨率"
        elif clip.rotation != first.rotation:
            reason = "画面旋转方向"
        elif clip.video != first.video:
            reason = "视频编码"
        elif abs(clip.fps - first.fps) > 0.01:
            reason = "帧率"
        elif clip.audio != first.audio:
            reason = "音轨数量或编码"
        elif clip.signature != first.signature:
            reason = "轨道顺序、编码参数或时间基"
        if reason:
            return f"第 {index} 段与第 1 段的{reason}不同"
    if suffix.lower() == ".mp4" and (
        first.video not in {"h264", "hevc", "av1", "vp9", "mpeg4"}
        or any(a not in {"aac", "ac3", "eac3", "mp3", "alac", "opus"} for a in first.audio)
    ):
        return "原始编码不适合直接封装为 MP4，可改存为 MKV"
    return ""


def _copy_args(clips: Sequence[Clip], folder: Path) -> list[str]:
    listing = folder / "parts.ffconcat"
    with listing.open("w", encoding="utf-8", newline="\n") as out:
        out.write("ffconcat version 1.0\n")
        for clip in clips:
            name = clip.path.as_posix()
            if "\n" in name or "\r" in name:
                raise ValueError("视频文件路径不能包含换行符")
            out.write("file '" + name.replace("'", "'\\''") + "'\n")
            if clip.duration_override:
                out.write(f"duration {clip.duration:.6f}\n")
    return ["-f", "concat", "-safe", "0", "-i", str(listing),
            "-map", "0:V:0", "-map", "0:a?", "-c", "copy"]


def _transcode_args(clips: Sequence[Clip], folder: Path, gpu: bool) -> tuple[list[str], str]:
    first = clips[0]
    width, height = first.width // 2 * 2, first.height // 2 * 2
    rate = first.fps or 30
    fps = {23.98: "24000/1001", 29.97: "30000/1001", 59.94: "60000/1001"}.get(rate, str(rate))
    with_audio = any(c.audio for c in clips)
    inputs, filters, pads = [], [], []
    for i, part in enumerate(clips):
        # Complex filter outputs can inherit the first input's display matrix
        # even after autorotation. Rotate the pixels exactly once instead.
        rotate = ""
        if part.rotation:
            inputs.extend(["-display_rotation:V:0", "0"])
            rotate = {90: "transpose=cclock,", 180: "hflip,vflip,", 270: "transpose=clock,"}.get(
                part.rotation, f"rotate=-{part.rotation}*PI/180,"
            )
        inputs.extend(["-threads", "2", "-i", str(part.path)])
        # Normalize the display aspect ratio before fitting into the first frame.
        filters.append(
            f"[{i}:V:0]{rotate}scale=w='if(gt(dar,{width}/{height}),{width},max(2,trunc({height}*dar/2)*2))':"
            f"h='if(gt(dar,{width}/{height}),max(2,trunc({width}/dar/2)*2),{height})',"
            f"setsar=1,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,format=yuv420p,"
            # Pad the last frame up to the container span so audio-longer clips
            # stay in A/V sync across cuts; trim caps the exact segment length.
            f"tpad=stop_mode=clone:stop_duration={part.duration:.6f},fps={fps}:start_time=0,"
            f"trim=duration={part.duration:.6f}[v{i}]"
        )
        pads.append(f"[v{i}]")
        if with_audio:
            source = (f"[{i}:a:0]aresample=48000:async=1:first_pts=0,"
                      "aformat=channel_layouts=stereo,apad" if part.audio
                      else "anullsrc=r=48000:cl=stereo")
            filters.append(f"{source},atrim=duration={part.duration:.3f},asetpts=PTS-STARTPTS[a{i}]")
            pads.append(f"[a{i}]")
    filters.append("".join(pads) + f"concat=n={len(clips)}:v=1:a={int(with_audio)}[v]"
                   + ("[a]" if with_audio else ""))
    script = folder / "filters.txt"
    script.write_text(";\n".join(filters), encoding="ascii")
    args = inputs + ["-filter_complex_script", str(script), "-map", "[v]"]
    if with_audio:
        args.extend(["-map", "[a]", "-c:a", "aac", "-b:a", "192k"])
    if gpu and _nvenc_available("h264_nvenc", width, height, ffmpeg=_FFMPEG[0]):
        return args + ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-b:v", "0"], "NVENC"
    return args + ["-c:v", "libx264", "-preset", "fast", "-crf", "18"], "CPU"


_ERROR_LINE = re.compile(r"^(?:\[[^\]]+\]\s+)?\[(?:error|fatal)\]")


def _audio_timebase(clip: Clip, stream_index: int, sample_rate: int, suffix: str) -> int:
    if suffix == ".mkv":
        return 1000
    prefix = f"#tb {stream_index}: "
    for header in clip.signature[1]:
        if header.startswith(prefix):
            num, sep, den = header[len(prefix):].strip().partition("/")
            if sep and num == "1" and den.isdigit():
                return max(sample_rate, int(den))
    return sample_rate


def _render(args: list[str], staged: Path, clips: Sequence[Clip], status: str, progress: Progress,
            *, transcode: bool):
    # AAC priming (including 2048-sample HE-AAC) can overlap the preceding
    # packet at a cut. Allow at most one ~50 ms packet per cut/track, never a
    # video timestamp jump or large reset.
    duration = sum(c.duration for c in clips)
    tracks = zip(clips[0].audio, clips[0].sample_rates)
    priming = {
        str(i): _audio_timebase(clips[0], i, rate, staged.suffix) // 20
        for i, (codec, rate) in enumerate(tracks, 1) if codec == "aac" and not transcode
    }
    corrections = Counter()
    command = [*_FFMPEG, "-loglevel", "level+warning", *([] if priming else ["-xerror"]),
               "-abort_on", "empty_output_stream",
               "-progress", "pipe:1", *args, "-map_chapters", "-1", str(staged)]
    process = start_process(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", creationflags=_FLAGS)
    messages = deque(maxlen=10)
    try:
        for line in process.stdout:
            check_cancelled()
            if _ERROR_LINE.match(line):
                raise RuntimeError(f"FFmpeg 拼接失败\n{line.strip()}")
            if "Non-monotonic DTS" in line:
                jump = re.search(r"aost#0:(\d+)/copy .*previous: (-?\d+), current: (-?\d+)", line)
                if (not jump or jump[1] not in priming
                        or corrections[jump[1]] >= len(clips) - 1
                        or int(jump[2]) - int(jump[3]) > priming[jump[1]]):
                    raise ValueError(f"检测到异常的音视频时间戳\n{line.strip()}")
                corrections[jump[1]] += 1
            key, _, value = line.strip().partition("=")
            if key == "out_time_us" and value.isdigit():
                progress(min(95, int(95 * int(value) / 1e6 / duration)), status)
            elif line.startswith("[") or "=" not in line:
                messages.append(line.strip())
        code = process.wait()
        check_cancelled()
        if code:
            raise RuntimeError(f"FFmpeg 拼接失败（{code}）\n" + "\n".join(messages))
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()


def _verify(staged: Path, clips: Sequence[Clip], duration: float, transcode: bool, progress: Progress):
    joined = probe_clip(staged)
    audio = (("aac",) if any(c.audio for c in clips) else ()) if transcode else clips[0].audio
    if joined.audio != audio or joined.video != ("h264" if transcode else clips[0].video):
        raise ValueError("拼接结果的音视频轨道与预期不符")
    first = clips[0]
    expected = (first.width, first.height, first.rotation)
    if transcode:
        expected = (first.width // 2 * 2, first.height // 2 * 2, 0)
    if (joined.width, joined.height, joined.rotation) != expected:
        raise ValueError("拼接结果的画面尺寸或旋转方向与预期不符")
    if abs(joined.duration - duration) > max(0.35, 0.06 * len(clips)):
        raise ValueError(f"拼接时长异常，预计 {duration:.2f} 秒，实际 {joined.duration:.2f} 秒")
    # Seek through the published timeline and require a decodable frame after each cut.
    offset = 0.0
    for i, clip in enumerate(clips):
        if i:
            progress(96 + 3 * i // len(clips), f"检查拼接点 {i}/{len(clips)-1}")
            at = offset + min(0.1, clip.duration / 4)
            result = run_process(
                [*_FFMPEG, "-loglevel", "error", "-xerror", "-abort_on", "empty_output_stream",
                 "-ss", f"{at:.3f}", "-i", str(staged), "-map", "0:V:0",
                 "-frames:v", "1", "-f", "null", "-"],
                timeout=45, capture_output=True, creationflags=_FLAGS,
            )
            if result.returncode:
                raise ValueError(f"第 {i + 1} 段拼接点无法解码\n{result.stderr.decode('utf-8', 'replace')[-600:]}")
        offset += clip.duration


def join_videos(clips: Sequence[Clip], output: Path, *, transcode: bool, gpu: bool,
                progress: Progress) -> Path:
    if len(clips) < 2:
        raise ValueError("请至少添加两个视频分段")
    output = output.absolute()
    if output.suffix.lower() not in {".mp4", ".mkv"}:
        raise ValueError("输出文件请选择 MP4 或 MKV 格式")
    if output.resolve() in {c.path.resolve() for c in clips}:
        raise ValueError("请勿将输出文件设为原视频")
    reason = transcode_reason(clips, output.suffix)
    if reason and not transcode:
        raise ValueError(reason)
    for c in clips:
        if _stamp(c.path) != c.stamp:
            raise ValueError(f"{c.path.name} 已更改，请重新添加该文件")
    duration = sum(c.duration for c in clips)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".jimaku-join-", dir=output.parent) as temp:
        folder = Path(temp)
        staged = folder / ("result" + output.suffix.lower())
        if transcode:
            args, encoder = _transcode_args(clips, folder, gpu)
            status = f"正在转码拼接（{encoder}）"
        else:
            args, status = _copy_args(clips, folder), "正在直接拼接"
        progress(0, status)
        try:
            _render(args, staged, clips, status, progress, transcode=transcode)
            progress(96, "检查成片")
            _verify(staged, clips, duration, transcode, progress)
        except (RuntimeError, ValueError) as exc:
            check_cancelled()
            if not transcode:
                raise DirectJoinError(str(exc)) from exc
            raise
        for clip in clips:
            if _stamp(clip.path) != clip.stamp:
                raise ValueError(f"{clip.path.name} 在拼接期间发生更改，请重新添加")
        check_cancelled()
        return _publish_video(staged, output, overwrite=False)
