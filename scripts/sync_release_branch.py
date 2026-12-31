# -*- coding: utf-8 -*-
"""Sync a clean, minimal release branch directly from a committed Git ref (default: main).

Builds the release tree in a temporary Git index without touching the working tree or
creating merge conflicts against dev-only files (tests/, docs/, benchmarks, agent notes).
"""

from __future__ import annotations

import argparse
from collections import Counter
import fnmatch
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Iterable, List, Optional, Sequence, Tuple


# Explicit allowlist for the `release` branch (runtime + user setup only).
RELEASE_DIR_PREFIXES: Tuple[str, ...] = (
    "app/",
    "resource/",
)

RELEASE_EXACT_FILES: frozenset[str] = frozenset({
    "jimaku-studio.int",
    "_pystand_static.int",
    "requirements.txt",
    "requirements-ocr.txt",
    "README.md",
    "LICENSE",
    ".gitignore",
    ".gitattributes",
    "scripts/setup_gpu_runtime.py",
    "scripts/prepare_asr_models.py",
    "scripts/update_desktop_shortcut.ps1",
})

RELEASE_GLOB_PATTERNS: Tuple[str, ...] = (
    "scripts/ocr_*.py",
)

REQUIRED_RUNTIME_SENTINELS: Tuple[str, ...] = (
    "jimaku-studio.int",
    "app/view/main_window.py",
    "scripts/ocr_app.py",
    "resource/hallucination_phrases/ja.json",
)


def is_release_path(path: str) -> bool:
    """Return True if a POSIX repo-relative path belongs in the clean release branch."""
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm:
        return False
    if norm in RELEASE_EXACT_FILES:
        return True
    if any(norm.startswith(prefix) for prefix in RELEASE_DIR_PREFIXES):
        return True
    return any(fnmatch.fnmatchcase(norm, pattern) for pattern in RELEASE_GLOB_PATTERNS)


def _resolve_git() -> str:
    return shutil.which("git") or "git"


def _run_git(
    args: Sequence[str],
    *,
    repo_root: Path,
    env: Optional[dict] = None,
    input_bytes: Optional[bytes] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    cmd = [_resolve_git(), "-c", "core.quotepath=false", *args]
    return subprocess.run(
        cmd,
        cwd=str(repo_root),
        # Windows can drop empty GIT_CONFIG_VALUE_* entries from the native
        # environment when Python restores os.environ after a temporary change.
        env=os.environ.copy() if env is None else env,
        input=input_bytes,
        capture_output=True,
        check=check,
    )


def _parse_ls_tree(raw: bytes) -> List[Tuple[str, str, str]]:
    """Parse `git ls-tree -r -z` output into `(mode, blob_sha, posix_path)` tuples."""
    entries: List[Tuple[str, str, str]] = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        meta, _, path_bytes = record.partition(b"\t")
        parts = meta.decode("ascii").split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        entries.append((parts[0], parts[2], path_bytes.decode("utf-8")))
    return entries


def _top_bucket(path: str) -> str:
    return path.split("/", 1)[0] if "/" in path else "(root)"


def sync_release_branch(
    repo_root: Path,
    *,
    source_ref: str = "main",
    target_branch: str = "release",
    allow_dirty: bool = False,
    dry_run: bool = False,
    tag: str = "",
    message: str = "",
    push: bool = False,
    remote: str = "origin",
) -> dict:
    repo_root = Path(repo_root).resolve()

    if not allow_dirty:
        status = _run_git(["status", "--porcelain", "--untracked-files=no"], repo_root=repo_root)
        if status.stdout.strip():
            raise RuntimeError(
                "当前工作区存在未提交的已跟踪改动，请先提交到测试分支后再同步 release（或传 --allow-dirty 忽略）。"
            )

    source_sha = _run_git(["log", "-1", "--format=%H", source_ref], repo_root=repo_root).stdout.decode("ascii").strip()
    source_short = source_sha[:7]
    source_subject = _run_git(["log", "-1", "--format=%s", source_sha], repo_root=repo_root).stdout.decode("utf-8", errors="replace").strip()

    tree_raw = _run_git(["ls-tree", "-r", "-z", source_sha], repo_root=repo_root).stdout
    all_entries = _parse_ls_tree(tree_raw)
    kept = [entry for entry in all_entries if is_release_path(entry[2])]
    excluded = [entry for entry in all_entries if not is_release_path(entry[2])]

    kept_paths = {p for _, _, p in kept}
    missing_sentinels = [p for p in REQUIRED_RUNTIME_SENTINELS if p not in kept_paths]
    if missing_sentinels:
        raise RuntimeError(f"关键运行文件缺失，已中止构建 release 分支：{', '.join(missing_sentinels)}")

    kept_counts = Counter(_top_bucket(p) for _, _, p in kept)
    excluded_counts = Counter(_top_bucket(p) for _, _, p in excluded)

    result = {
        "source_ref": source_ref,
        "source_sha": source_sha,
        "source_short": source_short,
        "target_branch": target_branch,
        "kept_count": len(kept),
        "excluded_count": len(excluded),
        "kept_buckets": dict(kept_counts.most_common()),
        "excluded_buckets": dict(excluded_counts.most_common()),
        "commit_sha": "",
        "changed": False,
        "tag_created": "",
        "pushed": False,
    }

    if dry_run:
        return result

    temp_dir = Path(tempfile.mkdtemp(prefix="jimaku-release-index-"))
    temp_index = temp_dir / "index"
    try:
        env = dict(os.environ)
        env["GIT_INDEX_FILE"] = str(temp_index)
        index_lines = b"".join(
            f"{mode} {sha}\t{path}\0".encode("utf-8")
            for mode, sha, path in kept
        )
        _run_git(["update-index", "-z", "--index-info"], repo_root=repo_root, env=env, input_bytes=index_lines)
        tree_sha = _run_git(["write-tree"], repo_root=repo_root, env=env).stdout.decode("ascii").strip()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    target_ref = f"refs/heads/{target_branch}"
    prev_check = _run_git(["rev-parse", "--verify", target_ref], repo_root=repo_root, check=False)
    prev_sha = prev_check.stdout.decode("ascii").strip() if prev_check.returncode == 0 else ""

    if prev_sha:
        prev_tree = _run_git(["log", "-1", "--format=%T", prev_sha], repo_root=repo_root).stdout.decode("ascii").strip()
        if prev_tree == tree_sha:
            commit_sha = prev_sha
            changed = False
        else:
            commit_sha = _create_commit(
                repo_root, tree_sha, prev_sha, source_ref, source_short, source_subject, message
            )
            _run_git(["update-ref", target_ref, commit_sha, prev_sha], repo_root=repo_root)
            changed = True
    else:
        commit_sha = _create_commit(
            repo_root, tree_sha, "", source_ref, source_short, source_subject, message
        )
        _run_git(["update-ref", target_ref, commit_sha], repo_root=repo_root)
        changed = True

    result["commit_sha"] = commit_sha
    result["changed"] = changed

    if tag:
        tag_ref = f"refs/tags/{tag}"
        tag_exists = _run_git(["rev-parse", "--verify", tag_ref], repo_root=repo_root, check=False).returncode == 0
        if tag_exists:
            raise RuntimeError(f"Tag `{tag}` 已存在，请换一个版本号。")
        _run_git(["tag", "-a", tag, commit_sha, "-m", f"Release {tag} (from {source_ref} {source_short})"], repo_root=repo_root)
        result["tag_created"] = tag

    if push:
        _run_git(["push", "-u", remote, target_branch], repo_root=repo_root)
        if tag:
            _run_git(["push", remote, tag], repo_root=repo_root)
        result["pushed"] = True

    return result


def _create_commit(
    repo_root: Path,
    tree_sha: str,
    parent_sha: str,
    source_ref: str,
    source_short: str,
    source_subject: str,
    custom_message: str,
) -> str:
    msg = (custom_message or "").strip()
    if not msg:
        msg = f"release: sync from {source_ref} ({source_short})\n\nSource: {source_ref}@{source_short} — {source_subject}\n"
    args = ["commit-tree", tree_sha]
    if parent_sha:
        args.extend(["-p", parent_sha])
    args.extend(["-F", "-"])
    return _run_git(args, repo_root=repo_root, input_bytes=msg.encode("utf-8")).stdout.decode("ascii").strip()


def _format_buckets(buckets: dict) -> str:
    return ", ".join(f"{name}: {count}" for name, count in buckets.items())


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="将测试分支（默认 main）中的运行必要文件一键同步到精简发布分支（默认 release）。"
    )
    parser.add_argument("--source", default="main", help="源测试分支或提交（默认 main）")
    parser.add_argument("--target", default="release", help="目标发布分支名（默认 release）")
    parser.add_argument("--tag", default="", help="可选：在 release 最新提交上打本地版本标签，例如 v1.4.0")
    parser.add_argument("--message", default="", help="可选：自定义 release 提交说明")
    parser.add_argument("--allow-dirty", action="store_true", help="允许工作区存在未提交改动时继续（仍只读取源分支已提交内容）")
    parser.add_argument("--dry-run", action="store_true", help="仅预览保留/剔除的文件统计，不创建提交")
    parser.add_argument("--push", action="store_true", help="同步完成后推送 release 分支（及本次创建的 tag）到远端")
    parser.add_argument("--remote", default="origin", help="远端仓库名（默认 origin）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    repo_root = Path(__file__).resolve().parents[1]
    try:
        res = sync_release_branch(
            repo_root,
            source_ref=args.source,
            target_branch=args.target,
            allow_dirty=args.allow_dirty,
            dry_run=args.dry_run,
            tag=args.tag,
            message=args.message,
            push=args.push,
            remote=args.remote,
        )
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    print(f"源分支: {res['source_ref']} ({res['source_short']})")
    print(f"目标分支: {res['target_branch']}")
    print(f"保留文件: {res['kept_count']} 个 ({_format_buckets(res['kept_buckets'])})")
    print(f"剔除文件: {res['excluded_count']} 个 ({_format_buckets(res['excluded_buckets'])})")
    if args.dry_run:
        print("[Dry-Run] 仅预览，未改动任何分支。")
        return 0
    if res["changed"]:
        print(f"已生成发布提交: {res['commit_sha'][:7]} ({res['target_branch']})")
    else:
        print(f"{res['target_branch']} 分支内容已是最新 ({res['commit_sha'][:7]})，无需重复提交。")
    if res["tag_created"]:
        print(f"已创建本地版本标签: {res['tag_created']}")
    if res["pushed"]:
        print(f"已推送至远端 {args.remote}。")
    else:
        print("\n确认无误后可执行以下命令推送到 GitHub 并发布 Release：")
        print(f"  git push -u {args.remote} {res['target_branch']}")
        if res["tag_created"]:
            print(f"  git push {args.remote} {res['tag_created']}")
        else:
            print(f"  git tag -a v1.x.x {res['target_branch']} -m \"Release v1.x.x\"")
            print(f"  git push {args.remote} v1.x.x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
