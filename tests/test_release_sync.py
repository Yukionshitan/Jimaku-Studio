# -*- coding: utf-8 -*-
"""Tests for the clean release branch allowlist and zero-conflict Git sync tool."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.sync_release_branch import is_release_path, sync_release_branch


class ReleaseSyncTests(unittest.TestCase):
    def test_allowlist_keeps_runtime_and_excludes_dev_artifacts(self):
        keep = [
            "app/view/main_window.py",
            "app/core/subtitle_processor/translation/l3_review.py",
            "resource/assets/logo.png",
            "resource/hallucination_phrases/ja.json",
            "resource/subtitle_style/毕导科普风.txt",
            "scripts/ocr_app.py",
            "scripts/ocr_worker.py",
            "scripts/setup_gpu_runtime.py",
            "scripts/prepare_asr_models.py",
            "scripts/update_desktop_shortcut.ps1",
            "jimaku-studio.int",
            "_pystand_static.int",
            "requirements.txt",
            "requirements-ocr.txt",
            "README.md",
            "LICENSE",
            ".gitignore",
            ".gitattributes",
        ]
        drop = [
            "tests/test_qt_runtime.py",
            "docs/asr_core_v2_plan.md",
            "AGENTS.md",
            "architecture_audit.md",
            ".agent/skills/review-sub/SKILL.md",
            "scripts/benchmark_desktop.py",
            "scripts/eval_translation.py",
            "scripts/sync_release_branch.py",
            "scripts/sync_release_branch.ps1",
            "scripts/restore_baseline.ps1",
        ]
        for path in keep:
            self.assertTrue(is_release_path(path), f"Expected kept: {path}")
        for path in drop:
            self.assertFalse(is_release_path(path), f"Expected excluded: {path}")

    def test_sync_release_branch_is_idempotent_and_conflict_free_in_temp_repo(self):
        git = shutil.which("git") or "git"

        def run_git(repo: Path, *args: str) -> str:
            res = subprocess.run(
                [git, "-c", "core.quotepath=false", *args],
                cwd=str(repo),
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            return res.stdout.strip()

        with tempfile.TemporaryDirectory(prefix="jimaku-release-test-") as tmp:
            repo = Path(tmp)
            run_git(repo, "init", "-b", "main")
            run_git(repo, "config", "user.name", "Test User")
            run_git(repo, "config", "user.email", "test@example.com")

            files = {
                "jimaku-studio.int": "print('hi')\n",
                "app/view/main_window.py": "class MainWindow: pass\n",
                "scripts/ocr_app.py": "MODEL = 'ok'\n",
                "scripts/setup_gpu_runtime.py": "SETUP = True\n",
                "scripts/benchmark_desktop.py": "BENCH = True\n",
                "scripts/sync_release_branch.py": "SYNC = True\n",
                "resource/hallucination_phrases/ja.json": "{}\n",
                "resource/subtitle_style/毕导科普风.txt": "style\n",
                "tests/test_sample.py": "assert True\n",
                "docs/plan.md": "# plan\n",
                "AGENTS.md": "# agents\n",
                "README.md": "# readme\n",
            }
            for rel, content in files.items():
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8", newline="\n")
            run_git(repo, "add", ".")
            run_git(repo, "commit", "-m", "init")

            r1 = sync_release_branch(repo, source_ref="main", target_branch="release")
            self.assertTrue(r1["changed"])
            self.assertEqual(r1["kept_count"], 7)
            self.assertEqual(r1["excluded_count"], 5)

            release_files = sorted(run_git(repo, "ls-tree", "-r", "--name-only", "release").splitlines())
            self.assertEqual(
                release_files,
                [
                    "README.md",
                    "app/view/main_window.py",
                    "jimaku-studio.int",
                    "resource/hallucination_phrases/ja.json",
                    "resource/subtitle_style/毕导科普风.txt",
                    "scripts/ocr_app.py",
                    "scripts/setup_gpu_runtime.py",
                ],
            )

            # Working tree stays on main and untouched
            self.assertEqual(run_git(repo, "branch", "--show-current"), "main")
            self.assertTrue((repo / "tests/test_sample.py").is_file())

            # Re-syncing without release-file changes is a no-op (even if tests/ changes)
            (repo / "tests/test_sample.py").write_text("assert 1 == 1\n", encoding="utf-8")
            run_git(repo, "add", "tests/test_sample.py")
            run_git(repo, "commit", "-m", "update test only")
            r2 = sync_release_branch(repo, source_ref="main", target_branch="release")
            self.assertFalse(r2["changed"])
            self.assertEqual(r2["commit_sha"], r1["commit_sha"])

            # Updating an app file advances release linearly with zero conflicts
            (repo / "app/view/main_window.py").write_text("class MainWindow: v = 2\n", encoding="utf-8")
            run_git(repo, "add", "app/view/main_window.py")
            run_git(repo, "commit", "-m", "feat: v2")
            r3 = sync_release_branch(repo, source_ref="main", target_branch="release", tag="v0.1.0")
            self.assertTrue(r3["changed"])
            self.assertEqual(r3["tag_created"], "v0.1.0")
            parent = run_git(repo, "log", "-1", "--format=%P", "release")
            self.assertEqual(parent, r1["commit_sha"])
            self.assertEqual(run_git(repo, "log", "-1", "--format=%H", "v0.1.0"), r3["commit_sha"])


if __name__ == "__main__":
    unittest.main()
