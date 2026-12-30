import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import isolated_app_data  # noqa: F401
from app import qt_runtime


class QtPlatformDiscoveryTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows bundle")
    def test_configure_qt_platform_finds_runtime_from_executable_when_repo_has_no_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_module = Path(tmp) / "app" / "qt_runtime.py"
            fake_module.parent.mkdir(parents=True, exist_ok=True)
            fake_module.write_text("", encoding="utf-8")
            with (
                patch.object(qt_runtime, "__file__", str(fake_module)),
                patch.dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QPA_PLATFORM_PLUGIN_PATH="missing"),
            ):
                qt_runtime.configure_qt_platform()
                self.assertEqual(os.environ["QT_QPA_PLATFORM"], "windows")
                plugin_dir = Path(os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"])
                self.assertTrue((plugin_dir / "qwindows.dll").is_file())


if __name__ == "__main__":
    unittest.main()
