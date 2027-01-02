"""Qt platform and native fault diagnostics for the desktop app."""
from datetime import datetime
import faulthandler
import os
from pathlib import Path
import sys


def configure_windows_taskbar():
    """Group PyStand and Python windows under the desktop shortcut's app ID."""
    if os.name != "nt":
        return
    import ctypes

    try:
        # Keep in sync with scripts/update_desktop_shortcut.ps1. Set before Qt creates any HWND.
        ctypes.OleDLL("shell32").SetCurrentProcessExplicitAppUserModelID("JimakuStudio.Desktop")
    except (AttributeError, OSError):
        # The window icon still works without shell integration.
        pass


def configure_application(app, locale):
    """Set the same Qt identity and translations for both portable launchers."""
    from PyQt5.QtCore import QTranslator
    from PyQt5.QtGui import QIcon
    from app.config import APP_ICON_PATH, APP_NAME, ROOT_PATH, VERSION

    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(VERSION)
    app.setWindowIcon(QIcon(str(APP_ICON_PATH)))
    previous = getattr(app, "_studio_translator", None)
    if previous is not None:
        app.removeTranslator(previous)
    language = locale.name()
    if language in ("zh_HK", "zh_MO"):
        language = "zh_TW"
    translator = QTranslator()
    if translator.load(str(ROOT_PATH / "translations" / f"{APP_NAME}_{language}.qm")):
        app.installTranslator(translator)
    app._studio_translator = translator
    try:
        from app.components.page_style import install_fluent_dialog_polish

        install_fluent_dialog_polish(app)
    except Exception:
        pass


def enable_gui_fault_log():
    """Keep a separate descriptor alive through Qt teardown and app.log rotation."""
    if faulthandler.is_enabled():
        return
    from app.config import LOG_PATH, VERSION

    try:
        path = LOG_PATH / "native-crash.log"
        if path.exists() and path.stat().st_size >= 2 * 1024 * 1024:
            path.replace(path.with_suffix(".log.1"))
        stream = path.open("a", encoding="utf-8")
        print(datetime.now().isoformat(timespec="seconds"), VERSION, "GUI",
              f"pid={os.getpid()}", file=stream, flush=True)
        # faulthandler retains the file object until disabled.
        faulthandler.enable(file=stream, all_threads=True)
    except (OSError, RuntimeError, ValueError):
        # Diagnostics are optional on a read-only or locked installation.
        return


def _qt_platform_candidates():
    rel = Path("Lib") / "site-packages" / "PyQt5" / "Qt5" / "plugins" / "platforms"
    yield Path(__file__).resolve().parents[1] / "runtime" / rel
    if sys.executable:
        yield Path(sys.executable).resolve().parent / rel
    if sys.prefix:
        yield Path(sys.prefix).resolve() / rel


def configure_qt_platform():
    if os.name != "nt":
        return
    platforms = next((path for path in _qt_platform_candidates() if (path / "qwindows.dll").is_file()), None)
    if platforms is None:
        return
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms)
    available = {dll.stem[1:].lower() for dll in platforms.glob("q*.dll")}
    requested = os.environ.get("QT_QPA_PLATFORM", "").split(";")
    if not any(option.partition(":")[0].lower() in available for option in requested):
        os.environ["QT_QPA_PLATFORM"] = "windows"
