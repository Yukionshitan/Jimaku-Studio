# -*- coding: utf-8 -*-
"""Lightweight persistence for desktop window geometry, dialog sizes, and splitter ratios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Tuple

from PyQt5.QtCore import QRect, Qt
from PyQt5.QtWidgets import QApplication, QSplitter, QWidget

import app.config as app_config
from app.core.utils.atomic_io import atomic_write_json


def ui_state_path(path: Optional[Path] = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(app_config.APPDATA_PATH) / "ui_layout.json"


def _is_headless_widget(widget: Optional[QWidget]) -> bool:
    if widget is None:
        return False
    if widget.testAttribute(Qt.WA_DontShowOnScreen):
        return True
    win = widget.window()
    return bool(win is not None and win is not widget and win.testAttribute(Qt.WA_DontShowOnScreen))


def load_ui_state(*, path: Optional[Path] = None) -> dict[str, Any]:
    target = ui_state_path(path)
    try:
        if not target.is_file():
            return {}
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_ui_state(patch: dict[str, Any], *, path: Optional[Path] = None) -> bool:
    if not isinstance(patch, dict) or not patch:
        return False
    target = ui_state_path(path)
    state = load_ui_state(path=target)
    state.update(patch)
    try:
        atomic_write_json(target, state, keep_backup=False)
        return True
    except OSError:
        return False


def available_screen_rect(widget: Optional[QWidget] = None) -> QRect:
    app = QApplication.instance()
    if app is None:
        return QRect(0, 0, 1280, 800)
    screen = None
    if widget is not None:
        try:
            screen = widget.screen() if hasattr(widget, "screen") else None
        except Exception:
            screen = None
        if screen is None and widget.parentWidget() is not None:
            try:
                screen = widget.parentWidget().screen() if hasattr(widget.parentWidget(), "screen") else None
            except Exception:
                screen = None
    if screen is None:
        screen = app.primaryScreen()
    if screen is not None:
        rect = screen.availableGeometry()
        if rect.isValid() and rect.width() > 0 and rect.height() > 0:
            return rect
    desktop = QApplication.desktop()
    if desktop is not None:
        rect = desktop.availableGeometry(widget) if widget is not None else desktop.availableGeometry()
        if rect.isValid() and rect.width() > 0 and rect.height() > 0:
            return rect
    return QRect(0, 0, 1280, 800)


def clamp_size_to_screen(
    width: int,
    height: int,
    widget: Optional[QWidget] = None,
    *,
    margin_w: int = 48,
    margin_h: int = 64,
) -> Tuple[int, int]:
    avail = available_screen_rect(widget)
    max_w = max(320, avail.width() - margin_w)
    max_h = max(240, avail.height() - margin_h)
    return min(int(width), max_w), min(int(height), max_h)


def save_widget_geometry(
    key: str,
    widget: QWidget,
    *,
    save_pos: bool = True,
    path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    if not key or widget is None:
        return False
    if not force and _is_headless_widget(widget):
        return False
    maximized = bool(widget.isMaximized())
    geo = widget.normalGeometry() if maximized and widget.normalGeometry().isValid() else widget.geometry()
    if geo.width() < 200 or geo.height() < 150:
        return False
    entry: dict[str, Any] = {
        "w": int(geo.width()),
        "h": int(geo.height()),
        "maximized": maximized,
    }
    if save_pos:
        entry["x"] = int(geo.x())
        entry["y"] = int(geo.y())
    return save_ui_state({f"geo:{key}": entry}, path=path)


def restore_widget_geometry(
    key: str,
    widget: QWidget,
    *,
    restore_pos: bool = True,
    restore_maximized: bool = False,
    path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    if not key or widget is None:
        return False
    if not force and _is_headless_widget(widget):
        return False
    entry = load_ui_state(path=path).get(f"geo:{key}")
    if not isinstance(entry, dict):
        return False
    try:
        w = int(entry.get("w", 0))
        h = int(entry.get("h", 0))
    except (TypeError, ValueError, OverflowError):
        return False
    if w < 200 or h < 150:
        return False
    avail = available_screen_rect(widget)
    min_w = max(200, widget.minimumWidth())
    min_h = max(150, widget.minimumHeight())
    w = max(min_w, min(w, max(min_w, avail.width() - 24)))
    h = max(min_h, min(h, max(min_h, avail.height() - 36)))
    widget.resize(w, h)
    if restore_pos and "x" in entry and "y" in entry:
        try:
            x = int(entry["x"])
            y = int(entry["y"])
            x = max(avail.left(), min(x, max(avail.left(), avail.right() - min(w, avail.width()) + 1)))
            y = max(avail.top(), min(y, max(avail.top(), avail.bottom() - min(h, avail.height()) + 1)))
            widget.move(x, y)
        except (TypeError, ValueError, OverflowError):
            pass
    if restore_maximized and entry.get("maximized") is True:
        widget.setWindowState(widget.windowState() | Qt.WindowMaximized)
    return True


def save_splitter_sizes(
    key: str,
    splitter: QSplitter,
    *,
    path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    if not key or splitter is None:
        return False
    if not force and _is_headless_widget(splitter):
        return False
    sizes = [int(s) for s in splitter.sizes()]
    if len(sizes) < 2 or sum(sizes) <= 0 or any(s <= 0 for s in sizes):
        return False
    return save_ui_state({f"split:{key}": sizes}, path=path)


def restore_splitter_sizes(
    key: str,
    splitter: QSplitter,
    *,
    path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    if not key or splitter is None:
        return False
    if not force and _is_headless_widget(splitter):
        return False
    raw = load_ui_state(path=path).get(f"split:{key}")
    if not isinstance(raw, list) or not raw or len(raw) != splitter.count():
        return False
    if any(type(s) is not int or not 0 < s <= 16777215 for s in raw):
        return False
    splitter.setSizes(raw)
    return True


def load_bool_pref(key: str, default: bool, *, path: Optional[Path] = None) -> bool:
    val = load_ui_state(path=path).get(f"pref:{key}")
    return val if isinstance(val, bool) else bool(default)


def save_bool_pref(
    key: str,
    value: bool,
    *,
    widget: Optional[QWidget] = None,
    path: Optional[Path] = None,
    force: bool = False,
) -> bool:
    if not key:
        return False
    if not force and _is_headless_widget(widget):
        return False
    return save_ui_state({f"pref:{key}": bool(value)}, path=path)
