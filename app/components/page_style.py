"""Unified design tokens, typography, surfaces, and shared controls for Fluent desktop pages."""

import os
import re
import time
import weakref

from PyQt5 import sip
from PyQt5.QtCore import QEvent, QObject, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPainter
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    ExpandGroupSettingCard,
    IndeterminateProgressBar,
    IndeterminateProgressRing,
    ProgressBar,
    ProgressRing,
    PushButton,
    ThemeColor,
    TitleLabel,
    isDarkTheme,
    qconfig,
    setCustomStyleSheet,
    setFont,
    themeColor,
)
from qfluentwidgets.components.settings.expand_setting_card import GroupSeparator

from app.components.audio_segment_player import AudioSegmentPlayer


DEFAULT_ACCENT_COLOR = "#367E8A"
CONTROL_HEIGHT = 36
COMPACT_CONTROL_HEIGHT = 30
PAGE_SPACING = 16
PAGE_MARGINS = (24, 16, 24, 24)
RADIUS_SM = 6
RADIUS_MD = 8
RADIUS_LG = 12
RADIUS_PILL = 999

FONT_STYLE = "QWidget { font-family: 'Microsoft YaHei UI', 'Segoe UI'; }"
MONO_FONT_FAMILIES = ("Cascadia Mono", "JetBrains Mono", "Consolas", "Courier New")

_MONO_FAMILY_CACHE = None


def _resolve_mono_family() -> str:
    global _MONO_FAMILY_CACHE
    if _MONO_FAMILY_CACHE is None:
        try:
            available = set(QFontDatabase().families())
            for family in MONO_FONT_FAMILIES:
                if family in available:
                    _MONO_FAMILY_CACHE = family
                    break
        except Exception:
            pass
        if not _MONO_FAMILY_CACHE:
            _MONO_FAMILY_CACHE = QFontDatabase.systemFont(QFontDatabase.FixedFont).family() or "Consolas"
    return _MONO_FAMILY_CACHE


def mono_font(size: int = 12, weight: int = QFont.Normal) -> QFont:
    """Return a crisp monospace QFont suitable for timecodes and numeric telemetry."""
    font = QFont(_resolve_mono_family())
    font.setPixelSize(size)
    font.setWeight(weight)
    font.setStyleHint(QFont.Monospace)
    font.setFixedPitch(True)
    return font


def rgba_css(color: QColor) -> str:
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()})"


def _with_alpha(color: QColor, alpha: int) -> QColor:
    c = QColor(color)
    c.setAlpha(max(0, min(255, int(alpha))))
    return c


def _connect_theme_listener(widget: QWidget, callback) -> None:
    """Bind theme and accent color change signals with automatic cleanup on destroy."""
    ref = weakref.ref(widget)

    def _safe_refresh(*_):
        obj = ref()
        if obj is None or sip.isdeleted(obj):
            return
        callback()

    qconfig.themeChanged.connect(_safe_refresh)
    qconfig.themeColorChanged.connect(_safe_refresh)

    def _cleanup(*_):
        if sip.isdeleted(qconfig):
            return
        for sig in (qconfig.themeChanged, qconfig.themeColorChanged):
            try:
                sig.disconnect(_safe_refresh)
            except (TypeError, RuntimeError):
                pass

    widget.destroyed.connect(_cleanup)


class DesignTokens:
    """Theme-adaptive color, surface, stroke, and semantic palette tokens."""

    @staticmethod
    def is_dark() -> bool:
        return bool(isDarkTheme())

    @staticmethod
    def accent() -> QColor:
        return QColor(themeColor())

    @staticmethod
    def accent_text() -> QColor:
        if isDarkTheme():
            return QColor(ThemeColor.LIGHT_2.color())
        return QColor(ThemeColor.DARK_1.color())

    @staticmethod
    def accent_soft_bg(alpha: int | None = None) -> QColor:
        default_alpha = 36 if isDarkTheme() else 24
        return _with_alpha(themeColor(), default_alpha if alpha is None else alpha)

    @staticmethod
    def accent_soft_hover_bg() -> QColor:
        return _with_alpha(themeColor(), 52 if isDarkTheme() else 36)

    @staticmethod
    def accent_soft_border() -> QColor:
        return _with_alpha(themeColor(), 115 if isDarkTheme() else 96)

    @staticmethod
    def surface_dialog() -> QColor:
        return QColor("#1E2025") if isDarkTheme() else QColor("#F8F9FB")

    @staticmethod
    def surface_card() -> QColor:
        return QColor(255, 255, 255, 11) if isDarkTheme() else QColor(255, 255, 255, 224)

    @staticmethod
    def surface_card_elevated() -> QColor:
        return QColor(36, 39, 46, 245) if isDarkTheme() else QColor(255, 255, 255, 246)

    @staticmethod
    def surface_subtle() -> QColor:
        return QColor(255, 255, 255, 7) if isDarkTheme() else QColor(15, 23, 42, 9)

    @staticmethod
    def surface_hover() -> QColor:
        return QColor(255, 255, 255, 18) if isDarkTheme() else QColor(15, 23, 42, 14)

    @staticmethod
    def border_subtle() -> QColor:
        return QColor(255, 255, 255, 24) if isDarkTheme() else QColor(15, 23, 42, 24)

    @staticmethod
    def border_strong() -> QColor:
        return QColor(255, 255, 255, 44) if isDarkTheme() else QColor(15, 23, 42, 42)

    @staticmethod
    def divider() -> QColor:
        return QColor(255, 255, 255, 22) if isDarkTheme() else QColor(15, 23, 42, 20)

    @staticmethod
    def text_primary() -> QColor:
        return QColor(242, 245, 248) if isDarkTheme() else QColor(24, 28, 36)

    @staticmethod
    def text_secondary() -> QColor:
        return QColor(186, 194, 206) if isDarkTheme() else QColor(78, 88, 102)

    @staticmethod
    def text_muted() -> QColor:
        return QColor(138, 148, 162) if isDarkTheme() else QColor(112, 122, 138)

    @staticmethod
    def semantic(kind: str) -> dict:
        """Return cohesive semantic colors: bar, bg, bg_hover, border, dot, text."""
        dark = isDarkTheme()
        if kind == "accent":
            acc = DesignTokens.accent()
            return {
                "bar": acc,
                "bg": DesignTokens.accent_soft_bg(),
                "bg_hover": DesignTokens.accent_soft_hover_bg(),
                "border": DesignTokens.accent_soft_border(),
                "dot": acc,
                "text": DesignTokens.accent_text(),
            }
        if kind == "warning":
            bar = QColor("#E0A030") if dark else QColor("#C98216")
            return {
                "bar": bar,
                "bg": _with_alpha(bar, 24 if dark else 22),
                "bg_hover": _with_alpha(bar, 38 if dark else 34),
                "border": _with_alpha(bar, 105 if dark else 95),
                "dot": QColor("#F0B84D") if dark else QColor("#C98216"),
                "text": QColor("#F2C46D") if dark else QColor("#945A05"),
            }
        if kind == "info":
            bar = QColor("#4BA3D9") if dark else QColor("#2B7BB9")
            return {
                "bar": bar,
                "bg": _with_alpha(bar, 24 if dark else 20),
                "bg_hover": _with_alpha(bar, 38 if dark else 32),
                "border": _with_alpha(bar, 105 if dark else 92),
                "dot": QColor("#6BC0F2") if dark else QColor("#2B7BB9"),
                "text": QColor("#8CCDF5") if dark else QColor("#1E5D8E"),
            }
        if kind == "success":
            bar = QColor("#36B389") if dark else QColor("#238A68")
            return {
                "bar": bar,
                "bg": _with_alpha(bar, 24 if dark else 20),
                "bg_hover": _with_alpha(bar, 38 if dark else 32),
                "border": _with_alpha(bar, 105 if dark else 92),
                "dot": QColor("#54CCA3") if dark else QColor("#238A68"),
                "text": QColor("#7CE0BE") if dark else QColor("#19684E"),
            }
        if kind == "danger":
            bar = QColor("#E06666") if dark else QColor("#C74242")
            return {
                "bar": bar,
                "bg": _with_alpha(bar, 24 if dark else 20),
                "bg_hover": _with_alpha(bar, 38 if dark else 32),
                "border": _with_alpha(bar, 105 if dark else 92),
                "dot": QColor("#F08484") if dark else QColor("#C74242"),
                "text": QColor("#F5A0A0") if dark else QColor("#9E2B2B"),
            }
        bar = QColor("#7E8B9B") if dark else QColor("#738090")
        return {
            "bar": bar,
            "bg": _with_alpha(bar, 18 if dark else 15),
            "bg_hover": _with_alpha(bar, 30 if dark else 24),
            "border": _with_alpha(bar, 72 if dark else 66),
            "dot": bar,
            "text": DesignTokens.text_secondary(),
        }


def apply_page_font(widget):
    widget.setStyleSheet(widget.styleSheet() + "\n" + FONT_STYLE)


def set_window_dark_titlebar(widget: QWidget, dark: bool | None = None) -> None:
    """Sync the native Windows DWM titlebar with the active Fluent dark/light theme."""
    if os.name != "nt" or widget is None or sip.isdeleted(widget):
        return
    if widget.testAttribute(Qt.WA_DontShowOnScreen):
        return
    try:
        hwnd = int(widget.winId())
    except Exception:
        return
    if not hwnd:
        return
    try:
        import ctypes

        use_dark = ctypes.c_int(1 if (DesignTokens.is_dark() if dark is None else bool(dark)) else 0)
        dwmapi = ctypes.windll.dwmapi
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE (Win11/Win10 20H1+, fallback 1903)
            res = dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(use_dark), ctypes.sizeof(use_dark))
            if res == 0:
                break
    except Exception:
        pass


def build_native_dialog_qss() -> str:
    """Theme-adaptive Fluent QSS for native QMessageBox / QInputDialog dialogs."""
    bg = rgba_css(DesignTokens.surface_dialog())
    card = rgba_css(DesignTokens.surface_card())
    subtle = rgba_css(DesignTokens.surface_subtle())
    hover = rgba_css(DesignTokens.surface_hover())
    border = rgba_css(DesignTokens.border_subtle())
    border_strong = rgba_css(DesignTokens.border_strong())
    primary = rgba_css(DesignTokens.text_primary())
    secondary = rgba_css(DesignTokens.text_secondary())
    accent = rgba_css(DesignTokens.accent())
    accent_hover = rgba_css(DesignTokens.accent().lighter(112) if DesignTokens.is_dark() else DesignTokens.accent().darker(108))
    return f"""
        {FONT_STYLE}
        QMessageBox, QInputDialog {{
            background-color: {bg};
            color: {primary};
        }}
        QMessageBox QLabel, QInputDialog QLabel {{
            color: {primary};
            background: transparent;
            font-size: 13px;
        }}
        QMessageBox QTextEdit, QMessageBox QPlainTextEdit {{
            background-color: {card};
            color: {secondary};
            border: 1px solid {border};
            border-radius: {RADIUS_SM}px;
            padding: 6px;
        }}
        QMessageBox QPushButton, QInputDialog QPushButton {{
            background-color: {card};
            color: {primary};
            border: 1px solid {border_strong};
            border-radius: {RADIUS_SM}px;
            padding: 6px 14px;
            min-height: 20px;
            font-size: 13px;
        }}
        QMessageBox QPushButton:hover, QInputDialog QPushButton:hover {{
            background-color: {hover};
            border-color: {border_strong};
        }}
        QMessageBox QPushButton:default, QInputDialog QPushButton:default {{
            background-color: {accent};
            color: white;
            border: 1px solid {accent};
            font-weight: 600;
        }}
        QMessageBox QPushButton:default:hover, QInputDialog QPushButton:default:hover {{
            background-color: {accent_hover};
            border-color: {accent_hover};
        }}
        QMessageBox QPushButton:disabled, QInputDialog QPushButton:disabled {{
            color: {rgba_css(DesignTokens.text_muted())};
            background-color: {subtle};
            border-color: {border};
        }}
        QInputDialog QLineEdit, QInputDialog QComboBox, QInputDialog QSpinBox, QInputDialog QDoubleSpinBox {{
            background-color: {card};
            color: {primary};
            border: 1px solid {border_strong};
            border-radius: {RADIUS_SM}px;
            padding: 5px 8px;
            min-height: 22px;
        }}
    """


def style_fluent_native_dialog(dialog: QDialog) -> None:
    """Apply Fluent styling and dark/light Windows titlebar to a QMessageBox or QInputDialog."""
    if dialog is None or sip.isdeleted(dialog):
        return
    dialog.setStyleSheet(build_native_dialog_qss())
    set_window_dark_titlebar(dialog)


class _FluentNativeDialogPolisher(QObject):
    """Application-level event filter keeping all QMessageBox/QInputDialog instances Fluent-styled."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        self._tracked: weakref.WeakSet[QDialog] = weakref.WeakSet()
        qconfig.themeChanged.connect(self._refresh_tracked)
        qconfig.themeColorChanged.connect(self._refresh_tracked)

    def _refresh_tracked(self, *_):
        for dlg in list(self._tracked):
            if dlg is not None and not sip.isdeleted(dlg):
                style_fluent_native_dialog(dlg)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, (QMessageBox, QInputDialog)):
            self._tracked.add(obj)
            style_fluent_native_dialog(obj)
        return super().eventFilter(obj, event)


def install_fluent_dialog_polish(app: QApplication | None = None) -> None:
    """Idempotently install global Fluent styling for native QMessageBox & QInputDialog windows."""
    target = app or QApplication.instance()
    if target is None or getattr(target, "_jimaku_fluent_dialog_polisher", None) is not None:
        return
    polisher = _FluentNativeDialogPolisher(target)
    target.installEventFilter(polisher)
    target._jimaku_fluent_dialog_polisher = polisher


class _DialogChromeHelper(QObject):
    """Syncs Windows dark titlebar on show and persists dialog geometry on close/hide."""

    def __init__(self, dialog: QDialog, persist_key: str | None = None):
        super().__init__(dialog)
        self._dialog_ref = weakref.ref(dialog)
        self._persist_key = persist_key

    def eventFilter(self, obj, event):
        dlg = self._dialog_ref()
        if dlg is None or sip.isdeleted(dlg):
            return False
        etype = event.type()
        if etype == QEvent.Show:
            set_window_dark_titlebar(dlg)
        elif etype in (QEvent.Close, QEvent.Hide) and self._persist_key:
            from app.components.ui_state import save_widget_geometry

            save_widget_geometry(self._persist_key, dlg, save_pos=False)
        return super().eventFilter(obj, event)


def apply_fluent_dialog_chrome(
    dialog: QDialog,
    *,
    persist_key: str | None = None,
    default_size: tuple[int, int] | None = None,
    min_size: tuple[int, int] | None = None,
    extra_qss_fn=None,
):
    """Standardize QDialog chrome: dark Windows titlebar, surface_dialog + FONT_STYLE, clamped size & persistence."""
    from app.components.ui_state import clamp_size_to_screen, restore_widget_geometry

    if min_size is not None:
        mw, mh = clamp_size_to_screen(min_size[0], min_size[1], dialog, margin_w=64, margin_h=80)
        dialog.setMinimumSize(mw, mh)
    if default_size is not None:
        dw, dh = clamp_size_to_screen(default_size[0], default_size[1], dialog, margin_w=48, margin_h=64)
        dialog.resize(dw, dh)
    if persist_key:
        restore_widget_geometry(persist_key, dialog, restore_pos=False)

    def _refresh(*_):
        if sip.isdeleted(dialog):
            return
        bg = rgba_css(DesignTokens.surface_dialog())
        fg = rgba_css(DesignTokens.text_primary())
        extra = ""
        if callable(extra_qss_fn):
            extra = extra_qss_fn() or ""
        dialog.setStyleSheet(
            f"{FONT_STYLE}\n"
            f"QDialog {{ background-color: {bg}; color: {fg}; }}\n"
            f"{extra}"
        )
        set_window_dark_titlebar(dialog)

    _refresh()
    _connect_theme_listener(dialog, _refresh)

    helper = _DialogChromeHelper(dialog, persist_key=persist_key)
    dialog.installEventFilter(helper)
    dialog._jimaku_dialog_chrome_helper = helper
    return _refresh


def apply_table_polish(table, *, radius: int = RADIUS_MD) -> None:
    """Apply consistent 1px stroke, corner radius, and clean header style to Fluent tables."""
    if hasattr(table, "setBorderVisible"):
        table.setBorderVisible(True)
    if hasattr(table, "setBorderRadius"):
        table.setBorderRadius(radius)

    light_qss = f"""
        QTableView, QTableWidget {{
            border: 1px solid rgba(15, 23, 42, 24);
            border-radius: {radius}px;
            background-color: rgba(255, 255, 255, 210);
            outline: none;
        }}
        QHeaderView::section {{
            font-size: 12px;
            font-weight: 600;
            color: rgb(82, 92, 106);
            padding: 6px 8px;
        }}
    """
    dark_qss = f"""
        QTableView, QTableWidget {{
            border: 1px solid rgba(255, 255, 255, 24);
            border-radius: {radius}px;
            background-color: rgba(255, 255, 255, 8);
            outline: none;
        }}
        QHeaderView::section {{
            font-size: 12px;
            font-weight: 600;
            color: rgb(164, 174, 188);
            padding: 6px 8px;
        }}
    """
    setCustomStyleSheet(table, light_qss, dark_qss)


class SurfaceCard(QFrame):
    """Unified 1px-stroked rounded card container that adapts to light and dark themes."""

    def __init__(self, parent=None, *, subtle: bool = False, elevated: bool = False, radius: int = RADIUS_LG):
        super().__init__(parent)
        self._subtle = subtle
        self._elevated = elevated
        self._radius = radius
        self.setObjectName("DesignSurfaceCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def _apply_style(self):
        if self._elevated:
            bg = DesignTokens.surface_card_elevated()
        elif self._subtle:
            bg = DesignTokens.surface_subtle()
        else:
            bg = DesignTokens.surface_card()
        border = DesignTokens.border_subtle()
        self.setStyleSheet(
            f"#DesignSurfaceCard {{"
            f"  background-color: {rgba_css(bg)};"
            f"  border: 1px solid {rgba_css(border)};"
            f"  border-radius: {self._radius}px;"
            f"}}"
        )


class VerticalSeparator(QFrame):
    """Subtle 1px vertical divider for grouping toolbar controls."""

    def __init__(self, parent=None, height: int = 20):
        super().__init__(parent)
        self.setFixedSize(1, height)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def _apply_style(self):
        self.setStyleSheet(f"background-color: {rgba_css(DesignTokens.divider())}; border: none;")


class HorizontalSeparator(QFrame):
    """Subtle 1px horizontal divider."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(1)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def _apply_style(self):
        self.setStyleSheet(f"background-color: {rgba_css(DesignTokens.divider())}; border: none;")


class SemanticBadge(QLabel):
    """Compact pill badge with a 1px semantic border and subtle translucent fill."""

    def __init__(self, text: str = "", parent=None, *, tone: str = "neutral", show_dot: bool = True):
        super().__init__(text, parent)
        self._tone = tone
        self._show_dot = show_dot
        self.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        self.setFixedHeight(24)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def set_tone(self, tone: str):
        self._tone = tone
        self._apply_style()

    def _apply_style(self):
        pal = DesignTokens.semantic(self._tone)
        left_pad = 20 if self._show_dot else 10
        self.setStyleSheet(
            f"QLabel {{"
            f"  background-color: {rgba_css(pal['bg'])};"
            f"  border: 1px solid {rgba_css(pal['border'])};"
            f"  border-radius: 12px;"
            f"  color: {rgba_css(pal['text'])};"
            f"  font-size: 11px;"
            f"  font-weight: 600;"
            f"  padding: 0px 10px 0px {left_pad}px;"
            f"}}"
        )
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._show_dot:
            return
        pal = DesignTokens.semantic(self._tone)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        painter.setBrush(pal["dot"])
        cy = self.height() / 2.0
        painter.drawEllipse(QRectF(8.0, cy - 3.0, 6.0, 6.0))


class SoftToggleButton(PushButton):
    """Checkable or state-highlighted button with a refined soft translucent checked state.

    Keeps one solid primary CTA per screen by giving secondary toggles and filter pills
    a calm tinted surface + 1px accent/semantic stroke instead of solid primary fills.
    """

    def __init__(
        self,
        icon_or_text="",
        text: str | None = None,
        parent=None,
        *,
        tone: str = "accent",
        pill: bool = False,
        show_dot: bool = False,
        compact: bool = False,
        checkable: bool = True,
    ):
        super().__init__(parent=parent)
        if text is None and isinstance(icon_or_text, str):
            self._base_icon = None
            self.setText(icon_or_text)
        else:
            self._base_icon = icon_or_text
            self.setIcon(icon_or_text)
            self.setText(text or "")
        self._tone = tone
        self._pill = pill
        self._show_dot = show_dot and self._base_icon is None
        self._compact = compact
        self._active_highlight = False
        self.setCheckable(checkable)
        self.setFixedHeight(COMPACT_CONTROL_HEIGHT if compact else CONTROL_HEIGHT)
        setFont(self, 12 if compact else 13)
        self.toggled.connect(self._apply_style)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def set_tone(self, tone: str):
        self._tone = tone
        self._apply_style()

    def set_active_highlight(self, active: bool):
        """Highlight a non-checkable action button (e.g. configured prompt) with the soft active look."""
        self._active_highlight = bool(active)
        self._apply_style()

    def _is_soft_active(self) -> bool:
        return self.isChecked() or self._active_highlight

    def _apply_style(self, *_):
        pal = DesignTokens.semantic(self._tone)
        radius = (self.height() // 2) if self._pill else RADIUS_SM
        pad_v = 3 if self._compact else 5
        if self._show_dot:
            pad_l = 24
        elif self._base_icon is not None:
            pad_l = 32
        else:
            pad_l = 14 if self._pill else 12
        pad_r = 14 if self._pill else 12

        active = self._is_soft_active()
        if active:
            bg = pal["bg"]
            bg_hover = pal["bg_hover"]
            border = pal["border"]
            text_col = pal["text"]
        else:
            bg = DesignTokens.surface_subtle() if self._pill else QColor(0, 0, 0, 0)
            bg_hover = DesignTokens.surface_hover()
            border = DesignTokens.border_subtle() if self._pill else QColor(0, 0, 0, 0)
            text_col = DesignTokens.text_secondary() if self._pill else DesignTokens.text_primary()

        disabled_text = QColor(255, 255, 255, 92) if DesignTokens.is_dark() else QColor(0, 0, 0, 92)
        qss = f"""
            PushButton {{
                background-color: {rgba_css(bg)};
                border: 1px solid {rgba_css(border)};
                border-radius: {radius}px;
                color: {rgba_css(text_col)};
                padding: {pad_v}px {pad_r}px {pad_v}px {pad_l}px;
                font-weight: {'600' if active else '400'};
            }}
            PushButton:hover {{
                background-color: {rgba_css(bg_hover)};
                border: 1px solid {rgba_css(border if active else DesignTokens.border_subtle())};
                color: {rgba_css(pal['text'] if active else DesignTokens.text_primary())};
            }}
            PushButton:pressed {{
                background-color: {rgba_css(bg)};
            }}
            PushButton:disabled {{
                color: {rgba_css(disabled_text)};
                background-color: transparent;
                border: 1px solid transparent;
            }}
        """
        setCustomStyleSheet(self, qss, qss)

        if self._base_icon is not None and hasattr(self._base_icon, "colored"):
            if active:
                self.setIcon(self._base_icon.colored(pal["text"], pal["text"]))
            else:
                self.setIcon(self._base_icon)
        self.update()

    def sizeHint(self):
        hint = super().sizeHint()
        if self._show_dot:
            hint.setWidth(hint.width() + 14)
        elif self._base_icon is not None:
            hint.setWidth(hint.width() + 6)
        elif self._pill:
            hint.setWidth(hint.width() + 6)
        return hint

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._show_dot:
            return
        pal = DesignTokens.semantic(self._tone)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        dot_color = pal["dot"] if (self._is_soft_active() or self._tone != "accent") else DesignTokens.text_muted()
        if not self.isEnabled():
            dot_color = _with_alpha(dot_color, 90)
        painter.setBrush(dot_color)
        cy = self.height() / 2.0
        painter.drawEllipse(QRectF(10.0, cy - 3.0, 6.0, 6.0))


class CollapsibleGroupCard(ExpandGroupSettingCard):
    """ExpandGroupSettingCard with exact height calculation for fixed-height SettingCards and dynamic visibility.

    Fixes an upstream qfluentwidgets mismatch where SettingCard.sizeHint().height() (~36px)
    is smaller than its fixedHeight (70px), leaving cards half-open after collapsing.
    """

    def __init__(self, icon, title: str, content: str = None, parent=None):
        super().__init__(icon, title, content, parent)
        self.expandAni.finished.connect(self._on_expand_finished)

    def setContent(self, content: str):
        self.card.setContent(content)

    def _content_height(self) -> int:
        visible_widgets = [w for w in self.widgets if not w.isHidden()]
        if not visible_widgets:
            return 0
        row_heights = [max(w.sizeHint().height(), w.minimumHeight()) for w in visible_widgets]
        sep_count = max(0, len(visible_widgets) - 1)
        computed = sum(row_heights) + sep_count * 3
        layout_hint = self.viewLayout.sizeHint().height()
        return max(computed, layout_hint)

    def _sync_separators(self):
        seen_visible = False
        pending = None
        for idx in range(self.viewLayout.count()):
            item = self.viewLayout.itemAt(idx)
            w = item.widget() if item else None
            if w is None:
                continue
            if isinstance(w, GroupSeparator):
                if pending is not None:
                    pending.hide()
                pending = w
            elif not w.isHidden():
                if pending is not None:
                    pending.setVisible(seen_visible)
                    pending = None
                seen_visible = True
        if pending is not None:
            pending.hide()

    def set_group_widget_visible(self, widget: QWidget, visible: bool):
        widget.setVisible(visible)
        self._adjustViewSize()

    def _size_group_content(self):
        self._sync_separators()
        h = self._content_height()
        self.view.setFixedHeight(h)
        self.spaceWidget.setFixedHeight(h)
        self.scrollWidget.setFixedHeight(h * 2)
        self.verticalScrollBar().setRange(0, h)
        return h

    def _adjustViewSize(self):
        self.expandAni.stop()
        self._size_group_content()
        self._on_expand_finished()

    def setExpand(self, isExpand: bool):
        if self.isExpand == isExpand:
            return
        self.expandAni.stop()
        # Reverse from the exposed height, even if the last slide never finished.
        exposed = self.height() - self.card.height()
        h = self._size_group_content()
        start = max(0, min(h, h - exposed))
        end = 0 if isExpand else h

        self.isExpand = isExpand
        self.setProperty("isExpand", isExpand)
        self.setStyle(self.style())

        self.verticalScrollBar().setValue(start)
        self.expandAni.setStartValue(start)
        self.expandAni.setEndValue(end)
        self.expandAni.setDuration(max(65, round(170 * abs(end - start) / max(h, 1))))
        self.expandAni.start()
        self.card.expandButton.setExpand(isExpand)

    def _onExpandValueChanged(self):
        vh = self.view.height()
        base = self.card.height()
        self.setFixedHeight(max(base + vh - self.verticalScrollBar().value(), base))

    def _on_expand_finished(self):
        h = self.view.height()
        if self.isExpand:
            self.verticalScrollBar().setValue(0)
            self.setFixedHeight(self.card.height() + h)
        else:
            self.verticalScrollBar().setValue(h)
            self.setFixedHeight(self.card.height())


class PageHeader(QWidget):
    def __init__(self, title, description, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(PAGE_SPACING)
        text_layout = QVBoxLayout()
        text_layout.setSpacing(3)
        self.title_label = TitleLabel(title, self)
        setFont(self.title_label, 22, QFont.DemiBold)
        self.description_label = CaptionLabel(description, self)
        self.description_label.setWordWrap(True)
        text_layout.addWidget(self.title_label)
        text_layout.addWidget(self.description_label)
        layout.addLayout(text_layout, 1)
        self.actions = QHBoxLayout()
        self.actions.setSpacing(8)
        layout.addLayout(self.actions)
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)

    def _apply_style(self):
        self.description_label.setStyleSheet(
            f"color: {rgba_css(DesignTokens.text_muted())}; font-size: 12px;"
        )


class ElidedStatusLabel(CaptionLabel):
    """Keep the full task description accessible without widening the window."""

    def __init__(self, parent=None, *, mode=Qt.ElideMiddle):
        super().__init__(parent)
        self._mode = mode
        self.full_text = ""
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def setText(self, text):
        if self.full_text != text:
            self.full_text = text
            self.setToolTip(text)
            self.setAccessibleName(text)
            self._fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self):
        line = " ".join(self.full_text.splitlines())
        super().setText(self.fontMetrics().elidedText(line, self._mode, self.contentsRect().width()))


class TaskErrorBar(QFrame):
    """Keep the summary and full copyable error with the failed task."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("TaskErrorBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 8, 4)
        layout.setSpacing(8)
        self.message = CaptionLabel("", self)
        self.message.setTextFormat(Qt.PlainText)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.copy_button = PushButton(self.tr("复制报错"), self)
        self.copy_button.setFixedHeight(COMPACT_CONTROL_HEIGHT - 4)
        self.copy_button.clicked.connect(self._copy_error)
        layout.addWidget(self.message, 1)
        layout.addWidget(self.copy_button)
        self._error = ""
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)
        self.hide()

    def _apply_style(self):
        pal = DesignTokens.semantic("danger")
        self.setStyleSheet(
            f"#TaskErrorBar {{"
            f"  background-color: {rgba_css(pal['bg'])};"
            f"  border: 1px solid {rgba_css(pal['border'])};"
            f"  border-radius: {RADIUS_SM}px;"
            f"}}"
        )
        self.message.setStyleSheet(
            f"color: {rgba_css(pal['text'])}; font-size: 12px; font-weight: 500; background: transparent;"
        )

    def show_error(self, error):
        self._error = str(error).strip()
        summary = self._error.partition("\n")[0]
        self.message.setText(summary[:157] + "…" if len(summary) > 160 else summary)
        self.message.setToolTip(self._error)
        self.setVisible(bool(self._error))

    def clear(self):
        self.show_error("")

    def _copy_error(self):
        if self._error:
            QApplication.clipboard().setText(self._error)


class _TaskProgressMotion:
    """Animate forward progress only while the user can see it."""

    def setValue(self, value):
        animate = (self.isVisible() and self.minimum() < value < self.maximum()
                   and value >= self.value() and QApplication.isEffectEnabled(Qt.UI_General))
        if not animate:
            self.ani.stop()
        self.setUseAni(animate)
        super().setValue(value)

    def _settle(self):
        self.ani.stop()
        self.setVal(self.value())

    def hideEvent(self, event):
        self._settle()
        super().hideEvent(event)

    def error(self):
        self._settle()
        super().error()

    def pause(self):
        self._settle()
        super().pause()


class TaskProgressBar(_TaskProgressMotion, ProgressBar):
    pass


class TaskProgressRing(_TaskProgressMotion, ProgressRing):
    pass


class _VisibleBusyMotion:
    """Tie the infinite animation to actual visibility, including parent page changes."""

    def showEvent(self, event):
        super().showEvent(event)
        self.start()

    def hideEvent(self, event):
        self.stop()
        super().hideEvent(event)


class TaskBusyBar(_VisibleBusyMotion, IndeterminateProgressBar):
    pass


class TaskBusyRing(_VisibleBusyMotion, IndeterminateProgressRing):
    pass


class TaskProgressWidget(QWidget):
    """Show measured progress separately from preparation and elapsed time."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.status_label = CaptionLabel(self.tr("准备就绪"), self)
        self.status_label.setMinimumWidth(100)
        self.status_label.setMaximumWidth(300)
        self.status_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.progress_bar = TaskProgressBar(self)
        self.busy_bar = TaskBusyBar(self, start=False)
        self.percent_label = CaptionLabel("", self)
        self.percent_label.setFixedWidth(48)
        self.percent_label.setFont(mono_font(12, QFont.Medium))
        self.percent_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.elapsed_label = CaptionLabel("", self)
        self.elapsed_label.setFont(mono_font(12))
        layout.addWidget(self.status_label)
        layout.addWidget(self.progress_bar, 1)
        layout.addWidget(self.busy_bar, 1)
        layout.addWidget(self.percent_label)
        layout.addWidget(self.elapsed_label)
        layout.addStretch(0)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._update_elapsed)
        self._started_at = None
        self._apply_style()
        _connect_theme_listener(self, self._apply_style)
        self.reset()

    def _apply_style(self):
        muted = rgba_css(DesignTokens.text_muted())
        self.status_label.setStyleSheet(f"color: {rgba_css(DesignTokens.text_secondary())}; font-size: 12px;")
        self.percent_label.setStyleSheet(f"color: {muted};")
        self.elapsed_label.setStyleSheet(f"color: {muted};")

    def begin(self, status):
        self.progress_bar.resume()
        self._started_at = time.monotonic()
        self._update_elapsed()
        self.timer.start()
        self.elapsed_label.show()
        self.percent_label.show()
        self.update_progress(0, status)

    def update_progress(self, value, status):
        value = max(0, min(int(value), 100))
        status = re.sub(r"^\s*\d+(?:\.\d+)?\s*%\s*", "", status)
        self.status_label.setText(status)
        self.status_label.setToolTip(status)
        self.percent_label.setText(f"{value}%" if value else "—")
        self.progress_bar.setValue(value)
        self.progress_bar.setVisible(value > 0)
        self.busy_bar.setVisible(value == 0)

    def finish(self, status):
        self.update_progress(100, status)
        self._stop_clock()

    def fail(self, status):
        self._stop_clock()
        self.busy_bar.hide()
        self.progress_bar.show()
        self.progress_bar.error()
        self.status_label.setText(status)
        self.status_label.setToolTip(status)

    def cancel(self, status):
        self._stop_clock()
        self.busy_bar.hide()
        self.progress_bar.show()
        self.progress_bar.pause()
        self.status_label.setText(status)
        self.status_label.setToolTip(status)

    def reset(self, status=None):
        self._stop_clock()
        for widget in (self.progress_bar, self.busy_bar, self.percent_label, self.elapsed_label):
            widget.hide()
        self.status_label.setText(status or self.tr("准备就绪"))
        self.status_label.setToolTip("")

    def _update_elapsed(self):
        if self._started_at is None:
            return
        seconds = max(0, int(time.monotonic() - self._started_at))
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        self.elapsed_label.setText(self.tr("已用时 {0}").format(f"{hours:02d}:{minutes:02d}:{seconds:02d}"))

    def _stop_clock(self):
        self._update_elapsed()
        self.timer.stop()
        self._started_at = None
