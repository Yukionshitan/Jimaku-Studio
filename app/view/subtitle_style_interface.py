import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

from PyQt5.QtCore import QEvent, QSignalBlocker, Qt, QTimer, pyqtSignal
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from PyQt5.QtGui import QColor, QFontDatabase
from PyQt5.QtWidgets import (
    QFileDialog, QHBoxLayout, QLayout, QMessageBox, QSizePolicy, QVBoxLayout, QWidget, QWIDGETSIZE_MAX,
)
from qfluentwidgets import BodyLabel, CaptionLabel, CardWidget
from qfluentwidgets import FluentIcon as FIF
from qfluentwidgets import (
    FlowLayout,
    ImageLabel,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBoxBase,
    PrimaryPushButton,
    PushButton,
    PushSettingCard,
    ScrollArea,
    SearchLineEdit,
    SegmentedWidget,
    SettingCardGroup,
    TransparentPushButton,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    DesignTokens,
    PAGE_MARGINS,
    PAGE_SPACING,
    PageHeader,
    RADIUS_MD,
    SurfaceCard,
    TaskBusyRing,
    apply_page_font,
    rgba_css,
)
from app.components.MySettingCard import (
    ColorSettingCard,
    ComboBoxSettingCard,
    DoubleSpinBoxSettingCard,
    SpinBoxSettingCard,
)
from app.config import ASSETS_PATH
from app.core.utils.atomic_io import atomic_write_text
from app.core.utils.get_subtitle_style import (
    USER_SUBTITLE_STYLE_PATH, get_subtitle_style_path, list_subtitle_styles, valid_style_name,
)
from app.core.utils.subtitle_preview import generate_preview

PERVIEW_TEXTS = {
    "长文本": (
        "This is a long text used for testing subtitle preview and style settings.",
        "这是一段用于测试字幕预览和样式设置的长文本内容",
    ),
    "中文本": (
        "Welcome to apply for the prestigious South China Normal University!",
        "欢迎报考百年名校华南师范大学",
    ),
    "短文本": ("Elementary school students know this", "小学二年级的都知道"),
}

DEFAULT_BG_LANDSCAPE = {
    "path": ASSETS_PATH / "default_bg_landscape.png",
    "width": 1280,
    "height": 720,
}
DEFAULT_BG_PORTRAIT = {
    "path": ASSETS_PATH / "default_bg_portrait.png",
    "width": 480,
    "height": 852,
}


class PreviewThread(CancellableThread):
    previewReady = pyqtSignal(str)
    previewError = pyqtSignal(str)

    def __init__(
        self,
        style_str: str,
        preview_text: Tuple[str, Optional[str]],
        bg_path: str,
        width: int,
        height: int,
    ):
        """
        Args:
            style_str: ASS 样式字符串
            preview_text: 预览文本元组 (主字幕, 副字幕), 副字幕可选
        """
        super().__init__()
        self.style_str = style_str
        self.preview_text = preview_text
        self.bg_path = bg_path
        self.width = width
        self.height = height

    @cancellable_run
    def run(self):
        try:
            preview_path = generate_preview(
                style_str=self.style_str,
                preview_text=self.preview_text,
                bg_path=self.bg_path,
                width=self.width,
                height=self.height,
            )
            if not self.isInterruptionRequested():
                self.previewReady.emit(preview_path)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.previewError.emit(str(error))


class SubtitleStyleInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("SubtitleStyleInterface")
        self.setWindowTitle(self.tr("字幕样式配置"))
        self._closing = False
        self.preview_thread = None
        self._preview_dirty = False
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._start_preview)

        # 创建主布局
        self.mainLayout = QVBoxLayout(self)
        self.mainLayout.setContentsMargins(*PAGE_MARGINS)
        self.mainLayout.setSpacing(PAGE_SPACING)
        self.page_header = PageHeader(self.tr("字幕样式"), self.tr("调整字体、颜色与排布，预览烧录效果"), self)
        self.pane_tabs = SegmentedWidget(self.page_header)
        self.pane_tabs.setFixedHeight(34)
        self.pane_tabs.addItem("settings", self.tr("样式参数"))
        self.pane_tabs.addItem("preview", self.tr("预览与预设"))
        self.pane_tabs.setCurrentItem("settings")
        self.pane_tabs.hide()
        self.page_header.actions.addWidget(self.pane_tabs)
        self.mainLayout.addWidget(self.page_header)
        self.hBoxLayout = QHBoxLayout()
        self.hBoxLayout.setSpacing(PAGE_SPACING)
        self.mainLayout.addLayout(self.hBoxLayout, 1)

        # 初始化界面组件
        self._initSettingsArea()
        self._initPreviewArea()
        self._initSettingCards()
        self._initLayout()
        self._initStyle()
        apply_page_font(self)

        # 添加一个标志位来控制是否触发onSettingChanged
        self._loading_style = False
        self._style_dirty = False
        self._loaded_style = ""

        # 设置初始值,加载样式
        self._initializing = True
        self.__setValues()

        # 连接信号
        self.connectSignals()
        self._initializing = False

    def _initSettingsArea(self):
        """初始化左侧设置区域"""
        self.settingsScrollArea = ScrollArea()
        self.settingsScrollArea.setMinimumWidth(350)
        self.settingsWidget = QWidget()
        self.settingsLayout = QVBoxLayout(self.settingsWidget)
        self.settingsLayout.setContentsMargins(0, 0, 0, 0)
        self.settingsLayout.setSpacing(20)
        self.settingsScrollArea.setWidget(self.settingsWidget)
        self.settingsScrollArea.setWidgetResizable(True)

        # 创建设置组
        self.layoutGroup = SettingCardGroup(self.tr("字幕排布"), self.settingsWidget)
        self.mainGroup = SettingCardGroup(self.tr("主字幕样式"), self.settingsWidget)
        self.subGroup = SettingCardGroup(self.tr("副字幕样式"), self.settingsWidget)
        self.previewGroup = SettingCardGroup(self.tr("预览设置"), self.settingsWidget)

    def _initPreviewArea(self):
        """初始化右侧预览区域"""
        self.previewCard = CardWidget()
        self.previewLayout = QVBoxLayout(self.previewCard)
        self.previewLayout.setContentsMargins(20, 20, 20, 20)
        self.previewLayout.setSpacing(16)

        # 顶部预览区域
        self.previewTopWidget = QWidget()
        self.previewTopWidget.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.previewTopWidget.setFixedHeight(430)
        self.previewTopLayout = QVBoxLayout(self.previewTopWidget)
        # ImageLabel uses a fixed size. Its previous width must not constrain the viewport.
        self.previewTopLayout.setSizeConstraint(QLayout.SetNoConstraint)
        self.previewTopLayout.setContentsMargins(0, 0, 0, 0)

        self.previewImage = ImageLabel()
        self.previewImage.setBorderRadius(8, 8, 8, 8)
        self.previewImage.setAlignment(Qt.AlignCenter)
        self.previewTopLayout.addWidget(self.previewImage, 0, Qt.AlignCenter)
        self.previewTopLayout.setAlignment(Qt.AlignVCenter)

        # 轻量渲染状态条（预览渲染中显示）
        self.previewBusyBar = QWidget(self.previewCard)
        busy_lay = QHBoxLayout(self.previewBusyBar)
        busy_lay.setContentsMargins(0, 0, 0, 0)
        busy_lay.setSpacing(6)
        self.previewBusyRing = TaskBusyRing(self.previewBusyBar, start=False)
        self.previewBusyRing.setFixedSize(16, 16)
        self.previewBusyRing.setStrokeWidth(2)
        self.previewBusyLabel = CaptionLabel(self.tr("正在渲染预览…"), self.previewBusyBar)
        busy_lay.addStretch(1)
        busy_lay.addWidget(self.previewBusyRing)
        busy_lay.addWidget(self.previewBusyLabel)
        busy_lay.addStretch(1)
        self.previewBusyBar.hide()

        # 底部紧凑预设管理区（替代原 6 张竖排大卡片，1080p 屏幕可一屏同时查看预览与预设按钮）
        self.previewBottomWidget = SurfaceCard(self.previewCard, subtle=True, radius=RADIUS_MD)
        self.previewBottomLayout = QVBoxLayout(self.previewBottomWidget)
        self.previewBottomLayout.setContentsMargins(12, 10, 12, 10)
        self.previewBottomLayout.setSpacing(8)

        self.styleNameComboBox = ComboBoxSettingCard(
            FIF.VIEW, self.tr("样式预设"), self.tr("选择已保存的字幕样式"), texts=[]
        )
        self.styleStatus = CaptionLabel("", self.previewBottomWidget)
        self.styleStatus.setWordWrap(True)

        actions_wrap = QWidget(self.previewBottomWidget)
        actions_flow = FlowLayout(actions_wrap, needAni=False, isTight=True)
        actions_flow.setContentsMargins(0, 0, 0, 0)
        actions_flow.setHorizontalSpacing(8)
        actions_flow.setVerticalSpacing(6)

        self.saveStyleButton = PrimaryPushButton(FIF.SAVE, self.tr("保存样式"), actions_wrap)
        self.newStyleButton = PushButton(FIF.ADD, self.tr("新建预设"), actions_wrap)
        self.restoreStyleButton = TransparentPushButton(FIF.HISTORY, self.tr("恢复默认"), actions_wrap)
        self.deleteStyleButton = TransparentPushButton(FIF.DELETE, self.tr("删除"), actions_wrap)
        self.openStyleFolderButton = TransparentPushButton(FIF.FOLDER, self.tr("打开目录"), actions_wrap)
        for btn in (
            self.saveStyleButton,
            self.newStyleButton,
            self.restoreStyleButton,
            self.deleteStyleButton,
            self.openStyleFolderButton,
        ):
            btn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
            actions_flow.addWidget(btn)

        self.previewBottomLayout.addWidget(self.styleNameComboBox)
        self.previewBottomLayout.addWidget(self.styleStatus)
        self.previewBottomLayout.addWidget(actions_wrap)

        self.previewLayout.addWidget(self.previewTopWidget)
        self.previewLayout.addWidget(self.previewBusyBar)
        self.previewLayout.addWidget(self.previewBottomWidget)
        self.previewLayout.addStretch(1)

    def _initSettingCards(self):
        """初始化所有设置卡片"""
        # 字幕排布设置
        self.layoutCard = ComboBoxSettingCard(
            FIF.ALIGNMENT,
            self.tr("字幕排布"),
            self.tr("设置主字幕和副字幕的显示方式"),
            texts=["译文在上", "原文在上", "仅译文", "仅原文"],
        )

        # 垂直间距
        self.verticalSpacingCard = SpinBoxSettingCard(
            FIF.ALIGNMENT,
            self.tr("垂直间距"),
            self.tr("设置字幕的垂直间距"),
            minimum=8,
            maximum=500,
        )

        # 主字幕样式设置
        self.mainFontCard = ComboBoxSettingCard(
            FIF.FONT,
            self.tr("主字幕字体"),
            self.tr("设置主字幕的字体"),
            texts=["Arial"],
        )

        self.mainSizeCard = SpinBoxSettingCard(
            FIF.FONT_SIZE,
            self.tr("主字幕字号"),
            self.tr("设置主字幕的大小"),
            minimum=8,
            maximum=1000,
        )

        self.mainSpacingCard = DoubleSpinBoxSettingCard(
            FIF.ALIGNMENT,
            self.tr("主字幕间距"),
            self.tr("设置主字幕的字符间距"),
            minimum=0.0,
            maximum=20.0,
            decimals=1,
        )

        self.mainColorCard = ColorSettingCard(
            QColor(255, 255, 255),
            FIF.PALETTE,
            self.tr("主字幕颜色"),
            self.tr("设置主字幕的颜色"),
        )

        self.mainOutlineColorCard = ColorSettingCard(
            QColor(0, 0, 0),
            FIF.PALETTE,
            self.tr("主字幕边框颜色"),
            self.tr("设置主字幕的边框颜色"),
        )

        self.mainOutlineSizeCard = DoubleSpinBoxSettingCard(
            FIF.ZOOM,
            self.tr("主字幕边框大小"),
            self.tr("设置主字幕的边框粗细"),
            minimum=0.0,
            maximum=20.0,
            decimals=1,
        )

        # 副字幕样式设置
        self.subFontCard = ComboBoxSettingCard(
            FIF.FONT,
            self.tr("副字幕字体"),
            self.tr("设置副字幕的字体"),
            texts=["Arial"],
        )

        self.subSizeCard = SpinBoxSettingCard(
            FIF.FONT_SIZE,
            self.tr("副字幕字号"),
            self.tr("设置副字幕的大小"),
            minimum=8,
            maximum=1000,
        )

        self.subSpacingCard = DoubleSpinBoxSettingCard(
            FIF.ALIGNMENT,
            self.tr("副字幕间距"),
            self.tr("设置副字幕的字符间距"),
            minimum=0.0,
            maximum=20.0,
            decimals=1,
        )

        self.subColorCard = ColorSettingCard(
            QColor(255, 255, 255),
            FIF.PALETTE,
            self.tr("副字幕颜色"),
            self.tr("设置副字幕的颜色"),
        )

        self.subOutlineColorCard = ColorSettingCard(
            QColor(0, 0, 0),
            FIF.PALETTE,
            self.tr("副字幕边框颜色"),
            self.tr("设置副字幕的边框颜色"),
        )

        self.subOutlineSizeCard = DoubleSpinBoxSettingCard(
            FIF.ZOOM,
            self.tr("副字幕边框大小"),
            self.tr("设置副字幕的边框粗细"),
            minimum=0.0,
            maximum=20.0,
            decimals=1,
        )

        # 预览设置
        self.previewTextCard = ComboBoxSettingCard(
            FIF.MESSAGE,
            self.tr("预览文字"),
            self.tr("设置预览显示的文字内容"),
            texts=PERVIEW_TEXTS.keys(),
            parent=self.previewGroup,
        )

        self.orientationCard = ComboBoxSettingCard(
            FIF.LAYOUT,
            self.tr("预览方向"),
            self.tr("设置预览图片的显示方向"),
            texts=["横屏", "竖屏"],
            parent=self.previewGroup,
        )

        self.previewImageCard = PushSettingCard(
            self.tr("选择图片"),
            FIF.PHOTO,
            self.tr("预览背景"),
            self.tr("使用默认预览背景"),
            parent=self.previewGroup,
        )
        self.resetPreviewBgBtn = TransparentPushButton(FIF.HISTORY, self.tr("恢复默认"), self.previewImageCard)
        self.resetPreviewBgBtn.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.resetPreviewBgBtn.clicked.connect(self._reset_preview_background)
        self.previewImageCard.hBoxLayout.addSpacing(6)
        self.previewImageCard.hBoxLayout.addWidget(self.resetPreviewBgBtn, 0, Qt.AlignRight)

        self.fontFilterInput = SearchLineEdit(self.settingsWidget)
        self.fontFilterInput.setPlaceholderText(self.tr("筛选字体名称（同时过滤主/副字幕字体下拉列表）…"))
        self.fontFilterInput.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.fontFilterInput.textChanged.connect(self._filter_font_lists)

    def _initLayout(self):
        """初始化布局"""
        # 添加卡片到组
        self.layoutGroup.addSettingCard(self.layoutCard)
        self.layoutGroup.addSettingCard(self.verticalSpacingCard)
        self.mainGroup.addSettingCard(self.mainFontCard)
        self.mainGroup.addSettingCard(self.mainSizeCard)
        self.mainGroup.addSettingCard(self.mainSpacingCard)
        self.mainGroup.addSettingCard(self.mainColorCard)
        self.mainGroup.addSettingCard(self.mainOutlineColorCard)
        self.mainGroup.addSettingCard(self.mainOutlineSizeCard)

        self.subGroup.addSettingCard(self.subFontCard)
        self.subGroup.addSettingCard(self.subSizeCard)
        self.subGroup.addSettingCard(self.subSpacingCard)
        self.subGroup.addSettingCard(self.subColorCard)
        self.subGroup.addSettingCard(self.subOutlineColorCard)
        self.subGroup.addSettingCard(self.subOutlineSizeCard)

        self.previewGroup.addSettingCard(self.previewTextCard)
        self.previewGroup.addSettingCard(self.orientationCard)
        self.previewGroup.addSettingCard(self.previewImageCard)

        # 添加组到布局
        self.settingsLayout.addWidget(self.layoutGroup)
        self.settingsLayout.addWidget(self.fontFilterInput)
        self.settingsLayout.addWidget(self.mainGroup)
        self.settingsLayout.addWidget(self.subGroup)
        self.settingsLayout.addWidget(self.previewGroup)
        self.settingsLayout.addStretch(1)

        # 添加左右两侧到主布局
        self.hBoxLayout.addWidget(self.settingsScrollArea)
        self.previewScrollArea = ScrollArea(self)
        self.previewScrollArea.setWidgetResizable(True)
        self.previewScrollArea.setWidget(self.previewCard)
        self.previewScrollArea.viewport().setAutoFillBackground(False)
        self.previewScrollArea.viewport().installEventFilter(self)
        self.previewCard.setAutoFillBackground(False)
        self.hBoxLayout.addWidget(self.previewScrollArea, 1)
        self.pane_tabs.currentItemChanged.connect(self._sync_panes)

    def _initStyle(self):
        """初始化样式"""
        self.settingsWidget.setObjectName("settingsWidget")
        self.setStyleSheet(
            """        
            SubtitleStyleInterface, #settingsWidget {
                background-color: transparent;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """
        )

    def __setValues(self):
        """设置初始值"""
        # 设置字幕排布
        self.layoutCard.comboBox.setCurrentText(cfg.get(cfg.subtitle_layout))
        # 设置字幕样式
        self.styleNameComboBox.comboBox.setCurrentText(cfg.get(cfg.subtitle_style_name))

        # 获取系统字体,设置comboBox的选项
        fontDatabase = QFontDatabase()
        self._all_font_families = list(fontDatabase.families())
        self.mainFontCard.addItems(self._all_font_families)
        self.subFontCard.addItems(self._all_font_families)

        # 设置字体选项框最大显示数量
        self.mainFontCard.comboBox.setMaxVisibleItems(12)
        self.subFontCard.comboBox.setMaxVisibleItems(12)
        self._refresh_preview_bg_status()
        self._sync_layout_dependencies()

        # 获取样式目录下的所有txt文件名
        style_files = list_subtitle_styles()
        self.styleNameComboBox.comboBox.addItems(style_files)

        # 加载默认样式
        subtitle_style_name = cfg.get(cfg.subtitle_style_name)
        if subtitle_style_name in style_files:
            self.loadStyle(subtitle_style_name)
            self.styleNameComboBox.comboBox.setCurrentText(subtitle_style_name)
        else:
            self.loadStyle(style_files[0])
            self.styleNameComboBox.comboBox.setCurrentText(style_files[0])

    def connectSignals(self):
        """连接所有设置变更的信号到预览更新函数"""
        # 字幕排布
        self.layoutCard.currentTextChanged.connect(self._sync_layout_dependencies)
        self.layoutCard.currentTextChanged.connect(self.updatePreview)
        self.layoutCard.currentTextChanged.connect(
            lambda: cfg.set(cfg.subtitle_layout, self.layoutCard.comboBox.currentText())
        )
        # 垂直间距
        self.verticalSpacingCard.spinBox.valueChanged.connect(self.onSettingChanged)

        # 主字幕样式
        self.mainFontCard.currentTextChanged.connect(self.onSettingChanged)
        self.mainSizeCard.spinBox.valueChanged.connect(self.onSettingChanged)
        self.mainSpacingCard.spinBox.valueChanged.connect(self.onSettingChanged)
        self.mainColorCard.colorChanged.connect(self.onSettingChanged)
        self.mainOutlineColorCard.colorChanged.connect(self.onSettingChanged)
        self.mainOutlineSizeCard.spinBox.valueChanged.connect(self.onSettingChanged)

        # 副字幕样式
        self.subFontCard.currentTextChanged.connect(self.onSettingChanged)
        self.subSizeCard.spinBox.valueChanged.connect(self.onSettingChanged)
        self.subSpacingCard.spinBox.valueChanged.connect(self.onSettingChanged)
        self.subColorCard.colorChanged.connect(self.onSettingChanged)
        self.subOutlineColorCard.colorChanged.connect(self.onSettingChanged)
        self.subOutlineSizeCard.spinBox.valueChanged.connect(self.onSettingChanged)

        # 预览设置
        self.previewTextCard.currentTextChanged.connect(self.updatePreview)
        self.orientationCard.currentTextChanged.connect(self.onOrientationChanged)
        self.previewImageCard.clicked.connect(self.selectPreviewImage)

        # 连接样式切换信号
        self.styleNameComboBox.currentTextChanged.connect(self._select_style)
        self.newStyleButton.clicked.connect(self.createNewStyle)
        self.saveStyleButton.clicked.connect(self._save_selected_style)
        self.restoreStyleButton.clicked.connect(self._restore_default_style)
        self.deleteStyleButton.clicked.connect(self._delete_selected_style)
        self.openStyleFolderButton.clicked.connect(self.on_open_style_folder_clicked)

        # 连接字幕排布信号
        self.layoutCard.comboBox.currentTextChanged.connect(
            signalBus.subtitle_layout_changed
        )
        signalBus.subtitle_layout_changed.connect(self.on_subtitle_layout_changed)

    def on_open_style_folder_clicked(self):
        """打开样式文件夹"""
        USER_SUBTITLE_STYLE_PATH.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(USER_SUBTITLE_STYLE_PATH)
        elif sys.platform == "darwin":  # macOS
            subprocess.run(["open", USER_SUBTITLE_STYLE_PATH])
        else:  # Linux
            subprocess.run(["xdg-open", USER_SUBTITLE_STYLE_PATH])

    def on_subtitle_layout_changed(self, layout: str):
        cfg.subtitle_layout.value = layout
        self.layoutCard.setCurrentText(layout)

    def _filter_font_lists(self, query: str):
        needle = (query or "").strip().lower()
        all_fonts = getattr(self, "_all_font_families", [])
        if not all_fonts:
            return
        for card in (self.mainFontCard, self.subFontCard):
            combo = card.comboBox
            current = combo.currentText()
            filtered = [f for f in all_fonts if not needle or needle in f.lower()]
            if current and current not in filtered:
                filtered.insert(0, current)
            with QSignalBlocker(combo):
                combo.clear()
                combo.addItems(filtered)
                if current:
                    combo.setCurrentText(current)

    def _sync_layout_dependencies(self, *_):
        layout = self.layoutCard.comboBox.currentText()
        is_single = layout in ("仅译文", "仅原文")
        self.subGroup.setEnabled(not is_single)
        self.verticalSpacingCard.setEnabled(not is_single)
        self.verticalSpacingCard.setContent(
            self.tr("当前为单语排布，副字幕样式与双语间距不生效")
            if is_single
            else self.tr("设置字幕的垂直间距")
        )

    def _refresh_preview_bg_status(self):
        user_bg = str(cfg.get(cfg.subtitle_preview_image) or "").strip()
        defaults = {str(Path(DEFAULT_BG_LANDSCAPE["path"])), str(Path(DEFAULT_BG_PORTRAIT["path"]))}
        is_custom = bool(user_bg and user_bg not in defaults and Path(user_bg).is_file())
        self.resetPreviewBgBtn.setVisible(is_custom)
        self.previewImageCard.setContent(
            self.tr("自定义背景：{0}").format(Path(user_bg).name) if is_custom else self.tr("使用默认预览背景")
        )

    def _reset_preview_background(self):
        self.onOrientationChanged()

    def onOrientationChanged(self):
        """当预览方向改变时调用"""
        orientation = self.orientationCard.comboBox.currentText()
        preview_image = (
            DEFAULT_BG_LANDSCAPE if orientation == "横屏" else DEFAULT_BG_PORTRAIT
        )
        cfg.set(cfg.subtitle_preview_image, str(Path(preview_image["path"])))
        self._refresh_preview_bg_status()
        self.updatePreview()

    def onSettingChanged(self):
        """当任何设置改变时调用"""
        # 如果正在加载样式，不触发更新
        if self._loading_style:
            return

        self.updatePreview()
        self._style_dirty = True
        self._update_style_actions()

    def selectPreviewImage(self):
        """选择预览背景图片"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("选择背景图片"),
            "",
            self.tr("图片文件") + " (*.png *.jpg *.jpeg)",
        )
        if file_path:
            cfg.set(cfg.subtitle_preview_image, file_path)
            self._refresh_preview_bg_status()
            self.updatePreview()

    def generateAssStyles(self) -> str:
        """生成 ASS 样式字符串"""
        style_format = "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding"

        # 从控件获取当前设置
        # 获取垂直间距
        vertical_spacing = int(
            self.verticalSpacingCard.spinBox.value()
        )  # 转换为ASS单位

        # 提取主字幕样式元素
        main_font = self.mainFontCard.comboBox.currentText()
        main_size = self.mainSizeCard.spinBox.value()

        # 获取颜色值并转换为 ASS 格式 (AABBGGRR)
        main_color_hex = self.mainColorCard.colorPicker.color.name()
        main_outline_hex = self.mainOutlineColorCard.colorPicker.color.name()
        main_color = (
            f"&H00{main_color_hex[5:7]}{main_color_hex[3:5]}{main_color_hex[1:3]}"
        )
        main_outline_color = (
            f"&H00{main_outline_hex[5:7]}{main_outline_hex[3:5]}{main_outline_hex[1:3]}"
        )
        main_spacing = self.mainSpacingCard.spinBox.value()
        main_outline_size = self.mainOutlineSizeCard.spinBox.value()

        # 提取副字幕样式元素
        sub_font = self.subFontCard.comboBox.currentText()
        sub_size = self.subSizeCard.spinBox.value()

        # 获取颜色值并转换为 ASS 格式 (AABBGGRR)
        sub_color_hex = self.subColorCard.colorPicker.color.name()
        sub_outline_hex = self.subOutlineColorCard.colorPicker.color.name()
        sub_color = f"&H00{sub_color_hex[5:7]}{sub_color_hex[3:5]}{sub_color_hex[1:3]}"
        sub_outline_color = (
            f"&H00{sub_outline_hex[5:7]}{sub_outline_hex[3:5]}{sub_outline_hex[1:3]}"
        )
        sub_spacing = self.subSpacingCard.spinBox.value()
        sub_outline_size = self.subOutlineSizeCard.spinBox.value()

        # 生成样式字符串
        main_style = f"Style: Default,{main_font},{main_size},{main_color},&H000000FF,{main_outline_color},&H00000000,-1,0,0,0,100,100,{main_spacing},0,1,{main_outline_size},0,2,10,10,{vertical_spacing},1,\q1"
        sub_style = f"Style: Secondary,{sub_font},{sub_size},{sub_color},&H000000FF,{sub_outline_color},&H00000000,-1,0,0,0,100,100,{sub_spacing},0,1,{sub_outline_size},0,2,10,10,{vertical_spacing},1,\q1"

        return f"[V4+ Styles]\n{style_format}\n{main_style}\n{sub_style}"

    def stop_background_tasks(self):
        self._closing = True
        self._preview_dirty = False
        self._preview_timer.stop()
        worker = self.preview_thread
        if worker and worker.isRunning():
            worker.stop()
            return worker
        return None

    def closeEvent(self, event):
        self.stop_background_tasks()
        super().closeEvent(event)

    def updatePreview(self):
        """更新预览图片"""
        if self._closing:
            return
        self._preview_dirty = True
        self._preview_timer.start()

    def _start_preview(self):
        if self._closing:
            return
        # A preview uses shared ASS/image files. Coalesce quick edits and keep
        # one worker alive until it has really finished writing those files.
        if self.preview_thread is not None and self.preview_thread.isRunning():
            return
        self._preview_dirty = False
        # 生成 ASS 样式字符串
        style_str = self.generateAssStyles()

        # 获取预览文本
        main_text, sub_text = PERVIEW_TEXTS[self.previewTextCard.comboBox.currentText()]

        # 字幕布局
        layout = self.layoutCard.comboBox.currentText()
        if layout == "译文在上":
            main_text, sub_text = sub_text, main_text
        elif layout == "原文在上":
            main_text, sub_text = main_text, sub_text
        elif layout == "仅译文":
            main_text, sub_text = sub_text, None
        elif layout == "仅原文":
            main_text, sub_text = main_text, None

        # 获取预览方向
        orientation = self.orientationCard.comboBox.currentText()
        default_preview = DEFAULT_BG_LANDSCAPE if orientation == "横屏" else DEFAULT_BG_PORTRAIT
        
        # 检查是否存在用户自定义背景图片
        user_bg_path = cfg.get(cfg.subtitle_preview_image)
        if user_bg_path and Path(user_bg_path).exists():
            path = user_bg_path
            # 可以保持默认宽高或获取实际图片宽高
            width = default_preview["width"]
            height = default_preview["height"]
        else:
            path = default_preview["path"]
            width = default_preview["width"]
            height = default_preview["height"]

        # 创建预览线程
        thread = PreviewThread(
            style_str=style_str,
            preview_text=(main_text, sub_text),
            bg_path=path,
            width=width,
            height=height,
        )
        self.preview_thread = thread
        self.previewBusyBar.show()
        thread.previewReady.connect(self.onPreviewReady)
        thread.previewError.connect(self.onPreviewError)
        thread.finished.connect(lambda: self._on_preview_finished(thread))
        thread.start()

    def _on_preview_finished(self, thread):
        if self.preview_thread is thread:
            self.preview_thread = None
            if not self._preview_dirty:
                self.previewBusyBar.hide()
        thread.deleteLater()
        if self._preview_dirty:
            self._preview_timer.start()

    def onPreviewError(self, error):
        if not self._closing and not self._preview_dirty:
            InfoBar.warning(self.tr("预览失败"), str(error), duration=5000, parent=self)

    def onPreviewReady(self, preview_path):
        """预览图片生成完成的回调"""
        if self._closing or self._preview_dirty:
            return
        self.previewImage.setImage(preview_path)
        self.updatePreviewImage()

    def updatePreviewImage(self):
        if self.previewImage.isNull():
            return
        viewport = self.previewScrollArea.viewport()
        margins = self.previewLayout.contentsMargins()
        width = max(1, viewport.width() - margins.left() - margins.right())
        height = max(1, min(420, viewport.height() - margins.top() - margins.bottom()))
        size = self.previewImage.image.size().scaled(width, height, Qt.KeepAspectRatio)
        self.previewImage.setScaledSize(size)
        self.previewTopWidget.setFixedHeight(size.height())

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize and obj is self.previewScrollArea.viewport():
            self.updatePreviewImage()
        return super().eventFilter(obj, event)

    def _sync_panes(self):
        settings_width = self.settingsScrollArea.minimumWidth()
        required = settings_width + self.hBoxLayout.spacing() + self.previewCard.minimumSizeHint().width()
        compact = self.mainLayout.contentsRect().width() < required
        self.pane_tabs.setVisible(compact)
        self.settingsScrollArea.setMaximumWidth(QWIDGETSIZE_MAX if compact else settings_width)
        preview = self.pane_tabs.currentRouteKey() == "preview"
        self.settingsScrollArea.setVisible(not compact or not preview)
        self.previewScrollArea.setVisible(not compact or preview)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_panes()

    def loadStyle(self, style_name):
        """加载指定样式"""
        style_path = get_subtitle_style_path(style_name)
        if style_path is None:
            return

        # 设置标志位，防止触发onSettingChanged
        self._loading_style = True

        with open(style_path, "r", encoding="utf-8") as f:
            style_content = f.read()

        # 解析样式内容
        for line in style_content.split("\n"):
            if line.startswith("Style: Default"):
                # 解析主字幕样式
                parts = line.split(",")
                self.mainFontCard.setCurrentText(parts[1])
                self.mainSizeCard.spinBox.setValue(int(parts[2]))

                vertical_spacing = int(parts[21])
                self.verticalSpacingCard.spinBox.setValue(vertical_spacing)

                # 将 &HAARRGGBB 格式转换为 QColor
                primary_color = parts[3].strip()
                if primary_color.startswith("&H"):
                    # 移除 &H 前缀,转换为 RGB
                    color_hex = primary_color[2:]
                    alpha = int(color_hex[0:2], 16)
                    blue = int(color_hex[2:4], 16)
                    green = int(color_hex[4:6], 16)
                    red = int(color_hex[6:8], 16)
                    self.mainColorCard.setColor(QColor(red, green, blue, alpha))

                outline_color = parts[5].strip()
                if outline_color.startswith("&H"):
                    color_hex = outline_color[2:]
                    alpha = int(color_hex[0:2], 16)
                    blue = int(color_hex[2:4], 16)
                    green = int(color_hex[4:6], 16)
                    red = int(color_hex[6:8], 16)
                    self.mainOutlineColorCard.setColor(QColor(red, green, blue, alpha))

                self.mainSpacingCard.spinBox.setValue(float(parts[13]))
                self.mainOutlineSizeCard.spinBox.setValue(float(parts[16]))
            elif line.startswith("Style: Secondary"):
                # 解析副字幕样式
                parts = line.split(",")
                self.subFontCard.setCurrentText(parts[1])
                self.subSizeCard.spinBox.setValue(int(parts[2]))
                # 将 &HAARRGGBB 格式转换为 QColor
                primary_color = parts[3].strip()
                if primary_color.startswith("&H"):
                    color_hex = primary_color[2:]
                    alpha = int(color_hex[0:2], 16)
                    blue = int(color_hex[2:4], 16)
                    green = int(color_hex[4:6], 16)
                    red = int(color_hex[6:8], 16)
                    self.subColorCard.setColor(QColor(red, green, blue, alpha))

                outline_color = parts[5].strip()
                if outline_color.startswith("&H"):
                    color_hex = outline_color[2:]
                    alpha = int(color_hex[0:2], 16)
                    blue = int(color_hex[2:4], 16)
                    green = int(color_hex[4:6], 16)
                    red = int(color_hex[6:8], 16)
                    self.subOutlineColorCard.setColor(QColor(red, green, blue, alpha))

                self.subSpacingCard.spinBox.setValue(float(parts[13]))
                self.subOutlineSizeCard.spinBox.setValue(float(parts[16]))

        cfg.set(cfg.subtitle_style_name, style_name)
        self._loaded_style = style_name
        self._style_dirty = False
        self._update_style_actions()

        # 重置标志位
        self._loading_style = False

        # 手动更新一次预览
        self.updatePreview()

        # 显示加载成功提示
        if not self._initializing:
            InfoBar.success(
                title=self.tr("成功"),
                content=self.tr("已加载样式 ") + style_name,
                orient=Qt.Horizontal,
                isClosable=True,
                position=InfoBarPosition.TOP,
                duration=1500,
                parent=self,
            )

    def _update_style_actions(self):
        self.saveStyleButton.setEnabled(self._style_dirty)
        self.deleteStyleButton.setEnabled((USER_SUBTITLE_STYLE_PATH / f"{self._loaded_style}.txt").is_file()
                                          and self._loaded_style.casefold() != "default")
        self.styleStatus.setText(self.tr("预览修改尚未保存") if self._style_dirty else "")

    def _confirm_discard_style(self):
        return not self._style_dirty or QMessageBox.question(
            self, self.tr("放弃样式修改"), self.tr("当前预览修改尚未保存，继续切换？"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes

    def _select_style(self, name):
        if name == self._loaded_style:
            return
        if self._confirm_discard_style():
            self.loadStyle(name)
        else:
            with QSignalBlocker(self.styleNameComboBox.comboBox):
                self.styleNameComboBox.comboBox.setCurrentText(self._loaded_style)

    def _restore_default_style(self):
        if self._confirm_discard_style():
            with QSignalBlocker(self.styleNameComboBox.comboBox):
                self.styleNameComboBox.comboBox.setCurrentText("default")
            self.loadStyle("default")

    def _save_selected_style(self):
        name = self._loaded_style
        if not name or name.casefold() == "default":
            self.createNewStyle()
        elif self.saveStyle(name):
            self._style_dirty = False
            self._update_style_actions()

    def _delete_selected_style(self):
        name = self._loaded_style
        path = USER_SUBTITLE_STYLE_PATH / f"{name}.txt"
        if not valid_style_name(name) or name.casefold() == "default" or not path.is_file():
            return
        answer = QMessageBox.question(
            self, self.tr("删除样式"), self.tr("删除自定义样式「{0}」？").format(name),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            path.unlink()
        except OSError as error:
            InfoBar.error(self.tr("删除失败"), str(error), duration=4000, parent=self)
            return
        combo = self.styleNameComboBox.comboBox
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItems(list_subtitle_styles())
            combo.setCurrentText("default")
        self.loadStyle("default")

    def createNewStyle(self):
        dialog = StyleNameDialog(self)
        if not dialog.exec():
            return
        name = dialog.nameLineEdit.text().strip()
        if not valid_style_name(name) or name.casefold() in {item.casefold() for item in list_subtitle_styles()}:
            InfoBar.warning(self.tr("无法创建样式"), self.tr("请输入有效且未被使用的样式名称"),
                            duration=3000, parent=self)
            return
        if self.saveStyle(name):
            combo = self.styleNameComboBox.comboBox
            with QSignalBlocker(combo):
                combo.addItem(name)
                combo.setCurrentText(name)
            self.loadStyle(name)

    def saveStyle(self, style_name):
        if not valid_style_name(style_name) or style_name.casefold() == "default":
            return False
        try:
            atomic_write_text(USER_SUBTITLE_STYLE_PATH / f"{style_name}.txt", self.generateAssStyles())
        except OSError as error:
            InfoBar.error(self.tr("保存样式失败"), str(error), duration=4000, parent=self)
            return False
        return True


class StyleNameDialog(MessageBoxBase):
    """样式名称输入对话框"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._existing = {item.casefold() for item in list_subtitle_styles()}
        self.titleLabel = BodyLabel(self.tr("新建样式"), self)
        self.nameLineEdit = LineEdit(self)
        self.validationLabel = CaptionLabel("", self)
        self.validationLabel.hide()

        self.nameLineEdit.setPlaceholderText(self.tr("输入样式名称"))
        self.nameLineEdit.setClearButtonEnabled(True)

        # 添加控件到布局
        self.viewLayout.addWidget(self.titleLabel)
        self.viewLayout.addWidget(self.nameLineEdit)
        self.viewLayout.addWidget(self.validationLabel)

        # 设置按钮文本
        self.yesButton.setText(self.tr("确定"))
        self.cancelButton.setText(self.tr("取消"))

        self.widget.setMinimumWidth(350)
        self.yesButton.setDisabled(True)
        self.nameLineEdit.textChanged.connect(self._validateInput)

    def _validateInput(self, text):
        cleaned = text.strip()
        if not cleaned:
            self.validationLabel.hide()
            self.yesButton.setEnabled(False)
            return
        if not valid_style_name(cleaned):
            self.validationLabel.setText(self.tr("名称包含不允许的文件名字符"))
            self.validationLabel.setStyleSheet(f"color: {rgba_css(DesignTokens.semantic('warning')['text'])};")
            self.validationLabel.show()
            self.yesButton.setEnabled(False)
            return
        if cleaned.casefold() in self._existing:
            self.validationLabel.setText(self.tr("已存在同名样式，请换一个名称"))
            self.validationLabel.setStyleSheet(f"color: {rgba_css(DesignTokens.semantic('warning')['text'])};")
            self.validationLabel.show()
            self.yesButton.setEnabled(False)
            return
        self.validationLabel.hide()
        self.yesButton.setEnabled(True)
