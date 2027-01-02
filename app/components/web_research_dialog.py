"""UI for explicit searches. The worker returns a draft, never edits the open project."""
from dataclasses import replace
from urllib.parse import urlsplit

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFormLayout, QHBoxLayout, QListWidget, QListWidgetItem
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    ComboBox,
    LineEdit,
    MessageBoxBase,
    PasswordLineEdit,
    StrongBodyLabel,
    TextEdit,
    TransparentPushButton,
)

from app.common.config import cfg
from app.components.page_style import DesignTokens, _connect_theme_listener, rgba_css
from app.core.subtitle_processor.web_research import clean_media_title, trust_candidates
from app.core.subtitle_processor.web_search_providers import SearchSettings, http_url
from app.thread.cancellable_thread import CancellableThread, cancellable_run


def open_source(url):
    if http_url(url):
        QDesktopServices.openUrl(QUrl(url))


def _source_list(parent):
    items = QListWidget(parent)

    def _apply():
        items.setStyleSheet(
            f"QListWidget {{ color: {DesignTokens.text_primary().name()};"
            f" background: {rgba_css(DesignTokens.surface_card())};"
            f" border: 1px solid {rgba_css(DesignTokens.border_subtle())}; border-radius: 6px; }}"
            "QListWidget::item { padding: 4px; }"
            f"QListWidget::item:selected {{ background: {rgba_css(DesignTokens.surface_hover())};"
            f" color: {DesignTokens.text_primary().name()}; }}"
        )

    _apply()
    _connect_theme_listener(items, _apply)
    return items


class WebSettingsDialog(MessageBoxBase):
    def __init__(self, parent):
        super().__init__(parent)
        self.viewLayout.addWidget(StrongBodyLabel("联网术语调查", self))
        self.auto = CheckBox("在转录和翻译阶段自动调查", self)
        self.auto.setChecked(cfg.web_research_enabled.value)
        self.viewLayout.addWidget(self.auto)
        form = QFormLayout()
        self.providers = ["manual", "searxng", "tavily", "brave"]
        self.provider = ComboBox(self)
        self.provider.addItems(["仅手动粘贴网址", "SearXNG", "Tavily", "Brave Search"])
        cur_provider = str(cfg.web_search_provider.value or "manual")
        self.provider.setCurrentIndex(
            self.providers.index(cur_provider) if cur_provider in self.providers else 0
        )
        form.addRow("搜索服务", self.provider)
        self.fields = []
        self._provider_rows = {}
        for key, label, item in [
            ("searxng", "SearXNG 公网地址", cfg.web_searxng_endpoint),
            ("tavily", "Tavily API Key", cfg.web_tavily_key),
            ("brave", "Brave API Key", cfg.web_brave_key),
            ("domains", "额外可信官网域名", cfg.web_official_domains),
        ]:
            edit = PasswordLineEdit(self) if "Key" in label else LineEdit(self)
            edit.setText(item.value)
            if item is cfg.web_official_domains:
                edit.setPlaceholderText("仅填写你信任的域名，多个用逗号分隔")
            row_label = CaptionLabel(label, self)
            form.addRow(row_label, edit)
            self.fields.append((item, edit))
            self._provider_rows[key] = (row_label, edit)
        self.viewLayout.addLayout(form)
        hint = CaptionLabel("自动调查会向搜索服务发送清洗后的标题和少量查询词，将网页摘录、项目背景与字幕例句"
                            "发送给当前翻译模型，可能产生费用。手动网址模式不使用搜索服务。"
                            "密钥随本机配置保存，可信域名包含其子域名。", self)
        hint.setWordWrap(True)
        hint.setMinimumWidth(360)
        hint.setMaximumWidth(480)
        self.viewLayout.addWidget(hint)
        self.yesButton.setText("保存")
        self.cancelButton.setText("取消")
        self.provider.currentIndexChanged.connect(self._sync_provider_fields)
        self._sync_provider_fields()

    def _sync_provider_fields(self, *_):
        active = self.providers[self.provider.currentIndex()]
        for key in ("searxng", "tavily", "brave"):
            lbl, edit = self._provider_rows[key]
            show = active == key
            lbl.setVisible(show)
            edit.setVisible(show)

    def validate(self):
        cfg.set(cfg.web_search_provider, self.providers[self.provider.currentIndex()])
        for item, edit in self.fields:
            cfg.set(item, edit.text().strip())
        cfg.set(cfg.web_research_enabled, self.auto.isChecked())
        return True


class QueryDialog(MessageBoxBase):
    def __init__(self, media, keyword, parent):
        super().__init__(parent)
        self.viewLayout.addWidget(StrongBodyLabel("带本片背景联网核查" if keyword else "联网调查", self))
        self.settings = SearchSettings.configured()
        self.keyword = LineEdit(self)
        self.keyword.setPlaceholderText("补充关键词，可留空")
        self.keyword.setText(keyword)
        self.urls = TextEdit(self)
        self.urls.setMinimumSize(360, 96)
        self.urls.setMaximumHeight(130)
        self.urls.setPlaceholderText("粘贴节目或产品页网址，每行一个，最多 5 个。填写后只读取这些页面。")
        self.validation_label = CaptionLabel("", self)
        self.validation_label.setWordWrap(True)
        self.validation_label.hide()
        self.trusted = CheckBox("我已核实以上网址是本片官网，仅本次信任", self)
        hint = CaptionLabel("", self)
        hint.setTextFormat(Qt.PlainText)
        hint.setWordWrap(True)
        hint.setMinimumWidth(360)
        hint.setText(("搜索服务将收到标题和查询词。当前标题为 " + clean_media_title(media)
                      if self.settings.searchable else "尚未配置搜索服务，请粘贴网页链接，或前往设置中的「联网术语调查」。")
                     + "\n将向当前翻译模型发送网页摘录、项目背景和字幕例句。")
        for widget in (hint, self.keyword, self.urls, self.validation_label, self.trusted):
            self.viewLayout.addWidget(widget)
        self.widget.setMinimumWidth(min(520, max(400, parent.width() - 48)) if parent else 480)
        self.yesButton.setText("开始核查")
        self.cancelButton.setText("取消")
        self.urls.textChanged.connect(self._check)
        self._check()

    def _check(self):
        self.links = tuple(x.strip() for x in self.urls.toPlainText().splitlines() if x.strip())
        self.trusted.setEnabled(bool(self.links))
        if not self.links:
            self.trusted.setChecked(False)
        invalid = [x for x in self.links if not http_url(x)]
        error = ""
        if len(self.links) > 5:
            error = f"最多填写 5 个网页链接（当前 {len(self.links)} 个）。"
        elif invalid:
            error = f"存在无效的 HTTP/HTTPS 链接：{invalid[0]}"
        elif not self.links and not self.settings.searchable:
            error = "请至少粘贴一个有效网址，或先在设置中配置搜索服务。"
        if error:
            self.validation_label.setText(error)
            self.validation_label.setStyleSheet(f"color: {rgba_css(DesignTokens.semantic('warning')['text'])};")
            self.validation_label.show()
        else:
            self.validation_label.hide()
        self.yesButton.setEnabled(not error)

    def options(self):
        settings = self.settings
        if self.trusted.isChecked():
            domains = tuple(h for x in self.links if (h := urlsplit(x).hostname))
            settings = replace(settings, domains=settings.domains + domains)
        return dict(settings=settings, urls=self.links, keyword=self.keyword.text().strip())


class ResultDialog(MessageBoxBase):
    def __init__(self, result, parent, *, save=False):
        super().__init__(parent)
        self.result = result
        self.viewLayout.addWidget(StrongBodyLabel("核查结果", self))
        hint = CaptionLabel(
            "勾选「联网核实」以启用加入，「待确认」勾选后视为人工确认，未勾选的待确认项将以停用草稿保留。双击词条查看来源。",
            self,
        )
        hint.setWordWrap(True)
        self.viewLayout.addWidget(hint)
        if result.entries:
            sel_row = QHBoxLayout()
            sel_row.setContentsMargins(0, 0, 0, 0)
            sel_row.setSpacing(6)
            sel_all = TransparentPushButton("全选", self)
            sel_none = TransparentPushButton("全不选", self)
            sel_all.setFixedHeight(26)
            sel_none.setFixedHeight(26)
            sel_all.clicked.connect(lambda: self._set_all_checked(True))
            sel_none.clicked.connect(lambda: self._set_all_checked(False))
            sel_row.addWidget(sel_all)
            sel_row.addWidget(sel_none)
            sel_row.addStretch(1)
            self.viewLayout.addLayout(sel_row)
        self.items = _source_list(self)
        self.items.setMinimumWidth(min(540, max(400, parent.width() - 60)) if parent else 540)
        self.items.setWordWrap(True)
        for e in result.entries:
            forms = "  ←  " + " / ".join(e.aliases) if e.aliases else ""
            source_url = e.source_urls[0] if e.source_urls else ""
            item = QListWidgetItem(("联网核实" if e.enabled else "待确认") + f"    {e.source} → {e.target}{forms}\n"
                                   + (e.note + "  " if e.note else "") + source_url, self.items)
            item.setCheckState(Qt.Checked if e.enabled else Qt.Unchecked)
            item.setData(Qt.UserRole, source_url)
        self.items.itemDoubleClicked.connect(lambda item: open_source(item.data(Qt.UserRole)))
        self.viewLayout.addWidget(self.items)
        if not result.entries:
            self.items.hide()
            hint.setText("本次未提取到可加入的术语。")
        self.include_context = CheckBox("加入本片摘要和角色表", self)
        self.include_context.setChecked(True)
        if result.background or result.cast_pairs:
            self.viewLayout.addWidget(self.include_context)
            preview = TextEdit(self)
            preview.setReadOnly(True)
            preview.setMaximumHeight(125)
            preview.setPlainText("\n".join([result.background, *(
                f"{p.role_ja}（{p.role_reading}）役 = {p.va_ja}（{p.va_reading}）" for p in result.cast_pairs
            ), *result.sources]))
            self.viewLayout.addWidget(preview)
        else:
            self.include_context.hide()
        self.domain_items = _source_list(self)
        candidates = trust_candidates(result, SearchSettings.configured())
        if candidates:
            info = CaptionLabel("仅勾选已核实的官网，包含子域名。下次核查生效，双击查看网页。", self)
            self.viewLayout.addWidget(info)
            for host, url in candidates.items():
                item = QListWidgetItem("信任该域名并加入设置　" + host, self.domain_items)
                item.setCheckState(Qt.Unchecked)
                item.setData(Qt.UserRole, (host, url))
                item.setToolTip(url)
            self.domain_items.itemDoubleClicked.connect(lambda item: open_source(item.data(Qt.UserRole)[1]))
            row_h = max(28, self.domain_items.sizeHintForRow(0))
            self.domain_items.setFixedHeight(min(3, len(candidates)) * row_h + 10)
            self.viewLayout.addWidget(self.domain_items)
        else:
            self.domain_items.hide()
        reserved = 220 + (180 if result.background or result.cast_pairs else 0)
        if candidates:
            reserved += self.domain_items.height() + 50
        parent_h = parent.height() if parent is not None else 720
        self.items.setFixedHeight(max(96, min(320, parent_h - reserved)))
        self.yesButton.setText(("保存并查看受影响行" if save else "加入术语草稿") if result else "保存可信域名")
        self.cancelButton.setText("取消")

    def _set_all_checked(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.items.count()):
            self.items.item(i).setCheckState(state)

    def validate(self):
        domains = list(SearchSettings.configured().domains)
        added = []
        for i in range(self.domain_items.count()):
            item = self.domain_items.item(i)
            host, _ = item.data(Qt.UserRole)
            if item.checkState() == Qt.Checked and host not in domains:
                added.append(host)
        if added:
            cfg.set(cfg.web_official_domains, ", ".join([*domains, *added]))
        return True

    def selected(self):
        selected = []
        for i, e in enumerate(self.result.entries):
            if self.items.item(i).checkState() == Qt.Checked:
                selected.append(e if e.enabled else replace(e, status="user_verified", enabled=True))
            elif not e.enabled:
                selected.append(e)
        include = self.include_context.isChecked()
        return replace(self.result, entries=selected, background=self.result.background if include else "",
                       cast_pairs=self.result.cast_pairs if include else [])


class ResearchThread(CancellableThread):
    ready = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, media, texts, language, options):
        super().__init__()
        self.media, self.texts, self.language, self.options = media, texts, language, options

    @cancellable_run
    def run(self):
        from app.core.subtitle_processor.web_research import research
        from app.core.task_factory import TaskFactory
        try:
            config = TaskFactory.create_subtitle_config()
            result = research(self.media, self.texts, config, self.language,
                              stop=self.cancel_token.event, **self.options)
            if not self.cancel_token.event.is_set():
                self.ready.emit(result)
        except Exception as exc:
            if not self.cancel_token.event.is_set():
                detail = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
                tail = f"：{detail[:140]}" if detail else ""
                self.error.emit(f"联网核查失败（{type(exc).__name__}{tail}），请检查网络和模型设置。")
