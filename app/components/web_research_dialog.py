"""UI for explicit searches. The worker returns a draft, never edits the open project."""
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFormLayout, QLineEdit, QListWidget, QListWidgetItem
from qfluentwidgets import (CaptionLabel, CheckBox, ComboBox, LineEdit, MessageBoxBase,
                            StrongBodyLabel, TextEdit)

from app.common.config import cfg
from app.core.subtitle_processor.web_search_providers import SearchSettings, http_url
from app.thread.cancellable_thread import CancellableThread, cancellable_run


def open_source(url):
    if http_url(url):
        QDesktopServices.openUrl(QUrl(url))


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
        self.provider.setCurrentIndex(self.providers.index(cfg.web_search_provider.value))
        form.addRow("搜索服务", self.provider)
        self.fields = []
        for label, item in [("SearXNG 公网地址", cfg.web_searxng_endpoint),
                            ("Tavily API Key", cfg.web_tavily_key), ("Brave API Key", cfg.web_brave_key),
                            ("额外可信官网域名", cfg.web_official_domains)]:
            edit = LineEdit(self)
            edit.setText(item.value)
            if "Key" in label:
                edit.setEchoMode(QLineEdit.Password)
            if item is cfg.web_official_domains:
                edit.setPlaceholderText("仅填写你信任的域名，多个用逗号分隔")
            form.addRow(label, edit)
            self.fields.append((item, edit))
        self.viewLayout.addLayout(form)
        hint = CaptionLabel("自动调查会向搜索服务发送文件名和少量高频词，将网页摘录、项目背景与字幕例句"
                            "发送给当前翻译模型，可能产生费用。手动网址模式不使用搜索服务。"
                            "密钥随本机配置保存，可信域名包含其子域名。", self)
        hint.setWordWrap(True)
        hint.setFixedWidth(460)
        self.viewLayout.addWidget(hint)
        self.yesButton.setText("保存")
        self.cancelButton.setText("取消")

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
        self.urls.setFixedSize(480, 110)
        self.urls.setPlaceholderText("粘贴节目或产品页网址，每行一个，最多 5 个。填写后只读取这些页面。")
        self.trusted = CheckBox("我已核实以上网址是本片官网，仅本次信任", self)
        hint = CaptionLabel("", self)
        hint.setTextFormat(Qt.PlainText)
        hint.setWordWrap(True)
        hint.setFixedWidth(480)
        hint.setText(("搜索服务将收到标题和查询词。当前标题为 " + Path(media).stem
                      if self.settings.searchable else "尚未配置搜索服务，请粘贴网页链接，或前往设置中的「联网术语调查」。")
                     + "\n将向当前翻译模型发送网页摘录、项目背景和字幕例句。")
        for widget in (hint, self.keyword, self.urls, self.trusted):
            self.viewLayout.addWidget(widget)
        self.yesButton.setText("开始核查")
        self.cancelButton.setText("取消")
        self.urls.textChanged.connect(self._check)
        self._check()

    def _check(self):
        self.links = tuple(x.strip() for x in self.urls.toPlainText().splitlines() if x.strip())
        self.yesButton.setEnabled(bool(self.links or self.settings.searchable)
                                  and len(self.links) <= 5 and all(http_url(x) for x in self.links))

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
        hint = CaptionLabel("勾选要加入的词。待确认项默认停用，勾选后视为人工确认。双击词条查看来源。", self)
        self.viewLayout.addWidget(hint)
        self.items = QListWidget(self)
        self.items.setMinimumSize(540, 208)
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
        self.yesButton.setText("保存并查看受影响行" if save else "加入术语草稿")
        self.cancelButton.setText("取消")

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
            config = TaskFactory.create_subtitle_task(file_path="subtitle.srt").subtitle_config
            result = research(self.media, self.texts, config, self.language,
                              stop=self.cancel_token.event, **self.options)
            if not self.cancel_token.event.is_set():
                self.ready.emit(result)
        except Exception as exc:
            if not self.cancel_token.event.is_set():
                self.error.emit(f"联网核查失败（{type(exc).__name__}），请检查网络和模型设置。")
