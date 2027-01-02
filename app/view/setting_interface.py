from PyQt5.QtCore import Qt, pyqtSignal
from app.thread.cancellable_thread import CancellableThread, cancellable_run
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QFileDialog, QShortcut, QWidget
from qfluentwidgets import (
    ComboBoxSettingCard,
    CustomColorSettingCard,
    ExpandLayout,
    FluentIcon as FIF,
    HyperlinkCard,
    InfoBar,
    PushSettingCard,
    RangeSettingCard,
    ScrollArea,
    SearchLineEdit,
    SettingCard,
    SettingCardGroup,
    SwitchSettingCard,
    setTheme,
    setThemeColor,
)

from app.common.config import cfg
from app.common.signal_bus import signalBus
from app.components.EditComboBoxSettingCard import EditComboBoxSettingCard
from app.components.LineEditSettingCard import LineEditSettingCard
from app.components.page_style import (
    COMPACT_CONTROL_HEIGHT,
    CollapsibleGroupCard as _DynamicExpandGroupCard,
    PageHeader,
    TaskBusyRing,
    apply_page_font,
)
from app.config import APP_NAME, PROJECT_URL, VERSION
from app.core.entities import LLMServiceEnum, LOCAL_CLI_LLM_SERVICES, TranslatorServiceEnum
from app.core.subtitle_processor.local_cli import build_local_cli_url, is_local_cli_url
from app.core.utils.test_opanai import get_openai_models, test_openai


class SettingInterface(ScrollArea):
    """设置界面：高频配置直达，低频参数收进 ExpandGroupSettingCard 折叠分组。"""

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self._closing = False
        self.connection_thread = None
        self.setWindowTitle(self.tr("设置"))
        self.scrollWidget = QWidget()
        self.expandLayout = ExpandLayout(self.scrollWidget)
        self.page_header = PageHeader(self.tr("设置"), self.tr("配置语音识别、翻译服务与导出偏好"), self)
        self.settingLabel = self.page_header.title_label
        self.search_input = SearchLineEdit(self.page_header)
        self.search_input.setPlaceholderText(self.tr("搜索设置项… (Ctrl+F)"))
        self.search_input.setFixedHeight(COMPACT_CONTROL_HEIGHT)
        self.search_input.setMinimumWidth(200)
        self.search_input.setMaximumWidth(280)
        self.page_header.actions.addWidget(self.search_input)
        self._pre_search_expand_state = {}
        self._search_active = False

        self.__initGroups()
        self.__initCards()
        self.__initWidget()
        self.__initLayout()
        self.__connectSignalToSlot()
        self._refresh_expand_summaries()
        self._refresh_web_research_summary()
        self._sync_synthesis_dependencies()
        apply_page_font(self)

        self._find_shortcut = QShortcut(QKeySequence.Find, self)
        self._find_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._find_shortcut.activated.connect(self._focus_search_input)

    def __initGroups(self):
        """初始化所有设置组"""
        self.transcribeGroup = SettingCardGroup(self.tr("转录配置"), self.scrollWidget)
        self.llmGroup = SettingCardGroup(self.tr("LLM配置"), self.scrollWidget)
        self.translate_serviceGroup = SettingCardGroup(
            self.tr("翻译服务"), self.scrollWidget
        )
        self.translateGroup = SettingCardGroup(self.tr("翻译与优化"), self.scrollWidget)
        self.subtitleGroup = SettingCardGroup(
            self.tr("字幕合成配置"), self.scrollWidget
        )
        self.saveGroup = SettingCardGroup(self.tr("保存配置"), self.scrollWidget)
        self.personalGroup = SettingCardGroup(self.tr("个性化"), self.scrollWidget)
        self.aboutGroup = SettingCardGroup(self.tr("关于"), self.scrollWidget)

    def __initCards(self):
        """初始化所有配置卡片"""
        # 转录配置卡片
        self.transcribeModelCard = ComboBoxSettingCard(
            cfg.transcribe_model,
            FIF.MICROPHONE,
            self.tr("转录模型"),
            self.tr("语音转换文字要使用的语音识别模型"),
            texts=[model.value for model in cfg.transcribe_model.validator.options],
            parent=self.transcribeGroup,
        )
        self.useAsrCacheCard = SwitchSettingCard(
            FIF.HISTORY,
            self.tr("启用转录缓存"),
            self.tr("重复处理同一媒体文件时直接复用历史识别结果"),
            cfg.use_asr_cache,
            self.transcribeGroup,
        )
        self.asrReviewModeCard = ComboBoxSettingCard(
            cfg.asr_review_mode,
            FIF.ROBOT,
            self.tr("ASR 核查模式"),
            self.tr("语音转录完成后的自动核查策略（智能核查为推荐默认，无需人工逐句确认）"),
            texts=[
                self.tr("快速模式"),
                self.tr("智能核查（推荐）"),
                self.tr("专业核查"),
            ],
            parent=self.transcribeGroup,
        )

        # LLM配置卡片
        self.__createLLMServiceCards()

        # 翻译服务卡片（高频切换顶层展示，低频性能与端点参数折叠）
        self.__createTranslateServiceCards()

        # 翻译与优化配置卡片
        self.subtitleTranslateCard = SwitchSettingCard(
            FIF.LANGUAGE,
            self.tr("字幕翻译"),
            self.tr("字幕处理过程是否对生成的字幕进行翻译"),
            cfg.need_translate,
            self.translateGroup,
        )
        self.targetLanguageCard = ComboBoxSettingCard(
            cfg.target_language,
            FIF.GLOBE,
            self.tr("目标语言"),
            self.tr("选择翻译字幕的目标语言"),
            texts=[lang.value for lang in cfg.target_language.validator.options],
            parent=self.translateGroup,
        )
        self.subtitleOptimizeAdvancedCard = _DynamicExpandGroupCard(
            FIF.EDIT,
            self.tr("校对与后处理选项"),
            self.tr("单独字幕校正开关与末尾标点清理"),
            self.translateGroup,
        )
        self.subtitleCorrectCard = SwitchSettingCard(
            FIF.EDIT,
            self.tr("单独字幕校正"),
            self.tr("使用 LLM 翻译时已内置同音词与专名校对；单独校正适用于单语字幕和传统机器翻译"),
            cfg.need_optimize,
            self.subtitleOptimizeAdvancedCard,
        )
        self.removePunctuationCard = SwitchSettingCard(
            FIF.BROOM,
            self.tr("清理末尾标点"),
            self.tr("导出字幕时移除行尾多余逗号与句号"),
            cfg.needs_remove_punctuation,
            self.subtitleOptimizeAdvancedCard,
        )
        self.skipNonverbalCard = SwitchSettingCard(
            FIF.ALIGNMENT, self.tr("拟声词免译"),
            self.tr("跳过纯喘息、笑声和独立感叹套话。审校表保留原句，成品字幕隐藏这些行。"),
            cfg.skip_nonverbal_translation, self.subtitleOptimizeAdvancedCard,
        )
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.skipNonverbalCard)
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.subtitleCorrectCard)
        self.subtitleOptimizeAdvancedCard.addGroupWidget(self.removePunctuationCard)

        # 字幕合成配置卡片（高频样式 + 自动合成顶层展示，布局与软字幕收进折叠组）
        self.subtitleStyleCard = HyperlinkCard(
            "",
            self.tr("修改"),
            FIF.FONT,
            self.tr("字幕样式"),
            self.tr("选择字幕的样式（颜色、大小、字体等）"),
            self.subtitleGroup,
        )
        self.needVideoCard = SwitchSettingCard(
            FIF.VIDEO,
            self.tr("自动合成视频"),
            self.tr("硬字幕模式下，字幕处理完成后自动生成视频"),
            cfg.need_video,
            self.subtitleGroup,
        )
        self.reviewBeforeSynthesisCard = SwitchSettingCard(
            FIF.ACCEPT,
            self.tr("翻译后进入字幕审校"),
            self.tr("字幕翻译完成后自动进入「字幕审校」复核修改，确认后再进入视频合成"),
            cfg.review_before_synthesis,
            self.subtitleGroup,
        )
        self.autoReviewCard = SwitchSettingCard(
            FIF.HEADPHONE,
            self.tr("翻译完成后自动体检并快听"),
            self.tr("单片和批量均调用所选 LLM 体检，用本地千问快听日语疑点，等你确认后再交付。"),
            cfg.auto_review_after_translation,
            self.subtitleGroup,
        )
        self.batchAwakeCard = SwitchSettingCard(
            FIF.POWER_BUTTON,
            self.tr("批量运行时防止电脑自动睡眠"),
            self.tr("仅在 Windows 批量处理期间生效，不阻止屏幕熄灭。暂停或队列结束后恢复系统设置。"),
            cfg.batch_keep_awake,
            self.subtitleGroup,
        )
        self.subtitleAdvancedCard = _DynamicExpandGroupCard(
            FIF.SETTING,
            self.tr("更多合成与布局选项"),
            self.tr("双语排布、软字幕模式与额外排布导出"),
            self.subtitleGroup,
        )
        self.subtitleLayoutCard = HyperlinkCard(
            "",
            self.tr("修改"),
            FIF.LAYOUT,
            self.tr("字幕布局"),
            self.tr("选择字幕的布局（单语、双语）"),
            self.subtitleAdvancedCard,
        )
        self.softSubtitleCard = SwitchSettingCard(
            FIF.DOCUMENT,
            self.tr("软字幕"),
            self.tr("开启时使用独立字幕文件，关闭时可将字幕烧录到画面"),
            cfg.soft_subtitle,
            self.subtitleAdvancedCard,
        )
        self.exportAllLayoutsCard = SwitchSettingCard(
            FIF.FOLDER,
            self.tr("额外导出全部排布字幕"),
            self.tr("关闭时仅生成当前选定排布的主字幕；开启时额外输出 4 种排布的 SRT"),
            cfg.export_all_layouts,
            self.subtitleAdvancedCard,
        )
        self.subtitleAdvancedCard.addGroupWidget(self.subtitleLayoutCard)
        self.subtitleAdvancedCard.addGroupWidget(self.softSubtitleCard)
        self.subtitleAdvancedCard.addGroupWidget(self.exportAllLayoutsCard)

        # 保存配置卡片
        self.savePathCard = PushSettingCard(
            self.tr("工作文件夹"),
            FIF.SAVE,
            self.tr("工作目录路径"),
            cfg.get(cfg.work_dir),
            self.saveGroup,
        )
        self.cleanupTracksCard = PushSettingCard(
            self.tr("扫描工程"), FIF.DELETE, self.tr("清理已交付工程的人声轨"),
            self.tr("原片移走后也可扫描。勾选并确认后将人声轨移入回收站。"), self.saveGroup,
        )
        self.autoSaveOnExitCard = SwitchSettingCard(
            FIF.SAVE,
            self.tr("退出时自动保存字幕"),
            self.tr("关闭窗口时自动保存未落盘的字幕修改；仅在任务运行中或发生保存冲突时弹窗确认"),
            cfg.auto_save_on_exit,
            self.saveGroup,
        )

        # 个性化配置卡片（主题与主色顶层展示，低频重启生效项折叠）
        self.themeCard = ComboBoxSettingCard(
            cfg.themeMode,
            FIF.BRUSH,
            self.tr("应用主题"),
            self.tr("切换深色、浅色或跟随系统外观"),
            texts=[self.tr("浅色"), self.tr("深色"), self.tr("使用系统设置")],
            parent=self.personalGroup,
        )
        self.themeColorCard = CustomColorSettingCard(
            cfg.themeColor,
            FIF.PALETTE,
            self.tr("主题颜色"),
            self.tr("更改应用程序的全局主色（默认采用低饱和青蓝）"),
            self.personalGroup,
        )
        self.displayAdvancedCard = _DynamicExpandGroupCard(
            FIF.ZOOM,
            self.tr("缩放与界面语言"),
            self.tr("高分屏缩放比例与界面显示语言（修改后重启生效）"),
            self.personalGroup,
        )
        self.zoomCard = ComboBoxSettingCard(
            cfg.dpiScale,
            FIF.ZOOM,
            self.tr("界面缩放"),
            self.tr("更改小部件和字体的显示比例"),
            texts=["100%", "125%", "150%", "175%", "200%", self.tr("使用系统设置")],
            parent=self.displayAdvancedCard,
        )
        self.languageCard = ComboBoxSettingCard(
            cfg.language,
            FIF.LANGUAGE,
            self.tr("语言"),
            self.tr("设置您偏好的界面语言"),
            texts=["简体中文", "繁體中文", "English", self.tr("使用系统设置")],
            parent=self.displayAdvancedCard,
        )
        self.displayAdvancedCard.addGroupWidget(self.zoomCard)
        self.displayAdvancedCard.addGroupWidget(self.languageCard)

        # 关于卡片
        self.aboutCard = SettingCard(
            FIF.INFO,
            self.tr("关于"),
            f"{APP_NAME} · {self.tr('版本')} {VERSION}",
            self.aboutGroup,
        )
        self.projectCard = HyperlinkCard(
            PROJECT_URL, self.tr("打开 GitHub"), FIF.GITHUB, self.tr("项目地址"), PROJECT_URL, self.aboutGroup,
        )

        # 添加卡片到对应的组
        self.translateGroup.addSettingCard(self.subtitleTranslateCard)
        self.translateGroup.addSettingCard(self.targetLanguageCard)
        self.translateGroup.addSettingCard(self.subtitleOptimizeAdvancedCard)

        self.subtitleGroup.addSettingCard(self.subtitleStyleCard)
        self.subtitleGroup.addSettingCard(self.needVideoCard)
        self.subtitleGroup.addSettingCard(self.reviewBeforeSynthesisCard)
        self.subtitleGroup.addSettingCard(self.autoReviewCard)
        self.subtitleGroup.addSettingCard(self.batchAwakeCard)
        self.subtitleGroup.addSettingCard(self.subtitleAdvancedCard)

        self.saveGroup.addSettingCard(self.savePathCard)
        self.saveGroup.addSettingCard(self.cleanupTracksCard)
        self.saveGroup.addSettingCard(self.autoSaveOnExitCard)

        self.personalGroup.addSettingCard(self.themeCard)
        self.personalGroup.addSettingCard(self.themeColorCard)
        self.personalGroup.addSettingCard(self.displayAdvancedCard)

        self.aboutGroup.addSettingCard(self.aboutCard)
        self.aboutGroup.addSettingCard(self.projectCard)

    def _configure_web_research(self):
        from app.components.web_research_dialog import WebSettingsDialog
        WebSettingsDialog(self.window()).exec_()

    def __createLLMServiceCards(self):
        """创建LLM服务相关的配置卡片"""
        self.llmServiceCard = ComboBoxSettingCard(
            cfg.llm_service,
            FIF.ROBOT,
            self.tr("LLM 服务"),
            self.tr("选择大语言模型服务，用于字幕断句、同音校对与翻译"),
            texts=[service.value for service in cfg.llm_service.validator.options],
            parent=self.llmGroup,
        )

        service_configs = {
            LLMServiceEnum.OPENAI: {
                "prefix": "openai",
                "api_key_cfg": cfg.openai_api_key,
                "api_base_cfg": cfg.openai_api_base,
                "model_cfg": cfg.openai_model,
                "default_base": "https://api.openai.com/v1",
                "default_models": [
                    "gpt-4o-mini",
                    "gpt-4o",
                    "claude-3-5-sonnet-20241022",
                ],
            },
            LLMServiceEnum.SILICON_CLOUD: {
                "prefix": "silicon_cloud",
                "api_key_cfg": cfg.silicon_cloud_api_key,
                "api_base_cfg": cfg.silicon_cloud_api_base,
                "model_cfg": cfg.silicon_cloud_model,
                "default_base": "https://api.siliconflow.cn/v1",
                "default_models": [cfg.silicon_cloud_model.defaultValue],
            },
            LLMServiceEnum.DEEPSEEK: {
                "prefix": "deepseek",
                "api_key_cfg": cfg.deepseek_api_key,
                "api_base_cfg": cfg.deepseek_api_base,
                "model_cfg": cfg.deepseek_model,
                "default_base": "https://api.deepseek.com/v1",
                "default_models": ["deepseek-chat"],
            },
            LLMServiceEnum.OLLAMA: {
                "prefix": "ollama",
                "api_key_cfg": cfg.ollama_api_key,
                "api_base_cfg": cfg.ollama_api_base,
                "model_cfg": cfg.ollama_model,
                "default_base": "http://localhost:11434/v1",
                "default_models": [cfg.ollama_model.defaultValue],
            },
            LLMServiceEnum.LM_STUDIO: {
                "prefix": "LM Studio",
                "api_key_cfg": cfg.lm_studio_api_key,
                "api_base_cfg": cfg.lm_studio_api_base,
                "model_cfg": cfg.lm_studio_model,
                "default_base": "http://localhost:1234/v1",
                "default_models": ["qwen2.5:7b"],
            },
            LLMServiceEnum.GEMINI: {
                "prefix": "gemini",
                "api_key_cfg": cfg.gemini_api_key,
                "api_base_cfg": cfg.gemini_api_base,
                "model_cfg": cfg.gemini_model,
                "default_base": "https://generativelanguage.googleapis.com/v1beta/openai/",
                "default_models": [cfg.gemini_model.defaultValue],
            },
            LLMServiceEnum.CHATGLM: {
                "prefix": "chatglm",
                "api_key_cfg": cfg.chatglm_api_key,
                "api_base_cfg": cfg.chatglm_api_base,
                "model_cfg": cfg.chatglm_model,
                "default_base": "https://open.bigmodel.cn/api/paas/v4",
                "default_models": ["glm-4-flash"],
            },
        }

        self.llm_service_configs = {}

        for service, config in service_configs.items():
            prefix = config["prefix"]

            api_key_card = LineEditSettingCard(
                config["api_key_cfg"],
                FIF.FINGERPRINT,
                self.tr("API Key"),
                self.tr(f"输入您的 {service.value} API Key"),
                "sk-" if service != LLMServiceEnum.OLLAMA else "",
                self.llmGroup,
                password=True,
            )
            setattr(self, f"{prefix}_api_key_card", api_key_card)

            api_base_card = LineEditSettingCard(
                config["api_base_cfg"],
                FIF.LINK,
                self.tr("Base URL"),
                self.tr("输入 {0} Base URL（默认：{1}）").format(service.value, config["default_base"]),
                config["default_base"],
                self.llmGroup,
            )
            setattr(self, f"{prefix}_api_base_card", api_base_card)

            model_card = EditComboBoxSettingCard(
                config["model_cfg"],
                FIF.ROBOT,
                self.tr("模型"),
                self.tr(f"选择 {service.value} 模型"),
                config["default_models"],
                self.llmGroup,
            )
            setattr(self, f"{prefix}_model_card", model_card)

            cards = [api_key_card, api_base_card, model_card]
            self.llm_service_configs[service] = {
                "cards": cards,
                "api_base": api_base_card,
                "api_key": api_key_card,
                "model": model_card,
            }

        cli_service_configs = {
            LLMServiceEnum.ANTIGRAVITY_CLI: {
                "prefix": "agy_cli",
                "driver": "agy",
                "path_cfg": cfg.agy_cli_path,
                "model_cfg": cfg.agy_cli_model,
                "effort_cfg": cfg.agy_cli_effort,
                "default_models": [
                    "",
                    "gemini-4-hydrogen-medium",
                    "gemini-4-hydrogen-high",
                    "gemini-4-carbon-medium",
                    "gemini-4-carbon-high",
                    "gemini-4-neon-medium",
                    "gemini-4-neon-high",
                    "gemini-helium-medium",
                    "claude-sonnet-5-5-medium",
                ],
            },
            LLMServiceEnum.CODEX_CLI: {
                "prefix": "codex_cli",
                "driver": "codex",
                "path_cfg": cfg.codex_cli_path,
                "model_cfg": cfg.codex_cli_model,
                "effort_cfg": cfg.codex_cli_effort,
                "default_models": ["", "gpt-5.4", "gpt-5.3-codex", "o4-mini"],
            },
            LLMServiceEnum.CLAUDE_CLI: {
                "prefix": "claude_cli",
                "driver": "claude",
                "path_cfg": cfg.claude_cli_path,
                "model_cfg": cfg.claude_cli_model,
                "effort_cfg": cfg.claude_cli_effort,
                "default_models": ["", "sonnet", "opus", "haiku"],
            },
        }
        for service, config in cli_service_configs.items():
            prefix = config["prefix"]
            driver = config["driver"]
            path_card = LineEditSettingCard(
                config["path_cfg"],
                FIF.FOLDER,
                self.tr("CLI 路径"),
                self.tr(f"留空自动查找 {driver}，或手动填入可执行文件完整路径"),
                f"{driver}",
                self.llmGroup,
            )
            setattr(self, f"{prefix}_path_card", path_card)

            model_card = EditComboBoxSettingCard(
                config["model_cfg"],
                FIF.ROBOT,
                self.tr("模型（可选）"),
                self.tr(f"留空使用 {driver} 默认模型，或指定模型名称"),
                config["default_models"],
                self.llmGroup,
            )
            setattr(self, f"{prefix}_model_card", model_card)

            effort_card = ComboBoxSettingCard(
                config["effort_cfg"],
                FIF.SPEED_HIGH,
                self.tr("推理强度"),
                self.tr(f"可选设置 {driver} 推理档位（默认表示沿用 CLI 默认设置）"),
                texts=[self.tr("默认"), "low", "medium", "high"],
                parent=self.llmGroup,
            )
            setattr(self, f"{prefix}_effort_card", effort_card)

            self.llm_service_configs[service] = {
                "cards": [path_card, model_card, effort_card],
                "driver": driver,
                "cli_path": path_card,
                "cli_effort": effort_card,
                "api_base": None,
                "api_key": None,
                "model": model_card,
            }

        self.cliBatchSizeCard = RangeSettingCard(
            cfg.cli_batch_size,
            FIF.ALIGNMENT,
            self.tr("CLI 批处理行数"),
            self.tr("仅对本地 CLI 翻译生效（不影响 Gemini / HTTP API 设置）"),
            parent=self.llmGroup,
        )
        self.cliThreadNumCard = RangeSettingCard(
            cfg.cli_thread_num,
            FIF.SPEED_HIGH,
            self.tr("CLI 并发数"),
            self.tr("同时运行的本地 CLI 进程数（建议 1～2）"),
            parent=self.llmGroup,
        )
        self.cliTimeoutCard = RangeSettingCard(
            cfg.cli_timeout_seconds,
            FIF.HISTORY,
            self.tr("CLI 单批超时（秒）"),
            self.tr("仅对本地 CLI 翻译生效，大窗口建议 120～240 秒"),
            parent=self.llmGroup,
        )
        self._cli_shared_cards = [self.cliBatchSizeCard, self.cliThreadNumCard, self.cliTimeoutCard]

        self.webResearchCard = PushSettingCard(
            self.tr("配置"), FIF.LINK, self.tr("联网术语调查"),
            self.tr("默认关闭自动调查。可指定官网、搜索服务和可信域名。"), self.llmGroup,
        )
        self.webResearchCard.clicked.connect(self._configure_web_research)
        self.checkLLMConnectionCard = PushSettingCard(
            self.tr("检查连接"),
            FIF.LINK,
            self.tr("检查 LLM 连接"),
            self.tr("点击检查 API 连接是否正常，并获取模型列表"),
            self.llmGroup,
        )
        self.llm_check_busy_ring = TaskBusyRing(self.checkLLMConnectionCard, start=False)
        self.llm_check_busy_ring.setFixedSize(18, 18)
        self.llm_check_busy_ring.setStrokeWidth(2)
        self.llm_check_busy_ring.hide()
        idx = self.checkLLMConnectionCard.hBoxLayout.indexOf(self.checkLLMConnectionCard.button)
        if idx >= 0:
            self.checkLLMConnectionCard.hBoxLayout.insertWidget(idx, self.llm_check_busy_ring, 0, Qt.AlignRight)
            self.checkLLMConnectionCard.hBoxLayout.insertSpacing(idx + 1, 8)

        self.__onLLMServiceChanged(self.llmServiceCard.comboBox.currentText())

    def __createTranslateServiceCards(self):
        """创建翻译服务相关的配置卡片，低频参数收进 ExpandGroupSettingCard"""
        self.translatorServiceCard = ComboBoxSettingCard(
            cfg.translator_service,
            FIF.ROBOT,
            self.tr("翻译服务"),
            self.tr("选择翻译服务"),
            texts=[
                service.value for service in cfg.translator_service.validator.options
            ],
            parent=self.translate_serviceGroup,
        )

        self.translateAdvancedCard = _DynamicExpandGroupCard(
            FIF.SPEED_HIGH,
            self.tr("翻译高级参数"),
            self.tr("反思翻译、批处理大小、并发线程数与 DeepLx 端点"),
            self.translate_serviceGroup,
        )

        self.needReflectTranslateCard = SwitchSettingCard(
            FIF.EDIT,
            self.tr("需要反思翻译"),
            self.tr("启用反思翻译可以提高翻译质量，但耗费更多时间和token"),
            cfg.need_reflect_translate,
            self.translateAdvancedCard,
        )

        self.deeplxEndpointCard = LineEditSettingCard(
            cfg.deeplx_endpoint,
            FIF.LINK,
            self.tr("DeepLx 后端"),
            self.tr("使用 DeepLx 翻译时必填"),
            "http://127.0.0.1:1188/translate",
            self.translateAdvancedCard,
        )

        self.batchSizeCard = RangeSettingCard(
            cfg.batch_size,
            FIF.ALIGNMENT,
            self.tr("批处理大小"),
            self.tr("每批处理字幕的数量，建议为 10 的倍数"),
            parent=self.translateAdvancedCard,
        )

        self.threadNumCard = RangeSettingCard(
            cfg.thread_num,
            FIF.SPEED_HIGH,
            self.tr("线程数"),
            self.tr("同时发送的请求数，请留意服务限流"),
            parent=self.translateAdvancedCard,
        )

        self.useTranslationCacheCard = SwitchSettingCard(
            FIF.HISTORY,
            self.tr("启用翻译缓存"),
            self.tr("重复翻译相同字幕时复用历史结果；关闭后每次重新请求翻译接口"),
            cfg.use_translation_cache,
            self.translateAdvancedCard,
        )

        self.translateAdvancedCard.addGroupWidget(self.needReflectTranslateCard)
        self.translateAdvancedCard.addGroupWidget(self.deeplxEndpointCard)
        self.translateAdvancedCard.addGroupWidget(self.batchSizeCard)
        self.translateAdvancedCard.addGroupWidget(self.threadNumCard)
        self.translateAdvancedCard.addGroupWidget(self.useTranslationCacheCard)

        self.translate_serviceGroup.addSettingCard(self.translatorServiceCard)
        self.translate_serviceGroup.addSettingCard(self.translateAdvancedCard)

        self.__onTranslatorServiceChanged(
            self.translatorServiceCard.comboBox.currentText()
        )

    def __initWidget(self):
        self.resize(1000, 800)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setViewportMargins(0, 92, 0, 20)
        self.setWidget(self.scrollWidget)
        self.setWidgetResizable(True)
        self.setObjectName("settingInterface")

        self.scrollWidget.setObjectName("scrollWidget")
        self.settingLabel.setObjectName("settingLabel")

        self.__onTranslatorServiceChanged(
            self.translatorServiceCard.comboBox.currentText()
        )

        self.setStyleSheet(
            """
            SettingInterface, #scrollWidget {
                background-color: transparent;
            }
            QScrollArea {
                border: none;
                background-color: transparent;
            }
        """
        )

    def _layout_page_header(self):
        avail_w = max(0, self.width() - 48)
        self.page_header.setFixedWidth(avail_w)
        header_h = max(60, self.page_header.sizeHint().height())
        self.page_header.setGeometry(24, 16, avail_w, header_h)
        self.setViewportMargins(0, header_h + 28, 0, 20)

    def __initLayout(self):
        """初始化布局"""
        self._layout_page_header()

        self.transcribeGroup.addSettingCard(self.transcribeModelCard)
        self.transcribeGroup.addSettingCard(self.useAsrCacheCard)
        self.transcribeGroup.addSettingCard(self.asrReviewModeCard)

        self.llmGroup.addSettingCard(self.llmServiceCard)
        for config in self.llm_service_configs.values():
            for card in config["cards"]:
                self.llmGroup.addSettingCard(card)
        for card in self._cli_shared_cards:
            self.llmGroup.addSettingCard(card)
        self.llmGroup.addSettingCard(self.checkLLMConnectionCard)
        self.llmGroup.addSettingCard(self.webResearchCard)

        self.expandLayout.setSpacing(20)
        self.expandLayout.setContentsMargins(24, 0, 24, 24)
        self._all_groups = [
            self.transcribeGroup,
            self.llmGroup,
            self.translate_serviceGroup,
            self.translateGroup,
            self.subtitleGroup,
            self.saveGroup,
            self.personalGroup,
            self.aboutGroup,
        ]
        for group in self._all_groups:
            self.expandLayout.addWidget(group)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_page_header()

    def _focus_search_input(self):
        self.search_input.setFocus()
        self.search_input.selectAll()

    def _card_search_text(self, card) -> str:
        parts = []
        for attr in ("titleLabel", "contentLabel"):
            lbl = getattr(card, attr, None)
            if lbl is not None and hasattr(lbl, "text"):
                parts.append(lbl.text())
        inner = getattr(card, "card", None)
        if inner is not None:
            for attr in ("titleLabel", "contentLabel"):
                lbl = getattr(inner, attr, None)
                if lbl is not None and hasattr(lbl, "text"):
                    parts.append(lbl.text())
        return " ".join(parts).lower()

    @staticmethod
    def _group_cards(group) -> list:
        widgets = getattr(group.cardLayout, "_ExpandLayout__widgets", None)
        if widgets is not None:
            return list(widgets)
        return [w for w in group.children() if isinstance(w, QWidget) and w is not group.titleLabel]

    def _filter_settings(self, query: str):
        needle = (query or "").strip().lower()
        collapsible_cards = [
            c for c in (
                getattr(self, "translateAdvancedCard", None),
                getattr(self, "subtitleOptimizeAdvancedCard", None),
                getattr(self, "subtitleAdvancedCard", None),
                getattr(self, "displayAdvancedCard", None),
            )
            if c is not None
        ]
        if not needle:
            if not self._search_active:
                return
            self._search_active = False
            hidden_before = getattr(self, "_pre_search_hidden_cards", set())
            for group in self._all_groups:
                group.setVisible(True)
                for w in self._group_cards(group):
                    w.setVisible(w not in hidden_before)
                group.adjustSize()
            for card in collapsible_cards:
                for child in getattr(card, "widgets", ()):
                    child.setVisible(child not in hidden_before)
                card._adjustViewSize()
                was_open = self._pre_search_expand_state.get(card, False)
                card.setExpand(was_open)
            self._pre_search_expand_state.clear()
            self._pre_search_hidden_cards = set()
            self.__onLLMServiceChanged(self.llmServiceCard.comboBox.currentText())
            self.__onTranslatorServiceChanged(self.translatorServiceCard.comboBox.currentText())
            self.expandLayout.update()
            self.scrollWidget.adjustSize()
            return

        if not self._search_active:
            self._search_active = True
            self._pre_search_expand_state = {card: card.isExpand for card in collapsible_cards}
            hidden_before = set()
            for group in self._all_groups:
                for w in self._group_cards(group):
                    if w.isHidden():
                        hidden_before.add(w)
            for card in collapsible_cards:
                for child in getattr(card, "widgets", ()):
                    if child.isHidden():
                        hidden_before.add(child)
            self._pre_search_hidden_cards = hidden_before

        hidden_before = getattr(self, "_pre_search_hidden_cards", set())
        for group in self._all_groups:
            group_title_hit = needle in group.titleLabel.text().lower()
            any_visible = False
            for w in self._group_cards(group):
                if w in hidden_before:
                    continue
                if isinstance(w, _DynamicExpandGroupCard):
                    header_hit = group_title_hit or needle in self._card_search_text(w)
                    child_hit = False
                    for child in getattr(w, "widgets", ()):
                        if child in hidden_before:
                            continue
                        hit = header_hit or needle in self._card_search_text(child)
                        child.setVisible(hit)
                        if hit:
                            child_hit = True
                    show_card = header_hit or child_hit
                    w.setVisible(show_card)
                    if show_card:
                        w._adjustViewSize()
                        w.setExpand(True)
                        any_visible = True
                else:
                    hit = group_title_hit or needle in self._card_search_text(w)
                    w.setVisible(hit)
                    if hit:
                        any_visible = True
            group.setVisible(any_visible)
            group.adjustSize()
        self.expandLayout.update()
        self.scrollWidget.adjustSize()

    def __connectSignalToSlot(self):
        """连接信号与槽"""
        cfg.appRestartSig.connect(self.__showRestartTooltip)

        self.llmServiceCard.comboBox.currentTextChanged.connect(
            self.__onLLMServiceChanged
        )
        self.translatorServiceCard.comboBox.currentTextChanged.connect(
            self.__onTranslatorServiceChanged
        )

        self.checkLLMConnectionCard.clicked.connect(self.checkLLMConnection)
        self.savePathCard.clicked.connect(self.__onsavePathCardClicked)
        self.cleanupTracksCard.clicked.connect(self._cleanup_tracks)

        self.subtitleStyleCard.linkButton.clicked.connect(
            lambda: self.window().switchTo(self.window().subtitleStyleInterface)
        )
        self.subtitleLayoutCard.linkButton.clicked.connect(
            lambda: self.window().switchTo(self.window().subtitleStyleInterface)
        )

        # 个性化（在 ComboBoxSettingCard 完成 qconfig.set 更新 qconfig.theme 后再刷新全局样式表）
        self.themeCard.comboBox.currentIndexChanged.connect(self.__onThemeChanged)
        self.themeColorCard.colorChanged.connect(setThemeColor)

        # 全局 signalBus
        self.transcribeModelCard.comboBox.currentTextChanged.connect(
            self.__onTranscribeModelChanged
        )
        self.subtitleCorrectCard.checkedChanged.connect(
            signalBus.subtitle_optimization_changed
        )
        self.subtitleTranslateCard.checkedChanged.connect(
            signalBus.subtitle_translation_changed
        )
        self.targetLanguageCard.comboBox.currentTextChanged.connect(
            signalBus.target_language_changed
        )
        self.search_input.textChanged.connect(self._filter_settings)
        self.softSubtitleCard.checkedChanged.connect(signalBus.soft_subtitle_changed)
        self.softSubtitleCard.checkedChanged.connect(self._sync_synthesis_dependencies)
        self.needVideoCard.checkedChanged.connect(signalBus.need_video_changed)

        # Keep collapsed ExpandGroupSettingCard summaries up to date
        self._summary_cfg_items = (
            cfg.llm_service,
            cfg.translator_service,
            cfg.need_reflect_translate,
            cfg.batch_size,
            cfg.thread_num,
            cfg.cli_batch_size,
            cfg.cli_thread_num,
            cfg.use_translation_cache,
            cfg.deeplx_endpoint,
            cfg.need_optimize,
            cfg.need_translate,
            cfg.skip_nonverbal_translation,
            cfg.needs_remove_punctuation,
            cfg.subtitle_layout,
            cfg.soft_subtitle,
            cfg.export_all_layouts,
            cfg.dpiScale,
            cfg.language,
        )
        for item in self._summary_cfg_items:
            item.valueChanged.connect(self._refresh_expand_summaries)
        for item in (cfg.web_research_enabled, cfg.web_search_provider, cfg.web_official_domains):
            item.valueChanged.connect(self._refresh_web_research_summary)

    def _sync_synthesis_dependencies(self, *_):
        soft = bool(cfg.soft_subtitle.value)
        self.needVideoCard.setEnabled(not soft)
        self.needVideoCard.setContent(
            self.tr("当前已开启软字幕模式，自动合成视频仅在硬字幕模式下生效")
            if soft
            else self.tr("硬字幕模式下，字幕处理完成后自动生成视频")
        )

    def _refresh_web_research_summary(self, *_):
        if not hasattr(self, "webResearchCard"):
            return
        provider_labels = {
            "manual": self.tr("仅手动网址"),
            "searxng": "SearXNG",
            "tavily": "Tavily",
            "brave": "Brave Search",
        }
        auto_txt = self.tr("自动调查开") if cfg.web_research_enabled.value else self.tr("自动调查关")
        prov_txt = provider_labels.get(str(cfg.web_search_provider.value or "manual"), self.tr("仅手动网址"))
        domains = [d.strip() for d in str(cfg.web_official_domains.value or "").split(",") if d.strip()]
        dom_txt = self.tr(" · {0} 个可信域名").format(len(domains)) if domains else ""
        self.webResearchCard.setContent(f"{auto_txt} · {prov_txt}{dom_txt}")

    def __onTranscribeModelChanged(self, model_text: str):
        cfg.set(cfg.moss_auto_fallback, False)
        signalBus.transcription_model_changed.emit(model_text)

    def __onThemeChanged(self, _index: int):
        setTheme(cfg.get(cfg.themeMode))

    def stop_background_tasks(self):
        self._closing = True
        worker = self.connection_thread
        if worker and worker.isRunning():
            worker.stop()
            return worker
        return None

    def closeEvent(self, event):
        self.stop_background_tasks()
        for card in self.findChildren(LineEditSettingCard):
            card.flush()
        for item in getattr(self, "_summary_cfg_items", ()):
            try:
                item.valueChanged.disconnect(self._refresh_expand_summaries)
            except (TypeError, RuntimeError):
                pass
        super().closeEvent(event)

    def _refresh_expand_summaries(self, *_):
        if hasattr(self, "translateAdvancedCard"):
            service = cfg.translator_service.value
            if service == TranslatorServiceEnum.OPENAI:
                reflect = self.tr("反思开") if cfg.need_reflect_translate.value else self.tr("反思关")
                if cfg.llm_service.value in LOCAL_CLI_LLM_SERVICES:
                    self.translateAdvancedCard.setContent(
                        self.tr(
                            f"本地 CLI 批处理 {cfg.cli_batch_size.value} 条 · 并发 {cfg.cli_thread_num.value} 线程 · {reflect}"
                        )
                    )
                else:
                    self.translateAdvancedCard.setContent(
                        self.tr(f"批处理 {cfg.batch_size.value} 条 · 并发 {cfg.thread_num.value} 线程 · {reflect}")
                    )
            elif service == TranslatorServiceEnum.DEEPLX:
                endpoint_state = self.tr("已配置端点") if cfg.deeplx_endpoint.value.strip() else self.tr("未配置端点")
                self.translateAdvancedCard.setContent(
                    self.tr(f"DeepLx {endpoint_state} · 并发 {cfg.thread_num.value} 线程")
                )
            else:
                self.translateAdvancedCard.setContent(
                    self.tr(f"并发 {cfg.thread_num.value} 线程")
                )

        if hasattr(self, "subtitleOptimizeAdvancedCard"):
            opt_txt = self.tr("单独校正开") if cfg.need_optimize.value else self.tr("单独校正关")
            punct_txt = self.tr("去末尾标点开") if cfg.needs_remove_punctuation.value else self.tr("保留标点")
            if cfg.need_translate.value and cfg.translator_service.value == TranslatorServiceEnum.OPENAI:
                opt_txt = self.tr("翻译时校正")
            skip_txt = self.tr("拟声词免译") if cfg.skip_nonverbal_translation.value else self.tr("翻译拟声词")
            self.subtitleOptimizeAdvancedCard.setContent(f"{opt_txt} · {punct_txt} · {skip_txt}")

        if hasattr(self, "subtitleAdvancedCard"):
            sub_mode = self.tr("软字幕封装") if cfg.soft_subtitle.value else self.tr("硬字幕烧录")
            extra_txt = self.tr(" · 导出全部排布") if cfg.export_all_layouts.value else ""
            self.subtitleAdvancedCard.setContent(
                self.tr(f"排布：{cfg.subtitle_layout.value} · {sub_mode}{extra_txt}")
            )

        if hasattr(self, "displayAdvancedCard"):
            scale_val = cfg.dpiScale.value
            scale_txt = self.tr("跟随系统") if scale_val == "Auto" else f"{int(float(scale_val) * 100)}%"
            self.displayAdvancedCard.setContent(
                self.tr(f"缩放：{scale_txt} · 语言：{self.languageCard.comboBox.currentText()}（重启生效）")
            )

    def __showRestartTooltip(self):
        """显示重启提示"""
        InfoBar.success(
            self.tr("更新成功"),
            self.tr("配置将在重启后生效"),
            duration=1500,
            parent=self,
        )

    def _cleanup_tracks(self):
        from app.components.dialogue_cleanup import open_track_cleanup
        open_track_cleanup(self)

    def __onsavePathCardClicked(self):
        """处理保存路径卡片点击事件"""
        folder = QFileDialog.getExistingDirectory(self, self.tr("选择文件夹"), "./")
        if not folder or cfg.get(cfg.work_dir) == folder:
            return
        cfg.set(cfg.work_dir, folder)
        self.savePathCard.setContent(folder)

    def _connection_inputs(self):
        current_service = LLMServiceEnum(self.llmServiceCard.comboBox.currentText())
        service_config = self.llm_service_configs.get(current_service)
        if not service_config:
            return

        if current_service in LOCAL_CLI_LLM_SERVICES:
            exe = service_config["cli_path"].lineEdit.text().strip()
            effort = service_config["cli_effort"].comboBox.currentText().strip()
            model = service_config["model"].comboBox.currentText().strip()
            api_base = build_local_cli_url(service_config["driver"], executable=exe, effort=effort)
            return current_service, api_base, "local-cli", model

        api_base = (
            service_config["api_base"].lineEdit.text()
            if service_config["api_base"]
            else ""
        )
        api_key = (
            service_config["api_key"].lineEdit.text()
            if service_config["api_key"]
            else ""
        )
        model = (
            service_config["model"].comboBox.currentText()
            if service_config["model"]
            else ""
        )

        api_base = (api_base or "").strip()
        return current_service, api_base, api_key, model

    def checkLLMConnection(self):
        """检查 LLM 连接"""
        if self._closing or (self.connection_thread and self.connection_thread.isRunning()):
            return
        inputs = self._connection_inputs()
        if not inputs:
            return
        service, api_base, api_key, model = inputs
        if not (api_base.startswith(("http://", "https://")) or is_local_cli_url(api_base)):
            InfoBar.error(
                self.tr("错误"),
                self.tr("请输入正确的 API Base, 含有 /v1"),
                duration=3000,
                parent=self,
            )
            return

        self.checkLLMConnectionCard.button.setEnabled(False)
        self.checkLLMConnectionCard.button.setText(self.tr("正在检查..."))
        self.llm_check_busy_ring.show()

        self.connection_thread = LLMConnectionThread(api_base, api_key, model)
        self.connection_thread.service = service
        self.connection_thread.result.connect(self.onConnectionCheckFinished)
        self.connection_thread.error.connect(self.onConnectionCheckError)
        self.connection_thread.start()

    def _accept_connection_result(self):
        worker = self.connection_thread
        if self._closing or worker is None or self.sender() is not worker:
            return False
        self.llm_check_busy_ring.hide()
        self.checkLLMConnectionCard.button.setEnabled(True)
        self.checkLLMConnectionCard.button.setText(self.tr("检查连接"))
        self.connection_thread = None
        return self._connection_inputs() == (worker.service, worker.api_base, worker.api_key, worker.model)

    def onConnectionCheckError(self, message):
        if not self._accept_connection_result():
            return
        InfoBar.error(self.tr("LLM 连接测试错误"), message, duration=3000, parent=self)

    def onConnectionCheckFinished(self, is_success, message, models):
        if not self._accept_connection_result():
            return

        current_service = LLMServiceEnum(self.llmServiceCard.comboBox.currentText())

        if models:
            service_config = self.llm_service_configs.get(current_service)
            if service_config and service_config["model"]:
                temp = service_config["model"].comboBox.currentText()
                items = list(models)
                if current_service in LOCAL_CLI_LLM_SERVICES and "" not in items:
                    items.insert(0, "")
                service_config["model"].setItems(items)
                service_config["model"].comboBox.setCurrentText(temp)

        if not is_success:
            if models:
                InfoBar.success(
                    self.tr("获取模型列表成功"),
                    self.tr("共 {0} 个模型").format(len(models)),
                    duration=3000,
                    parent=self,
                )
            InfoBar.error(
                self.tr("LLM 连接测试错误"), message, duration=3000, parent=self
            )
        else:
            extra = self.tr(" · 已获取 {0} 个模型").format(len(models)) if models else ""
            InfoBar.success(
                self.tr("LLM 连接测试成功"), f"{message}{extra}", duration=3000, parent=self
            )

    def __onLLMServiceChanged(self, service):
        """处理LLM服务切换事件"""
        current_service = LLMServiceEnum(service)

        for config in self.llm_service_configs.values():
            for card in config["cards"]:
                card.setVisible(False)
        is_cli = current_service in LOCAL_CLI_LLM_SERVICES
        for card in self._cli_shared_cards:
            card.setVisible(is_cli)

        if current_service in self.llm_service_configs:
            for card in self.llm_service_configs[current_service]["cards"]:
                card.setVisible(True)

            service_config = self.llm_service_configs[current_service]
            if current_service == LLMServiceEnum.OLLAMA and service_config["api_key"]:
                if not service_config["api_key"].lineEdit.text():
                    service_config["api_key"].lineEdit.setText("ollama")
            if (
                current_service == LLMServiceEnum.LM_STUDIO
                and service_config["api_key"]
            ):
                if not service_config["api_key"].lineEdit.text():
                    service_config["api_key"].lineEdit.setText("lm-studio")

        self.llmGroup.adjustSize()
        self.expandLayout.update()

    def __onTranslatorServiceChanged(self, service):
        is_openai = service in [TranslatorServiceEnum.OPENAI.value]
        is_deeplx = service in [TranslatorServiceEnum.DEEPLX.value]

        self.translateAdvancedCard.set_group_widget_visible(self.needReflectTranslateCard, is_openai)
        self.translateAdvancedCard.set_group_widget_visible(self.batchSizeCard, is_openai)
        self.translateAdvancedCard.set_group_widget_visible(self.deeplxEndpointCard, is_deeplx)
        self.translateAdvancedCard.set_group_widget_visible(self.threadNumCard, True)
        self.translateAdvancedCard.set_group_widget_visible(self.useTranslationCacheCard, True)

        self._refresh_expand_summaries()
        self.translate_serviceGroup.adjustSize()
        self.expandLayout.update()


class LLMConnectionThread(CancellableThread):
    result = pyqtSignal(bool, str, list)
    error = pyqtSignal(str)

    def __init__(self, api_base, api_key, model):
        super().__init__()
        self.api_base = api_base
        self.api_key = api_key
        self.model = model

    @cancellable_run
    def run(self):
        """检查 LLM 连接并获取模型列表"""
        try:
            is_success, message = test_openai(self.api_base, self.api_key, self.model)
            if not self.isInterruptionRequested():
                models = get_openai_models(self.api_base, self.api_key)
                if not self.isInterruptionRequested():
                    self.result.emit(is_success, message, models)
        except Exception as e:
            if not self.isInterruptionRequested():
                self.error.emit(str(e))
