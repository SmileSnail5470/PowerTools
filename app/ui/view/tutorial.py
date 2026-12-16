from collections.abc import Callable
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from app.ui.library.qfluentwidgets import (
    CaptionLabel,
    FlowLayout,
    FluentIcon as FIF,
    IconWidget,
    InfoBar,
    InfoBarPosition,
    PushButton,
    ScrollArea,
    SimpleCardWidget,
    StrongBodyLabel,
    SubtitleLabel,
    setFont,
)
from app.ui.widgets.gradient_header_widget import GradientHeader


class GuideCard(SimpleCardWidget):
    def __init__(
        self,
        icon: object,
        title: str,
        content: str,
        tip: str = "",
        tags: tuple[str, ...] = (),
        actions: tuple[tuple[str, object, Callable[[], None]], ...] = (),
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("guideCard")
        self.setBorderRadius(12)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        header_layout = QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)

        icon_container = QFrame(self)
        icon_container.setObjectName("guideIconContainer")
        icon_container.setFixedSize(36, 36)
        icon_container.setStyleSheet(
            """
            QFrame#guideIconContainer {
                background: #f0efff;
                border: 1px solid #e2dfff;
                border-radius: 10px;
            }
            """
        )
        icon_layout = QVBoxLayout(icon_container)
        icon_layout.setContentsMargins(9, 9, 9, 9)
        icon_widget = IconWidget(icon, icon_container)
        icon_widget.setFixedSize(18, 18)
        icon_layout.addWidget(icon_widget)

        title_label = StrongBodyLabel(title, self)
        title_label.setWordWrap(True)
        header_layout.addWidget(icon_container, 0, Qt.AlignTop)
        header_layout.addWidget(title_label, 1, Qt.AlignVCenter)
        if tip:
            tip_label = QLabel(tip, self)
            tip_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            setFont(tip_label, fontSize=11, weight=QFont.DemiBold)
            tip_label.setStyleSheet(
                """
                QLabel {
                    color: #087f5b;
                    background: #e8f7f1;
                    border-radius: 10px;
                    padding: 4px 9px;
                }
                """
            )
            header_layout.addWidget(tip_label, 0, Qt.AlignTop)
        layout.addLayout(header_layout)

        content_label = CaptionLabel(content, self)
        content_label.setWordWrap(True)
        content_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        content_label.setTextColor("#606060", "#d0d0d0")
        layout.addWidget(content_label)
        layout.addStretch(1)

        if tags:
            tag_layout = FlowLayout(needAni=False)
            tag_layout.setContentsMargins(0, 0, 0, 0)
            tag_layout.setHorizontalSpacing(6)
            tag_layout.setVerticalSpacing(6)
            for tag in tags:
                tag_layout.addWidget(self._create_tag(tag))
            layout.addLayout(tag_layout)

        if actions:
            action_layout = FlowLayout(needAni=False)
            action_layout.setContentsMargins(0, 2, 0, 0)
            action_layout.setHorizontalSpacing(8)
            action_layout.setVerticalSpacing(8)
            for text, action_icon, callback in actions:
                button = PushButton(text, self, action_icon)
                button.setFixedHeight(30)
                button.setCursor(Qt.PointingHandCursor)
                button.setAccessibleName(text)
                button.clicked.connect(callback)
                action_layout.addWidget(button)
            layout.addLayout(action_layout)

    def _create_tag(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        setFont(label, fontSize=11, weight=QFont.DemiBold)
        label.setStyleSheet(
            """
            QLabel {
                color: #5146b8;
                background: #f0efff;
                border: 1px solid #dedbff;
                border-radius: 9px;
                padding: 3px 8px;
            }
            """
        )
        return label


class Tutorial(QWidget):
    settingsRequested = Signal()

    RELEASES_URL = "https://pan.quark.cn/s/82baadea041e"
    FFMPEG_URL = "https://pan.quark.cn/s/82baadea041e"
    CUDA_URL = "https://pan.quark.cn/s/82baadea041e"
    CUDNN_URL = "https://pan.quark.cn/s/82baadea041e"
    MODEL_URL = "https://pan.quark.cn/s/9882c326a44d"

    def __init__(self, parent=None):
        super().__init__(parent=parent)
        self.setObjectName("Tutorial")
        self._setup_ui()

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(12)

        self._setup_header(main_layout)
        self._setup_content(main_layout)

    def _setup_header(self, main_layout: QVBoxLayout):
        header = GradientHeader(parent=self)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(30, 10, 30, 10)
        header_layout.setSpacing(16)

        title_container = QWidget(header)
        title_layout = QVBoxLayout(title_container)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(1)

        title_label = QLabel(self.tr("📖 使用指南"), title_container)
        setFont(title_label, fontSize=24, weight=QFont.Bold)
        title_label.setStyleSheet("color: white;")

        title_layout.addWidget(title_label)
        header_layout.addWidget(title_container)
        header_layout.addStretch(1)

        download_button = PushButton(self.tr("📥 下载最新版"), header)
        download_button.setCursor(Qt.PointingHandCursor)
        download_button.setAccessibleName(self.tr("打开 PowerTools Releases 页面"))
        download_button.setStyleSheet(
            """
            PushButton {
                color: white;
                background-color: rgba(255, 255, 255, 0.20);
                border: 1px solid rgba(255, 255, 255, 0.38);
                border-radius: 8px;
                padding: 7px 14px;
            }
            PushButton:hover {
                background-color: rgba(255, 255, 255, 0.30);
            }
            PushButton:pressed {
                background-color: rgba(255, 255, 255, 0.16);
            }
            """
        )
        download_button.clicked.connect(
            lambda: self._open_url(self.RELEASES_URL)
        )
        header_layout.addWidget(download_button, 0, Qt.AlignVCenter)

        main_layout.addWidget(header)

    def _setup_content(self, main_layout: QVBoxLayout):
        scroll = ScrollArea(self)
        scroll.setObjectName("tutorialScroll")

        page = QWidget(scroll)
        page_layout = QHBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)

        content = QWidget(page)
        content.setObjectName("tutorialContent")
        # content.setMaximumWidth(1080)
        # content.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(24, 20, 24, 48)
        content_layout.setSpacing(28)
        content_layout.setAlignment(Qt.AlignTop)

        content_layout.addWidget(self._create_environment_section())
        content_layout.addWidget(self._create_feature_section())
        content_layout.addWidget(self._create_quick_start_section())
        content_layout.addWidget(self._create_tips_section())

        page_layout.addWidget(content, 1, Qt.AlignTop)
        scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.enableTransparentBackground()
        main_layout.addWidget(scroll, 1)

    def _create_quick_start_section(self) -> QWidget:
        cards = [
            GuideCard(
                FIF.TILES,
                self.tr("1 · 选择工具"),
                self.tr("从左侧导航进入水印、OCR、图像编辑等功能；常用工具箱位于底部导航。"),
                parent=self,
            ),
            GuideCard(
                FIF.FOLDER,
                self.tr("2 · 添加素材"),
                self.tr("选择图片、视频或目录，再按当前功能的页面提示设置参数。"),
                parent=self,
            ),
            GuideCard(
                FIF.PLAY,
                self.tr("3 · 开始处理"),
                self.tr("确认硬件、模型与参数后提交任务；任务完成后在预览区核对结果。"),
                parent=self,
            ),
        ]
        return self._create_section(
            self.tr("快速开始"),
            self.tr("只需三步即可完成一次任务。"),
            cards,
            columns=3,
        )

    def _create_environment_section(self) -> QWidget:
        cards = [
            GuideCard(
                FIF.SPEED_HIGH,
                self.tr("硬件加速"),
                self.tr("启动时自动检测硬件。支持 CPU、NVIDIA CUDA 12/13、AMD 显卡、Intel 显卡。按「硬件加速」结果配置。"),
                tip=self.tr("推荐配置"),
                tags=(self.tr("自动检测"), self.tr("CPU / GPU")),
                actions=(
                    (
                        self.tr("设置"),
                        FIF.SETTING,
                        self.settingsRequested.emit,
                    ),
                ),
                parent=self,
            ),
            GuideCard(
                FIF.ROBOT,
                self.tr("本地 AI 模型"),
                self.tr("在「本地 AI 模型」选择 CPU 或 GPU、并按模型类型下载所需能力。手动下载需将 CPU/GPU 目录放到模型目录下，并改为小写 cpu/gpu。"),
                tip=self.tr("按需下载"),
                tags=(self.tr("CPU / GPU"),),
                actions=(
                    (
                        self.tr("手动下载(可选)"),
                        FIF.DOWNLOAD,
                        lambda: self._open_url(self.MODEL_URL),
                    ),
                    (
                        self.tr("打开设置"),
                        FIF.SETTING,
                        self.settingsRequested.emit,
                    ),
                ),
                parent=self,
            ),
            GuideCard(
                FIF.VIDEO,
                self.tr("FFmpeg"),
                self.tr("视频读写需要 FFmpeg，请选择其 bin 目录并完成验证。"),
                tip=self.tr("视频必备"),
                tags=(self.tr("视频任务"),),
                actions=(
                    (
                        self.tr("下载"),
                        FIF.DOWNLOAD,
                        lambda: self._open_url(self.FFMPEG_URL),
                    ),
                    (
                        self.tr("设置"),
                        FIF.SETTING,
                        self.settingsRequested.emit,
                    ),
                ),
                parent=self,
            ),
        ]
        return self._create_section(
            self.tr("环境准备"),
            self.tr("普通图片任务可直接使用，视频和 AI 功能需额外配置。"),
            cards,
            columns=3,
        )

    def _create_feature_section(self) -> QWidget:
        cards = [
            GuideCard(
                FIF.ADD_TO,
                self.tr("水印添加"),
                self.tr("设置内容、位置与透明度，支持可见和盲水印。"),
                tags=(self.tr("可见水印与盲水印"),),
                parent=self,
            ),
            GuideCard(
                FIF.ERASE_TOOL,
                self.tr("水印移除"),
                self.tr("支持图片、视频可见水印移除，可自动检测或手动选区，再选择模型完成修复。"),
                tags=(self.tr("图片"), self.tr("视频")),
                parent=self,
            ),
            GuideCard(
                FIF.DOCUMENT,
                self.tr("文字提取"),
                self.tr("识别图片中的文字并导出结果；可在处理前确认素材和所需模型。"),
                tags=(self.tr("OCR"),),
                parent=self,
            ),
            GuideCard(
                FIF.EMBED,
                self.tr("盲水印"),
                self.tr("支持盲水印的添加、提取和移除；图片与视频任务可在同一页面选择。"),
                tags=(self.tr("盲水印"),),
                parent=self,
            ),
            GuideCard(
                FIF.BRUSH,
                self.tr("图像编辑"),
                self.tr("使用提示词、局部选区或内容替换描述目标效果，并从预览中核对修改。"),
                tags=(self.tr("提示词"), self.tr("局部重绘")),
                parent=self,
            ),
            GuideCard(
                FIF.BRUSH,
                self.tr("图像修复"),
                self.tr("支持修复、增强与超分辨率等图像处理场景；部分能力会根据素材类型加载对应模型。"),
                tags=(self.tr("修复"), self.tr("增强"), self.tr("超分")),
                parent=self,
            ),
            GuideCard(
                FIF.CUT,
                self.tr("常用工具箱"),
                self.tr("可按比例智能裁剪或自由裁剪图片和视频，并在裁剪后合成处理结果。"),
                tags=(self.tr("媒体裁剪"), self.tr("结果合成")),
                parent=self,
            ),
        ]
        return self._create_section(
            self.tr("功能概览"),
            self.tr("AI 功能首次使用前，请先在设置中下载对应模型。"),
            cards,
            columns=3,
        )

    def _create_tips_section(self) -> QWidget:
        cards = [
            GuideCard(
                FIF.SPEED_MEDIUM,
                self.tr("合理设置并行数"),
                self.tr("根据机器内存或显存设置任务并行数；显存较小或首次运行时建议从 1 开始。"),
                actions=(
                    (
                        self.tr("调整设置"),
                        FIF.SETTING,
                        self.settingsRequested.emit,
                    ),
                ),
                parent=self,
            ),
            GuideCard(
                FIF.SAVE_COPY,
                self.tr("先备份，再试跑"),
                self.tr("不要覆盖唯一原件。先用 3–5 个副本确认参数和输出质量。"),
                tags=(self.tr("安全提示"),),
                parent=self,
            ),
            GuideCard(
                FIF.CERTIFICATE,
                self.tr("确认授权状态"),
                self.tr("Free 与 Pro 的可用能力以「授权」页面和实际许可证为准。换机、激活或导入 lic 文件前请先核对设备标识。"),
                tags=(self.tr("设备绑定"),),
                parent=self,
            ),
        ]
        return self._create_section(
            self.tr("使用建议"),
            self.tr("正式批处理前做好资源评估和素材备份。"),
            cards,
            columns=3,
        )

    def _create_section(
        self,
        title: str,
        description: str,
        cards: list[GuideCard],
        columns: int,
    ) -> QWidget:
        section = QWidget(self)
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(10)

        title_label = SubtitleLabel(title, section)
        description_label = CaptionLabel(description, section)
        description_label.setWordWrap(True)
        description_label.setTextColor("#606060", "#d0d0d0")
        section_layout.addWidget(title_label)
        section_layout.addWidget(description_label)

        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        for index, card in enumerate(cards):
            grid.addWidget(card, index // columns, index % columns)
        for column in range(columns):
            grid.setColumnStretch(column, 1)
        section_layout.addLayout(grid)
        return section

    def _open_url(self, url: str):
        if QDesktopServices.openUrl(QUrl(url)):
            return
        InfoBar.error(
            title=self.tr("无法打开链接"),
            content=self.tr(
                "请检查系统默认浏览器设置，或手动复制链接：{url}"
            ).format(url=url),
            duration=5000,
            parent=self,
            position=InfoBarPosition.TOP,
        )
