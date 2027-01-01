from typing import Any
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelPlacement:
    capability: str                   # 所属能力页，如 "watermark_remove"
    media: str = "image"              # "image" | "video"
    tab: str | None = None            # UI 分区；默认与 media 相同（如 watermark_remove 的 image/document/video）
    order: int = 100                  # 同一分区内卡片顺序
    primary: bool = True              # True 首屏展示；False 收进“更多模型”
    show_card: bool = True            # False 不在界面渲染模型卡片，但仍参与能力/下载映射（后台依赖/隐藏模型）
    model_dirs: tuple[str, ...] = ()  # 该能力/媒体下的模型依赖目录（空表示无需额外目录）
    presentation: dict[str, Any] = field(default_factory=dict)  # 可选覆盖 title/description/icon/color/badge

    @property
    def section(self) -> str:
        return self.tab or self.media


@dataclass(frozen=True)
class ModelProfile:
    model_name: str
    title: str
    description: str
    icon: str
    color: str
    badge: str | None = None
    suitable: tuple[str, ...] = ()
    unsuitable: tuple[str, ...] = ()
    watermark_types: tuple[str, ...] = ()
    speed: str = ""
    quality: str = ""
    vram: str = ""
    supports_detection_repair: bool = True
    supports_end_to_end: bool = False
    placements: tuple[ModelPlacement, ...] = ()

    def to_presentation(self) -> dict:
        return {
            "title": self.title,
            "description": self.description,
            "icon": self.icon,
            "color": self.color,
            "badge": self.badge,
        }

    def placement_for(self, capability_key: str | None, media: str | None = None, tab: str | None = None) -> ModelPlacement | None:
        for placement in self.placements:
            if capability_key is not None and placement.capability != capability_key:
                continue
            if media is not None and placement.media != media:
                continue
            if tab is not None and placement.section != tab:
                continue
            return placement
        return None

    def presentation_for(self, capability_key: str | None = None, media: str | None = None, tab: str | None = None) -> dict:
        presentation = self.to_presentation()
        placement = self.placement_for(capability_key, media, tab)
        if placement is not None:
            presentation.update(placement.presentation)
        return presentation

    def tooltip(self, capability_key: str | None = None, media: str | None = None, tab: str | None = None) -> str:
        lines = []
        if self.watermark_types:
            lines.append("水印类型：" + "、".join(self.watermark_types))
        if self.suitable:
            lines.append("适合：" + "、".join(self.suitable))
        if self.unsuitable:
            lines.append("不适合：" + "、".join(self.unsuitable))
        if self.speed:
            lines.append(f"速度：{self.speed}")
        if self.quality:
            lines.append(f"效果：{self.quality}")
        if self.vram:
            lines.append(f"显存：{self.vram}")
        return "\n".join(lines)


def _create_model_placement_instance(
    capability: str,
    media: str = "image",
    tab: str | None = None,
    order: int = 100,
    primary: bool = True,
    show_card: bool = True,
    model_dirs: tuple[str, ...] = (),
    presentation: dict[str, Any] | None = None,
) -> ModelPlacement:
    return ModelPlacement(
        capability=capability,
        media=media,
        tab=tab,
        order=order,
        primary=primary,
        show_card=show_card,
        model_dirs=tuple(model_dirs),
        presentation=dict(presentation or {}),
    )


IMAGE_COMPLEXITY_TIERS: dict[str, dict[str, Any]] = {
    "all": {
        "label": "全量",
        "badge": "全部模型",
        "hint": "保持当前全部模型卡片状态",
        "accent": "#0F6CBD",
        "accent_rgb": (15, 108, 189),
        "accent_soft": "#E8F2FF",
        "models": (),
    },
    "precision": {
        "label": "深度精修",
        "badge": "效果最佳",
        "hint": "优先显示高保真与复杂场景重绘模型",
        "accent": "#5B5FC7",
        "accent_rgb": (91, 95, 199),
        "accent_soft": "#EEEEFD",
        "models": ("precision_edit", "general_edit"),
    },
    "fast": {
        "label": "快速高质",
        "badge": "日常首选",
        "hint": "兼顾修复自然度与处理速度的常用模型",
        "accent": "#0078D4",
        "accent_rgb": (0, 120, 212),
        "accent_soft": "#E6F4FF",
        "models": ("natural_removal", "object_removal"),
    },
    "light": {
        "label": "轻量备选",
        "badge": "轻量高效",
        "hint": "低资源占用，适合简单水印快速清理",
        "accent": "#0D9488",
        "accent_rgb": (13, 148, 136),
        "accent_soft": "#E6F7F5",
        "models": ("coordfill", "patchwiper", "lama", "emdf", "grig"),
    },
}


MODEL_PROFILES: dict[str, ModelProfile] = {
    # ================= 水印移除：图片模型 =================
    "precision_edit": ModelProfile(
        model_name="precision_edit",
        title="精准修复",
        description="任意复杂水印，精细保真",
        icon="🎯",
        color="#f97316",
        badge="效果最佳",
        suitable=("任意复杂水印", "叠加物体/人像", "高保真要求"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "字幕", "复杂叠加"),
        speed="很慢【CPU 20+分钟·GPU 2-3分钟】",
        quality="极高",
        vram="自适应·较高",
        supports_detection_repair=True,
        supports_end_to_end=True,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "image_edit/precision_edit"),
            ),
            _create_model_placement_instance(
                capability="image_edit",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("image_edit/precision_edit",),
                presentation={"title": "精细编辑", "description": "精准修改，细节出色", "icon": "🧠", "color": "#f093fb", "badge": "推荐"},
            ),
        ),
    ),
    "general_edit": ModelProfile(
        model_name="general_edit",
        title="智能重绘",
        description="复杂场景重绘，比精准快",
        icon="✨",
        color="#667eea",
        suitable=("复杂水印/叠加物体", "需重建背景"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "字幕", "复杂叠加"),
        speed="慢【CPU 3-5分钟·GPU 30秒左右】",
        quality="高",
        vram="自适应·较高",
        supports_detection_repair=True,
        supports_end_to_end=True,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "image_edit/general_edit"),
            ),
            _create_model_placement_instance(
                capability="image_edit",
                media="image",
                tab="image",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("image_edit/general_edit",),
                presentation={"title": "通用编辑", "description": "智能理解，一般创作", "icon": "✨", "color": "#667eea", "badge": None},
            ),
        ),
    ),
    "natural_removal": ModelProfile(
        model_name="natural_removal",
        title="自然无痕",
        description="多数场景自然融合",
        icon="🪄",
        color="#38bdf8",
        badge="日常首选",
        suitable=("文字水印", "Logo", "常见纹理/人像背景"),
        unsuitable=("极复杂叠加水印", "大面积遮挡"),
        watermark_types=("文字", "Logo", "半透明"),
        speed="快【CPU 30秒左右·GPU 几秒】",
        quality="较高",
        vram="自适应·中",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=25,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "image_edit/natural_removal"),
            ),
        ),
    ),
    "object_removal": ModelProfile(
        model_name="object_removal",
        title="通用快消",
        description="水印/物体通用快清",
        icon="🧽",
        color="#e3fb93",
        suitable=("文字水印", "Logo/图标", "独立物体遮挡"),
        unsuitable=("极复杂叠加水印", "大面积高细节纹理"),
        watermark_types=("文字", "Logo", "半透明"),
        speed="快【CPU 30秒左右·GPU 几秒】",
        quality="较高",
        vram="自适应·中",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=30,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "image_edit/object_remove"),
            ),
        ),
    ),
    "coordfill": ModelProfile(
        model_name="coordfill",
        title="快速填充",
        description="纯色/简单背景适用",
        icon="🪣",
        color="#fbc2eb",
        suitable=("纯色/简单背景", "小面积水印"),
        unsuitable=("复杂纹理背景", "大面积/密集文字"),
        watermark_types=("文字", "Logo"),
        speed="极快【CPU 几秒·GPU 几百毫秒】",
        quality="基础",
        vram="自适应·低",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=40,
                primary=False,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "patchwiper": ModelProfile(
        model_name="patchwiper",
        title="纹理补缺",
        description="小面积纹理，不适合字幕",
        icon="✏️",
        color="#4facfe",
        suitable=("小面积图案/重复纹理",),
        unsuitable=("文字/字幕", "复杂或大面积水印"),
        watermark_types=("文字", "Logo"),
        speed="极快【CPU 几秒·GPU 1秒左右】",
        quality="基础",
        vram="自适应·低",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=50,
                primary=False,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "lama": ModelProfile(
        model_name="lama",
        title="平滑修补",
        description="平滑过渡，简单背景小水印",
        icon="🍃",
        color="#84fab0",
        suitable=("纯色/平滑背景", "小面积水印"),
        unsuitable=("文字/字幕水印", "高细节纹理", "大面积水印"),
        watermark_types=("文字", "Logo"),
        speed="极快【CPU 几秒·GPU 几百毫秒】",
        quality="基础",
        vram="自适应·低",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=60,
                primary=False,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "emdf": ModelProfile(
        model_name="emdf",
        title="稳定修补",
        description="轻量稳定，细节易丢失",
        icon="🧠",
        color="#f093fb",
        suitable=("中等复杂度背景", "小到中等面积水印"),
        unsuitable=("高细节纹理", "文字密集场景", "大面积遮挡"),
        watermark_types=("文字", "Logo"),
        speed="极快【CPU 几秒·GPU 1秒左右】",
        quality="基础",
        vram="自适应·低",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=70,
                primary=False,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "grig": ModelProfile(
        model_name="grig",
        title="结构修补",
        description="结构稳定，处理快",
        icon="⚖️",
        color="#a18cd1",
        suitable=("结构/几何背景", "线性纹理"),
        unsuitable=("高细节纹理", "复杂水印"),
        watermark_types=("文字", "Logo"),
        speed="极快【CPU 几秒·GPU 几百毫秒】",
        quality="基础",
        vram="自适应·低",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=80,
                primary=False,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "image_restoration": ModelProfile(
        model_name="image_restoration",
        title="智能修补",
        description="文档截图，精细修复",
        icon="🧠",
        color="#f093fb",
        suitable=("文档/截图", "免检测端到端修复"),
        unsuitable=("追求极速处理",),
        watermark_types=("文档文字", "复杂水印"),
        speed="慢【CPU 30+分钟·GPU 2-5分钟】",
        quality="高",
        vram="中高显存",
        supports_detection_repair=False,
        supports_end_to_end=True,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="document",
                order=90,
                primary=True,
                show_card=True,
                model_dirs=("image_restoration/general_restoration",),
            ),
            _create_model_placement_instance(
                capability="image_restoration",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("image_restoration/general_restoration",),
                presentation={"title": "智能修复", "description": "多种退化场景，速度较慢", "icon": "🧠", "color": "#f093fb"},
            ),
        ),
    ),
    # ================= 水印移除：视频模型 =================
    "stable_video_remove": ModelProfile(
        model_name="stable_video_remove",
        title="稳固擦除",
        description="兼顾擦除速度与质量",
        icon="🧼",
        color="#edf108",
        badge="速度快、效果好",
        suitable=("动态/静态视频水印", "平衡速度与质量"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "动态/静态水印"),
        speed="中【GPU 1-2s/帧】",
        quality="高",
        vram="中显存",
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="video",
                tab="video",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "tracker", "video_inpainting/video_object_removal"),
            ),
        ),
    ),
    "video_engine": ModelProfile(
        model_name="video_engine",
        title="关键帧擦除",
        description="智能传播，速度适中",
        icon="🎞️",
        color="#2980b9",
        badge="小于 8G 显存推荐",
        suitable=("静态/半静态水印", "低显存设备"),
        unsuitable=("高速运动场景",),
        watermark_types=("文字", "Logo", "静态水印"),
        speed="中【GPU 1s/帧左右】",
        quality="标准",
        vram="低显存",
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="video",
                tab="video",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "tracker", "video_engine", "image_edit/object_remove"),
            ),
            _create_model_placement_instance(
                capability="blind_watermark_remove",
                media="video",
                tab="video",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("image_edit/reverse_edit", "image_edit/sr_edit", "video_engine", "blind_watermark_addition", "ocr"),
                presentation={"title": "关键帧去除", "description": "关键帧处理，补帧恢复", "icon": "🧩", "color": "#fbc2eb", "badge": None},
            ),
        ),
    ),
    "ppt": ModelProfile(
        model_name="ppt",
        title="时序擦除",
        description="跨帧追踪，减少闪烁",
        icon="🎬",
        color="#9b59b6",
        suitable=("动态视频水印", "抗闪烁要求"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "动态水印"),
        speed="中【GPU 1s/帧左右】",
        quality="标准",
        vram="低显存",
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="video",
                tab="video",
                order=30,
                primary=True,
                show_card=True,
                model_dirs=("visible_watermark_removal", "object_segmentation", "tracker", "video_inpainting/ppt"),
            ),
        ),
    ),
    # ================= 其他能力 =================
    "image_sr": ModelProfile(
        model_name="image_sr",
        title="图像高清",
        description="高分辨率，速度较慢",
        icon="🍃",
        color="#84fab0",
        suitable=("低分辨率图片", "超分辨率放大"),
        unsuitable=("追求极速处理",),
        speed="慢【CPU 几分钟·GPU 几十秒】",
        quality="高",
        vram="中高显存",
        placements=(
            _create_model_placement_instance(
                capability="image_restoration",
                media="image",
                tab="image",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("image_edit/sr_edit",),
            ),
        ),
    ),
    "pp_ocr": ModelProfile(
        model_name="pp_ocr",
        title="通用识别",
        description="通用场景文字识别",
        icon="✏️",
        color="#4facfe",
        suitable=("通用文字识别", "中英文文档/截图"),
        unsuitable=(),
        speed="快【CPU 1秒左右·GPU 几百毫秒】",
        quality="标准",
        vram="低显存",
        placements=(
            _create_model_placement_instance(
                capability="text_extract",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("ocr",),
            ),
        ),
    ),
    "videoseal": ModelProfile(
        model_name="videoseal",
        title="稳定可靠",
        description="添加后建议提取验证",
        icon="🧩",
        color="#fa709a",
        badge="推荐",
        suitable=("盲水印添加", "稳定可靠优先"),
        unsuitable=(),
        speed="中【CPU 几百毫秒/帧左右】",
        quality="标准",
        vram="低显存",
        placements=(
            _create_model_placement_instance(
                capability="watermark_add",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("blind_watermark_addition",),
            ),
            _create_model_placement_instance(
                capability="watermark_add",
                media="video",
                tab="video",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("blind_watermark_addition",),
            ),
        ),
    ),
    "pixelseal": ModelProfile(
        model_name="pixelseal",
        title="追求质量",
        description="添加后建议提取验证",
        icon="🍃",
        color="#84fab0",
        suitable=("盲水印添加", "质量优先"),
        unsuitable=(),
        speed="中【CPU 几百毫秒/帧左右】",
        quality="高",
        vram="低显存",
        placements=(
            _create_model_placement_instance(
                capability="watermark_add",
                media="image",
                tab="image",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("blind_watermark_addition",),
            ),
            _create_model_placement_instance(
                capability="watermark_add",
                media="video",
                tab="video",
                order=20,
                primary=True,
                show_card=True,
                model_dirs=("blind_watermark_addition",),
            ),
        ),
    ),
    "reverse_edit": ModelProfile(
        model_name="reverse_edit",
        title="智能消除",
        description="智能去除暗印",
        icon="🧩",
        color="#8b5cf6",
        suitable=("盲水印/暗印去除",),
        unsuitable=(),
        speed="慢【CPU 几分钟-几十分钟·GPU 几十秒】",
        quality="中等",
        vram="中低显存",
        placements=(
            _create_model_placement_instance(
                capability="blind_watermark_remove",
                media="image",
                tab="image",
                order=10,
                primary=True,
                show_card=True,
                model_dirs=("image_edit/reverse_edit", "image_edit/sr_edit", "blind_watermark_addition", "ocr"),
            ),
        ),
    ),
}


def get_model_profile(model_name: str | None) -> ModelProfile | None:
    if not model_name:
        return None
    return MODEL_PROFILES.get(model_name)


def iter_placements(
    capability_key: str,
    media: str | None = None,
    tab: str | None = None,
    primary: bool | None = None,
    include_hidden: bool = False,
) -> list[tuple[ModelProfile, ModelPlacement]]:
    result: list[tuple[ModelProfile, ModelPlacement]] = []
    for profile in MODEL_PROFILES.values():
        for placement in profile.placements:
            if placement.capability != capability_key:
                continue
            if media is not None and placement.media != media:
                continue
            if tab is not None and placement.section != tab:
                continue
            if not include_hidden and not placement.show_card:
                continue
            if primary is not None and placement.primary != primary:
                continue
            result.append((profile, placement))
    result.sort(key=lambda item: item[1].order)
    return result


def profiles_for(
    capability_key: str,
    media: str | None = None,
    tab: str | None = None,
    primary: bool | None = None,
    include_hidden: bool = False,
) -> list[ModelProfile]:
    seen: set[str] = set()
    profiles: list[ModelProfile] = []
    for profile, _ in iter_placements(capability_key, media=media, tab=tab, primary=primary, include_hidden=include_hidden):
        if profile.model_name in seen:
            continue
        seen.add(profile.model_name)
        profiles.append(profile)
    return profiles


def model_presentation(capability_key: str | None, model_name: str, media: str | None = None, tab: str | None = None) -> dict:
    profile = MODEL_PROFILES.get(model_name)
    if profile is None:
        return {}
    return profile.presentation_for(capability_key, media, tab)


def model_display_name(capability_key: str | None, model_name: str, media: str | None = None, tab: str | None = None) -> str:
    return model_presentation(capability_key, model_name, media=media, tab=tab).get("title", model_name)


def profile_tooltip(model_name: str, capability_key: str | None = None, media: str | None = None, tab: str | None = None) -> str:
    profile = MODEL_PROFILES.get(model_name)
    if profile is None:
        return ""
    return profile.tooltip(capability_key, media=media, tab=tab)
