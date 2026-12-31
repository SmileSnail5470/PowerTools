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
        presentation = self.presentation_for(capability_key, media, tab)
        lines = [presentation.get("description", self.description)]
        if self.suitable:
            lines.append("适合：" + "、".join(self.suitable))
        if self.unsuitable:
            lines.append("不适合：" + "、".join(self.unsuitable))
        meta = []
        if self.speed:
            meta.append(f"速度：{self.speed}")
        if self.quality:
            meta.append(f"效果：{self.quality}")
        if self.vram:
            meta.append(f"显存：{self.vram}")
        if meta:
            lines.append(" | ".join(meta))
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


MODEL_PROFILES: dict[str, ModelProfile] = {
    # ================= 水印移除：图片模型 =================
    "precision_edit": ModelProfile(
        model_name="precision_edit",
        title="精准修复",
        description="高质量，精细修复",
        icon="🎯",
        color="#f97316",
        badge="效果推荐",
        suitable=("复杂水印", "高质量要求"),
        unsuitable=("追求极速处理",),
        watermark_types=("文字", "Logo", "复杂水印"),
        speed="慢",
        quality="很高",
        vram="",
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
        description="通用修复，复杂场景适用",
        icon="✨",
        color="#667eea",
        badge="效果推荐",
        suitable=("复杂水印", "通用修复"),
        unsuitable=("追求极速处理",),
        watermark_types=("文字", "Logo", "复杂水印"),
        speed="慢",
        quality="高",
        vram="",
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
    "object_removal": ModelProfile(
        model_name="object_removal",
        title="智能消除",
        description="精准消除，速度快",
        icon="🧽",
        color="#e3fb93",
        badge="小于 8G 显存推荐",
        suitable=("文字水印", "Logo", "人像/毛发背景", "低显存设备"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "半透明"),
        speed="快",
        quality="高",
        vram="",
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
        description="简单背景，极速处理",
        icon="🪣",
        color="#fbc2eb",
        suitable=("纯色/简单背景", "小面积水印"),
        unsuitable=("复杂纹理背景", "大面积水印"),
        watermark_types=("文字", "Logo"),
        speed="极快",
        quality="标准",
        vram="低显存",
        supports_detection_repair=True,
        supports_end_to_end=False,
        placements=(
            _create_model_placement_instance(
                capability="watermark_remove",
                media="image",
                tab="image",
                order=40,
                primary=True,
                show_card=True,
                model_dirs=(),
            ),
        ),
    ),
    "patchwiper": ModelProfile(
        model_name="patchwiper",
        title="细节增强",
        description="细节重建，不适合字幕",
        icon="✏️",
        color="#4facfe",
        suitable=("纹理细节重建", "Logo/图案水印"),
        unsuitable=("文字/字幕水印", "大面积水印"),
        watermark_types=("Logo", "纹理"),
        speed="快",
        quality="标准",
        vram="低显存",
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
        title="自然保守",
        description="自然衔接，保留不足",
        icon="🍃",
        color="#84fab0",
        suitable=("自然背景", "小面积水印"),
        unsuitable=("文字/字幕水印", "大面积水印"),
        watermark_types=("文字", "Logo"),
        speed="快",
        quality="标准",
        vram="低显存",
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
        title="自适应修补",
        description="稳定修补，细节易失",
        icon="🧠",
        color="#f093fb",
        suitable=("中等复杂度背景", "稳定修补"),
        unsuitable=("高细节纹理", "文字密集场景"),
        watermark_types=("文字", "Logo"),
        speed="中",
        quality="标准",
        vram="低显存",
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
        title="平衡修复",
        description="结构稳定，处理快",
        icon="⚖️",
        color="#a18cd1",
        suitable=("结构/几何背景", "均衡速度与效果"),
        unsuitable=("高细节纹理",),
        watermark_types=("文字", "Logo"),
        speed="快",
        quality="标准",
        vram="低显存",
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
        speed="慢",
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
        suitable=("动态视频水印", "平衡速度与质量"),
        unsuitable=(),
        watermark_types=("文字", "Logo", "动态水印"),
        speed="中",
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
        speed="中",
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
        speed="中",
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
        speed="慢",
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
        speed="快",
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
        suitable=("盲水印添加", "稳定可靠优先"),
        unsuitable=(),
        speed="中",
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
        speed="中",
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
        speed="慢",
        quality="高",
        vram="中高显存",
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
