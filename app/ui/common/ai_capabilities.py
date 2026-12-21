MEDIA_IMAGE = "image"
MEDIA_VIDEO = "video"
MEDIA_TYPES = (MEDIA_IMAGE, MEDIA_VIDEO)
MEDIA_LABELS = {
    MEDIA_IMAGE: "图片模型",
    MEDIA_VIDEO: "视频模型",
}


MODEL_DIR_SIZES = {
    "cpu": {
        "blind_watermark_addition": 1027,
        "visible_watermark_removal": 2464,
        "object_segmentation": 1228,
        "ocr": 207,
        "tracker": 119,
        "video_inpainting/ppt": 250,
        "video_inpainting/video_object_removal": 2898,
        "image_edit/general_edit": 5756,
        "image_edit/reverse_edit": 2198,
        "image_edit/sr_edit": 3339,
        "image_restoration/general_restoration": 6802,
        "image_edit/object_remove": 3625,
        "image_edit/precision_edit": 24576,
    },
    "gpu": {
        "blind_watermark_addition": 1027,
        "visible_watermark_removal": 2369,
        "object_segmentation": 1802,
        "ocr": 207,
        "tracker": 119,
        "video_inpainting/ppt": 175,
        "video_inpainting/video_object_removal": 2898,
        "image_edit/general_edit": 5756,
        "image_edit/reverse_edit": 2198,
        "image_edit/sr_edit": 2528,
        "image_restoration/general_restoration": 6640,
        "image_edit/object_remove": 3625,
        "image_edit/precision_edit": 24576,
    },
}

MODEL_FILE_REQUIREMENTS = {
    "image_edit/general_edit": ["transformer/model_new.encmodel"],
}
MODEL_FILE_SHA256_REQUIREMENTS = {
    "gpu": {
        "object_segmentation": {"vision_encoder.encmodel": "8713f71488a376725d80cf7a075abbe3866668aadb71d24b14f7002c1901ed88"},
    },
}


AI_CAPABILITIES = (
    {
        "key": "watermark_add",
        "title": "水印添加",
        "description": "为图片、视频添加可见水印与不可见盲水印，并支持盲水印提取",
        "cfg_attr": "localWatermarkAddEnabled",
        "media": {
            MEDIA_IMAGE: {
                "videoseal": ["blind_watermark_addition"],
                "pixelseal": ["blind_watermark_addition"],
            },
            MEDIA_VIDEO: {
                "videoseal": ["blind_watermark_addition"],
                "pixelseal": ["blind_watermark_addition"],
            },
        },
    },
    {
        "key": "watermark_remove",
        "title": "水印移除",
        "description": "智能检测并去除图片、视频中的可见水印、台标与字幕",
        "cfg_attr": "localWatermarkRemoveEnabled",
        "media": {
            MEDIA_IMAGE: {
                "precision_edit": [
                    "visible_watermark_removal", "object_segmentation", "image_edit/precision_edit",
                ],
                "general_edit": [
                    "visible_watermark_removal", "object_segmentation", "image_edit/general_edit",
                ],
                "object_removal": [
                    "visible_watermark_removal", "object_segmentation", "image_edit/object_remove",
                ],
                "image_restoration": [
                    "visible_watermark_removal", "object_segmentation", "image_restoration/general_restoration",
                ],
            },
            MEDIA_VIDEO: {
                "stable_video_remove": [
                    "visible_watermark_removal", "object_segmentation", "tracker", "video_inpainting/video_object_removal",
                ],
                "video_engine": [
                    "visible_watermark_removal", "object_segmentation", "tracker", "video_engine", "image_edit/object_remove",
                ],
                "ppt": [
                    "visible_watermark_removal", "object_segmentation", "tracker", "video_inpainting/ppt",
                ],
            },
        },
    },
    {
        "key": "text_extract",
        "title": "文字提取",
        "description": "识别并提取图片中的文字、视频中的字幕内容",
        "cfg_attr": "localTextExtractEnabled",
        "media": {
            MEDIA_IMAGE: {"pp_ocr": ["ocr"]},
            MEDIA_VIDEO: {},
        },
    },
    {
        "key": "blind_watermark_remove",
        "title": "暗印去除",
        "description": "去除图片、视频中不可见的暗水印（盲水印）痕迹",
        "cfg_attr": "localBlindWatermarkRemoveEnabled",
        "media": {
            MEDIA_IMAGE: {
                "reverse_edit": ["image_edit/reverse_edit", "image_edit/sr_edit", "blind_watermark_addition", "ocr"],
            },
            MEDIA_VIDEO: {
                "video_engine": [
                    "image_edit/reverse_edit", "image_edit/sr_edit", "video_engine", "blind_watermark_addition", "ocr",
                ],
            },
        },
    },
    {
        "key": "image_edit",
        "title": "图像编辑",
        "description": "提示词驱动的智能图像编辑、局部重绘与内容替换",
        "cfg_attr": "localImageEditEnabled",
        "media": {
            MEDIA_IMAGE: {
                "precision_edit": ["image_edit/precision_edit"],
                "general_edit": ["image_edit/general_edit"],
            },
            MEDIA_VIDEO: {},
        },
    },
    {
        "key": "image_restoration",
        "title": "图像修复",
        "description": "画质修复、超分辨率、去雾去噪去模糊等画面增强",
        "cfg_attr": "localImageRestorationEnabled",
        "media": {
            MEDIA_IMAGE: {
                "image_restoration": ["image_restoration/general_restoration"],
                "image_sr": ["image_edit/sr_edit"],
            },
            MEDIA_VIDEO: {},
        },
    },
)


MODEL_PRESENTATION = {
    "videoseal": {"title": "稳定可靠", "description": "添加后建议提取验证", "icon": "🧩", "color": "#fa709a"},
    "pixelseal": {"title": "追求质量", "description": "添加后建议提取验证", "icon": "🍃", "color": "#84fab0"},
    "precision_edit": {"title": "精准修复", "description": "高质量，精细修复", "icon": "🎯", "color": "#f97316"},
    "general_edit": {"title": "智能重绘", "description": "通用修复，复杂场景适用", "icon": "✨", "color": "#667eea"},
    "object_removal": {"title": "智能消除", "description": "精准消除，速度快", "icon": "🧽", "color": "#e3fb93"},
    "image_restoration": {"title": "智能修补", "description": "文档截图，精细修复", "icon": "🧠", "color": "#f093fb"},
    "stable_video_remove": {"title": "稳固擦除", "description": "兼顾擦除速度与质量", "icon": "🧼", "color": "#edf108"},
    "video_engine": {"title": "关键帧擦除", "description": "智能传播，速度适中", "icon": "🎞️", "color": "#2980b9"},
    "ppt": {"title": "时序擦除", "description": "跨帧追踪，减少闪烁", "icon": "🎬", "color": "#9b59b6"},
    "pp_ocr": {"title": "通用识别", "description": "通用场景文字识别", "icon": "✏️", "color": "#4facfe"},
    "reverse_edit": {"title": "智能消除", "description": "智能去除暗印", "icon": "🧩", "color": "#8b5cf6"},
    "image_sr": {"title": "图像高清", "description": "高分辨率，速度较慢", "icon": "🍃", "color": "#84fab0"},
}

MODEL_PRESENTATION_OVERRIDES = {
    "image_edit": {
        "general_edit": {"title": "通用编辑", "description": "智能理解，一般创作", "icon": "✨", "color": "#667eea"},
        "precision_edit": {"title": "精细编辑", "description": "精准修改，细节出色", "icon": "🧠", "color": "#f093fb"},
    },
    "image_restoration": {
        "image_restoration": {"title": "智能修复", "description": "多种退化场景，速度较慢", "icon": "🧠", "color": "#f093fb"},
    },
    "blind_watermark_remove": {
        "video_engine": {"title": "关键帧去除", "description": "关键帧处理，补帧恢复", "icon": "🧩", "color": "#fbc2eb"},
    },
}


def capability_keys() -> list:
    return [item["key"] for item in AI_CAPABILITIES]


def get_capability(key: str) -> dict:
    for item in AI_CAPABILITIES:
        if item["key"] == key:
            return item
    return {}


def media_dirs(key: str, media_type: str) -> dict:
    models = get_capability(key).get("media", {}).get(media_type, {})
    return {name: list(dirs) for name, dirs in models.items()}


def model_presentation(capability_key: str, model_name: str) -> dict:
    presentation = MODEL_PRESENTATION.get(model_name, {})
    overrides = MODEL_PRESENTATION_OVERRIDES.get(capability_key, {}).get(model_name, {})
    return {**presentation, **overrides}


def capability_dirs(key: str, media_types=None, model_names_by_media=None) -> list:
    if media_types is None:
        media_types = MEDIA_TYPES
    dirs = []
    for media_type in MEDIA_TYPES:
        if media_type not in media_types:
            continue
        models = media_dirs(key, media_type)
        model_names = None if model_names_by_media is None else model_names_by_media.get(media_type, [])
        for model_name, model_dirs in models.items():
            if model_names is not None and model_name not in model_names:
                continue
            for model_dir in model_dirs:
                if model_dir not in dirs:
                    dirs.append(model_dir)
    return dirs


def default_media_types() -> dict:
    return {media_type: True for media_type in MEDIA_TYPES}


def format_size(total_mb: float, has_unknown: bool = False) -> str:
    if total_mb <= 0:
        return "待定" if has_unknown else "-- MB"
    text = f"{total_mb / 1024:.2f} GB" if total_mb >= 1024 else f"{int(round(total_mb))} MB"
    return f"{text}+" if has_unknown else text


def estimate_size(dirs, variant: str) -> str:
    sizes = MODEL_DIR_SIZES.get(variant, {})
    total = 0.0
    has_unknown = False
    for item in dirs:
        size = sizes.get(item)
        if size is None:
            has_unknown = True
            continue
        total += size
    return format_size(total, has_unknown)
