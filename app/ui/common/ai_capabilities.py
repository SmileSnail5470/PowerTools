from app.ui.common.model_profiles import (
    MODEL_PROFILES,
    iter_placements,
    model_presentation as model_presentation_from_profile,
)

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
        "video_inpainting/ppt": 193,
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
        "video_inpainting/ppt": 109,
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


_CAPABILITY_META = (
    {
        "key": "watermark_add",
        "title": "水印添加",
        "description": "为图片、视频添加可见水印与不可见盲水印，并支持盲水印提取",
        "cfg_attr": "localWatermarkAddEnabled",
    },
    {
        "key": "watermark_remove",
        "title": "水印移除",
        "description": "智能检测并去除图片、视频中的可见水印、台标与字幕",
        "cfg_attr": "localWatermarkRemoveEnabled",
    },
    {
        "key": "text_extract",
        "title": "文字提取",
        "description": "识别并提取图片中的文字、视频中的字幕内容",
        "cfg_attr": "localTextExtractEnabled",
    },
    {
        "key": "blind_watermark_remove",
        "title": "暗印去除",
        "description": "去除图片、视频中不可见的暗水印（盲水印）痕迹",
        "cfg_attr": "localBlindWatermarkRemoveEnabled",
    },
    {
        "key": "image_edit",
        "title": "图像编辑",
        "description": "提示词驱动的智能图像编辑、局部重绘与内容替换",
        "cfg_attr": "localImageEditEnabled",
    },
    {
        "key": "image_restoration",
        "title": "图像修复",
        "description": "画质修复、超分辨率、去雾去噪去模糊等画面增强",
        "cfg_attr": "localImageRestorationEnabled",
    },
)


def _build_capability_media(capability_key: str) -> dict:
    media = {MEDIA_IMAGE: {}, MEDIA_VIDEO: {}}
    for profile, placement in iter_placements(capability_key, include_hidden=True):
        if not placement.model_dirs:
            continue
        bucket = media.setdefault(placement.media, {})
        bucket.setdefault(profile.model_name, list(placement.model_dirs))
    return media


AI_CAPABILITIES = tuple(
    {**item, "media": _build_capability_media(item["key"])}
    for item in _CAPABILITY_META
)


MODEL_PRESENTATION = {name: profile.to_presentation() for name, profile in MODEL_PROFILES.items()}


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
    return model_presentation_from_profile(capability_key, model_name)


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
