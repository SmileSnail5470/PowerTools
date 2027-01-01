from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class InpaintModelPaths:
    pt_inpaint_onnx_path: str
    cf_onnx_path: str
    lama_onnx_path: str
    emdf_onnx_path: str
    grig_onnx_path: str
    general_edit_onnx_dir: str
    object_remove_onnx_dir: str = "",
    natural_removal_onnx_dir: str = "",
    precision_edit_onnx_dir: str = "",


@dataclass(frozen=True, slots=True)
class SegmentModelPaths:
    sr_segment_onnx_path: str
    pt_segment_onnx_path: str
    text_detection_onnx_path: str
    segment_onnx_dir: str


@dataclass(frozen=True, slots=True)
class VideoExtraModelPaths:
    ppt_onnx_basedir: str
    tacker_onnx_dir: str
    object_segmentation_model_dir: str = ""
    video_object_removal_model_dir: str = ""


@dataclass(frozen=True, slots=True)
class RestorationModelPaths:
    image_restoration_onnx_dir: str
    general_edit_onnx_dir: str = "",
    precision_edit_onnx_dir: str = "",

@dataclass(frozen=True, slots=True)
class VideoEngineModelPaths:
    video_engine_model_dir: str


@dataclass(slots=True)
class DetectionConfig:
    watermark_ai_detect_method: Literal[
        "semantic_detect",
        "space_detect",
        "text_watermark", 
        "general_watermark"
    ] = "semantic_detect"
    watermark_ai_detect_prompt: str = "watermark"
    watermark_ai_detect_pos_boxes: list = field(default_factory=list)
    watermark_ai_detect_neg_boxes: list = field(default_factory=list)
    watermark_ai_detect_confidence: float = 0.3
    watermark_ai_text_detection_result_mode: Literal["segment", "detection"] = "segment"
    enable_high_res_title_detect: bool = False

    # OCR 检测超参
    ocr_limit_side_len: int = 960
    ocr_limit_type: str = "max"
    ocr_det_thresh: float = 0.3
    ocr_det_box_thresh: float = 0.6
    ocr_unclip_ratio: float = 1.5
    ocr_score_mode: str = "fast"
    ocr_det_box_type: str = "quad"

    def to_segment_kwargs(self) -> dict[str, Any]:
        return {
            "limit_side_len": self.ocr_limit_side_len,
            "limit_type": self.ocr_limit_type,
            "det_thresh": self.ocr_det_thresh,
            "det_box_thresh": self.ocr_det_box_thresh,
            "unclip_ratio": self.ocr_unclip_ratio,
            "score_mode": self.ocr_score_mode,
            "det_box_type": self.ocr_det_box_type,
        }

DEFAULT_MASK_DILATE = 2
MASK_DILATE_DEFAULTS: dict[str, int] = {
    "lama": 4,
    "emdf": 4,
    "grig": 6,
    "coordfill": 8,
    "patchwiper": 4,
    "object_removal": 2,
    "natural_removal": 2,
    "general_edit": 2,
    "video_engine": 2,
    "ppt": 2,
}


def get_default_mask_dilate(model_name: str | None) -> int:
    return MASK_DILATE_DEFAULTS.get(model_name or "", DEFAULT_MASK_DILATE)


@dataclass(slots=True)
class MaskConfig:
    mask_path: str = ""
    refine_type: str = "patchwiper"
    dilate_num: int = DEFAULT_MASK_DILATE


@dataclass(slots=True)
class VideoMaskConfig(MaskConfig):
    refine_type: str = "coordfill"
    use_cache_mask: bool = False
    video_watermark_ai_detect_strategy: str = "tracking"
    video_watermark_ai_detect_frame_range: list = field(default_factory=lambda: [1, 2**31 - 1])
    video_watermark_ai_detect_anchor_frame: int = 1
    watermark_tracking_data: dict = field(default_factory=dict)


@dataclass(slots=True)
class VideoModelConfig:
    infer_step: int | None = None
    low_memory: bool = True
    paste_back: bool = True


@dataclass(slots=True)
class RestorationConfig:
    refine_type: str = "image_restoration"
    restoration_prompt: str = ""
    skip_detection_prompt: str | None = None
    restoration_watermark_type: str = "general"
    video_watermark_ai_detect_frame_range: list = field(default_factory=lambda: [1, 2**31 - 1])

@dataclass(slots=True)
class VideoEngineConfig:
    model_paths: VideoEngineModelPaths
    prompt: str | None = None
    task_type: str | None = None
    keyframe_stride: int = 2
    is_static_watermark: bool = False
    mask_path: str = ""
    auto_detect_mask: bool = False
    temporal_stabilize: bool = True


@dataclass(slots=True)
class RuntimeConfig:
    progress_cb: Callable[[str, str], None] | None = None
    ffmpeg_path: str = ""
    callback_func: Callable[[int, int], None] | None = None
    should_cancel: Callable[[], bool] | None = None

@dataclass(slots=True)
class ImageWatermarkRemoveConfig:
    segment: SegmentModelPaths
    inpaint: InpaintModelPaths
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    enable_high_res_title: bool = False


@dataclass(slots=True)
class VideoWatermarkRemoveConfig:
    segment: SegmentModelPaths
    inpaint: InpaintModelPaths
    video_extra: VideoExtraModelPaths
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    mask: VideoMaskConfig = field(default_factory=VideoMaskConfig)
    model_config: VideoModelConfig = field(default=VideoModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

@dataclass(slots=True)
class VideoEngineRemoveConfig:

    engine: VideoEngineConfig
    segment: SegmentModelPaths
    inpaint: InpaintModelPaths
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    video_extra: VideoExtraModelPaths | None = None
    mask: MaskConfig | VideoMaskConfig | None = None


@dataclass(slots=True)
class RestorationRemoveConfig:
    restoration: RestorationModelPaths
    params: RestorationConfig = field(default_factory=RestorationConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    enable_high_res_title: bool = False