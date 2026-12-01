from collections.abc import Callable
from dataclasses import dataclass, field
import os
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

@dataclass(slots=True)
class MaskConfig:
    mask_path: str = ""
    refine_type: str = "patchwiper"
    dilate_num: int = 2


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


def get_ppt_onnx_path(ppt_onnx_basedir: str):
    ONNX_PATHS = {
        "raft": os.path.join(ppt_onnx_basedir, "raft", "raft_iter20.encmodel"),
        "recurrent_flow_complete": os.path.join(ppt_onnx_basedir, "recurrent_flow_completion"),
        "ppt": {
            'encoder': os.path.join(ppt_onnx_basedir, "propagation_transformer", "encoder.encmodel"),
            'decoder': os.path.join(ppt_onnx_basedir, "propagation_transformer", "decoder.encmodel"),
            "image_prop_step": os.path.join(ppt_onnx_basedir, "propagation_transformer", "img_prop_step.encmodel"),
            'ss': os.path.join(ppt_onnx_basedir, "propagation_transformer", "soft_split.encmodel"),
            'sc': os.path.join(ppt_onnx_basedir, "propagation_transformer", "soft_comp.encmodel"),
            'bp_backward_step': os.path.join(ppt_onnx_basedir, "propagation_transformer", "backward_step.encmodel"),
            'bp_forward_step': os.path.join(ppt_onnx_basedir, "propagation_transformer", "forward_step.encmodel"),
            'bp_backward_first': os.path.join(ppt_onnx_basedir, "propagation_transformer", "backward_first.encmodel"),
            'bp_forward_first': os.path.join(ppt_onnx_basedir, "propagation_transformer", "forward_first.encmodel"),
            'bp_fusion': os.path.join(ppt_onnx_basedir, "propagation_transformer", "fusion.encmodel"),
            'transformer': {
                'core': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"attention_{i}_core.encmodel") for i in range(8)],
                'attn': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"attention_{i}_comp.encmodel") for i in range(8)],
                'proj': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"output_{i}_proj.encmodel") for i in range(8)],
                'norm1': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"norm1_{i}_comp.encmodel") for i in range(8)],
                'norm2': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"norm2_{i}_comp.encmodel") for i in range(8)],
                'mlp': [os.path.join(ppt_onnx_basedir, 'propagation_transformer', f"mlp_{i}_comp.encmodel") for i in range(8)],
            }
        }
    }
    return ONNX_PATHS