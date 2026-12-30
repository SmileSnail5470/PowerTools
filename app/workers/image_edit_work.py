import logging
import os
import numpy as np
from dataclasses import dataclass, field
from PIL import Image
from app.ui.common.config import cfg
from app.workers.work_base import BaseWorker, _resolve_hardware_variant
from app.utils.logger.decorators import log_exception
from app.algorithms.private.image_edit.inference import create_inference


@dataclass
class _ImageEditIOParams:
    output_path: str = ""


@dataclass
class _ImageEditModelParams:
    model_name: str = ""


@dataclass
class _ImageEditTaskParams:
    prompt: str = ""
    reference_paths: list = field(default_factory=list)
    aspect_ratio: str = "1:1"
    task_type: str = "image_edit"
    outpaint_lora: str = ""


def resolve_outpaint_lora(model_dir: str) -> str:
    candidate = os.path.join(model_dir, "outpaint.safetensors")
    if os.path.isfile(candidate):
        return candidate
    return ""


@dataclass
class ImageEditUIParams:
    io: _ImageEditIOParams = field(default_factory=_ImageEditIOParams)
    model: _ImageEditModelParams = field(default_factory=_ImageEditModelParams)
    task: _ImageEditTaskParams = field(default_factory=_ImageEditTaskParams)
    _feature_name_: str | None = None

    def validate(self) -> str:
        if self.task.task_type != "outpaint" and not self.task.prompt.strip():
            return "请输入编辑提示词"
        if not self.model.model_name:
            return "请选择编辑模型"
        if not self.io.output_path:
            return "请设置文件保存位置"
        return ""


class ImageEditWork(BaseWorker):
    _instance = None
    _instance_model_dir = None
    _default_outpaint_promot = "移除图像中的灰色区域，无缝自然延展为完整图像。"

    @classmethod
    def _get_instance(cls, model_dir, model_name):
        if cls._instance is None or cls._instance_model_dir != model_dir:
            cls._instance = create_inference(model_name, model_dir=model_dir)
            cls._instance_model_dir = model_dir
        return cls._instance

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.deps_path = cfg.get(cfg.localAIModelDeps)

    @log_exception(logger=logging.getLogger('ImageEdit'), reraise=True, log_args=True, log_result=True)
    def run_algorithm(self, progress_cb, cancel_requested, *args, **kwargs):
        p: ImageEditUIParams = args[0].params
        reference_paths = p.task.reference_paths or None
        output_path = p.io.output_path
        prompt = p.task.prompt
        model_name = p.model.model_name

        if cancel_requested and cancel_requested():
            raise InterruptedError("Task was cancelled before start")

        model_dir = os.path.join(self.deps_path, _resolve_hardware_variant(), "image_edit", model_name)
        if p._feature_name_ is not None:
            os.environ["_feature_name_"] = p._feature_name_
        outpaint_lora = None
        if p.task.task_type == "outpaint":
            outpaint_lora = p.task.outpaint_lora or resolve_outpaint_lora(model_dir)
            if not outpaint_lora or not os.path.isfile(outpaint_lora):
                raise FileNotFoundError(f"未找到智能扩图 LoRA 模型文件: {outpaint_lora or model_dir}")
        if progress_cb:
            progress_cb("EditStart", "")
        inference = self._get_instance(model_dir, model_name)
        output_dir = os.path.dirname(output_path)
        os.makedirs(output_dir, exist_ok=True)
        infer_kwargs = {
            "prompt": prompt if outpaint_lora is None else self._default_outpaint_promot + prompt,
            "reference_paths": reference_paths,
            "aspect_ratio": p.task.aspect_ratio,
        }
        if outpaint_lora:
            infer_kwargs["outpaint_lora"] = outpaint_lora
        result = inference.infer(**infer_kwargs)
        result_img = result if isinstance(result, Image.Image) else Image.fromarray(result.astype(np.uint8))
        output_ext = os.path.splitext(output_path)[1].lower()
        if output_ext in (".jpg", ".jpeg"):
            if result_img.mode in ("RGBA", "LA") or "transparency" in result_img.info:
                rgba_img = result_img.convert("RGBA")
                background = Image.new("RGB", rgba_img.size, (255, 255, 255))
                background.paste(rgba_img, mask=rgba_img.getchannel("A"))
                result_img = background
            elif result_img.mode != "RGB":
                result_img = result_img.convert("RGB")
        result_img.save(output_path)
        if progress_cb:
            progress_cb("EditDone", "")
        return output_path
