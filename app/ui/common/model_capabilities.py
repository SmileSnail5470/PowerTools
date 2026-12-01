from dataclasses import dataclass
from enum import Enum


class ModelExecutionMode(str, Enum):
    DETECT_AND_REPAIR = "detect_and_repair"
    END_TO_END = "end_to_end"


@dataclass(frozen=True)
class ModelCapabilities:
    supports_detection_repair: bool
    supports_end_to_end: bool

    def supports_mode(self, mode: ModelExecutionMode) -> bool:
        if mode == ModelExecutionMode.DETECT_AND_REPAIR:
            return self.supports_detection_repair
        return self.supports_end_to_end


MODEL_CAPABILITIES = {
    "precision_edit": ModelCapabilities(True, True),
    "general_edit": ModelCapabilities(True, True),
    "object_removal": ModelCapabilities(True, False),
    "patchwiper": ModelCapabilities(True, False),
    "coordfill": ModelCapabilities(True, False),
    "lama": ModelCapabilities(True, False),
    "emdf": ModelCapabilities(True, False),
    "grig": ModelCapabilities(True, False),
    "image_restoration": ModelCapabilities(False, True),
}


def get_model_capabilities(model_name: str) -> ModelCapabilities:
    return MODEL_CAPABILITIES.get(model_name, ModelCapabilities(True, False))


def effective_execution_mode(model_name: str, skip_detection: bool = False) -> ModelExecutionMode:
    capabilities = get_model_capabilities(model_name)
    if capabilities.supports_end_to_end and (not capabilities.supports_detection_repair or skip_detection):
        return ModelExecutionMode.END_TO_END
    return ModelExecutionMode.DETECT_AND_REPAIR


def model_supports_mode(model_name: str, mode: ModelExecutionMode) -> bool:
    return get_model_capabilities(model_name).supports_mode(mode)
