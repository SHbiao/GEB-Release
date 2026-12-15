"""Backbone registry for frozen open-weight 4B VLMs."""

from typing import Optional

from geb.backbones.base import VLMBackbone

BACKBONE_CHOICES = ("qwen3-vl-4b", "internvl3.5-4b", "gemma-3-4b")

DEFAULT_MODEL_IDS = {
    "qwen3-vl-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "internvl3.5-4b": "OpenGVLab/InternVL3_5-4B",
    "gemma-3-4b": "google/gemma-3-4b-it",
}


def load_backbone(backbone_name: str, model_path: Optional[str] = None) -> VLMBackbone:
    """Instantiate one of the three supported frozen VLM backbones."""
    key = backbone_name.strip().lower()
    target = model_path or DEFAULT_MODEL_IDS.get(key)
    if key == "qwen3-vl-4b":
        from geb.backbones.qwen3_vl import Qwen3VLBackbone
        return Qwen3VLBackbone(model_path=target)
    if key == "internvl3.5-4b":
        from geb.backbones.internvl35 import InternVL35Backbone
        return InternVL35Backbone(model_path=target)
    if key == "gemma-3-4b":
        from geb.backbones.gemma3 import Gemma3Backbone
        return Gemma3Backbone(model_path=target)
    raise ValueError(f"Unsupported backbone '{backbone_name}'. Choose from {BACKBONE_CHOICES}")


__all__ = ["BACKBONE_CHOICES", "DEFAULT_MODEL_IDS", "VLMBackbone", "load_backbone"]
