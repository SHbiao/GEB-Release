"""Abstract interface for frozen vision-language model backbones."""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple


class VLMBackbone(ABC):
    """Unified greedy-decoding interface shared across Qwen3-VL, InternVL3.5, and Gemma-3."""

    name: str
    model_id: str
    extra_gen_config: Dict = {}

    @abstractmethod
    def generate_mm(self, image_path: str, prompt_text: str, max_new_tokens: int = 256) -> Dict:
        """Run multimodal inference over a single (image_path, prompt_text) pair."""

    @abstractmethod
    def generate_text(self, prompt_text: str, max_new_tokens: int = 448) -> Dict:
        """Run text-only inference over a single prompt."""

    def generate_mm_batch(self, items: List[Tuple[str, str]], max_new_tokens: int = 256) -> List[Dict]:
        """Run multimodal inference over a batch of (image_path, prompt_text) pairs."""
        return [self.generate_mm(img, txt, max_new_tokens=max_new_tokens) for img, txt in items]

    def generate_text_batch(self, prompts: List[str], max_new_tokens: int = 448) -> List[Dict]:
        """Run text-only inference over a batch of prompts."""
        return [self.generate_text(p, max_new_tokens=max_new_tokens) for p in prompts]
