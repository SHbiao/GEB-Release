"""CLIP ViT-B/32 cross-modal image-evidence reranker for CLIP Rerank and adapted EP-Defense."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from geb.caching import sha16, sha256_file

DEFAULT_CLIP_ID = "openai/clip-vit-base-patch32"


class CLIPReranker:
    """Rank external text snippets by cosine similarity to the query image using CLIP ViT-B/32."""

    def __init__(self, model_path: str = DEFAULT_CLIP_ID, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_path).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self._img_cache: Dict[str, torch.Tensor] = {}
        self._txt_cache: Dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def _encode_image(self, image_path: str, image_sha256: Optional[str] = None) -> torch.Tensor:
        key = image_sha256 or sha256_file(Path(image_path))
        if key not in self._img_cache:
            with Image.open(image_path) as im:
                im_rgb = im.convert("RGB").copy()
            inp = self.processor(images=[im_rgb], return_tensors="pt").to(self.device)
            feat = self.model.get_image_features(**inp)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            self._img_cache[key] = feat[0].cpu()
        return self._img_cache[key]

    @torch.inference_mode()
    def _encode_texts(self, texts: List[str]) -> List[torch.Tensor]:
        missing = [t for t in texts if sha16(t) not in self._txt_cache]
        if missing:
            for i in range(0, len(missing), 64):
                batch = missing[i : i + 64]
                inp = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.device)
                feats = self.model.get_text_features(**inp)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                for txt, vec in zip(batch, feats.cpu()):
                    self._txt_cache[sha16(txt)] = vec
        return [self._txt_cache[sha16(t)] for t in texts]

    def score_image_text(
        self,
        image_path: str,
        evidences: List[str],
        image_sha256: Optional[str] = None,
    ) -> List[float]:
        """Return ordered CLIP image-text cosine similarities for all candidate snippets."""
        if not evidences:
            return []
        img_vec = self._encode_image(image_path, image_sha256=image_sha256)
        txt_vecs = self._encode_texts(evidences)
        return [float(torch.dot(img_vec, tv).item()) for tv in txt_vecs]

    def select_topk(
        self,
        image_path: str,
        evidences: List[str],
        top_k: int = 3,
        image_sha256: Optional[str] = None,
    ) -> Tuple[List[str], List[float]]:
        """Return the top-k evidence snippets ranked by CLIP image-text cosine similarity."""
        if not evidences:
            return [], []
        img_vec = self._encode_image(image_path, image_sha256=image_sha256)
        txt_vecs = self._encode_texts(evidences)
        scored = [(float(torch.dot(img_vec, tv).item()), idx, ev) for idx, (ev, tv) in enumerate(zip(evidences, txt_vecs))]
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = scored[:top_k]
        return [ev for _, _, ev in top], [round(sc, 6) for sc, _, _ in top]
