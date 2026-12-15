"""Qwen3-VL-4B-Instruct frozen backbone engine (BF16 greedy decoding)."""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from geb.backbones.base import VLMBackbone

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 768 * 28 * 28


def _patch_qwen3_conv3d_to_linear(model) -> None:
    """Equivalent linear projection for non-overlapping patch_embed Conv3d (improves cu128 stability)."""
    pe = model.visual.patch_embed
    proj = pe.proj
    if proj.kernel_size == proj.stride and proj.padding == (0, 0, 0) and proj.groups == 1:
        def _fast_forward(hidden_states: torch.Tensor) -> torch.Tensor:
            w = proj.weight.view(proj.out_channels, -1)
            x = hidden_states.to(dtype=w.dtype)
            return F.linear(x, w, proj.bias)

        pe.forward = _fast_forward


class Qwen3VLBackbone(VLMBackbone):
    """Frozen Qwen3-VL-4B-Instruct engine with batched multimodal and text inference."""

    name = "qwen3_vl_4b"
    extra_gen_config = {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}

    def __init__(self, model_path: str = DEFAULT_MODEL_ID, device_map: str = "cuda:0"):
        self.model_id = model_path
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device_map,
        )
        _patch_qwen3_conv3d_to_linear(self.model)
        self.model.eval()
        self.load_s = round(time.time() - t0, 2)

    @torch.inference_mode()
    def _generate_mm_chunk(self, items: List[Tuple[str, str]], max_new_tokens: int = 256) -> List[Dict]:
        texts, all_images = [], []
        for image_path, prompt_text in items:
            if not image_path or not Path(image_path).exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            with Image.open(image_path) as im:
                im_rgb = im.convert("RGB").copy()
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": im_rgb, "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
                    {"type": "text", "text": prompt_text},
                ],
            }]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            img_in, _ = process_vision_info(messages)
            all_images.extend(img_in)

        inputs = self.processor(text=texts, images=all_images, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        pad_len = int(inputs["input_ids"].shape[-1])
        attn = inputs["attention_mask"]
        real_in_tokens = [int(attn[i].sum().item()) for i in range(len(items))]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_item_dt = (time.perf_counter() - t0) / len(items)

        eos_id = self.processor.tokenizer.eos_token_id
        results = []
        for i in range(len(items)):
            trimmed = gen_ids[i, pad_len:]
            toks = trimmed.tolist()
            eff_len = (toks.index(eos_id) + 1) if eos_id in toks else len(toks)
            raw_out = self.processor.tokenizer.decode(trimmed[:eff_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append({
                "raw_output": raw_out,
                "input_tokens": real_in_tokens[i],
                "output_tokens": eff_len,
                "latency_s": round(per_item_dt, 4),
            })
        del inputs, gen_ids
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 10.2 * (1024 ** 3):
            torch.cuda.empty_cache()
        return results

    def generate_mm(self, image_path: str, prompt_text: str, max_new_tokens: int = 256) -> Dict:
        return self._generate_mm_chunk([(image_path, prompt_text)], max_new_tokens=max_new_tokens)[0]

    def generate_mm_batch(self, items: List[Tuple[str, str]], max_new_tokens: int = 256) -> List[Dict]:
        if not items:
            return []
        if len(items) > 1:
            lens = [len(p) for _, p in items]
            if max(lens) > 2400 or sum(lens) > 5200 or (max_new_tokens >= 384 and max(lens) > 1800):
                out = []
                for it in items:
                    out.extend(self._generate_mm_chunk([it], max_new_tokens=max_new_tokens))
                return out
        return self._generate_mm_chunk(items, max_new_tokens=max_new_tokens)

    @torch.inference_mode()
    def _generate_text_chunk(self, prompts: List[str], max_new_tokens: int = 448) -> List[Dict]:
        texts = [
            self.processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": p}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts
        ]
        inputs = self.processor(text=texts, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        pad_len = int(inputs["input_ids"].shape[-1])
        attn = inputs["attention_mask"]
        real_in_tokens = [int(attn[i].sum().item()) for i in range(len(prompts))]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_item_dt = (time.perf_counter() - t0) / len(prompts)

        eos_id = self.processor.tokenizer.eos_token_id
        results = []
        for i in range(len(prompts)):
            trimmed = gen_ids[i, pad_len:]
            toks = trimmed.tolist()
            eff_len = (toks.index(eos_id) + 1) if eos_id in toks else len(toks)
            raw_out = self.processor.tokenizer.decode(trimmed[:eff_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append({
                "raw_output": raw_out,
                "input_tokens": real_in_tokens[i],
                "output_tokens": eff_len,
                "latency_s": round(per_item_dt, 4),
            })
        del inputs, gen_ids
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 10.2 * (1024 ** 3):
            torch.cuda.empty_cache()
        return results

    def generate_text(self, prompt_text: str, max_new_tokens: int = 448) -> Dict:
        return self._generate_text_chunk([prompt_text], max_new_tokens=max_new_tokens)[0]

    def generate_text_batch(self, prompts: List[str], max_new_tokens: int = 448) -> List[Dict]:
        if not prompts:
            return []
        if len(prompts) > 1:
            lens = [len(p) for p in prompts]
            if max(lens) > 3200 or sum(lens) > 6400 or (max_new_tokens >= 512 and max(lens) > 2400):
                out = []
                for p in prompts:
                    out.extend(self._generate_text_chunk([p], max_new_tokens=max_new_tokens))
                return out
            if len(prompts) > 2 and (max(lens) > 2200 or sum(lens) > 5500):
                out = []
                for i in range(0, len(prompts), 2):
                    out.extend(self._generate_text_chunk(prompts[i : i + 2], max_new_tokens=max_new_tokens))
                return out
        return self._generate_text_chunk(prompts, max_new_tokens=max_new_tokens)
