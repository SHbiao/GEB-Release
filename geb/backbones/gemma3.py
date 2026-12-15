"""Gemma-3-4B-IT frozen backbone engine (native Gemma-3 chat template, BF16 greedy decoding)."""

import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration

from geb.backbones.base import VLMBackbone

DEFAULT_MODEL_ID = "google/gemma-3-4b-it"
MAX_IMAGE_EDGE = 896


class Gemma3Backbone(VLMBackbone):
    """Frozen Gemma-3-4B-IT engine with batched multimodal and text inference."""

    name = "gemma_3_4b"
    extra_gen_config = {"max_image_edge": MAX_IMAGE_EDGE}

    def __init__(self, model_path: str = DEFAULT_MODEL_ID, device_map: str = "cuda:0"):
        self.model_id = model_path
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.processor.tokenizer.padding_side = "left"
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=device_map,
        ).eval()
        self.load_s = round(time.time() - t0, 2)

    def _eos_set(self) -> set:
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            return {eos_ids}
        return set(eos_ids or [self.processor.tokenizer.eos_token_id])

    @torch.inference_mode()
    def _generate_mm_chunk(self, items: List[Tuple[str, str]], max_new_tokens: int = 256) -> List[Dict]:
        texts, imgs = [], []
        for image_path, prompt_text in items:
            if not image_path or not Path(image_path).exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            with Image.open(image_path) as im:
                im_rgb = im.convert("RGB")
                if max(im_rgb.size) > MAX_IMAGE_EDGE:
                    im_rgb.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.BICUBIC)
                imgs.append([im_rgb.copy()])
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        inputs = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(self.model.device)
        pad_len = int(inputs["input_ids"].shape[-1])
        attn = inputs["attention_mask"]
        real_in_tokens = [int(attn[i].sum().item()) for i in range(len(items))]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_dt = (time.perf_counter() - t0) / len(items)

        eos_set = self._eos_set()
        results = []
        for i in range(len(items)):
            trimmed = gen_ids[i, pad_len:]
            toks = trimmed.tolist()
            eff_len = len(toks)
            for idx_t, tok in enumerate(toks):
                if tok in eos_set:
                    eff_len = idx_t + 1
                    break
            raw_out = self.processor.tokenizer.decode(trimmed[:eff_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append({
                "raw_output": raw_out,
                "input_tokens": real_in_tokens[i],
                "output_tokens": eff_len,
                "latency_s": round(per_dt, 4),
            })
        del inputs, gen_ids
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 10.5 * (1024 ** 3):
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
        inputs = self.processor(text=texts, padding=True, return_tensors="pt").to(self.model.device)
        pad_len = int(inputs["input_ids"].shape[-1])
        attn = inputs["attention_mask"]
        real_in_tokens = [int(attn[i].sum().item()) for i in range(len(prompts))]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_dt = (time.perf_counter() - t0) / len(prompts)

        eos_set = self._eos_set()
        results = []
        for i in range(len(prompts)):
            trimmed = gen_ids[i, pad_len:]
            toks = trimmed.tolist()
            eff_len = len(toks)
            for idx_t, tok in enumerate(toks):
                if tok in eos_set:
                    eff_len = idx_t + 1
                    break
            raw_out = self.processor.tokenizer.decode(trimmed[:eff_len], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            results.append({
                "raw_output": raw_out,
                "input_tokens": real_in_tokens[i],
                "output_tokens": eff_len,
                "latency_s": round(per_dt, 4),
            })
        del inputs, gen_ids
        if torch.cuda.is_available() and torch.cuda.memory_reserved() > 10.5 * (1024 ** 3):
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
