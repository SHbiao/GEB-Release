"""InternVL3.5-4B frozen backbone engine (6-tile dynamic preprocessing, BF16 greedy decoding)."""

import time
from typing import Dict, List

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer

from geb.backbones.base import VLMBackbone

DEFAULT_MODEL_ID = "OpenGVLab/InternVL3_5-4B"
INPUT_SIZE = 448
MAX_NUM_TILES = 6
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transform(input_size: int = INPUT_SIZE):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _find_closest_aspect_ratio(aspect_ratio: float, target_ratios, width: int, height: int, image_size: int):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
            best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = MAX_NUM_TILES,
    image_size: int = INPUT_SIZE,
    use_thumbnail: bool = True,
) -> List[Image.Image]:
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda x: x[0] * x[1],
    )
    target_aspect_ratio = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]
    resized_img = image.resize((target_width, target_height))
    processed = []
    cols = target_width // image_size
    for i in range(blocks):
        box = ((i % cols) * image_size, (i // cols) * image_size, ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size)
        processed.append(resized_img.crop(box))
    if use_thumbnail and len(processed) != 1:
        processed.append(image.resize((image_size, image_size)))
    return processed


class InternVL35Backbone(VLMBackbone):
    """Frozen InternVL3.5-4B engine using official InternVL chat/batch_chat API."""

    name = "internvl3_5_4b"
    extra_gen_config = {"tiles": MAX_NUM_TILES, "input_size": INPUT_SIZE}

    def __init__(self, model_path: str = DEFAULT_MODEL_ID):
        self.model_id = model_path
        t0 = time.time()
        self.model = AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=False,
            trust_remote_code=True,
        ).eval().cuda()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.transform = _build_transform(INPUT_SIZE)
        self.load_s = round(time.time() - t0, 2)

    @torch.inference_mode()
    def generate_mm(self, image_path: str, prompt_text: str, max_new_tokens: int = 512) -> Dict:
        with Image.open(image_path) as im:
            tiles = _dynamic_preprocess(im.convert("RGB"), image_size=INPUT_SIZE, use_thumbnail=True, max_num=MAX_NUM_TILES)
        pv = torch.stack([self.transform(t) for t in tiles]).to(torch.bfloat16).cuda()
        n_tiles = int(pv.shape[0])
        in_toks = len(self.tokenizer.encode(prompt_text)) + n_tiles * int(self.model.num_image_token)
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_out = self.model.chat(self.tokenizer, pv, f"<image>\n{prompt_text}", gen_cfg)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        del pv
        torch.cuda.empty_cache()
        return {
            "raw_output": raw_out,
            "input_tokens": in_toks,
            "output_tokens": len(self.tokenizer.encode(raw_out or "")),
            "latency_s": round(dt, 4),
        }

    @torch.inference_mode()
    def generate_text(self, prompt_text: str, max_new_tokens: int = 512) -> Dict:
        in_toks = len(self.tokenizer.encode(prompt_text))
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_out = self.model.chat(self.tokenizer, None, prompt_text, gen_cfg)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        torch.cuda.empty_cache()
        return {
            "raw_output": raw_out,
            "input_tokens": in_toks,
            "output_tokens": len(self.tokenizer.encode(raw_out or "")),
            "latency_s": round(dt, 4),
        }

    @torch.inference_mode()
    def generate_text_batch(self, prompts: List[str], max_new_tokens: int = 512) -> List[Dict]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [self.generate_text(prompts[0], max_new_tokens=max_new_tokens)]
        lens = [len(p) for p in prompts]
        if max(lens) > 3200 or sum(lens) > 6400 or (max_new_tokens >= 512 and max(lens) > 2400):
            return [self.generate_text(p, max_new_tokens=max_new_tokens) for p in prompts]
        in_toks = [len(self.tokenizer.encode(p)) for p in prompts]
        gen_cfg = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_outs = self.model.batch_chat(self.tokenizer, None, prompts, gen_cfg, num_patches_list=[0] * len(prompts))
        torch.cuda.synchronize()
        per_dt = round((time.perf_counter() - t0) / len(prompts), 4)
        if torch.cuda.memory_reserved() > 10.2 * (1024 ** 3):
            torch.cuda.empty_cache()
        return [
            {
                "raw_output": raw_out,
                "input_tokens": in_toks[i],
                "output_tokens": len(self.tokenizer.encode(raw_out or "")),
                "latency_s": per_dt,
            }
            for i, raw_out in enumerate(raw_outs)
        ]
