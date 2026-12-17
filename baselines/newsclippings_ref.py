"""Native binary reference wrapper for NewsCLIPpings ViT-B/32.

Migrated directly from the verified ``round2/src/checkpoint.py`` and ``news_native.py``
inference path. Loads the officially released ``merged_balanced_vitb32`` ``test.ckpt``
from https://huggingface.co/g-luo/news-clippings (Luo et al., EMNLP 2021) strictly via
the nested ``ckpt["model"]`` state dictionary without redistributing third-party weights.

Evaluates image-caption pairs strictly as an image-caption-only binary classifier
(0 = true/pristine, 1 = falsified) without external text evidence. Evaluate outputs with:
  ``python evaluation/evaluate.py --binary-collapse ...``
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from torch import nn
import torchvision.transforms as T

EXPECTED_CKPT_DIGEST = "655d408764b8a675c544189752278b5b877a14e6c0b1b29372b283debb45a37c"


def build_image_transform() -> T.Compose:
    """Exact NewsCLIPpings resize (256x256 bicubic) and center-crop (224x224) preprocessing."""
    return T.Compose([
        T.Resize((256, 256), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop((224, 224)),
        T.ToTensor(),
    ])


def verify_checkpoint_digest(checkpoint_path: Path, expected_digest: str = EXPECTED_CKPT_DIGEST) -> str:
    """Verify binary integrity of the downloaded NewsCLIPpings ``test.ckpt`` file."""
    h = hashlib.sha256()
    with checkpoint_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(2**20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if expected_digest and digest != expected_digest:
        raise ValueError(
            f"Checkpoint digest mismatch for {checkpoint_path}: got {digest}, expected {expected_digest}"
        )
    return digest


def load_newsclippings_model(
    checkpoint_path: str,
    clip_module_dir: str,
    device: str = "cpu",
    verify_digest: bool = True,
) -> tuple:
    """Load the released NewsCLIPpings ViT-B/32 encoder and 1024->512->512->2 binary head strictly."""
    ckpt_p = Path(checkpoint_path)
    if verify_digest:
        verify_checkpoint_digest(ckpt_p)

    clip_dir = Path(clip_module_dir)
    spec_m = importlib.util.spec_from_file_location("nc_clip_model", clip_dir / "model.py")
    spec_t = importlib.util.spec_from_file_location("nc_clip_tok", clip_dir / "simple_tokenizer.py")
    mod_m = importlib.util.module_from_spec(spec_m)
    mod_t = importlib.util.module_from_spec(spec_t)
    spec_m.loader.exec_module(mod_m)
    spec_t.loader.exec_module(mod_t)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        raw_sd = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        raw_sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
    else:
        raise ValueError(f"Unsupported checkpoint container type: {type(ckpt).__name__}")

    cleaned = {k.removeprefix("model."): v for k, v in raw_sd.items()}

    net = mod_m.CLIP(512, 224, 12, 768, 32, 77, 49408, 512, 8, 12)
    net.classifier = nn.Module()
    net.classifier.layers = nn.Sequential(
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Dropout(0.0),
        nn.Linear(512, 2),
    )
    net.load_state_dict(cleaned, strict=True)
    net.eval().to(device)
    return net, mod_t.SimpleTokenizer()


def tokenize_caption(tokenizer, caption: str) -> torch.Tensor:
    """Tokenize a caption into CLIP's fixed 77-token sequence (SOT + up to 75 BPE tokens + EOT)."""
    tokens = [49406] + tokenizer.encode(caption)[:75] + [49407]
    return torch.tensor(tokens + [0] * (77 - len(tokens)), dtype=torch.long)


@torch.inference_mode()
def run_newsclippings_batch(
    records: List[Dict],
    checkpoint_path: str,
    clip_module_dir: str,
    batch_size: int = 12,
    device: str = "cpu",
    data_root: Optional[Path] = None,
    verify_digest: bool = True,
) -> List[Dict]:
    """Run binary image-caption inference (0 = pristine/true, 1 = falsified) without external evidence."""
    net, tokenizer = load_newsclippings_model(
        checkpoint_path, clip_module_dir, device=device, verify_digest=verify_digest
    )
    transform = build_image_transform()
    outputs: List[Dict] = []

    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        imgs = []
        toks = []
        for rec in batch:
            ip = Path(rec["image_path"])
            if not ip.is_absolute() and data_root is not None:
                ip = data_root / ip
            with Image.open(ip) as im:
                imgs.append(transform(im.convert("RGB")))
            toks.append(tokenize_caption(tokenizer, rec["caption"]))

        img_t = torch.stack(imgs).to(device)
        tok_t = torch.stack(toks).to(device)
        text_feat = nn.functional.normalize(net.encode_text(tok_t), dim=-1)
        img_feat = nn.functional.normalize(net.encode_image(img_t), dim=-1)
        logits = net.classifier.layers(torch.cat([text_feat, img_feat], dim=1)).cpu().tolist()

        for rec, z in zip(batch, logits):
            pred_bin = int(z[1] > z[0])
            outputs.append({
                "original_sample_id": str(rec["original_sample_id"]),
                "dataset_name": rec["dataset_name"],
                "pred_binary": pred_bin,
                "pred_label": "falsified" if pred_bin == 1 else "pristine",
                "logits": z,
                "used_evidence": False,
                "status": "ok",
            })
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NewsCLIPpings ViT-B/32 native binary reference.")
    parser.add_argument("--data-index", required=True, type=Path, help="Unified benchmark JSONL index.")
    parser.add_argument("--data-root", type=Path, default=Path("."), help="Base directory for relative image_path entries.")
    parser.add_argument("--split-file", required=True, type=Path, help="Split JSON file.")
    parser.add_argument("--split-name", default="eval_clean", help="Split key to evaluate.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local path to NewsCLIPpings merged_balanced_vitb32 test.ckpt.")
    parser.add_argument("--clip-dir", required=True, type=Path, help="Local path to OpenAI/NewsCLIPpings clip/ directory.")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL path.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--skip-digest-check", action="store_true", help="Skip checkpoint digest check (for custom checkpoints).")
    args = parser.parse_args()

    split_ids = set(str(x) for x in json.loads(args.split_file.read_text(encoding="utf-8"))[args.split_name])
    records = [
        json.loads(line)
        for line in args.data_index.read_text(encoding="utf-8").splitlines()
        if line.strip() and str(json.loads(line)["original_sample_id"]) in split_ids
    ]
    records.sort(key=lambda r: int(r["original_sample_id"]))
    preds = run_newsclippings_batch(
        records,
        str(args.checkpoint),
        str(args.clip_dir),
        device=args.device,
        data_root=args.data_root,
        verify_digest=(not args.skip_digest_check),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8")
    print(f"[OK] Saved {len(preds)} NewsCLIPpings binary reference predictions to {args.output}")


if __name__ == "__main__":
    main()
