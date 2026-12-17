# Benchmark Data Preparation

This repository does **not** redistribute copyrighted or access-restricted third-party benchmark photographs. Obtain the original datasets directly from their official sources, then build unified JSONL indices using the provided preparation scripts.

## 1. VERITE + Retrieved & Polluted Evidence

Official sources:
- **Images and annotations (VERITE)**: Request research access at https://huggingface.co/datasets/stefpapad/VERITE
- **Retrieved external evidence (RED-DOT)**: https://github.com/stevejpapad/relevant-evidence-detection
- **Synthetic pollution perturbations (GenAI-Evidence-Pollution)**: https://github.com/YanZehong/GenAI-Evidence-Pollution

Build the local JSONL index from RED-DOT's `VERITE_with_evidence.csv`, the official Hugging Face VERITE images directory, and GenAI-Evidence-Pollution's `verite_pollution_gpt-4-1106-preview.jsonl`:

```bash
python datasets/prepare_verite.py \
  --verite-evidence-csv data/verite/VERITE_with_evidence.csv \
  --images-dir data/verite/images \
  --pollution-jsonl data/verite/verite_pollution_gpt-4-1106-preview.jsonl \
  --verify-splits datasets/splits/verite_splits.json \
  --output data/processed/verite_index.jsonl
```

Exact sample ID splits are stored in [`datasets/splits/verite_splits.json`](splits/verite_splits.json):
- `official_full`: 1,001 samples (663 unique images)
- `dev`: 180 samples (60 triplets)
- `excluded_cross_dataset`: 3 samples belonging to a visual near-duplicate group shared across benchmarks
- `eval_clean`: 818 held-out evaluation samples (541 images, 277 article groups; matched pollution arms: `orig=818`, `mix=818`, `entity=545`, `support=522`, `refute=524`)

## 2. 5Pils-OOC + Reverse-Image-Search Context

Official sources:
- **5Pils / 5Pils-OOC codebase and preprocessing**: https://github.com/UKPLab/5pils
- **COVE reverse-image-search context (`context_input_5pils_ooc_test.csv`)**: https://github.com/UKPLab/naacl2025-cove
- **Official preprocessed 5Pils-OOC images**: Request directly from the 5Pils / COVE authors following the instructions in their official repositories.

Build the local JSONL index from COVE's `context_input_5pils_ooc_test.csv` and the official author-preprocessed `processed_img/` directory:

```bash
python datasets/prepare_5pils.py \
  --cove-csv data/5pils_ooc/context_input_5pils_ooc_test.csv \
  --images-dir data/5pils_ooc/processed_img \
  --verify-splits datasets/splits/5pils_ooc_splits.json \
  --output data/processed/5pils_ooc_index.jsonl
```

Exact sample ID splits are stored in [`datasets/splits/5pils_ooc_splits.json`](splits/5pils_ooc_splits.json):
- `official_full`: 1,248 paired samples (624 unique images)
- `dev`: 160 samples (80 pairs)
- `eval_clean`: 1,088 held-out evaluation samples (544 strict pairs; 784 samples / 72.1% with RIS snippets)

## 3. Optional Native Binary Reference: NewsCLIPpings

To run the separate binary image-caption reference without external evidence (`baselines/newsclippings_ref.py`), obtain the officially released `test.ckpt` checkpoint directly from its original repository:
- **Checkpoint (`merged_balanced_vitb32`, `test.ckpt`)**: https://huggingface.co/g-luo/news-clippings
- **Original repository**: https://github.com/g-luo/news_clippings

Third-party model weights are not redistributed here.

## Third-Party Licenses

All external datasets, evidence corpora, and open-weight models remain subject to their respective original licenses and access terms.
