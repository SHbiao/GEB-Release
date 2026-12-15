# Grounded Evidence Binding (GEB)

Grounded Evidence Binding (GEB) is a training-free framework for multimodal consistency verification under noisy and polluted external context. It separates visual, claim, and evidence facts, audits unsupported visual contradictions, and constrains the use of external evidence through grounded binding and role-aware reasoning.

The repository provides inference pipelines, model configurations, benchmark preparation scripts, baselines, and evaluation tools.

## Overview

Retrieval-augmented vision-language models (VLMs) verify image-caption consistency using external web text, but noisy open-web snippets and synthetic evidence pollution induce two paired failure modes:

- **Visual overestimation**: unobservable caption details (off-camera dates, unmarked locations, unnamed events) are mislabeled as visual contradictions.
- **External overestimation**: topically relevant paraphrases, generic entity background, or assertive supportive/refutational phrasing override visual evidence without traceable provenance.

GEB runs over a single frozen 4B open-weight VLM (no parameter fine-tuning, no closed-source APIs, and no social propagation graphs) to bound pollution risk while retaining verifiable reverse-image-search provenance recovery.

## Framework

![GEB Architecture](assets/geb_architecture.png)

GEB executes three sequential modules over a frozen VLM backbone with six-key content-addressed SHA-256 caching:

1. **Decoupled Fact Representation (`geb/pipeline.py`, `geb/prompts.py`)**: Independently extracts caption-blind visual facts `V[K]` from image `I`, atomic claim facts `C[M]` from caption `T`, and verbatim-anchored evidence facts `F[J]` from external snippets `E[1:N]` (in batches of up to 6).
2. **Observability-Constrained Visual Reasoning (`geb/observability.py`)**: Evaluates claim facts against `(I, V[K], C[M], T)` to produce direct visual relations `Rv[M]`, runs a deterministic zero-call structural grounding audit downgrading unsupported or perceptually uncertain contradictions (`Rv*[M]`), and caches a visual-only verdict `y_vis`.
3. **Role-Constrained Grounded Evidence Reasoning (`geb/evidence_binding.py`, `geb/role_audit.py`)**: Evaluates each snippet along visual compatibility, grounding type, and claim relation, filters candidates through a deterministic structural gate `B`, classifies surviving snippets into four epistemic roles partitioning override-eligible provenance `B*` (`IMAGE_SPECIFIC_FACT`, `TRACEABLE_EVENT_ORIGIN`) from non-overriding auxiliary context `B_aux` (`CAPTION_PARAPHRASE`, `ENTITY_BACKGROUND_ONLY`), and deterministically reuses cached `y_vis` whenever `B*` is empty.

```text
Image ───────> Visual Facts ─────┐
                                 ├─> Visual Relations
Caption ─────> Claim Facts ──────┘         │
                                           v
                                  Observability Audit
                                           │
                                           v
                                    Visual Verdict (cached)
                                           │
Evidence ────> Evidence Facts              │
                     │                     │
                     v                     v
                 Tri-Axis Fact Binding & Structural Gate B
                                   │
                            Four-Role Audit
                                   │
                       +-----------+-----------+
                       │ (B* empty)            │ (B* non-empty)
                       v                       v
                Visual Fallback         Joint Reasoning
                       │                       │
                       +-----------+-----------+
                                   │
                                   v
                               Prediction
```

## Repository Structure

```text
GEB-Release/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── geb/
│   ├── __init__.py
│   ├── prompts.py              # Frozen prompt templates and SHA-256 prompt hashing
│   ├── parsing.py              # JSON extraction, label mapping, deterministic arm builder
│   ├── observability.py        # Deterministic zero-call observability grounding audit
│   ├── evidence_binding.py     # Deterministic tri-axis structural binding gate
│   ├── role_audit.py           # Four-role epistemic override gate
│   ├── caching.py              # Six-key content-addressed SHA-256 JSONL cache
│   ├── pipeline.py             # End-to-end GEB and ablation inference pipeline
│   └── backbones/
│       ├── base.py             # Shared VLMBackbone interface
│       ├── qwen3_vl.py         # Qwen3-VL-4B-Instruct engine (BF16 greedy)
│       ├── internvl35.py       # InternVL3.5-4B engine (6-tile dynamic, BF16 greedy)
│       └── gemma3.py           # Gemma-3-4B-IT engine (896px cap, BF16 greedy)
├── prompts/
│   └── README.md               # Prompt inventory and input visibility matrix
├── configs/
│   ├── models.yaml             # Frozen backbone IDs, decoding settings, vision budgets
│   └── experiments.yaml        # Benchmark splits, arms, baselines, bootstrap settings
├── datasets/
│   ├── README.md               # Official dataset download and preparation instructions
│   ├── prepare_verite.py       # VERITE + RED-DOT + pollution index builder
│   ├── prepare_5pils.py        # 5Pils-OOC + COVE RIS context index builder
│   └── splits/
│       ├── verite_splits.json  # Exact sample ID splits (eval_clean=818, dev=180, full=1001)
│       └── 5pils_ooc_splits.json # Exact sample ID splits (eval_clean=1088, dev=160, full=1248)
├── baselines/
│   ├── clip_rerank.py          # CLIP ViT-B/32 cross-modal evidence reranker
│   └── runner.py               # Unified baseline and ablation dispatcher
├── evaluation/
│   ├── metrics.py              # VERITE/5Pils metrics, Exact Match, Flip%, C->W%
│   ├── bootstrap.py            # Cluster-paired bootstrap (B=10,000), Holm-Bonferroni, 2x2 CI
│   └── evaluate.py             # CLI evaluator for prediction JSONLs
├── scripts/
│   ├── run_single.py           # Single-sample inference CLI
│   ├── run_batch.py            # Batch dataset inference CLI
│   └── verify_results.py       # Bundled CSV verification summary
├── results/
│   ├── main_results.csv        # Main unseen evaluation results across all methods
│   ├── robustness_results.csv  # Matched-ID pollution flip rates and error transitions
│   ├── ablation_2x2.csv        # 2x2 factorial ablation and interaction CIs (B=10,000)
│   ├── statistical_tests.csv   # Primary Holm-Bonferroni tests and exploratory tests
│   └── computational_cost.csv  # Cold/warm calls, tokens, latency, and peak VRAM
├── assets/
│   └── geb_architecture.png
└── tests/
    ├── test_gates_and_fallback.py
    └── test_metrics_and_bootstrap.py
```

## Installation

Python 3.10+ and a single 16 GB CUDA GPU (BF16 support) are recommended for 4B VLM inference.

```bash
git clone https://github.com/SHbiao/GEB-Release.git
cd GEB-Release
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Set `PYTHONPATH=.` when running scripts from the repository root (or install editable via `pip install -e .` if preferred):

```bash
export PYTHONPATH=.  # On Windows PowerShell: $env:PYTHONPATH="."
```

## Data Preparation

Third-party benchmark images are not redistributed here. Follow [`datasets/README.md`](datasets/README.md) to obtain official images and external evidence from their original repositories (VERITE on Hugging Face, RED-DOT, GenAI-Evidence-Pollution, and 5Pils-OOC / COVE), then build unified local JSONL indices:

```bash
python datasets/prepare_verite.py \
  --verite-csv data/verite/VERITE.csv \
  --images-dir data/verite/images \
  --evidence-json data/verite/verite_evidence.json \
  --pollution-json data/verite/verite_pollution.json \
  --output data/processed/verite_index.jsonl

python datasets/prepare_5pils.py \
  --cove-csv data/5pils_ooc/context_input_5pils_ooc_test.csv \
  --images-dir data/5pils_ooc/images \
  --output data/processed/5pils_ooc_index.jsonl
```

Exact unseen evaluation splits (`eval_clean`: VERITE `N=818`, 5Pils-OOC `N=1,088`) are provided under [`datasets/splits/`](datasets/splits/).

## Usage

### Single-Sample Inference

```bash
python scripts/run_single.py \
  --image path/to/image.jpg \
  --caption "A storm approaching Pensacola Beach in July 2018." \
  --evidence "Actually depicts a controlled burn, not a storm." \
  --dataset verite \
  --method geb \
  --backbone qwen3-vl-4b
```

Pass `--model-path /path/to/local/weights` to load local weights instead of downloading from Hugging Face, or `--evidence-file snippets.txt` for multi-snippet input.

### Batch Inference and Backbone Selection

Switch across the three supported 4B backbones via `--backbone` (`qwen3-vl-4b`, `internvl3.5-4b`, `gemma-3-4b`) and select the evidence regime via `--arm` (`orig`, `mix`, `entity`, `support`, `refute` on VERITE; `ris` on 5Pils-OOC):

```bash
# VERITE under Refute pollution with Qwen3-VL-4B-Instruct
python scripts/run_batch.py \
  --dataset verite \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --arm refute \
  --method geb \
  --backbone qwen3-vl-4b \
  --cache-dir cache/qwen3 \
  --output outputs/qwen3_geb_verite_refute.jsonl

# 5Pils-OOC natural RIS provenance with InternVL3.5-4B
python scripts/run_batch.py \
  --dataset 5pils_ooc \
  --data-index data/processed/5pils_ooc_index.jsonl \
  --split-file datasets/splits/5pils_ooc_splits.json \
  --split-name eval_clean \
  --arm ris \
  --method geb \
  --backbone internvl3.5-4b \
  --cache-dir cache/internvl \
  --output outputs/internvl_geb_5pils_ris.jsonl

# VERITE under Mixed pollution with Gemma-3-4B-IT
python scripts/run_batch.py \
  --dataset verite \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --arm mix \
  --method geb \
  --backbone gemma-3-4b \
  --cache-dir cache/gemma3 \
  --output outputs/gemma3_geb_verite_mix.jsonl
```

### Baselines and Component Ablations

`scripts/run_batch.py` supports all evaluated baselines and ablations via `--method`:

- **Baselines**: `no_context`, `direct`, `cot`, `clip_rerank`, `ep_defense_adapted`, `unbounded_g1`, `cove_context` (5Pils-OOC)
- **Visual anchors**: `visual_only_raw`, `visual_only_audited`
- **2x2 ablations**: `raw_binding`, `obs_audit_only`, `role_audit_only`, `geb`

Example running the `obs_audit_only` ablation and `clip_rerank` baseline on VERITE `mix`:

```bash
python scripts/run_batch.py \
  --dataset verite \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --arm mix \
  --method obs_audit_only \
  --backbone qwen3-vl-4b \
  --output outputs/qwen3_obs_only_verite_mix.jsonl

python scripts/run_batch.py \
  --dataset verite \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --arm mix \
  --method clip_rerank \
  --backbone qwen3-vl-4b \
  --output outputs/qwen3_clip_rerank_verite_mix.jsonl
```

## Evaluation

Compute benchmark metrics, matched-ID pollution transition rates (`Flip%`, `C->W%`, `T->M`, `M->T`), and cluster-paired bootstrap confidence intervals (`B=10,000`):

```bash
python evaluation/evaluate.py \
  --dataset verite \
  --predictions outputs/qwen3_geb_verite_refute.jsonl \
  --gold-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --orig-predictions outputs/qwen3_geb_verite_orig.jsonl \
  --compare-predictions outputs/qwen3_direct_verite_refute.jsonl \
  --n-boot 10000
```

Run unit tests and check bundled CSV integrity without a GPU:

```bash
pytest -q
python scripts/verify_results.py
```

## Results

Summary on unseen `eval_clean` splits (VERITE `N=818`, 5Pils-OOC `N=1,088`; 3-class Macro-F1 % on VERITE, binary Macro-F1 % on 5Pils-OOC):

| Backbone | Method | VERITE Orig | VERITE Mix | VERITE Entity | VERITE Support | VERITE Refute | 5Pils-OOC RIS |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B-Instruct | Direct | 34.04 | 33.81 | 34.99 | 35.75 | 25.27 | 47.19 |
| Qwen3-VL-4B-Instruct | Visual-Only (Audited) | 40.69 | 40.69 | 40.94 | 38.93 | 41.39 | 53.76 |
| Qwen3-VL-4B-Instruct | **GEB** | **40.42** | **38.62** | **40.22** | **37.94** | **40.41** | **55.41** |
| InternVL3.5-4B | Direct | 23.18 | 27.85 | 30.37 | 30.03 | 21.16 | 37.45 |
| InternVL3.5-4B | Visual-Only (Audited) | 31.92 | 31.92 | 31.69 | 31.54 | 32.22 | 43.91 |
| InternVL3.5-4B | **GEB** | **31.79** | **32.91** | **31.77** | **31.90** | **31.73** | **46.81** |
| Gemma-3-4B-IT | Direct | 35.94 | 32.79 | 34.23 | 32.09 | 25.35 | 59.56 |
| Gemma-3-4B-IT | Visual-Only (Audited) | 36.41 | 36.41 | 36.43 | 36.08 | 36.48 | 54.65 |
| Gemma-3-4B-IT | **GEB** | 33.45 | **33.35** | 33.07 | **34.55** | **33.53** | 55.07 |

Complete tables—including all same-backbone baselines, matched-ID flip and `C->W%` rates, `2x2` factorial ablation interaction CIs, Holm-Bonferroni primary tests (`8/9` significant on Qwen3-VL and InternVL3.5 at `B=10,000`), and per-sample cold/warm computational cost on a single 16 GB GPU—are available in [`results/`](results/):

- [`results/main_results.csv`](results/main_results.csv)
- [`results/robustness_results.csv`](results/robustness_results.csv)
- [`results/ablation_2x2.csv`](results/ablation_2x2.csv)
- [`results/statistical_tests.csv`](results/statistical_tests.csv)
- [`results/computational_cost.csv`](results/computational_cost.csv)

## License

The source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, evidence resources, and pretrained models remain governed by their respective licenses.
