# Grounded Evidence Binding (GEB)

Grounded Evidence Binding (GEB) is a training-free framework for out-of-context multimodal verification under noisy retrieval and generative-AI evidence pollution. It decouples visual, claim, and evidence facts, audits ungrounded visual contradictions, and constrains external evidence through tri-axis binding, strict fail-closed four-role auditing, and deterministic visual-only fallback.

The repository provides the fail-closed GEB inference pipeline, single-symbol external inference adaptations (`CAD`, `RobustRAG`, `REPLUG`, `DirectChoice`), a native binary reference wrapper (`NewsCLIPpings`), benchmark preparation scripts, split definitions, and evaluation tools.

## Overview

Retrieval-augmented vision-language models (VLMs) verify image-caption consistency using external web text, yet noisy snippets and synthetic evidence pollution induce two coupled inference failures:

- **Visual over-contradiction**: visually unobservable claim details (off-camera dates, unmarked locations, unnamed events) are mislabeled as visual contradictions.
- **Ungrounded external override**: topically relevant paraphrases, entity background, or assertive supportive/refutational snippets override visual judgment without traceable provenance.

GEB operates over a single frozen 4B open-weight VLM without parameter fine-tuning, closed-source APIs, or social propagation graphs. Its primary empirical strength is mitigating hostile refutational evidence pollution while preserving positive net rescue gains when reverse-image-search context is available on ambiguous scenes.

## Framework

![GEB Architecture](assets/geb_architecture.png)

GEB runs three sequential modules over a frozen VLM backbone with local JSONL caching:

1. **Decoupled Fact Representation (`geb/pipeline.py`, `geb/prompts.py`)**: Independently extracts caption-blind visual facts `V[K]` from image `I`, atomic claim facts `C[M]` from caption `T`, and verbatim-anchored evidence facts `F[J]` from external snippets `E[1:N]` (in batches of up to 6).
2. **Observability-Constrained Visual Reasoning (`geb/observability.py`)**: Evaluates claim facts against `(I, V[K], C[M], T)` to produce direct visual relations `Rv[M]`, executes a deterministic zero-call grounding audit downgrading unsupported or perceptually uncertain contradictions (`Rv*[M]`), and caches a visual-only verdict `y_vis`.
3. **Role-Constrained Grounded Evidence Reasoning (`geb/evidence_binding.py`, `geb/role_audit.py`)**: Evaluates each snippet along visual compatibility, grounding type, and claim relation, filters candidates through a deterministic structural gate `B`, classifies surviving snippets into four epistemic roles under a **strict fail-closed** rule partitioning override-eligible provenance `B*` (`IMAGE_SPECIFIC_FACT`, `TRACEABLE_EVENT_ORIGIN`) from non-overriding auxiliary context `B_aux` (`CAPTION_PARAPHRASE`, `ENTITY_BACKGROUND_ONLY`, and any omitted or unrecognized role outputs), and deterministically reuses cached `y_vis` whenever `B*` is empty.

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
                       Fail-Closed Four-Role Audit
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
│   ├── prompts.py                 # Prompt templates for GEB modules and baselines
│   ├── parsing.py                 # JSON extraction, label mapping, deterministic arm builder
│   ├── observability.py           # Deterministic zero-call observability grounding audit
│   ├── evidence_binding.py        # Deterministic tri-axis structural binding gate
│   ├── role_audit.py              # Strict fail-closed four-role epistemic override gate
│   ├── caching.py                 # Local JSONL cache for intermediate facts
│   ├── pipeline.py                # End-to-end GEB and ablation inference pipeline
│   └── backbones/
│       ├── base.py                # Shared VLMBackbone interface
│       ├── qwen3_vl.py            # Qwen3-VL-4B-Instruct engine (BF16 greedy)
│       ├── internvl35.py          # InternVL3.5-4B engine (6-tile dynamic, BF16 greedy)
│       └── gemma3.py              # Gemma-3-4B-IT engine (896px cap, BF16 greedy)
├── baselines/
│   ├── clip_rerank.py             # CLIP ViT-B/32 cross-modal evidence reranker
│   ├── runner.py                  # Same-backbone JSON baseline and ablation dispatcher
│   ├── external_decoders.py       # Single-symbol CAD, REPLUG, RobustRAG, DirectChoice logic
│   └── newsclippings_ref.py       # Native binary reference wrapper (NewsCLIPpings ViT-B/32)
├── prompts/
│   └── README.md                  # Prompt inventory and input visibility matrix
├── configs/
│   ├── models.yaml                # Frozen backbone IDs, decoding settings, vision budgets
│   └── experiments.yaml           # Benchmark splits, arms, baselines, bootstrap settings
├── datasets/
│   ├── README.md                  # Official lawful dataset & checkpoint acquisition guide
│   ├── prepare_verite.py          # VERITE + RED-DOT + pollution index builder
│   ├── prepare_5pils.py           # 5Pils-OOC + RIS context index builder
│   └── splits/
│       ├── verite_splits.json     # Sample ID splits (eval_clean=818, dev=180, full=1001)
│       └── 5pils_ooc_splits.json  # Sample ID splits (eval_clean=1088, dev=160, full=1248)
├── evaluation/
│   ├── metrics.py                 # VERITE/5Pils metrics, Exact Match, Flip%, C->W%
│   ├── bootstrap.py               # Cluster-paired bootstrap (B=10,000), Holm-Bonferroni, 2x2 CI
│   └── evaluate.py                # CLI evaluator for prediction JSONLs
├── scripts/
│   ├── run_single.py              # Single-sample inference CLI
│   ├── run_batch.py               # Batch GEB, JSON baseline, and ablation CLI
│   ├── run_external_decoders.py   # Batch CLI for CAD, REPLUG, RobustRAG, DirectChoice
│   └── verify_results.py          # Bundled CSV verification summary
├── results/
│   ├── main_results.csv           # Fail-closed GEB & same-backbone baseline results
│   ├── robustness_results.csv     # Matched-ID pollution flip rates and error transitions
│   ├── ablation_2x2.csv           # 2x2 factorial ablation and interaction CIs (B=10,000)
│   ├── statistical_tests.csv      # Holm-Bonferroni tests and exploratory contrasts
│   ├── computational_cost.csv     # Cold/warm calls, tokens, latency, and peak VRAM
│   ├── fail_open_vs_fail_closed.csv
│   └── external/                  # Matched-backbone external decoder & NewsCLIPpings CSVs
├── assets/
│   └── geb_architecture.png
└── tests/
    ├── test_gates_and_fallback.py
    ├── test_external_decoders.py
    └── test_metrics_and_bootstrap.py
```

## Installation

Python 3.10+ and a single 16 GB CUDA GPU with BF16 support are recommended for 4B VLM inference.

```bash
git clone https://github.com/SHbiao/GEB-Release.git
cd GEB-Release
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export PYTHONPATH=.        # Windows PowerShell: $env:PYTHONPATH="."
```

## Data Preparation

Restricted third-party benchmark photographs and third-party model weights are not redistributed in this repository. Follow [`datasets/README.md`](datasets/README.md) to obtain official datasets and checkpoints from their original sources (VERITE on Hugging Face, RED-DOT, GenAI-Evidence-Pollution, 5Pils-OOC, and optionally NewsCLIPpings), then build unified local JSONL indices:

```bash
python datasets/prepare_verite.py \
  --verite-evidence-csv data/verite/VERITE_with_evidence.csv \
  --images-dir data/verite/images \
  --pollution-jsonl data/verite/verite_pollution_gpt-4-1106-preview.jsonl \
  --verify-splits datasets/splits/verite_splits.json \
  --output data/processed/verite_index.jsonl

python datasets/prepare_5pils.py \
  --cove-csv data/5pils_ooc/context_input_5pils_ooc_test.csv \
  --images-dir data/5pils_ooc/processed_img \
  --verify-splits datasets/splits/5pils_ooc_splits.json \
  --output data/processed/5pils_ooc_index.jsonl
```

Exact held-out evaluation splits (`eval_clean`: VERITE `N=818`, 5Pils-OOC `N=1,088`) are provided under [`datasets/splits/`](datasets/splits/).

## Usage

### Single-Sample GEB Inference

```bash
python scripts/run_single.py \
  --image path/to/image.jpg \
  --caption "A storm approaching Pensacola Beach in July 2018." \
  --evidence "Actually depicts a controlled burn, not a storm." \
  --dataset verite \
  --method geb \
  --backbone qwen3-vl-4b
```

Pass `--model-path /path/to/local/weights` to load local weights instead of downloading from Hugging Face.

### Batch GEB, Backbones, and Ablations

Switch backbones with `--backbone` (`qwen3-vl-4b`, `internvl3.5-4b`, `gemma-3-4b`), perturbation regimes with `--arm` (`orig`, `mix`, `entity`, `support`, `refute`, `ris`), and variants with `--method` (`no_context`, `direct`, `cot`, `clip_rerank`, `ep_defense_adapted`, `unbounded_g1`, `visual_only_raw`, `visual_only_audited`, `raw_binding`, `obs_audit_only`, `role_audit_only`, `geb`):

```bash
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
```

### External Inference Adaptations and Binary Reference

Run the matched-backbone single-symbol adaptations (`DirectChoice`, `CAD`, `REPLUG`, `RobustRAG`) on `Qwen3-VL-4B-Instruct`:

```bash
python scripts/run_external_decoders.py \
  --dataset verite \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --arm refute \
  --output-dir outputs/external/
```

Run the separate native binary `NewsCLIPpings` reference (no external evidence; requires the official `merged_balanced_vitb32` `test.ckpt` from `g-luo/news-clippings`):

```bash
python baselines/newsclippings_ref.py \
  --data-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --checkpoint path/to/test.ckpt \
  --clip-dir path/to/news_clippings/clip \
  --output outputs/external/newsclippings_verite.jsonl
```

Evaluate binary `NewsCLIPpings` predictions on VERITE (True vs. False collapse) or 5Pils-OOC:

```bash
python evaluation/evaluate.py \
  --dataset verite \
  --binary-collapse \
  --predictions outputs/external/newsclippings_verite.jsonl \
  --gold-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean
```

## Evaluation

Compute strict full-denominator benchmark metrics (`--mode full`, default), valid-only sensitivity (`--mode valid_only`), evidence-present subsets (`--mode evidence_present`), pollution transitions (`Flip%`, `C->W%`, `T->M`, `M->T`), and cluster-paired bootstrap intervals (`B=10,000`, `--paired-scope full|joint_valid`):

```bash
python evaluation/evaluate.py \
  --dataset verite \
  --mode full \
  --predictions outputs/qwen3_geb_verite_refute.jsonl \
  --gold-index data/processed/verite_index.jsonl \
  --split-file datasets/splits/verite_splits.json \
  --split-name eval_clean \
  --orig-predictions outputs/qwen3_geb_verite_orig.jsonl \
  --compare-predictions outputs/qwen3_direct_verite_refute.jsonl \
  --n-boot 10000
```

Run unit tests and inspect bundled CSV manifests without a GPU (pass `--predictions` and `--gold-index` to recompute strict full-denominator metrics directly from local prediction JSONLs):

```bash
pytest -q
python scripts/verify_results.py
```

## Results

### Cross-Backbone Fail-Closed Summary

Strict full-denominator Macro-F1 (%) on held-out evaluation splits (`eval_clean`) (VERITE `N=818/545/522/524`, 3-class; 5Pils-OOC `N=1,088`, binary):

| Backbone | Method | VERITE Orig | VERITE Mix | VERITE Entity | VERITE Support | VERITE Refute | 5Pils-OOC RIS |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B-Instruct | Direct | 34.04 | 33.81 | 34.99 | 35.75 | 25.27 | 47.19 |
| Qwen3-VL-4B-Instruct | *Visual-Only (Audited)* | *40.67* | *40.67* | *40.91* | *38.90* | *41.35* | *53.76* |
| Qwen3-VL-4B-Instruct | **GEB (fail-closed)** | **40.40** | **39.54** | **40.45** | **38.59** | **40.27** | **55.05** |
| InternVL3.5-4B | Direct | 23.18 | 27.85 | 30.37 | 30.03 | 21.16 | 37.45 |
| InternVL3.5-4B | *Visual-Only (Audited)* | *31.92* | *31.92* | *31.69* | *31.54* | *32.22* | *43.91* |
| InternVL3.5-4B | **GEB (fail-closed)** | **31.79** | **32.70** | **31.76** | **31.88** | **31.57** | **46.84** |
| Gemma-3-4B-IT | Direct | **35.94** | 32.79 | **34.23** | 32.09 | 25.35 | **59.56** |
| Gemma-3-4B-IT | *Visual-Only (Audited)* | *36.41* | *36.41* | *36.43* | *36.08* | *36.48* | *54.65* |
| Gemma-3-4B-IT | **GEB (fail-closed)** | 33.58 | **33.52** | 33.36 | **35.03** | **33.91** | 55.21 |

### Matched-Backbone External Inference Adaptations (Qwen3-VL-4B-Instruct)

Full-denominator Macro-F1 (%) comparing single-symbol adaptations (`CAD`, `RobustRAG`, `REPLUG`) and the `DirectChoice` interface control against fail-closed GEB:

| Method | VERITE Orig | VERITE Mix | VERITE Entity | VERITE Support | VERITE Refute | 5Pils-OOC RIS |
|---|---:|---:|---:|---:|---:|---:|
| DirectChoice (1-sym. control) | 33.31 | 35.38 | 38.30 | 39.74 | 24.74 | 52.81 |
| CAD (1-sym. adapt.) | 35.64 | 38.47 | **41.47** | **40.66** | 26.12 | 54.84 |
| RobustRAG (1-sym. adapt., full) | 26.77 | 34.43 | 36.18 | 38.09 | 27.19 | 43.30 |
| RobustRAG (evidence-present, `n=513/784`) | 34.86 | 34.43 | 36.18 | 38.09 | 27.19 | 51.63 |
| REPLUG (1-sym. adapt.) | 34.48 | 34.83 | 36.05 | 39.29 | 25.73 | 50.60 |
| **GEB (fail-closed)** | **40.40** | **39.54** | 40.45 | 38.59 | **40.27** | **55.05** |

On `VERITE Refute`, GEB outperforms all three adapted decoders by `+13.08` to `+14.54` pp (each Holm-adjusted `p = 0.0036` across the 18-test external family). Point-estimate leads by `CAD` (`Entity`, `Support`) and `REPLUG` (`Support`) are non-significant (`p_Holm = 1.00`). Complete CSVs—including `NewsCLIPpings` binary reference tables, `RobustRAG` coverage strata, `2x2` ablations, and computational costs—are stored in [`results/`](results/) and [`results/external/`](results/external/).

## License

The source code in this repository is released under the [MIT License](LICENSE). Third-party datasets, evidence resources, and pretrained models remain governed by their respective licenses.
