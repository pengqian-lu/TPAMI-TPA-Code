# TPA: Token Probability Attribution for LLM Hallucination Detection

Code for the TPAMI submission: *Recognizing RAG Hallucination Patterns through Token Probability Attribution*.

## Overview

Token Probability Attribution (TPA) decomposes each generated token probability into contributions from model components and input segments. The attribution sources include four input segments (Query, RAG, Past, Self) on each attention head, each feed-forward network (FFN) layer, final layer normalization (FLN), and the initial embedding (Init). Each coordinate in this decomposition is called an attribution pathway. For example, the RAG contribution on layer l and head h is one attention pathway. The contributions over all pathways sum to the next-token probability, providing a complete attribution space. This framework also extends to hybrid-attention LLMs such as Qwen3.5 by adding a linear-attention attribution source.

Three hallucination detectors are built on this decomposition:

- **TPA-Pathway**: Uses the contribution on every attribution pathway as a feature to detect hallucination. L2-regularized logistic regression.
- **TPA-POS**: Aggregates contributions according to attribution source and part of speech. XGBoost ensemble.
- **TPA-Stack**: Leakage-free stacking fusion of TPA-Pathway and TPA-POS.

Attribution is accelerated by **Fast-TPA**, which feeds the prompt and complete generated response to the model once under causal masking, then batches the remaining attribution operations. Fast-TPA computes the same attributions as the autoregressive scheme (proven in the paper), providing about a 12x attribution speedup on A100 GPUs. Consequently, TPA-based hallucination detection adds at most 40% over pure response generation time.

## Setup

### 1. Environment

```bash
conda create -n tpa python=3.10
conda activate tpa
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Install Transformers Fork

TPA attribution hooks require modified `transformers`. Two forked versions are provided in `transformers_fork/`:

**Env 1 -- Standard models** (Llama2-7B/13B, Mistral-7B, Llama3-8B, Qwen3-8B):
```bash
conda activate tpa
pip install transformers==4.56.1
python transformers_fork/patch_transformers.py
```

**Env 2 -- Qwen3.5-9B** (DeltaNet hybrid, requires newer transformers):
```bash
conda create -n tpa_qwen35 python=3.10
conda activate tpa_qwen35
pip install -r requirements.txt
pip install -e transformers_fork/v4.57.0.dev0-full/
python -m spacy download en_core_web_sm
```

Both full forks are provided in `transformers_fork/v4.56.1-full/` and `transformers_fork/v4.57.0.dev0-full/`. See `transformers_fork/README.md` for details.

### 3. Configure Paths

Edit `config.yaml` to set model paths and data directories:

```yaml
models:
  llama2_7b: /path/to/Llama-2-7b-chat-hf
  llama2_13b: /path/to/Llama-2-13b-chat-hf
  # ...

data:
  ragtruth: data/ragtruth
  hallurag: data/hallurag

output: results
```

### 4. Prepare Data

See `data/README.md` for data format and sources.

## Model and Dataset Reference

All scripts accept `--dataset` and `--model` arguments. The valid combinations are:

### RAGTruth (6 models)

| `--model` | Model | Notes |
|-----------|-------|-------|
| `llama2_7b` | Llama-2-7B-Chat | Protocol I (fixed train/test split) |
| `llama2_13b` | Llama-2-13B-Chat | Protocol I. Requires A100 80GB for attribution |
| `mistral_7b_v02` | Mistral-7B-Instruct-v0.2 | Protocol I |
| `llama3_8b` | Meta-Llama-3-8B-Instruct | Protocol II (20-fold CV, no train split) |
| `qwen3_8b` | Qwen3-8B | Protocol I |
| `qwen35_9b` | Qwen3.5-9B | Protocol I. Requires `tpa_qwen35` env and A100 for attribution |

### HalluRAG (3 models, cross-quantization)

| `--model` | Model | Quantization levels |
|-----------|-------|---------------------|
| `llama2_7b` | Llama-2-7B-Chat | no-quant, int8, float8, int4 |
| `llama2_13b` | Llama-2-13B-Chat | int8, float8, int4 |
| `mistral_7b_v01` | Mistral-7B-Instruct-v0.1 | no-quant, int8, float8, int4 |

For HalluRAG, each detection script automatically runs all quantization levels and reports the cross-quantization mean and standard deviation. To run a single quantization level, add `--quant int8`.

## Reproducing Main Table Results

Reproduction requires a GPU for the Fast-TPA attribution step (Step 1), followed by CPU-only detection steps. See the model table above for GPU requirements per model.

### Full Pipeline (one model)

```bash
# RAGTruth
bash scripts/run_full_pipeline.sh ragtruth llama2_7b

# HalluRAG (runs all quantization levels)
bash scripts/run_full_pipeline.sh hallurag llama2_7b
```

### Step-by-Step

```bash
# Step 1: Fast-TPA attribution (GPU required)
python scripts/run_attribution.py --dataset ragtruth --model llama2_7b --split train
python scripts/run_attribution.py --dataset ragtruth --model llama2_7b --split test

# Step 2: POS feature aggregation (CPU)
python scripts/run_pos_features.py --dataset ragtruth --model llama2_7b --split train
python scripts/run_pos_features.py --dataset ragtruth --model llama2_7b --split test

# Step 3: TPA-POS detection (CPU)
python scripts/run_tpa_pos.py --dataset ragtruth --model llama2_7b

# Step 4: TPA-Pathway detection (CPU)
python scripts/run_tpa_head.py --dataset ragtruth --model llama2_7b

# Step 5: TPA-Stack fusion (CPU)
python scripts/run_tpa_stack.py --dataset ragtruth --model llama2_7b
```

### Smoke Test (3 samples, verify pipeline works)

```bash
python scripts/run_attribution.py --dataset ragtruth --model llama2_7b --split test --max_samples 3
```

## Expected Results

### RAGTruth (AUROC)

| Detector | Llama2-7B | Llama2-13B | Mistral-7B | Llama3-8B | Qwen3-8B | Qwen3.5-9B |
|----------|-----------|------------|------------|-----------|----------|------------|
| TPA-POS  | 0.7864    | 0.8665     | 0.8476     | 0.8240    | 0.8197   | 0.6856     |
| TPA-Pathway | 0.7962    | 0.8837     | 0.8735     | 0.8108    | 0.8062   | 0.7402     |
| TPA-Stack| 0.8122    | 0.8875     | 0.8691     | 0.8296    | 0.8302   | 0.7431     |

### HalluRAG (AUROC, cross-quantization mean)

| Detector | Llama2-7B | Llama2-13B | Mistral-7B |
|----------|-----------|------------|------------|
| TPA-POS  | 0.8731    | 0.8645     | 0.9804     |
| TPA-Pathway | 0.9133    | 0.9262     | 0.9933     |
| TPA-Stack| 0.9305    | 0.9156     | 0.9913     |

## Tests

```bash
# Run consistency tests (no GPU needed, reads pre-computed outputs)
pytest tests/test_consistency.py -v

# Generate attribution fixtures from pre-computed outputs
python tests/test_attribution.py --create-fixtures

# Run attribution cosine tests (requires fixtures)
pytest tests/test_attribution.py -v
```

## Project Structure

```
TPAMI-TPA-Code/
├── tpa/                        # Core modules
│   ├── attribution.py          # Fast-TPA attribution extraction (GPU)
│   ├── pos_features.py         # POS feature aggregation (CPU)
│   ├── tpa_pos.py              # TPA-POS detector (XGBoost)
│   ├── tpa_head.py             # TPA-Pathway detector (L2-LR)
│   ├── tpa_stack.py            # TPA-Stack detector (OOF stacking)
│   ├── model_registry.py       # Model configurations
│   └── utils.py                # Shared utilities
├── scripts/                    # CLI entry points
├── transformers_fork/          # Modified modeling files + patch script
├── tests/                      # Consistency and reproduction tests
├── data/                       # Input data (prompts, responses, labels)
├── config.yaml                 # Path configuration
└── requirements.txt            # Python dependencies
```

## Hardware Requirements

- **Fast-TPA attribution**: 1x GPU with sufficient VRAM
  - 7B/8B models: 24GB+ (RTX 3090, A5000, or better)
  - 13B model: 80GB (A100)
  - All models run in fp32 except Qwen3.5-9B (bf16)
- **Detection (TPA-POS, TPA-Pathway, TPA-Stack)**: CPU only, 16GB RAM

## Notes

- All attribution extraction uses the **Fast-TPA** algorithm, which feeds the prompt and complete generated response to the model once under causal masking and batches the remaining attribution operations. Fast-TPA computes the same attributions as the autoregressive scheme (Lemma 1 in the paper).
- Qwen3.5-9B is a hybrid architecture (standard attention + Gated DeltaNet) with 8 attribution sources instead of 7. Its linear-attention layers are incorporated as an additional attribution source so that the contributions still sum to the next-token probability.
- Llama3-8B uses Protocol II (20-fold CV on the test set) instead of Protocol I (fixed train/test split) because it lacks an official training partition.
