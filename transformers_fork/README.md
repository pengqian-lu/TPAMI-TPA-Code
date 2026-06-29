# Transformers Fork for TPA Attribution

Two modified transformers versions are provided, each with TPA attribution hooks added to the model forward pass.

## v4.56.1 — Standard Models (Llama2, Mistral, Llama3, Qwen3-8B)

Install into the standard environment:
```bash
conda activate tpa
pip install transformers==4.56.1
python transformers_fork/patch_transformers.py
```

Modified files:
- `models/llama/modeling_llama.py` — adds `run_tf_attribution` kwarg
- `models/mistral/modeling_mistral.py` — adds `run_tf_attribution` kwarg
- `models/qwen3/modeling_qwen3.py` — adds `run_tf_attribution` kwarg

## v4.57.0.dev0 — Qwen3.5-9B (DeltaNet hybrid architecture)

Requires a separate environment because Qwen3.5 needs a newer transformers version:
```bash
conda activate tpa_qwen35
pip install -e transformers_fork/v4.57.0.dev0-full/
```

Or use sys.path override (no install needed):
```bash
PYTHONPATH=transformers_fork/v4.57.0.dev0-full/:$PYTHONPATH python scripts/run_attribution.py --model qwen35_9b ...
```

Modified file:
- `models/qwen3_5/modeling_qwen3_5.py` — adds `run_attribution` kwarg + 8th source (linear_contrib)

## Full Fork vs Patch Files

- `v4.56.1-full/` and `v4.57.0.dev0-full/` — Complete transformers packages with TPA modifications. Use `pip install -e` or PYTHONPATH.
- `v4.56.1/models/` — Only the modified modeling files. Use with `patch_transformers.py` to patch an existing installation.
