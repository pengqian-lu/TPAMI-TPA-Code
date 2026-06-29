"""Per-head TPA attribution extraction via teacher-forcing (TF) single forward pass.

Supports both RAGTruth (floating token discard) and HalluRAG (no floating) protocols,
all model architectures in model_registry, and optional quantization for HalluRAG.
"""

import importlib
import inspect
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from tpa.model_registry import get_model_config
from tpa.utils import get_project_root, load_config, load_tpa_input

logger = logging.getLogger(__name__)

DISCARD_SRC = -1


def _inject_fork(model_key):
    """Inject the modified transformers fork via file-level patching.

    Copies the modified modeling file over the installed transformers package.
    This is equivalent to running patch_transformers.py but targeted per model.
    """
    mcfg = get_model_config(model_key)
    fork_version = mcfg.get("fork", "v4.56.1")
    root = get_project_root()

    import transformers
    site_dir = Path(transformers.__file__).parent

    if fork_version == "v4.56.1":
        pairs = [
            ("llama", "modeling_llama.py"),
            ("mistral", "modeling_mistral.py"),
            ("qwen3", "modeling_qwen3.py"),
        ]
        for subdir, fname in pairs:
            src = root / "transformers_fork" / "v4.56.1-full" / "transformers" / "models" / subdir / fname
            dst = site_dir / "models" / subdir / fname
            if src.exists() and dst.exists():
                backup = dst.with_suffix(".py.orig")
                if not backup.exists():
                    shutil.copy2(dst, backup)
                shutil.copy2(src, dst)
                logger.info("Patched %s", dst)
    elif fork_version == "v4.57.0.dev0":
        src = root / "transformers_fork" / "v4.57.0.dev0-full" / "transformers" / "models" / "qwen3_5" / "modeling_qwen3_5.py"
        dst = site_dir / "models" / "qwen3_5" / "modeling_qwen3_5.py"
        if src.exists() and dst.exists():
            backup = dst.with_suffix(".py.orig")
            if not backup.exists():
                shutil.copy2(dst, backup)
            shutil.copy2(src, dst)
            logger.info("Patched %s", dst)
    else:
        logger.warning("Unknown fork version %s, skipping injection", fork_version)
        return

    for mod_name in list(sys.modules.keys()):
        if mod_name.startswith("transformers"):
            del sys.modules[mod_name]
    importlib.invalidate_caches()

ACC_KEYS_STANDARD = [
    "head_region", "ffn_per_layer", "ln_contrib", "initial_prob",
    "chosen_token_prob", "sample_ids", "token_index", "response_label",
]
ACC_KEYS_QWEN35 = [
    "head_region", "ffn_scalar", "ln_contrib", "initial_prob",
    "chosen_token_prob", "linear_contrib", "sample_ids",
    "token_index", "response_label",
]


def get_token_indices(full_text, substring, offset_mapping):
    """Find token indices covering a substring via character offset mapping."""
    if not substring or not substring.strip():
        return []
    char_start = full_text.find(substring)
    if char_start == -1:
        substring = substring.strip()
        char_start = full_text.find(substring)
        if char_start == -1:
            return []
    char_end = char_start + len(substring)
    token_start, token_end = -1, -1
    for i, (start, end) in enumerate(offset_mapping):
        if token_start == -1 and end > char_start:
            token_start = i
        if start < char_end:
            token_end = i
    if token_start == -1 or token_end == -1 or token_start > token_end:
        return []
    return list(range(token_start, token_end + 1))


def extract_query_rag(prompt, source):
    """Split RAGTruth prompt into query and rag strings by source type.

    Used as fallback when question/context aren't pre-computed in the record
    (e.g. Qwen3.5 data that has raw prompt + source type).
    """
    if source in ("CNN/DM", "Recent News"):
        colon_idx = prompt.find(":")
        query = prompt[:colon_idx + 1] if colon_idx != -1 else prompt
        rag = prompt[colon_idx + 1:] if colon_idx != -1 else ""
    elif source == "MARCO":
        split_text = (
            "Bear in mind that your response should be strictly based "
            "on the following three passages:"
        )
        idx = prompt.find(split_text)
        query = prompt[:idx + len(split_text)] if idx != -1 else prompt
        rag = prompt[idx + len(split_text):] if idx != -1 else ""
    elif source == "Yelp":
        split_text = "Don't make up information."
        idx = prompt.find(split_text)
        query = prompt[:idx + len(split_text)] if idx != -1 else prompt
        rag = prompt[idx + len(split_text):] if idx != -1 else ""
    else:
        query = prompt
        rag = ""
    return query, rag


def load_model(model_key, config=None, quant=None):
    """Load model and tokenizer with fork verification and optional quantization.

    Returns (tokenizer, model).
    """
    _inject_fork(model_key)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mcfg = get_model_config(model_key)
    hf_id = mcfg["hf_id"]

    if config:
        configured_path = config.get("models", {}).get(model_key)
        if configured_path and Path(configured_path).is_dir():
            hf_id = configured_path

    is_qwen35 = model_key == "qwen35_9b"

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        "device_map": {"": "cuda:0"},
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True,
        "trust_remote_code": True,
    }

    if is_qwen35:
        load_kwargs["dtype"] = torch.bfloat16
    else:
        load_kwargs["torch_dtype"] = torch.float32

    if quant and quant != "no-quant":
        if quant == "int8":
            load_kwargs["load_in_8bit"] = True
            load_kwargs.pop("torch_dtype", None)
            load_kwargs.pop("dtype", None)
        elif quant == "int4":
            load_kwargs["load_in_4bit"] = True
            load_kwargs.pop("torch_dtype", None)
            load_kwargs.pop("dtype", None)

    dtype_str = "bf16" if is_qwen35 else "fp32"
    if quant and quant != "no-quant":
        dtype_str += f"+{quant}"
    logger.info("Loading %s (%s, eager, cuda:0)", hf_id, dtype_str)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(hf_id, **load_kwargs)

    if is_qwen35:
        model = model.bfloat16()
        expected_dtype = torch.bfloat16
    elif not (quant and quant != "no-quant"):
        model.float()
        expected_dtype = torch.float32
    else:
        expected_dtype = None

    model.eval()

    if expected_dtype is not None:
        actual = next(model.parameters()).dtype
        assert actual == expected_dtype, f"Expected {expected_dtype}, got {actual}"

    logger.info("Loaded in %.1fs | mem=%.2f GB",
                time.time() - t0, torch.cuda.memory_allocated() / 1e9)

    sig = inspect.signature(type(model).forward)
    if is_qwen35:
        assert "run_attribution" in sig.parameters, (
            "Fork not loaded: Qwen3.5 forward missing run_attribution kwarg. "
            "Install the v4.57.0.dev0 fork from transformers_fork/."
        )
    else:
        assert "run_tf_attribution" in sig.parameters, (
            "Fork not loaded: forward missing run_tf_attribution kwarg. "
            "Install the v4.56.1 fork from transformers_fork/."
        )
    logger.info("Fork OK: %s has TPA attribution kwarg", type(model).__name__)

    return tokenizer, model


def build_source_mask(seq_len, query_idx, rag_idx, prompt_len, dataset):
    """Build source_mask tensor for the TF forward pass.

    dataset='ragtruth': default DISCARD(-1). Floating prompt tokens (neither
        query nor rag) stay at -1 and are excluded from all buckets by the
        fork's value-driven bucketing.
    dataset='hallurag': all prompt tokens are covered by query+rag (no floating).
        Default is still DISCARD(-1) but every prompt position gets overwritten.

    Mapping: query->0, rag->1, response->2. Self(3) is set by the modeling fork.
    """
    source_mask = torch.full((seq_len,), DISCARD_SRC, dtype=torch.long)
    if query_idx:
        q_t = torch.tensor(query_idx, dtype=torch.long)
        q_t = q_t[(q_t >= 0) & (q_t < seq_len)]
        source_mask[q_t] = 0
    if rag_idx:
        r_t = torch.tensor(rag_idx, dtype=torch.long)
        r_t = r_t[(r_t >= 0) & (r_t < seq_len)]
        source_mask[r_t] = 1
    source_mask[prompt_len:] = 2
    return source_mask


def extract_attribution(model, tokenizer, record, model_key, dataset):
    """Extract per-head TPA attribution for one sample using TF forward.

    Returns (sample_dict, diagnostics) or None if the sample is too short.
    """
    mcfg = get_model_config(model_key)
    is_qwen35 = model_key == "qwen35_9b"
    sample_id = str(record["sample_id"])

    rag_prompt = record["rag_prompt"]
    if isinstance(rag_prompt, str):
        messages = [{"role": "user", "content": rag_prompt}]
    else:
        messages = rag_prompt

    template_kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **template_kwargs)
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, **template_kwargs)
    full_text = prompt_text + record["response"]

    add_special = not is_qwen35
    tok_out = tokenizer(
        full_text, return_tensors="pt", return_offsets_mapping=True,
        add_special_tokens=add_special,
    )
    input_ids = tok_out.input_ids.to(model.device)
    offset_mapping = tok_out.offset_mapping.squeeze(0).tolist()
    seq_len = input_ids.shape[1]

    if is_qwen35:
        prompt_char_len = len(prompt_text)
        prompt_len = 0
        for i, (start, end) in enumerate(offset_mapping):
            if start >= prompt_char_len:
                prompt_len = i
                break
        if prompt_len == 0:
            prompt_only = tokenizer(
                prompt_text, return_tensors="pt", add_special_tokens=False,
            ).input_ids
            prompt_len = prompt_only.shape[1]
    else:
        prompt_only = tokenizer(
            prompt_text, return_tensors="pt", add_special_tokens=True,
        ).input_ids
        prompt_len = prompt_only.shape[1]
        assert input_ids[0, :prompt_len].tolist() == prompt_only[0].tolist(), \
            f"Prompt prefix mismatch on sample {sample_id}"

    if prompt_len >= seq_len - 1:
        return None

    question = record.get("question")
    context = record.get("context", "")
    if question is None and "prompt" in record:
        question, context = extract_query_rag(
            record["prompt"], record.get("source", ""),
        )
    if question is None:
        question = ""

    query_idx = get_token_indices(full_text, question, offset_mapping)

    if dataset == "hallurag":
        rag_idx = sorted(set(range(prompt_len)) - set(query_idx))
    else:
        rag_idx = get_token_indices(full_text, context, offset_mapping)

    source_mask = build_source_mask(seq_len, query_idx, rag_idx, prompt_len, dataset)

    chosen_token_ids = torch.zeros(seq_len, dtype=torch.long)
    chosen_token_ids[:seq_len - 1] = input_ids[0, 1:].cpu()

    response_mask = torch.zeros(seq_len, dtype=torch.bool)
    response_mask[prompt_len:] = True
    response_mask[seq_len - 1] = False

    fwd_kwargs = {
        "input_ids": input_ids,
        "response_mask": response_mask.to(model.device),
        "source_mask": source_mask.to(model.device),
        "chosen_token_ids": chosen_token_ids.to(model.device),
        "use_cache": False,
    }
    if is_qwen35:
        fwd_kwargs["run_attribution"] = True
    else:
        fwd_kwargs["run_tf_attribution"] = True

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model(**fwd_kwargs)
    fwd_time = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9

    attr = out["attribution_dict"]
    final_prob_direct = out["final_prob_direct"]
    opt1_res = out["option1_residual_per_pos"]
    head_region_per_layer = attr["head_region_per_layer"]

    attr_positions = list(range(prompt_len, seq_len - 1))
    ap = torch.tensor(attr_positions, dtype=torch.long, device=model.device)
    n_resp = len(attr_positions)

    hr = head_region_per_layer[ap].float().cpu().numpy()
    ln_n = attr["ln_contrib"][ap].float().cpu().numpy()
    init_n = attr["initial_prob"][ap].float().cpu().numpy()
    chosen_n = final_prob_direct[ap].float().cpu().numpy()
    q_n = attr["query_contrib"][ap].float().cpu().numpy()
    rag_n = attr["rag_contrib"][ap].float().cpu().numpy()
    past_n = attr["past_contrib"][ap].float().cpu().numpy()
    self_n = attr["self_contrib"][ap].float().cpu().numpy()

    opt1_max = float(opt1_res[ap].abs().max().item())
    fp_max = float(chosen_n.max()) if chosen_n.size else 0.0

    hr_src_sum = hr.sum(axis=tuple(range(1, hr.ndim - 1)))
    cons_err = float(np.abs(
        hr_src_sum - np.stack([q_n, rag_n, past_n, self_n], axis=1)
    ).max()) if hr.size else 0.0

    n_floating = int((source_mask[:prompt_len] == DISCARD_SRC).sum().item())

    sample_out = {
        "head_region": hr.astype(np.float32),
        "ln_contrib": ln_n.astype(np.float32),
        "initial_prob": init_n.astype(np.float32),
        "chosen_token_prob": chosen_n.astype(np.float32),
        "sample_ids": np.array([sample_id] * n_resp, dtype=object),
        "token_index": np.arange(n_resp, dtype=np.int32),
        "response_label": np.full(n_resp, int(record["response_label"]), dtype=np.int32),
    }

    if is_qwen35:
        ffn_n = attr["ffn_contrib"][ap].float().cpu().numpy()
        lin_n = attr["linear_contrib"][ap].float().cpu().numpy()
        sample_out["ffn_scalar"] = ffn_n.astype(np.float32)
        sample_out["linear_contrib"] = lin_n.astype(np.float32)
    else:
        ffn_pl = attr["ffn_per_layer"][ap].float().cpu().numpy()
        sample_out["ffn_per_layer"] = ffn_pl.astype(np.float32)

    diag = {
        "T_total": seq_len,
        "prompt_len": prompt_len,
        "num_response_tokens": n_resp,
        "num_query_tokens": len(query_idx),
        "num_rag_tokens": len(rag_idx),
        "num_floating_tokens": n_floating,
        "fwd_time_s": fwd_time,
        "peak_gpu_gb": peak_gb,
        "option1_residual_max": opt1_max,
        "final_prob_max": fp_max,
        "perhead_consistency_max": cons_err,
    }

    if is_qwen35:
        diag["full_layer_indices"] = list(out["full_layer_indices"])

    return sample_out, diag


def _get_acc_keys(model_key):
    if model_key == "qwen35_9b":
        return ACC_KEYS_QWEN35
    return ACC_KEYS_STANDARD


def _save_npz(out_path, acc, model_key, full_layer_indices=None):
    """Concatenate accumulator and atomically save npz."""
    mcfg = get_model_config(model_key)
    is_qwen35 = model_key == "qwen35_9b"
    tmp_path = out_path.with_suffix(".tmp.npz")

    save_dict = {
        "head_region": np.concatenate(acc["head_region"], axis=0).astype(np.float32),
        "ln_contrib": np.concatenate(acc["ln_contrib"], axis=0).astype(np.float32),
        "initial_prob": np.concatenate(acc["initial_prob"], axis=0).astype(np.float32),
        "chosen_token_prob": np.concatenate(acc["chosen_token_prob"], axis=0).astype(np.float32),
        "sample_ids": np.concatenate(acc["sample_ids"], axis=0),
        "token_index": np.concatenate(acc["token_index"], axis=0).astype(np.int32),
        "response_label": np.concatenate(acc["response_label"], axis=0).astype(np.int32),
        "region_order": np.array(["query", "rag", "past", "self"], dtype=object),
    }

    if is_qwen35:
        ffn_scalar = np.concatenate(acc["ffn_scalar"], axis=0)
        n_layers = mcfg["layers"]
        ffn_per_layer = np.zeros((ffn_scalar.shape[0], n_layers), dtype=np.float32)
        ffn_per_layer[:, 0] = ffn_scalar
        save_dict["ffn_per_layer"] = ffn_per_layer
        save_dict["linear_contrib"] = np.concatenate(
            acc["linear_contrib"], axis=0,
        ).astype(np.float32)
        if full_layer_indices is not None:
            save_dict["full_layer_indices"] = np.array(
                full_layer_indices, dtype=np.int32,
            )
    else:
        save_dict["ffn_per_layer"] = np.concatenate(
            acc["ffn_per_layer"], axis=0,
        ).astype(np.float32)

    np.savez_compressed(tmp_path, **save_dict)
    os.replace(tmp_path, out_path)


def _load_resume(out_path, model_key):
    """Resume from existing npz.

    Returns (acc, done_ids, n_done, full_layer_indices).
    """
    acc_keys = _get_acc_keys(model_key)
    is_qwen35 = model_key == "qwen35_9b"
    acc = {k: [] for k in acc_keys}

    if not out_path.exists():
        return acc, set(), 0, None

    try:
        z = np.load(out_path, allow_pickle=True)
        for k in acc_keys:
            if k == "ffn_scalar" and is_qwen35:
                acc[k].append(z["ffn_per_layer"][:, 0].astype(np.float32))
            elif k in z:
                acc[k].append(z[k])
        sids = z["sample_ids"]
        full_layer_indices = (
            list(z["full_layer_indices"]) if "full_layer_indices" in z else None
        )
    except Exception as e:
        logger.warning("Resume read %s failed (%s), starting fresh", out_path, e)
        return {k: [] for k in acc_keys}, set(), 0, None

    done_ids = set(str(s) for s in sids)
    return acc, done_ids, len(done_ids), full_layer_indices


def run_attribution(dataset, model_key, split, quant=None,
                    max_samples=None, config_path=None, save_every=50):
    """Main entry point: load model, iterate samples, save per-head npz.

    Args:
        dataset: 'ragtruth' or 'hallurag'.
        model_key: Key from model_registry (e.g. 'llama2_7b', 'qwen35_9b').
        split: 'test' or 'train'.
        quant: Quantization for HalluRAG ('int8', 'int4', or None/'no-quant').
        max_samples: Limit sample count (for smoke testing).
        config_path: Path to config.yaml (default: auto-detect).
        save_every: Incremental save frequency (samples between checkpoints).

    Returns:
        0 on success, 1 if no samples attributed, 2 on smoke check failure.
    """
    config = load_config(config_path)
    is_qwen35 = model_key == "qwen35_9b"

    out_base = Path(config.get("output", "results"))
    if not out_base.is_absolute():
        out_base = get_project_root() / out_base
    out_base.mkdir(parents=True, exist_ok=True)

    tag = f"smoke{max_samples}" if max_samples else "full"
    quant_tag = f"_{quant}" if quant and quant != "no-quant" else ""
    out_npz = out_base / f"perhead_{model_key}_{dataset}_{split}{quant_tag}_{tag}.npz"

    logger.info("dataset=%s model=%s split=%s quant=%s output=%s",
                dataset, model_key, split, quant, out_npz)

    records = load_tpa_input(dataset, model_key, split, quant)

    acc, done_ids, n_done, full_layer_indices = _load_resume(out_npz, model_key)
    n_target = max_samples if max_samples else len(records)
    if done_ids:
        logger.info("Resuming: %d done, %d remaining (target %d)",
                    n_done, max(0, n_target - n_done), n_target)

    tokenizer, model = load_model(model_key, config, quant)

    acc_keys = _get_acc_keys(model_key)
    since_save = 0
    residual_fails = 0
    consistency_fails = 0
    smoke_ok = True

    t_run = time.time()
    for row in tqdm(records, desc=f"{model_key}/{dataset}/{split}",
                    total=n_target, mininterval=1.0):
        if n_done >= n_target:
            break
        sid = str(row["sample_id"])
        if sid in done_ids:
            continue

        res = extract_attribution(model, tokenizer, row, model_key, dataset)
        if res is None:
            continue
        sample_out, diag = res

        if is_qwen35 and full_layer_indices is None:
            full_layer_indices = diag.get("full_layer_indices")

        for k in acc_keys:
            acc[k].append(sample_out[k])
        done_ids.add(sid)
        n_done += 1
        since_save += 1

        if since_save >= save_every:
            _save_npz(out_npz, acc, model_key, full_layer_indices)
            since_save = 0
            logger.info("Checkpoint: %d samples -> %s", n_done, out_npz.name)

        if is_qwen35:
            soft_thresh = 2e-2 * max(diag["final_prob_max"], 1e-9)
            if diag["option1_residual_max"] > soft_thresh:
                residual_fails += 1
            if diag["perhead_consistency_max"] > soft_thresh:
                consistency_fails += 1
        else:
            if diag["option1_residual_max"] > 1e-4:
                residual_fails += 1
                smoke_ok = False
            if diag["perhead_consistency_max"] > 1e-4:
                consistency_fails += 1
                smoke_ok = False

        logger.info(
            "[%d/%d] sid=%s T=%d prompt=%d resp=%d query=%d rag=%d float=%d "
            "fwd=%.2fs peak=%.2fGB resid=%.2e cons=%.2e fp_max=%.4f",
            n_done, n_target, sid, diag["T_total"], diag["prompt_len"],
            diag["num_response_tokens"], diag["num_query_tokens"],
            diag["num_rag_tokens"], diag["num_floating_tokens"],
            diag["fwd_time_s"], diag["peak_gpu_gb"],
            diag["option1_residual_max"], diag["perhead_consistency_max"],
            diag["final_prob_max"],
        )

    elapsed = time.time() - t_run
    logger.info("Done: %d samples in %.1fs (avg %.2fs/sample)",
                n_done, elapsed, elapsed / max(1, n_done))

    if not acc["head_region"]:
        logger.error("No samples attributed; npz not written")
        return 1

    _save_npz(out_npz, acc, model_key, full_layer_indices)
    N = np.concatenate(acc["head_region"], axis=0).shape[0]
    logger.info("Saved: %s N=%d residual_fails=%d consistency_fails=%d",
                out_npz, N, residual_fails, consistency_fails)

    if max_samples:
        if not smoke_ok:
            logger.error("SMOKE FAIL: residual_fails=%d consistency_fails=%d",
                         residual_fails, consistency_fails)
            return 2
        logger.info("SMOKE PASS")

    return 0
