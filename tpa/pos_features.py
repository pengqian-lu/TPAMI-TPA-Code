"""POS feature aggregation: per-head attribution npz -> source x POS feature vectors.

Takes per-head attribution output and aggregates into source x POS features
for the TPA-POS hallucination detector.

Feature layout: (n_sources x 18 UPOS tags) flattened.
  - 7 sources (standard models): 126 dimensions
  - 8 sources (Qwen3.5, adds linear_contrib): 144 dimensions
"""

import logging
from collections import Counter
from pathlib import Path

import numpy as np
import spacy
from tqdm import tqdm
from transformers import AutoTokenizer

from tpa.model_registry import get_model_config, get_n_sources
from tpa.utils import get_project_root, load_config, load_tpa_input, save_npz

logger = logging.getLogger(__name__)

UPOS_TAGS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB",
    "X", "SPACE",
]

SOURCES_7 = [
    "initial_prob", "ln_contrib", "ffn_contrib",
    "query_contrib", "rag_contrib", "past_contrib", "self_contrib",
]

SOURCES_8 = SOURCES_7 + ["linear_contrib"]

_ACL_PUNCT = set(".?!,;:\"'()[]{}-")


def get_sources(model_key):
    """Return the ordered list of source names for the given model."""
    return SOURCES_8 if get_n_sources(model_key) == 8 else SOURCES_7


def _model_family(model_key):
    if model_key == "qwen35_9b":
        return "qwen35"
    if model_key == "qwen3_8b":
        return "qwen3"
    return "llama"


def load_npz_token_scalars(npz_path, n_sources):
    """Load per-head npz and collapse to per-token source scalars.

    head_region is summed over (layer, head) axes into 4 attention scalars.
    ffn_per_layer is summed over the layer axis into 1 scalar.
    ln_contrib, initial_prob are already scalars.
    linear_contrib (8th source, Qwen3.5 only) is already a scalar.

    Returns:
        src_all: (N_tok, n_sources) float64
        sid_arr: (N_tok,) str array of sample IDs
        token_index: (N_tok,) int array
    """
    d = np.load(npz_path, allow_pickle=True)
    hr = d["head_region"]
    attn4 = hr.sum(axis=(1, 2)).astype(np.float64)
    del hr
    ffn_scalar = d["ffn_per_layer"].sum(axis=1).astype(np.float64)
    init = d["initial_prob"].astype(np.float64)
    ln = d["ln_contrib"].astype(np.float64)

    parts = [init, ln, ffn_scalar,
             attn4[:, 0], attn4[:, 1], attn4[:, 2], attn4[:, 3]]
    if n_sources == 8:
        parts.append(d["linear_contrib"].astype(np.float64))

    src_all = np.stack(parts, axis=1)
    sid_arr = np.array([str(s) for s in d["sample_ids"]])
    token_index = np.asarray(d["token_index"])
    return src_all, sid_arr, token_index


def build_npz_index(sid_arr, token_index):
    """Group token rows by sample_id, sorted by token_index within each group."""
    index = {}
    for u in dict.fromkeys(sid_arr):
        rows = np.nonzero(sid_arr == u)[0]
        rows = rows[np.argsort(token_index[rows])]
        index[u] = rows
    return index


def _build_prompt_text(record, tokenizer, model_key):
    """Build prompt text string using the model-appropriate chat template."""
    family = _model_family(model_key)
    if family == "llama":
        return tokenizer.apply_chat_template(
            record["rag_prompt"], tokenize=False, add_generation_prompt=True)
    prompt = record.get("prompt", record.get("task_prompt", ""))
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)


def response_token_spans(record, tokenizer, model_key):
    """Compute char spans of response-segment tokens relative to response text.

    Shift-1 alignment: npz row i predicts response token i+1,
    so expected npz rows = len(returned spans) - 1.

    Tokenization details per model family:
      - llama (Llama2, Mistral, Llama3): apply_chat_template(rag_prompt),
        add_special_tokens=True, prompt_len via token count.
      - qwen3 (Qwen3-8B): messages from prompt string, enable_thinking=False,
        add_special_tokens=True, prompt_len via offset scan.
      - qwen35 (Qwen3.5-9B): same as qwen3 but add_special_tokens=False
        (chat template already includes BOS).

    Returns:
        spans: list of (start, end) char offsets relative to response text
        resp_ids: list of token IDs for the response segment
    """
    response = record["response"]
    prompt_text = _build_prompt_text(record, tokenizer, model_key)
    full_text = prompt_text + response
    family = _model_family(model_key)
    add_special = (family != "qwen35")

    enc = tokenizer(full_text, return_offsets_mapping=True,
                    add_special_tokens=add_special)
    offsets = enc["offset_mapping"]
    input_ids = enc["input_ids"]
    prompt_char_len = len(prompt_text)

    if family == "llama":
        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        prompt_len = len(prompt_ids)
    else:
        prompt_len = 0
        for i, (s, _e) in enumerate(offsets):
            if s >= prompt_char_len:
                prompt_len = i
                break
        if prompt_len == 0:
            prompt_len = len(
                tokenizer(prompt_text, add_special_tokens=add_special)["input_ids"])

    if prompt_len >= len(offsets):
        return [], []
    spans = [(s - prompt_char_len, e - prompt_char_len)
             for (s, e) in offsets[prompt_len:]]
    resp_ids = list(input_ids[prompt_len:])
    return spans, resp_ids


def tokens_to_pos(token_spans, response_text, nlp):
    """Assign a UPOS tag to each token via maximum-overlap matching with spaCy words.

    For each sub-word token span, finds the spaCy word with the largest character
    overlap and inherits its POS tag.

    Fallbacks when no spaCy word overlaps:
      - whitespace-only token -> SPACE
      - all-punctuation token -> PUNCT
      - otherwise -> X
    Tags not in the 18 standard UPOS set are mapped to X.
    """
    doc = nlp(response_text)
    words = [(w.idx, w.idx + len(w.text), w.pos_) for w in doc]
    out = []
    for (s, e) in token_spans:
        if e <= s:
            out.append("SPACE")
            continue
        best_pos = "X"
        max_overlap = 0
        for (ws, we, wpos) in words:
            overlap = max(0, min(e, we) - max(s, ws))
            if overlap > max_overlap:
                max_overlap = overlap
                best_pos = wpos
        if max_overlap == 0:
            tok_text = response_text[s:e]
            if tok_text.strip() == "":
                best_pos = "SPACE"
            elif tok_text.strip() and all(c in _ACL_PUNCT for c in tok_text.strip()):
                best_pos = "PUNCT"
        if best_pos not in UPOS_TAGS:
            best_pos = "X"
        out.append(best_pos)
    return out


def _get_sample_id(record):
    return str(record.get("sample_id", record.get("source_id", "")))


def _get_label(record):
    label = record.get("label", record.get("response_label"))
    if label is not None:
        return int(label)
    labels = record.get("labels", [])
    return 0 if not labels else 1


def _find_npz(output_dir, dataset, model_key, split, quant):
    """Search for per-head attribution npz using common naming conventions."""
    stems = []
    if quant:
        stems.append(f"perhead_{model_key}_{dataset}_{split}_{quant}_full")
        stems.append(f"perhead_{model_key}_{dataset}_{split}_{quant}")
    stems.append(f"perhead_{model_key}_{dataset}_{split}_full")
    stems.append(f"perhead_{model_key}_{dataset}_{split}")
    for stem in stems:
        p = output_dir / f"{stem}.npz"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No per-head npz found in {output_dir}. Tried: "
        + ", ".join(f"{s}.npz" for s in stems))


def aggregate_pos_features(dataset, model_key, split, quant=None,
                           config_path=None, max_samples=None,
                           npz_path=None, output_path=None):
    """Aggregate per-head attribution into source x POS feature vectors.

    Loads per-head attribution npz (from the attribution step), tokenizes each
    response to recover sub-word char spans, assigns UPOS tags via spaCy
    maximum-overlap matching, and computes the per-POS-tag mean of each source
    contribution across all tokens in a response.

    Args:
        dataset: dataset name (e.g. "ragtruth", "hallurag")
        model_key: model registry key (e.g. "llama2_7b", "qwen35_9b")
        split: "train" or "test"
        quant: quantization level for HalluRAG (e.g. "int8"), None for RAGTruth
        config_path: path to config.yaml, None uses default
        max_samples: process only first N samples (for smoke testing)
        npz_path: explicit path to per-head attribution npz (auto-detected if None)
        output_path: explicit output path (auto-generated if None)

    Returns:
        Path to the saved feature npz containing:
          X: (N_samples, n_sources * 18) float32
          y: (N_samples,) int32 labels
          sample_ids: (N_samples,) object array
          pos_tags: (18,) the UPOS tag names
          sources: (n_sources,) the source names
    """
    cfg = load_config(config_path)
    root = get_project_root()
    output_dir = Path(cfg["output"])
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    n_sources = get_n_sources(model_key)
    sources = get_sources(model_key)
    model_cfg = get_model_config(model_key)

    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["hf_id"], trust_remote_code=True)
    assert tokenizer.is_fast, "Fast tokenizer required for offset_mapping"

    if npz_path is None:
        npz_path = _find_npz(output_dir, dataset, model_key, split, quant)
    npz_path = Path(npz_path)

    logger.info("Loading per-head npz: %s", npz_path)
    src_all, sid_arr, token_index = load_npz_token_scalars(npz_path, n_sources)
    npz_index = build_npz_index(sid_arr, token_index)
    logger.info("  %d samples in npz, shape=%s", len(npz_index), src_all.shape)

    records = load_tpa_input(dataset, model_key, split, quant)
    if max_samples and max_samples > 0:
        records = records[:max_samples]
    logger.info("Loaded %d records (%s/%s/%s)", len(records), dataset, model_key, split)

    X_rows, y_rows, ids = [], [], []
    tag_counts = Counter()
    missing_npz = 0
    skipped_mismatch = 0

    for record in tqdm(records, desc=f"POS-agg {model_key}/{split}"):
        sid = _get_sample_id(record)
        if sid not in npz_index:
            missing_npz += 1
            continue
        n_npz = len(npz_index[sid])

        spans, resp_ids = response_token_spans(record, tokenizer, model_key)
        expected_rows = max(len(spans) - 1, 0)
        if expected_rows != n_npz:
            skipped_mismatch += 1
            if skipped_mismatch <= 5:
                logger.warning(
                    "sid=%s alignment mismatch: %d spans, expected %d npz rows, got %d",
                    sid, len(spans), expected_rows, n_npz)
            continue

        # Shift-1: npz row i predicts response token i+1 (the TARGET token).
        # Discard first span, take spans[1:n_npz+1] for the target tokens.
        npz_spans = spans[1:n_npz + 1]

        # Content validation: spot-check target token decode vs response substring
        if n_npz > 0:
            for ci in sorted({0, n_npz // 2, n_npz - 1}):
                s, e = npz_spans[ci]
                got = record["response"][s:e].strip()
                expected = tokenizer.decode([resp_ids[ci + 1]]).strip()
                if "�" in expected or "�" in got:
                    continue
                if got != expected:
                    raise RuntimeError(
                        f"POS alignment check failed sid={sid} row={ci}: "
                        f"span={got!r} != decode={expected!r}")

        pos_tags = tokens_to_pos(npz_spans, record["response"], nlp)
        src_vals = src_all[npz_index[sid]]

        feat_sum = np.zeros((n_sources, len(UPOS_TAGS)), dtype=np.float64)
        feat_cnt = np.zeros((len(UPOS_TAGS),), dtype=np.int64)
        for i in range(n_npz):
            j = UPOS_TAGS.index(pos_tags[i])
            feat_sum[:, j] += src_vals[i]
            feat_cnt[j] += 1
            tag_counts[pos_tags[i]] += 1

        denom = np.maximum(feat_cnt, 1)[None, :]
        feat_mean = feat_sum / denom
        feat_mean[:, feat_cnt == 0] = 0.0
        X_rows.append(feat_mean.reshape(-1).astype(np.float32))
        y_rows.append(_get_label(record))
        ids.append(sid)

    n_total = len(records)
    if missing_npz:
        logger.warning("%d/%d samples in records but missing from npz", missing_npz, n_total)
    if skipped_mismatch:
        ratio = skipped_mismatch / max(n_total, 1)
        logger.warning("%d/%d (%.1f%%) skipped due to alignment mismatch",
                       skipped_mismatch, n_total, ratio * 100)
        if ratio > 0.1:
            raise RuntimeError(
                f"Alignment failure rate {ratio:.1%} > 10%: "
                f"tokenization likely inconsistent with attribution extraction")

    if not X_rows:
        raise RuntimeError("No samples produced features. Check npz and record alignment.")

    X = np.stack(X_rows, axis=0)
    y = np.array(y_rows, dtype=np.int32)
    sample_ids = np.array(ids, dtype=object)
    assert not np.isnan(X).any() and not np.isinf(X).any(), "Feature matrix contains NaN/Inf"

    if output_path is None:
        q_suffix = f"_{quant}" if quant else ""
        output_path = output_dir / f"features_{dataset}_{model_key}_{split}{q_suffix}_pos.npz"
    output_path = Path(output_path)

    save_npz(output_path, X=X, y=y, sample_ids=sample_ids,
             pos_tags=np.array(UPOS_TAGS, dtype=object),
             sources=np.array(sources, dtype=object))

    logger.info("Saved %s: X=%s positive=%d/%d",
                output_path, X.shape, int(y.sum()), len(y))
    return output_path
