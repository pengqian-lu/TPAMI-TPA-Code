"""TPA-Head detector: L2 LogisticRegression on per-head attribution features.

Feature: head_region flattened [4*L*H] + ffn_per_layer [L] + initial_prob [1] + ln_contrib [1]
         = 4LH + L + 2 dimensions per response (token-mean aggregation).
         Qwen3.5: 8 full-attn layers x 16 heads x 4 sources + 32 FFN layers + 2 = 546 (+1 linear_contrib = 547).

Protocols:
  I  — fixed train/test split, L2-LR with GridSearchCV over C, 5 seeds.
  II — 20-fold CV on test only (Llama3-8B).

HalluRAG: per-quant Protocol I, report cross-quant mean +/- std.
"""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tpa.model_registry import get_hallurag_quants, get_model_config, RAGTRUTH_MODELS, HALLURAG_MODELS
from tpa.utils import get_project_root, load_config

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

SEEDS = [0, 1, 2, 3, 4]

L2_CS_DEFAULT = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
L2_CS_QWEN35 = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]

PROTOCOL_II_MODELS = {"llama3_8b"}
P2_OUTER_SEEDS = [1, 2, 3, 4, 5]
P2_N_SPLITS = 20
P2_ENSEMBLE_SIZE = 5


def _model_slug(model_key):
    slug_map = {
        "llama2_7b": "llama2_7b_chat",
        "llama2_13b": "llama2_13b_chat",
        "mistral_7b_v01": "mistral_7b_v01",
        "mistral_7b_v02": "mistral_7b_v02",
        "llama3_8b": "llama3_8b",
        "qwen3_8b": "qwen3_8b",
        "qwen35_9b": "qwen3_5",
    }
    return slug_map.get(model_key, model_key)


def _get_Cs(model_key):
    if model_key == "qwen35_9b":
        return L2_CS_QWEN35
    return L2_CS_DEFAULT


def _head_npz_path(data_dir, dataset, model_key, split, quant=None):
    slug = _model_slug(model_key)
    if dataset == "ragtruth":
        if model_key == "qwen35_9b":
            return data_dir / f"perhead_nonorm_qwen3_5_9b_ragtruth_{split}.npz"
        f_full = data_dir / f"perhead_{slug}_ragtruth_{split}_full.npz"
        if f_full.exists():
            return f_full
        return data_dir / f"perhead_{slug}_ragtruth_{split}.npz"
    else:
        return data_dir / f"attribution_perhead_hallurag_{slug}_{split}_quant{quant}.npz"


def _extract_features(data_dir, dataset, model_key, split, quant=None):
    """Extract per-response token-mean features from per-head npz.

    Returns (X, y, sample_ids) where X has shape [n_responses, feature_dim].
    """
    path = _head_npz_path(data_dir, dataset, model_key, split, quant)
    d = np.load(path, allow_pickle=True)
    hr = d["head_region"]              # (Ntok, L, H, 4)
    ffn = d["ffn_per_layer"]           # (Ntok, L)
    init = d["initial_prob"].astype(float)
    ln = d["ln_contrib"].astype(float)
    sid = np.array([str(s) for s in d["sample_ids"]])
    lab = d["response_label"].astype(int)
    Ntok, L, H, S = hr.shape
    hr_flat = hr.reshape(Ntok, L * H * S)

    has_linear = (model_key == "qwen35_9b" and "linear_contrib" in d)
    lin = d["linear_contrib"].astype(float) if has_linear else None

    rows, ids, ys = [], [], []
    for u in pd.unique(sid):
        m = sid == u
        parts = [hr_flat[m].mean(0), ffn[m].mean(0), [init[m].mean()], [ln[m].mean()]]
        if has_linear:
            parts.append([lin[m].mean()])
        rows.append(np.concatenate(parts))
        ids.append(u)
        ys.append(int(lab[m][0]))
    return np.asarray(rows, dtype=np.float32), np.asarray(ys, dtype=int), np.asarray(ids)


def _eval_clf(X_tr, y_tr, X_te, y_te, Cs, seed):
    """Train-CV select C, evaluate on test once. Returns (auroc, best_C)."""
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=seed, penalty="l2", solver="liblinear")),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, {"lr__C": Cs}, scoring="roc_auc", cv=cv, n_jobs=1)
    gs.fit(X_tr, y_tr)
    auroc = roc_auc_score(y_te, gs.predict_proba(X_te)[:, 1])
    return float(auroc), gs.best_params_["lr__C"]


def _select_C_on_fold(X_tr_fold, y_tr_fold, Cs, seed):
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=seed, penalty="l2", solver="liblinear")),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, {"lr__C": Cs}, scoring="roc_auc", cv=cv, n_jobs=1)
    gs.fit(X_tr_fold, y_tr_fold)
    return gs.best_params_["lr__C"]


def _run_protocol_i(data_dir, dataset, model_key, quant=None):
    """Protocol I: fixed train/test split.
    RAGTruth: 5 seeds, report mean.
    HalluRAG: single seed=42 (deterministic, cross-quant std only).
    """
    X_tr, y_tr, _ = _extract_features(data_dir, dataset, model_key, "train", quant)
    X_te, y_te, _ = _extract_features(data_dir, dataset, model_key, "test", quant)
    Cs = _get_Cs(model_key)

    seeds = [42] if dataset == "hallurag" else SEEDS
    aucs, best_Cs = [], []
    for seed in seeds:
        a, C = _eval_clf(X_tr, y_tr, X_te, y_te, Cs, seed)
        aucs.append(a)
        best_Cs.append(C)

    return {
        "protocol": "I",
        "mean_AUROC": float(np.mean(aucs)),
        "std_AUROC": float(np.std(aucs, ddof=1)),
        "per_seed_AUROC": [float(x) for x in aucs],
        "best_C_per_seed": [float(c) for c in best_Cs],
        "n_features": int(X_tr.shape[1]),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


def _run_20fold(X_full, y_full, Cs):
    """20-fold CV with ensemble, matching ACL train_kfold_strategy."""
    per_seed_auroc, per_seed_C = [], []
    for outer_seed in P2_OUTER_SEEDS:
        np.random.seed(outer_seed)
        skf = StratifiedKFold(n_splits=P2_N_SPLITS, shuffle=True, random_state=outer_seed)
        all_probs, all_true = [], []
        best_Cs = []
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full)):
            X_tr_fold, y_tr_fold = X_full[train_idx], y_full[train_idx]
            X_te_fold, y_te_fold = X_full[test_idx], y_full[test_idx]
            best_C = _select_C_on_fold(X_tr_fold, y_tr_fold, Cs, outer_seed)
            best_Cs.append(best_C)
            fold_member_probs = []
            for i in range(P2_ENSEMBLE_SIZE):
                member_seed = outer_seed * 10000 + fold_idx * 100 + i
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_tr_fold, y_tr_fold, test_size=0.15,
                    random_state=member_seed, stratify=y_tr_fold)
                pipe = Pipeline([
                    ("sc", StandardScaler()),
                    ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                              random_state=member_seed, penalty="l2",
                                              solver="liblinear", C=best_C)),
                ])
                pipe.fit(X_tr, y_tr)
                fold_member_probs.append(pipe.predict_proba(X_te_fold)[:, 1])
            final_fold_probs = np.mean(np.array(fold_member_probs), axis=0)
            all_probs.extend(final_fold_probs)
            all_true.extend(y_te_fold)
        per_seed_auroc.append(float(roc_auc_score(all_true, all_probs)))
        per_seed_C.append([float(c) for c in best_Cs])
    return per_seed_auroc, per_seed_C


def _run_protocol_ii(data_dir, dataset, model_key, acl_ids_json=None):
    """Protocol II: 20-fold CV on test only (Llama3-8B)."""
    X_all, y_all, id_all = _extract_features(data_dir, dataset, model_key, "test")

    if acl_ids_json is not None:
        acl = json.loads(Path(acl_ids_json).read_text())
        acl_ids = set(acl["source_ids"])
        keep = np.array([s in acl_ids for s in id_all])
        X_full, y_full = X_all[keep], y_all[keep]
    else:
        X_full, y_full = X_all, y_all

    Cs = _get_Cs(model_key)
    aucs, Cs_per_seed = _run_20fold(X_full, y_full, Cs)
    return {
        "protocol": "II(20-fold CV)",
        "mean_AUROC": float(np.mean(aucs)),
        "std_AUROC": float(np.std(aucs, ddof=1)),
        "per_seed_AUROC": [float(x) for x in aucs],
        "best_C_per_seed": Cs_per_seed,
        "n_features": int(X_full.shape[1]),
        "n_samples": int(len(y_full)),
    }


def run_tpa_head(dataset, model_key, split="test", quant=None, config_path=None,
                 acl_ids_json=None):
    """Run TPA-Head detection.

    Args:
        dataset: "ragtruth" or "hallurag"
        model_key: key from model_registry (e.g. "llama2_7b")
        split: ignored for Protocol II models
        quant: quantization level for HalluRAG (e.g. "int8"); None for RAGTruth
        config_path: path to config.yaml (optional)
        acl_ids_json: path to ACL 447 id json for Protocol II (optional)

    Returns:
        dict with auroc, best_C, etc.
        For HalluRAG, returns cross-quant aggregated results.
    """
    cfg = load_config(config_path)
    data_dir = Path(cfg["data"][dataset])
    if not data_dir.is_absolute():
        data_dir = get_project_root() / data_dir

    if dataset == "hallurag":
        quants = [quant] if quant else get_hallurag_quants(model_key)
        per_quant = []
        for q in quants:
            logger.info("TPA-Head %s %s quant=%s", dataset, model_key, q)
            r = _run_protocol_i(data_dir, dataset, model_key, quant=q)
            r["quant"] = q
            per_quant.append(r)
        aurocs = np.array([r["mean_AUROC"] for r in per_quant])
        return {
            "dataset": dataset, "model_key": model_key,
            "mean_AUROC": float(aurocs.mean()),
            "std_AUROC": float(aurocs.std(ddof=1)),
            "std_type": "cross-quant",
            "per_quant": per_quant,
        }

    if model_key in PROTOCOL_II_MODELS:
        logger.info("TPA-Head %s %s Protocol II", dataset, model_key)
        r = _run_protocol_ii(data_dir, dataset, model_key, acl_ids_json=acl_ids_json)
        r["dataset"] = dataset
        r["model_key"] = model_key
        return r

    logger.info("TPA-Head %s %s Protocol I", dataset, model_key)
    r = _run_protocol_i(data_dir, dataset, model_key, quant=quant)
    r["dataset"] = dataset
    r["model_key"] = model_key
    return r
