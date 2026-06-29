"""TPA-Stack: OOF stacking fusion of TPA-POS (XGBoost) and TPA-Head (L2-LR).

Leakage prevention:
  1. Meta classifier only sees out-of-fold (OOF) predictions, never base in-sample predictions.
  2. Base hyperparameters (XGB best_params, head C) are fixed from prior searches, not re-searched in OOF folds.
  3. Test set never participates in base training, C selection, or meta training.

Protocols:
  I  — fixed train/test split, 5 seeds, K=5 OOF folds.
  II — 20-fold CV on test only (Llama3-8B), OOF within each 20-fold.

HalluRAG: per-quant OOF stacking, report cross-quant mean +/- std.
"""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tpa.model_registry import get_hallurag_quants, get_model_config
from tpa.utils import get_project_root, load_config

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

SEEDS = [0, 1, 2, 3, 4]
K_FOLDS = 5
ENSEMBLE_SIZE = 5
N_ESTIMATORS = 1000
EARLY_STOP_ROUNDS = 50

L2_CS_DEFAULT = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0]
L2_CS_QWEN35 = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
HEAD_C_SELECT_SEED = 42

PROTOCOL_II_MODELS = {"llama3_8b"}
P2_OUTER_SEEDS = [1, 2, 3, 4, 5]
P2_N_SPLITS = 20

OOF_SEED_HALLURAG = 0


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


# ============================================================================
# Feature loading
# ============================================================================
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


def _extract_head_features(data_dir, dataset, model_key, split, quant=None):
    path = _head_npz_path(data_dir, dataset, model_key, split, quant)
    d = np.load(path, allow_pickle=True)
    hr, ffn = d["head_region"], d["ffn_per_layer"]
    init, ln = d["initial_prob"].astype(float), d["ln_contrib"].astype(float)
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
    return np.asarray(rows, np.float32), np.asarray(ys, int), np.asarray(ids)


def _pos_feat_path(data_dir, dataset, model_key, split, quant=None):
    if dataset == "ragtruth":
        if model_key == "qwen35_9b":
            return data_dir / f"features_qwen3_5_9b_ragtruth_{split}_bf16.npz"
        slug = _model_slug(model_key)
        return data_dir / f"features_ragtruth_{slug}_{split}.npz"
    else:
        slug = _model_slug(model_key)
        return data_dir / f"features_hallurag_{slug}_{split}_lp-tpa_sum_all_mean_universal_18_quant{quant}.npz"


def _load_pos_feat(data_dir, dataset, model_key, split, ref_ids, ref_y, quant=None):
    path = _pos_feat_path(data_dir, dataset, model_key, split, quant)
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    ids = np.array([str(s) for s in d["sample_ids"]])
    y = d["y"].astype(int)
    assert set(ids) == set(ref_ids), f"POS/head sample_id mismatch for {model_key} {split}"
    pos = {s: i for i, s in enumerate(ids)}
    order = np.array([pos[s] for s in ref_ids])
    assert np.array_equal(y[order], ref_y), f"POS/head label mismatch for {model_key} {split}"
    return X[order]


# ============================================================================
# Base classifiers
# ============================================================================
def _fit_xgb_ensemble(X_fit, y_fit, best_params, spw, base_seed):
    members = []
    for m in range(ENSEMBLE_SIZE):
        member_seed = base_seed * 1000 + m
        Xf, Xv, yf, yv = train_test_split(
            X_fit, y_fit, test_size=0.15, stratify=y_fit, random_state=member_seed)
        clf = xgb.XGBClassifier(
            **best_params, objective="binary:logistic", eval_metric="logloss",
            n_estimators=N_ESTIMATORS, random_state=member_seed, n_jobs=1,
            scale_pos_weight=spw,
            callbacks=[xgb.callback.EarlyStopping(rounds=EARLY_STOP_ROUNDS, save_best=True)])
        clf.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        members.append(clf)
    return members


def _xgb_ensemble_prob(members, X):
    return np.mean([clf.predict_proba(X)[:, 1] for clf in members], axis=0)


def _fit_head_lr(X_fit, y_fit, C, lr_seed):
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=lr_seed, penalty="l2",
                                  solver="liblinear", C=C)),
    ])
    pipe.fit(X_fit, y_fit)
    return pipe


def _select_head_C(X_tr, y_tr, model_key):
    Cs = _get_Cs(model_key)
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=HEAD_C_SELECT_SEED, penalty="l2",
                                  solver="liblinear")),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=HEAD_C_SELECT_SEED)
    gs = GridSearchCV(pipe, {"lr__C": Cs}, scoring="roc_auc", cv=cv, n_jobs=1)
    gs.fit(X_tr, y_tr)
    return float(gs.best_params_["lr__C"])


# ============================================================================
# OOF stacking — RAGTruth Protocol I (single seed)
# ============================================================================
def _run_seed(P_tr, H_tr, y_tr, P_te, H_te, y_te, best_params, spw, head_C, seed):
    n = len(y_tr)
    oof_pos = np.zeros(n, dtype=np.float64)
    oof_head = np.zeros(n, dtype=np.float64)
    skf = StratifiedKFold(K_FOLDS, shuffle=True, random_state=seed)
    for kf, (tr_idx, va_idx) in enumerate(skf.split(P_tr, y_tr)):
        base_seed = seed * 10 + kf
        members = _fit_xgb_ensemble(P_tr[tr_idx], y_tr[tr_idx], best_params, spw, base_seed)
        oof_pos[va_idx] = _xgb_ensemble_prob(members, P_tr[va_idx])
        head_pipe = _fit_head_lr(H_tr[tr_idx], y_tr[tr_idx], head_C, lr_seed=seed)
        oof_head[va_idx] = head_pipe.predict_proba(H_tr[va_idx])[:, 1]

    Z_oof = np.column_stack([oof_pos, oof_head])
    meta = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=seed, penalty="l2",
                                  solver="liblinear", C=1.0)),
    ])
    meta.fit(Z_oof, y_tr)
    coef = meta.named_steps["lr"].coef_.ravel()
    w_pos, w_head = float(coef[0]), float(coef[1])

    members_full = _fit_xgb_ensemble(P_tr, y_tr, best_params, spw, base_seed=seed)
    p_pos_te = _xgb_ensemble_prob(members_full, P_te)
    head_full = _fit_head_lr(H_tr, y_tr, head_C, lr_seed=seed)
    p_head_te = head_full.predict_proba(H_te)[:, 1]
    Z_te = np.column_stack([p_pos_te, p_head_te])
    test_auc = float(roc_auc_score(y_te, meta.predict_proba(Z_te)[:, 1]))

    oof_pos_auc = float(roc_auc_score(y_tr, oof_pos))
    oof_head_auc = float(roc_auc_score(y_tr, oof_head))
    return test_auc, w_pos, w_head, oof_pos_auc, oof_head_auc


# ============================================================================
# RAGTruth Protocol I entry point
# ============================================================================
def _run_ragtruth_protocol_i(data_dir, model_key, pos_best_params, pos_spw):
    H_tr, y_tr, id_tr = _extract_head_features(data_dir, "ragtruth", model_key, "train")
    H_te, y_te, id_te = _extract_head_features(data_dir, "ragtruth", model_key, "test")
    P_tr = _load_pos_feat(data_dir, "ragtruth", model_key, "train", id_tr, y_tr)
    P_te = _load_pos_feat(data_dir, "ragtruth", model_key, "test", id_te, y_te)
    head_C = _select_head_C(H_tr, y_tr, model_key)

    test_aucs, w_poss, w_heads, oof_pos_aucs, oof_head_aucs = [], [], [], [], []
    for seed in SEEDS:
        ta, wp, wh, opa, oha = _run_seed(
            P_tr, H_tr, y_tr, P_te, H_te, y_te,
            pos_best_params, pos_spw, head_C, seed)
        test_aucs.append(ta)
        w_poss.append(wp)
        w_heads.append(wh)
        oof_pos_aucs.append(opa)
        oof_head_aucs.append(oha)
        logger.info("[%s seed=%d] test_AUROC=%.4f w_pos=%+.3f w_head=%+.3f",
                    model_key, seed, ta, wp, wh)

    def ms(a):
        a = np.array(a, float)
        return dict(mean=float(a.mean()), std=float(a.std(ddof=1)),
                    per_seed=[float(x) for x in a])

    return {
        "protocol": "I",
        "fuse_n_test": int(len(y_te)),
        "stacking_test_AUROC": ms(test_aucs),
        "w_pos": ms(w_poss), "w_head": ms(w_heads),
        "OOF_pos_AUROC": ms(oof_pos_aucs), "OOF_head_AUROC": ms(oof_head_aucs),
        "head_C": head_C,
        "head_dim": int(H_tr.shape[1]),
        "pos_dim": int(P_tr.shape[1]),
    }


# ============================================================================
# RAGTruth Protocol II — Llama3 20-fold OOF stacking
# ============================================================================
def _run_ragtruth_protocol_ii(data_dir, model_key, pos_best_params, pos_spw,
                              acl_ids_json=None):
    H_te, y_te, id_te = _extract_head_features(data_dir, "ragtruth", model_key, "test")

    if acl_ids_json is not None:
        acl = json.loads(Path(acl_ids_json).read_text())
        acl_ids = set(acl["source_ids"])
        keep = np.array([s in acl_ids for s in id_te])
        H_full, y_full, id_full = H_te[keep], y_te[keep], id_te[keep]
    else:
        H_full, y_full, id_full = H_te, y_te, id_te

    P_full = _load_pos_feat(data_dir, "ragtruth", model_key, "test", id_full, y_full)
    head_C = _select_head_C(H_full, y_full, model_key)

    stack_aucs, w_poss, w_heads, oof_pos_aucs, oof_head_aucs = [], [], [], [], []
    for outer_seed in P2_OUTER_SEEDS:
        skf = StratifiedKFold(P2_N_SPLITS, shuffle=True, random_state=outer_seed)
        oof_pos = np.zeros(len(y_full))
        oof_head = np.zeros(len(y_full))
        for fold_idx, (tr, te) in enumerate(skf.split(P_full, y_full)):
            base_seed = outer_seed * 100 + fold_idx
            pos_members = _fit_xgb_ensemble(
                P_full[tr], y_full[tr], pos_best_params, pos_spw, base_seed)
            oof_pos[te] = _xgb_ensemble_prob(pos_members, P_full[te])
            head_pipe = _fit_head_lr(H_full[tr], y_full[tr], head_C, lr_seed=outer_seed)
            oof_head[te] = head_pipe.predict_proba(H_full[te])[:, 1]

        Z = np.column_stack([oof_pos, oof_head])
        meta = Pipeline([
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                      random_state=outer_seed, penalty="l2",
                                      solver="liblinear", C=1.0)),
        ])
        meta.fit(Z, y_full)
        coef = meta.named_steps["lr"].coef_.ravel()
        w_poss.append(float(coef[0]))
        w_heads.append(float(coef[1]))
        stack_aucs.append(float(roc_auc_score(y_full, meta.predict_proba(Z)[:, 1])))
        oof_pos_aucs.append(float(roc_auc_score(y_full, oof_pos)))
        oof_head_aucs.append(float(roc_auc_score(y_full, oof_head)))

    def ms(a):
        a = np.array(a, float)
        return dict(mean=float(a.mean()), std=float(a.std(ddof=1)),
                    per_seed=[float(x) for x in a])

    return {
        "protocol": "II",
        "fuse_n_test": int(len(y_full)),
        "stacking_test_AUROC": ms(stack_aucs),
        "w_pos": ms(w_poss), "w_head": ms(w_heads),
        "OOF_pos_AUROC": ms(oof_pos_aucs), "OOF_head_AUROC": ms(oof_head_aucs),
        "head_C": head_C,
        "head_dim": int(H_full.shape[1]),
        "pos_dim": int(P_full.shape[1]),
    }


# ============================================================================
# HalluRAG: per-quant OOF stacking
# ============================================================================
def _run_hallurag_quant(data_dir, model_key, quant, pos_best_params, pos_spw):
    H_tr, y_tr, id_tr = _extract_head_features(data_dir, "hallurag", model_key, "train", quant)
    H_te, y_te, id_te = _extract_head_features(data_dir, "hallurag", model_key, "test", quant)
    P_tr = _load_pos_feat(data_dir, "hallurag", model_key, "train", id_tr, y_tr, quant)
    P_te = _load_pos_feat(data_dir, "hallurag", model_key, "test", id_te, y_te, quant)
    head_C = _select_head_C(H_tr, y_tr, model_key)

    n = len(y_tr)
    oof_pos = np.zeros(n, dtype=np.float64)
    oof_head = np.zeros(n, dtype=np.float64)
    skf = StratifiedKFold(K_FOLDS, shuffle=True, random_state=OOF_SEED_HALLURAG)
    for kf, (tr_idx, va_idx) in enumerate(skf.split(P_tr, y_tr)):
        base_seed = OOF_SEED_HALLURAG * 10 + kf
        members = _fit_xgb_ensemble(P_tr[tr_idx], y_tr[tr_idx], pos_best_params, pos_spw, base_seed)
        oof_pos[va_idx] = _xgb_ensemble_prob(members, P_tr[va_idx])
        head_pipe = _fit_head_lr(H_tr[tr_idx], y_tr[tr_idx], head_C, lr_seed=OOF_SEED_HALLURAG)
        oof_head[va_idx] = head_pipe.predict_proba(H_tr[va_idx])[:, 1]

    Z_oof = np.column_stack([oof_pos, oof_head])
    meta = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=5000,
                                  random_state=OOF_SEED_HALLURAG, penalty="l2",
                                  solver="liblinear", C=1.0)),
    ])
    meta.fit(Z_oof, y_tr)
    coef = meta.named_steps["lr"].coef_.ravel()
    w_pos, w_head = float(coef[0]), float(coef[1])

    members_full = _fit_xgb_ensemble(P_tr, y_tr, pos_best_params, pos_spw, base_seed=OOF_SEED_HALLURAG)
    p_pos_te = _xgb_ensemble_prob(members_full, P_te)
    head_full = _fit_head_lr(H_tr, y_tr, head_C, lr_seed=OOF_SEED_HALLURAG)
    p_head_te = head_full.predict_proba(H_te)[:, 1]
    Z_te = np.column_stack([p_pos_te, p_head_te])
    test_auc = float(roc_auc_score(y_te, meta.predict_proba(Z_te)[:, 1]))

    oof_pos_auc = float(roc_auc_score(y_tr, oof_pos))
    oof_head_auc = float(roc_auc_score(y_tr, oof_head))
    return {
        "quant": quant, "test_auc": test_auc,
        "oof_pos_auc": oof_pos_auc, "oof_head_auc": oof_head_auc,
        "w_pos": w_pos, "w_head": w_head, "head_C": head_C,
        "n_train": int(n), "n_test": int(len(y_te)),
    }


# ============================================================================
# Public API
# ============================================================================
def run_tpa_stack(dataset, model_key, split="test", quant=None, config_path=None,
                  pos_best_params=None, pos_spw=None, pos_results_json=None,
                  acl_ids_json=None, hallurag_pos_json_fn=None):
    """Run TPA-Stack fusion.

    Args:
        dataset: "ragtruth" or "hallurag"
        model_key: key from model_registry (e.g. "llama2_7b")
        split: ignored for Protocol II models
        quant: quantization level for HalluRAG (single quant); None for RAGTruth
        config_path: path to config.yaml (optional)
        pos_best_params: XGB best_params dict from TPA-POS (required)
        pos_spw: scale_pos_weight from TPA-POS (float or None)
        pos_results_json: path to POS results JSON to load best_params/spw from
        acl_ids_json: path to ACL 447 id json for Protocol II (optional)
        hallurag_pos_json_fn: callable(quant) returning path to per-quant POS JSON for HalluRAG

    Returns:
        dict with stacking_test_AUROC, w_pos, w_head, OOF aurocs, etc.
    """
    cfg = load_config(config_path)
    data_dir = Path(cfg["data"][dataset])
    if not data_dir.is_absolute():
        data_dir = get_project_root() / data_dir

    if pos_best_params is None and pos_results_json is None:
        out_base = Path(cfg.get("output", "results"))
        if not out_base.is_absolute():
            out_base = get_project_root() / out_base
        auto_json = out_base / f"tpa_pos_{dataset}_{model_key}.json"
        if auto_json.exists():
            pos_results_json = str(auto_json)
            logger.info("Auto-detected TPA-POS results: %s", auto_json)

    if pos_best_params is None and pos_results_json is not None:
        summ = json.loads(Path(pos_results_json).read_text())
        pos_best_params = summ.get("best_params")
        if pos_best_params is None:
            slug = _model_slug(model_key)
            key = slug if slug in summ else model_key
            pos_best_params = summ[key]["best_params"]
            pos_spw = summ[key].get("scale_pos_weight")
        else:
            pos_spw = summ.get("scale_pos_weight")
        if pos_spw is not None:
            pos_spw = float(pos_spw)

    if dataset == "hallurag":
        quants = [quant] if quant else get_hallurag_quants(model_key)
        per_quant = []
        for q in quants:
            bp = pos_best_params
            sw = pos_spw
            if hallurag_pos_json_fn is not None:
                pj = json.loads(Path(hallurag_pos_json_fn(q)).read_text())
                bp = pj["best_params"]
                sw = float(pj["scale_pos_weight"])
            logger.info("TPA-Stack %s %s quant=%s", dataset, model_key, q)
            r = _run_hallurag_quant(data_dir, model_key, q, bp, sw)
            per_quant.append(r)

        def _cq(vals):
            a = np.array(vals, float)
            return dict(mean=float(a.mean()), std=float(a.std(ddof=1)),
                        values=[round(float(x), 6) for x in a])

        return {
            "dataset": dataset, "model_key": model_key,
            "stacking_test_AUROC": _cq([r["test_auc"] for r in per_quant]),
            "OOF_pos_AUROC": _cq([r["oof_pos_auc"] for r in per_quant]),
            "OOF_head_AUROC": _cq([r["oof_head_auc"] for r in per_quant]),
            "w_pos": _cq([r["w_pos"] for r in per_quant]),
            "w_head": _cq([r["w_head"] for r in per_quant]),
            "std_type": "cross-quant",
            "per_quant": per_quant,
        }

    if model_key in PROTOCOL_II_MODELS:
        logger.info("TPA-Stack %s %s Protocol II", dataset, model_key)
        r = _run_ragtruth_protocol_ii(
            data_dir, model_key, pos_best_params, pos_spw, acl_ids_json=acl_ids_json)
        r["dataset"] = dataset
        r["model_key"] = model_key
        return r

    logger.info("TPA-Stack %s %s Protocol I", dataset, model_key)
    r = _run_ragtruth_protocol_i(data_dir, model_key, pos_best_params, pos_spw)
    r["dataset"] = dataset
    r["model_key"] = model_key
    return r
