"""TPA-POS detector: XGBoost on source x POS features.

Protocols:
  I  — fixed train/test split, Optuna 50 trials, 5 outer seeds x 5-member ensemble.
  II — 20-fold CV on test only (Llama3-8B: no official train split).

HalluRAG: per-quant Protocol I, report cross-quant mean +/- std.
"""

import json
import logging
import random
import warnings
from pathlib import Path

import numpy as np
import optuna
import xgboost as xgb
from scipy.stats import mode
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from tpa.model_registry import get_hallurag_quants, get_model_config, RAGTRUTH_MODELS, HALLURAG_MODELS
from tpa.utils import compute_metrics, get_project_root, load_config

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
ENSEMBLE_SIZE = 5
OUTER_SEEDS = [1, 2, 3, 4, 5]
N_ESTIMATORS = 1000
EARLY_STOP_ROUNDS = 50

SEARCH_SPACE = {
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "max_depth": [4, 5, 6, 7],
    "subsample": [0.6, 0.7, 0.8],
    "colsample_bytree": [0.7, 0.8, 0.9],
    "gamma": [0.1, 0.2, 0.5],
    "reg_alpha": [0.01, 0.1, 0.5],
    "reg_lambda": [1, 1.5, 2],
}

P2_N_SPLITS = 20

# RAGTruth: Qwen models ON, Llama/Mistral OFF (matching ACL codebase).
# HalluRAG: always ON.
_SPW_ON_RAGTRUTH = {"qwen35_9b", "qwen3_8b"}
PROTOCOL_II_MODELS = {"llama3_8b"}


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def _spw_enabled(model_key, dataset):
    if dataset == "hallurag":
        return True
    return model_key in _SPW_ON_RAGTRUTH


def _resolve_spw(y_train, model_key, dataset):
    if not _spw_enabled(model_key, dataset):
        return None
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    return n_neg / max(n_pos, 1)


def _load_feat(path):
    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int32)
    ids = np.array([str(s) for s in d["sample_ids"]])
    return X, y, ids


def _pos_feat_path(data_dir, dataset, model_key, split, quant=None):
    if dataset == "ragtruth":
        if model_key == "qwen35_9b":
            return data_dir / f"features_qwen3_5_9b_ragtruth_{split}_bf16.npz"
        slug = _model_slug(model_key)
        return data_dir / f"features_ragtruth_{slug}_{split}.npz"
    else:
        slug = _model_slug(model_key)
        return data_dir / f"features_hallurag_{slug}_{split}_lp-tpa_sum_all_mean_universal_18_quant{quant}.npz"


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


def _run_optuna(X_train, y_train, spw, n_trials=50):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    def objective(trial):
        params = {
            "objective": "binary:logistic", "eval_metric": "logloss",
            "n_estimators": N_ESTIMATORS, "n_jobs": 1, "random_state": RANDOM_STATE,
            "learning_rate": trial.suggest_categorical("learning_rate", SEARCH_SPACE["learning_rate"]),
            "max_depth": trial.suggest_categorical("max_depth", SEARCH_SPACE["max_depth"]),
            "subsample": trial.suggest_categorical("subsample", SEARCH_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_categorical("colsample_bytree", SEARCH_SPACE["colsample_bytree"]),
            "gamma": trial.suggest_categorical("gamma", SEARCH_SPACE["gamma"]),
            "reg_alpha": trial.suggest_categorical("reg_alpha", SEARCH_SPACE["reg_alpha"]),
            "reg_lambda": trial.suggest_categorical("reg_lambda", SEARCH_SPACE["reg_lambda"]),
        }
        if spw is not None:
            params["scale_pos_weight"] = spw
        model = xgb.XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        return float(scores.mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, n_jobs=1)
    return study.best_params, float(study.best_value)


def _run_ensemble(X_train, y_train, X_test, y_test, best_params, spw):
    per_seed = []
    for outer_seed in OUTER_SEEDS:
        _set_seed(outer_seed)
        member_preds, member_probs = [], []
        for m in range(ENSEMBLE_SIZE):
            member_seed = outer_seed * 1000 + m
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=0.15, stratify=y_train, random_state=member_seed)
            member_kwargs = dict(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=N_ESTIMATORS, random_state=member_seed, n_jobs=1,
                callbacks=[xgb.callback.EarlyStopping(rounds=EARLY_STOP_ROUNDS, save_best=True)])
            if spw is not None:
                member_kwargs["scale_pos_weight"] = spw
            clf = xgb.XGBClassifier(**best_params, **member_kwargs)
            clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
            member_preds.append(clf.predict(X_test))
            member_probs.append(clf.predict_proba(X_test)[:, 1])
        final_preds = np.asarray(mode(np.array(member_preds), axis=0, keepdims=False).mode).ravel()
        final_probs = np.array(member_probs).mean(axis=0)
        per_seed.append({
            "seed": int(outer_seed),
            "F1": float(f1_score(y_test, final_preds)),
            "AUROC": float(roc_auc_score(y_test, final_probs)),
            "test_prob": final_probs,
        })
    return per_seed


def _run_ensemble_kfold(X_full, y_full, best_params, spw):
    per_seed = []
    for outer_seed in OUTER_SEEDS:
        _set_seed(outer_seed)
        skf = StratifiedKFold(n_splits=P2_N_SPLITS, shuffle=True, random_state=outer_seed)
        all_preds, all_probs, all_true = [], [], []
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full)):
            X_tr_fold, y_tr_fold = X_full[train_idx], y_full[train_idx]
            X_te_fold, y_te_fold = X_full[test_idx], y_full[test_idx]
            fold_member_preds, fold_member_probs = [], []
            for i in range(ENSEMBLE_SIZE):
                member_seed = outer_seed * 10000 + fold_idx * 100 + i
                X_fit, X_val, y_fit, y_val = train_test_split(
                    X_tr_fold, y_tr_fold, test_size=0.15, stratify=y_tr_fold, random_state=member_seed)
                member_kwargs = dict(
                    objective="binary:logistic", eval_metric="logloss",
                    n_estimators=N_ESTIMATORS, random_state=member_seed, n_jobs=1,
                    callbacks=[xgb.callback.EarlyStopping(rounds=EARLY_STOP_ROUNDS, save_best=True)])
                if spw is not None:
                    member_kwargs["scale_pos_weight"] = spw
                clf = xgb.XGBClassifier(**best_params, **member_kwargs)
                clf.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
                fold_member_preds.append(clf.predict(X_te_fold))
                fold_member_probs.append(clf.predict_proba(X_te_fold)[:, 1])
            final_fold_preds = np.asarray(
                mode(np.array(fold_member_preds), axis=0, keepdims=False).mode).ravel()
            final_fold_probs = np.array(fold_member_probs).mean(axis=0)
            all_preds.extend(final_fold_preds.tolist())
            all_probs.extend(final_fold_probs.tolist())
            all_true.extend(y_te_fold.tolist())
        per_seed.append({
            "seed": int(outer_seed),
            "F1": float(f1_score(all_true, all_preds)),
            "AUROC": float(roc_auc_score(all_true, all_probs)),
        })
    return per_seed


def _run_protocol_i(data_dir, dataset, model_key, quant=None, n_trials=50, output_dir=None):
    """Protocol I: fixed train/test split."""
    feat_tr = _pos_feat_path(data_dir, dataset, model_key, "train", quant)
    feat_te = _pos_feat_path(data_dir, dataset, model_key, "test", quant)
    X_tr, y_tr, id_tr = _load_feat(feat_tr)
    X_te, y_te, id_te = _load_feat(feat_te)

    spw = _resolve_spw(y_tr, model_key, dataset)
    best_params, best_cv_f1 = _run_optuna(X_tr, y_tr, spw, n_trials)
    per_seed = _run_ensemble(X_tr, y_tr, X_te, y_te, best_params, spw)

    aurocs = np.array([r["AUROC"] for r in per_seed])
    f1s = np.array([r["F1"] for r in per_seed])

    if output_dir is not None:
        slug = _model_slug(model_key)
        probs = np.stack([r["test_prob"] for r in per_seed], axis=0)
        q_tag = f"_quant{quant}" if quant else ""
        np.savez(Path(output_dir) / f"POS_xgb_pred_{slug}{q_tag}.npz",
                 test_prob=probs, test_sample_ids=id_te, test_y_true=y_te,
                 outer_seeds=np.array(OUTER_SEEDS))

    return {
        "protocol": "I",
        "mean_AUROC": float(aurocs.mean()),
        "std_AUROC": float(aurocs.std(ddof=1)),
        "mean_F1": float(f1s.mean()),
        "std_F1": float(f1s.std(ddof=1)),
        "per_seed_AUROC": [float(x) for x in aurocs],
        "best_cv_f1": best_cv_f1,
        "best_params": best_params,
        "scale_pos_weight": (float(spw) if spw is not None else None),
        "n_features": int(X_tr.shape[1]),
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
    }


def _run_protocol_ii(data_dir, dataset, model_key, acl_ids_json=None, n_trials=50):
    """Protocol II: 20-fold CV on test only (Llama3-8B)."""
    feat_te = _pos_feat_path(data_dir, dataset, model_key, "test")
    X_te, y_te, id_te = _load_feat(feat_te)

    if acl_ids_json is not None:
        acl = json.loads(Path(acl_ids_json).read_text())
        acl_ids = set(acl["source_ids"])
        keep = np.array([s in acl_ids for s in id_te])
        X_full, y_full = X_te[keep], y_te[keep]
    else:
        X_full, y_full = X_te, y_te

    spw = None
    best_params, best_cv_f1 = _run_optuna(X_full, y_full, spw, n_trials)
    per_seed = _run_ensemble_kfold(X_full, y_full, best_params, spw)

    aurocs = np.array([r["AUROC"] for r in per_seed])
    f1s = np.array([r["F1"] for r in per_seed])
    return {
        "protocol": "II(20-fold CV)",
        "mean_AUROC": float(aurocs.mean()),
        "std_AUROC": float(aurocs.std(ddof=1)),
        "mean_F1": float(f1s.mean()),
        "std_F1": float(f1s.std(ddof=1)),
        "per_seed_AUROC": [float(x) for x in aurocs],
        "best_cv_f1": best_cv_f1,
        "best_params": best_params,
        "scale_pos_weight": None,
        "n_features": int(X_full.shape[1]),
        "n_samples": int(len(y_full)),
    }


def run_tpa_pos(dataset, model_key, split="test", quant=None, config_path=None,
                n_trials=50, output_dir=None, acl_ids_json=None):
    """Run TPA-POS detection.

    Args:
        dataset: "ragtruth" or "hallurag"
        model_key: key from model_registry (e.g. "llama2_7b")
        split: ignored for Protocol II models; "test" for Protocol I
        quant: quantization level for HalluRAG (e.g. "int8"); None for RAGTruth
        config_path: path to config.yaml (optional)
        n_trials: Optuna trials (default 50)
        output_dir: directory to save prediction npz (optional)
        acl_ids_json: path to ACL 447 id json for Protocol II (optional)

    Returns:
        dict with auroc, f1, best_params, etc.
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
            logger.info("TPA-POS %s %s quant=%s", dataset, model_key, q)
            r = _run_protocol_i(data_dir, dataset, model_key, quant=q,
                                n_trials=n_trials, output_dir=output_dir)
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
        logger.info("TPA-POS %s %s Protocol II", dataset, model_key)
        r = _run_protocol_ii(data_dir, dataset, model_key,
                             acl_ids_json=acl_ids_json, n_trials=n_trials)
        r["dataset"] = dataset
        r["model_key"] = model_key
        return r

    logger.info("TPA-POS %s %s Protocol I", dataset, model_key)
    r = _run_protocol_i(data_dir, dataset, model_key, quant=quant,
                        n_trials=n_trials, output_dir=output_dir)
    r["dataset"] = dataset
    r["model_key"] = model_key

    out_base = Path(cfg.get("output", "results"))
    if not out_base.is_absolute():
        out_base = get_project_root() / out_base
    out_base.mkdir(parents=True, exist_ok=True)
    out_json = out_base / f"tpa_pos_{dataset}_{model_key}.json"
    with open(out_json, "w") as f:
        json.dump({k: v for k, v in r.items()
                   if not isinstance(v, np.ndarray)}, f, indent=2, default=str)
    logger.info("Saved TPA-POS results to %s", out_json)
    return r
