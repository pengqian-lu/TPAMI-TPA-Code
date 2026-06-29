import json
import logging
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def get_project_root():
    return Path(__file__).resolve().parent.parent


def load_config(config_path=None):
    if config_path is None:
        config_path = get_project_root() / "config.yaml"
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_tpa_input(dataset, model_key, split, quant=None):
    cfg = load_config()
    base = Path(cfg["data"][dataset])
    if not base.is_absolute():
        base = get_project_root() / base
    if quant:
        path = base / model_key / f"{split}_{quant}.jsonl"
    else:
        path = base / model_key / f"{split}.jsonl"
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    y_true = np.asarray(y_true)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    logger.info("Saved %s (%d arrays)", path, len(arrays))
