"""CLI wrapper for TPA-POS XGBoost detection."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tpa.tpa_pos import run_tpa_pos


def main():
    parser = argparse.ArgumentParser(
        description="Run TPA-POS hallucination detection (XGBoost on source x POS features)."
    )
    parser.add_argument("--dataset", required=True, choices=["ragtruth", "hallurag"],
                        help="Dataset to evaluate.")
    parser.add_argument("--model", required=True,
                        help="Model key from model_registry (e.g. llama2_7b).")
    parser.add_argument("--quant", default=None,
                        choices=["int8", "float8", "int4", "no-quant"],
                        help="Quantization level (HalluRAG only).")
    parser.add_argument("--n_trials", type=int, default=50,
                        help="Optuna hyperparameter search trials (default: 50).")
    parser.add_argument("--output_dir", default=None,
                        help="Directory to save prediction npz (optional).")
    parser.add_argument("--acl_ids_json", default=None,
                        help="Path to ACL 447 sample id json for Protocol II (optional).")
    parser.add_argument("--config", default=None,
                        help="Path to config.yaml (default: auto-detect).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    results = run_tpa_pos(
        dataset=args.dataset,
        model_key=args.model,
        quant=args.quant,
        config_path=args.config,
        n_trials=args.n_trials,
        output_dir=args.output_dir,
        acl_ids_json=args.acl_ids_json,
    )

    print("\n=== TPA-POS Results ===")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
