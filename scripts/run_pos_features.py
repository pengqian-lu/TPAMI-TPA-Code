"""CLI wrapper for POS feature aggregation."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tpa.pos_features import aggregate_pos_features


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate per-head attributions into source x POS feature vectors."
    )
    parser.add_argument("--dataset", required=True, choices=["ragtruth", "hallurag"],
                        help="Dataset to process.")
    parser.add_argument("--model", required=True,
                        help="Model key from model_registry (e.g. llama2_7b, qwen35_9b).")
    parser.add_argument("--split", required=True, choices=["train", "test"],
                        help="Data split to process.")
    parser.add_argument("--quant", default=None,
                        choices=["int8", "float8", "int4", "no-quant"],
                        help="Quantization level (HalluRAG only).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of samples (for smoke testing).")
    parser.add_argument("--npz_path", default=None,
                        help="Explicit path to per-head attribution npz (auto-detected if omitted).")
    parser.add_argument("--output_path", default=None,
                        help="Explicit output path (auto-generated if omitted).")
    parser.add_argument("--config", default=None,
                        help="Path to config.yaml (default: auto-detect).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    out = aggregate_pos_features(
        dataset=args.dataset,
        model_key=args.model,
        split=args.split,
        quant=args.quant,
        config_path=args.config,
        max_samples=args.max_samples,
        npz_path=args.npz_path,
        output_path=args.output_path,
    )
    print(f"POS features saved to: {out}")


if __name__ == "__main__":
    main()
