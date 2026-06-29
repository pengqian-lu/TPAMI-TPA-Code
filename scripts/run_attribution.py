"""CLI wrapper for TPA attribution extraction."""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tpa.attribution import run_attribution


def main():
    parser = argparse.ArgumentParser(
        description="Extract per-head TPA attributions via teacher-forcing forward pass."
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
    parser.add_argument("--save_every", type=int, default=50,
                        help="Incremental save frequency (default: 50).")
    parser.add_argument("--config", default=None,
                        help="Path to config.yaml (default: auto-detect).")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    ret = run_attribution(
        dataset=args.dataset,
        model_key=args.model,
        split=args.split,
        quant=args.quant,
        max_samples=args.max_samples,
        config_path=args.config,
        save_every=args.save_every,
    )
    sys.exit(ret)


if __name__ == "__main__":
    main()
