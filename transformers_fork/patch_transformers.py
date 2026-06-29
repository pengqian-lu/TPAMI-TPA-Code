#!/usr/bin/env python3
"""Patch installed transformers with TPA attribution hooks.

Usage:
    python transformers_fork/patch_transformers.py

Patches modeling files for Llama, Mistral, and Qwen3 (v4.56.1) or Qwen3.5 (v4.57.0.dev0).
Backups of original files are created with .orig suffix.
"""

import shutil
import sys
from pathlib import Path


def find_transformers_dir():
    for p in sys.path:
        candidate = Path(p) / "transformers"
        if candidate.is_dir() and (candidate / "__init__.py").exists():
            return candidate
    return None


def patch():
    script_dir = Path(__file__).resolve().parent
    transformers_dir = find_transformers_dir()
    if transformers_dir is None:
        print("ERROR: transformers package not found in sys.path")
        sys.exit(1)

    import transformers
    version = transformers.__version__
    print(f"Found transformers {version} at {transformers_dir}")

    patched = []

    if version.startswith("4.56"):
        pairs = [
            ("models/llama/modeling_llama.py", "models/llama/modeling_llama.py"),
            ("models/mistral/modeling_mistral.py", "models/mistral/modeling_mistral.py"),
            ("models/qwen3/modeling_qwen3.py", "models/qwen3/modeling_qwen3.py"),
        ]
        fork_base = script_dir / "v4.56.1-full" / "transformers"
        for src_rel, dst_rel in pairs:
            src = fork_base / src_rel
            dst = transformers_dir / dst_rel
            if not src.exists():
                print(f"  SKIP {src_rel} (patch file not found)")
                continue
            if not dst.exists():
                print(f"  SKIP {dst_rel} (target not found)")
                continue
            backup = dst.with_suffix(".py.orig")
            if not backup.exists():
                shutil.copy2(dst, backup)
                print(f"  Backed up {dst_rel}")
            shutil.copy2(src, dst)
            patched.append(dst_rel)
            print(f"  Patched {dst_rel}")

    elif version.startswith("4.57") or version.startswith("5.6"):
        fork_base = script_dir / "v4.57.0.dev0-full" / "transformers"
        src = fork_base / "models" / "qwen3_5" / "modeling_qwen3_5.py"
        dst = transformers_dir / "models" / "qwen3_5" / "modeling_qwen3_5.py"
        if src.exists() and dst.exists():
            backup = dst.with_suffix(".py.orig")
            if not backup.exists():
                shutil.copy2(dst, backup)
                print(f"  Backed up models/qwen3_5/modeling_qwen3_5.py")
            shutil.copy2(src, dst)
            patched.append("models/qwen3_5/modeling_qwen3_5.py")
            print(f"  Patched models/qwen3_5/modeling_qwen3_5.py")
        else:
            print(f"  ERROR: patch or target not found")
    else:
        print(f"WARNING: Unexpected version {version}. Expected 4.56.x or 4.57.x")
        sys.exit(1)

    if not patched:
        print("\nNo files patched!")
        sys.exit(1)

    print(f"\nPatched {len(patched)} file(s). Restart Python to use the TPA fork.")


if __name__ == "__main__":
    patch()
