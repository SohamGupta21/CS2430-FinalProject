"""Download everything a session needs before its first step (scripts/session.sh prefetch, on both hosts): the plan's
models, GSM8K's test split and LongBench's data, then check the free disk. A download or space problem then shows in
the session's first minutes, not hours into it. Exit 3 (the session stops) if the disk would run short.

  python -m kvnet.prefetch --models Qwen/Qwen3-1.7B Qwen/Qwen3-4B [--min_free_gb 20]
"""

import argparse
import shutil
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download


def main():
    p = argparse.ArgumentParser(description="download a session's models and data, then check the free disk")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--min_free_gb", type=float, default=20.0, help="free space the run's results and logs need after this")
    args = p.parse_args()
    for m in args.models:
        print(f"model {m}: {snapshot_download(m)}", flush=True)
    load_dataset("gsm8k", "main", split="test")  # as LatentMAS's data.load_gsm8k
    print("GSM8K test split cached", flush=True)
    hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset")  # as kvnet.longqa.load
    print("LongBench data cached", flush=True)
    free = shutil.disk_usage(Path.home()).free / 1e9
    if free < args.min_free_gb:
        print(f"PREFETCH: {free:.0f} GB free after the downloads, under the {args.min_free_gb:g} GB the run needs: stopping")
        sys.exit(3)
    print(f"prefetch: ok, {free:.0f} GB free")


if __name__ == "__main__":
    main()
