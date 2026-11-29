"""Download everything a session needs before its first step (scripts/session.sh prefetch, on both hosts): the plan's
models, GSM8K's test split and LongBench's data, then check the free disk. A download or space problem then shows in
the session's first minutes, not hours into it. Short of space, it first clears caches that are safe to lose (apt's
packages, old journal logs, pip's cache, uv's unused entries) and checks again; still short, it prints what fills the
disk and exits 3 (the session stops). The T4 pair is the midterm's, with 100 GB disks; newer pairs get 200 GB.

  python -m kvnet.prefetch --models Qwen/Qwen3-1.7B Qwen/Qwen3-4B [--min_free_gb 10]
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

HOME = Path.home()


def free_gb():
    return shutil.disk_usage(HOME).free / 1e9


def clear_caches():
    """Caches a run never needs again: freed without touching models, results or the environment."""
    for cmd in (["sudo", "-n", "apt-get", "clean"], ["sudo", "-n", "journalctl", "--vacuum-size=200M"],
                [str(HOME / ".local/bin/uv"), "cache", "prune"]):  # fmt: skip
        try:  # best effort: a command missing or not allowed here is skipped
            subprocess.run(cmd, capture_output=True, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    shutil.rmtree(HOME / ".cache/pip", ignore_errors=True)


def disk_report():
    """What fills the disk: the biggest folders a person would look at first (nothing is deleted)."""
    try:
        print(subprocess.run(["df", "-h", str(HOME)], capture_output=True, text=True).stdout)
        places = [*HOME.glob(".cache/*"), *HOME.glob("kvnet/results*"), HOME / "kvnet/.venv", *Path("/opt").glob("*")]
        out = subprocess.run(["du", "-sh", *map(str, places)], capture_output=True, text=True, timeout=600).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  (no disk report: {e})")
        return
    for line in sorted(out, key=lambda x: float(x.split()[0][:-1] or 0) * {"K": 1e-6, "M": 1e-3, "G": 1, "T": 1e3}.get(x.split()[0][-1], 1e-9))[-15:]:
        print(f"  {line}")


def main():
    p = argparse.ArgumentParser(description="download a session's models and data, then check the free disk")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--min_free_gb", type=float, default=10.0,
                   help="free space the run still needs after the downloads (results and logs: a few GB)")
    args = p.parse_args()
    for m in args.models:
        print(f"model {m}: {snapshot_download(m)}", flush=True)
    load_dataset("gsm8k", "main", split="test")  # as LatentMAS's data.load_gsm8k
    print("GSM8K test split cached", flush=True)
    hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset")  # as kvnet.longqa.load
    print("LongBench data cached", flush=True)
    if (free := free_gb()) < args.min_free_gb:
        print(f"prefetch: {free:.1f} GB free, under {args.min_free_gb:g} GB: clearing caches safe to lose", flush=True)
        clear_caches()
        free = free_gb()
    if free < args.min_free_gb:
        print(f"PREFETCH: {free:.1f} GB free after clearing caches, under the {args.min_free_gb:g} GB the run needs: stopping")
        print("what fills the disk (nothing deleted; the fix for the midterm's T4 pair: HANDOFF.md / docs, 'disk'):")
        disk_report()
        sys.exit(3)
    print(f"prefetch: ok, {free:.0f} GB free")


if __name__ == "__main__":
    main()
