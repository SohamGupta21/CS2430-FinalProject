"""Import shim for third_party/LatentMAS (kept unmodified).

Puts it on sys.path and stubs `vllm` when absent (Mac/CPU): latent_mas.py imports
vllm.SamplingParams unconditionally but the HF path only constructs it.

Run upstream CLI:  python -m kvnet.lm --method latent_mas --model_name Qwen/Qwen3-0.6B ...
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "LatentMAS"))

try:
    import vllm  # noqa: F401
except ImportError:
    stub = types.ModuleType("vllm")
    stub.SamplingParams = lambda **kw: kw
    sys.modules["vllm"] = stub  # no LLM attr -> models.py sets _HAS_VLLM=False

if __name__ == "__main__":
    import argparse

    import run

    # run.py restricts --model_name to Qwen3-4B/14B; nothing else depends on it (prompts only need "qwen")
    _add = argparse.ArgumentParser.add_argument
    argparse.ArgumentParser.add_argument = lambda self, *a, **kw: _add(
        self, *a, **{k: v for k, v in kw.items() if not (k == "choices" and "--model_name" in a)}
    )
    run.main()
