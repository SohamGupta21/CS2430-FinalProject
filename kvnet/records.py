"""JSONL result files, robust to a run killed mid-write (torch-free).

read() skips a line that does not parse (a truncated last row) and says so on stderr instead of failing every reader
(analysis, controller fit, an agent resuming its own output). open_append() starts on a fresh line when the file ends
mid-row, so the next row is never glued onto the fragment.
"""

import json
import sys
from pathlib import Path


def scan(path):
    """(rows, line numbers that did not parse)."""
    rows, bad = [], []
    with open(path) as f:
        for k, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad.append(k)
    return rows, bad


def read(*paths):
    rows = []
    for p in paths:
        got, bad = scan(p)
        rows += got
        if bad:
            print(f"warning: {p}: skipped {len(bad)} unparseable line(s) {bad[:5]}{' ...' if len(bad) > 5 else ''} "
                  "(a run killed mid-write?)", file=sys.stderr)  # fmt: skip
    return rows


def open_append(path):
    """open(path, "a"), first ending a partial last line so the next row starts fresh; creates the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            partial = f.read(1) != b"\n"
        if partial:
            with open(path, "a") as f:
                f.write("\n")
    return open(path, "a")
