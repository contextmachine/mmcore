"""Serialization and timing statistics shared by native workers and the parent."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np


def plain(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(obj, default=plain, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
        + b"\n"
    )
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=5, mtime=0)
    temp = path.with_suffix(".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(samples):
    if not samples:
        return {}
    q1, median, q3 = np.quantile(samples, [0.25, 0.5, 0.75])
    return dict(n=len(samples), q1=q1, median=median, q3=q3, runs_ms=samples)
