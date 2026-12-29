"""Atomic run data and deterministic, ordered process mapping."""
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def parallel(fn, tasks, workers):
    if not workers or workers == 1:
        yield from map(fn, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(fn, tasks)


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as tmp:
        dest = Path(tmp.name)
    try:
        yield dest
        dest.replace(path)
    finally:
        dest.unlink(missing_ok=True)


def npz(path, **data):
    with atomic(path) as tmp:
        np.savez_compressed(tmp, **data)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def record(path, data):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
