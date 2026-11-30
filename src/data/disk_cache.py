"""Disk cache for slow analysis calls (fits, bootstraps), so restyling a figure reuses them.

The key covers the function, its arguments, the analysis source (every .py under src/, and config/
except style.py), any extra input files named in the decorator and the sorted names of the run files in
data/raw (several analyses select their runs by scanning that directory, and a cached result may call one
of them, so adding or removing a run file invalidates every entry). The contents of the run files are not
hashed: they are keyed by RID in the source and do not change. Entries live in
.cache/analysis/ (gitignored). Set FIGURE_CACHE=0 to recompute without reading or writing it.
"""

from __future__ import annotations

import functools
import hashlib
import os
import pickle
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".cache" / "analysis"


def source_hash() -> str:
    digest = hashlib.sha256()
    files = [*(REPO_ROOT / "src").rglob("*.py"), *(REPO_ROOT / "config").glob("*.py")]
    for path in sorted(p for p in files if p.name != "style.py"):
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def raw_listing() -> bytes:
    """Sorted names (no paths) of the run files in data/raw."""
    return "\n".join(sorted(p.name for p in (REPO_ROOT / "data" / "raw").glob("*.h5"))).encode()


def disk_cached(*inputs: str):
    """Cache the decorated function's result on disk; `inputs` are extra repo-relative files it reads."""
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if os.environ.get("FIGURE_CACHE", "1") == "0":
                return func(*args, **kwargs)
            digest = hashlib.sha256(source_hash().encode())
            digest.update(f"{func.__module__}.{func.__qualname__}".encode())
            digest.update(pickle.dumps((args, sorted(kwargs.items())), protocol=4))
            digest.update(raw_listing())
            for name in inputs:
                path = REPO_ROOT / name
                digest.update(path.read_bytes() if path.exists() else b"<missing>")
            path = CACHE_DIR / f"{func.__qualname__}-{digest.hexdigest()[:20]}.pkl"
            if path.exists():
                return pickle.loads(path.read_bytes())
            result = func(*args, **kwargs)
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pickle.dumps(result, protocol=4))
            return result

        wrapper.uncached = func
        return wrapper
    return decorate
