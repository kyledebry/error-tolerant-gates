"""Python-Julia simulation bridge (JuliaCall) and the cache of simulation results.

The Julia sources and their package environment (``Project.toml``/``Manifest.toml``,
Julia 1.10) are in ``julia/``. ``get_julia_session`` is the only place that starts Julia.
``cached_simulation`` stores each result under ``results/simulations/``, keyed by a hash
of its inputs, so a simulation runs once and later builds reuse it.

Environment:
    GATE_FIGURES_NO_JULIA=1   never start Julia; a missing cached result is an error.
    PYTHON_JULIACALL_EXE      Julia executable (default: ``julia`` on PATH).
    JULIA_DEPOT_PATH          package depot (Julia's default if unset).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Optional

import numpy as np

from config import RESULTS_DIR
from config.motional import COM_FREQUENCY_HZ

REPO_ROOT = Path(__file__).resolve().parents[2]
JULIA_DIR = REPO_ROOT / "julia"
SIMULATION_DIR = RESULTS_DIR / "simulations"
# Module GateSimulation: gate_simulation.jl and the files it includes.
GATE_SIMULATION_SOURCES = ("gate_simulation.jl", "EntanglingGateLindblad.jl", "full_ld3.jl",
                           "rid_oold.jl", "com_heating_channel.jl")

_JULIA_SESSION: Optional[Any] = None


class JuliaDisabledError(RuntimeError):
    """Raised instead of starting Julia when GATE_FIGURES_NO_JULIA=1."""


def _find_julia_exe() -> str:
    """Julia executable: PYTHON_JULIACALL_EXE, else ``julia`` on PATH."""
    if "PYTHON_JULIACALL_EXE" in os.environ:
        return os.environ["PYTHON_JULIACALL_EXE"]
    executable = shutil.which("julia")
    if executable:
        return executable
    raise RuntimeError("Julia executable not found: install Julia 1.10 or set PYTHON_JULIACALL_EXE")


def julia_source_digest(*names: str) -> str:
    """SHA-256 of the named files in ``julia/`` (with the package manifest)."""
    digest = hashlib.sha256()
    for name in (*names, "Manifest.toml"):
        digest.update(name.encode())
        digest.update((JULIA_DIR / name).read_bytes())
    return digest.hexdigest()


def get_julia_session(purpose: str | None = None) -> Any:
    """Start (once) and return the JuliaCall session with ``julia/gate_simulation.jl`` loaded.

    ``purpose`` names the result being computed, for the error raised when Julia is disabled.
    """
    global _JULIA_SESSION
    if _JULIA_SESSION is not None:
        return _JULIA_SESSION
    if os.environ.get("GATE_FIGURES_NO_JULIA") == "1":
        what = f" ({purpose})" if purpose else ""
        raise JuliaDisabledError(
            f"A simulation result{what} is not cached under results/simulations/ and Julia is "
            "disabled (GATE_FIGURES_NO_JULIA=1). Run once without GATE_FIGURES_NO_JULIA to compute "
            "it (needs Julia 1.10 and the Python package juliacall); later builds reuse the result.")

    os.environ.setdefault("PYTHON_JULIACALL_EXE", _find_julia_exe())
    os.environ.setdefault("PYTHON_JULIACALL_PROJECT", str(JULIA_DIR))
    # PythonCall uses this interpreter; it must not create a Conda environment in julia/.
    os.environ.setdefault("JULIA_CONDAPKG_BACKEND", "Null")
    os.environ.setdefault("JULIA_PYTHONCALL_EXE", sys.executable)
    # Install the pinned packages into the depot if they are missing (no-op otherwise).
    subprocess.run([os.environ["PYTHON_JULIACALL_EXE"], f"--project={os.environ['PYTHON_JULIACALL_PROJECT']}",
                    "--startup-file=no", "-e", "import Pkg; Pkg.instantiate()"], check=True)

    from juliacall import Main as jl

    jl.seval(f'include("{(JULIA_DIR / "gate_simulation.jl").as_posix()}")')
    jl.seval("using .GateSimulation")
    frequency = float(jl.GateSimulation.EntanglingGateLindblad.omega_c) / (2 * np.pi)
    if not np.isclose(frequency, COM_FREQUENCY_HZ, rtol=0, atol=1e-6):
        raise RuntimeError("Python/Julia COM frequencies disagree")
    jl.seval("using LinearAlgebra; BLAS.set_num_threads(1)")
    _JULIA_SESSION = jl
    return _JULIA_SESSION


def rounded(value, digits: int = 12):
    """``value`` with every float rounded to ``digits`` significant digits (for cache keys of fitted inputs)."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.{digits}g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def simulation_digest(key: dict) -> str:
    """16-hex-digit hash of a JSON-serializable simulation key."""
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def cached_simulation(name: str, key: dict, compute: Callable[[], dict]) -> dict:
    """Result of ``compute()``, stored as ``results/simulations/{name}_{digest}.json``.

    ``key`` holds every input that determines the result (parameters, model version,
    hashes of input records and Julia sources). ``compute`` returns a JSON-serializable
    dict; the stored result adds ``key`` and ``cache_key``.
    """
    digest = simulation_digest(key)
    path = SIMULATION_DIR / f"{name}_{digest}.json"
    if not path.exists():
        result = dict(compute(), key=key, cache_key=digest)
        SIMULATION_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.replace(partial, path)
    return json.loads(path.read_text())
