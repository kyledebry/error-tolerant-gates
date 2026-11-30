#!/usr/bin/env python3
"""Regenerate the manuscript figures into exports/."""

import argparse
import importlib
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIGURES = {
    "main": [
        "figures.main.fig_logical_overview",
        "figures.main.fig_logical_entangling_gate",
        "figures.main.fig_logical_clifford_rb",
        "figures.main.fig_logical_limits",
    ],
    "methods": [
        "figures.methods.fig_codeword_resilience",
        "figures.methods.fig_entangling_gate_implementation",
        "figures.methods.fig_error_correction_sequence",
        "figures.methods.fig_single_qubit_gates",
        "figures.methods.fig_error_budget_calibrations",
    ],
    "supplement": [
        "figures.supplement.fig_logical_gate_sequence_timed",
        "figures.supplement.fig_raman_internal_transitions",
        "figures.supplement.fig_polarization_ratio",
        "figures.supplement.fig_spin_flip_rate",
        "figures.supplement.fig_two_ion_displacement_rates",
    ],
}


def build(module_name: str) -> bool:
    print(f"\n--- Building {module_name} ---")
    start = time.time()
    try:
        importlib.import_module(module_name).build_figure(save=True)
    except Exception:
        traceback.print_exc()
        return False
    print(f"Completed {module_name} in {time.time() - start:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=sorted(FIGURES), help="build one section only")
    parser.add_argument("--fig", help="build figures whose module name contains this string")
    args = parser.parse_args()

    targets = [m for category, modules in FIGURES.items() for m in modules
               if args.category in (None, category) and (args.fig is None or args.fig in m)]
    if not targets:
        sys.exit("No figure matches the request.")
    failed = [m for m in targets if not build(m)]
    print(f"\n{len(targets) - len(failed)}/{len(targets)} figures built.")
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
