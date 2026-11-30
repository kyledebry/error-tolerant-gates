"""Loading of experiment runs from data/raw/."""

from pathlib import Path
from typing import Optional

from config import RAW_DATA_DIR
from registry.manager import registry
from src.data.ndscan_parser import NDScanRun, parse_ndscan_h5


def fetch_experiment(rid: int) -> Path:
    """Path of the HDF5 file of run ``rid`` in data/raw/."""
    matches = sorted(RAW_DATA_DIR.glob(f"{rid:09d}-*.h5"))
    if not matches:
        raise FileNotFoundError(f"No HDF5 file for RID {rid} in {RAW_DATA_DIR}")
    return matches[0]


def load_experiment(
    rid: int,
    figure_id: Optional[str] = None,
    notes: str = "",
    sort_by_axis: bool = True,
) -> NDScanRun:
    """Load a run by RID and record it in the registry under ``figure_id``."""
    local_path = fetch_experiment(rid)
    run = parse_ndscan_h5(local_path, sort_by_axis=sort_by_axis)
    registry.register_run(run, figure_id=figure_id, notes=notes)
    return run
