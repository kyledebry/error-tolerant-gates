"""Experiment registry management and programmatic access."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import fcntl
import os
import tempfile
import yaml
from config import REGISTRY_FILE


class ExperimentRegistry:
    """Manages tracking of experiments used in paper figures."""

    def __init__(self, registry_path: Path = REGISTRY_FILE):
        self.registry_path = Path(registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            self._save({})

    def _load(self) -> Dict[int, Dict[str, Any]]:
        if not self.registry_path.exists():
            return {}
        with open(self.registry_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {int(k): v for k, v in data.items()}

    def _save(self, data: Dict[int, Dict[str, Any]]):
        sorted_data = {int(k): data[k] for k in sorted(data.keys())}
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=self.registry_path.parent, delete=False) as f:
                temporary_path = Path(f.name)
                yaml.safe_dump(sorted_data, f, sort_keys=False, default_flow_style=False)
            os.chmod(temporary_path, 0o644)  # NamedTemporaryFile creates the file with mode 0600
            os.replace(temporary_path, self.registry_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def register_run(self, run: Any, figure_id: Optional[str] = None, notes: str = "") -> Dict[str, Any]:
        """Add or update an NDScan run in the registry."""
        # Serialize the complete read/modify/write transaction so concurrent
        # analyses preserve each other's figure associations.
        lock_path = self.registry_path.with_suffix(self.registry_path.suffix + ".lock")
        with open(lock_path, "a", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                return self._register_run(run, figure_id, notes)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _register_run(self, run: Any, figure_id: Optional[str], notes: str) -> Dict[str, Any]:
        data = self._load()
        rid = int(run.rid)
        
        entry = data.get(rid, {})
        entry["class_name"] = run.class_name
        entry["script_file"] = run.script_file
        
        if run.qubit_state is not None:
            entry["qubit_state"] = run.qubit_state
            entry["m_j"] = run.m_j
            entry["m_j_str"] = run.m_j_str

        figures: List[str] = entry.get("figures", [])
        if figure_id and figure_id not in figures:
            figures.append(figure_id)
        entry["figures"] = figures

        if notes and not entry.get("notes"):
            entry["notes"] = notes

        entry["local_file"] = str(Path(run.file_path).name)
        data[rid] = entry
        self._save(data)
        return entry

registry = ExperimentRegistry()
