"""Parser for ARTIQ NDScan HDF5 experiment files."""

from dataclasses import dataclass, field
from fractions import Fraction
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import h5py
import numpy as np


@dataclass
class NDScanRun:
    """Structured representation of an NDScan experiment run."""

    rid: int
    file_path: Path
    class_name: str
    script_file: str
    start_time: Optional[float] = None
    run_time: Optional[float] = None
    
    axes: Dict[str, np.ndarray] = field(default_factory=dict)
    axis_metadata: List[Dict[str, Any]] = field(default_factory=list)
    
    channels: Dict[str, np.ndarray] = field(default_factory=dict)
    channel_errors: Dict[str, np.ndarray] = field(default_factory=dict)
    channel_metadata: Dict[str, Any] = field(default_factory=dict)

    raw_axes: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_channels: Dict[str, np.ndarray] = field(default_factory=dict)
    raw_channel_errors: Dict[str, np.ndarray] = field(default_factory=dict)
    analysis_results: Dict[str, Any] = field(default_factory=dict)
    
    params: Dict[str, Any] = field(default_factory=dict)
    raw_overrides: Dict[str, Any] = field(default_factory=dict)

    @property
    def qubit_state(self) -> Optional[float]:
        for key in [
            "readout_qudit.QuditSPAM.qubit_state",
            "readout_erasures.ErasureSPAM.qubit_state",
            "qubit_state",
        ]:
            if key in self.params:
                val = self.params[key]
                try:
                    return float(val)
                except (ValueError, TypeError):
                    return None
        return None

    @property
    def m_j(self) -> Optional[float]:
        qs = self.qubit_state
        if qs is not None:
            return abs(2.5 - qs)
        return None

    @property
    def m_j_str(self) -> str:
        mj = self.m_j
        if mj is None:
            return ""
        frac = Fraction(mj).limit_denominator(10)
        return str(frac)

    @property
    def analysis_phase_turns(self) -> Optional[np.ndarray]:
        for k in ["axis_0", "logical_qubit_gate.LogicalQubitGate.analysis_phase"]:
            if k in self.axes:
                return self.axes[k]
        return None

    @property
    def analysis_phase_rad(self) -> Optional[np.ndarray]:
        turns = self.analysis_phase_turns
        if turns is not None:
            return turns * (2.0 * np.pi)
        return None

    @property
    def parity(self) -> Optional[np.ndarray]:
        for k in ["readout_Parity", "channel_readout_Parity", "Parity"]:
            if k in self.channels:
                return self.channels[k]
        return None

    @property
    def parity_err(self) -> Optional[np.ndarray]:
        for k in ["readout_Parity", "channel_readout_Parity", "Parity"]:
            if k in self.channel_errors:
                return self.channel_errors[k]
        return None


def _decode(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return val


def parse_ndscan_h5(file_path: Path, sort_by_axis: bool = True) -> NDScanRun:
    """Parse an ARTIQ NDScan HDF5 file into a structured NDScanRun."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"HDF5 file does not exist: {file_path}")

    with h5py.File(file_path, "r") as h5:
        rid = int(h5["rid"][()]) if "rid" in h5 else 0
        start_time = float(h5["start_time"][()]) if "start_time" in h5 else None
        run_time = float(h5["run_time"][()]) if "run_time" in h5 else None

        class_name = ""
        script_file = ""
        ndscan_params: Dict[str, Any] = {}
        
        if "expid" in h5:
            expid_raw = _decode(h5["expid"][()])
            try:
                expid = json.loads(expid_raw)
                class_name = expid.get("class_name", "")
                script_file = expid.get("file", "")
                args = expid.get("arguments", {})
                if "ndscan_params" in args:
                    ndscan_params = json.loads(args["ndscan_params"])
            except Exception:
                pass

        resolved_params: Dict[str, Any] = {}
        raw_overrides = ndscan_params.get("overrides", {})
        for param_key, override_entries in raw_overrides.items():
            if isinstance(override_entries, list) and len(override_entries) > 0:
                resolved_params[param_key] = override_entries[0].get("value")
            else:
                resolved_params[param_key] = override_entries

        datasets_grp = h5.get("datasets", {})
        rid_prefix = f"ndscan.rid_{rid}."
        
        axes_meta_raw = datasets_grp.get(f"{rid_prefix}axes")
        axes_meta = []
        if axes_meta_raw is not None:
            try:
                axes_meta = json.loads(_decode(axes_meta_raw[()]))
            except Exception:
                pass

        channels_meta_raw = datasets_grp.get(f"{rid_prefix}channels")
        channels_meta = {}
        if channels_meta_raw is not None:
            try:
                channels_meta = json.loads(_decode(channels_meta_raw[()]))
            except Exception:
                pass

        points_prefix = f"{rid_prefix}points."
        point_prefix = f"{rid_prefix}point."
        sort_indices = None
        axes_data: Dict[str, np.ndarray] = {}
        raw_axes_data: Dict[str, np.ndarray] = {}

        # Parse all scan axes (axis_0, axis_1, ...)
        axis_idx = 0
        while True:
            axis_k = f"{points_prefix}axis_{axis_idx}"
            if axis_k not in datasets_grp:
                break
            raw_axis = np.array(datasets_grp[axis_k][()], dtype=float)
            raw_axes_data[f"axis_{axis_idx}"] = raw_axis

            if axis_idx == 0:
                if sort_by_axis:
                    sort_indices = np.argsort(raw_axis)
                    axes_data["axis_0"] = raw_axis[sort_indices]
                else:
                    axes_data["axis_0"] = raw_axis
            else:
                if sort_by_axis and sort_indices is not None and len(raw_axis) == len(sort_indices):
                    axes_data[f"axis_{axis_idx}"] = raw_axis[sort_indices]
                else:
                    axes_data[f"axis_{axis_idx}"] = raw_axis

            if axes_meta and axis_idx < len(axes_meta):
                fqn = axes_meta[axis_idx].get("param", {}).get("fqn")
                if fqn:
                    raw_axes_data[fqn] = raw_axis
                    axes_data[fqn] = axes_data[f"axis_{axis_idx}"]

            axis_idx += 1

        channels_data: Dict[str, np.ndarray] = {}
        channel_errors: Dict[str, np.ndarray] = {}
        raw_channels_data: Dict[str, np.ndarray] = {}
        raw_channel_errors: Dict[str, np.ndarray] = {}

        has_points = any(k.startswith(points_prefix) for k in datasets_grp.keys())
        has_single_point = any(k.startswith(point_prefix) for k in datasets_grp.keys())

        if has_points:
            for k in datasets_grp.keys():
                if not k.startswith(points_prefix):
                    continue
                channel_name = k[len(points_prefix):]
                if channel_name.startswith("axis_"):
                    continue

                try:
                    raw_arr = np.array(datasets_grp[k][()], dtype=float)
                except (ValueError, TypeError):
                    continue

                arr = raw_arr
                if sort_by_axis and sort_indices is not None and len(arr) == len(sort_indices):
                    arr = arr[sort_indices]

                if channel_name.endswith("_err"):
                    base_name = channel_name[:-4]
                    clean_name = base_name.replace("channel_", "")
                    channel_errors[clean_name] = arr
                    channel_errors[channel_name] = arr
                    raw_channel_errors[clean_name] = raw_arr
                    raw_channel_errors[channel_name] = raw_arr
                    if clean_name.startswith("_"):
                        channel_errors[clean_name.lstrip("_")] = arr
                        raw_channel_errors[clean_name.lstrip("_")] = raw_arr
                else:
                    clean_name = channel_name.replace("channel_", "")
                    channels_data[clean_name] = arr
                    channels_data[channel_name] = arr
                    raw_channels_data[clean_name] = raw_arr
                    raw_channels_data[channel_name] = raw_arr
                    if clean_name.startswith("_"):
                        channels_data[clean_name.lstrip("_")] = arr
                        raw_channels_data[clean_name.lstrip("_")] = raw_arr
        elif has_single_point:
            # Single-point experiment
            pt = None
            for p_key in ["logical_qubit_gate.LogicalQubitGate.pulse_time", "pulse_time"]:
                if p_key in resolved_params:
                    pt = float(resolved_params[p_key])
                    break
            if pt is not None:
                axes_data["axis_0"] = np.array([pt])
                raw_axes_data["axis_0"] = np.array([pt])
            else:
                axes_data["axis_0"] = np.array([0.0])
                raw_axes_data["axis_0"] = np.array([0.0])

            for k in datasets_grp.keys():
                if not k.startswith(point_prefix):
                    continue
                channel_name = k[len(point_prefix):]
                if channel_name.startswith("axis_"):
                    continue

                try:
                    raw_arr = np.atleast_1d(np.array(datasets_grp[k][()], dtype=float))
                except (ValueError, TypeError):
                    continue

                arr = raw_arr
                if channel_name.endswith("_err"):
                    base_name = channel_name[:-4]
                    clean_name = base_name.replace("channel_", "")
                    channel_errors[clean_name] = arr
                    channel_errors[channel_name] = arr
                    raw_channel_errors[clean_name] = raw_arr
                    raw_channel_errors[channel_name] = raw_arr
                    if clean_name.startswith("_"):
                        channel_errors[clean_name.lstrip("_")] = arr
                        raw_channel_errors[clean_name.lstrip("_")] = raw_arr
                else:
                    clean_name = channel_name.replace("channel_", "")
                    channels_data[clean_name] = arr
                    channels_data[channel_name] = arr
                    raw_channels_data[clean_name] = raw_arr
                    raw_channels_data[channel_name] = raw_arr
                    if clean_name.startswith("_"):
                        channels_data[clean_name.lstrip("_")] = arr
                        raw_channels_data[clean_name.lstrip("_")] = raw_arr

        # Parse analysis_result datasets if present
        analysis_results: Dict[str, Any] = {}
        analysis_prefix = f"{rid_prefix}analysis_result."
        for ds_name in datasets_grp.keys():
            if ds_name.startswith(analysis_prefix):
                key = ds_name[len(analysis_prefix):]
                val = datasets_grp[ds_name][()]
                analysis_results[key] = val

        return NDScanRun(
            rid=rid,
            file_path=file_path,
            class_name=class_name,
            script_file=script_file,
            start_time=start_time,
            run_time=run_time,
            axes=axes_data,
            axis_metadata=axes_meta,
            channels=channels_data,
            channel_errors=channel_errors,
            channel_metadata=channels_meta,
            raw_axes=raw_axes_data,
            raw_channels=raw_channels_data,
            raw_channel_errors=raw_channel_errors,
            analysis_results=analysis_results,
            params=resolved_params,
            raw_overrides=raw_overrides,
        )
