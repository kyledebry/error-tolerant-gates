"""Motional rows of the SSB error budget at the operating point of the 69 SSB blocks (RIDs 147781-155626).

``rows()`` returns the five allocations in the structure of the budget's ``components``: COM thermal occupation
and beyond-Lamb-Dicke error, COM heating, beam-path vibration, mode-frequency drift and the axial spectator mode.
Each value is the channel of ``src.analysis.error_channels.ssb_motion`` at the central calibration input; low and high are the
extremes over its one-standard-deviation excursions (window-sampling SEM for vibration).
"""

from __future__ import annotations

from typing import Dict, List

from src.analysis.error_channels import ssb_motion as motion


def _stage(parts: List[Dict], name: str, kind: str) -> Dict:
    values = [part[name] for part in parts]
    return dict(value=values[0], low=min(values), high=max(values), kind=kind)


def _row(key: str, label: str, parts: List[Dict], basis: str, source: str,
         kind: str = "isolated_channel_model") -> Dict:
    return dict(key=key, label=label, raw=_stage(parts, "raw", kind), detected=_stage(parts, "detected", kind),
                basis=basis, source=source, group="code_detected")


def rows() -> List[Dict]:
    """Budget rows ``motion_thermal``, ``motion_heating``, ``motion_vibration``, ``motion_mode_drift`` and
    ``spectator_modes``."""
    g = motion.gate_parameters()
    point = (f"exposure-weighted settings of the {motion.operating_point()['blocks']} SSB blocks "
             f"(loop {g['loop_s'] * 1e6:.2f} us, COM {g['mode_frequency_hz'] * 1e-6:.5f} MHz, force gap "
             f"{g['gap_s'] * 1e6:.2f} us), model force calibration")
    thermal = motion.thermal_channel()
    th = thermal["thermometry"]
    heating = motion.heating_channel()
    heat = heating["heating"]
    vibration = motion.vibration_channel()
    drift = motion.mode_drift_channel()
    precision = drift["precision"]
    spectator = motion.spectator_channel()
    stretch = spectator["thermometry"]
    return [
        _row("motion_thermal", "COM thermal and\nbeyond Lamb–Dicke", thermal["parts"],
             f"Exact all-orders, two-loop propagation at n-bar {th['nbar']:.4f} +/- {th['error']:.4f}. "
             "The range propagates COM thermometry at fixed gate settings.",
             f"{point[0].upper()}{point[1:]}; COM thermometry RID {th['rid']}"),
        _row("motion_heating", "COM motional heating", heating["parts"],
             f"First-order linear-force channel at {heat['rate']:.1f} +/- {heat['rate_error']:.1f} quanta/s.",
             f"{point[0].upper()}{point[1:]}; thermometry RIDs {heat['base']['rid']}/{heat['delayed']['rid']}"),
        _row("motion_vibration", "Beam-path vibration", vibration["parts"],
             f"Mean over {vibration['windows']} propagated windows from {vibration['records']} interferometer "
             "records. SEM conditional on those records; the detected SEM retains the covariance of wrong and "
             "accepted probabilities.",
             f"Interferometer records propagated at the {point}"),
        _row("motion_mode_drift", "Mode-frequency drift", drift["parts"],
             f"Gaussian COM offsets of {precision['sigma_hz']:.2f} +/- {precision['sigma_error_hz']:.2f} Hz rms: "
             f"exposure-weighted precision of the latest motional-frequency scan before each of the "
             f"{precision['matched_blocks']} SSB blocks ({precision['unique_scans']} distinct scans, all standard "
             "11-point scans). Uncertainty: sampling of the matched scans.",
             f"MotionalCatContrastVsPulseTime scans RIDs {motion.MODE_SCAN_RIDS[0]}-{motion.MODE_SCAN_RIDS[1]}; "
             f"{point}"),
        _row("spectator_modes", "Spectator modes", spectator["parts"],
             "Latest both-mode-cooled stretch thermometry, propagated with one mean-phase calibration held fixed "
             "for uncertainty excursions. Driven COM temperature remains in the COM thermal row.",
             f"RID {stretch['rid']}", kind="calibrated_model"),
    ]
