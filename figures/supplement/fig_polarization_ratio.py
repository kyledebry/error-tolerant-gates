"""Supplementary figure: Raman spectra and Rabi flopping for Delta-m = 2 and Delta-m = 1 transitions.

Measures the internal state transitions in the 40Ca+ D_5/2 manifold initialized in |-5/2>:
  - (a) Delta-m = 2 detuning spectrum (RID 106287) centered near 13.89 MHz.
  - (b) Delta-m = 2 Rabi flopping (RID 106284) vs pulse duration (µs).
  - (c) Delta-m = 1 detuning spectrum (RID 106274) centered near 6.98 MHz.
  - (d) Delta-m = 1 Rabi flopping (RID 106283) vs pulse duration (µs).

Used to extract the ratio of vertically-polarized light (pi) to horizontally-polarized light (H).
"""

import json
from dataclasses import replace
from pathlib import Path
import sys
from typing import Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

from config import EXPORTS_DIR
from config.style import (COLORS, SINGLE_COL_WIDTH, add_panel_label, apply_style,
                          style_data_axes, style_figure_text)
from src.analysis.calibrations.polarization import (
    PolarizationAnalysisResult,
    analyze_polarization_experiments,

)
from src.analysis.calibrations.raman_polarization_spectrum import (
    archived_light_shifts, calibrate_optical_spectrum, optical_survival,
)
from src.data.loader import fetch_experiment, load_experiment

FIGURE_ID = "supplement.fig_polarization_ratio"
DEFAULT_SPEC_M2_RID = 106287
DEFAULT_RABI_M2_RID = 106284
DEFAULT_SPEC_M1_RID = 106274
DEFAULT_RABI_M1_RID = 106283


def build_figure(
    spec_m2_rid: int = DEFAULT_SPEC_M2_RID,
    rabi_m2_rid: int = DEFAULT_RABI_M2_RID,
    spec_m1_rid: int = DEFAULT_SPEC_M1_RID,
    rabi_m1_rid: int = DEFAULT_RABI_M1_RID,
    figsize: Tuple[float, float] = (SINGLE_COL_WIDTH, 2.75),
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> Tuple[plt.Figure, PolarizationAnalysisResult]:
    """Build and export the 4-panel Raman spectroscopy and Rabi flopping figure."""
    apply_style()

    # Load experimental runs with provenance tracking
    run_spec_m2 = load_experiment(spec_m2_rid, figure_id=FIGURE_ID)
    run_rabi_m2 = load_experiment(rabi_m2_rid, figure_id=FIGURE_ID)
    run_spec_m1 = load_experiment(spec_m1_rid, figure_id=FIGURE_ID)
    run_rabi_m1 = load_experiment(rabi_m1_rid, figure_id=FIGURE_ID)

    analysis_res = analyze_polarization_experiments(
        run_spec_m2=run_spec_m2,
        run_rabi_m2=run_rabi_m2,
        run_spec_m1=run_spec_m1,
        run_rabi_m1=run_rabi_m1,
    )

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.11, top=0.935,
                        wspace=0.22, hspace=0.48)
    # The archive supplies the Jz2 calibration of the scans themselves.
    nominal = archived_light_shifts(fetch_experiment(spec_m2_rid))
    for rid in (rabi_m2_rid, spec_m1_rid, rabi_m1_rid):
        np.testing.assert_allclose(archived_light_shifts(fetch_experiment(rid)), nominal)
    prefix = "motional_cat.MotionalCatState."
    calibration = calibrate_optical_spectrum(
        nominal, analysis_res.spec_m1.f0_hz,
        float(run_rabi_m2.params[prefix + "detuning"]), analysis_res.rabi_m2.frequency_hz,
        float(run_rabi_m1.params[prefix + "detuning"]), analysis_res.rabi_m1.frequency_hz,
    )
    slices = {}
    for row, (spec_run, rabi_run, spectrum, rabi, color) in enumerate((
        (run_spec_m2, run_rabi_m2, analysis_res.spec_m2, analysis_res.rabi_m2, COLORS["blue"]),
        (run_spec_m1, run_rabi_m1, analysis_res.spec_m1, analysis_res.rabi_m1, COLORS["vermillion"]),
    )):
        ax_spec, ax_rabi = axes[row]
        prefix = "motional_cat.MotionalCatState."
        probe_time = float(spec_run.params[prefix + "pulse_time"])
        rabi_probe = float(rabi_run.params[prefix + "detuning"])
        f_dense = np.linspace(spectrum.det_hz.min(), spectrum.det_hz.max(), 1201)
        theory, norms = optical_survival(f_dense, probe_time, calibration, return_norm=True)
        ax_spec.plot(f_dense / 1e6, theory, color=color, linewidth=1.0, zorder=2)
        ax_spec.errorbar(spectrum.det_hz / 1e6, spectrum.p_data, yerr=spectrum.err_data,
                         fmt="o", markersize=2.3, color=color, capsize=0,
                         elinewidth=0.6, zorder=3)
        ax_spec.set(xlabel="Beat frequency (MHz)", ylabel="Bright probability",
                    xlim=(f_dense[0] / 1e6, f_dense[-1] / 1e6))
        ax_spec.xaxis.set_major_locator(ticker.MaxNLocator(3))
        ax_spec.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f" if row else "%.1f"))
        ax_spec.text(0.05, 0.08, f"{probe_time * 1e6:g} µs", transform=ax_spec.transAxes,
                     fontsize=6, ha="left", va="bottom")

        t_us = rabi.t_data * 1e6
        dense_us = np.linspace(0.0, t_us.max() * 1.02, 600)
        ax_rabi.plot(dense_us, rabi.eval(dense_us * 1e-6), color=color, linewidth=1.0, zorder=2)
        ax_rabi.errorbar(t_us, rabi.p_data, yerr=rabi.err_data, fmt="o", markersize=2.3,
                         color=color, capsize=0, elinewidth=0.6, zorder=3)
        ax_rabi.set(xlabel="Pulse duration (µs)", xlim=(0.0, dense_us[-1]))
        ax_rabi.xaxis.set_major_locator(ticker.MaxNLocator(3))
        slices[str(spectrum.delta_m)] = dict(
            spectrum_rid=spectrum.rid, rabi_rid=rabi.rid, probe_time_s=probe_time,
            resonance_hz=spectrum.f0_hz, rabi_probe_hz=rabi_probe,
            measured_rabi_frequency_hz=rabi.frequency_hz,
            optical_calibration=calibration.to_dict(), floquet_order=6,
            maximum_norm_error=float(np.max(abs(norms - 1))),
            model="Full periodic spin-5/2 optical Raman Hamiltonian; "
                  "archived Jz2 light shifts transferred using strong Rabi calibration, "
                  "pi component from weak Rabi calibration; no secondary-dip fit",

        )

    secondary_center = analysis_res.spec_m1.f0_hz + calibration.kappa_hz.sum()
    secondary_grid = np.linspace(secondary_center - 8e3, secondary_center + 8e3, 321)
    probe_time = slices["1"]["probe_time_s"]
    predicted = optical_survival(secondary_grid, probe_time, calibration)
    secondary_frequency = float(secondary_grid[np.argmin(predicted)])
    zero_pi = optical_survival([secondary_frequency], probe_time,
                               replace(calibration, vertical_field_ratio=0.0))[0]
    slices["1"]["secondary_dip"] = dict(
        frequency_hz=secondary_frequency, survival=float(predicted.min()),
        zero_pi_survival=float(zero_pi),
        interpretation="Persists without pi leakage: off-resonant sigma Raman terms supply most of the secondary resonance",
    )

    for ax, label in zip(axes.flat, "abcd"):
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([0, 0.5, 1])
        style_data_axes(ax)
        add_panel_label(ax, label, x=0.0, y=1.03)
    style_figure_text(fig)
    fig.spectrum_slices = slices
    fig.spectrum_calibration = calibration

    if save:
        export_folder = Path(output_dir or (EXPORTS_DIR / "supplement"))
        export_folder.mkdir(parents=True, exist_ok=True)

        pdf_path = export_folder / "fig_polarization_ratio.pdf"
        png_path = export_folder / "fig_polarization_ratio.png"

        with plt.rc_context({"savefig.bbox": None}):
            fig.savefig(pdf_path, dpi=600)
            fig.savefig(png_path, dpi=600)
        print(f"Exported: {pdf_path}")
        print(f"Exported: {png_path}")

        # Also save results to results/
        results_dir = REPO_ROOT / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        txt_path = results_dir / "polarization_ratio_results.txt"
        json_path = results_dir / "polarization_ratio_results.json"

        report_text = format_polarization_report(analysis_res)
        report_text += "\n\nSPECTROSCOPY THEORY SLICES\n"
        report_text += (f"Archived kappa_b/(2*pi): {nominal / 1e3} kHz.\n"
                        f"Common intensity transfer factor from b: {calibration.power_scale:.6f}.\n"
                        f"Calibrated kappa_b/(2*pi): {calibration.kappa_hz / 1e3} kHz.\n"
                        f"Zeeman frequency: {calibration.zeeman_hz / 1e6:.9f} MHz.\n"
                        f"Equal pi-field amplitude ratio from d: {calibration.vertical_field_ratio:.8f}.\n"
                        "Full optical coupling matrices; no internal-transition rotating-wave approximation.\n"
                        "Floquet harmonics -6,...,+6. Motion and technical noise are omitted.\n"
                        "No position, linewidth, depth or background is fitted to the secondary dip.\n")
        secondary = slices["1"]["secondary_dip"]
        report_text += (f"Secondary resonance: {secondary['frequency_hz'] / 1e6:.6f} MHz, "
                        f"survival {secondary['survival']:.4f}; "
                        f"survival with pi leakage removed {secondary['zero_pi_survival']:.4f}.\n"
                        "This secondary feature persists at zero pi leakage; "
                        "two weak Delta-m=1 couplings alone are not its dominant contribution in this model.\n")
        for delta_m, settings in slices.items():
            report_text += (f"Delta-m={delta_m}: probe {settings['probe_time_s'] * 1e6:g} us, "
                            f"maximum norm error {settings['maximum_norm_error']:.3g}.\n")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report_text.rstrip() + "\n")

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(dict(analysis_res.to_dict(), spectrum_slices=slices), f, indent=2)

        print(f"Saved fit report to: {txt_path}")
        print(f"Saved JSON metrics to: {json_path}")

    return fig, analysis_res


def format_polarization_report(res: PolarizationAnalysisResult) -> str:
    """Format comprehensive text report of polarization ratio analysis."""
    lines = []
    lines.append("=" * 82)
    lines.append("POLARIZATION RATIO ANALYSIS REPORT: DELTA-M = 2 VS DELTA-M = 1 RAMAN COUPLING")
    lines.append("=" * 82)
    lines.append("")
    lines.append("1. SPECTROSCOPIC CALIBRATION (RESONANCE CENTERS & FOURIER WIDTHS)")
    lines.append(f"  Delta-m = 2 Spectrum (RID {res.spec_m2.rid}):")
    lines.append(f"    Resonance center f_0: {res.spec_m2.f0_hz / 1e6:.6f} +/- {res.spec_m2.f0_hz_err / 1e6:.6f} MHz")
    lines.append(f"    Fourier width w:      {res.spec_m2.width_hz / 1e3:.2f} +/- {res.spec_m2.width_hz_err / 1e3:.2f} kHz")
    lines.append(f"    Dip depth:            {res.spec_m2.depth:.4f} +/- {res.spec_m2.depth_err:.4f}")
    lines.append(f"    Fit quality:          chi^2 = {res.spec_m2.chi2:.2f}, dof = {res.spec_m2.dof}, red_chi^2 = {res.spec_m2.reduced_chi2:.3f}")
    lines.append("")
    lines.append(f"  Delta-m = 1 Spectrum (RID {res.spec_m1.rid}):")
    lines.append(f"    Resonance center f_0: {res.spec_m1.f0_hz / 1e6:.6f} +/- {res.spec_m1.f0_hz_err / 1e6:.6f} MHz")
    lines.append(f"    Fourier width w:      {res.spec_m1.width_hz / 1e3:.2f} +/- {res.spec_m1.width_hz_err / 1e3:.2f} kHz")
    lines.append(f"    Dip depth:            {res.spec_m1.depth:.4f} +/- {res.spec_m1.depth_err:.4f}")
    lines.append(f"    Fit quality:          chi^2 = {res.spec_m1.chi2:.2f}, dof = {res.spec_m1.dof}, red_chi^2 = {res.spec_m1.reduced_chi2:.3f}")
    lines.append("")
    lines.append("2. RABI FLOPPING FITS")
    lines.append(f"  Delta-m = 2 Rabi Flop (RID {res.rabi_m2.rid}):")
    lines.append(f"    Frequency f_2:        {res.rabi_m2.frequency_hz / 1e3:.4f} +/- {res.rabi_m2.frequency_hz_err / 1e3:.4f} kHz")
    lines.append(f"    Rabi freq Omega_2:    {res.rabi_m2.omega_rad_s:.2f} +/- {res.rabi_m2.omega_rad_s_err:.2f} rad/s")
    lines.append(f"    Baseline y_0:         {res.rabi_m2.y0:.4f} +/- {res.rabi_m2.y0_err:.4f}")
    lines.append(f"    Amplitude A:          {res.rabi_m2.amplitude:.4f} +/- {res.rabi_m2.amplitude_err:.4f}")
    lines.append(f"    Fit quality:          chi^2 = {res.rabi_m2.chi2:.2f}, dof = {res.rabi_m2.dof}, red_chi^2 = {res.rabi_m2.reduced_chi2:.3f}")
    lines.append("")
    lines.append(f"  Delta-m = 1 Rabi Flop (RID {res.rabi_m1.rid}):")
    lines.append(f"    Frequency f_1:        {res.rabi_m1.frequency_hz / 1e3:.4f} +/- {res.rabi_m1.frequency_hz_err / 1e3:.4f} kHz")
    lines.append(f"    Rabi freq Omega_1:    {res.rabi_m1.omega_rad_s:.2f} +/- {res.rabi_m1.omega_rad_s_err:.2f} rad/s")
    lines.append(f"    Baseline y_0:         {res.rabi_m1.y0:.4f} +/- {res.rabi_m1.y0_err:.4f}")
    lines.append(f"    Amplitude A:          {res.rabi_m1.amplitude:.4f} +/- {res.rabi_m1.amplitude_err:.4f}")
    lines.append(f"    Fit quality:          chi^2 = {res.rabi_m1.chi2:.2f}, dof = {res.rabi_m1.dof}, red_chi^2 = {res.rabi_m1.reduced_chi2:.3f}")
    lines.append("")
    lines.append("3. RABI FREQUENCY RATIO")
    lines.append(f"  Omega(delta-m=2) / Omega(delta-m=1): {res.ratio.rabi_ratio:.4f} +/- {res.ratio.rabi_ratio_err:.4f}")
    lines.append(f"  Omega(delta-m=1) / Omega(delta-m=2): {1.0 / res.ratio.rabi_ratio:.6f} +/- {res.ratio.rabi_ratio_err / (res.ratio.rabi_ratio**2):.6f}")
    lines.append("")
    lines.append("4. CLEBSCH-GORDAN FACTORS & RAMAN PATHWAYS")
    lines.append("  Initial state: |D_5/2, m = -5/2>")
    lines.append("  Intermediate state manifold: P_3/2 (J = 3/2)")
    lines.append("  - Delta-m = 2 (final state |D_5/2, m = -1/2>):")
    lines.append(f"      Absorption <5/2, -5/2; 1, +1 | 3/2, -3/2> = {res.ratio.cg_factors['cg_abs_m52_q1']:.6f} (sqrt(2/3))")
    lines.append(f"      Emission   <5/2, -1/2; 1, -1 | 3/2, -3/2> = {res.ratio.cg_factors['cg_emit_m12_qm1']:.6f} (sqrt(1/15))")
    lines.append(f"      CG Product CG_2 = {res.ratio.cg_factors['cg_prod_m2']:.6f} (sqrt(2/45))")
    lines.append("      Field product: E_{1, sigma+} * E_{2, sigma-} = (1/2) * E_H^2")
    lines.append("  - Delta-m = 1 (final state |D_5/2, m = -3/2>):")
    lines.append(f"      Pathway 1 (sigma+ from H on Beam 1, pi from V on Beam 2):")
    lines.append(f"        Emission <5/2, -3/2; 1, 0 | 3/2, -3/2> = {res.ratio.cg_factors['cg_emit_m32_q0']:.6f} (-sqrt(4/15))")
    lines.append(f"        CG Product CG_1^(1) = {res.ratio.cg_factors['cg_prod_m1_path1']:.6f} (-2 * sqrt(2/45))")
    lines.append("        Field product: (1/sqrt(2)) * E_H * E_V")
    lines.append(f"      Pathway 2 (pi from V on Beam 1, sigma- from H on Beam 2):")
    lines.append("        Intermediate state would be |P_3/2, m_i = -5/2>, which does NOT exist.")
    lines.append("        Clebsch-Gordan coefficient = 0.000000. Amplitude vanishes identically.")
    lines.append("")
    lines.append("5. EXTRACTED POLARIZATION RATIO (V TO H POWER)")
    lines.append("  Model A: Rigorous Single Active Pathway (Dipole selection rule on P_3/2):")
    lines.append(f"    P_V / P_H = 1 / [8 * (Omega_2 / Omega_1)^2] = {res.ratio.power_ratio_single_pathway:.6e} +/- {res.ratio.power_ratio_single_pathway_err:.6e}")
    lines.append(f"    P_V / P_H (ppm) = {res.ratio.power_ratio_single_pathway * 1e6:.2f} +/- {res.ratio.power_ratio_single_pathway_err * 1e6:.2f} ppm")
    lines.append(f"    P_H / P_V       = {res.ratio.inv_power_ratio_single_pathway:.1f} +/- {res.ratio.inv_power_ratio_single_pathway_err:.1f}")
    lines.append(f"    Suppression     = {res.ratio.suppression_db_single_pathway:.2f} +/- {res.ratio.suppression_db_single_pathway_err:.2f} dB")
    lines.append("")
    lines.append("  Model B: Two-Pathway Constructive Amplitude Assumption (2x Omega_1):")
    lines.append(f"    P_V / P_H = 1 / [32 * (Omega_2 / Omega_1)^2] = {res.ratio.power_ratio_two_pathways:.6e} +/- {res.ratio.power_ratio_two_pathways_err:.6e}")
    lines.append(f"    P_V / P_H (ppm) = {res.ratio.power_ratio_two_pathways * 1e6:.2f} +/- {res.ratio.power_ratio_two_pathways_err * 1e6:.2f} ppm")
    lines.append(f"    P_H / P_V       = {res.ratio.inv_power_ratio_two_pathways:.1f} +/- {res.ratio.inv_power_ratio_two_pathways_err:.1f}")
    lines.append(f"    Suppression     = {res.ratio.suppression_db_two_pathways:.2f} dB")
    lines.append("")
    lines.append("  Model C: Two-Pathway Intensity Addition (2x P_1):")
    lines.append(f"    P_V / P_H = 1 / [16 * (Omega_2 / Omega_1)^2] = {res.ratio.power_ratio_intensity_sum:.6e} +/- {res.ratio.power_ratio_intensity_sum_err:.6e}")
    lines.append(f"    P_V / P_H (ppm) = {res.ratio.power_ratio_intensity_sum * 1e6:.2f} +/- {res.ratio.power_ratio_intensity_sum_err * 1e6:.2f} ppm")
    lines.append(f"    P_H / P_V       = {res.ratio.inv_power_ratio_intensity_sum:.1f} +/- {res.ratio.inv_power_ratio_intensity_sum_err:.1f}")
    lines.append(f"    Suppression     = {res.ratio.suppression_db_intensity_sum:.2f} dB")
    lines.append("=" * 82)
    return "\n".join(lines)


if __name__ == "__main__":
    fig, res = build_figure(save=True)
    plt.close(fig)
    print("Successfully built supplement.fig_polarization_ratio")
