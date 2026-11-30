"""Single-column spin-flip rate measurement: two-ion dark-wait data, SpinFlipT1 RIDs 142420-145583 (17-18 November 2026)."""
from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import json
import matplotlib.pyplot as plt
import numpy as np
from config import EXPORTS_DIR
from config.style import SINGLE_COL_WIDTH, COLORS, apply_style, style_data_axes
from src.analysis.calibrations.spin_flip_rate import load_spin_flip_data, spin_flip_curves


def build_figure(save=True, output_dir=None):
    apply_style()
    data = load_spin_flip_data()
    fit = data["fit"]
    fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 2.55))
    t = np.linspace(0, 0.65, 401)
    for dataset, color, marker, label in zip(data["datasets"], [COLORS["blue"], COLORS["vermillion"], COLORS.get("green", "#009E73")], ["o", "D", "s"], ["Measurement A", "Measurement B", "Measurement C"]):
        total, readout = spin_flip_curves(t, dataset["fit"])
        ax.plot(t, total*100, color=color, lw=1.1, label=label)
        ax.plot(t, readout*100, color=color, alpha=0.65, lw=0.8, ls="--")
        y = dataset["fraction"]
        ax.errorbar(dataset["time_s"], y*100, yerr=np.array([y-dataset["low"], dataset["high"]-y])*100,
                    fmt=marker, color=color, ms=3.5, elinewidth=0.8, zorder=4)
    ax.text(0.05, 0.94, rf'${fit["gamma"]:.3f} \pm {fit["gamma_total_error"]:.3f}$ s$^{{-1}}$ per ion',
            transform=ax.transAxes, va="top", fontsize=7)
    ax.legend(loc="upper left", bbox_to_anchor=(0.03, 0.83), frameon=False, fontsize=6.5, handlelength=1.8)
    ax.set(xlabel="Dark-wait duration (s)", ylabel=r"Dark fraction after readout (%)",
           xlim=(-0.01, 0.65), ylim=(0, 4.2))
    ax.set_xticks([0, .2, .4, .6])
    style_data_axes(ax)
    fig.tight_layout(pad=0.45)
    fig.spin_flip_data = data
    if save:
        dest = Path(output_dir or EXPORTS_DIR / "supplement")
        dest.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(dest / f"fig_spin_flip_rate.{ext}", dpi=300)
        result = dict(rids=fit["rids"], gamma_per_ion_s_inv=fit["gamma"], gamma_error_s_inv=fit["gamma_total_error"],
                      fit_chi2=fit["chi2"], fit_dof=fit["dof"], fit_p_value=fit["p_value"],
                      per_measurement=fit["per_measurement"], measurements=fit["measurements"],
                      model=fit["model_description"],
                      error_bars="68.27% Wilson binomial intervals on pooled ion-sample counts",
                      source="SpinFlipT1 runs, counts summed per measurement and dark wait")
        (REPO_ROOT / "results/spin_flip_rate_results.json").write_text(json.dumps(result, indent=2)+"\n")
    return fig


if __name__ == "__main__":
    build_figure()
