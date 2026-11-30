# error-tolerant-gates

Data and code that produce the figures, the two error-budget tables and the numbers quoted in the text of the
manuscript on a logical entangling gate between multi-level trapped-ion qubits. Every plotted or tabulated value is
computed from the experimental run files in `data/raw/`, with the code in this repository.

An LLM was used to prepare this code repository for publication.

## Setup

```bash
uv sync
```

or, without `uv`:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e . pytest
```

Requirements: Python 3.11 or newer, and Julia 1.10 on the `PATH` (or set `PYTHON_JULIACALL_EXE` to the Julia
executable). Julia runs the open-system simulations of the gate in `julia/`; its packages are installed from
`julia/Manifest.toml` on first use.

## Reproducing the figures, tables and numbers

```bash
python make_figures.py                      # all 14 figures
python make_figures.py --category methods   # main | methods | supplement
python make_figures.py --fig fig_logical_limits
python scripts/make_ssb_budget_table.py     # results/ssb_error_budget_table.tex
python scripts/make_bell_budget_table.py    # results/bell_state_budget_table.tex
python scripts/make_manuscript_numbers.py   # results/manuscript_numbers.md and .json
python -m pytest tests -q                   # checks of the SSB sequence generator
```

Figures are written to `exports/<section>/` as PDF and PNG (Figs. 1 and 4 also as SVG), fitted values to `results/`.

The first build runs the Julia simulations and all fits, which takes several hours. Their results are cached in
`results/simulations/` (simulations) and `.cache/analysis/` (fits); neither cache is tracked. With the simulations
cached, a build of all figures takes 20 to 40 minutes, and a repeated build a few minutes. Both caches are keyed on
their inputs and on the source code, so a change to either recomputes what depends on it. `GATE_FIGURES_NO_JULIA=1`
makes a missing simulation an error instead of starting Julia. Leave `FIGURE_CACHE` at its default: `FIGURE_CACHE=0`
disables the fit cache, and Extended Data Fig. 1 then takes many hours.

A build also rewrites `registry/experiments.yaml`, the list of runs that were read and the figure or table that
requested each.

| Manuscript | Module |
| :--- | :--- |
| Fig. 1 | `figures/main/fig_logical_overview.py` |
| Fig. 2 | `figures/main/fig_logical_entangling_gate.py` |
| Fig. 3 | `figures/main/fig_logical_clifford_rb.py` |
| Fig. 4 | `figures/main/fig_logical_limits.py` |
| Extended Data Fig. 1 | `figures/methods/fig_codeword_resilience.py` |
| Extended Data Fig. 2 | `figures/methods/fig_entangling_gate_implementation.py` |
| Extended Data Fig. 3 | `figures/methods/fig_error_correction_sequence.py` |
| Extended Data Fig. 4 | `figures/methods/fig_single_qubit_gates.py` |
| Extended Data Fig. 5 | `figures/methods/fig_error_budget_calibrations.py` |
| Supplementary figures, in order | `figures/supplement/fig_logical_gate_sequence_timed.py`, `fig_raman_internal_transitions.py`, `fig_polarization_ratio.py`, `fig_spin_flip_rate.py`, `fig_two_ion_displacement_rates.py` |
| Supplementary table: SSB error budget | `scripts/make_ssb_budget_table.py` |
| Supplementary table: Bell-state error budget | `scripts/make_bell_budget_table.py` |

`results/manuscript_numbers.md` lists 252 numbers quoted in the text by manuscript section, each with its
uncertainty, the function that computes it and the runs it comes from.

## Layout

```
make_figures.py        builds the figures
figures/main, methods, supplement   one module per manuscript figure
figures/panels/        panel-drawing code shared by the figures
scripts/               the two table generators and the manuscript-number list
src/data/              run-file loader, NDScan parser, pooling of repeated runs, fit cache
src/analysis/
  benchmarking/        SSB and SLERB block reduction and estimators, Bell-state fidelity, parity fits
  error_budget/        SSB and Bell-state budgets: one function per table row, and the Haar/SSB ratio
  error_channels/      one module per error mechanism (heating, scattering, spin flips, mode drift, ...)
  calibrations/        fits of the calibration measurements the budgets and figures use
  error_injection/     Bell-state fidelity against injected Raman-power and motional-kick errors, with models
  gate_sequence/       pulse timeline and applied waveform of the entangling gate
  code_protection/     response of the code to each error channel (Extended Data Fig. 1) and the limits of Fig. 4
  single_qubit/        logical Clifford and T-gate benchmarking
src/simulation/        models that read no run files: the spin-cat code, the SSB sequence generator and its
                       replay, the interface to Julia
julia/                 open-system simulations of the gate
config/                plot style, fonts, motional-mode constants
registry/              experiments.yaml (written by builds)
data/raw/              run files
data/inputs/           measured and control inputs that are in no run file (below)
data/images/           rendering of the trap and beams for Fig. 1, with its beam vectors
results/               fitted values, the two tables, the manuscript numbers
exports/               the figures as built from this repository
tests/
```

## Data

`data/raw/` holds one ARTIQ HDF5 file per experimental run, named by its run ID (RID): 1,630 runs, RIDs 66604–155627, 137 MB. Each file is
reduced to the datasets, scan axes, result channels, archived calibration values and parameters that the code reads.
The reduction was made by building everything from the complete files while recording every HDF5 dataset, scan
channel, parameter and JSON key that was read, and removing the rest; the build from the reduced files was then
compared with the build from the complete files: all figures are pixel-identical and all computed values unchanged.

`data/inputs/` holds what the analysis needs and no run file records. These files contain measurements, control
inputs and run lists only, no analysis results; each has a `description`.

| File | Content |
| :--- | :--- |
| `ssb_selection.json` | RIDs of the SSB blocks |
| `slerb_selection.json` | RIDs of the SLERB blocks and of the comparison runs without entangling gates |
| `two_ion_displacement_runs.json` | RIDs of the displacement-rate runs and the COM frequency set for each |
| `ssb_clifford_pulses.json`, `rb_odd_robust_clifford_pulses.json` | programmed pulse lists of the logical Cliffords (control inputs); `ssb_clifford_pulses.json` also holds the calibrated odd light-shift coefficients of the Jz² pulses used for both libraries |
| `rb_qec_clifford_pulses.json` | Pauli actions of the logical Cliffords and the programmed pulse list of the recovery map SWAP_INNER (control inputs) |
| `raman_detuning.json` | Raman laser detuning read on the wavemeter |
| `detection_times_107669.json` | detection durations set for the Bell-state reference run |
| `beam_path_displacement/` | six oscilloscope records of an interferometer measuring vibration of the ion trap relative to the Raman beam path |

## Symmetric stabilizer benchmarking data set

The error per entangling gate quoted in the manuscript, 0.19(13) × 10⁻⁴, comes from 69 blocks taken 20–26 November
2026 (RIDs 147781–155626). Each block is a scan of up to 30 points of 384 trials with 0, 8 or 16 inserted entangling
gates between 16 fixed Clifford slots, two boundary gates, deferred erasure checks and two readout targets.

- Estimator (`src/analysis/benchmarking/ssb.py`): binomial maximum likelihood of the wrong fraction of the accepted
  trials, q = 1 − a_t F^m, with one fidelity F and one offset a_t per readout target; the uncertainty is the 1σ
  observed-information error. It gives 1 − F = 1.87 × 10⁻⁵ ± 1.30 × 10⁻⁵.
- Which data count (`src/analysis/benchmarking/ssb_blocks.py`). Prior to beginning the data run, these rules were set dictating what data would be included in the headline fidelity estimate. The experiment ended a block before its last scan
  point in two cases:
  1. *Ion loss check.* The control system stopped the block to check the ion crystal. These four blocks (RIDs
     150418, 151317, 155282 and 155445) are included in `data/raw/` and listed in `data/inputs/ssb_selection.json`
     apart from the used blocks, but are not used; the code checks that each of them carries the ion-loss stop
     record and that no used block does.
  2. *Ended early to recalibrate.* The data-taking control stopped a block when the acceptance had dropped: the
     rejection per inserted gate above 0.095 on three consecutive points with inserted gates (once 300 trials without
     inserted gates were accepted), or the accepted count below one third of the running median of earlier points
     with the same number of gates on two consecutive points, or more than 10 % wrong among at least 20 accepted
     trials (this last check never triggered). Points up to the one that triggered the stop are used. The point
     that was in progress when the stop took effect is not used.
  The rules are applied in code to the run files; the files contain every recorded point. 23 blocks ended early, and
  21 of them have an in-progress point. Including those 21 points changes the error per gate from 0.19(13) to
  0.18(13) × 10⁻⁴ (`ssb_detected_error_every_point` in `results/manuscript_numbers.md`).

The SLERB result, 0.84(10) × 10⁻⁴, uses all 113 blocks of its series (RIDs 142296–145538) and every recorded point;
its uncertainty is the 68 % interval of a bootstrap over whole blocks (`src/analysis/benchmarking/slerb.py`).

## Error budgets

`src/analysis/error_budget/ssb_budget.py` assembles the SSB budget: each row is computed from its calibration runs at
the operating point of the 69 blocks (mean loop time, gate duration, beam areas and mode frequency, weighted by the
number of inserted gates each block contributes). `bell_budget.py` does the same for the Bell-state experiments at the
mean loop time of the raw and error-detected acquisitions. The basis and the source runs of each row are written to
`results/ssb_error_budget_results.txt`.

## Distribution statement

DISTRIBUTION STATEMENT A. Approved for public release. Distribution is unlimited.

This material is based upon work supported by the U.S. Army Research Office through grant W911NF-24-1-0379 and by the Under Secretary of War for Research and Engineering under Air Force Contract No. FA8702-15-D-0001 or FA8702-25-D-B002. Support is also acknowledged from the U.S. Department of Energy, Office of Science, National Quantum Information Science Research Centers, Quantum Systems Accelerator (Award No. DE-SCL0000121). ILC acknowledges support in part by the NSF Center for Ultracold Atoms. Any opinions, findings, conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the Department of Energy and Under Secretary of War for Research and Engineering.

© 2026 Massachusetts Institute of Technology.

Delivered to the U.S. Government with Unlimited Rights, as defined in DFARS Part 252.227-7013 or 7014 (Feb 2014). Notwithstanding any copyright notice, U.S. Government rights in this work are defined by DFARS 252.227-7013 or DFARS 252.227-7014 as detailed above. Use of this work other than as specifically authorized by the U.S. Government may violate any copyrights that exist in this work.
