# HeatedChannelRom

Reduced order model (ROM) of two-phase flow in a vertical heated channel, used to study
type-II density wave oscillations (DWO). The model follows Dokhane et al. (2005), *Int. J.
Bifurcation and Chaos* 15(8), with linear spatial profiles (3 ODEs for the boiling boundary
`mu`, the inlet velocity `v` and the quality slope `s`). The stability analysis follows the
construction of Ruspini (2013, PhD thesis, NTNU, Chapter 6).

## Setup

```bash
uv sync
```

## Usage

```bash
# Stability map in the (N_pch, N_sub) plane + nonlinear simulations (about 2 min)
uv run python scripts/stability_map.py          # add --quick for a coarse run
```

Figures and data are written to `results/`.

## Layout

| Path | Content |
|---|---|
| `src/heatedchannelrom/rom.py` | Fast ROM: parameters, vector field `F = H^{-1} B`, equilibrium, Jacobian, simulation, damping fit |
| `src/heatedchannelrom/symbolic_functions.py` | Symbolic spatial profiles (SymPy) |
| `src/heatedchannelrom/parameters.py`, `physical_parameters.py` | Dimensional and dimensionless parameters |
| `src/heatedchannelrom/field_function_creator.py` | Original (slower) implementation of the vector field |
| `scripts/stability_map.py` | Stability map, simulations and figures |
| `doc/report/dwo_report.tex` | Report describing the model and the stability study (LaTeX) |

Build the report with `cd doc/report && latexmk -pdf dwo_report.tex`.
