#!/bin/bash
# Copy the figures and the generated number/table files that the manuscripts use from their sources.
# Every number in the manuscripts comes from these files (HPC report generators) or from paper/ (small-scale study).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd)
H=$ROOT/HPC_Experiment_2026-10-06/report
cp "$H"/generated/*.tex "$HERE/shared/generated/"
cp "$H"/figures/*.pdf "$HERE/shared/figures/"
# small-scale figures: regenerated from the small-scale CSVs by analysis/make_smallscale_figures.py (copy of paper/make_figures.py)
~/qft-venv/bin/python -W ignore "$HERE/analysis/make_smallscale_figures.py" > "$HERE/analysis/smallscale_numbers.txt"
cp "$HERE"/shared/figures/smallscale/fig1_start_vs_final.pdf "$HERE/shared/figures/smallscale_fig1_start_vs_final.pdf"
cp "$HERE"/shared/figures/smallscale/fig2_hubbard_prep_vs_wrapper.pdf "$HERE/shared/figures/smallscale_fig2_hubbard_prep_vs_wrapper.pdf"
# paper-specific numbers, tables and figures
~/qft-venv/bin/python -W ignore "$HERE/analysis/make_paper_numbers.py" > /dev/null
# added 2026-10-16: domain-wall profiles (rebuilds the MPS of the Kitaev-twin runs), hardware-cost illustration,
# chemistry test (HF stationarity first: analyze_chem.py does not depend on it, but both read chem_results.csv)
~/qft-venv/bin/python -W ignore "$HERE/analysis/domain_walls.py" > /dev/null
~/qft-venv/bin/python -W ignore "$HERE/analysis/hardware_cost.py" > /dev/null
~/qft-venv/bin/python -W ignore "$HERE/analysis/hf_stationarity.py" > /dev/null
~/qft-venv/bin/python -W ignore "$HERE/analysis/analyze_chem.py" > "$HERE/analysis/chem_analysis_output.txt"
echo "synced: $(ls "$HERE/shared/generated" | wc -l) generated files, $(ls "$HERE/shared/figures" | wc -l) figures"
