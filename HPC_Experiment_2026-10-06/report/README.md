# Report: Hadamard start vs normal start, 8 to 100 qubits

`Hadamard_start_scaling_report.pdf` — 7-page scientific report of this experiment.

Every figure, results table and quoted number is generated from the result files by
`make_figures.py` (outputs in `figures/` and `generated/`). To rebuild after new results:

```bash
~/qft-venv/bin/python make_figures.py
tectonic -X compile main.tex && mv main.pdf Hadamard_start_scaling_report.pdf
```
