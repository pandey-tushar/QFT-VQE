# Paper submission package (2026-10)

Combined paper of the small-scale study (`paper/`, reference versus basis, Hubbard 2x3, 1D chains) and the large-scale
HPC study (`HPC_Experiment_2026-10-06/`, Hadamard start on Ising and Kitaev chains of 8–100 qubits).
Authors: Tushar Pandey, Oussama Turki. Affiliations, acknowledgments and the repository URL are placeholders.

## Versions

| Folder / file | Venue | Format and limit | Status |
|---|---|---|---|
| `journal/main.pdf` | Physical Review A (or PRR); also the QIP and TQC technical manuscript | RevTeX 4.2, no limit | full manuscript |
| `ieee_qce_short/main.pdf` | IEEE Quantum Week QCE27, short (NIER) paper | IEEEtran conference, ≤ 6 pages + 1 page of references | derived from the journal version |
| `tqc_extended_abstract/main.pdf` | TQC 2027 talk track | 11 pt, single column, ≤ 3 pages excluding references | derived |
| `poster_summary/main.pdf` | QCE27 poster paper / TQC poster summary | IEEEtran, 2 pages including references | derived |
| `abstracts/aps_global_physics_summit_2027.txt` | APS Global Physics Summit (deadline 22 Oct 2026) | plain text, ≤ 1,300 characters (current: 1,283) | ready |
| `abstracts/dpg_samop_2027.txt` | DPG SAMOP Hannover (deadline 1 Dec 2026) | plain text; long (944) and short (585) cut | check the form limit |
| `abstracts/qip_2027_poster.txt` | QIP 2027 poster (deadline 4 Dec 2026) | abstract + fit-to-scope paragraph; manuscript = journal PDF | ready |

Venue rules: `VENUES.md`. **Do not submit the journal version and the QCE paper at the same time** (QCE requires work
not under review elsewhere). Abstract-only meetings (APS, DPG) do not block a later paper.

## How every number is produced (no number is typed by hand except the small-scale ones)

1. Large-scale numbers, tables and figures: generators of the HPC report (`HPC_Experiment_2026-10-06/report/make_figures*.py`)
   read the per-run CSVs in `HPC_Experiment_2026-10-06/results/`.
2. Paper-specific additions: `analysis/make_paper_numbers.py` (paired sign tests with Holm correction within size,
   bootstrap intervals, wall time, reversed-ladder iterations, Hubbard sandwich comparison, domain-wall counts, the
   stationary-point table and Figs. 4–5), `analysis/hessian_check.py` + `analysis/summarize_hessian.py` (Hessian at the
   final angles of 238 stationary runs), `analysis/check_identities_extra.py` (statements (ii), (iii), (v)).
3. Small-scale figures: `analysis/make_smallscale_figures.py` (copy of `paper/make_figures.py`, output redirected);
   the small-scale numbers in the text are the values it prints (`analysis/smallscale_numbers.txt`).
4. `./sync_inputs.sh` copies and regenerates everything into `shared/`; then compile each version with
   `cd <folder> && tectonic -X compile main.tex`.

## Review record

- Plan: three independent planners and a judge (`PLAN.md`, with a list of problems found in the sources).
- Draft 1 was reviewed by five independent AI-agent reviewers (VQA referee, numbers auditor, citation and prior-art
  auditor, identity verifier, editor); every serious finding was checked by a skeptic. All 27 serious findings were
  confirmed and fixed in draft 2. Main changes: the Hubbard frame test now uses only the sandwich arm (fixed reference);
  "act through the reference" became "act mainly through"; the gate-interpolated fractional QFT is excluded from the
  |0> → |+> identity; the converged outcomes are organized by phase, with the domain-wall analysis; growth rule,
  "same answer" band and verdict for a reversal are defined; 13 references added or updated (FT-HVA, Choquette et al.,
  CAFQA, QAOA, Wang et al., warm starts, MPS pre-training, Qiskit, journal versions of arXiv entries).
- The derived versions were written by separate agents and checked against the journal text by independent checkers.

## Decisions the authors still need to make

1. Author order and presenting author (APS locks the list at submission; one contributed abstract per presenter).
2. Affiliations, corresponding author, funding, acknowledgments; the repository URL or archive DOI (Appendix F).
3. The AI-use sentence in the acknowledgments (wording proposed; check the journal's policy).
4. Journal: PRA (recommended) or PRR. QCE paper track only if the journal submission waits.
5. Whether to make the repository public or archive it (Zenodo) so that the git timestamps behind Table III can be checked.
