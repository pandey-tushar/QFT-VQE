# Paper submission package (2026-10)

Combined paper of the small-scale study (`paper/`, reference versus basis, Hubbard 2x3, 1D chains) and the large-scale
HPC study (`HPC_Experiment_2026-10-06/`, Hadamard start on Ising and Kitaev chains of 8–100 qubits).
Authors: Oussama Turki, Tushar Pandey (order agreed by both authors on 2026-10-18). Affiliations, the corresponding
author and the repository URL are placeholders.

**Status: FROZEN on 2026-10-18** (agreed with Tushar Pandey; git tag `paper-package-frozen-2026-10-18`). Only the
placeholders listed under "Decisions the authors still need to make" should change before submission.

## Versions

| Folder / file | Venue | Format and limit | Status |
|---|---|---|---|
| `journal/main.pdf` | Physical Review A (or PRR); also the QIP and TQC technical manuscript | RevTeX 4.2, no limit | full manuscript |
| `ieee_qce_short/main.pdf` | IEEE Quantum Week QCE27, short (NIER) paper | IEEEtran conference, ≤ 6 pages + 1 page of references | derived from the journal version |
| `tqc_extended_abstract/main.pdf` | TQC 2027 talk track | 11 pt, single column, ≤ 3 pages excluding references | derived |
| `poster_summary/main.pdf` | QCE27 poster paper / TQC poster summary | IEEEtran, 2 pages including references | derived |
| `abstracts/aps_global_physics_summit_2027.txt` | APS Global Physics Summit (deadline 22 Oct 2026) | plain text, ≤ 1,300 characters (current: 1,281) | ready |
| `abstracts/dpg_samop_2027.txt` | DPG SAMOP Hannover (deadline 1 Dec 2026) | plain text; long (1,188) and short (657) cut | check the form limit |
| `abstracts/qip_2027_poster.txt` | QIP 2027 poster (deadline 4 Dec 2026) | abstract + fit-to-scope paragraph; manuscript = journal PDF | ready (molecules added 2026-10-16) |

Venue rules: `VENUES.md`. **Do not submit the journal version and the QCE paper at the same time** (QCE requires work
not under review elsewhere). Abstract-only meetings (APS, DPG) do not block a later paper.

## How every number is produced (no number is typed by hand except the small-scale ones)

1. Large-scale numbers, tables and figures: generators of the HPC report (`HPC_Experiment_2026-10-06/report/make_figures*.py`)
   read the per-run CSVs in `HPC_Experiment_2026-10-06/results/`.
2. Paper-specific additions: `analysis/make_paper_numbers.py` (paired sign tests with Holm correction within size,
   bootstrap intervals, wall time, reversed-ladder iterations, Hubbard sandwich comparison, domain-wall counts, the
   stationary-point table and Figs. 4–5), `analysis/hessian_check.py` + `analysis/summarize_hessian.py` (Hessian at the
   final angles of 238 stationary runs), `analysis/check_identities_extra.py` (statements (ii), (iii), (v)),
   `analysis/domain_walls.py` (wall profiles rebuilt from the stored final angles), `analysis/hardware_cost.py` (cloud-cost
   illustration), `analysis/chem_vqe.py` (molecule runner; Hamiltonians in `analysis/chem_hamiltonians/`),
   `analysis/hf_stationarity.py` and `analysis/analyze_chem.py` (molecule analysis, Sec. IX of the journal version).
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

1. ~~Author order~~ agreed 2026-10-18: Oussama Turki, Tushar Pandey, with a contribution statement (journal and IEEE
   acknowledgments). No acknowledgment for Valentine: their commits exist only on the side branches val/valentine/integration,
   none in the paper's code (decided by Oussama Turki, 2026-10-18). Still open: presenting author (APS locks the list
   at submission; one contributed abstract per presenter).
2. ~~Corresponding author~~ Oussama Turki (oussama.turki@stud.uni-hannover.de); ~~funding~~ none, cloud costs paid by the authors;
   both affiliations added (T. Pandey: Independent Researcher, Dallas, Texas, USA). Still open: the repository URL or
   archive DOI (Appendix G). APS presenter: Oussama Turki, in person.
3. ~~AI-use sentence~~ agreed 2026-10-19 by both authors: AI tools assisted with code, analysis, drafting and editing
   the text and verification; the authors reviewed all AI-assisted content and take full responsibility.
4. Journal: PRA (recommended) or PRR. QCE paper track only if the journal submission waits.
5. Whether to make the repository public or archive it (Zenodo) so that the git timestamps behind Table III can be checked.

## Revision 2026-10-16 (after the final check and the co-author's comments)

- Abstracts (all versions): the Hessian statement now says what was checked (238 runs at 64 and 100 qubits, no negative
  curvature; local-minimum-type stops only for the trapped normal-start runs; some Hadamard stops on the TFIM at h=0.5 too
  flat to decide). The ladder-direction claim now states that the 20-qubit threshold was read off the data and that the
  reversed ladder was tested directly only at 12 qubits with 5 seeds.
- wang2024eha checked against Crossref (Phys. Rev. Applied 21, 034059, 2024; authors and title correct) and the paper
  itself: it compares two ansätze from |0>^12, |+>^12 and singlet-pair starts on 12-qubit Heisenberg and TFIM (h=3.5)
  chains; the sentences citing it were reworded to say exactly that.
- Final check (three checkers, adversarially verified) fixes: Hubbard frame test counted over the 12 interacting cells
  (both arms are exact at U=0); delta sign convention made consistent; small-scale 1D runs used ftol=1e-7, gtol=1e-5
  (not SciPy defaults) and stopped after a median of 7.5 iterations; QFT-after compared with QFT-before (same reference);
  domain-wall wording limited to the Kitaev twin, band and off-pattern run stated; two-ladder qualifier on the ordered-phase
  rule; seed-level caveat in the abstract and conclusions; two post-hoc analyses added to the provenance table; the
  Appendix-D table uses the two-sided verdict; inverse QFT added to the identity checks.

## Additions 2026-10-16 (stronger version: materials framing, wall profiles, cloud cost, molecules)

- **Domain walls seen directly.** The final MPS of all 100 stationary runs on the Kitaev twin (16-100 qubits) were rebuilt
  from the stored angles. Normal-start states are multi-domain states; every wall is a sign change of <X_i>. Two wall
  shapes: relaxed (spread over ~4 bonds, 1.18 energy units) and sharp (one site, 1.47 units). The sum of wall energies
  reproduces all 50 excess energies within 0.03 units, which also explains the three runs off the integer pattern. New
  Fig. 7 in the journal. Wall shapes and the two-energy fit were defined after the runs (provenance table).
- **Cloud-cost illustration** (since 2026-10-18: journal Appendix F only): parameter-shift gradients, one 1000-shot task per circuit
  and measurement setting, Amazon Braket public prices accessed 2026-10-16. At 100 qubits the median problem needs 0.33 M
  tasks from the Hadamard start against 7.3 M from the normal start. Illustration only.
- **Materials framing** (journal introduction): TFIM = quasi-1D Ising magnets (CoNb2O6), Kitaev chain = minimal model of
  Majorana nanowires; ordered phases = ferromagnetic / topological phase. No claim beyond "standard models of".
- **Molecules, pre-registered** (`CHEMISTRY_DESIGN.md`, amendment 1 before the full set; 1,440 runs on Hetzner, server
  deleted after the pull). Outcome, reported as it came out:
  - Prediction A (reversed ladder faster for the HF start in >= 12/18 geometries) **failed**: 3/18 with the usual X-gate
    HF start; 9/18 with the compensated start.
  - Pitfall 1: X gates on the occupied orbitals are not the HF state once CNOT ladders act (36/36 cells a different
    determinant, 27/36 the wrong electron number). Fix: compensated start C^{-L}|HF>, no extra gates.
  - Pitfall 2: from the true HF state, Qiskit's default (reversed) two-ladder circuit stops at the HF energy in all 90 runs
    at the 9 near-equilibrium geometries; HF is a stationary point there (zero gradient, no negative curvature). Reason:
    first-order moves of that ladder reach only determinants decoupled from HF (electron number, spin, Brillouin's theorem).
  - B and C hold near equilibrium (compensated HF best; Hadamard never best). The two-ladder ansatz is far too shallow
    for chemical accuracy (only stretched H2O reaches it).
  - Caveat: at 7 of 9 stretched geometries PennyLane's built-in SCF had not converged (Brillouin couplings 0.07-0.26 Ha);
    resolved on 2026-10-18 by the PySCF rerun (see the last section).
- **Versions updated:** journal (now 20 pages), IEEE short (text ends on page 6, references on page 7), TQC (text ends on
  page 3), poster summary (2 pages), QIP abstract. **APS and DPG abstracts unchanged** (APS is at its character limit and
  was approved by the co-author for the 21 October deadline).

## Final changes before the freeze (2026-10-18, after the co-author's review)

- **PySCF rerun (Amendment 2 in `CHEMISTRY_DESIGN.md`, committed and pushed before the runs, commit 7e7f0a15).** The 7
  stretched geometries where PennyLane's built-in SCF had not converged were rebuilt from converged, stable PySCF 2.14.0
  RHF solutions (`analysis/chem_pyscf.py`) and their 560 runs repeated on the laptop. All acceptance checks passed before
  any run (Brillouin <= 4e-8 Ha, aufbau, E0 = PySCF CASCI/FCI to 3e-13 Ha, H4/H6 E0 unchanged to 5e-9 Ha, E_HF and E0 of
  two converged geometries reproduced to 3e-8 Ha). Superseded runs: `analysis/chem_results_pennylane_scf.csv`; superseded
  Hamiltonians: `analysis/chem_hamiltonians/pennylane_scf_superseded/`.
- **What changed in the results:** near equilibrium nothing (those geometries were not rerun). At stretched bonds the
  Hadamard start now ends lowest (best or tied) at 8 of 9 geometries and the compensated HF start at 1; no run reaches
  chemical accuracy any more (the earlier 1.0 mHa on stretched H2O came from the unconverged orbitals; lowest error now
  4.7 mHa). New, clean mechanism result: in all 36 geometry-ladder cells the gradient and Hessian at |HF> predict whether
  the runs leave it (0 of 210 runs stay where HF has a slope or negative curvature; 137 of 150 stay where it has neither).
  Prediction A still fails (3/18; 10/18 with the compensated start); B holds; C holds near equilibrium only.
- **Cloud-cost estimate** moved to journal Appendix F (removed from the abstract and the contributions list) and dropped
  from the IEEE short paper.
- **Materials framing** reduced to one sentence in the journal introduction.
- Pages: journal 20; IEEE text ends on page 6 with references on page 7; TQC text ends on page 3; poster 2 pages.
- Rebuilding the molecule Hamiltonians is a one-time step (`chem_vqe.py build` for the PennyLane ones, then
  `chem_pyscf.py build analysis/chem_hamiltonians` for the 7 stretched geometries); `sync_inputs.sh` regenerates all
  numbers, tables and figures from the stored results.
