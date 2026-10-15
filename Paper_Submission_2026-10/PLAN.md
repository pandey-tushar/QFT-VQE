# Final plan: combined paper on Fourier transforms inside VQE (Pandey, Turki)

Judge synthesis of three plans (referee, narrative, venue), 2026-10-14.

**Abbreviations used in this file:**
- **SP** = small-scale draft, `paper/main.tex`.
- **SR** = large-scale report, `HPC_Experiment_2026-10-06/report/main.tex`.
- **Macros** = `Paper_Submission_2026-10/shared/generated/numbers*.tex`.
- **Tables** = `shared/generated/table_*.tex`.
- **Figures** = `shared/figures/*.pdf`.
- **Results** = `HPC_Experiment_2026-10-06/results/`.

Every number below comes from one of these sources, or from a recomputation on the result CSVs that is marked **[judge, from file X]**. No repository file was modified.

---

## 0. Decisions taken by the judge (conflicts between the three plans)

| Conflict | Decision | Reason |
|---|---|---|
| Message: "speed-up that grows with n" (narrative) vs "help through reference; speed vs answer depends on problem" (referee) | Use the referee framing: reference, not basis. At scale the effect is mainly speed, with an answer effect that depends on the problem. "Grows with n" appears only together with its provenance (post hoc rule, 9/11 out of sample). | The 11/11 growth count rests on a post hoc rule and includes the TFIM h=0.5 seed-bimodality jump (problem P6). |
| Title | Use the referee/venue wording "act through the reference state" and add the 100-qubit scale. Narrative option 2 ("Same spectrum, opposite verdicts") becomes the heading of Sec. VI.C. | It states the message and is defensible. |
| Speed range in the abstract (8.5–188 mixes sizes; 16–188 is n=100 only) | The abstract gives iteration counts instead (161–223 vs about 51 per qubit). The body gives 8.5–125× at 64 and 16–188× at 100 separately. | Avoids mixing sizes and keeps the abstract short. |
| "From 20 qubits on ..." in the abstract | Keep it. The body must give 44/44 at n≥20 **and** 28/33 at 8–16, and the provenance table must say the 20-qubit wording came from a reviewer after the data were seen. | Both counts are sourced; the threshold is disclosed. |
| Fig. 1: data panels (narrative) vs schematic (venue/referee) | **Fig. 1 is a schematic** (placements, identity chain, ladder locality). `fig_pair` is the memorable figure: it is cited in the Introduction and floats at the head of Sec. VI. One **new data figure** (Fig. 5) combines the speed-vs-answer map (venue) and the per-seed scatter (referee). | A referee needs the identities before any data. One new data figure covers what both proposals wanted. |
| p-values: "add tests" (referee) vs "do not quote p-values the sources do not compute" (venue) | Add them, but **only via a new generator** (`numbers_stats.tex`), never typed by hand. The test design is in §5.4. | Both concerns are met. |
| Hessian check: "do it" (referee) vs "list as a limitation" (narrative) | **Do it for the journal version** (final angles are stored for all 1,540 runs). If it is not done, state it as a limitation. It is not needed for APS/DPG. | Inexpensive, and it removes the strongest objection to "worse stationary point". |
| QCE27 | Do not submit the QCE paper track in parallel with the journal. Recommend skipping it (option a). Authors decide (§9). | VENUES.md: original, not under review elsewhere. |
| "Pre-registered" | Never use the word. Write "fixed before the runs (git-timestamped)" and add the provenance table. | Rules were committed internally and several were fixed after data were seen (BRIEF 13). |
| Archival EXP-029 as motivation | Mention it in one sentence as history, with its caveats (uncommitted CSV, effectively single seed, δ=−0.125 overall). **Never** call it "the only reliable improvement" as a finding. | Problem P9. |

---

## 1. One-sentence message

A Fourier transform placed in a VQE circuit helps through the reference state it prepares, not through the change of basis. For the qubit QFT acting on |0…0⟩ that reference is exactly |+…+⟩. On free-fermion chains of 8–100 qubits this Hadamard start is mainly an optimisation speed-up, set by how the start lines up with the ansatz's CNOT ladder, while its effect on the final answer depends on the problem (6 same, 3 better, 1 worse at 64/100 qubits).

## 2. Title

- **Final:** *Fourier transforms in variational quantum eigensolvers act through the reference state: speed, stationary points and CNOT-ladder direction up to 100 qubits*
- **Alternative:** *Reference state, not basis: what Fourier transforms do inside variational quantum eigensolvers, up to 100 qubits*
- **Short versions** (TQC, poster): *A Hadamard start, not a Fourier transform: speed, minima and CNOT-ladder direction in VQE from 8 to 100 qubits* (adapted from the SR title).

## 3. Final abstract (249 words, counted with `wc -w`)

> Fourier transforms are inserted around variational ansätze to reach a momentum basis, but a transform in the circuit also changes the state the ansatz starts from. We separate the two effects in noiseless variational quantum eigensolver (VQE) simulations. On a 12-qubit 2×3 Fermi–Hubbard lattice with a Hamiltonian variational ansatz, wrapping the ansatz in the fermionic Fourier transform raises the error in every seed pair in 41 of 45 comparisons, whereas using it only to prepare the free-fermion reference beats clustered and random references in all 15 cells. Every qubit Fourier transform we use maps |0…0⟩ to |+…+⟩, so "QFT before the ansatz" is exactly a Hadamard start. Using exact matrix-product states, we follow this start for a hardware-efficient ansatz on 11 transverse-field Ising and Kitaev chains of 8 to 100 qubits. After 150 L-BFGS-B iterations it wins every seed on 10 of 11 problems at 32–100 qubits (median gains 3.8–4,739×). Run to stationary points, it is mainly a speed-up: its pooled median stays at 161–223 iterations, while the normal start needs about 51 per qubit. At 64 and 100 qubits the median final errors agree on 6 problems; the Hadamard start ends 2.2–574× lower on 3 Kitaev problems and 13× higher on the Ising chain at h = 0.5, whose Hadamard-rotated twin has the same spectrum yet the opposite outcome (550×). From 20 qubits on, the faster start is the one around which the ansatz's CNOT ladder acts locally. Both models are classically solvable; we claim no quantum advantage.

<!-- Number sources:
12 qubits, 2×3: SP Setup "2D Fermi-Hubbard".
41 of 45, "every seed pair" (δ=−1): SP Results "Hubbard: the FFFT as a wrapper".
15 cells: SP Results "FFFT as state preparation" (δ=−1 vs clustered and random).
"every qubit Fourier transform maps |0…0⟩ to |+…+⟩": SR §1 item 1; Check 1 \checkOnePairs=110, \checkOneMaxdE=0.
11 problems, 8–100: SR §2.1, Table "design".
150 iterations: SR §2.2.
10 of 11 at 32–100, every seed: \passThirtyTwo=\passSixtyFour=\passHundred=10 and SR l.279–280; table_100q.tex.
3.8–4,739: \gainMinBig, \gainMaxBig.
"stationary": \sixCStationaryAll=1,540 runs, \sixCGradMaxAll=5.4e-6.
161–223: \sixCItHadLo, \sixCItHadHi.
51 per qubit: \sixCItNormalPerQubit.
64 and 100; 6 problems: \sixCSameHundred=6 (also 6 at 64: \sixCSameSixtyFour).
2.2–574: \sixCNoMin, \sixCNoMax. 3 problems: \sixCNoProblems.
13×: \sixCTfBetterHundred (=\sixCTfBetterSixtyFour=13).
550×: \sixCKiRatioHundred.
"From 20 qubits on": \sixCSoonerBig/\sixCSoonerBigTotal = 44/44.
-->

**Caveats that stay in the body, not the abstract** (each must appear in the Results and the Limitations):
- "Same answer" holds for medians only: 7 of 60 normal-start seeds at 100 qubits end ≥2× higher (\sixCSameWorseSeeds/\sixCSameSeeds). The threshold is stated (see P3).
- The growth rule was fixed after the 64/100 results; on 8–32 qubits alone, 9/11 (\sixCSmallSlopePos).
- From 20 qubits on: 44/44 cells; at 8–16: 28/33 (\sixCSoonerSmall/\sixCSoonerSmallTotal).
- One ansatz family, one optimiser, 10 seeds, noiseless.
- A stationary point is not a certified minimum unless the Hessian check (§5.4) is done.
- The small- and large-scale studies use different ansätze, initialisation scales and sizes (Table II).

---

## 4. Final outline: journal master manuscript

**Format:**
- RevTeX 4.2 (PRA or PRR), about 12–14 pages plus appendices.
- Every section is a separate `\input` file, so the venue versions reuse text.
- Every number is a macro. Small-scale numbers are currently hard-coded in SP, so add `paper/make_figures.py` → `shared/generated/numbers_smallscale.tex` (venue plan).

### I. Introduction (5 paragraphs)
1. **VQE and Fourier transforms.** VQE accuracy depends on the ansatz, the optimiser and the start. Fourier transforms (QFT, FFFT) are inserted to rotate into a momentum frame. Cite peruzzo2014, cerezo2021, mcclean2018, verstraete2009, ferris2014, babbush2018, kivlichan2018 (all in `shared/references.bib`).
2. **Two effects at once.** A transform in the circuit changes both the basis and the reference. Gains are usually credited to the basis without matching the reference. Forward pointer to the key example (Fig. 4 = `fig_pair.pdf`): two chains with the same spectrum and opposite verdicts.
3. **Related work, conceded up front:**
   - |+⟩ starts for the HVA and QAOA: wiersema2020, wierichs2020.
   - Clifford-point initialisation: cheng2022, bhattacharyya2023. **The Hadamard start is a Clifford point.**
   - Initialisation for trainability: grant2019, zhang2022, kulshrestha2026.
   - Dependence on the input state: leone2022, wu2025.
   - Traps: bittel2021, anschuetz2022.
   - TFIM VQE scaling: tripathi2026.
   - All of these are in `shared/references.bib`. Candidates in **neither** bibliography, to be verified before citing:
     - Ravi et al., CAFQA (Clifford-ansatz initialisation);
     - Egger, Mareček, Woerner, warm-starting quantum optimisation;
     - Rudolph et al., MPS pre-training of circuits;
     - at least one paper that *proposes* QFT/FFFT-enhanced VQE. That claim is the target of this paper, and no such reference exists in either bibliography.
4. **Contributions, stated narrowly:**
   - (i) exact identities that turn "QFT before" into a start, and the ladder-direction identity;
   - (ii) separation of reference and basis at small scale (Hubbard, 1D);
   - (iii) a decomposition, at 8–100 qubits, of the fixed-budget gain into speed and final answer at verified stationary points;
   - (iv) the ladder-direction rule for speed;
   - (v) two benchmarking pitfalls: wide initialisation, and default tolerances.
5. **Scope.** Noiseless; free-fermion chains, which are classically solvable (this is what gives exact E₀ at 100 qubits); no claim of advantage.

### II. Exact identities (short; proofs in Appendix A)
- **Fig. 1 (NEW, TikZ schematic, no data).** Extend the TikZ `fig:circuit` of SR l.171–201.
  - (a) The four placements A, AF, F†A, F†AF on the input state, each with its θ=0 reference.
  - (b) The identity chain QFT|0⟩^⊗n = H^⊗n|0⟩^⊗n = R_Y(π/2)^⊗n|0⟩^⊗n, so the Hadamard start equals shifting the first R_Y layer by π/2.
  - (c) The ladder C (CNOT(1,2) first) on four qubits. In the Z basis a bit flip on qubit k flips k…n (running parity). In the X basis the map is local, x̃_k → x̃_k ⊕ x̃_{k+1}. The reversed ladder equals R·H^⊗n·C·H^⊗n·R.
- **Proposition 1** (one paragraph each):
  - (i) QFT|0⟩=|+⟩ for all variants used. Evidence: Check 1, \checkOnePairs pairs with ΔE=\checkOneMaxdE.
  - (ii) The π/2 shift. It holds for RealAmplitudes, and for EfficientSU2 because its first gate per qubit is R_Y.
  - (iii) TFIM(h) and Kitaev(Δ=1, μ=h) are H^⊗n-conjugate: same spectrum, different VQE problems.
  - (iv) Forward vs reversed ladder.
  - (v) U(θ)|−⟩^⊗n = Z_{n−1}Z_n U(sθ)|+⟩^⊗n, so the |−⟩ start is a consistency check, not a control. All are checked in `results/identities.json`.
- **Correct SP's wording.** SP says "Every ansatz satisfies A(0)=I", which is false for EfficientSU2 and RealAmplitudes: A(0) is the CNOT ladders (P11). State instead: "the ladder fixes |0…0⟩ and |+…+⟩, so the θ=0 references are as stated."

### III. Small scale: reference versus basis (4–12 qubits)
- **III.A Setup** (condensed from SP Setup):
  - placements; ε_ref at θ=0; ε final;
  - Cliff's δ with exact Mann–Whitney (5 vs 5, fully separated: p≈0.008, SP);
  - E₀ from exact diagonalisation.
  - **Define terms once:** "reference error" (θ=0) vs "start error" (at the actual initial angles, SR). They differ; e.g. TFIM h=0.5 start error 57%/57% in `table_100q` vs product-state errors \prodZeroTf=6% and \prodPlusTf=53% (P15).
- **III.B Hubbard 2×3** (Fig. 2 = `smallscale_fig2_hubbard_prep_vs_wrapper.pdf`):
  - P1, wrapper: δ=−1 in 41/45 FFFT comparisons (56/60 overall). Sandwich 0.19 vs 0.016 at U/t=8, L=6. The qubit QFT is near 97%, given one sentence only.
  - P2, state preparation: the free-fermion reference beats clustered and random references in 15/15 cells. At U/t=4: 0.104 vs 0.651 (L=2) and 9.4e-3 vs 0.42 (L=6).
  - P3, the Néel-like comparison: 13/15 cells with δ=−1. Exceptions at U/t=8: L=2 (Néel better, 0.13 vs 0.26) and L=4 (δ=−0.52). Say plainly that the FFFT is one compiler among several for this reference (Givens network; product of rung orbitals).
  - P4: off-diagonal weight 0→0.69, ρ=0.40, p=0.08, explicitly **not** a predictor.
- **III.C 1D chains** (Table I = SP Table I; caption adds the n=4 [−π,π] median/δ note, P12):
  - P1: the |+⟩ reference helps the paramagnetic TFIM only from near-zero angles: 10× (δ=−0.68, n=4) and 26× (δ=−1, n=6), and the gain disappears at [−π,π]. Label it **"at a 150-iteration budget"** (P13).
  - P2: tight binding shows a lower reference energy is not sufficient.
  - P3: QFT-after vs before, one sentence. "Basis effect" here is confounded with circuit structure (A vs non-local F†AF). Heisenberg and XXZ details go to Appendix E.
- **III.D Bridge (one paragraph).** QFT-before *is* a Hadamard start, so Secs. IV–VII study that start directly; it also removes the two-qubit cost of the QFT. Point to **Table II** (differences between the two studies). Never merge the small-scale h/J=3 and large-scale h=1–3 TFIM statements into one claim (BRIEF 12).

### IV. Large-scale methods
- **Models and exact energies:** TFIM h∈{0.5,1,1.5,2,3}; Kitaev Δ∈{1,0.5}, μ∈{0.5,1,2}; Majorana formula. Pfaffian parity on rings goes to Appendix C.
- **Ansatz and starts:**
  - RealAmplitudes, L=2, forward ladder;
  - normal start U|0⟩ vs Hadamard start UH|0⟩;
  - θ ~ U(−0.1π, 0.1π), seeds 0–9 shared between the starts (`code/common.py`: `INIT_SCALE=0.1`, `uniform(-π,π)*0.1`).
- **Optimiser and the two regimes:** L-BFGS-B, either
  - a **fixed budget** of 150 iterations with default tolerances, or
  - a **stationary stop**: ftol 1e-15, gtol 1e-10, ≤20,000 iterations, |g| logged.
  - One sentence: default tolerances are not convergence (|g| = \sixAGradMin–\sixAGradMax; Appendix D).
- **Simulators:**
  - state vector for n≤20; exact MPS of bond 2^L for n≥16;
  - validation \valE / \valG over \valChecks checks;
  - overlap of \overlapRuns runs, of which the \overlapConv converged ones agree to \overlapConvMax pp.
  - Stage 6C uses exact MPS **at every size** (`code/stage6c.py`).
- **Table II (NEW): settings of every experiment.** Columns: model, n, ansatz, init width, optimiser, budget/tolerance, seeds, simulator, software version.
  - Sources: SP Setup and SR Table "design".
  - Include PennyLane 0.44.1 for the small-scale init sweep (`results/init_small_raw.csv`) vs 0.38 for HPC.
- **Table III (NEW): rule provenance.** One row per rule: text | when fixed relative to which data | outcome as written. Source: SR §2.4, SR §4 (ix)–(xi), README amendments.

  | Rule | When it was fixed |
  |---|---|
  | Success rule | before the runs |
  | Catch-up thresholds | after Check 2 |
  | Stage-4 amendments | after the runs started |
  | Stage-6C convergence rules | before |
  | Growth rule | after the 64/100 results, before 8–32 |
  | "Same answer" band | after |
  | "From 20 qubits on" wording | after (reviewer) |
  | Stage-6B specificity rule | before; **failed** |
  | Stage-6B per-cell summary | after |
  | Stage-5A 1000-iteration arm | added beyond the plan (README l.229–230) |
- **Statistics:**
  - paired by seed; win counts; median ratios;
  - exact paired tests and bootstrap CIs, from the new generator (§5.4).

### V. Fixed budget: the Hadamard start at 8–100 qubits
- **Fig. 3** = `fig_gain_heatmap.pdf`, with `fig_paired_100q.pdf` as panel (b). **Table IV** = `table_100q.tex`.
- P1: success-rule counts \passEight…\passHundred = 6, 8, 8, 9, 10, 10, 10. Every seed won on 10/11 at n≥32. Single seeds 1.9–15,403× (\gainSeedMinBig–\gainSeedMaxBig).
- P2: error growth 8→100: Hadamard ≤\hadGrowMax×, normal up to \plainGrowMax×. `fig_error_scaling.pdf` goes to Appendix B.
- P3: TFIM h=0.5 is a 1.06× gain (9/10 wins, 1 tie). **Do not write "no gain"**, and relabel `fig_pair` panel (a) (P17).
- P4: the starting energy does not predict the fixed-budget gain: Kitaev Δ=0.5, μ=2 starts at 68% vs 64% and gains 541×. Add "this is speed": at convergence this problem is "same answer" (P14).
- P5: the normal start hits the cap in \capPlain% of runs (\capPlainHundred% at 100), the Hadamard start in \capHad%. This regime therefore measures mainly speed. Forward pointer to Sec. VI.

### VI. Run to stationary points: speed versus answer (core)
- **Fig. 4** = `fig_pair.pdf` at the head of the section. Fix the panel (a) label. The caption states that the bottom panels are exact MPS at all sizes and still jump at 16→20 (verified, P5).
- **VI.A Stationarity:**
  - \sixCRunsAll runs, none capped, all |g| ≤ \sixCGradMaxAll (median \sixCGradMedian);
  - \sixCAbnormalAll line-search stops that satisfy the gradient criterion;
  - Hessian result if done (§5.4), otherwise "stationary, not certified minima".
- **VI.B The three-way split** (**Table V** = `table_stage6c.tex`):
  - **6 same (median):** speed 8.5–125× at 64 and 16–188× at 100. Per seed: 0 of 60 seeds ≥2× worse at 64; 7 of 60 at 100 (TFIM h=1.5: 3 seeds, 24×; h=3: 4 seeds, 2,725–12,289×); 9 of 60 at 100 fall outside the 1.1× "reach" band. The h=3 verdict is one seed away from "does not catch up".
  - **3 better (Kitaev):** 2.2–574×; 50 of 60 runs, pooled over 64 and 100 (25+25), are ≥2× worse.
  - **1 partial:** Kitaev Δ=1, μ=1, r_c = 1.12 / 1.44.
  - **1 worse (TFIM h=0.5):** 13× in 10/10 seeds at both sizes, after 12,410 vs 196 iterations. **This holds at L=2.** At L=4/6 the Hadamard start reaches 0.0067/0.0059% within 500 iterations (`table_depth.tex`), below the converged L=2 normal start of 0.0072%. Say so (P18).
  - **Kitaev Δ=0.5, μ=1 wording:** "better answer (r_c 3.02/2.17), though most of its 6.9× fixed-budget gain is speed" (P14).
- **Fig. 5 (NEW, data, two panels)**, generated by a new script `make_fig_speed_answer.py` that also writes `numbers_paper.tex`:
  - **(a) Speed-vs-answer map** (log–log):
    - x = 150-iteration gain = median(normal)/median(Hadamard) at max_iter=150, from `results/stage2_mps.csv`;
    - y = r_c, from `results/stage6c.csv`;
    - filled markers n=100, open markers n=64;
    - colour = s (`table_stage6c`);
    - shaded band 1/1.1 ≤ r_c ≤ 1.1; dashed y = x ("all of the fixed-budget gain survives convergence");
    - each of the 11 problems labelled.
  - **(b) Per-seed scatter at n=100:**
    - x = Hadamard final error, y = normal final error (`stage6c.csv`, `rel_error_pct`, paired by seed);
    - colour by group (same / better / partial / worse);
    - lines y=x, y=1.1x, y=2x;
    - annotated counts 7/60 (≥2×) and 9/60 (>1.1×) for the same-answer group, and 25/30 for the better-answer group at 100.
- **VI.C Same spectrum, opposite verdicts.**
  - At 150 iterations: 1.06× vs 1,047×.
  - At convergence: normal 13× better (0.0072% vs 0.095%) vs Hadamard 550× better (0.0071% vs 3.93%).
  - The best errors agree to \sixCBestDiffMax=1.4%. **Not "about 1%"** (P16).
  - Size dependence: TFIM normal-better from 12 qubits on (4.5× at 12). Kitaev: equal up to 16, 267× at 20.
- **VI.D Iterations versus n** (**Fig. 6** = `fig_iters.pdf`):
  - pooled Hadamard 161–223, slope 0.07, described as "nearly constant", not "the same" (P7);
  - normal 384→5,383, slope 1.02, about 51 per qubit;
  - growth rule: 11/11 **with provenance**, plus 9/11 on the out-of-sample 8–32 data, and the TFIM h=0.5 bimodality (6/10 slow seeds at 64, 1/10 at 100);
  - function-evaluation ratio 3.3–138× (\sixCFevMin–\sixCFevMax);
  - every Hadamard run at n≥12 is within 1.1× of its final error by 150 iterations, so s *understates* the time-to-answer ratio;
  - wall-clock: the CSVs have `wall_time_s` (median ratio at n=100 is 6.7–153× across problems **[judge, from stage6c.csv]**). Add it to the generator before quoting.
- **VI.E The trap appears with size.**
  - At 8–16 qubits no r_c ≥2 (max \sixCSmallRatioMax=1.47).
  - "Does not catch up" verdicts at 20, 32, 64, 100: 2, 2, 3, 3 problems.

### VII. What sets the faster start
- **P1 Ladder direction:**
  - the identity;
  - 44/44 cells from 20 qubits and 28/33 at 8–16;
  - **Table VI** = `table_reverse.tex`, **extended** with median iterations (see below);
  - honest margins: TFIM h=1 reversed 1.28 vs 1.57; Kitaev Δ=0.5, μ=0.5 reversed 0.835 vs 0.895. Neither passes the 2× rule, and 5 seeds cannot reach two-sided paired p<0.05 (minimum 0.0625).
  - Equality with the rotated partner holds in distribution, not seed by seed (P8).
  - **Add the iteration counts already in `results/reverse_ladder_n12.csv` (column `n_iter`, verified by the judge).** These are median iterations at the 150 cap with default tolerances:

    | Problem | Forward \|+⟩ | Forward \|0⟩ | Reversed \|+⟩ | Reversed \|0⟩ |
    |---|---|---|---|---|
    | TFIM h=1 | 18 | 150 | 150 | 66 |
    | TFIM h=2 | 21 | 150 | 150 | 27 |
    | Kitaev Δ=0.5, μ=0.5 | 101 | 150 | 150 | 40 |
    | Kitaev Δ=0.5, μ=2 | 43 | 150 | 150 | 12 |

    This is direct, if small, evidence that reversing the ladder swaps which start stops sooner (default tolerances, n=12, 5 seeds). Generate the numbers via the script, not by hand.
- **P2 Proximity:**
  - it explains the answer in the key pair (\prodZeroTf vs \prodPlusTf);
  - it is not general: Kitaev Δ=0.5, μ=1, and the μ=2 chains;
  - reconcile with SP's "only where the reference lies close" (P10): proximity can set the converged answer, ladder locality sets the speed.
  - Hypothesis only; the locality→hardness link is untested.
  - Compression is consistent with the hypothesis: SVD χ=32 gives \paHadStartSvd% vs \paNormStartSvd%; mean bond \paHadStartBond vs \paNormStartBond of 64. One sentence; details in Appendix B.
- **P3 Start controls** (**Fig. 7** = `fig_controls.pdf`):
  - report the as-written failure first: specific at **no** size;
  - wide angles worse in 30/30 cells at n≥32 (**7/8 at 16**) and wide+H in 30/30;
  - wide_first beaten in 21/30, and lands on the Hadamard answer in 31/60 seeds on μ=2;
  - all at 150 iterations, with 52–86% of control runs capped. No final-quality claim.

### VIII. Robustness at fixed budget
- **Depth:**
  - **Table VII** = `table_depth.tex`; `fig_depth.pdf` goes to an appendix;
  - every seed won in 22/24 cells; rule met in 19/24; 3.6–75× at 100;
  - extra layers help only on TFIM h=0.5, which is also the qualification of VI.B;
  - 5 seeds, 500 iterations; normal start capped in 85% of runs at L=4 and L=6.
- **Rings** (`fig_ring_heatmap.pdf` in Appendix C):
  - rule met 0, 4, 10, 10, 10 at n=8–100; gains 2.5–1,327×;
  - reversal at 8 qubits (10/11, up to 3.8×);
  - no ring-bond gate.

### IX. Discussion and limitations
1. **Unified reading.** In every case the gain came from the reference or start. The FFFT helped only as a compiler of a reference that Givens networks also prepare. QFT-before is a Hadamard layer, so remove the QFT's two-qubit gates: the archival QFT arm cost a median of 31 two-qubit gates vs 14 (`Complete_Experimental_Report_2026-09-21/README_REPORT.md`, l.77).
   - Replace SR's phrases "the Fourier transforms themselves did not help" and "only robust gain" with "helped only through the reference they prepare" (P10).
2. **Benchmarking checklist** (also the QCE/poster box):
   - report ε_ref, the initialisation width, the ladder direction and the stopping criterion with |g|;
   - never read a fixed-budget gain as an answer gain;
   - never read a reference effect off a wide-initialisation median.
3. **Limitations** (merge SR's five with SP's): one ansatz family and one ladder at scale; one optimiser; 10 seeds (5 in depth and reversed-ladder runs); stationary ≠ minimum; noiseless (liu2022); free fermions; interacting models only at ≤12 qubits; post hoc rules (Table III).
4. **Next steps:** reversed ladder at large n; a second optimiser (natural gradient, wierichs2020); shot noise; interacting chains via MPS; the isotropic 3×4 Hubbard lattice.

### X. Conclusions (5 bullets, mirroring the claims ledger C1, C5, C8, C10/C13, C15)

### Appendices / Supplement
- **A.** Proofs of the identities.
- **B.** MPS simulator, validation, overlap; compression (`fig_compression.pdf`, `table_q3.tex`); error scaling (`fig_error_scaling.pdf`).
- **C.** Rings: exact energies with parity, `fig_ring_heatmap.pdf`, the ring Fourier check (`table_ring_fft.tex`; textbook LSM parity; measurement settings 2 / ≥45 / 387).
- **D.** Default tolerances are not convergence: Check 2, Stage 3, Stage 6A (`table_check2.tex`, `table_stage3.tex`, `table_stage6a.tex`, `fig_check2_scaling.pdf`, `fig_speed_check2.pdf`).
- **E.** Small-scale extras:
  - the full 1D sweep (`smallscale_fig1_start_vs_final.pdf`; pooled ρ=0.45 vs within-setting 0.00 over 51 settings);
  - Heisenberg / tight-binding basis effects;
  - Hubbard run-by-run consistency;
  - Hubbard pooled ρ=0.73, with the caveat that it pools arms at very different error levels (P19).
- **F.** Statistics tables (from `numbers_stats.tex`) and Hessian results.
- **G.** Provenance, verification protocol, AI-use disclosure. Archival history in one paragraph with the EXP-029 caveats.

**Cut entirely:**
- the 2D 4×4 spin preliminary (253/720 runs; its h=1 reversal reads as a contradiction of the 1D large-scale h=1 result);
- tight binding at n=12 (incomplete);
- cloud cost;
- stage IDs in the main text (use descriptive names; keep the IDs in Appendix G);
- the "a colleague requested / third reviewer found" narrative.

---

## 5. Claims ledger

| # | Claim | Evidence | Numbers (source) | Caveat | Risk |
|---|---|---|---|---|---|
| C1 | Every QFT variant used maps \|0…0⟩ to \|+…+⟩. QFT-before = Hadamard start = first R_Y layer shifted by π/2 | SR §1 items 1–2; Check 1; SP Setup | 110 pairs, ΔE=0 (\checkOnePairs, \checkOneMaxdE); QFT- and AQFT₂-before agree to 3e-6 (SP) | Input \|0…0⟩ only, not the Fermi sea of the Hubbard wrapper | low (the risk is "trivial") |
| C2 | TFIM(h) and Kitaev(Δ=1, μ=h) are H^⊗n-conjugate | SR §1 item 3 | — | Textbook; a tool, not a finding | low |
| C3 | Forward ladder = running parity in Z and local in X; reversed = R·H·C·H·R; \|−⟩ start ≡ \|+⟩ start up to boundary signs | SR §4 and §3.3; `identities.json` | — | Exact | low |
| C4 | On Hubbard 2×3, an FFFT wrapper raises the error | SP Results; Fig. 2(a) | δ=−1 in 41/45 (56/60); 0.19 vs 0.016 (U/t=8, L=6) | One anisotropic lattice (t_x=2t_y), 5 seeds, HVA, 200 iterations, no multiplicity correction | medium |
| C5 | The FFFT-prepared free-fermion reference beats the alternatives | SP Results; Fig. 2(b) | 15/15 vs clustered and random; 13/15 vs Néel-like (δ=−1); 0.104 vs 0.651, 9.4e-3 vs 0.42 | Givens networks prepare the same state; "a good reference helps" is expected. The claim is the separation, not novelty | medium |
| C6 | 1D: the \|+⟩ reference helps the TFIM (h/J=3) only from near-zero angles | SP Table I | 10× (δ=−0.68), 26× (δ=−1); gone at [−π,π] | n=4,6; EfficientSU2; init [−0.1,0.1] **rad** (not 0.1π); 150 iterations with finite-difference gradients, never converged | medium |
| C7 | At a fixed reference, "basis" effects have either sign | SP Table I | TFIM QFT-after ≈100× worse; Heisenberg 12–24% better | Confounded with circuit structure (A vs F†AF); weak δ at n=6 → appendix | high (keep in appendix) |
| C8 | At 150 iterations the Hadamard start wins every seed on 10/11 problems at 32–100 qubits | SR §3.1; `table_100q.tex`; Fig. 3 | 3.8–4,739× (\gainMinBig–\gainMaxBig); seeds 1.9–15,403× | Fixed budget; normal start capped in 88% of runs (95% at 100) | low as worded |
| C9 | The success count rises with n | \passEight…\passHundred | 6, 8, 8, 9, 10, 10, 10 | Fixed budget | low |
| C10 | At stationary points (64/100 qubits) the outcome splits 6 same / 3 better / 1 partial / 1 worse | `table_stage6c.tex`; Stage 6C | |g|≤5.4e-6 for all 1,540; speed 8.5–125× (64) and 16–188× (100); 2.2–574×; 13× | Medians: 7/60 seeds ≥2× worse and 9/60 >1.1× at 100. Same-answer band chosen post hoc. Stationary ≠ minimum. One optimiser path per seed | medium |
| C11 | Iterations to the tight stop: nearly flat (Hadamard) vs ∝ n (normal) | `fig_iters`; \sixCItHadLo/Hi, \sixCPooledSlope* | 161–223 (slope 0.07); 384→5,383 (slope 1.02, about 51/qubit); fev 3.3–138× | Counts iterations to a machine-precision stop; most Hadamard iterations are polishing | low |
| C12 | The speed ratio s grows with n | \sixCGrowCount, \sixCSmallSlopePos | 11/11 by a post hoc rule; 9/11 on 8–32 alone | Includes TFIM h=0.5 bimodality and 5 problems where s is not a pure speed-up. **Headline as "9/11 out of sample; 11/11 under the rule fixed after 64/100"** | high if stated as 11/11 |
| C13 | Same spectrum, opposite verdicts | `fig_pair`; SR §1 | 1.06× vs 1,047× (150 it); 13× vs 550× (converged); best errors within 1.4% | L=2 only (deeper Hadamard runs beat it); expected in principle for an ansatz that is not rotated; the size of the effect is the result | low–medium |
| C14 | Worse stationary points of the normal start appear with size | Stage 6C extension | no r_c≥2 at 8–16 (max 1.47); "not" verdicts 2, 2, 3, 3 at 20/32/64/100 | Two layers; one optimiser | medium |
| C15 | The ladder-local start stops sooner; reversing the ladder swaps the roles | identity; \sixCSoonerBig, \sixCSoonerSmall; `table_reverse` + `reverse_ladder_n12.csv` n_iter | 44/44 (n≥20), 28/33 (8–16); reversed n=12: \|0⟩ wins 5/5 on all 4 problems and stops sooner (12–66 vs 150 iterations) | "20 qubits" threshold post hoc; reversed runs n=12, 5 seeds, fixed budget, small error margins on 2/4 problems; locality→hardness untested | medium |
| C16 | Starting energy or proximity does not explain the gain in general | `table_100q`; SR §4 | Kitaev Δ=0.5 μ=2: 68% vs 64%, 541× (speed only); Kitaev Δ=0.5 μ=1 better despite \|0⟩ being closer | 541× is speed (same answer at convergence) | medium |
| C17 | Small angles are needed at this budget; the Hadamard layer is not uniquely sufficient | Stage 6B; `fig_controls` | wide worse 30/30 at n≥32 (7/8 at 16); wide+H 30/30; wide_first 21/30; specificity rule met at no size | 150 iterations, 52–86% of runs capped; scale U(−0.1π,0.1π) only | low (negative result) |
| C18 | The fixed-budget pattern holds at L=2–6 and on rings from 32 qubits | `table_depth`; ring macros | 22/24 all-win, 19/24 rule; rings 10/11 at 32–100 (2.5–1,327×); reversal at 8 (10/11, ≤3.8×) | 5 seeds; 500 iterations; 4 selected problems; no ring-bond gate | medium |
| C19 | No Fourier transform diagonalises these ring Hamiltonians, and measurement gets costlier | `table_ring_fft.tex` | off-diagonal ≥0.47; QWC settings 2 / ≥45 / 387 (TB, n=6) | n=4–8; textbook parity physics | low |
| C20 | Exact MPS of bond 2^L makes 100-qubit runs exact and cheap; Hadamard-start states compress, normal-start states do not | SR §2.3, §3.4 | \valE, \valG; χ=32: 5.5e-4% vs 36%; bond 28 vs 59 of 64 | Also means these circuits are classically easy | low |
| C21 | Default L-BFGS-B tolerances are not convergence | SR §3.2 (6A); continuation check | |g| 4.5e-4–9.9e-3; 1 and 4 same-answer problems misclassified at 64/100 | Methodological | low |

### 5.4 New analyses required before the journal submission (all from existing files; no new runs unless marked)

1. **`numbers_stats.tex` (new generator).**
   - Per cell, an exact paired sign test and a Wilcoxon signed-rank test, plus bootstrap 95% CIs on median ratios. Data: `stage1_statevector.csv`, `stage2_mps.csv`, `stage6c*.csv`.
   - Arithmetic the authors must know before choosing the family:
     - with 10 seeds and 10/10 wins, the two-sided exact p is 2/1024 ≈ 1.95e-3 and the one-sided p is 9.8e-4;
     - Holm over all 33 cells at 32–100 qubits starts at 0.05/33 ≈ 1.5e-3, so **two-sided tests would reject nothing**;
     - Holm **within each size** (11 tests, 0.05/11 ≈ 4.5e-3) rejects all 10/10 cells;
     - with 5 seeds the paired two-sided minimum is 0.0625, so the depth and reversed-ladder cells can never reach 0.05. Report them descriptively, or use SP's unpaired exact Mann–Whitney (minimum ≈0.008).
   - Recommendation: two-sided, Holm within size, stated in Table III **before** computing.
2. **Hessian check (no new runs).** Final angles are stored in `results/stage6c_x.jsonl` and `stage6c_small_x.jsonl`. Compute the lowest Hessian eigenvalue with exact MPS Hessian-vector products and Lanczos for the 60 runs on the 3 "better" problems, the 9 off-band same-answer seeds at 100, and a random sample of the rest. Report the counts of saddles vs minima.
3. **`numbers_smallscale.tex`** from `paper/make_figures.py`.
4. **`table_reverse` extension** with median `n_iter` (above).
5. **Absolute and per-site error columns** for `table_100q` and `table_stage6c` (from `exact_energy` and `final_energy` in the CSVs).
6. **Optional new runs** (authors decide; `qft-vqe` budget): a second optimiser (natural gradient or Adam) on the key pair at 32 qubits; the reversed ladder at 32–64 qubits for 2 problems.

---

## 6. Referee objections and preemption

1. **"Starting from |+⟩ is textbook; Clifford warm starts exist."**
   - Concede it in Intro P3; the Hadamard start *is* a Clifford point.
   - Novelty is claimed only for:
     - showing that reported QFT gains are this start (C1);
     - the speed/answer decomposition at stationarity up to 100 qubits (C10–C14);
     - the ladder-direction rule (C15);
     - the same-spectrum pair (C13).
   - Verify and add CAFQA and warm-start papers (in neither bibliography).
2. **"Free fermions are trivial; MPS-simulable."**
   - State the scope in the abstract.
   - Exact E₀ and exact gradients at 100 qubits are what allow clean measurement of optimisation behaviour.
   - Interacting evidence is the 12-qubit Hubbard result only.
   - Heisenberg and XXZ showed no reliable gain at 6–8 qubits and were not scaled.
   - No generalisation claim.
3. **"Fixed budgets conflate speed and quality."** Sec. VI and Fig. 5(a) exist for this. Every fixed-budget number is labelled.
4. **"Stationary ≠ minimum; one optimiser path."** Hessian check (§5.4.2), Stage 6A continuation runs, and best errors of the twin pair within 1.4%. A second optimiser is a limitation, or an optional run.
5. **"10 seeds and medians are not statistics."**
   - Per-seed counts, Fig. 5(b) showing every seed, and the generated tests with the family declared in advance (§5.4.1).
   - Admit that 5-seed cells cannot reach significance with a paired test.
6. **"Forking paths / post hoc rules."**
   - Table III, with outcomes as written first: specificity failed; growth 9/11 out of sample; 28/33 below 20 qubits.
   - Make the git history public or archive it (Zenodo DOI) so the timestamps can be checked (open decision).
7. **"One ladder, one ansatz: an artefact."**
   - The dependence on the ladder is the result. The reversal is exact, and the n=12 runs show the swap in both error and iterations.
   - Large-n reversed runs are missing (limitation or optional run).
8. **"Iterations are not cost."** Same circuit and gradient cost per iteration. Function evaluations 3.3–138×, wall time (once generated), and the polishing argument.
9. **"The 16→20 jump is the simulator switch."** Stage 6C runs exact MPS at every size and shows the jump (Kitaev Δ=1, μ=0.5: r_c 1.03 at 16 → 267 at 20). The overlap check gives 440 runs, converged ones within 1.9e-5 pp.
10. **"The initialisation scale is arbitrary, and the two studies differ."**
    - Table II: [−0.1,0.1] rad (SP) vs U(−0.1π,0.1π) (SR); EfficientSU2 vs RealAmplitudes.
    - Wide controls only at U(−π,π); a scan of the scale is a limitation.
11. **"Small and large TFIM results disagree."** Separate sections; the 2D preliminary is cut. At convergence TFIM h=1 is "same answer" anyway.
12. **"The locality mechanism is hand-waving."** Labelled as a hypothesis, consistent with the compression data and the identity; the causal test is not done.
13. **"The FFFT reference is just a Slater determinant / Hartree–Fock."** Agree (jiang2018, kivlichan2018; google2020hf is in the bib, so cite it here). The claim is only about separating reference from basis.
14. **"Relative energy error hides state quality at 100 qubits."** Add absolute and per-site errors (§5.4.5). Fidelity is not meaningful at n=100; optionally report it at n≤16.
15. **"AI-agent verification is not independent review."** Call it an internal reproducibility check (Appendix G and acknowledgments). Never put it in the abstract. Check the journal's AI policy.
16. **"Noise and shots."** Limitation, citing liu2022. No hardware claim.
17. **"Anisotropic tiny Hubbard lattice."** Stated in the abstract ("2×3") and the body (t_x=2t_y). The isotropic 3×4 lattice is future work.

---

## 7. Per-venue cut plan

**Sequencing:**
1. APS by **21 Oct 2026**. This also locks the author order.
2. Journal preprint (arXiv) before **1 Dec**.
3. DPG by **1 Dec**.
4. QIP by **4 Dec**, with the technical manuscript = the journal PDF.
5. Journal submission after the QIP upload.
6. TQC on the without-proceedings track only.
7. QCE27 paper track: **not in parallel with the journal** (recommendation: skip it; a QCE poster only if its rules allow prior work, to be checked).

| Version | Keep | Floats | Drop |
|---|---|---|---|
| **Journal (PRA/PRR, RevTeX 4.2)** | §4 in full | Figs 1 (new), 2, 3, 4, 5 (new), 6, 7; Tables I–VII; Appendices A–G | 2D spin preliminary; cloud cost; stage IDs in the main text |
| **IEEE QCE short / NIER** (4–6 pp + 1 p refs, IEEEtran 10 pt; only if the journal is held) | Intro (3 paragraphs); Proposition 1 (proofs cited to arXiv); Hubbard as one paragraph with numbers; V (P1, P5); VI.B–D; VII.P1; benchmarking-checklist box; limitations | Fig. 1(b,c) at column width; `fig_pair` (figure*); Fig. 5(a); one compact table at n=100 (problem / 150-it gain / r_c / s / verdict, from `table_100q` + `table_stage6c`) | SP Table I, small-scale figures, controls, depth, rings, compression, ring FFT, appendices |
| **TQC extended abstract** (≤3 pp excl. refs, single column, ≥11 pt) | Exact statements first (Proposition 1, MPS bond 2^L), then evidence (C8, C10, C11, C13, C15), Hubbard in one sentence | `fig_pair` and a 4-row table (key pair + Kitaev Δ=0.5 μ=0.5 + TFIM h=3 at n=100) | Everything else |
| **2-page poster summary** | Message box; identity box (Fig. 1b,c); setup line; 3 results (fixed budget, speed vs answer, ladder); Hubbard panel; checklist; limitations line | `fig_gain_heatmap`, `fig_pair`, `fig_iters`(a), `smallscale_fig2`(b) | All tables except a 3-line key-pair table |
| **APS** (about 1,300 characters, plain text) | Text below | — | — |
| **DPG** (text only; check the form limit) | Text below. Talk is 12+3 min, about 6 slides mirroring the poster. Sort under quantum information | — | — |
| **QIP poster** | Journal abstract (§3) + fit paragraph below; technical manuscript = journal PDF. The submission is frozen once marked complete | — | — |

**TQC fit risk: high.** TQC is theory-focused and the identities are elementary. **QIP fit risk: medium–high.**

**APS abstract (1,209 characters, 208 words, counted with python):**

> A Fourier transform placed in a variational circuit changes both the basis and the state the ansatz starts from. We separate the two in noiseless VQE simulations. On a 2x3 Fermi-Hubbard lattice (12 qubits) the fermionic Fourier transform raises the error as a wrapper around the ansatz but, used only to prepare the free-fermion reference, beats clustered and random references in all 15 cells. Every qubit QFT maps |0...0> to |+...+>, so "QFT before the ansatz" is a Hadamard start. With exact matrix-product-state simulation we follow this start on Ising and Kitaev chains of 8 to 100 qubits. After 150 L-BFGS-B iterations it wins every seed on 10 of 11 problems at 32-100 qubits (median gains 3.8x to 4,739x). Run to stationary points it is mainly a speed-up: it needs a flat 161-223 iterations, the normal start about 51 per qubit. At 64 and 100 qubits the median final errors agree on 6 problems, are lower on 3 and higher on 1: on the Ising chain at h=0.5 the Hadamard start ends 13x higher, on its Hadamard-rotated Kitaev twin, with the same spectrum, 550x lower. The faster start is the one around which the CNOT ladder acts locally. The models are classically solvable; we claim no quantum advantage.

<!-- Number sources: same macros as §3. "lower on 3 / higher on 1" = \sixCNoProblems and the TFIM h=0.5 row; the partial problem (Kitaev Δ=1 μ=1) is the 11th. -->

**DPG abstract (770 characters, counted with python):**

> A Fourier transform placed before a variational ansatz changes the start state, not only the basis. Every quantum Fourier transform maps |0...0> to |+...+>, so "QFT before the ansatz" is a Hadamard start. With exact matrix-product-state simulation of Ising and Kitaev chains of 8 to 100 qubits, this start wins every seed on 10 of 11 problems at 32-100 qubits after 150 L-BFGS-B iterations (median gains 3.8x to 4,739x). Run to stationary points it is mainly a speed-up: the iterations it needs stay flat while the normal start needs about 51 per qubit; the final answer is better on 3 problems and worse on 1. The faster start is the one around which the CNOT ladder acts locally. On the 2D Hubbard model the fermionic Fourier transform helps only as state preparation.

**QIP fit paragraph** (adapted from the venue plan):

> Fit to scope: the work concerns the theory and practice of variational quantum algorithms. Its core results are exact circuit identities — a QFT on |0⟩^⊗n is a Hadamard layer; a CNOT ladder is non-local in the Z basis and local in the X basis; the reversed ladder is its Hadamard-and-mirror conjugate. These identities explain an optimisation effect measured with exact, classically efficient matrix-product-state simulation up to 100 qubits. The work bears on how variational gains should be attributed and benchmarked, and on the classical simulability of shallow hardware-efficient circuits.

---

## 8. Problems in the sources, with the judge's verdicts

| # | Problem (raised by) | Verdict | How it was checked |
|---|---|---|---|
| P1 | README Check-2 verdicts are swapped (all three plans) | **CONFIRMED.** At n=16, Kitaev Δ=1 μ=0.5 has r=3.73 ("does not catch up"; README says partial); Kitaev Δ=0.5 μ=1 has r=1.37 (partial; README says "does not"); TFIM h=0.5 has r=1.45 (partial; README says "converges either way"). README "about 6×" vs \ckSpeedMin–\ckSpeedMax = 4–22× | Recomputed from `results/stage1_statevector.csv` (plain at 1000 iterations / hadamard at 150, n=16); matches `table_check2.tex` |
| P2 | README numbers are stale (all) | **CONFIRMED** | README: 288 matched runs within 1.7e-6 (l.106–107) vs \overlapRuns=440 and \overlapConvMax=1.9e-5; 0.5%/87% (l.149) vs \capHad=0.6 and \capPlain=88; "26 iterations at every size" vs \itHadMin–\itHadMax=24–28; "7 pages" (l.3); "whole 150-iteration gain is speed" (l.370) vs "in the median"; "9–125×" (l.369) vs 8.5 (rounding). **Rule: never cite the README results log; cite macros.** |
| P3 | Threshold behind "7 of 60 end higher" is undefined (narrative, venue) | **CONFIRMED.** At 100 qubits, 7 = seeds ≥2× worse (3 on h=1.5 + 4 on h=3). 9 seeds are >1.1× worse (adds 2 on TFIM h=1). At 64: 0 at ≥2×, 1 at >1.1× | **[judge, from `stage6c.csv`]**. State "≥2×" wherever 7 appears |
| P4 | "50 of 60" is pooled over two sizes | **CONFIRMED** (25/30 at 64 + 25/30 at 100). Not an error; say "pooled over 64 and 100 qubits" | **[judge, from `stage6c.csv`]** |
| P5 | The fig_pair 16→20 jump could be the simulator switch (referee, narrative) | **REFUTED as an artefact.** Stage 6C uses exact MPS at all sizes (`code/stage6c.py`). Kitaev Δ=1 μ=0.5: r_c 1.03 (16) → 267 (20) | **[judge, from `stage6c_small.csv`, `stage6c.csv`]** |
| P6 | "Growth on all 11" is unqualified (all) | **CONFIRMED.** The rule was fixed after 64/100 (SR l.237–238). 9/11 out of sample (\sixCSmallSlopePos). TFIM h=0.5's 64→100 jump is seed bimodality (SR l.386–388). SR abstract and conclusion 3 omit this | SR text + macros |
| P7 | "Same number of iterations at every size" overstates the data (referee) | **CONFIRMED.** 161–223, slope 0.07; write "nearly constant" | Macros |
| P8 | The reversed-ladder "confirms it by the same factors" is overstated (referee, venue) | **CONFIRMED.** Margins 1.28 vs 1.57 and 0.835 vs 0.895; equality holds only in distribution. **New:** `reverse_ladder_n12.csv` has `n_iter`, so the speed swap *is* directly observed at n=12 (|0⟩ start median 12–66 iterations vs the 150 cap for |+⟩, reversed ladder). SR's "errors only" understates the available data | `table_reverse.tex`; **[judge, from `reverse_ladder_n12.csv`]** |
| P9 | The archival EXP-029 motivation is weak (narrative) | **CONFIRMED.** CSV never committed; effectively single-seed (974/1,010); Cliff's δ=−0.125 "negligible" overall; costs 31 vs 14 two-qubit gates. Do not base claims on it | `Complete_Experimental_Report_2026-09-21/README_REPORT.md` l.62, 70, 77, 79 |
| P10 | Framing conflicts: "the FTs did not help" / "only robust gain" (SR) vs FFFT state-prep 15/15 (SP); SP proximity ("only where close") vs SR 541× from a farther start (all) | **CONFIRMED** | SR l.21–22, 54, 615, 732; SP Intro and Results; `table_100q` |
| P11 | SP's "Every ansatz satisfies A(0)=I" (venue) | **CONFIRMED false as stated** for EfficientSU2 and RealAmplitudes (CNOT ladder at θ=0; `qft_vqe/ansatze.py` l.38–39). The conclusions survive because the ladder fixes \|0…0⟩ and \|+…+⟩. Reword | Code + algebra |
| P12 | SP Table I, TFIM n=4 at [−π,π]: median 0.0039 (before) > 0.0028 (none) yet δ=−0.28 (venue) | **NOT AN ERROR.** Bimodal "none" arm: 2 of 5 seeds at 1.35% and 1.37%; δ = (9−16)/25 = −0.28. Add a caption note | **[judge, from `results/full_benchmark_raw.csv`]** |
| P13 | Small-scale gains are fixed-budget results (narrative) | **CONFIRMED** (150 iterations with finite-difference gradients, default tolerances). Label them so | SP Setup |
| P14 | Kitaev Δ=0.5 μ=1: "better answer" vs Discussion's "mostly speed" (referee); "starting energy does not explain" uses a problem that is speed only (referee, venue) | **CONFIRMED, wording only.** Both statements are true: r_c 3.02/2.17 against a 6.9× fixed-budget gain. Use the combined wording in VI.B. The 541× example is speed only | `table_stage6c`, `table_100q` |
| P15 | Terminology: SP's reference error vs SR's start error (narrative) | **CONFIRMED.** Define both terms | `table_100q` vs \prodZeroTf, \prodPlusTf |
| P16 | "Best error the same to about 1%" (narrative, venue) | **CONFIRMED.** \sixCBestDiffMax = 1.4% | Macro |
| P17 | TFIM h=0.5 described as "no gain" at 150 iterations (narrative) | **CONFIRMED.** It is 1.06× with 9/10 wins (1 tie); `fig_pair` panel (a) prints "no gain". Relabel | Rendered `fig_pair.pdf`; `table_100q` |
| P18 | "Normal start better on TFIM h=0.5" is an L=2 statement (narrative) | **CONFIRMED.** At L=4/6 the Hadamard start reaches 0.0067/0.0059% within 500 iterations, below 0.0072%. This is not a converged comparison at L=4/6 | `table_depth.tex`, \sixCTfNormal |
| P19 | Hubbard pooled ρ=0.73 repeats the pooling flaw that SP diagnoses in 1D (venue) | **AGREED** (design concern). Move it to an appendix with a caveat | SP text |
| P20 | Initialisation scales differ by π (all) | **CONFIRMED.** [−0.1,0.1] rad vs U(−0.1π,0.1π). PennyLane 0.44.1 (small-scale init sweep) vs 0.38 (HPC) | `configs/init_small.yaml`; `qft_vqe/runner.py` l.77; `HPC.../code/common.py` l.21 and l.124–125; `results/init_small_raw.csv` |
| P21 | "Wide angles worse in all 30 cells" lacks the size qualifier (venue) | **CONFIRMED.** n≥32 only; 7/8 at 16 | \sixBWideSixteen/\sixBCellsSixteen |
| P22 | SR abstract leads with "decision rules fixed in advance" and "independent verification" (narrative, referee) | **CONFIRMED.** Several rules were post hoc, and the verifiers were AI agents. Neither may lead the combined abstract | SR l.36–37, §2.4, §4 |
| P23 | Bibliography (all) | **PARTLY RESOLVED.** `shared/references.bib` already merges both (verstraete2009 kept, so replace SR's `vcl2009` key). google2020hf is present but uncited. kulshrestha2026, tripathi2026 and wu2025 are recent arXiv entries **not verified by the judge**: run a fact-check before submission. No reference for a prior "QFT-enhanced VQE" proposal exists | `shared/references.bib` keys |
| P24 | Néel-like "13 of 15" counts only δ=−1 cells (judge) | **Wording.** By the SP text, the free-fermion reference has the lower median in 14/15 (only U/t=8, L=2 goes the other way). State which count is meant | SP Results |
| P25 | Stage-5A 1000-iteration arm added beyond the plan (referee) | **CONFIRMED**; list it in Table III | README l.229–230 |

---

## 9. Open decisions for the authors

1. **Author order and presenting author.** BRIEF keeps Pandey, Turki. APS locks the list on submission (by 21 Oct), and APS and QIP allow one abstract or poster per presenter. Decide now.
2. **Affiliations, corresponding author, ORCID, funding statement.** These are placeholders in both sources.
3. **AI-use disclosure.** Suggested wording (adapt to the journal's policy):

   > "Numerical verification was assisted by AI agents (separate Claude sessions) that recomputed every reported number from the released result files with independently written code; the authors designed the study, checked all results and take full responsibility for the content."

   Decide whether it goes in Methods, Acknowledgments or both. Do not call it "independent review".
4. **The "colleague" who requested Stage 6.** If this is a co-author, rewrite; otherwise acknowledge by name with consent.
5. **Journal:** PRA (recommended), PRR, or PRX Quantum. PRX Quantum is likely an overreach for free-fermion, no-advantage results.
6. **QCE27:** (a) skip the paper track (recommended), or (b) hold the journal until the QCE decision. TQC: without-proceedings only, or skip.
7. **Data release:** make the repository and commit history public, or archive on Zenodo with a DOI, so the timestamps in Table III can be checked. Choose a licence. Commit or drop the EXP-029 CSV.
8. **New analyses (§5.4):** approve the statistics family (two-sided, Holm within size), the Hessian check, and the optional runs (second optimiser; reversed ladder at 32–64 qubits). Each needs a budget decision (token and HPC limits apply).
9. **Archival history:** one sentence with caveats (recommended), or omit.
10. **Main text vs appendix:** whether depth (Table VII) and rings stay in the main text (recommended: depth in, rings in the appendix).
11. **Title:** the final or the alternative in §2.
12. **Wall-time ratios:** add them to the generator and quote, or omit.
