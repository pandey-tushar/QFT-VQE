# Working Hypothesis

**Sure:** QFT sandwich is just standard VQE on the rotated Hamiltonian `QFT·H·QFT†`,
so it only helps when that rotation makes the ground state simpler for the ansatz,
which we confirmed for free fermion / translation invariant hopping (TightBinding).

**Uncertain:** why the half fractional QFT (alpha approx 0.5) beats both alpha=0 and
alpha=1 on interacting models, whether there is a principled optimal alpha tied to
correlation length or phase, or it is just landscape smoothing we cannot yet predict.

**Refinement (2D Hubbard, July 2026):** diagonalizing part of the Hamiltonian is not
enough, the transform has to make the whole ground state simpler. On 2D Fermi-Hubbard
the FFFT diagonalizes the hopping perfectly (off-diagonal weight 1.0 to 4e-15) but the
local U interaction goes dense in momentum space, so the ground state does not get
simpler and FFFT gives no VQE advantage (matched-reference 2x2 and 2x3, none wins at
every U, FFFT worsens as U grows). This confirms the core claim (helps only when the
whole state simplifies) and narrows the "interacting helps" idea: momentum rotation
helps only when the interaction stays local in the rotated basis. It also backs our
own caveat that the 1D "QFT-Before helps" gains were largely reference/landscape
placement, which the matched-reference test then showed directly.

**Refinement (start state, September 2026):** the transform mostly acts through the state it
prepares. The energy of the state a method starts from (θ=0) predicts final error across our
runs (Spearman ρ +0.73 on 2D Hubbard, +0.45 to +0.60 on 1D with L-BFGS-B), QFT-Before on
|0…0⟩ is just a |+…+⟩ state prep, and on 2D Hubbard the FFFT wins in every U/depth cell when it
builds the Fermi-sea reference (Cliff's δ = −1) but never when it wraps the ansatz. Working rule:
a transform helps when the state it hands the ansatz is closer to the ground state, not because
it rotates the problem into an easier basis.

Canonical findings table: see [FINDINGS.md](FINDINGS.md).
