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

**Refinement (reference state, September 2026, revised after review):** the large effects of a
transform come through the reference state it prepares, and only when the initialization keeps
the circuit near that reference. On 2D Hubbard (init near zero) the FFFT wins as a reference
compiler and loses as a wrapper. In 1D, QFT-Before's |+…+⟩ reference cuts TFIM error 10 to 26×
with init in [−0.1, 0.1] and does nothing with init in [−π, π]. A lower reference energy is not
sufficient (tight binding gets worse, and QFT-After with the same reference is 100× worse on TFIM),
and basis effects at a fixed reference are real and of either sign (12 to 24% better for
Heisenberg, over 1000× worse for TFIM with QFT-After versus QFT-Before). Working rule: a transform helps when it hands the ansatz a reference the ansatz
can improve locally, and the optimizer starts near it.

Canonical findings table: see [FINDINGS.md](FINDINGS.md).
