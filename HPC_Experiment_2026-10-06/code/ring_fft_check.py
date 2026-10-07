"""Stage 5B: does a Fourier transform untangle the Hamiltonian of a closed chain (ring)?

For rings of n = 4, 6, 8 qubits and the benchmark models TightBinding, XY, TFIM (h = 1) and
Heisenberg XXX (benchmark sign conventions), plus TFIM-JW (the same TFIM rotated by Hadamards to
-XX - hZ, the frame in which the Jordan-Wigner fermions and their Fourier transform are
natural), we rotate the Hamiltonian H -> F^dag H F with
  none      F = 1
  QFT       the qubit quantum Fourier transform (2^n x 2^n DFT)
  FFFT-P    fermionic Fourier transform, periodic momenta k = 2 pi m / n
  FFFT-A    fermionic Fourier transform, antiperiodic momenta k = 2 pi (m + 1/2) / n
The FFFTs are Gaussian (number-conserving) unitaries G = exp(i c^dag K c) built from
Jordan-Wigner operators, with U = exp(iK) the single-particle Fourier matrix.

Reported for each (model, n, transform):
  off_all      off-diagonal weight ||H' - diag H'|| / ||H'|| on the whole space
  off_even/odd the same inside the even / odd fermion-parity sector (P = prod Z); left empty
               when the model does not conserve P (benchmark-frame TFIM conserves prod X)
  gs_basis     largest |amplitude|^2 of the ground state of H' (1 = a single basis state)
  terms        number of Pauli terms of H'; settings (n <= 6): qubit-wise-commuting groups
Writes ../results/stage5_ring_fft.csv.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.linalg import expm, logm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "Measurement_Basis_Analysis_2026-09-22", "scripts"))
import pauli as P   # noqa: E402  (exact Pauli decomposition and grouping, numpy only)

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0]).astype(complex)
SM = np.array([[0, 1], [0, 0]], dtype=complex)          # |0><1|: |1> = occupied


def op_on(ops, n):
    out = np.array([[1.0 + 0j]])
    for k in range(n):
        out = np.kron(out, ops.get(k, I2))
    return out


def ring_terms(model, n):
    bonds = [(i, (i + 1) % n) for i in range(n)]
    t = []
    for i, j in bonds:
        if model == "TightBinding":
            t += [(-0.5, {i: X, j: X}), (-0.5, {i: Y, j: Y})]
        elif model == "XY":
            t += [(1.0, {i: X, j: X}), (1.0, {i: Y, j: Y})]
        elif model == "Heisenberg":
            t += [(1.0, {i: X, j: X}), (1.0, {i: Y, j: Y}), (1.0, {i: Z, j: Z})]
        elif model == "TFIM":
            t += [(-1.0, {i: Z, j: Z})]
        elif model == "TFIM-JW":
            t += [(-1.0, {i: X, j: X})]
    if model == "TFIM":
        t += [(-1.0, {i: X}) for i in range(n)]
    if model == "TFIM-JW":
        t += [(-1.0, {i: Z}) for i in range(n)]
    return sum(c * op_on(o, n) for c, o in t)


def jw(n):
    return [op_on({**{k: Z for k in range(j)}, j: SM}, n) for j in range(n)]


def fermionic_fourier(n, shift):
    """Gaussian unitary for the single-particle Fourier matrix with momenta 2 pi (m+shift)/n."""
    j = np.arange(n)[:, None]; m = np.arange(n)[None, :]
    U = np.exp(2j * np.pi * j * (m + shift) / n) / np.sqrt(n)
    K = -1j * logm(U)
    K = 0.5 * (K + K.conj().T)
    c = jw(n)
    gen = sum(K[a, b] * c[a].conj().T @ c[b] for a in range(n) for b in range(n))
    return expm(1j * gen)


def qft(n):
    N = 2 ** n
    j = np.arange(N)[:, None]; k = np.arange(N)[None, :]
    return np.exp(2j * np.pi * j * k / N) / np.sqrt(N)


def off_weight(M):
    tot = np.linalg.norm(M)
    return float(np.linalg.norm(M - np.diag(np.diag(M))) / tot) if tot > 0 else 0.0


def main():
    rows = []
    for n in (4, 6, 8):
        parity = np.real(np.diag(op_on({k: Z for k in range(n)}, n)))
        even, odd = parity > 0, parity < 0
        F = {"none": np.eye(2 ** n), "QFT": qft(n),
             "FFFT-P": fermionic_fourier(n, 0.0), "FFFT-A": fermionic_fourier(n, 0.5)}
        Pz = op_on({k: Z for k in range(n)}, n)
        for model in ("TightBinding", "XY", "Heisenberg", "TFIM", "TFIM-JW"):
            H = ring_terms(model, n)
            conserves = np.linalg.norm(H @ Pz - Pz @ H) < 1e-9
            for name, U in F.items():
                Hp = U.conj().T @ H @ U
                Hp = 0.5 * (Hp + Hp.conj().T)
                w, v = np.linalg.eigh(Hp)
                gs = np.abs(v[:, 0]) ** 2
                terms, _ = P.pauli_decompose(Hp, tol=1e-9)
                strings = [s for s, _ in terms if set(s) != {"I"}]
                settings = len(P.group_terms(strings, P.qubit_wise_commute)) if n <= 6 else None
                rows.append(dict(model=model, n=n, transform=name, off_all=off_weight(Hp),
                                 off_even=off_weight(Hp[np.ix_(even, even)]) if conserves else None,
                                 off_odd=off_weight(Hp[np.ix_(odd, odd)]) if conserves else None,
                                 gs_basis=float(gs.max()), terms=len(strings), settings=settings))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "..", "results", "stage5_ring_fft.csv"), index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
