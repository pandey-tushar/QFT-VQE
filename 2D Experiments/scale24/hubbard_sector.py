"""
Particle-number-sector engine for the 2D Fermi-Hubbard HVA (QFT-VQE, "2D Experiments").

Same model, ansatz, reference arms, transform composition and optimizer settings as
code/stateprep.py (arms product / hf / neel / random) and code/phase1.ipynb (arm FFFT-Sandwich),
but the state is stored as a matrix Psi[alpha, beta] over spin-up and spin-down configurations at
fixed (N_up, N_dn) = (nf, nf) instead of a 2^(2 ns) vector. This is exact, not an approximation:
every operator used (hopping, on-site interaction, the FFFT) conserves N_up and N_dn, so the
state never leaves the sector. 2x3 (12 qubits): 20 x 20; 3x4 (24 qubits): 924 x 924.

Conventions (checked against the dense engine by gate_2x3.py, never assumed):
  * a configuration alpha = (a1 < ... < ak) of one species is c+_a1 ... c+_ak |0>;
  * the full state orders all up modes before all down modes (the dense code interleaves
    mode 2i+s; to_sector() maps between the two with the fermionic reordering sign);
  * a single-particle unitary M (c+_j -> sum_i M_ij c+_i) acts on one species as the compound
    matrix lift(M)[alpha, beta] = det(M[alpha, beta]), on the full state as lift Psi lift^T;
  * H = H_hop + U * sum_i (n_i,up - 1/2)(n_i,dn - 1/2), as in the dense code;
  * HVA: prod_l exp(-i phi_l H_int) exp(-i theta_l H_hop) |psi0>, parameters
    p = (theta_1, phi_1, ..., theta_L, phi_L), adjoint gradient (same loop as the dense code).
"""
from __future__ import annotations

import itertools
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from stateprep import dft, tight_binding_2d  # one definition of the lattice and the DFT

# ---- one species: configurations and many-body matrices ----------------------------

def configs(ns, nf):
    conf = list(itertools.combinations(range(ns), nf))
    occ = np.zeros((len(conf), ns))
    for k, c in enumerate(conf):
        occ[k, list(c)] = 1.0
    return conf, {c: k for k, c in enumerate(conf)}, occ


def one_body_matrix(T, conf, index):
    """Matrix of sum_ij T_ij c+_i c_j in one species (sign = (-1)^(occupied modes strictly between i and j))."""
    n = len(conf); h = np.zeros((n, n), dtype=T.dtype)
    ns = T.shape[0]
    for b, c in enumerate(conf):
        occ = set(c)
        for j in c:
            for i in range(ns):
                tij = T[i, j]
                if tij == 0:
                    continue
                if i == j:
                    h[b, b] += tij; continue
                if i in occ:
                    continue
                lo, hi = (i, j) if i < j else (j, i)
                sign = -1.0 if sum(1 for m in c if lo < m < hi) % 2 else 1.0
                new = tuple(sorted((occ - {j}) | {i}))
                h[index[new], b] += sign * tij
    return h


def lift(M, conf):
    """Compound matrix: lift(M)[alpha, beta] = det(M[alpha, beta])."""
    rows = np.array(conf); n = len(conf); out = np.zeros((n, n), dtype=np.result_type(M, complex))
    for a in range(0, n, 64):                                 # row blocks keep memory at ~64 x n x k x k
        sub = M[rows[a:a + 64, None, :, None], rows[None, :, None, :]]
        with np.errstate(divide="ignore", invalid="ignore"):  # singular minors: LU hits an exact 0 pivot
            sign, logabs = np.linalg.slogdet(sub)
        out[a:a + 64] = sign * np.exp(logabs)                 # -> sign 0, exp(-inf) = 0, never NaN (asserted)
    assert np.all(np.isfinite(out))
    return out


def slater(Phi, conf):
    """Amplitudes det(Phi[alpha, :]) of the Slater determinant with orbitals = columns of Phi."""
    rows = np.array(conf)
    with np.errstate(divide="ignore", invalid="ignore"):
        sign, logabs = np.linalg.slogdet(Phi[rows, :])
    out = sign * np.exp(logabs)
    assert np.all(np.isfinite(out))
    return out


# ---- engine --------------------------------------------------------------------------

def build_engine(Lx, Ly, t=1.0, convention="pbc_multi", verbose=True):
    t0 = time.time()
    ns = Lx * Ly; nf = ns // 2
    assert ns % 2 == 0, "half filling with N_up = N_dn needs an even number of sites"
    T = tight_binding_2d(Lx, Ly, t, convention)
    assert np.allclose(T, T.conj().T) and np.allclose(T.imag, 0)
    T = T.real
    conf, index, occ = configs(ns, nf)
    h = one_body_matrix(T, conf, index)                          # real symmetric
    w, W = np.linalg.eigh(h)
    D = (occ - 0.5) @ (occ - 0.5).T                              # sum_i (n_up - 1/2)(n_dn - 1/2)
    U1 = np.kron(dft(Lx), dft(Ly))                               # per-species DFT, as in the dense code
    eps, V = np.linalg.eigh(T)
    ENG = dict(Lx=Lx, Ly=Ly, ns=ns, nf=nf, n=len(conf), conf=conf, index=index, occ=occ, T=T,
               h=h, w=w, W=W, wsum=w[:, None] + w[None, :], D=D, U1=U1, eps=eps, V=V,
               convention=convention)
    if verbose:
        print(f"built {Lx}x{Ly} [{convention}] sector engine in {time.time() - t0:.1f}s "
              f"(per-species dim {len(conf)}, state {len(conf)}x{len(conf)} = {len(conf) ** 2:,} amplitudes, "
              f"single-particle gap at half filling {eps[nf] - eps[nf - 1]:.4f})", flush=True)
    return ENG


# ---- operators on the sector state -------------------------------------------------

def rmm(A, X):
    """real matrix @ complex matrix as two real BLAS matmuls (X.real / X.imag are strided views:
    made contiguous first, otherwise numpy falls back to a non-BLAS loop ~100x slower)."""
    return A @ np.ascontiguousarray(X.real) + 1j * (A @ np.ascontiguousarray(X.imag))


def mmr(X, A):
    return np.ascontiguousarray(X.real) @ A + 1j * (np.ascontiguousarray(X.imag) @ A)


def hop_apply(ENG, X):
    """H_hop X = h X + X h^T (h real symmetric)."""
    return rmm(ENG["h"], X) + mmr(X, ENG["h"].T)


def hop_exp(ENG, X, theta):
    """exp(-i theta H_hop) X via the eigenbasis of h: W [e^{-i theta (w_a + w_b)} * (W^T X W)] W^T."""
    W = ENG["W"]
    Y = mmr(rmm(W.T, X), W)
    Y = Y * np.exp(-1j * theta * ENG["wsum"])
    return mmr(rmm(W, Y), W.T)


def ham_apply(ENG, X, U):
    return hop_apply(ENG, X) + U * (ENG["D"] * X)


def frame_apply(Lm, X):
    """Apply a lifted single-particle unitary to both species: Lm X Lm^T."""
    return Lm @ X @ Lm.T


def energy_and_grad(ENG, psi0, Happ, p, Ld):
    """HVA energy and adjoint gradient; identical loop to stateprep.energy_and_grad / phase1."""
    D = ENG["D"]
    psi = psi0.copy(); states = [psi]
    for l in range(Ld):
        psi = hop_exp(ENG, psi, p[2 * l]); states.append(psi)
        psi = np.exp(-1j * p[2 * l + 1] * D) * psi; states.append(psi)
    Hpsi = Happ(psi)
    E = float(np.real(np.vdot(psi, Hpsi)))
    chi = Hpsi
    g = np.zeros(2 * Ld)
    for gi in range(2 * Ld - 1, -1, -1):
        pk = p[gi]; psik = states[gi + 1]
        if gi % 2 == 0:
            g[gi] = 2 * np.imag(np.vdot(chi, hop_apply(ENG, psik))); chi = hop_exp(ENG, chi, -pk)
        else:
            g[gi] = 2 * np.imag(np.vdot(chi, D * psik)); chi = np.exp(1j * pk * D) * chi
    return E, g


def final_state(ENG, psi0, p, Ld):
    psi = psi0.copy()
    for l in range(Ld):
        psi = hop_exp(ENG, psi, p[2 * l])
        psi = np.exp(-1j * p[2 * l + 1] * ENG["D"]) * psi
    return psi


def ground_energy(ENG, U, tol=1e-12):
    """Lowest eigenvalue of H in the (nf, nf) sector (the sector the HVA cannot leave)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    n = ENG["n"]
    if n * n <= 4000:
        Hd = np.kron(ENG["h"], np.eye(n)) + np.kron(np.eye(n), ENG["h"]) + U * np.diag(ENG["D"].ravel())
        return float(np.linalg.eigvalsh(Hd)[0])
    op = LinearOperator((n * n, n * n), dtype=float,
                        matvec=lambda v: ham_apply(ENG, v.reshape(n, n), U).real.ravel())
    return float(eigsh(op, k=1, which="SA", tol=tol, return_eigenvectors=False)[0])


# ---- reference states and arms ----------------------------------------------------------

def basis_state(ENG, up_sites, dn_sites):
    psi = np.zeros((ENG["n"], ENG["n"]), complex)
    psi[ENG["index"][tuple(sorted(up_sites))], ENG["index"][tuple(sorted(dn_sites))]] = 1.0
    return psi


def fermi_sea(ENG):
    """Slater determinant of the nf lowest orbitals of T in each species (needs a gap)."""
    nf = ENG["nf"]
    gap = ENG["eps"][nf] - ENG["eps"][nf - 1]
    assert gap > 1e-9, f"Fermi sea not unique at half filling (gap {gap:.2e})"
    phi = slater(ENG["V"][:, :nf].astype(complex), ENG["conf"])
    psi = np.outer(phi, phi)
    return psi / np.linalg.norm(psi)


def ffft_lift(ENG):
    """Lift of the FFFT as the dense code applies it: FFFT = exp(sum K_ab c+_a c_b) with
    K = logm(Usp^dag), so c+_j -> sum_i (Usp^dag)_ij c+_i, i.e. lift(U1^dag) per species."""
    return lift(ENG["U1"].conj().T, ENG["conf"])


def reference(ENG, arm, seed=0):
    ns, nf, Ly = ENG["ns"], ENG["nf"], ENG["Ly"]
    if arm == "product":          # clustered: sites 0..nf-1 doubly occupied
        return basis_state(ENG, range(nf), range(nf))
    if arm == "hf":               # FFFT-prepared Fermi sea (state prep only)
        return fermi_sea(ENG)
    if arm == "neel":             # one electron per site, spin (x+y) % 2
        up = [i for i in range(ns) if sum(divmod(i, Ly)) % 2 == 0]
        dn = [i for i in range(ns) if sum(divmod(i, Ly)) % 2 == 1]
        assert len(up) == nf == len(dn), "Neel state not at N_up = N_dn = ns/2 on this lattice"
        return basis_state(ENG, up, dn)
    if arm == "random":           # Haar-random in the (nf, nf) sector
        rng = np.random.default_rng(10_000 + seed)
        n = ENG["n"]
        psi = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        return psi / np.linalg.norm(psi)
    raise ValueError(arm)


def make_arm(ENG, arm, U, seed=0, F=None):
    """Return (psi0, Happ) for an arm. 'sandwich' = phase1 FFFT-Sandwich at the matched Fermi
    sea: state F A F^dag |FS>  ->  psi0 = F^dag FS, Happ = F^dag H F."""
    if arm == "sandwich":
        F = ffft_lift(ENG) if F is None else F
        Fd = F.conj().T
        psi0 = frame_apply(Fd, reference(ENG, "hf"))
        return psi0, (lambda X: frame_apply(Fd, ham_apply(ENG, frame_apply(F, X), U)))
    return reference(ENG, arm, seed), (lambda X: ham_apply(ENG, X, U))


# ---- dense <-> sector map (2x3 reproduction only) ---------------------------------------

def to_sector(ENG, psi_dense):
    """Map a dense interleaved state (mode 2i+s at bit N-1-m) in the (nf, nf) sector to Psi[alpha, beta]."""
    ns = ENG["ns"]; N = 2 * ns; out = np.zeros((ENG["n"], ENG["n"]), complex); leak = 0.0
    for b in np.nonzero(np.abs(psi_dense) > 0)[0]:
        modes = [m for m in range(N) if (b >> (N - 1 - m)) & 1]
        up = tuple(m // 2 for m in modes if m % 2 == 0); dn = tuple(m // 2 for m in modes if m % 2 == 1)
        if len(up) != ENG["nf"] or len(dn) != ENG["nf"]:
            leak += abs(psi_dense[b]) ** 2; continue
        # interleaved ascending order -> (all up, then all down): count (up i, down j) pairs with j < i
        sign = -1.0 if sum(1 for i in up for j in dn if j < i) % 2 else 1.0
        out[ENG["index"][up], ENG["index"][dn]] = sign * psi_dense[b]
    if leak > 1e-20:   # norm^2 outside the sector: round-off only, else the state is not in the sector
        raise ValueError(f"dense state leaves the (nf, nf) sector (weight {leak:.1e})")
    return out
