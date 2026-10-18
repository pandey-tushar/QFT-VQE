"""Chemistry test (design: ../CHEMISTRY_DESIGN.md, fixed before the runs).

RealAmplitudes (L = 2) on molecular qubit Hamiltonians (STO-3G, Jordan-Wigner, PennyLane qchem), three starts
(Hartree-Fock, |0...0>, |+...+>) x two ladders (forward = CNOT(1,2) first, reversed = Qiskit's default), 10 seeds,
L-BFGS-B to the stationary stop (ftol 1e-15, gtol 1e-10, <= 5000 iterations), error after 150 iterations recorded.
Exact state-vector simulation: real amplitudes, RY layers as tensor contractions, the ladder as a permutation of basis
states, energy and gradient through autograd with a custom vector-Jacobian product for the sparse Hamiltonian.
Hamiltonian convention: PennyLane sparse_matrix with wire 0 as the most significant bit; a particle-number penalty
beta (N - N_e)^2 with beta = 1 Ha is added (the circuit does not conserve N).

Amendment 2 (2026-10-18): the Hamiltonians of the 7 stretched geometries in chem_hamiltonians/ come from chem_pyscf.py
(converged PySCF RHF); the superseded PennyLane-SCF ones are in chem_hamiltonians/pennylane_scf_superseded/.

Usage:  python chem_vqe.py build              -> chem_hamiltonians/*.npz (+ exact energies)
        python chem_vqe.py validate           -> compares with PennyLane lightning.qubit
        python chem_vqe.py run --workers 7    -> chem_results.csv
"""
import argparse, csv, glob, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
HDIR = os.path.join(HERE, "chem_hamiltonians")
OUT = os.path.join(HERE, "chem_results.csv")
BOHR = 1 / 0.529177210903
BETA, L_LAYERS, SEEDS, MAXIT = 1.0, 2, list(range(10)), 5000
GEOMS = ([("H4", R) for R in (0.75, 1.0, 1.5, 2.0, 2.5)] + [("H6", R) for R in (0.75, 1.0, 1.5, 2.0, 2.5)]
         + [("H2O", f) for f in (1.0, 1.5, 2.0, 2.5)] + [("N2", R) for R in (1.1, 1.5, 2.0, 2.5)])
STARTS, LADDERS = ("hf", "hf_comp", "zero", "plus"), ("forward", "reversed")
FIELDS = ["run_key", "molecule", "geom", "n_qubits", "n_electrons", "start", "ladder", "seed", "E0", "E_zero_angle", "E_init", "E_final",
          "err_mHa", "err150_mHa", "n_iter", "n_fev", "hit_cap", "grad_norm", "N_final", "opt_message", "wall_time_s"]


def geometry(mol, g):
    if mol in ("H4", "H6"):
        k = int(mol[1]); return ["H"] * k, np.array([[0, 0, i * g] for i in range(k)], float), k, k, None, None
    if mol == "H2O":
        r, th = 0.96 * g, np.deg2rad(104.5)
        return ["O", "H", "H"], np.array([[0, 0, 0], [r, 0, 0], [r * np.cos(th), r * np.sin(th), 0]]), None, None, 4, 4
    if mol == "N2":
        return ["N", "N"], np.array([[0, 0, 0], [0, 0, g]], float), None, None, 6, 6
    raise ValueError(mol)


def pauli_to_sparse(H, n):
    """Sparse matrix of a PennyLane operator with a Pauli representation (wire 0 = most significant bit)."""
    idx = np.arange(2 ** n); rows, cols, vals = [], [], []
    for word, coeff in H.pauli_rep.items():
        flip = 0; phase = np.ones(2 ** n, complex)
        for w, P in word.items():
            b = (idx >> (n - 1 - w)) & 1
            if P in ("X", "Y"):
                flip |= 1 << (n - 1 - w)
            if P == "Z":
                phase *= (-1.0) ** b
            elif P == "Y":
                phase *= 1j * (-1.0) ** b                        # Y|0> = i|1>, Y|1> = -i|0>
        rows.append(idx ^ flip); cols.append(idx); vals.append(coeff * phase)
    M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 ** n, 2 ** n)).tocsr()
    M.sum_duplicates()
    return M


def build():
    import pennylane as qml
    from scipy.sparse.linalg import eigsh
    os.makedirs(HDIR, exist_ok=True)
    for mol, g in GEOMS:
        f = os.path.join(HDIR, f"{mol}_{g:g}.npz")
        if os.path.exists(f):
            continue
        t0 = time.time()
        sym, xyz, _, _, ae, ao = geometry(mol, g)
        kw = {} if ae is None else dict(active_electrons=ae, active_orbitals=ao)
        H, n = qml.qchem.molecular_hamiltonian(sym, (xyz * BOHR).ravel(), **kw)
        Hs = pauli_to_sparse(H, n)
        assert abs(Hs.imag).max() < 1e-12
        Hs = Hs.real
        ne = ae if ae is not None else len(sym)
        pop = np.array([bin(i).count("1") for i in range(2 ** n)])
        Hp = (Hs + sp.diags(BETA * (pop - ne) ** 2.0)).tocsr()
        w, V = eigsh(Hp, k=2, which="SA", tol=1e-12)
        o = np.argsort(w); w, V = w[o], V[:, o]
        v0 = V[:, 0]; N0 = float(np.sum(v0 ** 2 * pop))
        hf = np.array(qml.qchem.hf_state(ne, n))
        np.savez(f, data=Hp.data, indices=Hp.indices, indptr=Hp.indptr, n=n, ne=ne, E0=w[0], E1=w[1], N0=N0, hf=hf)
        print(f"{mol} {g:g}: n={n} ne={ne} E0={w[0]:.8f} gap={w[1]-w[0]:.4f} <N>={N0:.6f} ({time.time()-t0:.0f}s)", flush=True)


def load(mol, g):
    z = np.load(os.path.join(HDIR, f"{mol}_{g:g}.npz"))
    n = int(z["n"]); H = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(2 ** n, 2 ** n))
    return H, n, int(z["ne"]), float(z["E0"]), z["hf"]


def ladder_perm(n, reversed_):
    """Index array p with (C psi)[i] = psi[p[i]] for the CNOT ladder (wire 0 = most significant bit)."""
    pairs = [(k, k + 1) for k in range(n - 1)]
    if reversed_:
        pairs = pairs[::-1]
    idx = np.arange(2 ** n); img = idx.copy()
    for c, t in pairs:                                        # apply the gates in order to every basis state
        cb, tb = 1 << (n - 1 - c), 1 << (n - 1 - t)
        img = np.where(img & cb, img ^ tb, img)
    p = np.empty_like(idx); p[img] = idx
    return p


def make_energy(H, n, start_vec, perm):
    import autograd.numpy as anp
    from autograd.extend import primitive, defvjp

    @primitive
    def quad(psi):
        return float(psi @ (H @ psi))
    defvjp(quad, lambda ans, psi: lambda g: 2.0 * g * (H @ psi))

    def ry(t):
        c, s = anp.cos(t / 2), anp.sin(t / 2)
        return anp.array([[c, -s], [s, c]])

    def state(theta):
        psi = anp.reshape(start_vec, (2,) * n)
        for layer in range(L_LAYERS + 1):
            for k in range(n):
                psi = anp.moveaxis(anp.tensordot(ry(theta[layer * n + k]), psi, axes=([1], [k])), 0, k)
            if layer < L_LAYERS:
                psi = anp.reshape(anp.reshape(psi, -1)[perm], (2,) * n)
        return anp.reshape(psi, -1)

    def energy(theta):
        return quad(state(theta))
    return energy, state


def start_vector(kind, n, hf, perm=None):
    """perm: ladder permutation, needed for hf_comp (the basis state that L ladders map onto |HF>)."""
    v = np.zeros(2 ** n)
    if kind == "hf_comp":
        b = int("".join(str(int(x)) for x in hf), 2)
        for _ in range(L_LAYERS):                       # C^{-1} e_x = e_{perm[x]}
            b = int(perm[b])
        v[b] = 1.0
        return v
    if kind == "zero":
        v[0] = 1.0
    elif kind == "plus":
        v[:] = 2 ** (-n / 2)
    else:
        v[int("".join(str(int(b)) for b in hf), 2)] = 1.0
    return v


def run_one(task):
    mol, geo, start, ladder, seed = task
    key = f"CHEM|{mol}|{geo:g}|{start}|{ladder}|s{seed}"
    from autograd import value_and_grad
    from scipy.optimize import minimize
    t0 = time.time()
    H, n, ne, E0, hf = load(mol, geo)
    perm = ladder_perm(n, ladder == "reversed")
    energy, state = make_energy(H, n, start_vector(start, n, hf, perm), perm)
    vg = value_and_grad(energy)
    def fg(x):
        e, gr = vg(np.asarray(x, float))
        return float(e), np.asarray(gr, float)
    x0 = np.random.default_rng(seed).uniform(-np.pi, np.pi, size=(L_LAYERS + 1) * n) * 0.1
    it = {"k": 0, "e150": None}
    def cb(xk):
        it["k"] += 1
        if it["k"] == 150:
            it["e150"] = energy(xk)
    res = minimize(fg, x0, method="L-BFGS-B", jac=True, callback=cb,
                   options={"maxiter": MAXIT, "maxfun": 3 * MAXIT, "ftol": 1e-15, "gtol": 1e-10})
    Ef = float(res.fun); e150 = it["e150"] if it["e150"] is not None else Ef
    psi = np.asarray(state(res.x)); pop = np.array([bin(i).count("1") for i in range(2 ** n)])
    gfin = fg(res.x)[1]
    return {"run_key": key, "molecule": mol, "geom": geo, "n_qubits": n, "n_electrons": ne, "start": start,
            "ladder": ladder, "seed": seed, "E0": E0, "E_zero_angle": energy(np.zeros_like(x0)), "E_init": energy(x0), "E_final": Ef, "err_mHa": 1e3 * (Ef - E0),
            "err150_mHa": 1e3 * (e150 - E0), "n_iter": int(res.nit), "n_fev": int(res.nfev), "hit_cap": int(res.nit) >= MAXIT,
            "grad_norm": float(np.linalg.norm(gfin)), "N_final": float(np.sum(psi ** 2 * pop)),
            "opt_message": str(res.message).replace("\n", " "), "wall_time_s": time.time() - t0}


def validate():
    import pennylane as qml
    from autograd import value_and_grad
    for mol, g in (("H4", 1.5), ("H2O", 1.5)):
        H, n, ne, E0, hf = load(mol, g)
        sym, xyz, _, _, ae, ao = geometry(mol, g)
        kw = {} if ae is None else dict(active_electrons=ae, active_orbitals=ao)
        Hq, _ = qml.qchem.molecular_hamiltonian(sym, (xyz * BOHR).ravel(), **kw)
        Nop = sum((qml.Identity(k) - qml.PauliZ(k)) / 2 for k in range(n))
        dev = qml.device("lightning.qubit", wires=n)
        rng = np.random.default_rng(1); th = rng.uniform(-1, 1, 3 * n)
        for start in STARTS:
            for ladder in LADDERS:
                pairs = [(k, k + 1) for k in range(n - 1)]
                if ladder == "reversed":
                    pairs = pairs[::-1]
                @qml.qnode(dev, diff_method="adjoint")
                def circ(t, obs):
                    if start == "hf":
                        qml.BasisState(np.array(hf), wires=range(n))
                    elif start == "plus":
                        for k in range(n):
                            qml.Hadamard(k)
                    for layer in range(L_LAYERS + 1):
                        for k in range(n):
                            qml.RY(t[layer * n + k], wires=k)
                        if layer < L_LAYERS:
                            for c, tt in pairs:
                                qml.CNOT(wires=[c, tt])
                    return qml.expval(obs)
                from pennylane import numpy as pnp
                tp = pnp.array(th, requires_grad=True)
                e_h = circ(tp, Hq); e_n = circ(tp, Nop); e_n2 = circ(tp, Nop @ Nop)
                E_pl = float(e_h) + BETA * float(e_n2 - 2 * ne * e_n + ne ** 2)
                energy, _ = make_energy(H, n, start_vector(start, n, hf), ladder_perm(n, ladder == "reversed"))
                E_me, G_me = value_and_grad(energy)(th)
                G_pl = np.asarray(qml.grad(lambda t: circ(t, Hq) + BETA * (circ(t, Nop @ Nop) - 2 * ne * circ(t, Nop)))(tp))
                print(f"{mol} {start:5s} {ladder:8s} dE={abs(E_pl - E_me):.1e} dG={np.abs(G_pl - G_me).max():.1e}", flush=True)


def tasks():
    return [(m, g, s, l, seed) for (m, g) in GEOMS for s in STARTS for l in LADDERS for seed in SEEDS]


def run(workers):
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {r["run_key"] for r in csv.DictReader(fh)}
    todo = [t for t in tasks() if f"CHEM|{t[0]}|{t[1]:g}|{t[2]}|{t[3]}|s{t[4]}" not in done]
    todo.sort(key=lambda t: -int(t[0] in ("H6", "N2")))
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(run_one, todo), 1):
            w.writerow(r); fh.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {r['run_key']} err={r['err_mHa']:.3f} mHa nit={r['n_iter']}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    {"build": build, "validate": validate, "run": lambda: run(a.workers)}[a.cmd]()
