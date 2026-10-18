"""Amendment 2 of ../CHEMISTRY_DESIGN.md: molecular Hamiltonians from a converged RHF solution computed with PySCF.

Same coordinates (Bohr) and STO-3G basis as chem_vqe.build(); RHF with DIIS (conv_tol 1e-12), internal stability analysis
followed until stable; active spaces through PySCF CASCI effective integrals; qubit Hamiltonian from the MO integrals with
PennyLane's fermionic_observable + Jordan-Wigner (interleaved spin orbitals, wire 0 = most significant bit); penalty
beta (N - N_e)^2 as before. Writes <outdir>/<mol>_<geom>.npz in the format of chem_vqe.build(), plus E_hf, the largest
Brillouin coupling, the PySCF CASCI/FCI energy and SCF details.

Usage:  python chem_pyscf.py build OUTDIR MOL:GEOM [MOL:GEOM ...]
        python chem_pyscf.py check OUTDIR MOL:GEOM [...]   -> acceptance checks against chem_hamiltonians/ (Amendment 2)
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chem_vqe import BETA, BOHR, HDIR, geometry, pauli_to_sparse   # noqa: E402

STRETCHED = [("H4", 2.5), ("H6", 2.0), ("H6", 2.5), ("H2O", 2.0), ("H2O", 2.5), ("N2", 2.0), ("N2", 2.5)]


def converged_rhf(mol):
    from pyscf import scf
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.max_cycle = 1000; mf.verbose = 0
    mf.kernel()
    n_follow = 0
    for _ in range(20):                                    # follow internal instabilities to a stable RHF solution
        mo_i, _, stable_i, _ = mf.stability(internal=True, external=False, return_status=True)
        if stable_i:
            break
        n_follow += 1
        mf.kernel(mf.make_rdm1(mo_i, mf.mo_occ))
    else:
        raise RuntimeError("RHF still unstable after 20 steps")
    assert mf.converged
    return mf, n_follow


def build_one(mol_name, g, outdir):
    import pennylane as qml
    from pyscf import gto, mcscf, ao2mo
    from scipy.sparse.linalg import eigsh
    t0 = time.time()
    sym, xyz, _, _, ae, ao = geometry(mol_name, g)
    xyz_b = xyz * BOHR
    mol = gto.M(atom=[(s, tuple(c)) for s, c in zip(sym, xyz_b)], unit="Bohr", basis="sto-3g", verbose=0)
    mf, n_follow = converged_rhf(mol)
    occ = mf.mo_occ; e = mf.mo_energy
    aufbau = bool(e[occ > 0].max() < e[occ == 0].min())
    ncas, nelecas = (mol.nao, mol.nelectron) if ae is None else (ao, ae)
    cas = mcscf.CASCI(mf, ncas, nelecas); cas.verbose = 0
    h1, ecore = cas.get_h1eff()
    h2 = ao2mo.restore(1, cas.get_h2eff(), ncas)            # chemist notation (pq|rs)
    E_cas = float(cas.kernel()[0])
    two = np.swapaxes(h2, 1, 3)                             # PennyLane's convention (as in qchem.electron_integrals)
    fo = qml.qchem.fermionic_observable(np.array([ecore]), h1, two)
    H = qml.qchem.qubit_observable(fo)
    n = 2 * ncas
    Hs = pauli_to_sparse(H, n)
    assert abs(Hs.imag).max() < 1e-12
    Hs = Hs.real.tocsr()
    pop = np.array([bin(i).count("1") for i in range(2 ** n)])
    Hp = (Hs + sp.diags(BETA * (pop - nelecas) ** 2.0)).tocsr()
    w, V = eigsh(Hp, k=2, which="SA", tol=1e-12)
    o = np.argsort(w); w, V = w[o], V[:, o]
    N0 = float(np.sum(V[:, 0] ** 2 * pop))
    hf = np.array([1] * nelecas + [0] * (n - nelecas))
    b = int("".join(map(str, hf)), 2)
    E_hf = float(Hp[b, b])
    occ_so = [k for k in range(n) if hf[k]]; vir_so = [k for k in range(n) if not hf[k]]
    brill = max(abs(Hp[b, b ^ (1 << (n - 1 - i)) ^ (1 << (n - 1 - a))]) for i in occ_so for a in vir_so if (i - a) % 2 == 0)
    f = os.path.join(outdir, f"{mol_name}_{g:g}.npz")
    np.savez(f, data=Hp.data, indices=Hp.indices, indptr=Hp.indptr, n=n, ne=nelecas, E0=w[0], E1=w[1], N0=N0, hf=hf,
             E_hf=E_hf, brillouin=brill, E_cas_pyscf=E_cas, E_rhf_pyscf=float(mf.e_tot), stability_steps=n_follow,
             aufbau=aufbau, source="pyscf-2.14.0")
    print(f"{mol_name} {g:g}: n={n} E0={w[0]:.10f} CASCI={E_cas:.10f} E_HF={E_hf:.8f} (PySCF RHF {mf.e_tot:.8f}) "
          f"Brillouin={brill:.1e} stability steps={n_follow} aufbau={aufbau} <N>={N0:.6f} ({time.time() - t0:.0f}s)", flush=True)


def check(outdir, items):
    ok = True
    for mol_name, g in items:
        z = np.load(os.path.join(outdir, f"{mol_name}_{g:g}.npz"))
        old = np.load(os.path.join(HDIR if not os.path.isdir(os.path.join(HDIR, "pennylane_scf_superseded")) or
                                   not os.path.exists(os.path.join(HDIR, "pennylane_scf_superseded", f"{mol_name}_{g:g}.npz"))
                                   else os.path.join(HDIR, "pennylane_scf_superseded"), f"{mol_name}_{g:g}.npz"))
        n = int(old["n"]); Ho = sp.csr_matrix((old["data"], old["indices"], old["indptr"]), shape=(2 ** n, 2 ** n))
        b = int("".join(str(int(x)) for x in old["hf"]), 2); E_hf_old = float(Ho[b, b])
        a = float(z["brillouin"]) <= 1e-6 and bool(z["aufbau"])
        bb = abs(float(z["E0"]) - float(z["E_cas_pyscf"])) <= 1e-8
        c = abs(float(z["E0"]) - float(old["E0"])) <= 1e-6
        line = (f"{mol_name} {g:g}: (a) Brillouin {float(z['brillouin']):.1e} aufbau {bool(z['aufbau'])} -> {a}; "
                f"(b) |E0-CASCI| {abs(float(z['E0']) - float(z['E_cas_pyscf'])):.1e} -> {bb}; "
                f"|E0-E0_old| {abs(float(z['E0']) - float(old['E0'])):.1e}; |E_HF-E_HF_old| {abs(float(z['E_hf']) - E_hf_old):.1e}")
        if mol_name in ("H4", "H6"):
            line += f"; (c) -> {c}"; ok &= c
        print(line); ok &= a and bb
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


if __name__ == "__main__":
    cmd, outdir, *rest = sys.argv[1:]
    items = [(s.split(":")[0], float(s.split(":")[1])) for s in rest] if rest else STRETCHED
    os.makedirs(outdir, exist_ok=True)
    if cmd == "build":
        for m, g in items:
            build_one(m, g, outdir)
    elif cmd == "check":
        check(outdir, items)
