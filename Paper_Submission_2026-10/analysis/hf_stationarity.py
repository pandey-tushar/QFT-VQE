"""Is the Hartree-Fock state a stationary point of the two-ladder ansatz at zero angles? (chemistry test, after the runs)

For every geometry and ladder: the gradient (exact) and the Hessian (central differences, h = 1e-4) of E(theta) at theta = 0 for the compensated HF start
(circuit output = |HF> exactly), the electron number of the circuit output at zero angles for the HF-bitstring start,
how many compensated-HF runs ended at the HF energy (within 0.1 mHa), and whether the reference determinant is a
converged Hartree-Fock solution (Brillouin's theorem: largest |<HF|H|single excitation>|, same spin). Writes chem_hf_stationarity.csv and
../shared/generated/numbers_chem_hf.tex.
"""
import os
import numpy as np
import pandas as pd
from autograd import grad
from chem_vqe import GEOMS, L_LAYERS, load, ladder_perm, make_energy, start_vector

HERE = os.path.dirname(os.path.abspath(__file__))


def tex_sci(v, digits=0):
    """LaTeX scientific notation, e.g. 3e-09 -> \\ensuremath{3\\times10^{-9}}, -1e-03 -> \\ensuremath{-10^{-3}}."""
    m, e = f"{v:.{digits}e}".split("e")
    e = int(e)
    if m.lstrip("-") in ("1", "1." + "0" * digits):
        return f"\\ensuremath{{{'-' if m.startswith('-') else ''}10^{{{e}}}}}"
    return f"\\ensuremath{{{m}\\times10^{{{e}}}}}"


def main():
    runs = pd.read_csv(os.path.join(HERE, "chem_results.csv"))
    rows = []
    for mol, g in GEOMS:
        H, n, ne, E0, hf = load(mol, g)
        b0 = int("".join(str(int(x)) for x in hf), 2)
        occ = [k for k in range(n) if hf[k]]; vir = [k for k in range(n) if not hf[k]]
        brill = max(abs(H[b0, b0 ^ (1 << (n - 1 - i)) ^ (1 << (n - 1 - a))]) for i in occ for a in vir if (i - a) % 2 == 0)
        for lad in ("forward", "reversed"):
            perm = ladder_perm(n, lad == "reversed")
            # HF bitstring start: which basis state does the circuit output at zero angles, and how many electrons?
            b = int("".join(str(int(x)) for x in hf), 2)
            inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)      # (C e_x) = e_{inv[x]}
            out = b
            for _ in range(L_LAYERS):
                out = int(inv[out])
            n_out = bin(out).count("1")
            # compensated HF: gradient and Hessian at zero angles
            energy, state = make_energy(H, n, start_vector("hf_comp", n, hf, perm), perm)
            t0 = np.zeros((L_LAYERS + 1) * n)
            assert abs(state(t0)[b] - 1) < 1e-12                               # output is |HF>
            G = grad(energy); gr = G(t0); h = 1e-4                         # Hessian: central differences of the exact gradient
            hs = np.array([(G(t0 + h * e) - G(t0 - h * e)) / (2 * h) for e in np.eye(t0.size)]); ev = np.linalg.eigvalsh((hs + hs.T) / 2)
            E_hf = energy(t0)
            r = runs[(runs.molecule == mol) & (runs.geom == g) & (runs.start == "hf_comp") & (runs.ladder == lad)]
            at_hf = int((np.abs(r.E_final - E_hf) < 1e-4).sum())
            rows.append(dict(molecule=mol, geom=g, ladder=lad, n=n, ne=ne, brillouin_max=float(brill), hf_bitstring_N_at_zero=n_out,
                             hf_bitstring_E_zero_minus_E0_Ha=float(r.E_zero_angle.iloc[0] - E0) if False else np.nan,
                             E_hf_minus_E0_mHa=1e3 * (E_hf - E0), grad_norm_at_HF=float(np.linalg.norm(gr)),
                             hess_min=float(ev.min()), hess_n_neg=int((ev < -1e-6).sum()), runs_ending_at_HF=at_hf))
            print(rows[-1])
    T = pd.DataFrame(rows).drop(columns=["hf_bitstring_E_zero_minus_E0_Ha"])
    hfb = runs[runs.start == "hf"].groupby(["molecule", "geom", "ladder"]).E_zero_angle.first().reset_index()
    E0s = runs.groupby(["molecule", "geom"]).E0.first().reset_index()
    hfb = hfb.merge(E0s, on=["molecule", "geom"]); hfb["hf_bitstring_E_zero_minus_E0_Ha"] = hfb.E_zero_angle - hfb.E0
    T = T.merge(hfb[["molecule", "geom", "ladder", "hf_bitstring_E_zero_minus_E0_Ha"]], on=["molecule", "geom", "ladder"])
    T.to_csv(os.path.join(HERE, "chem_hf_stationarity.csv"), index=False)
    N = {}
    wrongN = T.hf_bitstring_N_at_zero != T["ne"]
    N["chemHfWrongN"] = int(wrongN.sum()); N["chemHfCells"] = len(T)
    N["chemHfNotHF"] = int(((T.hf_bitstring_E_zero_minus_E0_Ha * 1e3 - T.E_hf_minus_E0_mHa).abs() > 1e-6).sum())   # output is not |HF>
    N["chemHfWrongNFwd"] = int(wrongN[T.ladder == "forward"].sum()); N["chemHfWrongNRev"] = int(wrongN[T.ladder == "reversed"].sum())
    N["chemHfZeroEMin"] = f"{T.hf_bitstring_E_zero_minus_E0_Ha.min():.1f}"; N["chemHfZeroEMax"] = f"{T.hf_bitstring_E_zero_minus_E0_Ha.max():.0f}"
    for lad, k in (("forward", "Fwd"), ("reversed", "Rev")):
        t = T[T.ladder == lad]
        N[f"chemHfGradMax{k}"] = tex_sci(t.grad_norm_at_HF.max()); N[f"chemHfGradMin{k}"] = f"{t.grad_norm_at_HF.min():.2f}"
        N[f"chemHfHessNeg{k}"] = int((t.hess_n_neg > 0).sum()); N[f"chemHfAtHF{k}"] = int(t.runs_ending_at_HF.sum())
    # near-equilibrium geometries (HF error < 0.3 Ha, the split of analyze_chem.py): is |HF> a stationary point at zero angles?
    eq = T[T.E_hf_minus_E0_mHa < 300]
    stat = (eq.grad_norm_at_HF < 1e-8) & (eq.hess_n_neg == 0)
    for lad, k in (("forward", "Fwd"), ("reversed", "Rev")):
        m = eq.ladder == lad
        N[f"chemHfStatEq{k}"] = int((stat & m).sum())                                  # zero gradient, no negative curvature
        N[f"chemHfSaddleEq{k}"] = int((m & (eq.grad_norm_at_HF < 1e-8) & (eq.hess_n_neg > 0)).sum())
        N[f"chemHfSlopeEq{k}"] = int((m & (eq.grad_norm_at_HF >= 1e-8)).sum())
    N["chemHfGradEqRevMax"] = tex_sci(eq[eq.ladder == 'reversed'].grad_norm_at_HF.max())
    N["chemHfEqCells"] = int((eq.ladder == "reversed").sum())
    tr = T[T.ladder == "reversed"]
    bad = tr[tr.brillouin_max > 1e-4]
    N["chemBrillouinEqMax"] = tex_sci(eq.brillouin_max.max()); N["chemScfBad"] = len(bad)
    N["chemScfBadMin"] = f"{bad.brillouin_max.min():.2f}"; N["chemScfBadMax"] = f"{bad.brillouin_max.max():.2f}"
    N["chemScfBadStretch"] = int((bad.E_hf_minus_E0_mHa >= 300).sum())
    # reversed ladder: zero gradient at |HF> wherever the reference is a converged HF solution (first-order argument)
    good = tr[tr.brillouin_max <= 1e-4]
    N["chemRevGradZeroGood"] = int((good.grad_norm_at_HF < 1e-6).sum()); N["chemScfGood"] = len(good)
    N["chemBrillouinAllMax"] = tex_sci(T.brillouin_max.max())
    N["chemHfAtHFRevEq"] = int(eq[eq.ladder == "reversed"].runs_ending_at_HF.sum())
    # does the curvature at |HF> decide whether the runs leave it? (all 36 geometry-ladder cells)
    statc = (T.grad_norm_at_HF < 1e-6) & (T.hess_n_neg == 0)
    N["chemStatCells"] = int(statc.sum()); N["chemStatRuns"] = 10 * int(statc.sum())
    N["chemStatAtHF"] = int(T[statc].runs_ending_at_HF.sum())
    N["chemOtherCells"] = int((~statc).sum()); N["chemOtherRuns"] = 10 * int((~statc).sum())
    N["chemOtherAtHF"] = int(T[~statc].runs_ending_at_HF.sum())
    rv = T[T.ladder == "reversed"]; rs = (rv.grad_norm_at_HF < 1e-6) & (rv.hess_n_neg == 0)
    N["chemRevStayCells"] = int(rs.sum()); N["chemRevStayAll"] = int((rv[rs].runs_ending_at_HF == 10).sum())
    N["chemRevSaddleCells"] = int((~rs).sum()); N["chemRevSaddleAtHF"] = int(rv[~rs].runs_ending_at_HF.sum())
    hs = T[(T.ladder == "forward") & (T.molecule == "H6") & (T.E_hf_minus_E0_mHa < 300)]
    N["chemHsixSaddleNeg"] = tex_sci(hs.hess_min.min())
    with open(os.path.join(HERE, "..", "shared", "generated", "numbers_chem_hf.tex"), "w") as fh:
        for k, v in N.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(T.round(4).to_string(index=False)); print(N)


if __name__ == "__main__":
    main()
