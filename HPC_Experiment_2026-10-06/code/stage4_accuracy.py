"""Stage 4, Part A: accuracy of MPS compression techniques (no optimisation).

For a circuit with L layers and given angles, compare the state produced by each technique
with the exact state (bond 2^L): relative energy error, infidelity, bond dimension, time.
Techniques: svd (chi = 4, 8, 16, 32), cutoff (eps = 1e-4, 1e-6, 1e-8; cap 256),
fit (chi = 4, 8, 16, 32; SVD result + 2 sweeps of variational fitting per layer).

Angle sets: 'start' (VQE initial angles, scale 0.1), 'random' (scale 1.0, generic and
highly entangled), 'optimised' (final angles of the Stage-4 VQE runs, if present).
Cases: L=6 at n=32 and 100; L=8 at n=32.
Usage: python stage4_accuracy.py --workers 16    -> ../results/stage4_accuracy.csv
"""
import argparse, csv, glob, os, re, sys, time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "stage4_accuracy.csv")
PDIR = os.path.join(HERE, "..", "results", "stage4_params")
PROBLEMS4 = [("TFIM", 0.5, None), ("TFIM", 1.0, None),
             ("KitaevChain", 0.5, 0.5), ("KitaevChain", 1.0, 0.5)]
TECHS = ([("svd", c, None) for c in (4, 8, 16, 32)] +
         [("cutoff", 256, e) for e in (1e-4, 1e-6, 1e-8)] +
         [("fit", c, None) for c in (4, 8, 16, 32)])
FIELDS = ["model", "param", "delta", "n_qubits", "layers", "arm", "angles", "seed", "method",
          "chi", "eps", "energy_rel_err", "infidelity", "max_bond", "mean_bond",
          "discarded_weight", "time_s", "time_exact_s"]


def build_cases():
    cases = []
    for (n, L) in ((32, 6), (100, 6), (32, 8)):
        for (m, p, d) in PROBLEMS4:
            for arm in ("plain", "hadamard"):
                for seed in (0, 1):
                    cases.append((m, p, d, n, L, arm, "start", seed, None))
                    cases.append((m, p, d, n, L, arm, "random", seed, None))
                # optimised angles from Stage 4 VQE runs (exact for L=6, svd32 for L=8)
                meth = "exact_chiNA_epsNA" if L == 6 else "svd_chi32_epsNA"
                dd = "na" if d is None else f"{d:g}"
                pat = f"S4_{m}_p{p:g}_d{dd}_n{n}_L{L}_{arm}_s*_{meth}_it500.npy"
                for f in sorted(glob.glob(os.path.join(PDIR, pat)))[:2]:
                    seed = int(re.search(r"_s(\d+)_", os.path.basename(f)).group(1))
                    cases.append((m, p, d, n, L, arm, "optimised", seed, f))
    return cases


def overlap(a, b):
    import numpy as np
    E = np.ones((1, 1))
    for x, y in zip(a, b):
        E = np.tensordot(np.tensordot(E, x, axes=(0, 0)), y, axes=([0, 1], [0, 1]))
    return float(E[0, 0])


def run_case(case):
    import numpy as np
    from mps_compress import CompressedAnsatz, n_params
    m, p, d, n, L, arm, angles, seed, f = case
    had = arm == "hadamard"
    if angles == "optimised":
        th = np.load(f)
    else:
        th = np.random.default_rng(seed).uniform(-np.pi, np.pi, n_params(n, L)) * (0.1 if angles == "start" else 1.0)
    t = time.time()
    ex = CompressedAnsatz(m, n, p, d, L, had)
    s_ex = [np.asarray(x) for x in ex.state(th)]
    e_ex = float(ex.energy(th))
    t_ex = time.time() - t
    nn = overlap(s_ex, s_ex)
    rows = []
    for (meth, chi, eps) in TECHS:
        t = time.time()
        sim = CompressedAnsatz(m, n, p, d, L, had, method=meth, chi=chi, eps=eps)
        st = [np.asarray(x) for x in sim.state(th)]
        e = float(sim.energy(th))
        dt = time.time() - t
        bonds = [x.shape[2] for x in st[:-1]]
        fid = overlap(st, s_ex) ** 2 / (overlap(st, st) * nn)
        rows.append({"model": m, "param": p, "delta": "" if d is None else d, "n_qubits": n,
                     "layers": L, "arm": arm, "angles": angles, "seed": seed, "method": meth,
                     "chi": chi, "eps": "" if eps is None else eps,
                     "energy_rel_err": abs(e - e_ex) / abs(e_ex), "infidelity": max(0.0, 1 - fid),
                     "max_bond": max(bonds), "mean_bond": float(np.mean(bonds)),
                     # for 'fit' the SVD step's discarded weight does not describe the refined
                     # state; its loss is the infidelity column
                     "discarded_weight": (float("nan") if meth == "fit"
                                          else sim.stats["discarded_weight"]), "time_s": dt,
                     "time_exact_s": t_ex})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    cases = build_cases()
    print(f"{time.strftime('%H:%M:%S')} {len(cases)} cases", flush=True)
    with open(OUT, "w", newline="") as fh, Pool(a.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
        for i, rows in enumerate(pool.imap_unordered(run_case, cases), 1):
            for r in rows:
                w.writerow(r)
            fh.flush()
            r = rows[0]
            print(f"{time.strftime('%H:%M:%S')} [{i}/{len(cases)}] n={r['n_qubits']} L={r['layers']} "
                  f"{r['model']} {r['arm']} {r['angles']}", flush=True)
    print(f"{time.strftime('%H:%M:%S')} ALL DONE", flush=True)


if __name__ == "__main__":
    main()
