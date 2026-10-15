"""Is each Stage-6C stop a local minimum or a saddle? (journal version, Appendix F)

For a selection of the 1,540 tight-tolerance runs, rebuild the exact MPS energy at the stored final angles
(results/stage6c*_x.jsonl), check that it reproduces the stored energy, and compute the full Hessian by central
differences of the exact (autograd) gradient, H[:, j] = (g(x + h e_j) - g(x - h e_j)) / 2h with h = 1e-4,
symmetrised. Reports the lowest and highest eigenvalues and the number of eigenvalues below -TOL.
Selection (fixed before running): both starts on the problems whose answers differ at 64/100 qubits
(Kitaev D=0.5 mu=0.5, Kitaev D=1 mu=0.5, Kitaev D=0.5 mu=1, Kitaev D=1 mu=1, TFIM h=0.5), the same-answer
seeds at 100 qubits whose normal-start error is > 1.1x the same seed's Hadamard error (both starts),
and 20 further runs drawn at random (seed 2026) from the same-answer problems at 64/100 qubits.
Usage: python hessian_check.py --workers 7 -> hessian_check.csv
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HPC = os.path.join(HERE, "..", "..", "HPC_Experiment_2026-10-06")
sys.path.insert(0, os.path.join(HPC, "code"))
OUT = os.path.join(HERE, "hessian_check.csv")
H_STEP, TOL = 1e-4, 1e-6
DIFFER = [("KitaevChain", 0.5, 0.5), ("KitaevChain", 0.5, 1.0), ("KitaevChain", 1.0, 0.5), ("KitaevChain", 1.0, 1.0), ("TFIM", 0.5, None)]


def selection():
    d = pd.read_csv(os.path.join(HPC, "results", "stage6c.csv"))
    d["delta"] = pd.to_numeric(d["delta"], errors="coerce")
    def is_(r, m, p, dl):
        return r.model == m and r.param == p and ((pd.isna(r.delta)) if dl is None else (r.delta == dl))
    keys = []
    for _, r in d.iterrows():
        if any(is_(r, m, p, dl) for m, p, dl in DIFFER):
            keys.append(r.run_key)
    same = d[~d.run_key.isin(keys)]
    for (m, p, dl, n), g in same[same.n_qubits == 100].groupby(["model", "param", d.delta.fillna(-1), "n_qubits"]):
        a = g[g.arm == "plain"].set_index("seed"); h = g[g.arm == "hadamard"].set_index("seed")
        off = a.index[a.rel_error_pct > 1.1 * h.rel_error_pct.reindex(a.index)]
        keys += list(a.loc[off, "run_key"]) + list(h.loc[off, "run_key"])
    rest = same[~same.run_key.isin(keys)]
    keys += list(rest.sample(20, random_state=2026).run_key)
    return d.set_index("run_key").loc[keys].reset_index()


def run_one(args):
    row, x = args
    from mps_vqe import MPSAnsatzEnergy
    t0 = time.time()
    dl = None if pd.isna(row["delta"]) else float(row["delta"])
    sim = MPSAnsatzEnergy(row["model"], int(row["n_qubits"]), float(row["param"]), dl, row["arm"] == "hadamard")
    x = np.asarray(x, float)
    e, g = sim.value_and_grad(x)
    P = x.size; H = np.zeros((P, P))
    for j in range(P):
        ej = np.zeros(P); ej[j] = H_STEP
        H[:, j] = (np.asarray(sim.value_and_grad(x + ej)[1]) - np.asarray(sim.value_and_grad(x - ej)[1])) / (2 * H_STEP)
    H = 0.5 * (H + H.T); w = np.linalg.eigvalsh(H)
    return {"run_key": row["run_key"], "model": row["model"], "param": row["param"], "delta": row["delta"],
            "n_qubits": int(row["n_qubits"]), "arm": row["arm"], "seed": int(row["seed"]),
            "rel_error_pct": row["rel_error_pct"], "energy_stored": row["final_energy"], "energy_recomputed": float(e),
            "grad_norm": float(np.linalg.norm(g)), "n_params": P, "lambda_min": float(w[0]), "lambda_2": float(w[1]),
            "lambda_max": float(w[-1]), "n_negative": int((w < -TOL).sum()), "n_near_zero": int((np.abs(w) <= TOL).sum()),
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); a = ap.parse_args()
    sel = selection()
    X = {}
    with open(os.path.join(HPC, "results", "stage6c_x.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); X[r["run_key"]] = r["x"]
    done = set()
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT).run_key)
    tasks = [(r.to_dict(), X[r.run_key]) for _, r in sel.iterrows() if r.run_key not in done]
    tasks.sort(key=lambda t: -t[0]["n_qubits"])
    print(f"{len(sel)} selected, {len(done)} done, {len(tasks)} to run", flush=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh, Pool(a.workers) as pool:
        w = None
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(r.keys()))
                if new: w.writeheader()
            w.writerow(r); fh.flush()
            print(f"[{i}/{len(tasks)}] {r['run_key']} lmin={r['lambda_min']:.2e} neg={r['n_negative']} dE={r['energy_recomputed']-r['energy_stored']:.1e} {r['seconds']:.0f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
