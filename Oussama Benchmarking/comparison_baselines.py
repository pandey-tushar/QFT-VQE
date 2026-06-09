"""
comparison_baselines.py
=======================

Standalone version of the "Comparison against published baselines" cell from
qft_vqe_selfcontained_hpc.ipynb.

It scores the QFT-VQE sweep results against published quantum-VQE baselines using
a LIKE-FOR-LIKE metric per row (the same quantity each reference paper reports).

Usage
-----
    import pandas as pd
    df = pd.read_csv("qft_vqe_results.csv")
    ok = df[df["success"] == True].copy()
    cmp_df = compare_against_baselines(ok)
    print(cmp_df)

Notes
-----
- metric "rel_E"     : relative ground-state energy error |E - E0| / |E0|
- metric "persite_E" : per-site absolute energy error     |E - E0| / n_sites
- metric "fidelity"  : paper metric; NOT derivable from an energy-only CSV
- metric "exact"     : qualitative target (exact recovery / system size only)
- src "paper" : qualitative claim stated by the paper
- src "proxy" : a numeric tolerance chosen by us (NOT quoted by the authors)
"""

import numpy as np
import pandas as pd

# model, reference, headline, metric, tol, src
BASELINES = [
    ("TFIM",          "arXiv:2510.02428",                        "exact GS recovered in gapped phase",     "rel_E",     5e-3, "proxy"),
    ("XY",            "arXiv:2410.21143",                        "exact (free-fermion equivalent)",        "exact",     None, "paper"),
    ("HeisenbergXXX", "arXiv:2509.13034 (Slice-wise VQE)",       "improved fidelity, n=8-16",              "fidelity",  1e-2, "proxy"),
    ("XXZ",           "arXiv:2511.16721 (Quasiparticle VQE)",    "quasiparticle velocity vs Bethe ansatz", "rel_E",     5e-3, "proxy"),
    ("TightBinding",  "arXiv:2510.08864 (Udalov 2025)",          "per-site err target",                    "persite_E", 1e-3, "proxy"),
    ("FermiHubbard",  "arXiv:2408.00836 (Alvertis, Quantum'25)", "per-site err, U/t=2",                    "persite_E", 1e-3, "proxy"),
    ("BoseHubbard",   "arXiv:2406.09316",                        "rel. error target",                      "rel_E",     1e-2, "proxy"),
    ("SSH",           "arXiv:2408.15179",                        "16 sites",                               "exact",     None, "paper"),
    ("KitaevChain",   "arXiv:2504.07499",                        "18 sites",                               "exact",     None, "paper"),
]


def _our_metric(sub, metric):
    """Compute, per row, the SAME metric the paper reports."""
    s = sub.copy()
    if metric == "rel_E":
        s["m"] = s["rel_error"]
    elif metric == "persite_E":
        s["m"] = s["abs_error"] / s["n_qubits"]   # n_qubits == n_sites here
    elif metric == "fidelity":
        s["m"] = np.nan                            # not computable from energy-only CSV
    else:                                          # "exact": show rel_E for context
        s["m"] = s["rel_error"]
    return s


def compare_against_baselines(ok: pd.DataFrame) -> pd.DataFrame:
    """Return a like-for-like comparison DataFrame for the successful runs 'ok'."""
    recorded = set(ok["model"].unique())
    rows = []
    for model, ref, headline, metric, tol, src in BASELINES:
        best_val, seed_std, nseeds, fail_rate, status = np.nan, np.nan, 0, np.nan, ""
        if model in recorded:
            sub = ok[ok["model"] == model]
            s = _our_metric(sub, metric)
            if metric == "fidelity":
                status = "metric unavailable (paper uses fidelity; CSV is energy-only)"
            else:
                cfg = (s.groupby(["param", "ansatz", "qft_variant", "composition", "optimizer"])["m"]
                         .agg(["mean", "std", "count"]).reset_index().sort_values("mean"))
                best = cfg.iloc[0]
                best_val = float(best["mean"])
                nseeds = int(best["count"])
                seed_std = 0.0 if pd.isna(best["std"]) else float(best["std"])
                if tol is not None:
                    fail_rate = float((s["m"] > tol).mean())
                    status = "REACHED" if best_val <= tol else "missed"
                else:
                    status = "ran (qualitative target)"
        else:
            status = "not run (configurable extension)"
        rows.append({"model": model, "reference": ref, "metric": metric, "src": src, "tol": tol,
                     "our_value": best_val, "seed_std": seed_std, "n_seeds": nseeds,
                     "fail_rate": fail_rate, "status": status})
    return pd.DataFrame(rows)


def summarize(cmp_df: pd.DataFrame) -> str:
    scored = cmp_df[(cmp_df["tol"].notna()) & (cmp_df["n_seeds"] > 0)]
    reached = int((scored["status"] == "REACHED").sum())
    return (f"Like-for-like quantitative targets REACHED: {reached}/{len(scored)} "
            f"(same metric, seed-averaged best config <= target). "
            f"src='proxy' rows use OUR tolerance, not a number quoted by the authors.")


if __name__ == "__main__":
    df = pd.read_csv("qft_vqe_results.csv")
    ok = df[df["success"] == True].copy()
    cmp_df = compare_against_baselines(ok)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 44)
    print(cmp_df.to_string(index=False))
    print()
    print(summarize(cmp_df))
