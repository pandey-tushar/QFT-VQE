# 2 - Configuration (tune these for your HPC budget)
QUICK = False                      # <-- set False for the full 10-20 qubit HPC sweep

LIGHTNING_THRESHOLD = 12          # use lightning.qubit for n >= this
RESULTS_CSV = "qft_vqe_results.csv"
RANDOM_SEED_BASE = 0

if QUICK:
    QUBIT_COUNTS   = [4]
    SEEDS          = [0]
    MAX_ITER       = 60
    COMPOSITIONS   = ["none", "before", "sandwich"]
    ANSATZE_USED   = ["RealAmplitudes", "HEA", "HVA"]
    OPTIMIZERS_USED= ["COBYLA"]
    QFT_USED       = ["standard"]
    MODEL_PARAMS   = [("TFIM",0.5),("TFIM",1.0),("TFIM",2.0),
                      ("XXZ",1.0),("HeisenbergXXX",1.0),("TightBinding",1.0),
                     ("KitaevChain",0.5),("KitaevChain",1.0)]
else:
    QUBIT_COUNTS   = [10, 12, 14, 16, 18, 20]
    SEEDS          = [0, 1, 2]
    MAX_ITER       = 300
    COMPOSITIONS   = ["none", "before", "after", "sandwich"]
    ANSATZE_USED   = ["RealAmplitudes", "EfficientSU2_linear", "HEA", "HVA"]
    OPTIMIZERS_USED= ["COBYLA", "SPSA"]            # gradient-free at large n
    QFT_USED       = ["standard", "approximate"]
    MODEL_PARAMS   = [("TFIM",0.5),("TFIM",1.0),("TFIM",1.5),("TFIM",2.0),("TFIM",3.0),
                      ("XXZ",0.5),("XXZ",1.0),("XXZ",2.0),
                      ("HeisenbergXXX",1.0),("XY",1.0),("TightBinding",1.0),
                     ("KitaevChain",0.5),("KitaevChain",1.0),("KitaevChain",2.0)]

print("QUICK =", QUICK)
print("qubit counts :", QUBIT_COUNTS)
print("seeds        :", SEEDS)
print("compositions :", COMPOSITIONS)
print("ansatze      :", ANSATZE_USED)
print("optimizers   :", OPTIMIZERS_USED)
print("model/params :", MODEL_PARAMS)



# 3 - Imports
import warnings, time, os, json, csv, itertools
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import numpy as pnp
import scipy.sparse.linalg as sla
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

# registries
HAMILTONIANS: Dict[str, Callable] = {}
ANSATZE:      Dict[str, Dict]     = {}
QFT_VARIANTS: Dict[str, Dict]     = {}
OPTIMIZERS:   Dict[str, Dict]     = {}

def register_hamiltonian(name):
    def deco(fn): HAMILTONIANS[name] = fn; return fn
    return deco

print("pennylane", qml.__version__)



# 4 - Hamiltonians (with exact diagonalization)
def _pairs(n, periodic=False):
    p = [(i, i+1) for i in range(n-1)]
    if periodic and n > 2: p.append((n-1, 0))
    return p

@register_hamiltonian("TFIM")
def h_tfim(n, param=1.0, J=1.0):
    h = param; coeffs, ops = [], []
    for i, j in _pairs(n): coeffs.append(-J); ops.append(qml.PauliZ(i) @ qml.PauliZ(j))
    for i in range(n):     coeffs.append(-h); ops.append(qml.PauliX(i))
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": h}

@register_hamiltonian("XXZ")
def h_xxz(n, param=1.0):
    Jz = param; coeffs, ops = [], []
    for i, j in _pairs(n):
        coeffs += [1.0, 1.0, Jz]
        ops += [qml.PauliX(i)@qml.PauliX(j), qml.PauliY(i)@qml.PauliY(j), qml.PauliZ(i)@qml.PauliZ(j)]
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": Jz}

@register_hamiltonian("HeisenbergXXX")
def h_heis(n, param=1.0):
    J = param; coeffs, ops = [], []
    for i, j in _pairs(n):
        coeffs += [J, J, J]
        ops += [qml.PauliX(i)@qml.PauliX(j), qml.PauliY(i)@qml.PauliY(j), qml.PauliZ(i)@qml.PauliZ(j)]
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": J}

@register_hamiltonian("XY")
def h_xy(n, param=1.0):
    J = param; coeffs, ops = [], []
    for i, j in _pairs(n):
        coeffs += [J, J]; ops += [qml.PauliX(i)@qml.PauliX(j), qml.PauliY(i)@qml.PauliY(j)]
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": J}

@register_hamiltonian("TightBinding")
def h_tb(n, param=1.0):
    t = param; coeffs, ops = [], []
    for i, j in _pairs(n):
        coeffs += [-0.5*t, -0.5*t]; ops += [qml.PauliX(i)@qml.PauliX(j), qml.PauliY(i)@qml.PauliY(j)]
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": t}

@register_hamiltonian("KitaevChain")
def h_kitaev(n, param=1.0, t=1.0, delta=1.0):
    # 1D Kitaev p-wave chain after Jordan-Wigner.
    # param = mu (chemical potential), swept. t = hopping, delta = pairing.
    mu = param; coeffs, ops = [], []
    for i, j in _pairs(n):
        coeffs += [-0.5*(t+delta), -0.5*(t-delta)]
        ops    += [qml.PauliX(i)@qml.PauliX(j), qml.PauliY(i)@qml.PauliY(j)]
    for i in range(n):
        coeffs.append(-mu); ops.append(qml.PauliZ(i))
    return qml.Hamiltonian(coeffs, ops), {"n_sites": n, "param": mu}

def build_hamiltonian(model, n, param):
    return HAMILTONIANS[model](n, param=param)

def exact_ground_energy(H, n):
    mat = H.sparse_matrix(wire_order=list(range(n)))
    if 2**n <= 1024:
        from numpy.linalg import eigvalsh
        return float(eigvalsh(mat.toarray())[0])
    return float(sla.eigsh(mat, k=1, which="SA", return_eigenvectors=False)[0])

# sanity
for m,p,n in [("TFIM",1.0,4),("TightBinding",1.0,4),("HeisenbergXXX",1.0,4)]:
    H,_ = build_hamiltonian(m,n,p); print(f"{m:14s} E0={exact_ground_energy(H,n):.6f}")



# 5 - Ansätze (RealAmplitudes, EfficientSU2, HEA, HVA)
_NAME = {"PauliX":"X","PauliY":"Y","PauliZ":"Z","Identity":"I"}
def _decompose(op):
    if   hasattr(op, "operands"): subs = list(op.operands)
    elif hasattr(op, "obs"):      subs = list(op.obs)
    else:                         subs = [op]
    letters, wires = "", []
    for o in subs:
        nm = _NAME.get(o.name)
        if nm in (None, "I"): continue
        letters += nm; wires.append(int(o.wires[0]))
    return letters, wires

def hva_groups(H):
    coeffs, ops = H.terms(); groups = {}
    for c, o in zip(coeffs, ops):
        letters, wires = _decompose(o)
        if not letters: continue
        groups.setdefault("".join(sorted(letters)), []).append((letters, wires, float(c)))
    return [(k, groups[k]) for k in sorted(groups.keys())]

def _entangle(wires, pattern):
    n = len(wires)
    rng = range(n-1) if pattern == "linear" else range(n)
    for i in rng: qml.CNOT(wires=[wires[i % n], wires[(i+1) % n]])

def real_amplitudes(params, wires, n_layers=2, entanglement="linear"):
    idx = 0
    for _ in range(n_layers):
        for w in wires: qml.RY(params[idx], wires=w); idx += 1
        _entangle(wires, entanglement)
    for w in wires: qml.RY(params[idx], wires=w); idx += 1
def real_amplitudes_np(n, n_layers=2, **k): return n*(n_layers+1)

def efficient_su2(params, wires, n_layers=2, entanglement="linear"):
    idx = 0
    for _ in range(n_layers):
        for w in wires: qml.RY(params[idx], wires=w); idx += 1
        for w in wires: qml.RZ(params[idx], wires=w); idx += 1
        _entangle(wires, entanglement)
    for w in wires: qml.RY(params[idx], wires=w); idx += 1
    for w in wires: qml.RZ(params[idx], wires=w); idx += 1
def efficient_su2_np(n, n_layers=2, **k): return 2*n*(n_layers+1)

def hea(params, wires, n_layers=2, entanglement="linear"):
    idx = 0
    for _ in range(n_layers):
        for w in wires: qml.RY(params[idx], wires=w); idx += 1
        for w in wires: qml.RZ(params[idx], wires=w); idx += 1
        _entangle(wires, entanglement)
def hea_np(n, n_layers=2, **k): return 2*n*n_layers

def hva(params, wires, n_layers=2, groups=None, **k):
    for w in wires: qml.Hadamard(wires=w)
    idx = 0
    for _ in range(n_layers):
        for gkey, terms in groups:
            theta = params[idx]; idx += 1
            for letters, ws, coeff in terms:
                qml.PauliRot(2.0*theta*coeff, letters, wires=ws)
def hva_np(n, n_layers=2, groups=None, **k): return n_layers*len(groups)

def _su2(ent):
    return lambda p,w,**k: efficient_su2(p,w,entanglement=ent,
                                         **{kk:v for kk,v in k.items() if kk!="entanglement"})
ANSATZE.update({
    "RealAmplitudes":        {"apply": real_amplitudes, "n_params": real_amplitudes_np, "needs_groups": False},
    "EfficientSU2_linear":   {"apply": _su2("linear"),  "n_params": efficient_su2_np,   "needs_groups": False},
    "EfficientSU2_circular": {"apply": _su2("circular"),"n_params": efficient_su2_np,   "needs_groups": False},
    "HEA":                   {"apply": hea,             "n_params": hea_np,             "needs_groups": False},
    "HVA":                   {"apply": hva,             "n_params": hva_np,             "needs_groups": True},
})
print("ansatze:", list(ANSATZE))



### 6 - QFT variants & compositions
def _qft_core(wires, approx_k=None, alpha=1.0):
    n = len(wires)
    for j in range(n):
        qml.Hadamard(wires=wires[j])
        for k in range(j+1, n):
            d = k - j
            if approx_k is not None and d > approx_k: continue
            qml.ControlledPhaseShift(alpha*np.pi/(2**d), wires=[wires[k], wires[j]])
    for i in range(n//2):
        qml.SWAP(wires=[wires[i], wires[n-1-i]])

QFT_VARIANTS.update({"standard":    {"approx_k": None},
                     "approximate": {"approx_k": 2},
                     "fractional":  {"approx_k": None, "alpha": 0.5}})

def apply_full(composition, qft_variant, qft_kwargs, ansatz_apply, params, wires):
    kk = dict(QFT_VARIANTS.get(qft_variant, {"approx_k": None})); kk.update(qft_kwargs or {})
    if composition in ("before", "sandwich"): _qft_core(wires, **kk)
    ansatz_apply(params, wires)
    if composition == "after":    _qft_core(wires, **kk)
    if composition == "sandwich": qml.adjoint(_qft_core)(wires, **kk)
print("qft variants:", list(QFT_VARIANTS))



# 7 - Optimizers (uniform interface)
def get_device(n, prefer_lightning=True):
    if prefer_lightning and n >= LIGHTNING_THRESHOLD:
        try: return qml.device("lightning.qubit", wires=n)
        except Exception: pass
    return qml.device("default.qubit", wires=n)

def _adam(qnode, x0, n_iter, seed, lr=0.1):
    x = pnp.array(x0, requires_grad=True); opt = qml.AdamOptimizer(stepsize=lr)
    best = (np.array(x), float(qnode(x))); steps = 0
    for _ in range(n_iter):
        x, f = opt.step_and_cost(qnode, x); steps += 1
        if float(f) < best[1]: best = (np.array(x), float(f))
    return best[0], best[1], steps

def _gd(qnode, x0, n_iter, seed, lr=0.1):
    x = pnp.array(x0, requires_grad=True); opt = qml.GradientDescentOptimizer(stepsize=lr)
    best = (np.array(x), float(qnode(x))); steps = 0
    for _ in range(n_iter):
        x, f = opt.step_and_cost(qnode, x); steps += 1
        if float(f) < best[1]: best = (np.array(x), float(f))
    return best[0], best[1], steps

def _qng(qnode, x0, n_iter, seed, lr=0.05):
    try:
        x = pnp.array(x0, requires_grad=True); opt = qml.QNGOptimizer(stepsize=lr)
        best = (np.array(x), float(qnode(x))); steps = 0
        for _ in range(n_iter):
            x, f = opt.step_and_cost(qnode, x); steps += 1
            if float(f) < best[1]: best = (np.array(x), float(f))
        return best[0], best[1], steps
    except Exception:
        return _gd(qnode, x0, n_iter, seed)

def _spsa(qnode, x0, n_iter, seed, a=0.15, c=0.1):
    rng = np.random.default_rng(seed); x = np.array(x0, dtype=float); n = len(x)
    f = lambda v: float(qnode(pnp.array(v, requires_grad=False)))
    best = (x.copy(), f(x)); steps = 0
    for k in range(1, n_iter+1):
        ak = a/(k**0.602); ck = c/(k**0.101); delta = rng.choice([-1,1], size=n)
        ghat = (f(x+ck*delta) - f(x-ck*delta))/(2*ck) * delta
        x = x - ak*ghat; steps += 1; fx = f(x)
        if fx < best[1]: best = (x.copy(), fx)
    return best[0], best[1], steps

def _scipy(method):
    def run(qnode, x0, n_iter, seed):
        f = lambda v: float(qnode(pnp.array(v, requires_grad=False)))
        jac = None
        if method == "L-BFGS-B":
            g = qml.grad(qnode)
            jac = lambda v: np.array(g(pnp.array(v, requires_grad=True)), dtype=float)
        res = minimize(f, np.array(x0, dtype=float), method=method, jac=jac,
                       options={"maxiter": n_iter})
        return np.array(res.x), float(res.fun), int(res.get("nit", n_iter))
    return run

OPTIMIZERS.update({
    "Adam": {"run": _adam, "grad": True}, "GD": {"run": _gd, "grad": True},
    "QNG": {"run": _qng, "grad": True}, "SPSA": {"run": _spsa, "grad": False},
    "COBYLA": {"run": _scipy("COBYLA"), "grad": False},
    "Powell": {"run": _scipy("Powell"), "grad": False},
    "Nelder-Mead": {"run": _scipy("Nelder-Mead"), "grad": False},
    "L-BFGS-B": {"run": _scipy("L-BFGS-B"), "grad": True},
})

def circuit_resources(qnode, params):
    try:
        res = qml.specs(qnode)(pnp.array(params, requires_grad=False))["resources"]
        gs = getattr(res, "gate_sizes", {}) or {}
        return int(getattr(res,"depth",-1)), int(gs.get(2,0)), int(getattr(res,"num_gates",-1))
    except Exception:
        return -1, -1, -1
print("optimizers:", list(OPTIMIZERS))



# 8 - ExperimentSpec, runner & resumable manager
def set_seed(seed):
    np.random.seed(seed)
    try: pnp.random.seed(seed)
    except Exception: pass

@dataclass
class ExperimentSpec:
    model: str
    n_qubits: int
    param: float = 1.0
    ansatz: str = "RealAmplitudes"
    ansatz_kwargs: Dict[str, Any] = field(default_factory=lambda: {"n_layers": 2})
    qft_variant: str = "standard"
    qft_kwargs: Dict[str, Any] = field(default_factory=dict)
    composition: str = "none"
    optimizer: str = "Adam"
    n_iterations: int = 100
    seed: int = 0
    prefer_lightning: bool = True
    @property
    def run_key(self):
        ak = "-".join(f"{k}{v}" for k,v in sorted(self.ansatz_kwargs.items()))
        qk = "-".join(f"{k}{v}" for k,v in sorted(self.qft_kwargs.items()))
        return (f"{self.model}|p{self.param}|n{self.n_qubits}|{self.ansatz}|{ak}"
                f"|{self.qft_variant}|{qk}|{self.composition}|{self.optimizer}|s{self.seed}")

def _ansatz_callable(spec, H, n):
    a = ANSATZE[spec.ansatz]; kw = dict(spec.ansatz_kwargs)
    if a["needs_groups"]: kw["groups"] = hva_groups(H)
    nparams = a["n_params"](n, **kw)
    return (lambda p, w: a["apply"](p, w, **kw)), nparams

def make_cost(spec, H, n):
    dev = get_device(n, spec.prefer_lightning)
    ansatz_apply, nparams = _ansatz_callable(spec, H, n)
    grad_needed = OPTIMIZERS[spec.optimizer]["grad"]
    is_light = "lightning" in str(getattr(dev, "name", "")).lower()
    diff = "adjoint" if (grad_needed and is_light) else "best"
    @qml.qnode(dev, diff_method=diff)
    def cost(params):
        apply_full(spec.composition, spec.qft_variant, spec.qft_kwargs,
                   ansatz_apply, params, list(range(n)))
        return qml.expval(H)
    return cost, nparams

RESULT_FIELDS = ["run_key","model","param","n_qubits","ansatz","ansatz_kwargs","qft_variant",
                 "qft_kwargs","composition","optimizer","seed","final_energy","exact_energy",
                 "abs_error","rel_error","n_params","depth","two_qubit_count","n_gates",
                 "n_steps","wall_time_s","success","error_msg"]

def run_experiment(spec: ExperimentSpec):
    t0 = time.time(); set_seed(spec.seed)
    row = {f: None for f in RESULT_FIELDS}
    row.update({"run_key": spec.run_key, "model": spec.model, "param": spec.param,
                "n_qubits": spec.n_qubits, "ansatz": spec.ansatz,
                "ansatz_kwargs": json.dumps(spec.ansatz_kwargs), "qft_variant": spec.qft_variant,
                "qft_kwargs": json.dumps(spec.qft_kwargs), "composition": spec.composition,
                "optimizer": spec.optimizer, "seed": spec.seed})
    try:
        H, meta = build_hamiltonian(spec.model, spec.n_qubits, spec.param)
        exactE = exact_ground_energy(H, spec.n_qubits)
        cost, nparams = make_cost(spec, H, spec.n_qubits)
        x0 = np.random.default_rng(spec.seed).uniform(-np.pi, np.pi, size=nparams) * 0.1
        xb, fb, steps = OPTIMIZERS[spec.optimizer]["run"](cost, x0, spec.n_iterations, spec.seed)
        depth, twoq, ng = circuit_resources(cost, xb)
        ab = abs(fb-exactE); rel = ab/max(abs(exactE),1e-12)
        row.update({"final_energy": fb, "exact_energy": exactE, "abs_error": ab, "rel_error": rel,
                    "n_params": int(nparams), "depth": depth, "two_qubit_count": twoq,
                    "n_gates": ng, "n_steps": int(steps), "wall_time_s": time.time()-t0,
                    "success": True, "error_msg": ""})
    except Exception as e:
        row.update({"success": False, "error_msg": f"{type(e).__name__}: {e}",
                    "wall_time_s": time.time()-t0})
    return row

class ExperimentManager:
    def __init__(self, csv_path, verbose=True):
        self.csv_path = csv_path; self.verbose = verbose; self.done = set()
        if os.path.exists(csv_path):
            try: self.done = set(pd.read_csv(csv_path)["run_key"].astype(str))
            except Exception: pass
        else:
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=RESULT_FIELDS).writeheader()
    def _append(self, row):
        with open(self.csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=RESULT_FIELDS).writerow(row)
    def run(self, spec, force=False):
        if not force and spec.run_key in self.done:
            return None
        row = run_experiment(spec); self._append(row); self.done.add(spec.run_key)
        if self.verbose:
            tag = "OK " if row["success"] else "ERR"
            info = (f"E={row['final_energy']:.5f} rel={row['rel_error']:.2e}"
                    if row["success"] else row["error_msg"][:55])
            print(f"[{tag}] {spec.model} p={spec.param} n={spec.n_qubits} "
                  f"{spec.composition}/{spec.qft_variant}/{spec.ansatz}/{spec.optimizer} | {info}")
        return row
    def run_many(self, specs, force=False):
        out = []
        for i, s in enumerate(specs):
            r = self.run(s, force=force)
            if r is not None: out.append(r)
        return out
print("runner & manager ready.")



# 9 - Smoke test
_s = ExperimentSpec(model="TFIM", n_qubits=4, param=1.0, composition="before",
                    ansatz="RealAmplitudes", ansatz_kwargs={"n_layers":2},
                    optimizer="Adam", n_iterations=40, seed=0)
_r = run_experiment(_s)
print("success:", _r["success"], "| rel_error:", f"{_r['rel_error']:.3e}",
      "| depth:", _r["depth"], "| n_params:", _r["n_params"])
assert _r["success"] and _r["rel_error"] < 0.05, "smoke test failed"
print("SMOKE TEST PASSED")



# 10 - Build the sweep
def build_specs():
    specs = []
    for (model, param) in MODEL_PARAMS:
        for n in QUBIT_COUNTS:
            for ansatz in ANSATZE_USED:
                for comp in COMPOSITIONS:
                    qfts = ["standard"] if comp == "none" else QFT_USED
                    for qv in qfts:
                        for opt in OPTIMIZERS_USED:
                            for seed in SEEDS:
                                specs.append(ExperimentSpec(
                                    model=model, n_qubits=n, param=param,
                                    ansatz=ansatz, ansatz_kwargs={"n_layers": 2},
                                    qft_variant=qv, composition=comp,
                                    optimizer=opt, n_iterations=MAX_ITER, seed=seed,
                                    prefer_lightning=True))
    return specs

all_specs = build_specs()
print(f"{len(all_specs)} configurations in the sweep")



# 11 - Run the sweep
mgr = ExperimentManager(RESULTS_CSV, verbose=True)
_ = mgr.run_many(all_specs)
print("\nsweep complete. results in:", RESULTS_CSV)



# 12 - Result analysis
df = pd.read_csv(RESULTS_CSV)
print("total rows:", len(df), "| successful:", int(df["success"].sum()))
ok = df[df["success"] == True].copy()

group_cols = ["model","param","n_qubits","ansatz","qft_variant","composition","optimizer"]
agg = (ok.groupby(group_cols)["rel_error"]
         .agg(["mean","std","count"]).reset_index())
agg["sem"] = agg["std"] / np.sqrt(agg["count"].clip(lower=1))
agg["ci95"] = 1.96 * agg["sem"].fillna(0.0)
agg = agg.sort_values("mean")
print("\nTop 10 configurations (mean rel_error across seeds):")
print(agg.head(10).to_string(index=False))

# ---- ranked winner tables ----
print("="*70)
print("WHICH ANSATZ WINS OVERALL (mean rel_error, lower=better)")
print(ok.groupby("ansatz")["rel_error"].agg(["mean","std","count"]).sort_values("mean").to_string())

print("\n" + "="*70)
print("BEST QFT COMPOSITION PER HAMILTONIAN")
comp_tbl = ok.groupby(["model","composition"])["rel_error"].mean().reset_index()
for m in sorted(comp_tbl["model"].unique()):
    sub = comp_tbl[comp_tbl["model"]==m].sort_values("rel_error")
    print(f"  {m:14s}: " + ", ".join(f"{r['composition']}={r['rel_error']:.2e}" for _,r in sub.iterrows()))
    print(f"  {'':14s}  -> winner: {sub.iloc[0]['composition']}")

print("\n" + "="*70)
print("WHICH OPTIMIZER WINS OVERALL")
print(ok.groupby("optimizer")["rel_error"].agg(["mean","std","count"]).sort_values("mean").to_string())

print("\n" + "="*70)
print("BEST CONFIGURATION PER (MODEL, n_qubits)")
idx = ok.groupby(["model","n_qubits"])["rel_error"].idxmin()
best = ok.loc[idx].sort_values(["model","n_qubits"])
for _, r in best.iterrows():
    print(f"  {r['model']:14s} n={int(r['n_qubits'])} p={r['param']}: "
          f"{r['composition']}/{r['qft_variant']}/{r['ansatz']}/{r['optimizer']} "
          f"-> rel={r['rel_error']:.3e}")

# ---- headline winner ----
print("#"*70)
best_ansatz = ok.groupby("ansatz")["rel_error"].mean().idxmin()
best_opt    = ok.groupby("optimizer")["rel_error"].mean().idxmin()
best_comp   = ok.groupby("composition")["rel_error"].mean().idxmin()
overall     = agg.iloc[0]
print("HEADLINE WINNERS")
print(f"  Best ansatz overall      : {best_ansatz}")
print(f"  Best optimizer overall   : {best_opt}")
print(f"  Best composition overall : {best_comp}")
print(f"  Best single config       : {overall['model']} p={overall['param']} n={int(overall['n_qubits'])} "
      f"{overall['composition']}/{overall['qft_variant']}/{overall['ansatz']}/{overall['optimizer']}")
print(f"                             mean rel_error = {overall['mean']:.3e}")
print("#"*70)



# 13 - Summary plots
import matplotlib.pyplot as plt

# 1) win-rate heatmap: composition x ansatz (mean rel_error)
piv = ok.pivot_table(index="ansatz", columns="composition", values="rel_error", aggfunc="mean")
fig, ax = plt.subplots(figsize=(7,4))
im = ax.imshow(piv.values, aspect="auto", cmap="viridis")
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns, rotation=30, ha="right")
ax.set_yticks(range(len(piv.index)));   ax.set_yticklabels(piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i,j]
        if np.isfinite(v): ax.text(j, i, f"{v:.1e}", ha="center", va="center",
                                   color="white", fontsize=7)
ax.set_title("Mean relative error: ansatz x composition (lower=better)")
fig.colorbar(im, ax=ax, label="mean rel_error"); fig.tight_layout(); plt.show()

# 2) scaling of error vs n_qubits (median per composition)
fig, ax = plt.subplots(figsize=(7,4))
for comp in sorted(ok["composition"].unique()):
    s = ok[ok["composition"]==comp].groupby("n_qubits")["rel_error"].median()
    if len(s): ax.plot(s.index, s.values, "o-", label=comp)
ax.set_yscale("log"); ax.set_xlabel("n_qubits"); ax.set_ylabel("median rel_error")
ax.set_title("Error scaling vs system size"); ax.legend(); ax.grid(alpha=0.3, which="both")
fig.tight_layout(); plt.show()

# 3) error distribution by ansatz
fig, ax = plt.subplots(figsize=(7,4))
labels = sorted(ok["ansatz"].unique())
data = [ok[ok["ansatz"]==a]["rel_error"].clip(upper=1.0).values for a in labels]
ax.boxplot(data, labels=labels, showfliers=False)
ax.set_ylabel("rel_error (clipped at 1.0)"); ax.set_title("Error distribution by ansatz")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right"); ax.grid(alpha=0.3, axis="y")
fig.tight_layout(); plt.show()
