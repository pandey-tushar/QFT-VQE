"""Build (and optionally push) the private Kaggle kernels that rerun every capped 3x4 run with maxiter 1000
(PREREGISTRATION.md, amendment 1).

    python kaggle/make_rerun_kernel.py [--maxiter 1000] [--hours 11.3] [--push]

Shards are derived from the stored runs (hit_cap == True), not typed by hand, and written to
results/rerun_plan.json before anything is pushed:
  GPU (2 kernels x 2 T4): the runs P3 and the Neel comparison rest on -- every capped sandwich and FF (hf) run, and
                          the capped Neel runs at U = 8;
  CPU (5 kernels):        all other capped runs (Neel at U <= 4, clustered, random).
Within a shard the order is sandwich/hf first, so a deadline can only cut the lower-priority runs.
"""
import argparse, base64, io, json, subprocess, sys, tarfile
from pathlib import Path

S24 = Path(__file__).resolve().parents[1]; EXP = S24.parent
sys.path.insert(0, str(S24))
from analyze_scale24 import load_runs  # noqa: E402

FILES = {"2D Experiments/code/stateprep.py": EXP / "code/stateprep.py",
         **{f"2D Experiments/scale24/{n}": S24 / n
            for n in ("hubbard_sector.py", "run_scale24.py", "hva_torch.py", "rerun_capped.py")}}
KAGGLE = Path.home() / "google-quantum-kaggle/.venv/bin/kaggle"


def kaggle_user():
    """Kaggle username from $KAGGLE_USERNAME or the local Kaggle API config (never hard-coded in the repo)."""
    import os
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]
PRIO = {"sandwich": 0, "hf": 0, "neel": 1, "random": 2, "product": 2}

ap = argparse.ArgumentParser()
ap.add_argument("--maxiter", type=int, default=1000); ap.add_argument("--hours", type=float, default=11.3)
ap.add_argument("--push", action="store_true")
a = ap.parse_args()

df = load_runs()
cap = df[df.hit_cap].copy()
cap["gpu"] = cap.arm.isin(["sandwich", "hf"]) | ((cap.arm == "neel") & (cap.U == 8.0))
cap["prio"] = cap.arm.map(PRIO)
cap = cap.sort_values(["prio", "U", "depth", "arm", "seed"], ascending=[True, False, False, True, True])
gpu_keys, cpu_keys = cap[cap.gpu].run_key.tolist(), cap[~cap.gpu].run_key.tolist()
gshards = [gpu_keys[i::4] for i in range(4)]                     # 4 T4 GPUs = 2 kernels x 2
cshards = [cpu_keys[i::5] for i in range(5)]
plan = {"maxiter": a.maxiter, "n_capped": len(cap),
        "kernels": {**{f"qftvqe-h24-rerun-g{j + 1}": {"device": "gpu", "shards": gshards[2 * j:2 * j + 2]} for j in range(2)},
                    **{f"qftvqe-h24-rerun-c{j + 1}": {"device": "cpu", "shards": [cshards[j]]} for j in range(5)}}}
assert sorted(k for v in plan["kernels"].values() for s in v["shards"] for k in s) == sorted(cap.run_key)
(S24 / "results" / "rerun_plan.json").write_text(json.dumps(plan, indent=1))
print(f"{len(cap)} capped runs: {len(gpu_keys)} on GPU, {len(cpu_keys)} on CPU -> results/rerun_plan.json")

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for arc, p in FILES.items():
        tf.add(p, arcname=arc)
b64 = base64.b64encode(buf.getvalue()).decode()

for name, spec in plan["kernels"].items():
    gpu = spec["device"] == "gpu"
    job = f'''import base64, io, tarfile, subprocess, sys, time
from pathlib import Path
T0 = time.time(); OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True); B = Path("/tmp/bundle")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz").extractall(B)
S = B / "2D Experiments/scale24"
def sh(args, log):
    with open(log, "a") as lg:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True); lg.write(line); lg.flush()
        return p.wait()
GPU = {gpu!r}; SHARDS = {spec["shards"]!r}
gate = [sys.executable, "-u", str(S / "run_scale24.py"), "--out", str(OUT / "gate")]
gate += ["--backend", "torch", "--device", "cuda:0"] if GPU else []
if sh(gate + ["gate"], OUT / "gate.log") != 0:
    sys.exit("gate failed: no reruns")
left = {a.hours} - (time.time() - T0) / 3600
procs = []
for i, keys in enumerate(SHARDS):
    o = OUT / f"shard{{i}}"; o.mkdir(exist_ok=True)
    cmd = [sys.executable, "-u", str(S / "rerun_capped.py"), "--out", str(o), "--keys", ",".join(keys),
           "--maxiter", "{a.maxiter}", "--hours", f"{{left:.2f}}"]
    cmd += ["--backend", "torch", "--device", f"cuda:{{i}}"] if GPU else []
    procs.append(subprocess.Popen(cmd, stdout=open(o / "job.log", "w"), stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(300); print(f"[{{(time.time() - T0) / 3600:.1f}} h] running", flush=True)
print("exit codes", [p.returncode for p in procs])
'''
    d = S24 / "kaggle" / name; d.mkdir(parents=True, exist_ok=True)
    (d / "job.py").write_text(job)
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{kaggle_user()}/{name}", "title": name, "code_file": "job.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
    print(f"built {name}: {spec['device']}, shards of {[len(s) for s in spec['shards']]} runs")
    if a.push:
        acc = ["--accelerator", "NvidiaTeslaT4"] if gpu else []
        r = subprocess.run([str(KAGGLE), "kernels", "push", "-p", str(d)] + acc, capture_output=True, text=True)
        print("  ", r.stdout.strip()[-300:], r.stderr.strip()[-300:])
