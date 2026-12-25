"""Build (and optionally push) a private Kaggle CPU kernel that runs the 3x4 scale-up.

    python kaggle/make_kernel.py NAME --us 4 [--arms hf,product,sandwich,random,neel] [--depths 2,4,6]
                                 [--seeds 0,1,2,3,4] [--hours 11.3] [--push]
The code travels inside the kernel script as a base64 tarball (public repo code only, no data, no secrets).
Outputs: /kaggle/working/out/{runs.csv, e0.json, job.log}.
"""
import argparse, base64, io, json, subprocess, tarfile
from pathlib import Path

S24 = Path(__file__).resolve().parents[1]; EXP = S24.parent
FILES = {"2D Experiments/code/stateprep.py": EXP / "code/stateprep.py",
         **{f"2D Experiments/scale24/{n}": S24 / n for n in ("hubbard_sector.py", "run_scale24.py", "hva_torch.py")}}
KAGGLE = Path.home() / "google-quantum-kaggle/.venv/bin/kaggle"


def kaggle_user():
    """Kaggle username from $KAGGLE_USERNAME or the local Kaggle API config (never hard-coded in the repo)."""
    import os
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    return json.loads((Path.home() / ".kaggle" / "kaggle.json").read_text())["username"]

ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("--us", default="", help="CPU job: U values")
ap.add_argument("--gpu-shards", default="", help="GPU job: per-GPU U lists, e.g. '1|2' -> cuda:0 runs U=1, cuda:1 runs U=2")
ap.add_argument("--arms", default="hf,product,sandwich,random,neel")
ap.add_argument("--depths", default="2,4,6"); ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--hours", type=float, default=11.3); ap.add_argument("--push", action="store_true")
a = ap.parse_args()

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tf:
    for arc, p in FILES.items():
        tf.add(p, arcname=arc)
b64 = base64.b64encode(buf.getvalue()).decode()

job = f'''import base64, io, tarfile, subprocess, sys, time
from pathlib import Path
T0 = time.time(); OUT = Path("/kaggle/working/out"); OUT.mkdir(parents=True, exist_ok=True); B = Path("/tmp/bundle")
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{b64}")), mode="r:gz").extractall(B)
RUN = [sys.executable, "-u", str(B / "2D Experiments/scale24/run_scale24.py"), "--out", str(OUT)]
def sh(args):
    with open(OUT / "job.log", "a") as lg:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True); lg.write(line); lg.flush()
        return p.wait()
SHARDS = {a.gpu_shards.split("|") if a.gpu_shards else []!r}
GATE = RUN[:-1] + [str(OUT / "gate")] + (["--backend", "torch", "--device", "cuda:0"] if SHARDS else [])
if sh(GATE + ["gate"]) != 0:
    sys.exit("gate failed: no runs")
left = {a.hours} - (time.time() - T0) / 3600
ARGS = ["runs", "--arms", "{a.arms}", "--depths", "{a.depths}", "--seeds", "{a.seeds}"]
if not SHARDS:
    sh(RUN + ["--hours", f"{{left:.2f}}"] + ARGS + ["--us", "{a.us}"])
else:
    procs = []
    for i, us in enumerate(SHARDS):
        o = OUT / f"u{{us.replace(',', '_')}}"; o.mkdir(exist_ok=True)
        cmd = RUN[:-1] + [str(o), "--backend", "torch", "--device", f"cuda:{{i}}", "--hours", f"{{left:.2f}}"] + ARGS + ["--us", us]
        procs.append(subprocess.Popen(cmd, stdout=open(o / "job.log", "w"), stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(600); print(f"[{{(time.time() - T0) / 3600:.1f}} h] running", flush=True)
    print("exit codes", [p.returncode for p in procs])
'''
d = S24 / "kaggle" / a.name; d.mkdir(parents=True, exist_ok=True)
(d / "job.py").write_text(job)
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{kaggle_user()}/{a.name}", "title": a.name, "code_file": "job.py", "language": "python", "kernel_type": "script",
    "is_private": True, "enable_gpu": bool(a.gpu_shards), "enable_tpu": False, "enable_internet": False,
    "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
print(f"built {d} ({len(job) // 1024} KB)")
if a.push:
    acc = ["--accelerator", "NvidiaTeslaT4"] if a.gpu_shards else []
    r = subprocess.run([str(KAGGLE), "kernels", "push", "-p", str(d)] + acc, capture_output=True, text=True)
    print(r.stdout, r.stderr[-400:])
