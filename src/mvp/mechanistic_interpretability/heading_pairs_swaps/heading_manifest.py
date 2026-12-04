"""Provenance manifest of the heading study (CPU; hashes files, loads no model).

Lists every file the study read and every file they wrote, with its size and sha256, the code as it was run
(git revision plus the hash of every source file, since the modules were not committed when it ran), the Slurm job and the exact
commands. Nothing is recomputed: a second run with the same files gives the same manifest apart from its date.

Output <out>/ (results/explainability/revsi/heading_v1/provenance):
  manifest.json   groups of files {path: {bytes, sha256}}, the job, the checkpoints, the commands, flags
  SHA256SUMS      the same hashes as lines of `sha256sum`; check with `sha256sum -c --quiet <out>/SHA256SUMS` from the
                  root of the checkout
  REPRODUCE.md    the commands in order

  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_manifest [--job <slurm job id>]
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, "src")
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_report import RUNS

HEAD, MASKS = "results/explainability/revsi/heading_v1", "results/explainability/revsi/masks_v1"
OUT = f"{HEAD}/provenance"
STEP = 5750
QKNU = [r for r in RUNS if "qknu" in r]
BASE = ("Qwen/Qwen3.5-2B", "facebook/VGGT-1B", "facebook/sam3")


def sha(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def tree(*patterns, skip=()):
    """{path relative to the checkout: {bytes, sha256}} of the files matching the patterns (a directory: all below it)."""
    files = set()
    for p in patterns:
        for q in glob.glob(f"{ROOT}/{p}", recursive=True):
            if os.path.isdir(q):
                files.update(os.path.join(d, f) for d, _, fs in os.walk(q) for f in fs)
            else:
                files.add(q)
    out = {}
    for f in sorted(files):
        rel = os.path.relpath(f, ROOT)
        if any(s in rel for s in skip) or "__pycache__" in rel:
            continue
        out[rel] = {"bytes": os.path.getsize(f), "sha256": sha(f)}
    return out


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout


def job_info(job):
    if not job:
        return None
    r = subprocess.run(["sacct", "-j", str(job), "-X", "-n", "-P", "--format=JobID,JobName,State,NodeList,Start,End,Elapsed,ExitCode,AllocTRES"], capture_output=True, text=True).stdout.strip()
    keys = ("id", "name", "state", "node", "start", "end", "elapsed", "exit_code", "alloc")
    return dict(zip(keys, r.split("|"))) if r else {"id": str(job), "state": "unknown to sacct"}


def base_models():
    """Revisions of the pretrained models in the shared Hugging Face cache (the checkpoints hold only the trained parts)."""
    hub = os.environ.get("HF_HUB_CACHE", "/shared/workspace/povejmo/huggingface_cache/hub")
    out = {}
    for m in BASE:
        d = f"{hub}/models--{m.replace('/', '--')}"
        ref = f"{d}/refs/main"
        out[m] = {"refs_main": open(ref).read().strip() if os.path.exists(ref) else None,
                  "snapshots": sorted(os.listdir(f"{d}/snapshots")) if os.path.isdir(f"{d}/snapshots") else []}
    return out


def run_meta():
    """Per run and stage what the runner recorded (revision, GPU, batch, seconds, completeness of done.npy)."""
    import numpy as np
    out = {}
    for run in RUNS:
        out[run] = {}
        for stage, d in (("calib", f"{HEAD}/calib/{run}"), ("heading", f"{HEAD}/heading/{run}")):
            p = f"{ROOT}/{d}/meta.json"
            if not os.path.exists(p):
                out[run][stage] = None
                continue
            m = json.load(open(p))
            done = np.load(f"{ROOT}/{d}/done.npy")
            if done.ndim == 2:  # one column per fusion setting (on, off); a LoRA-only run fills the first column only
                done = done[:, :len(m["fusions"])]
            out[run][stage] = {"dir": d, "rev": m.get("rev"), "gpu": m.get("gpu"), "batch": m.get("batch"), "seconds": m.get("seconds"), "step": m.get("step"),
                               "fusions": m.get("fusions"), "done": int(done.sum()), "of": int(done.size), "complete": bool(done.all())}
    return out


COMMANDS = """\
# Observer-heading study: commands in order

All commands run from the root of the research checkout with `PYTHONPATH=src` and the project's `.venv`; on the login
node also `HF_HUB_OFFLINE=1` and the four Hugging Face cache variables of `slurm/submit.sh`. Steps 1, 2, 4, 5 and 6 need
no GPU.

1. CPU preflight of the hand-off, in the extracted archive (a copy is in `results/explainability/revsi/heading_v1/handoff`):

       python3 -I tools/verify_handoff.py

2. Selection of the inputs from the packaged manifests (46 heading pairs, 184 inputs, the object names of 86 further
   contexts for the masks, token positions and the frozen subspaces checked):

       python -m mvp.mechanistic_interpretability.datasets.heading_pairs.construct_heading_pairs --handoff <the extracted hand-off archive>

3. One Slurm job (smoke runs, SAM 3 masks, then per checkpoint the calibration and the heading edits):

       slurm/submit.sh -J heading_swaps -t 06:00:00 --gres gpu:1 -c 12 --mem 96G \\
           --constraint 'GPU_BRD:B300|GPU_BRD:B200' -- bash slurm/mechanistic_interpretability/heading_pairs_swaps/heading_swaps.sh

   which first runs the two stages on a few items (`--limit`, outputs under `results/explainability/revsi/*/smoke`), then once

       python -m mvp.mechanistic_interpretability.heading_pairs_swaps.object_masks --rev <rev>

   and, per checkpoint `<run>` of {runs}:

       python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --run <run> --rev <rev> --strict

   `--strict` makes a task exit non-zero when a numerical check is beyond its tolerance; the outputs are written
   either way (see the flags of the reports).

   Mechanics without a GPU (tiny random model; output kept in `results/explainability/revsi/heading_v1/provenance/selftest.log`):
   `python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps --selftest`.

4. Reports (per-item records, room-level effects, tables):

       python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_report

5. Figures:

       python -m mvp.mechanistic_interpretability.misc.heading_figs

6. This manifest:

       python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_manifest --job <job id>

Add `--smoke` to steps 4 and 5 to read the smoke outputs instead (`results/explainability/revsi/*/smoke`).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    I = json.load(open(f"{ROOT}/{HEAD}/select/items.json"))
    videos = sorted({os.path.relpath(x["video"], ROOT) for x in I["pairs"] + I["contexts"]})
    G = {
        "handoff": tree(f"{HEAD}/handoff"),
        "selection": tree(f"{HEAD}/select"),
        "videos": tree(*videos),
        "reused_from_earlier_studies": tree(*[f"results/explainability/revsi/upstream/question/{r}/{f}" for r in QKNU for f in ("das.json", "das_bases.npz", "meta.json", "conditions.json", "logits.npy")],
                                            *[f"results/explainability/revsi/upstream/options/{r}/{f}" for r in RUNS for f in ("das.json", "das_bases.npz", "meta.json")],
                                            *[f"results/explainability/revsi/interchange/{r}/{f}" for r in RUNS for f in ("conditions.json", "logits.npy")],
                                            *[f"results/explainability/revsi/states/{r}/res_target_last.npy" for r in QKNU],
                                            "results/explainability/revsi/split.json", "results/explainability/revsi/pairs.json", "results/explainability/revsi/labels.json"),
        "checkpoints": tree(*[f"results/train/{r}/branches/step{STEP}/{f}" for r in RUNS for f in ("final.pt", "args.json")]),
        "code": tree("src/mvp/**/*.py", "slurm/mechanistic_interpretability/heading_pairs_swaps/heading_swaps.sh", "slurm/submit.sh", "docs/chart_style.md"),
        "masks": tree(MASKS),
        "outputs_runs": tree(f"{HEAD}/calib", f"{HEAD}/heading"),
        "outputs_reports": tree(f"{HEAD}/report"),
        "outputs_figures": tree(f"{HEAD}/figs"),
        "smoke_validation": tree(f"{HEAD}/smoke", f"{HEAD}/report_smoke", f"{HEAD}/figs_smoke", f"{OUT}/selftest.log"),
    }
    out = f"{ROOT}/{args.out}"
    os.makedirs(out, exist_ok=True)
    logs = tree(f"logs/revsi_heading_{args.job}*") if args.job else {}
    man = {"written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": str(ROOT),
           "git": {"head": git("rev-parse", "HEAD").strip(), "branch": git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                   "note": "the group 'code' holds the hash of every source file as it stands now",
                   "status_sha256": hashlib.sha256(git("status", "--porcelain", "--", "src", "slurm").encode()).hexdigest(),
                   "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--", "src", "slurm").encode()).hexdigest()},
           "job": job_info(args.job), "logs": logs, "runs": run_meta(), "checkpoint_step": STEP, "base_models": base_models(),
           "counts": {k: {"files": len(v), "bytes": sum(f["bytes"] for f in v.values())} for k, v in G.items()}, "files": G}
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=1)
    with open(f"{out}/SHA256SUMS", "w") as f:
        for g in list(G.values()) + [logs]:
            for p, v in g.items():
                f.write(f"{v['sha256']}  {p}\n")
    open(f"{out}/REPRODUCE.md", "w").write(COMMANDS.format(runs=", ".join(f"`{r}`" for r in RUNS)))
    for k, v in man["counts"].items():
        print(f"{k:30s} {v['files']:5d} files {v['bytes'] / 1e6:10.1f} MB")
    print(f"manifest sha256 {sha(out + '/manifest.json')}  -> {out}/manifest.json  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
