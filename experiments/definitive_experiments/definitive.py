"""The shared code of the definitive experiments (README.md sections 2 and 4): the shared runs, their checks, and
running each run once. The per-experiment scripts (run_<n>_*.sh) call it; it can also be run by hand.

  python experiments/definitive_experiments/definitive.py env                    # one commit, one environment
  python ... inputs --experiment 3        # inputs of the experiment's runs, with their hashes and counts
  python ... tests --experiment 3         # the unit tests its code needs (none may fail; skips are listed)
  python ... render-check --experiment 3  # every run's prompt text for every question, without a model
  python ... prompt-check --experiment 3  # --print-prompt on prompt_check_ids.txt, checked against the renderer
  python ... smoke --experiment 3         # 20 questions per smoke run (2 per type), then each model's revision
  python ... run --experiment 3           # the runs, each made once (below)
  python ... status                       # every run: questions answered, who is running it, measured times

--runs R1 R3 ... in place of --experiment picks runs directly.

**The analysed questions** (README.md 2.3): every run answers the questions of analysed_ids.txt (or a subset of them:
computing_ids.txt, the smoke and prompt-check lists), which is test.jsonl without the scenes of excluded_scenes.json.
The inputs step checks that; drop_excluded.py takes the excluded questions out of runs made before.

**Runs made once.** Each run of RUNS writes results/zeroshot/vsibench/definitive/<model>_<run>.jsonl, the same file for
every experiment that uses it. Before a run starts, its file is checked: a run with every question answered is skipped
without loading the model, and one stopped half-way resumes (the eval answers only the questions its file lacks; a
last line cut off by a kill is moved aside first). A run is made under a lock (locks/<model>_<run>.lock, a folder with
its owner), so two jobs never write one file: a job that finds a run locked does its other runs first, then waits for
the other job to finish it (--no-wait: report and exit). A lock whose owner is gone (the same host and the process is
dead, or a Slurm job that squeue no longer lists) is taken over.

**One commit, one environment** (README.md 2.1). `env` records, the first time, the commit's code (git's tree ids of
src/, experiments/ and openvocab-4D-main/), the Python packages and the linear-attention kernels in
environment.json, and stops if a later job differs, has uncommitted changes in that code, or has no kernels. Committing
results does not change the code's tree ids. Every run's start and end go to run_log.jsonl: host, GPU, commit,
questions answered before and after, wall seconds and peak GPU memory.

Paths come from the environment, with these defaults (relative to the repository): DEF_OUT
(results/zeroshot/vsibench/definitive), DEF_SMOKE (results/_scratch/definitive_smoke), GOLD_ROOT
(tasks/openvocab_adapter/out_full), PIPE_ROOT (tasks/openvocab_adapter/out_v4), VGGT_ROOT (data/vggt), BATCH_9B (the
9B's --batch-size, default 8: README.md, TODO C5), DEF_GOLD_TWINS (experiment 2's runs,
results/zeroshot/vsibench/gold_sheet_relations_full).
"""
import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FORMATS_DIR = REPO / "experiments/2026-11-18-scene-sheet-formats"  # cluster_checks.py and the check ids
GOLD_DIR = REPO / "experiments/2026-11-19-gold-sheet-relations"


def env_path(name, default):
    value = os.environ.get(name)
    return Path(value) if value else REPO / default


OUT = env_path("DEF_OUT", "results/zeroshot/vsibench/definitive")
SMOKE = env_path("DEF_SMOKE", "results/_scratch/definitive_smoke")
GOLD_ROOT = env_path("GOLD_ROOT", "tasks/openvocab_adapter/out_full")
PIPE_ROOT = env_path("PIPE_ROOT", "tasks/openvocab_adapter/out_v4")
VGGT_ROOT = env_path("VGGT_ROOT", "data/vggt")
VSI = REPO / "data/raw/VSI-Bench"
BATCH_9B = os.environ.get("BATCH_9B", "8")

TEST_JSONL_SHA = "aa3ff8cc2010e555f4f865ff96483812ec0b275005b68562f53bb114ad4db9db"
GOLD_INDEX_SHA = "22e0ee1ed3400a5ca59bc49c3791f433265115b4301c183b9772e4e014f5573c"
GOLD_OBJECTS_SHA = "bc0214c926be913606031474df123b2d6ee749fba39f799d56f4e8b1b21f41a5"
EXCLUDED_SCENES = HERE / "excluded_scenes.json"  # README.md 2.3: scenes left out of every experiment, and why
ANALYSED_IDS = HERE / "analysed_ids.txt"  # test.jsonl's questions without those scenes: what every run answers
COMPUTING_IDS = HERE / "computing_ids.txt"  # the analysed questions of the three computing tasks
COMPUTING_SMOKE_IDS = HERE / "computing_smoke_ids.txt"
ID_FILES = {ANALYSED_IDS: "cc3792bc44f7b8737ddf09c0133fba5758b21371c90b5c5d7f0ff60f1f1a3493",
            COMPUTING_IDS: "61954b6f742548e410672d0596109aa63cb90849652a35e169262ef282fd6cb4",
            COMPUTING_SMOKE_IDS: "7f0e27eb891134bba048a7255fe01487ae21ee2482390626c223aa727da98e49"}
SMOKE_IDS = FORMATS_DIR / "smoke_ids.txt"  # 20 questions, 2 per question type
PROMPT_IDS = FORMATS_DIR / "prompt_check_ids.txt"
COMPUTING_TYPES = ("object_abs_distance", "object_rel_distance", "object_size_estimation")
N_QUESTIONS, N_DEBIASED, N_SCENES = 5130, 2362, 288  # VSI-Bench's own files (test.jsonl, test_debiased.parquet)
N_ANALYSED, N_ANALYSED_SCENES = 5125, 287  # without the excluded scene
MODELS = {"2B": "Qwen/Qwen3.5-2B", "4B": "Qwen/Qwen3.5-4B", "9B": "Qwen/Qwen3.5-9B"}
COMMON = ["--nframes", "16", "--sampling", "uniform128", "--max-new-tokens", "2048", "--final-answer"]
CODE_DIRS = ["src", "experiments", "openvocab-4D-main"]  # "one commit": their git tree ids
WAIT_SECONDS = 60


@dataclasses.dataclass(frozen=True)
class Run:
    """One shared run (README.md section 4): its model, sheet and reasoning; video unless no_video."""
    name: str
    model: str = "2B"
    source: str = None  # --sheet-source; None: video only
    fmt: str = "csv"
    cameras: bool = False
    no_video: bool = False
    reasoning: str = "direct"
    ids: Path = None  # --ids; None: the 5,125 analysed questions (ANALYSED_IDS)
    what: str = ""

    @property
    def tag(self):
        return f"qwen3_5_{self.model}_{self.name}"

    @property
    def pipeline(self):
        return self.source in ("pipeline", "pipeline_relations")

    @property
    def gold(self):
        return self.source in ("gold", "gold_relations")

    @property
    def root(self):
        return PIPE_ROOT if self.pipeline else GOLD_ROOT if self.gold else None

    @property
    def metric_scale(self):
        return "sheet" if self.pipeline else None

    def out(self, smoke=False):
        return (SMOKE if smoke else OUT) / f"{self.tag}.jsonl"

    def model_args(self):
        args = ["--model", MODELS[self.model]]
        if self.model == "9B":
            args += ["--device-map", "auto", "--batch-size", BATCH_9B]
        return args

    def sheet_args(self):
        if self.source is None:
            return []
        args = ["--sheet-source", self.source, "--sheet-format", self.fmt, "--sheets-root", str(self.root)]
        if self.metric_scale:
            args += ["--metric-scale", self.metric_scale]
        return args + (["--cameras"] if self.cameras else []) + (["--no-video"] if self.no_video else [])

    def eval_args(self, smoke=False, ids=None):
        """mvp.eval.vsibench's arguments (README.md 2.1-2.6 and section 4's row)."""
        args = self.model_args() + COMMON + self.sheet_args()
        if self.reasoning != "direct":
            args += ["--reasoning", self.reasoning]
        args += ["--ids", str(ids or self.id_file(smoke))]
        return args + ["--vggt-root", str(VGGT_ROOT)]

    @property
    def smoke_ids(self):
        return COMPUTING_SMOKE_IDS if self.ids == COMPUTING_IDS else SMOKE_IDS

    def id_file(self, smoke=False):
        """The list of the questions this run answers: its own, or the analysed questions (README.md 2.3)."""
        return self.smoke_ids if smoke else self.ids or ANALYSED_IDS

    def expected_ids(self, smoke=False):
        return read_ids(self.id_file(smoke))


RUNS = {r.name: r for r in [
    Run("R1", what="video only"),
    Run("R2", reasoning="cot", what="video only, CoT"),
    Run("R3", source="gold", what="video + gold sheet (csv)"),
    Run("R4", source="gold", reasoning="cot", what="video + gold sheet, CoT"),
    Run("R5", source="gold_relations", what="video + gold sheet + relations"),
    Run("R6", source="gold", fmt="markdown_table", what="video + gold sheet (markdown table)"),
    Run("R7", source="gold", fmt="json", what="video + gold sheet (json)"),
    Run("R8", source="gold", fmt="text", what="video + gold sheet (text)"),
    Run("R9", source="pipeline", what="video + pipeline sheet (csv)"),
    Run("R10", source="pipeline", fmt="text", what="video + pipeline sheet (text)"),
    Run("R11", source="pipeline_relations", what="video + pipeline sheet + relations"),
    Run("R12", source="pipeline", no_video=True, what="pipeline sheet only"),
    Run("R13", source="pipeline_relations", no_video=True, what="pipeline sheet + relations only"),
    Run("R14", source="pipeline", cameras=True, what="video + pipeline sheet + cameras (csv)"),
    Run("R15", source="pipeline", fmt="text", cameras=True, what="video + pipeline sheet + camera path (text)"),
    Run("R16", source="pipeline", fmt="narrative", what="video + pipeline narrative"),
    Run("R17", source="gold", reasoning="cot_f1", ids=COMPUTING_IDS, what="video + gold sheet, concise CoT (F1)"),
    Run("R20", model="4B", source="gold", what="Qwen3.5-4B, video + gold sheet"),
    Run("R22", model="9B", source="gold", what="Qwen3.5-9B, video + gold sheet"),
]}
# Each experiment's runs (README.md section 3), its smoke runs and the runs whose full prompts are checked
EXPERIMENTS = {
    "1": dict(name="scene-sheet formats", file="1_scene_sheet_formats.md", runs=["R1", "R3", "R6", "R7", "R8"],
              smoke=["R1", "R3"], prompts=["R3", "R6", "R7", "R8"]),
    "3": dict(name="pipeline sheet vs video", file="3_pipeline_sheet_vs_video.md",
              runs=["R1", "R9", "R11", "R12", "R13"], smoke=["R1", "R11", "R13"], prompts=["R11", "R13"]),
    "4": dict(name="camera path", file="4_camera_path.md", runs=["R1", "R9", "R14", "R10", "R15", "R16"],
              smoke=["R1", "R14"], prompts=["R14", "R15", "R16"]),
    "5": dict(name="structured and concise CoT", file="5_structured_cot.md",
              runs=["R1", "R2", "R3", "R4", "R5", "R17"], smoke=["R1", "R4", "R2", "R17"], prompts=["R4", "R2"]),
    "6": dict(name="model size", file="6_model_size.md", runs=["R3", "R20", "R22"], smoke=["R3", "R20", "R22"],
              prompts=["R3"]),
}


def log(message):
    print(f"[definitive {time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


_ALL_IDS = []


def all_ids():
    """Every question of VSI-Bench's test.jsonl (5,130), the excluded scenes' included."""
    if not _ALL_IDS:
        _ALL_IDS.extend(sorted(int(q["id"]) for q in read_jsonl(VSI / "test.jsonl")))
    return _ALL_IDS


def read_ids(path):
    """A question-id list (one id per line), sorted."""
    return sorted({int(x) for x in Path(path).read_text().split()})


def excluded_scenes():
    """{<dataset>/<scene>: why} of the scenes left out of every experiment (excluded_scenes.json, README.md 2.3)."""
    return json.loads(EXCLUDED_SCENES.read_text())["scenes"]


def excluded_ids():
    """The excluded scenes' questions, as excluded_scenes.json lists them (check_exclusion checks them on test.jsonl)."""
    return sorted(json.loads(EXCLUDED_SCENES.read_text())["questions"])


def analysed_ids():
    """The questions every experiment analyses (analysed_ids.txt): test.jsonl without the excluded scenes."""
    return read_ids(ANALYSED_IDS)


def runs_of(args):
    """The runs a command is for: --runs, or --experiment's (section 3), in that order."""
    if args.runs:
        unknown = [r for r in args.runs if r not in RUNS]
        if unknown:
            raise SystemExit(f"unknown runs {unknown}: one of {list(RUNS)}")
        return [RUNS[r] for r in args.runs]
    if args.experiment:
        return [RUNS[r] for r in EXPERIMENTS[args.experiment]["runs"]]
    raise SystemExit("give --experiment or --runs")


def fail(problems, what):
    for p in problems:
        print("FAIL:", p, flush=True)
    if problems:
        raise SystemExit(f"{what}: {len(problems)} problems (README.md 2.8: stop and report)")
    log(f"{what}: OK")


# ---------------------------------------------------------------------------- one commit, one environment

def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def environment():
    """The code and environment the runs are made in (README.md 2.1: one commit, one environment)."""
    from importlib import metadata
    freeze = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    record = {"commit": git("rev-parse", "HEAD"), "code_trees": {d: git("rev-parse", f"HEAD:{d}") for d in CODE_DIRS},
              "python": sys.version.split()[0], "packages_sha256": hashlib.sha256("\n".join(freeze).encode()).hexdigest()}
    try:
        import torch
        import transformers
        from transformers.utils import import_utils
        record.update(torch=torch.__version__, transformers=transformers.__version__,
                      kernels={"causal_conv1d": import_utils.is_causal_conv1d_available(),
                               "flash_linear_attention": import_utils.is_flash_linear_attention_available()},
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError as error:
        record["import_error"] = str(error)
    return record, freeze


def check_environment(require_gpu=True):
    """Stop unless this job runs the recorded code in the recorded environment, with the kernels (and a GPU). The
    first job records them (environment.json, packages.txt)."""
    record, freeze = environment()
    problems = []
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no", "--", *CODE_DIRS],
                           capture_output=True, text=True, check=True).stdout.rstrip()
    if dirty:
        problems.append(f"uncommitted changes in the code (commit or revert them first):\n{dirty}")
    if "import_error" in record:
        problems.append(f"the eval's packages don't import: {record['import_error']}")
    elif not all(record["kernels"].values()):
        problems.append(f"the linear-attention kernels are missing ({record['kernels']}): install them "
                        f"(slurm/install_linear_attn_kernels.sh); Qwen3.5's answers differ without them")
    if require_gpu and not record.get("gpu"):
        problems.append("no GPU visible: run this as a GPU job")
    path = OUT / "environment.json"
    if path.is_file():
        first = json.loads(path.read_text())
        for key in ("code_trees", "python", "packages_sha256", "torch", "transformers"):
            if first.get(key) != record.get(key):
                problems.append(f"{key} differs from the first job's ({path}): {first.get(key)} there, "
                                f"{record.get(key)} here. Every run is made in one environment at one commit")
    elif not problems:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**record, "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
                                    "host": socket.gethostname()}, indent=1))
        (OUT / "packages.txt").write_text("\n".join(freeze) + "\n")
        log(f"recorded this environment in {path}")
    fail(problems, "environment")
    log(f"commit {record['commit'][:10]}, code trees {record['code_trees']}, torch {record.get('torch')}, "
        f"transformers {record.get('transformers')}, GPU {record.get('gpu')}")
    return record


# ---------------------------------------------------------------------------- inputs

GOLD_TWINS = env_path("DEF_GOLD_TWINS", "results/zeroshot/vsibench/gold_sheet_relations_full")  # experiment 2's runs
GOLD_TWIN_FILES = {"A": "qwen3_5_2B_A_video", "B": "qwen3_5_2B_B_gold_csv", "C": "qwen3_5_2B_C_gold_relations_csv",
                   "D": "qwen3_5_2B_D_gold_csv_no_video", "E": "qwen3_5_2B_E_gold_relations_csv_no_video"}


def extra_ids_note(extra):
    """What to do about predictions of questions a run should not have: drop_excluded.py if they are the excluded
    scenes' (runs made before the exclusion), else stop and report."""
    if extra and set(extra) <= set(excluded_ids()):
        return ("they are the excluded scenes' questions (README.md 2.3): run "
                "experiments/definitive_experiments/drop_excluded.py first")
    return "stop and report"


def check_exclusion(questions):
    """README.md 2.3, on test.jsonl's questions: the excluded scenes are VSI-Bench's and their questions are
    excluded_scenes.json's; analysed_ids.txt is every other question; computing_ids.txt is the analysed questions of
    the three computing tasks; no id list a run reads names an excluded question."""
    problems = []
    key = lambda q: f"{q['dataset']}/{q['scene_name']}"  # noqa: E731
    excluded = excluded_scenes()
    unknown = sorted(set(excluded) - {key(q) for q in questions})
    if unknown:
        problems.append(f"{EXCLUDED_SCENES.name} names scenes that are not in test.jsonl: {unknown}")
    theirs = sorted(int(q["id"]) for q in questions if key(q) in excluded)
    if theirs != excluded_ids():
        problems.append(f"{EXCLUDED_SCENES.name}: its questions {excluded_ids()} are not its scenes' {theirs}")
    analysed = sorted(int(q["id"]) for q in questions if key(q) not in excluded)
    if analysed_ids() != analysed or len(analysed) != N_ANALYSED:
        problems.append(f"{ANALYSED_IDS.name} ({len(analysed_ids())} ids) is not test.jsonl without the excluded scenes "
                        f"({len(analysed)} questions; {N_ANALYSED} expected)")
    computing = sorted(int(q["id"]) for q in questions if key(q) not in excluded
                       and q["question_type"] in COMPUTING_TYPES)
    if read_ids(COMPUTING_IDS) != computing:
        problems.append(f"{COMPUTING_IDS.name} is not the analysed questions of the computing tasks "
                        f"({len(computing)})")
    for path in (COMPUTING_SMOKE_IDS, SMOKE_IDS, PROMPT_IDS):
        named = sorted(set(read_ids(path)) & set(theirs))
        if named:
            problems.append(f"{path} names excluded questions {named}")
    return problems


def twin_problems():
    """Experiment 2's five runs (experiment 3's gold twins), each answering exactly the analysed questions once."""
    problems, expected = [], set(analysed_ids())
    for c, stem in GOLD_TWIN_FILES.items():
        path = GOLD_TWINS / f"{stem}.jsonl"
        if not path.is_file():
            problems.append(f"experiment 2's run {c} is not in {GOLD_TWINS} ({path.name})")
            continue
        have, twice = answered(path)
        if twice or have != expected:
            problems.append(f"{path}: {len(expected - have)} analysed questions missing, {len(have - expected)} not "
                            f"analysed, {twice} answered twice; {extra_ids_note(have - expected)}")
    return problems


def check_inputs(runs, experiment=None):
    """README.md 2.3-2.5 and 2.8: the inputs of these runs, with their hashes and counts (experiment 3's analysis
    also reads the gold sheets and experiment 2's five runs, its gold twins)."""
    problems = []
    if experiment == "3":
        problems += twin_problems()
    if sha256(VSI / "test.jsonl") != TEST_JSONL_SHA:
        problems.append(f"{VSI / 'test.jsonl'}: SHA-256 {sha256(VSI / 'test.jsonl')}, not {TEST_JSONL_SHA}")
    questions = read_jsonl(VSI / "test.jsonl")
    scenes = sorted({(q["dataset"], q["scene_name"]) for q in questions})
    if len(questions) != N_QUESTIONS or len(scenes) != N_SCENES:
        problems.append(f"test.jsonl has {len(questions)} questions on {len(scenes)} scenes")
    problems += check_exclusion(questions)
    scenes = [(d, s) for d, s in scenes if f"{d}/{s}" not in excluded_scenes()]  # the analysed scenes' files
    if len(scenes) != N_ANALYSED_SCENES:
        problems.append(f"{len(scenes)} analysed scenes, not {N_ANALYSED_SCENES}")
    videos = [f"{d}/{s}.mp4" for d, s in scenes if not (VSI / d / f"{s}.mp4").is_file()]
    if videos:
        problems.append(f"{len(videos)} videos missing in {VSI}, e.g. {videos[:3]}")
    vggt = [f"{d}/{s}" for d, s in scenes if not all((VGGT_ROOT / d / s / f).is_file()
                                                    for f in ("frame_indices.npy", "meta.json"))]
    if vggt:
        problems.append(f"{len(vggt)} scenes without frame_indices.npy or meta.json in {VGGT_ROOT}, e.g. {vggt[:3]}")
    else:
        no_fps = [f"{d}/{s}" for d, s in scenes if "video_fps" not in json.loads((VGGT_ROOT / d / s / "meta.json")
                                                                                .read_text())]
        if no_fps:
            problems.append(f"{len(no_fps)} meta.json without video_fps, e.g. {no_fps[:3]}")
    debiased = VSI / "test_debiased.parquet"
    if not debiased.is_file():
        problems.append(f"no {debiased} (the debiased overall, README.md 2.7)")
    else:
        import pandas as pd
        n = len(pd.read_parquet(debiased, columns=["id"]))
        if n != N_DEBIASED:
            problems.append(f"{debiased} has {n} questions, not {N_DEBIASED}")
    used = {r.id_file() for r in runs} | {r.id_file(smoke=True) for r in runs}
    for path, digest in ID_FILES.items():
        if path in used and sha256(path) != digest:
            problems.append(f"{path}: SHA-256 {sha256(path)}, not {digest}")
    if any(r.gold for r in runs) or experiment == "3":
        problems += check_gold_root()
    if any(r.pipeline for r in runs):
        problems += check_pipeline_root()
    for model in sorted({r.model for r in runs}):
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(MODELS[model], local_files_only=True)
        except Exception as error:  # noqa: BLE001
            problems.append(f"{MODELS[model]} is not in the Hugging Face cache ({type(error).__name__}): "
                            f"`hf download {MODELS[model]}` with network access first")
    log(f"test.jsonl {len(questions)} questions; analysed: {len(analysed_ids())} questions on {len(scenes)} scenes "
        f"({len(excluded_scenes())} excluded, README.md 2.3); videos and VGGT frames: "
        f"{len(scenes) - len({v[:-4] for v in videos} | set(vggt))} analysed scenes complete")
    fail(problems, "inputs")


def check_gold_root():
    """The gold build (README.md 2.4): index.csv and every objects.csv by their SHA-256. Built first if missing."""
    sys.path.insert(0, str(GOLD_DIR))
    import build_gold_sheets
    if not (GOLD_ROOT / "index.csv").is_file():
        log(f"no gold sheets in {GOLD_ROOT}: building them (build_gold_sheets.py, CPU)")
        status = subprocess.run([sys.executable, str(GOLD_DIR / "build_gold_sheets.py"), "--questions",
                                 str(VSI / "test.jsonl"), "--prompts", str(GOLD_DIR / "prompts_full.jsonl"),
                                 "--out", str(GOLD_ROOT)], cwd=REPO,
                                env={**os.environ, "PYTHONPATH": str(REPO / "src")})
        if status.returncode:
            return [f"build_gold_sheets.py failed ({status.returncode})"]
    problems = []
    if sha256(GOLD_ROOT / "index.csv") != GOLD_INDEX_SHA:
        problems.append(f"{GOLD_ROOT}/index.csv: SHA-256 {sha256(GOLD_ROOT / 'index.csv')}, not {GOLD_INDEX_SHA}")
    digest = build_gold_sheets.sheets_digest(GOLD_ROOT)
    if digest != GOLD_OBJECTS_SHA:
        problems.append(f"{GOLD_ROOT}: objects.csv digest {digest}, not {GOLD_OBJECTS_SHA}")
    if not problems:
        log(f"gold sheets {GOLD_ROOT}: index.csv and objects.csv as registered")
    return problems


def check_pipeline_root():
    """pipeline_v4's root (build_pipeline_v4.py): finished, with exactly the 5,125 analysed questions (README.md 2.3),
    and unchanged since the first run that used it (pipeline_v4_root.json records its hashes)."""
    done = PIPE_ROOT / "BUILD_DONE.json"
    if not done.is_file():
        return [f"pipeline_v4 is not built in {PIPE_ROOT} (no BUILD_DONE.json): run build_pipeline_v4.sh first"]
    build = json.loads(done.read_text())
    problems = []
    if build.get("axes") != "upright":
        problems.append(f"{PIPE_ROOT} was built with {build.get('axes')} axes, not upright")
    now = {"index_sha256": sha256(PIPE_ROOT / "index.csv"), "relations_sha256": sha256(PIPE_ROOT / "relations_v4.json"),
           "scales_sha256": sha256(PIPE_ROOT / "scales_v4.json")}
    for key, value in now.items():
        if build.get(key) != value:
            problems.append(f"{PIPE_ROOT}: {key} {value}, BUILD_DONE.json says {build.get(key)}")
    import csv
    with open(PIPE_ROOT / "index.csv", newline="") as f:
        ids = [int(r["id"]) for r in csv.DictReader(f)]  # rows, not lines: route-planning questions span several lines
    expected = set(analysed_ids())
    if len(ids) != len(set(ids)) or set(ids) != expected:
        problems.append(f"{PIPE_ROOT}/index.csv has {len(ids)} rows: {len(expected - set(ids))} analysed questions "
                        f"missing, {len(set(ids) - expected)} not analysed (README.md 2.3), "
                        f"{len(ids) - len(set(ids))} twice")
    record = OUT / "pipeline_v4_root.json"
    if record.is_file():
        first = json.loads(record.read_text())
        if {k: first.get(k) for k in now} != now:
            problems.append(f"{PIPE_ROOT} changed since the first run used it ({record}): every pipeline run reads "
                            f"the same build")
    elif not problems:
        OUT.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({**now, "root": str(PIPE_ROOT), "build": build}, indent=1))
        if (PIPE_ROOT / "build_report.md").is_file():  # committed with the runs (the root itself is not)
            shutil.copy(PIPE_ROOT / "build_report.md", OUT / "pipeline_v4_build_report.md")
    if not problems:
        log(f"pipeline_v4 sheets {PIPE_ROOT}: index.csv {now['index_sha256'][:12]}…, relations "
            f"{now['relations_sha256'][:12]}…, {build.get('empty_sheets')} empty sheets, "
            f"{len(build.get('scenes_without_floor', []))} scenes without a floor plane")
    return problems


def check_roots(runs):
    """The sheet roots these runs read, by their hashes, before any of them runs (also when only some steps run)."""
    problems = (check_gold_root() if any(r.gold for r in runs) else []) + \
        (check_pipeline_root() if any(r.pipeline for r in runs) else [])
    fail(problems, "sheet roots")


# ---------------------------------------------------------------------------- tests

ALLOWED_SKIPS = {  # test classes that may skip: they read data these experiments don't use
    "RealSheets": "data/scene_sheets_75 (the 75-scene sheets) is not needed by the definitive runs",
}
TEST_SUITES = {  # label: a test module, or ("discover", start folder); each suite in a process of its own
    "scene sheets": "mvp.benchmarks.tests.test_scene_sheet",
    "compare_runs": "mvp.reporting.tests.test_compare_runs",
    "definitive": ("discover", "experiments/definitive_experiments"),
    "cot variants": "mvp.benchmarks.tests.test_cot_variants",
    "concise-math-cot": ("discover", "experiments/2026-11-25-concise-math-cot"),
}


def child_unittest(argv):
    """`_unittest <module> | _unittest discover <folder>`: run the tests, the runner's report on stderr, then one JSON
    line on stdout: tests run, failures, errors and skips (test id, reason)."""
    import unittest
    loader = unittest.TestLoader()
    suite = (loader.discover(argv[1], pattern="test_*.py", top_level_dir=argv[1]) if argv[0] == "discover"
             else loader.loadTestsFromName(argv[0]))
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    print(json.dumps({"ran": result.testsRun, "failures": [t.id() for t, _ in result.failures],
                      "errors": [t.id() for t, _ in result.errors],
                      "skipped": [[t.id(), why] for t, why in result.skipped]}))


def run_tests(experiment):
    """The unit tests of the code the experiment's runs use. Fails on any failure or error, or on a skip outside
    ALLOWED_SKIPS (e.g. the chat-template test, which needs the Qwen3.5-2B snapshot in the cache)."""
    suites = ["scene sheets", "compare_runs", "definitive"] + (["cot variants", "concise-math-cot"]
                                                               if experiment == "5" else [])
    problems = []
    for label in suites:
        spec = TEST_SUITES[label]
        args = list(spec) if isinstance(spec, tuple) else [spec]
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "_unittest", *args], cwd=REPO,
                                capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
        try:
            report = json.loads(result.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            print(result.stderr[-6000:])
            problems.append(f"{label}: the tests did not run")
            continue
        bad = [(t, why) for t, why in report["skipped"] if not any(f".{c}." in f".{t}." for c in ALLOWED_SKIPS)]
        allowed = len(report["skipped"]) - len(bad)
        log(f"{label}: {report['ran']} tests, {len(report['failures'])} failed, {len(report['errors'])} errors, "
            f"{len(report['skipped'])} skipped" + (f" ({allowed} allowed: data not needed here)" if allowed else ""))
        if report["failures"] or report["errors"]:
            print(result.stderr[-6000:])
            problems.append(f"{label}: failed {report['failures'] + report['errors']}")
        problems += [f"{t} skipped: {why}" for t, why in bad]
    fail(problems, f"tests of experiment {experiment}")


# ---------------------------------------------------------------------------- render check

def eval_namespace(run):
    """The options mvp.eval.vsibench.prompt_parts reads, as the eval sets them for this run."""
    return argparse.Namespace(sheets=run.source is not None, sheet_source=run.source, sheet_format=run.fmt if
                              run.source else None, cameras=run.cameras, sheets_root=str(run.root or GOLD_ROOT),
                              vggt_root=str(VGGT_ROOT), time_unit="seconds", visibility="auto",
                              step_order="move-turn", object_directions="floor", metric_scale=run.metric_scale,
                              layout="sit", reasoning=run.reasoning, no_video=run.no_video)


def vlm_timestamps(scene):
    """The video's '<t seconds>' labels for the 16 frames of --sampling uniform128 (one per pair), as Qwen's processor
    writes them (scene_sheet.frame_timestamps), from data/vggt alone."""
    import numpy as np
    from mvp.benchmarks import scene_sheet as ss
    indices = np.load(VGGT_ROOT / scene / "frame_indices.npy")[list(ss.VLM_FRAMES)].tolist()
    fps = json.loads((VGGT_ROOT / scene / "meta.json").read_text())["video_fps"]
    seconds = [i / fps for i in indices]
    pairs = [(seconds[i] + seconds[i + 1]) / 2 for i in range(0, len(seconds), 2)]
    return indices, [f"{t:.1f}" for t in pairs]


def render_check(runs):
    """Every run's prompt text for every question it answers, as the eval writes it (mvp.eval.vsibench.prompt_parts),
    without a model or the video: fails on any question that does not render. For pipeline sheets also: the sheet's
    frames are the video's, its visible times are the video's labels, its texts say metres (and never relative
    units), the cameras or the narrative are there when asked for. Prints per run the questions rendered, with
    relations and with an empty sheet, and the sheet text's length."""
    import numpy as np
    from mvp.benchmarks import scene_sheet as ss
    from mvp.eval import vsibench as ev
    docs = {int(q["id"]): q for q in read_jsonl(VSI / "test.jsonl")}
    problems = []
    for run in runs:
        ns, ids = eval_namespace(run), run.expected_ids()
        n = with_relations = empty = 0
        lengths, started = [], time.time()
        if run.source:
            index = ss.load_index(Path(run.root))
            missing = [q for q in ids if q not in index]
            if missing:
                problems.append(f"{run.name}: {len(missing)} questions not in {run.root}/index.csv")
        for q in ids:
            d = {**docs[q], "id": q}
            try:
                pre, post = ev.prompt_parts(d, ns)
            except Exception as error:  # noqa: BLE001 - every failure is listed
                problems.append(f"{run.name} question {q}: {type(error).__name__}: {error}")
                continue
            n += 1
            if not run.source:
                continue
            sheet = ss.render_scene(q, run.source, run.fmt, run.cameras, Path(run.root), VGGT_ROOT,
                                    metric_scale=run.metric_scale)
            lengths.append(len(sheet))
            if sheet not in post:
                problems.append(f"{run.name} question {q}: the sheet is not in the prompt")
            if run.source == "gold_relations":
                with_relations += bool(ss.relations(q, Path(run.root)))
            if run.source == "pipeline_relations":
                with_relations += bool(ss.pipeline_relations(q, Path(run.root)))
            if ss.EMPTY in sheet:
                empty += 1
            if run.pipeline:
                scene = f"{d['dataset']}/{d['scene_name']}"
                indices, labels = vlm_timestamps(scene)
                frames = ss.folder_frames(ss.camera_folder(q, Path(run.root)))
                if list(frames.vlm_video_frames) != indices:
                    problems.append(f"{run.name} question {q}: the sheet's frames {frames.vlm_video_frames} are not "
                                    f"the video's {indices}")
                objects = ss.load_objects(q, "pipeline", Path(run.root), vggt_root=VGGT_ROOT)
                times = {t for o in objects for pair in ss.ranges_of(o["visible"]) for t in pair}
                if not times <= set(labels):
                    problems.append(f"{run.name} question {q}: visible times {sorted(times - set(labels))} are not "
                                    f"the video's labels")
                if "relative units" in sheet or "metres" not in sheet.split("\n", 1)[0]:
                    problems.append(f"{run.name} question {q}: the sheet does not say metres")
                if run.cameras and ("Camera sheet" if run.fmt != "text" else "Camera path") not in sheet:
                    problems.append(f"{run.name} question {q}: no cameras")
                if run.cameras and run.fmt == "text" and objects and " units " in sheet:
                    problems.append(f"{run.name} question {q}: the camera path is not in metres")
                if run.fmt == "narrative" and "Scene walkthrough" not in sheet:
                    problems.append(f"{run.name} question {q}: no narrative")
        line = f"{run.name} ({run.what}): {n} of {len(ids)} questions render"
        if lengths:
            line += (f"; sheet text median {int(np.median(lengths))} characters, max {max(lengths)}; "
                     f"{empty} empty sheets")
        if run.source in ("gold_relations", "pipeline_relations"):
            line += f"; {with_relations} with relations"
        log(line + f" ({time.time() - started:.0f} s)")
        if n != len(ids):
            problems.append(f"{run.name}: {len(ids) - n} questions did not render")
    fail(problems[:50] + ([f"... and {len(problems) - 50} more"] if len(problems) > 50 else []), "render check")


# ---------------------------------------------------------------------------- prompt check

HEADER = re.compile(r"^===== question (\d+) \((\S+)\), (\S+), video fps (\S+), frames (\[.*\])$", re.M)
TEXT_HEADER = re.compile(r"^===== question (\d+) \((\S+)\), no video$", re.M)
LABEL = re.compile(r"<(\d+(?:\.\d+)?) seconds>")
FRAME_TOKENS = re.compile(r"<\|video_pad\|> x (\d+)")


def cot_steps():
    """The CoT steps quoted in experiments/2026-11-19-structured-cot/cot_prompt.md (generated at 6642c48)."""
    text = (REPO / "experiments/2026-11-19-structured-cot/cot_prompt.md").read_text()
    return [line[2:].strip() for line in text.splitlines() if line.startswith("> ")]


def check_prompt_text(run, text):
    """Problems in --print-prompt's output for this run (empty: all good): per question, the video's labels and frames
    are the uniform128 frames' (from data/vggt), the text after the video is the eval's prompt_parts, the pipeline
    sheets' prompt is scene_sheet.build_sheet_prompt's whole, their visible times are the labels, and the CoT text is
    cot_prompt.md's."""
    from mvp.benchmarks import scene_sheet as ss
    from mvp.eval import vsibench as ev
    docs = {int(q["id"]): q for q in read_jsonl(VSI / "test.jsonl")}
    heads = list((TEXT_HEADER if run.no_video else HEADER).finditer(text))
    if not heads:
        return [f"{run.name}: no '===== question' blocks in the output"]
    problems, ns = [], eval_namespace(run)
    for head, nxt in zip(heads, heads[1:] + [None]):
        q = int(head.group(1))
        block = text[head.end():nxt.start() if nxt else len(text)].strip("\n")
        d = {**docs[q], "id": q}
        scene = f"{d['dataset']}/{d['scene_name']}"
        pre, post = ev.prompt_parts(d, ns)
        where = f"{run.name} question {q}"
        if run.no_video:
            if block != ss.TEXT_CHAT.format(system=ss.SYSTEM_PROMPT, text=pre + post).strip("\n"):
                problems.append(f"{where}: the prompt is not the sheet and the question alone")
            if LABEL.search(block) or "<|vision_start|>" in block:
                problems.append(f"{where}: a video in a --no-video prompt")
        else:
            indices, labels = vlm_timestamps(scene)
            if json.loads(head.group(5)) != indices:
                problems.append(f"{where}: frames {head.group(5)}, not uniform128's {indices}")
            if LABEL.findall(block) != labels[::1]:
                problems.append(f"{where}: labels {LABEL.findall(block)}, not {labels}")
            if not block.endswith("<|vision_end|>" + post + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>"):
                problems.append(f"{where}: the text after the video is not the eval's prompt")
            log(f"{where}: labels {LABEL.findall(block)}; fps {head.group(4)}")
        if run.pipeline:
            tokens = FRAME_TOKENS.search(block)
            expected = ss.build_sheet_prompt(q, run.source, run.fmt, Path(run.root), VGGT_ROOT,
                                             frame_tokens=tokens.group(1) if tokens else None, cameras=run.cameras,
                                             reasoning=run.reasoning, metric_scale=run.metric_scale,
                                             video=not run.no_video)
            if block != expected.strip("\n"):
                problems.append(f"{where}: the prompt is not scene_sheet.build_sheet_prompt's")
            objects = ss.load_objects(q, "pipeline", Path(run.root), vggt_root=VGGT_ROOT)
            times = {t for o in objects for pair in ss.ranges_of(o["visible"]) for t in pair}
            if not times <= set(vlm_timestamps(scene)[1]):
                problems.append(f"{where}: visible times {sorted(times)} not among the video's labels")
        if run.reasoning == "cot":
            steps = cot_steps()
            if not any(step in post for step in steps):
                problems.append(f"{where}: the CoT steps are not cot_prompt.md's")
    return problems


def prompt_check(runs):
    """--print-prompt (no weights) on prompt_check_ids.txt for each run, then check_prompt_text."""
    problems = []
    out_dir = SMOKE / "prompts"
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        if run.reasoning.startswith("cot_"):
            log(f"{run.name}: its prompts are printed by the smoke test (computing questions only)")
            continue
        path = out_dir / f"{run.tag}.txt"
        cmd = [sys.executable, "-m", "mvp.eval.vsibench", *run.eval_args(ids=PROMPT_IDS), "--print-prompt", "4"]
        log("$ " + " ".join(cmd))
        with open(path, "w") as f:
            status = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, cwd=REPO,
                                    env={**os.environ, "PYTHONPATH": str(REPO / "src")})
        if status.returncode:
            problems.append(f"{run.name}: --print-prompt failed: {status.stderr[-1500:]}")
            continue
        found = check_prompt_text(run, path.read_text())
        log(f"{run.name}: {'OK' if not found else str(len(found)) + ' problems'} ({path})")
        problems += found
    fail(problems, "prompt check")


# ---------------------------------------------------------------------------- locks

LOCKS = OUT / "locks"
_HELD = set()


def lock_path(run, smoke=False):
    return LOCKS / f"{'smoke_' if smoke else ''}{run.tag}.lock"


def owner_record():
    return {"host": socket.gethostname(), "pid": os.getpid(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "started": datetime.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv}


def stale(owner):
    """Whether a lock's owner is gone: the same host and its process is dead, or a Slurm job squeue doesn't list."""
    if owner.get("host") == socket.gethostname():
        try:
            os.kill(int(owner["pid"]), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        return False
    if owner.get("slurm_job") and shutil.which("squeue"):
        listed = subprocess.run(["squeue", "-h", "-j", str(owner["slurm_job"])], capture_output=True, text=True)
        return listed.returncode == 0 and not listed.stdout.strip()
    return False


def acquire(path):
    """Take the lock (a folder) if it is free or stale. Returns None if taken, else the owner who holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            path.mkdir()
        except FileExistsError:
            try:
                owner = json.loads((path / "owner.json").read_text())
            except (OSError, ValueError):
                owner = {}
            if owner and stale(owner):
                log(f"taking over the stale lock {path} (owner {owner.get('host')} pid {owner.get('pid')} job "
                    f"{owner.get('slurm_job')} is gone)")
                shutil.rmtree(path, ignore_errors=True)
                continue
            return owner or {"host": "?", "note": "being created"}
        (path / "owner.json").write_text(json.dumps(owner_record(), indent=1))
        _HELD.add(path)
        return None
    return {"host": "?"}


def release(path):
    shutil.rmtree(path, ignore_errors=True)
    _HELD.discard(path)


def release_all(*_):
    for path in list(_HELD):
        release(path)
    if _:
        raise SystemExit(f"stopped by signal {_[0]}")


# ---------------------------------------------------------------------------- one run

def answered(path):
    """(the question ids a prediction file answers, how many lines answer one twice). A last line that is not whole
    JSON (being written, or cut off by a kill) is not counted; repair_last_line moves it aside under the lock."""
    if not Path(path).is_file():
        return set(), 0
    lines = Path(path).read_bytes().split(b"\n")
    ids = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            ids.append(int(json.loads(line)["id"]))
        except ValueError:
            if i < len(lines) - 2 or (i == len(lines) - 2 and lines[-1]):
                raise SystemExit(f"{path}: line {i + 1} is not JSON (not the last line): stop and report")
    return set(ids), len(ids) - len(set(ids))


def repair_last_line(path):
    """Move a last line that is not whole JSON (a kill while writing) to <path>.cut-<time>, so the eval can resume."""
    path = Path(path)
    if not path.is_file():
        return
    data = path.read_bytes()
    body = data.rstrip(b"\n")
    start = body.rfind(b"\n") + 1
    last = body[start:]
    if not last:
        return
    try:
        json.loads(last)
    except ValueError:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        Path(f"{path}.cut-{stamp}").write_bytes(data[start:])
        path.write_bytes(data[:start])
        log(f"{path}: its last line was cut off; moved to {path}.cut-{stamp}, the run resumes before it")
        return
    if not data.endswith(b"\n"):  # a whole answer without its newline: the next one must not join it
        with open(path, "ab") as f:
            f.write(b"\n")


def log_event(entry):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "run_log.jsonl", "a") as f:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
                            "slurm_job": os.environ.get("SLURM_JOB_ID"), **entry}) + "\n")


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        return None


def run_eval(run, smoke=False):
    """The eval for one run, in a child process that reports its peak GPU memory. Returns (status, seconds, peak GB)."""
    out = run.out(smoke)
    out.parent.mkdir(parents=True, exist_ok=True)
    peak_file = out.with_suffix(".peak.json")
    peak_file.unlink(missing_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "_eval", "--peak-file", str(peak_file), "--",
           *run.eval_args(smoke), "--out", str(out)]
    log("$ python -m mvp.eval.vsibench " + " ".join(cmd[cmd.index("--") + 1:]))
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(logs / f"{'smoke_' if smoke else ''}{run.tag}.log", "a") as f:
        f.write(f"===== {datetime.datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REPO,
                                env={**os.environ, "PYTHONPATH": str(REPO / "src")})
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)
        status = proc.wait()
    peak = json.loads(peak_file.read_text())["peak_gb"] if peak_file.is_file() else None
    peak_file.unlink(missing_ok=True)
    return status, time.time() - started, peak


def make_run(run, smoke=False):
    """Run one run unless its file already answers every question; under its lock. Returns "done", "ran" or the
    owner of the lock that holds it."""
    out, expected = run.out(smoke), set(run.expected_ids(smoke))
    have, twice = answered(out)
    if have == expected and not twice:
        log(f"{run.name}{' smoke' if smoke else ''}: all {len(expected)} questions answered already ({out}); skipped")
        return "done"
    path = lock_path(run, smoke)
    owner = acquire(path)
    if owner is not None:
        return owner
    try:
        repair_last_line(out)
        have, twice = answered(out)
        if twice:
            raise SystemExit(f"{out} answers {twice} questions twice: two jobs wrote it; stop and report")
        if have - expected:
            raise SystemExit(f"{out} answers {len(have - expected)} questions that are not this run's: "
                             f"{extra_ids_note(have - expected)}")
        if have == expected:
            log(f"{run.name}: finished by another job meanwhile")
            return "done"
        before = len(have)
        log(f"{run.name}{' smoke' if smoke else ''} ({run.what}): {before} of {len(expected)} answered, "
            f"{len(expected) - before} to go")
        entry = {"run": run.name, "tag": run.tag, "smoke": smoke, "commit": git("rev-parse", "HEAD"),
                 "gpu": gpu_name(), "answered_before": before, "expected": len(expected),
                 "eval_args": run.eval_args(smoke)}
        log_event({**entry, "event": "start"})
        status, seconds, peak = run_eval(run, smoke)
        have, twice = answered(out)
        done = have == expected and not twice
        log_event({**entry, "event": "done" if done else "failed", "status": status, "answered_after": len(have),
                   "seconds": round(seconds, 1), "peak_gpu_gb": peak,
                   "seconds_per_new_question": round(seconds / max(1, len(have) - before), 2)})
        log(f"{run.name}{' smoke' if smoke else ''}: {len(have)} of {len(expected)} questions answered "
            f"({len(have) - before} new) in {seconds / 60:.1f} min"
            + (f", peak GPU memory {peak:.1f} GB" if peak else ""))
        if not done:
            raise SystemExit(f"{run.name}: the eval exited with {status} and {len(expected) - len(have)} questions "
                             f"unanswered; run the script again to resume")
        return "ran"
    finally:
        release(path)


def make_runs(runs, smoke=False, wait=True):
    """make_run for each run; a run locked by another job is left for last, then waited for."""
    deferred = {}
    for run in runs:
        result = make_run(run, smoke)
        if isinstance(result, dict):
            log(f"{run.name}: another job is running it ({result.get('host')}, pid {result.get('pid')}, Slurm job "
                f"{result.get('slurm_job')}, since {result.get('started')}); doing the others first")
            deferred[run.name] = run
    waited = 0
    while deferred:
        if not wait:
            raise SystemExit(f"left to other jobs: {sorted(deferred)} (--no-wait)")
        for name, run in list(deferred.items()):
            result = make_run(run, smoke)
            if not isinstance(result, dict):
                del deferred[name]
        if deferred:
            if waited % 600 == 0:
                log(f"waiting for other jobs to finish {sorted(deferred)}")
            time.sleep(WAIT_SECONDS)
            waited += WAIT_SECONDS


# ---------------------------------------------------------------------------- smoke test

ANSWER_LINE = re.compile(r"^[\s*#>_-]*answer\s*\**\s*:", re.I | re.M)


def smoke(experiment, wait=True):
    """README.md 2.8's smoke test: each smoke run on its 20 questions (2 per type; F1 on the 6 computing ones), every
    question answered and 90% parsed; sheets lengthen the prompt, --no-video has no frames and a shorter prompt; CoT
    reply lengths; F1's prompts and replies printed, each with an "Answer:" line. Then each model's revision."""
    import pandas as pd
    from mvp.benchmarks.vsibench import parsed
    names = EXPERIMENTS[experiment]["smoke"]
    runs = [RUNS[n] for n in names]
    make_runs(runs, smoke=True, wait=wait)
    problems, tables = [], {}
    for run in runs:
        df = pd.read_json(run.out(True), lines=True)
        tables[run.name] = df
        ok = sum(parsed(r, r["prediction"], True) for _, r in df.iterrows())
        expected = run.expected_ids(True)
        log(f"{run.name} smoke: {len(df)} answers, {ok} parsed, mean prompt tokens {df['n_prompt_tokens'].mean():.0f}, "
            f"reply tokens median {df['n_new_tokens'].median():.0f} / p90 {df['n_new_tokens'].quantile(0.9):.0f}, "
            f"{df['hit_token_limit'].mean():.0%} cut off")
        if sorted(df["id"]) != expected:
            problems.append(f"{run.name}: answered {len(df)} questions, expected {len(expected)}")
        if ok < 0.9 * len(df):
            problems.append(f"{run.name}: only {ok} of {len(df)} answers parsed")
        if run.no_video and not (df["n_frames"] == 0).all():
            problems.append(f"{run.name}: a --no-video answer with frames")
    video = tables.get("R1")
    for run in runs:
        df = tables[run.name]
        if run.source and not run.no_video and video is not None and run.ids is None:
            extra = (df.set_index("id")["n_prompt_tokens"] - video.set_index("id")["n_prompt_tokens"]).mean()
            log(f"{run.name}: the sheet adds {extra:.0f} prompt tokens on average")
            if extra <= 0:
                problems.append(f"{run.name}: its prompts are not longer than R1's: was the sheet added?")
        if run.no_video:
            twin = {"R12": "R9", "R13": "R11"}.get(run.name)
            if twin in tables and not (df.set_index("id")["n_prompt_tokens"]
                                       < tables[twin].set_index("id")["n_prompt_tokens"]).all():
                problems.append(f"{run.name}: a prompt without the video is not shorter than {twin}'s")
    if "R17" in tables:
        from mvp.eval import vsibench as ev
        docs = {int(q["id"]): q for q in read_jsonl(VSI / "test.jsonl")}
        for _, r in tables["R17"].iterrows():
            pre, post = ev.prompt_parts({**docs[int(r["id"])], "id": int(r["id"])}, eval_namespace(RUNS["R17"]))
            print(f"===== R17 question {r['id']} ({r['question_type']}), truth {r['ground_truth']}, score "
                  f"{r['score']:.2f}\n----- prompt (after the video)\n{pre}{post}\n----- reply\n{r['prediction']}\n")
            if not ANSWER_LINE.search(r["prediction"]):
                problems.append(f"R17 question {r['id']}: no 'Answer:' line")
    for model in sorted({run.model for run in runs}):
        problems += record_revision(model)
    fail(problems, f"smoke test of experiment {experiment}")


def record_revision(model):
    """model_revision_<model>.txt (cluster_checks.record_revision); a revision already recorded must be the same."""
    from huggingface_hub import snapshot_download
    path = OUT / f"model_revision_qwen3_5_{model}.txt"
    revision = Path(snapshot_download(MODELS[model], local_files_only=True)).name
    if path.is_file():
        recorded = re.search(r"^revision: (\S+)$", path.read_text(), re.M).group(1)
        if recorded != revision:
            return [f"{MODELS[model]}: the cache's revision {revision} is not the one recorded in {path}, {recorded}"]
        log(f"{MODELS[model]}: revision {revision}, as recorded")
        return []
    sys.path.insert(0, str(FORMATS_DIR))
    import cluster_checks
    cluster_checks.record_revision(MODELS[model], str(path))
    return []


# ---------------------------------------------------------------------------- status

def status():
    events = read_jsonl(OUT / "run_log.jsonl") if (OUT / "run_log.jsonl").is_file() else []
    print(f"{'run':5} {'answered':>15}  {'measured (wall, GPU, peak memory)':40} what")
    for run in RUNS.values():
        have, twice = answered(run.out())
        expected = set(run.expected_ids())
        mine = [e for e in events if e.get("tag") == run.tag and not e.get("smoke") and e.get("event") == "done"]
        times = "; ".join(f"{e['seconds'] / 60:.0f} min for {e['answered_after'] - e['answered_before']} on "
                          f"{e.get('gpu')}" + (f", {e['peak_gpu_gb']:.1f} GB" if e.get("peak_gpu_gb") else "")
                          for e in mine)
        held = lock_path(run).is_dir()
        state = f"{len(have & expected)}/{len(expected)}" + (" DONE" if have == expected and not twice
                                                              else " RUNNING" if held else "")
        extra = have - expected
        print(f"{run.name:5} {state:>15}  {times[:40]:40} {run.what}" + (f" ({twice} twice!)" if twice else "")
              + (f" (+{len(extra)} questions not analysed: drop_excluded.py)" if extra else ""))
    for e in EXPERIMENTS.values():
        left = [r for r in e["runs"] if answered(RUNS[r].out())[0] != set(RUNS[r].expected_ids())]
        print(f"experiment {e['file'][0]} ({e['name']}): " + (f"runs left {left}" if left else "all runs done"))


# ---------------------------------------------------------------------------- main

def child_eval(argv):
    """`_eval --peak-file F -- <vsibench args>`: mvp.eval.vsibench in this process, then its peak GPU memory to F."""
    peak_file = argv[argv.index("--peak-file") + 1]
    sys.argv = ["mvp.eval.vsibench", *argv[argv.index("--") + 1:]]
    from mvp.eval import vsibench
    try:
        vsibench.main()
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                Path(peak_file).write_text(json.dumps({"peak_gb": torch.cuda.max_memory_allocated() / 1e9}))
        except ImportError:
            pass


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_eval":
        return child_eval(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "_unittest":
        return child_unittest(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["env", "inputs", "tests", "render-check", "prompt-check", "smoke", "run",
                                        "status", "list"])
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--no-wait", action="store_true", help="run: don't wait for runs another job holds")
    ap.add_argument("--no-gpu", action="store_true", help="env: don't require a GPU (checks on a CPU node)")
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, release_all)
    signal.signal(signal.SIGINT, release_all)
    os.chdir(REPO)
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    if args.command == "env":
        check_environment(require_gpu=not args.no_gpu)
    elif args.command == "status":
        status()
    elif args.command == "list":
        for run in RUNS.values():
            print(f"{run.name}: {run.what}\n  python -m mvp.eval.vsibench {' '.join(run.eval_args())} "
                  f"--out {run.out()}")
    elif args.command == "inputs":
        check_inputs(runs_of(args), args.experiment)
    elif args.command == "tests":
        if not args.experiment:
            raise SystemExit("tests: give --experiment")
        run_tests(args.experiment)
    elif args.command == "render-check":
        render_check(runs_of(args))
    elif args.command == "prompt-check":
        runs = [RUNS[r] for r in EXPERIMENTS[args.experiment]["prompts"]] if args.experiment and not args.runs \
            else runs_of(args)
        prompt_check(runs)
    elif args.command == "smoke":
        if not args.experiment:
            raise SystemExit("smoke: give --experiment")
        check_environment()
        check_roots([RUNS[r] for r in EXPERIMENTS[args.experiment]["smoke"]])
        smoke(args.experiment, wait=not args.no_wait)
    elif args.command == "run":
        check_environment()
        check_roots(runs_of(args))
        make_runs(runs_of(args), wait=not args.no_wait)
        status()


if __name__ == "__main__":
    try:
        main()
    finally:
        release_all()
