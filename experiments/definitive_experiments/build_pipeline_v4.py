"""pipeline_v4's sheets for the definitive experiments (README.md 2.5) on any scene list, in one sheets root.

pipeline_v4 is the registered method (experiments/2026-11-18-scene-sheet-formats/prereg_batch2_A.md: its detection,
tracking and post-processing, at 16 frames). Only how its sheet is written changes: upright axes in place of the first
camera's, `visible` ranges in place of first_seen and num_frames (the eval's renderer writes them from the frame
flags), and a preamble that says how the metres were estimated (the eval's --metric-scale sheet). The registered files
are run unchanged, as subprocesses or imported; nothing here edits them. Stages, each skipping what is done:

  trees    (login node: needs git)  two src trees: TRACK_COMMIT's src/ and openvocab-4D-main/ (the registered
           tracker; milestone4_video.py has changed since), and the sizing tree: TRACK_COMMIT's src/ with
           SIZING_COMMIT's scene_sheet_creator.py (pipeline_v3.py's own default tree crashes since the revamp)
  inputs   (CPU, numpy)  per scene, the 16 frames of subset:uniform16 (frames/, cameras.npz, adapter_report.json):
           from --adapted if it has the scene's adapter output, else made by adapt_vggt.py from the 128-frame export
           (--export); depth.npz cut to those frames from the dense depth (--dense-root); then each question's pipeline
           and gold sheet folder with its question.json, the prompts from prompts_full.jsonl (no spaCy), and index.csv
  gpu      (one GPU)  per scene, SAM 3 (facebook/sam3 at sam3_infer.SAM3_REV) on the 16 frames for every SAM 3 prompt of
           the scene's questions under the fixed_v2 prompt set, from score 0.2 (rerun_detection.run_sam3; prompts a
           finished run lacks are added, rerun_detection.merge_sam3); then the registered tracking, run "pipeline_v3"
           (rerun_detection: the prompts pooled, the tracker copy with det_score 0.4 and track scores, re-id on;
           track_many.py, --scenes-per-process scenes per process), into <work>/runs/pipeline_v3/ with DONE.json per
           scene, as rerun_detection_batch2_A.ipynb did on Colab
  sheets   (CPU)  1. the upright frame of each scene (src/mvp/openvocab_adapter/upright.py on its 16 frames' cameras and
           dense depth: z up from the fitted floor, the floor at z = 0, the origin below the first camera, y the way it
           faces; the cameras' up where no floor plane is found, listed in the report), and a copy of the run whose
           cameras.npz is in that frame. Tracking does not depend on the world frame (its masks are per pixel), and the
           sheets are computed from the cameras, so every row, box and camera of the sheets below is in upright axes
           2. the registered post-processing on that copy, unchanged: pipeline_v3.py (sheets with SIZING_COMMIT's
           sizing, the one-frame score filter, the point merge), dedup_sheets.py, trimmed_sheets.py
           3. relations_v4.py's build (the median scale, every pipeline sheet and camera in metres, the relations) with
           two substitutions for the upright axes, as README.md 2.5 says: heights along z for the room- and door-height
           scales (upright_height, in place of the cameras' mean down axis) and the relative direction on the (x, y)
           floor (upright_direction_word, in place of camera 0's x-z plane)
           4. each pipeline sheet's question.json says "axes": "upright" and "units": "metres" (scene_sheet.sheet_units),
           and the root gets build_report.md / .json: index.csv's SHA-256, the relations' and scales' files' SHA-256, a
           digest of every pipeline sheet, the number of empty sheets, the scenes without a floor plane, each scene's
           three scale estimates and their median; BUILD_DONE.json last. A finished root is never replaced unless
           --force

  python experiments/definitive_experiments/build_pipeline_v4.py trees                       # on the login node
  PYTHONPATH=src .venv-ov4d/bin/python experiments/definitive_experiments/build_pipeline_v4.py inputs
  PYTHONPATH=src .venv-ov4d/bin/python experiments/definitive_experiments/build_pipeline_v4.py gpu      # one GPU
  PYTHONPATH=src .venv/bin/python experiments/definitive_experiments/build_pipeline_v4.py sheets
  ... status                                                                                 # what is done

Every stage takes --scenes (default: the 287 VSI-Bench scenes the experiments analyse, every scene but the one in
excluded_scenes.json, README.md 2.3), --work and --out (README.md, "Running"). --axes camera0 leaves the cameras as they
are and the two substitutions out: the registered pipeline_v4 itself, for checks.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FORMATS_DIR = REPO / "experiments/2026-11-18-scene-sheet-formats"  # the registered pipeline_v4 code
ADAPTER = REPO / "src/mvp/openvocab_adapter"

TRACK_COMMIT = "b4135e7"  # "Add the code that makes pipeline_v3 and pipeline_v4's sheets, as pre-registered"
SIZING_COMMIT = "50fe543"  # rerun_detection.FROZEN["pipeline_v3"]["sizing_commit"]
CREATOR = "src/mvp/openvocab_adapter/scene_sheet_creator.py"
RUN = "pipeline_v3"  # rerun_detection.RUNS' frozen run: fixed_v2 prompts, tracking from score 0.4, track scores
LABEL = "subset-uniform16"
FRAMES = "subset:uniform16"
VLM_FRAMES = [int(i) for i in np.linspace(0, 127, 16, dtype=int)]  # scene_sheet.VLM_FRAMES
# The registered files (prereg_batch2_A.md, Files), checked before anything runs
REGISTERED = {
    "experiments/2026-11-18-scene-sheet-formats/explore_sheets.py": "2ee6d17214abab0acea31ebd71160880e51e7981f7cded4ae90c3eaaef10b4eb",
    "src/mvp/benchmarks/scene_scale.py": "4ed52ca3cc1e489a762bc4c43a181c58ff19f48f8b64b6caa3771b5c8fcb4d53",
    "experiments/2026-11-18-scene-sheet-formats/relations_v4.py": "5d31aea837af51a3fe7d99cc7f2999f42c079d198799a74a665ec3bc8466128c",
    "experiments/2026-11-18-scene-sheet-formats/trimmed_sheets.py": "821a87c8e5ba4208a4e9749b7c0d1f7c0446557f53f6f5f49f2a34e16a9c01e9",
    "experiments/2026-11-18-scene-sheet-formats/pipeline_v3.py": "90b4d7e6f635dd4fabe8bb9011fbd42d428bfaf3004027cfcd52e2cf5cedb933",
    "experiments/2026-11-18-scene-sheet-formats/merge_points.py": "8653826912a49c3f11f8f86409e48501d49a19a09674022f7f433635236f9386",
    "experiments/2026-11-18-scene-sheet-formats/dedup_sheets.py": "10356327c29aa7ce2d04338a3d0a4dfc6846be483f8b8a34ca965048afc9a7a2",
    "experiments/2026-11-18-scene-sheet-formats/rerun_detection.py": "9dbce506d6265ab5cd27b707c0b1fdfd3bedae94b990ff0a8fdbcc2e538093fb",
    "experiments/2026-11-18-scene-sheet-formats/track_many.py": "aa57e0e906df8b16cd4b7e61dea661a160ad380121ab6ee1a43c083b899f738c",
    # registered as 7342060c…; since 2026-11-29 its patch check reads the selected frames only (README.md 2.5)
    "src/mvp/openvocab_adapter/adapt_vggt.py": "f6159f0ff41ae5ad4a90a2a892a055cc02f541cc63b1165b812ce915c15a3393",
}
QUESTIONS = REPO / "data/raw/VSI-Bench/test.jsonl"
PROMPTS = REPO / "experiments/2026-11-19-gold-sheet-relations/prompts_full.jsonl"
INDEX_FIELDS = ["id", "scene", "question_type", "question", "options", "ground_truth", "prompts",
                "pipeline_sheet", "gold_sheet", "pipeline_ok", "gold_ok"]  # batch_inputs.py's (sheet_index.py's)
DEFAULTS = {"work": REPO / "tasks/openvocab_adapter/out_v4_work", "out": REPO / "tasks/openvocab_adapter/out_v4",
            "adapted": REPO / "tasks/openvocab_adapter/out", "export": REPO / "tasks/vggt_data/out",
            "dense_root": REPO / "data/vggt"}
RELATIONS_FILE, SCALES_FILE = "relations_v4.json", "scales_v4.json"  # relations_v4.py's
DOWN = np.array([0.0, 0.0, -1.0])  # gravity in upright axes


def log(message):
    print(f"[build_pipeline_v4 {time.strftime('%H:%M:%S')}] {message}", flush=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True))
    os.replace(tmp, path)


def scene_name(scene):
    return scene.replace("/", "__", 1)


def check_registered():
    """Stop unless the registered files are the ones prereg_batch2_A.md hashes."""
    wrong = [f for f, h in REGISTERED.items() if sha256(REPO / f) != h]
    if wrong:
        raise SystemExit(f"registered files changed (prereg_batch2_A.md, Files): {wrong}")


# ---------------------------------------------------------------------------- scenes and questions

def all_questions(questions=QUESTIONS):
    with open(questions) as f:
        return [json.loads(line) for line in f if line.strip()]


def excluded_scenes():
    """The scenes left out of every definitive experiment (excluded_scenes.json, README.md 2.3)."""
    return set(json.loads((HERE / "excluded_scenes.json").read_text())["scenes"])


def read_scenes(path, questions=QUESTIONS):
    """The scene list (<dataset>/<scene> per line), or every VSI-Bench scene but the excluded ones, sorted."""
    if path:
        scenes = [s for s in Path(path).read_text().split() if s]
        if len(set(scenes)) != len(scenes):
            raise SystemExit(f"{path} lists a scene twice")
        return scenes
    return sorted({f"{q['dataset']}/{q['scene_name']}" for q in all_questions(questions)} - excluded_scenes())


def index_rows(scenes, questions=QUESTIONS, prompts=PROMPTS):
    """index.csv's rows for the scenes' questions, sorted by id: the extractor's prompts (prompts_full.jsonl, the gold
    sheets' prompts) and the sheet folders they name (question_scene_sheet.folder_name)."""
    sys.path.insert(0, str(ADAPTER))
    import question_scene_sheet as qss
    by_id = {int(r["id"]): r for r in map(json.loads, Path(prompts).read_text().splitlines()) if r}
    wanted, rows = set(scenes), []
    for q in sorted(all_questions(questions), key=lambda q: int(q["id"])):
        scene = f"{q['dataset']}/{q['scene_name']}"
        if scene not in wanted:
            continue
        p = by_id[int(q["id"])]["prompts"]
        folder, name = qss.folder_name(p), scene_name(scene)
        rows.append({"id": int(q["id"]), "scene": scene, "question_type": q["question_type"],
                     "question": q["question"], "options": " | ".join(q.get("options") or []),
                     "ground_truth": q["ground_truth"], "prompts": ", ".join(p),
                     "pipeline_sheet": f"{name}/{LABEL}/sheets/{folder}", "gold_sheet": f"{name}/gold/sheets/{folder}",
                     "pipeline_ok": bool(p), "gold_ok": bool(p), "prompt_mode": by_id[int(q["id"])]["prompt_mode"]})
    return rows


def read_index(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------- trees

def git(*args, **kwargs):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, **kwargs).stdout


def make_trees(work):
    """<work>/code/track (TRACK_COMMIT's src/ and openvocab-4D-main/) and <work>/code/sizing (TRACK_COMMIT's src/ with
    SIZING_COMMIT's scene_sheet_creator.py). Kept once made (TREES.json written last)."""
    code = Path(work) / "code"
    record = code / "TREES.json"
    if record.is_file():
        log(f"code trees already made: {record}")
        return json.loads(record.read_text())
    if shutil.which("git") is None:
        raise SystemExit("no git here: run `build_pipeline_v4.py trees` (or build_pipeline_v4.sh trees) on the login "
                         "node first")
    shutil.rmtree(code, ignore_errors=True)
    track, sizing = code / "track", code / "sizing"
    for tree, paths in ((track, ["src", "openvocab-4D-main"]), (sizing, ["src"])):
        tree.mkdir(parents=True)
        subprocess.run(["tar", "-x", "-C", str(tree)], input=git("archive", TRACK_COMMIT, *paths), check=True)
    (sizing / CREATOR).write_bytes(git("show", f"{SIZING_COMMIT}:{CREATOR}"))
    vggt = REPO / "openvocab-4D-main" / "vggt"  # not in git: cloned by hpc/setup_env.sh, which also pip-installs it
    if vggt.is_dir() and not (track / "openvocab-4D-main" / "vggt").exists():
        os.symlink(vggt, track / "openvocab-4D-main" / "vggt")
    files = {"track": {f: sha256(track / f) for f in ("openvocab-4D-main/trackA/milestone4_video.py",
                                                      "src/mvp/openvocab_adapter/sam3_infer.py")},
             "sizing": {CREATOR: sha256(sizing / CREATOR)}}
    out = {"track_commit": TRACK_COMMIT, "sizing_commit": SIZING_COMMIT, "made_at": git("rev-parse", "HEAD",
                                                                                         text=True).strip(),
           "files": files, "track": str(track), "sizing": str(sizing / "src")}
    write_json(record, out)
    log(f"code trees in {code}")
    return out


def trees(work):
    record = Path(work) / "code" / "TREES.json"
    if not record.is_file():
        raise SystemExit(f"no code trees in {Path(work) / 'code'}: run `build_pipeline_v4.py trees` first (needs git)")
    return json.loads(record.read_text())


# ---------------------------------------------------------------------------- inputs

def adapter_ok(scene_dir, scene, dense_root):
    """Problems of an adapted 16-frame scene folder (empty: usable): the adapter's report for this scene and the VLM's
    16 frames, its checks passed, the dense depth, its frames and cameras, and the dense depth of the same
    reconstruction (frame_indices.npy at the selected frames are its source video frames)."""
    scene_dir = Path(scene_dir)
    report_path = scene_dir / "adapter_report.json"
    if not report_path.is_file():
        return ["no adapter_report.json"]
    report, problems = json.loads(report_path.read_text()), []
    if report.get("scene") != scene:
        problems.append(f"the report is of {report.get('scene')}")
    if report.get("selected_frames") != VLM_FRAMES:
        problems.append(f"frames {report.get('selected_frames')}, not subset:uniform16's")
    if report.get("depth_source") != "dense":
        problems.append(f"depth from {report.get('depth_source')!r}, not the dense depth (no patch-point fallback)")
    failed = [c["check"] for c in report.get("checks", []) if not c.get("ok")]
    if failed:
        problems.append(f"failed adapter checks {failed}")
    frames = [p for p in (scene_dir / "frames").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] \
        if (scene_dir / "frames").is_dir() else []
    if len(frames) != 16:
        problems.append(f"{len(frames)} frames")
    if not (scene_dir / "cameras.npz").is_file():
        problems.append("no cameras.npz")
    indices = Path(dense_root) / scene / "frame_indices.npy"
    if indices.is_file() and report.get("source_video_frames") is not None:
        if np.load(indices)[VLM_FRAMES].tolist() != report["source_video_frames"]:
            problems.append(f"{indices} is another reconstruction")
    return problems


def cut_depth(scene_dir, scene, dense_root, out=None):
    """depth.npz of the scene folder's selected frames from the dense depth, as adapt_vggt.py writes it (and
    rebuild_scene_sheets.ensure_depth): float16 depth and conf. Kept if already there with that many frames."""
    report = json.loads((Path(scene_dir) / "adapter_report.json").read_text())
    selected = report["selected_frames"]
    out = Path(out or Path(scene_dir) / "depth.npz")
    if out.is_file():
        with np.load(out) as z:
            if z["depth"].shape[0] == len(selected):
                return out
    dense = Path(dense_root) / scene
    depth = np.load(dense / "depth.npy", mmap_mode="r")
    conf = np.load(dense / "depth_conf.npy", mmap_mode="r")
    if depth.shape != conf.shape or list(depth.shape[1:]) != list(report["image_hw"]):
        raise RuntimeError(f"{dense}: depth {depth.shape} and conf {conf.shape}, the frames are {report['image_hw']}")
    np.savez_compressed(out, depth=np.asarray(depth[selected]).astype(np.float16),
                        conf=np.asarray(conf[selected]).astype(np.float16))
    return out


def make_inputs(scenes, inputs, adapted, export, dense_root, questions=QUESTIONS, prompts=PROMPTS):
    """<inputs>/<dataset>__<scene>/subset-uniform16/scene/ for every scene (frames, cameras.npz, adapter_report.json,
    depth.npz), each question's sheet folders with question.json, and index.csv. Returns {scene: problem} for the
    scenes it could not make."""
    sys.path.insert(0, str(FORMATS_DIR))
    import rerun_detection as rd
    inputs = Path(inputs)
    failed = {}
    for i, scene in enumerate(scenes, 1):
        dest = inputs / scene_name(scene) / LABEL / "scene"
        dense = Path(dense_root) / scene
        missing = [f for f in ("depth.npy", "depth_conf.npy", "frame_indices.npy", "meta.json")
                   if not (dense / f).is_file()]
        if missing:
            failed[scene] = f"no {', '.join(missing)} in {dense}"
            continue
        if adapter_ok(dest, scene, dense_root):
            shutil.rmtree(dest, ignore_errors=True)
            source = Path(adapted) / scene_name(scene) / LABEL / "scene"
            if source.is_dir() and not adapter_ok(source, scene, dense_root):
                dest.mkdir(parents=True)
                shutil.copytree(source / "frames", dest / "frames")
                for f in ("cameras.npz", "adapter_report.json"):
                    shutil.copy(source / f, dest / f)
                how = f"copied from {source}"
            elif (Path(export) / "scenes" / scene / "meta.json").is_file():
                status = subprocess.run([sys.executable, str(ADAPTER / "adapt_vggt.py"), "--scene", scene,
                                         "--data-root", str(export), "--frames", FRAMES, "--label", LABEL,
                                         "--dense-dir", str(dense), "--out", str(dest), "--overwrite"],
                                        capture_output=True, text=True)
                if status.returncode:
                    failed[scene] = f"adapt_vggt.py failed: {status.stdout[-800:]} {status.stderr[-800:]}"
                    continue
                how = f"adapted from {Path(export) / 'scenes' / scene}"
            else:
                failed[scene] = (f"neither {source} (an adapter output at {FRAMES}) nor "
                                 f"{Path(export) / 'scenes' / scene} (the 128-frame export)")
                continue
            problems = adapter_ok(dest, scene, dense_root)
            if problems:
                failed[scene] = f"{how}, but: {'; '.join(problems)}"
                continue
        else:
            how = "already there"
        cut_depth(dest, scene, dense_root)
        if i % 25 == 0 or i == len(scenes):
            log(f"inputs {i}/{len(scenes)} ({scene}: {how})")
    rows = index_rows([s for s in scenes if s not in failed], questions, prompts)
    settings = rd.track_settings(rd.settings(RUN))
    for row in rows:
        name = scene_name(row["scene"])
        pipeline, gold = inputs / row["pipeline_sheet"], inputs / row["gold_sheet"]
        p = [x.strip() for x in row["prompts"].split(",") if x.strip()]
        for folder, record in ((pipeline, {"scene": row["scene"], "question": row["question"], "prompts": p,
                                           "prompt_mode": row["prompt_mode"], "frames": FRAMES, "tracking": settings,
                                           "size": True, "relative_positions": False, "size_trim": 0.02,
                                           "geometry": f"{name}/{LABEL}/scene", "depth": "dense"}),
                               (gold, {"scene": row["scene"], "question": row["question"], "prompts": p,
                                       "prompt_mode": row["prompt_mode"], "source": "gold"})):
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "question.json").is_file():
                (folder / "question.json").write_text(json.dumps(record, indent=1))
    with open(inputs / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (inputs / "scenes.txt").write_text("\n".join(s for s in scenes if s not in failed) + "\n")
    log(f"inputs: {len(scenes) - len(failed)} of {len(scenes)} scenes, {len(rows)} questions -> {inputs}")
    return failed


# ---------------------------------------------------------------------------- SAM 3 and tracking (GPU)

def publish(local, final):
    """Move a finished folder into place under a temporary name first, so a half-written one is never taken for a
    finished one (rerun_detection.publish, for a folder on the same file system)."""
    final = Path(final)
    tmp = final.with_name(final.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(local, tmp)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)


def run_gpu(scenes, work, scenes_per_process, log_dir):
    """SAM 3 and the registered tracking for the scenes without a DONE.json. Returns {scene: error}."""
    sys.path.insert(0, str(FORMATS_DIR))
    import rerun_detection as rd
    work = Path(work)
    code = Path(trees(work)["track"])
    inputs, runs = work / "inputs", work / "runs" / RUN
    index = read_index(inputs / "index.csv")
    by_scene = {s: [r for r in index if r["scene"] == s] for s in scenes}
    no_rows = [s for s in scenes if not by_scene[s]]
    if no_rows:
        raise SystemExit(f"no questions in {inputs / 'index.csv'} for {no_rows[:5]}: run the inputs stage first")
    rd.write_index([r for r in index if r["scene"] in set(scenes)], RUN, runs / "index.csv")
    (runs / "scenes.txt").write_text("\n".join(scenes) + "\n")
    sam_prompts = {s: rd.sam_prompts(by_scene[s], [RUN]) for s in scenes}
    raw = {s: work / "sam3" / scene_name(s) for s in scenes}
    done = lambda s: (runs / scene_name(s) / "DONE.json").is_file()  # noqa: E731
    need_sam = [s for s in scenes if not done(s) and rd.missing_prompts(raw[s], sam_prompts[s])]
    todo = [s for s in scenes if not done(s)]
    log(f"{len(scenes)} scenes: {len(scenes) - len(todo)} tracked already, SAM 3 to run for {len(need_sam)}, "
        f"tracking for {len(todo)}")
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    timings = log_dir / "timings.jsonl"

    def record(entry):
        with open(timings, "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **entry}) + "\n")

    failed = {}
    if need_sam:
        import torch
        gpu = torch.cuda.get_device_name(0)
        started = time.time()
        detect = rd.load_detector(code)
        record({"step": "sam3 load", "gpu": gpu, "seconds": round(time.time() - started, 1)})
        for i, s in enumerate(need_sam, 1):
            started = time.time()
            try:
                missing = rd.missing_prompts(raw[s], sam_prompts[s])
                frames = rd.frames_of(rd.scene_dir(inputs, s))
                local = work / "sam3_tmp" / scene_name(s)
                shutil.rmtree(local, ignore_errors=True)
                if not (raw[s] / "manifest.json").is_file():
                    rd.run_sam3(*detect, frames, missing, local)
                else:  # SAM 3 segments each prompt on its own: the added prompts' detections are those of one run
                    extra = work / "sam3_added" / scene_name(s)
                    shutil.rmtree(extra, ignore_errors=True)
                    rd.run_sam3(*detect, frames, missing, extra)
                    rd.merge_sam3(raw[s], extra, local)
                    shutil.rmtree(extra)
                publish(local, raw[s])
                shutil.rmtree(local)
                record({"step": "sam3", "scene": s, "prompts": len(missing), "gpu": gpu,
                        "seconds": round(time.time() - started, 1)})
            except Exception as error:  # noqa: BLE001 - one scene's failure is reported, the others go on
                failed[s] = f"SAM 3: {type(error).__name__}: {error}"
            log(f"SAM 3 {i}/{len(need_sam)} {s}: {'FAILED ' + failed[s] if s in failed else 'done'} "
                f"({time.time() - started:.0f} s)")
        del detect
        torch.cuda.empty_cache()
    rd.patch_tracker(code)  # milestone4_video_rerun.py next to the tree's tracker
    settings = rd.settings(RUN)
    ready = [s for s in todo if s not in failed and not rd.missing_prompts(raw[s], sam_prompts[s])]
    for i in range(0, len(ready), scenes_per_process):
        chunk = ready[i:i + scenes_per_process]
        tmp = work / "runs_tmp" / RUN
        jobs = [rd.prepare_run_scene(inputs, raw[s], RUN, by_scene[s], tmp) for s in chunk]
        results, wall = rd.track_batch(code, jobs, settings, work / "batch" / RUN, log_dir / f"{RUN}.log")
        for s, result in zip(chunk, results):
            try:
                if not result["ok"]:
                    raise RuntimeError(result["error"])
                local = rd.finish_run_scene(inputs, RUN, by_scene[s], tmp)
                publish(local, runs / scene_name(s))
                shutil.rmtree(local)
            except Exception as error:  # noqa: BLE001
                failed[s] = f"tracking: {type(error).__name__}: {error}"
        record({"step": "tracking", "scenes": chunk, "wall": round(wall, 1),
                "seconds": [r.get("seconds") for r in results]})
        log(f"tracking: {sum(done(s) for s in scenes)} of {len(scenes)} scenes done")
    return failed


# ---------------------------------------------------------------------------- the upright frame

def upright_cameras(extrinsic, frame):
    """Camera-from-world extrinsics [S, 3, 4] for world points in the upright frame p' = R (p - o): x_cam = Rc x + tc
    with x = R^T p' + o gives [Rc R^T | Rc o + tc]."""
    R, o = np.asarray(frame["rotation"], np.float64), np.asarray(frame["origin"], np.float64)
    ext = np.asarray(extrinsic, np.float64)
    out = np.empty_like(ext)
    out[:, :, :3] = ext[:, :, :3] @ R.T
    out[:, :, 3] = ext[:, :, :3] @ o + ext[:, :, 3]
    return out


def camera_centres(extrinsic):
    ext = np.asarray(extrinsic, np.float64)
    return -np.einsum("sji,sj->si", ext[:, :, :3], ext[:, :, 3])


def upright_run(run, out, dense_root, scenes, axes="upright"):
    """A copy of the run (without masks) for the sheets: each scene's cameras.npz in its upright frame (upright.py on
    the 16 frames' cameras and dense depth; the frame kept in scene/upright.json), and "axes" in every pipeline
    sheet's question.json. axes "camera0": the cameras unchanged (the registered pipeline_v4). Returns {scene: the
    frame's summary}."""
    sys.path.insert(0, str(ADAPTER))
    import upright
    run, out = Path(run), Path(out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for f in ("index.csv", "scenes.txt"):
        shutil.copy(run / f, out / f)
    summary = {}
    for i, scene in enumerate(scenes, 1):
        shutil.copytree(run / scene_name(scene), out / scene_name(scene), ignore=shutil.ignore_patterns("masks"))
        scene_dir = out / scene_name(scene) / LABEL / "scene"
        if axes == "upright":
            with tempfile.TemporaryDirectory() as tmp:
                depth_path = cut_depth(scene_dir, scene, dense_root, Path(tmp) / "depth.npz")
                with np.load(scene_dir / "cameras.npz") as c, np.load(depth_path) as d:
                    cams = {k: c[k] for k in c.files}
                    frame = upright.compute_upright(cams["extrinsic"], cams["intrinsic"], d["depth"], d["conf"],
                                                    where=scene)
            extrinsic = upright_cameras(cams["extrinsic"], frame)
            first = camera_centres(extrinsic)[0]
            if abs(first[0]) > 1e-4 or abs(first[1]) > 1e-4 or first[2] <= 0:
                raise RuntimeError(f"{scene}: the first camera is at {first} in the upright frame, not above the "
                                   f"origin")
            camera0_sha = sha256(scene_dir / "cameras.npz")
            np.savez(scene_dir / "cameras.npz", **{**cams, "extrinsic": extrinsic.astype(cams["extrinsic"].dtype)})
            write_json(scene_dir / upright.FILE, upright._jsonable({
                "format": upright.FORMAT, "settings": upright.SETTINGS, **frame,
                "from": "the run's cameras.npz (the first camera's axes), sha256 " + camera0_sha,
                "cameras_sha256": sha256(scene_dir / "cameras.npz"),
                "note": "cameras.npz next to this file is already in this frame (build_pipeline_v4.upright_run)"}))
            summary[scene] = {"method": frame["method"], "warning": frame["warning"],
                              "camera_height": float(first[2]),
                              "tilt_from_cameras_deg": frame["diagnostics"].get("tilt_from_cameras_deg")}
        for record_path in (out / scene_name(scene) / LABEL / "sheets").glob("*/question.json"):
            record = json.loads(record_path.read_text())
            record_path.write_text(json.dumps({**record, "axes": axes}, indent=1))
        if i % 25 == 0 or i == len(scenes):
            log(f"{axes} frames {i}/{len(scenes)}")
    return summary


# ---------------------------------------------------------------------------- relations_v4 in upright axes

def upright_height(runs, dense_root, scene):
    """relations_v4.gravity_and_height in upright axes: gravity is -z, and the floor-to-ceiling extent is that of the
    points' heights z (the same points: the 16 frames' depth from the CONF_PERCENTILE-th percentile of confidence,
    every STEP-th pixel, unprojected with the scene's cameras; 1st to 99th percentile)."""
    import relations_v4 as rv4
    d = rv4.scene_folder(runs, scene)
    cams = np.load(d / "cameras.npz")
    sel = json.loads((d / "adapter_report.json").read_text())["selected_frames"]
    ext, K = cams["extrinsic"].astype(np.float64), cams["intrinsic"].astype(np.float64)
    depth = np.load(Path(dense_root) / scene / "depth.npy", mmap_mode="r")
    conf = np.load(Path(dense_root) / scene / "depth_conf.npy", mmap_mode="r")
    d16, c16 = np.asarray(depth[sel], np.float32), np.asarray(conf[sel], np.float32)
    threshold = np.percentile(c16, rv4.CONF_PERCENTILE)
    H, W = d16.shape[1:]
    v, u = np.mgrid[0:H:rv4.STEP, 0:W:rv4.STEP]
    heights = []
    for f in range(len(sel)):
        z = d16[f, ::rv4.STEP, ::rv4.STEP]
        ok = (c16[f, ::rv4.STEP, ::rv4.STEP] >= threshold) & (z > 0)
        cam = np.stack([(u - K[f, 0, 2]) * z / K[f, 0, 0], (v - K[f, 1, 2]) * z / K[f, 1, 1], z], -1)[ok]
        R, t = ext[f, :, :3], ext[f, :, 3]
        heights.append(((cam - t) @ R)[:, 2])
    h = np.concatenate(heights)
    return DOWN, float(np.percentile(h, 99) - np.percentile(h, 1))


def upright_direction_word(question_type, by, facing, target):
    """explore_sheets.direction_word on the upright floor, (x, y) seen from above (z up), in place of camera 0's (x, z):
    the same rules. Both are right-handed views from above with 'right' a clockwise quarter turn, (f1, -f0)."""
    flat = lambda p: np.array([p[0], p[1]])  # noqa: E731
    right = lambda f: np.array([f[1], -f[0]])  # noqa: E731
    f = flat(facing) - flat(by)
    if question_type.endswith("easy"):
        return "right" if (flat(target) - flat(facing)) @ right(f) > 0 else "left"
    t = flat(target) - flat(by)
    side = "right" if t @ right(f) > 0 else "left"
    cos = float(t @ f / (np.linalg.norm(t) * np.linalg.norm(f) + 1e-12))
    if question_type.endswith("medium"):
        return "back" if np.degrees(np.arccos(np.clip(cos, -1, 1))) >= 135 else side
    return ("front-" if t @ f > 0 else "back-") + side


def build_relations(sheets, trimmed, runs, dense_root, scenes, out, axes="upright"):
    """relations_v4.build, with upright_height and upright_direction_word in place of its gravity and direction for
    upright sheets (the registered functions otherwise)."""
    sys.path.insert(0, str(FORMATS_DIR))
    import explore_sheets as es
    import relations_v4 as rv4
    registered = rv4.gravity_and_height, es.direction_word
    if axes == "upright":
        rv4.gravity_and_height, es.direction_word = upright_height, upright_direction_word
    try:
        return rv4.build(sheets, trimmed, runs, dense_root, scenes, out)
    finally:
        rv4.gravity_and_height, es.direction_word = registered


# ---------------------------------------------------------------------------- the sheets (CPU)

def run_step(cmd, log_path):
    log("$ " + " ".join(map(str, cmd)))
    with open(log_path, "a") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n")
        f.flush()
        status = subprocess.run(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, cwd=REPO,
                                env={**os.environ, "PYTHONPATH": str(REPO / "src")}).returncode
    if status:
        raise SystemExit(f"failed ({status}): {Path(str(cmd[1])).name}; see {log_path}")


def run_digest(runs, scenes):
    """SHA-256 over what the sheets are made from: the run's index.csv and, per scene, DONE.json and its tracks."""
    h = hashlib.sha256((Path(runs) / "index.csv").read_bytes())
    for s in scenes:
        base = Path(runs) / scene_name(s)
        for path in [base / "DONE.json"] + sorted((base / LABEL / "scene" / "tracks").glob("*")):
            h.update(str(path.relative_to(runs)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def sheets_digest(root):
    """SHA-256 over every pipeline sheet (objects.csv, cameras.csv, question.json) of a root, by relative path."""
    h = hashlib.sha256()
    for path in sorted(Path(root).glob(f"*/{LABEL}/sheets/*/*")):
        if path.name in ("objects.csv", "cameras.csv", "question.json"):
            h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def scale_unused_folders(root, scales):
    """relations_v4.py's write_sheets scales the sheet folders index.csv points to. A folder whose every question got
    a deduplicated copy of its own (<folder>__q<id>) is pointed to by none, so it is left in the reconstruction's units;
    it is scaled here with write_sheets' own operation (positions and extents times the scene's scale, size by its
    cube, the cameras' positions), so that every sheet of the root is in metres. No question reads these folders; the
    sheet statistics (experiment 7) read them as the undeduplicated sheets. Returns how many were scaled."""
    sys.path.insert(0, str(FORMATS_DIR))
    import explore_sheets as es
    used = {r["pipeline_sheet"] for r in read_index(root / "index.csv")}
    n = 0
    for folder in sorted(root.glob(f"*/{LABEL}/sheets/*")):
        rel = str(folder.relative_to(root))
        if rel in used or not (folder / "objects.csv").is_file():
            continue
        k = scales[folder.parents[2].name.replace("__", "/", 1)]["scale"]
        rows, fields = es.read_csv(folder / "objects.csv")
        for r in rows:
            for col in es.POS + es.EXT:
                r[col] = repr(float(r[col]) * k)
            r["size"] = repr(float(r["size"]) * k ** 3)
        es.write_csv(folder / "objects.csv", rows, fields)
        es.scale_cameras(folder / "cameras.csv", folder / "cameras.csv", k)
        n += 1
    return n


def finalize(root, scenes, expected_ids, frames, axes):
    """Scale the folders no question points to (scale_unused_folders), mark every pipeline sheet in metres, check the
    root, and return the report (README.md 2.5's list)."""
    root = Path(root)
    scales = json.loads((root / SCALES_FILE).read_text())
    unused = scale_unused_folders(root, scales)
    for record_path in root.glob(f"*/{LABEL}/sheets/*/question.json"):
        scene = record_path.parents[3].name.replace("__", "/", 1)
        record = json.loads(record_path.read_text())
        record.update(units="metres", axes=axes, scale=scales[scene]["scale"],
                      scale_from="relations_v4 median of priors, room height and door height"
                      + (" (heights along the upright z)" if axes == "upright" else ""))
        record_path.write_text(json.dumps(record, indent=1))
    index = read_index(root / "index.csv")
    ids = sorted(int(r["id"]) for r in index)
    problems = []
    if ids != sorted(expected_ids):
        problems.append(f"index.csv has {len(ids)} questions, the scenes have {len(expected_ids)}")
    empty, rows_per_question = 0, []
    for r in index:
        folder = root / r["pipeline_sheet"]
        if not (folder / "objects.csv").is_file() or not (folder / "cameras.csv").is_file():
            problems.append(f"question {r['id']}: no objects.csv or cameras.csv in {r['pipeline_sheet']}")
            continue
        with open(folder / "objects.csv", newline="") as f:
            n = sum(1 for _ in csv.DictReader(f))
        empty += n == 0
        rows_per_question.append(n)
    relations = json.loads((root / RELATIONS_FILE).read_text())
    by_type = {}
    for r in index:
        t = by_type.setdefault(r["question_type"], [0, 0])
        t[0] += 1
        t[1] += r["id"] in relations
    report = {
        "scenes": len(scenes), "questions": len(index), "axes": axes,
        "index_sha256": sha256(root / "index.csv"), "relations_sha256": sha256(root / RELATIONS_FILE),
        "scales_sha256": sha256(root / SCALES_FILE), "sheets_digest": sheets_digest(root),
        "empty_sheets": empty, "unused_folders_scaled": unused, "rows_per_question_median": float(np.median(rows_per_question)) if rows_per_question
        else None, "questions_with_relations": len(relations), "relations_by_type": by_type,
        "scenes_without_floor": sorted(s for s, f in frames.items() if f["method"] != "floor"),
        "frames": frames, "scales": scales, "problems": problems}
    return report


def report_markdown(report):
    lines = [f"# pipeline_v4 build ({report['axes']} axes)", "",
             f"- scenes: {report['scenes']}; questions: {report['questions']}",
             f"- index.csv SHA-256: `{report['index_sha256']}`",
             f"- {RELATIONS_FILE} SHA-256: `{report['relations_sha256']}`",
             f"- {SCALES_FILE} SHA-256: `{report['scales_sha256']}`",
             f"- digest of every pipeline sheet: `{report['sheets_digest']}`",
             f"- empty sheets (questions whose sheet has no row): {report['empty_sheets']}",
             f"- questions with relations: {report['questions_with_relations']}",
             f"- sheet folders no question points to, scaled to metres here: {report['unused_folders_scaled']}",
             f"- scenes without a floor plane (up from the cameras): {len(report['scenes_without_floor'])}"
             + (": " + ", ".join(report["scenes_without_floor"]) if report["scenes_without_floor"] else ""),
             "", "| Question type | Questions | With relations |", "|---|---:|---:|"]
    lines += [f"| {t} | {n} | {k} |" for t, (n, k) in sorted(report["relations_by_type"].items())]
    lines += ["", "Each scene's scale (metres per reconstruction unit): the median of the three estimates.", "",
              "| Scene | Priors | Room height | Door height | Median | Floor |", "|---|---:|---:|---:|---:|---|"]
    fmt = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
    for s, v in sorted(report["scales"].items()):
        floor = report["frames"].get(s, {}).get("method", "camera0")
        lines.append(f"| {s} | {fmt(v['priors'])}{' (fallback)' if v['priors_fallback'] else ''} | "
                     f"{fmt(v['room_height'])} | {fmt(v['door_height'])} | {fmt(v['scale'])} | {floor} |")
    if report["problems"]:
        lines += ["", "Problems:", ""] + [f"- {p}" for p in report["problems"]]
    return "\n".join(lines) + "\n"


def make_sheets(scenes, work, out, dense_root, axes, force, questions=QUESTIONS):
    work, out = Path(work), Path(out)
    runs = work / "runs" / RUN
    missing = [s for s in scenes if not (runs / scene_name(s) / "DONE.json").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} scenes are not tracked yet (e.g. {missing[:3]}): run the gpu stage first")
    digest = run_digest(runs, scenes)
    done = out / "BUILD_DONE.json"
    if done.is_file():
        previous = json.loads(done.read_text())
        if previous.get("run_digest") == digest and previous.get("axes") == axes and not force:
            log(f"{out} is already built from this run ({done}); nothing to do")
            return previous
        if not force:
            raise SystemExit(f"{out} was built from another run or with other axes ({done}): pass --force to replace "
                             f"it, and only if no experiment's runs have used it")
    sizing = trees(work)["sizing"]
    v4 = work / "v4"
    shutil.rmtree(v4, ignore_errors=True)
    v4.mkdir(parents=True)
    scenes_file = v4 / "scenes.txt"
    scenes_file.write_text("\n".join(scenes) + "\n")
    log_path = v4 / "sheets.log"
    up = v4 / "run_upright"
    frames = upright_run(runs, up, dense_root, scenes, axes)
    E = FORMATS_DIR
    run_step([sys.executable, E / "pipeline_v3.py", "--run", up, "--out", v4 / "pipeline_v3", "--scenes", scenes_file,
              "--code", sizing, "--dense-root", dense_root], log_path)
    run_step([sys.executable, E / "dedup_sheets.py", "--sheets", v4 / "pipeline_v3", "--runs", up,
              "--out", v4 / "pipeline_v3_dedup"], log_path)
    run_step([sys.executable, E / "trimmed_sheets.py", "--run", up, "--unmerged", v4 / "pipeline_v3_unmerged",
              "--scenes", scenes_file, "--code", sizing, "--dense-root", dense_root, "--out", v4 / "trimmed"],
             log_path)
    partial = out.with_name(out.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    scales, relations = build_relations(v4 / "pipeline_v3_dedup", v4 / "trimmed", [up], dense_root, scenes, partial,
                                        axes)
    log(f"{len(scales)} scenes scaled, {len(relations)} questions with relations")
    expected = [int(r["id"]) for r in read_index(runs / "index.csv")]
    report = finalize(partial, scenes, expected, frames, axes)
    (partial / "build_report.md").write_text(report_markdown(report))
    write_json(partial / "build_report.json", report)
    if report["problems"]:
        raise SystemExit(f"the root in {partial} has problems: {report['problems'][:5]}")
    record = {"run_digest": digest, "axes": axes, "trees": trees(work), "commit": git("rev-parse", "HEAD",
                                                                                      text=True).strip()
              if shutil.which("git") else None,
              **{k: report[k] for k in ("scenes", "questions", "index_sha256", "relations_sha256", "scales_sha256",
                                        "sheets_digest", "empty_sheets", "scenes_without_floor")}}
    write_json(partial / "BUILD_DONE.json", record)
    if out.exists():
        shutil.rmtree(out)
    os.replace(partial, out)
    log(f"pipeline_v4 sheets in {out}: {report['questions']} questions, index.csv {report['index_sha256']}, "
        f"{report['empty_sheets']} empty sheets, {len(report['scenes_without_floor'])} scenes without a floor plane "
        f"(build_report.md)")
    return record


# ---------------------------------------------------------------------------- status and main

def status(scenes, work, out):
    work, out = Path(work), Path(out)
    inputs = work / "inputs"
    have = lambda s: (inputs / scene_name(s) / LABEL / "scene" / "depth.npz").is_file()  # noqa: E731
    sam = lambda s: (work / "sam3" / scene_name(s) / "manifest.json").is_file()  # noqa: E731
    tracked = lambda s: (work / "runs" / RUN / scene_name(s) / "DONE.json").is_file()  # noqa: E731
    print(f"scenes: {len(scenes)}; inputs {sum(map(have, scenes))}; SAM 3 {sum(map(sam, scenes))}; "
          f"tracked {sum(map(tracked, scenes))}")
    done = out / "BUILD_DONE.json"
    print(f"sheets root {out}: " + (json.dumps(json.loads(done.read_text()), indent=1) if done.is_file()
                                    else "not built"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["trees", "inputs", "gpu", "sheets", "all", "status"])
    ap.add_argument("--scenes", help="a file with one <dataset>/<scene> per line (default: every VSI-Bench scene but "
                                     "those of excluded_scenes.json)")
    ap.add_argument("--work", default=str(DEFAULTS["work"]), help="inputs, SAM 3 runs, tracks, intermediate sheets")
    ap.add_argument("--out", default=str(DEFAULTS["out"]), help="the sheets root the eval reads")
    ap.add_argument("--adapted", default=str(DEFAULTS["adapted"]),
                    help=f"adapter outputs at {FRAMES}: <dataset>__<scene>/{LABEL}/scene/ (used when present)")
    ap.add_argument("--export", default=str(DEFAULTS["export"]),
                    help="the 128-frame VGGT export, scenes/<dataset>/<scene>/ (adapted when --adapted lacks a scene)")
    ap.add_argument("--dense-root", default=str(DEFAULTS["dense_root"]),
                    help="the dense VGGT depth: <dataset>/<scene>/depth.npy, depth_conf.npy, frame_indices.npy")
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--scenes-per-process", type=int, default=5, help="scenes tracked in one tracker process")
    ap.add_argument("--axes", choices=["upright", "camera0"], default="upright",
                    help="camera0: the registered pipeline_v4 (first-camera axes), for checks only")
    ap.add_argument("--force", action="store_true", help="sheets: replace a finished root built from another run")
    args = ap.parse_args()
    scenes = read_scenes(args.scenes, args.questions)
    work = Path(args.work)
    if args.stage == "status":
        return status(scenes, work, args.out)
    check_registered()
    if args.stage in ("trees", "all"):
        make_trees(work)
    if args.stage in ("inputs", "all"):
        failed = make_inputs(scenes, work / "inputs", args.adapted, args.export, args.dense_root, args.questions)
        if failed:
            for s, why in failed.items():
                print(f"FAILED {s}: {why}")
            raise SystemExit(f"inputs: {len(failed)} scenes failed")
    if args.stage in ("gpu", "all"):
        failed = run_gpu(scenes, work, args.scenes_per_process, work / "logs")
        if failed:
            for s, why in failed.items():
                print(f"FAILED {s}: {why}")
            raise SystemExit(f"gpu: {len(failed)} scenes failed (run the stage again: finished scenes are skipped)")
    if args.stage in ("sheets", "all"):
        make_sheets(scenes, work, args.out, args.dense_root, args.axes, args.force, args.questions)


if __name__ == "__main__":
    main()
