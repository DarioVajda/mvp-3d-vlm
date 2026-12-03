"""Zero-shot VSI-Bench evaluation of a Qwen3-VL model.

  python -m mvp.eval.vsibench --model Qwen/Qwen3-VL-2B-Instruct --nframes 32 --out results/zeroshot/vsibench/qwen_sampling/2b_f32.jsonl
  python -m mvp.eval.vsibench ... --per-type 5          # stratified subset: 5 questions per question type
  python -m mvp.eval.vsibench ... --nframes 16 --sampling sa   # Spatial-MLLM space-aware frames (needs data/vggt)
  python -m mvp.eval.vsibench ... --layout stit [--echo-system]  # prompt echoing (see mvp.benchmarks.vsibench.build_prompt_parts)
  python -m mvp.eval.vsibench --model Qwen/Qwen3.5-4B --images --nframes 32 ...  # frames as images (SpatialStack protocol)
  python -m mvp.eval.vsibench --fusion-ckpt results/train/2B_xattn/final.pt --nframes 32 ...  # a trained arm (images)
  python -m mvp.eval.vsibench --model Qwen/Qwen3.5-2B --nframes 16 --sampling uniform128 --sheet-source pipeline \
      --sheet-format json ...  # + scene sheet (mvp.benchmarks.scene_sheet); Qwen3.5 runs with thinking off
  python -m mvp.eval.vsibench ... --sheet-source pipeline --sheet-format markdown_table --cameras  # + its cameras
  python -m mvp.eval.vsibench ... --sheet-source pipeline --sheet-format narrative --time-unit frames
  python -m mvp.eval.vsibench ... --sheet-source gold_relations   # gold sheet + closest-point relations (csv)
  python -m mvp.eval.vsibench ... --sheet-source pipeline --metric-scale priors   # pipeline sheet in estimated metres
  python -m mvp.eval.vsibench ... --sheet-source pipeline_relations --metric-scale sheet \
      --sheets-root tasks/openvocab_adapter/out_v4   # pipeline_v4's sheet (in metres already) + its relations
  python -m mvp.eval.vsibench ... --sheet-source gold --no-video   # the scene sheet and the question, no video
  python -m mvp.eval.vsibench ... --print-prompt 3     # print the first 3 full prompts and exit (no weights loaded)
  python -m mvp.eval.vsibench ... --max-new-tokens 2048 --final-answer  # let the model reason; score its final answer
  python -m mvp.eval.vsibench ... --reasoning cot      # ask it to reason step by step (implies --final-answer)

Questions are grouped by video so each video is decoded once; resumes from an existing --out file.
"""
import argparse
import json
import os
import time

import pandas as pd

from pathlib import Path

from mvp.benchmarks.scene_sheet import (OBJECT_DIRECTIONS, PIPELINE_SOURCES, SHEET_FORMATS, SHEET_SOURCES,
                                        STEP_ORDERS, TIME_UNITS, VISIBILITY, camera_folder, check_options,
                                        folder_frames, load_index, render_scene, sheet_kind)
from mvp.benchmarks import cot_variants
from mvp.benchmarks.vsibench import (ECHO_SYSTEM_PROMPT, LAYOUTS, REASONING, build_prompt_parts, load_vsibench, score,
                                     score_final, summarize, task_of)
from mvp.paths import SCENE_SHEETS, VGGT_DIR

COT_MAX_NEW_TOKENS = 2048  # --reasoning cot's default --max-new-tokens
MIN_COT_TOKENS = 256  # fewer leaves no room to reason


def prompt_parts(d, args):
    """(text before the video, text after it) for question d: the scene information the options ask for, the
    layout and the reasoning instructions."""
    sheet = (render_scene(d["id"], args.sheet_source, args.sheet_format, args.cameras, Path(args.sheets_root),
                          Path(args.vggt_root), args.time_unit, args.visibility, args.step_order,
                          args.object_directions, args.metric_scale) if args.sheets else None)
    return build_prompt_parts(d, args.layout, sheet, args.reasoning, sheet_kind(args.sheet_source, args.metric_scale),
                              video=not args.no_video)


def frames_in_sheet(args):
    """Whether the scene information refers to video frames: pipeline sheets (their visibility and timestamps, with
    or without relations) and cameras do; gold sheets have no frames, and a gold-only index has no pipeline sheet to
    read them from."""
    return args.sheets and (args.sheet_source in PIPELINE_SOURCES or args.cameras)


def check_sheet_frames(docs, indices, args):
    """Stop unless the video frames the model gets (indices) are the frames the questions' pipeline sheets map their
    objects and timestamps onto (scene_sheet.folder_frames: the VLM's 16 of the sheet's frames)."""
    for d in docs:
        sheet_frames = list(folder_frames(camera_folder(d["id"], Path(args.sheets_root))).vlm_video_frames)
        if sheet_frames != list(indices):
            raise SystemExit(f"question {d['id']}: the video's frames {list(indices)} are not its scene sheet's "
                             f"{sheet_frames} (--vggt-root and --sheets-root must be the same reconstruction)")


def frame_indices(path, sampling, nframes, vggt_root):
    """Video frame indices for --sampling uniform128 / sa, chosen among VGGT's 128 candidate frames."""
    from mvp.reconstruction.sa_sampling import cached_selection, uniform_subset
    import numpy as np
    scene_dir = Path(vggt_root) / path.split("/")[-2] / path.split("/")[-1].rsplit(".", 1)[0]
    candidates = np.load(scene_dir / "frame_indices.npy")
    if sampling == "sa":
        picks = cached_selection(scene_dir, nframes)
        if len(picks) % 2:  # Qwen3-VL merges frames in pairs; pad with the last pick if the greedy stopped early
            picks.append(picks[-1])
    else:
        picks = uniform_subset(len(candidates), nframes)
    return candidates[picks].tolist()


def print_prompts(df, args):
    """--print-prompt: the first N questions' prompts exactly as generate_video builds them, without the weights."""
    from mvp.models.qwen_vl import QwenVL, SYSTEM_PROMPT
    assert not args.images, "--print-prompt: video protocol only"
    model = QwenVL(args.model, weights=False)
    system = ECHO_SYSTEM_PROMPT if args.echo_system else SYSTEM_PROMPT
    docs = df.head(args.print_prompt)
    if args.no_video:
        for d in docs.to_dict("records"):
            pre, post = prompt_parts(d, args)
            print(f"===== question {d['id']} ({d['question_type']}), no video")
            print(model.render_text_prompt(post, pre=pre, system=system), flush=True)
        return
    for path, group in docs.groupby("video_path", sort=False):
        if args.sampling == "qwen":
            video, meta, vkw = model.load_video(path, nframes=args.nframes, fps=args.fps)
        else:
            indices = frame_indices(path, args.sampling, args.nframes, args.vggt_root)
            if frames_in_sheet(args):
                check_sheet_frames(group.to_dict("records"), indices, args)
            video, meta, vkw = model.load_video_frames(path, indices)
        for d in group.to_dict("records"):
            pre, post = prompt_parts(d, args)
            print(f"===== question {d['id']} ({d['question_type']}), {path}, video fps {meta.get('fps')}, "
                  f"frames {list(meta['frames_indices'])}")
            print(model.render_prompt(video, meta, vkw, post, pre=pre, system=system), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="required unless --fusion-ckpt is given")
    ap.add_argument("--device-map", default="cuda", choices=["cuda", "auto"],
                    help="the model's weights: all on the GPU (default), or placed by accelerate (stops if any would "
                         "be offloaded to the CPU)")
    ap.add_argument("--images", action="store_true", help="frames as separate images through mvp.fusion (SpatialStack's "
                    "protocol: np.linspace frames, VGGT on the same frames), instead of a Qwen video")
    ap.add_argument("--fusion-ckpt", help="trained arm from mvp.train.run (implies --images)")
    ap.add_argument("--no-video", action="store_true",
                    help="no video: the scene sheet (--sheet-source, required) and the question as text only, without "
                         "the video sentence; direct reasoning. The sheets' frame and time references still follow "
                         "--sampling uniform128 --nframes 16")
    ap.add_argument("--nframes", type=int, default=32)
    ap.add_argument("--fps", type=float, default=None, help="sample at this fps instead of a fixed --nframes")
    ap.add_argument("--sampling", default="qwen", choices=["qwen", "uniform128", "sa"],
                    help="qwen: qwen_vl_utils uniform sampling over the whole video (default); uniform128 / sa: "
                         "uniform or space-aware subset of the 128 VGGT candidate frames (Spatial-MLLM protocol)")
    ap.add_argument("--scenes", nargs="*", help="only these scene names")
    ap.add_argument("--layout", default="sit", choices=LAYOUTS, help="question position relative to the video")
    ap.add_argument("--echo-system", action="store_true", help="system prompt that mentions the repeated question")
    ap.add_argument("--vggt-root", default=str(VGGT_DIR),
                    help="VGGT outputs used by --sampling sa (data/vggt_portrait_rotated for Spatial-MLLM's rotated portrait frames)")
    ap.add_argument("--sheet-source", choices=SHEET_SOURCES,
                    help="add each question's scene sheet between the video and the question (mvp.benchmarks.scene_sheet); "
                         "only questions in the sheets' index.csv are evaluated")
    ap.add_argument("--sheet-format", choices=SHEET_FORMATS,
                    help="how the scene sheet is written, its objects and with --cameras its cameras (default csv; "
                         "text: the cameras as compass directions, frame by frame); narrative: objects and cameras as "
                         "one walk through the frames (pipeline only)")
    ap.add_argument("--cameras", action="store_true",
                    help="add the pipeline sheet's cameras after its objects, in --sheet-format; needs --sheet-source "
                         "pipeline and a format other than narrative, which has them already")
    ap.add_argument("--metric-scale", default="none", choices=["none", "priors", "sheet"],
                    help="priors: the pipeline sheet approximately in metres (its objects, and with --cameras or the "
                         "narrative its cameras), the scale estimated per question from typical object sizes "
                         "(mvp.benchmarks.scene_scale); sheet: a pipeline sheet in metres already (pipeline_v4's "
                         "build, experiments/definitive_experiments): the texts say so and nothing is rescaled")
    ap.add_argument("--time-unit", default="seconds", choices=TIME_UNITS,
                    help="how the sheets write frames: as the video timestamps the model sees, or as frame numbers "
                         "1-16 (the video's own labels are always seconds)")
    ap.add_argument("--visibility", default="auto", choices=VISIBILITY,
                    help="which frames a pipeline object counts as visible in (its 'visible' ranges, the narrative): "
                         "auto (default), nearby for a sheet made on all 128 frames, bridged for one made on the 16 "
                         "the model sees; nearby, seen in the frame or in frames just before and after it; bridged, one "
                         "missed frame between two sightings counts as seen; exact, only detections")
    ap.add_argument("--step-order", default="move-turn", choices=STEP_ORDERS,
                    help="how the cameras as text and the narrative word each step between two frames: move then "
                         "turn, or turn then move (the narrative's moves are relative to where the camera faces as it "
                         "moves, so the order can change their words)")
    ap.add_argument("--object-directions", default="floor", choices=OBJECT_DIRECTIONS,
                    help="how the narrative says where an object is: along the floor from where the camera faces, plus "
                         "above/below (as the moves are measured), or in the camera's own tilted axes")
    ap.add_argument("--sheets-root", default=str(SCENE_SHEETS), help="the scene sheets folder, with index.csv")
    ap.add_argument("--reasoning", default="direct", choices=REASONING + list(cot_variants.VARIANTS),
                    help="direct: lmms-eval's 'answer directly'; cot: reason step by step, then end on 'Answer: X' "
                         "(implies --final-answer; --max-new-tokens defaults to %d); cot_f1, cot_f2, cot_f3: the "
                         "follow-up variants, computing tasks with the gold sheet only (mvp.benchmarks.cot_variants)"
                         % COT_MAX_NEW_TOKENS)
    ap.add_argument("--split", default="full", choices=["full", "debiased", "pruned"])
    ap.add_argument("--per-type", type=int, default=None, help="sample this many questions per question type")
    ap.add_argument("--ids", default=None, help="file with one question id per line: evaluate only these")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=120000, help="max total input tokens per batch")
    ap.add_argument("--shard", type=int, default=0, help="process only videos with index %% num_shards == shard")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="16 as in lmms-eval (default; %d with --reasoning cot); raise it with --final-answer"
                         % COT_MAX_NEW_TOKENS)
    ap.add_argument("--final-answer", action="store_true", help="score the answer the reply ends on (score_final) "
                    "instead of its first word; the lmms-eval score is kept as score_first")
    ap.add_argument("--print-prompt", type=int, metavar="N", default=0,
                    help="print the first N questions' full prompts (chat template, the video's '<t seconds>' labels, "
                         "the scene sheet) and exit; loads the processor and the videos, not the model's weights")
    ap.add_argument("--out", help="required unless --print-prompt is given")
    args = ap.parse_args()
    args.images = args.images or args.fusion_ckpt is not None
    assert args.model or args.fusion_ckpt, "--model or --fusion-ckpt"
    assert args.out or args.print_prompt, "--out"
    if args.sheet_format and not args.sheet_source:
        ap.error("--sheet-format needs --sheet-source")
    if args.sheet_source and args.sheet_format is None:
        args.sheet_format = "csv"
    args.metric_scale = None if args.metric_scale == "none" else args.metric_scale
    try:
        check_options(args.sheet_source, args.sheet_format, args.cameras, args.time_unit, args.visibility,
                      args.step_order, args.object_directions, args.metric_scale)
    except ValueError as e:
        ap.error(str(e))
    args.sheets = bool(args.sheet_source)
    if args.reasoning.startswith("cot"):  # cot and its follow-up variants (cot_variants)
        args.final_answer = True
        if args.max_new_tokens is None:
            args.max_new_tokens = COT_MAX_NEW_TOKENS
        elif args.max_new_tokens < MIN_COT_TOKENS:
            ap.error(f"--reasoning {args.reasoning} needs room to reason: --max-new-tokens of at least {MIN_COT_TOKENS}")
    elif args.max_new_tokens is None:
        args.max_new_tokens = 16
    if args.no_video:
        if not args.sheets:
            ap.error("--no-video needs --sheet-source: the sheet is the only scene information")
        if args.images or args.reasoning != "direct":
            ap.error("--no-video: not with --images or --fusion-ckpt, and direct reasoning only")
    if args.images:
        assert args.sampling == "qwen" and args.fps is None and args.layout == "sit", "images mode: uniform frames, sit layout"
    if args.sheets:
        assert not args.images and args.layout == "sit", "scene sheets: video protocol, sit layout"
        assert args.sampling == "uniform128" and args.nframes == 16, \
            "scene sheets are built on the 16 uniform128 frames: use --sampling uniform128 --nframes 16"

    df = load_vsibench(args.split)
    if args.per_type:
        df = df.groupby("question_type", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.per_type), random_state=args.seed))
    if args.scenes:
        df = df[df["scene_name"].isin(args.scenes)]
    if args.ids:
        df = df[df["id"].isin([int(l) for l in open(args.ids) if l.strip()])]
    if args.sheets:
        with_sheets = df["id"].isin(load_index(Path(args.sheets_root)))
        print(f"scene sheets (objects {args.sheet_source}, {args.sheet_format}; cameras {args.cameras}; "
              f"{args.time_unit}; visibility {args.visibility}; steps {args.step_order}; object directions "
              f"{args.object_directions}; metric scale {args.metric_scale}): {with_sheets.sum()} of "
              f"{len(df)} questions have one; "
              f"only those are evaluated",
              flush=True)
        df = df[with_sheets]
    if args.num_shards > 1:
        videos = sorted(df["video_path"].unique())
        df = df[df["video_path"].isin(videos[args.shard::args.num_shards])]
    if args.print_prompt:
        print_prompts(df, args)
        return
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(l)["id"] for l in f}
    todo = df[~df["id"].isin(done)]
    print(f"{len(df)} questions, {len(done)} done, {len(todo)} to go, {todo['video_path'].nunique()} videos", flush=True)

    from mvp.models.qwen_vl import QwenVL, SYSTEM_PROMPT
    system = ECHO_SYSTEM_PROMPT if args.echo_system else SYSTEM_PROMPT
    if args.images:
        from mvp.fusion.model import FusionVL
        from mvp.fusion.inputs import SYSTEM_PROMPT as FUSION_SYSTEM, uniform_frames
        assert system == FUSION_SYSTEM
        model = (FusionVL.load(args.fusion_ckpt) if args.fusion_ckpt else FusionVL(args.model, "base")).cuda().eval()
        model.geometry_cache = True  # VGGT once per video, not once per batch of its questions
        args.model = model.config["model_id"]
    else:
        # the default call as before; the device map only when another is asked for
        model = QwenVL(args.model) if args.device_map == "cuda" else QwenVL(args.model, device_map=args.device_map)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, n = time.time(), 0
    with open(args.out, "a") as fout:
        for vi, (path, group) in enumerate(todo.groupby("video_path", sort=False)):
            if args.no_video:
                meta = {"frames_indices": []}
            elif args.images:
                frames, idx = uniform_frames(path, args.nframes)
                vis = model.inputs.visual(frames)
                meta = {"frames_indices": idx}
                n_vis = int((vis["image_grid_thw"].prod(-1) // 4).sum())
                n_frames, frame_hw = len(frames), [frames[0].height, frames[0].width]
            elif args.sampling == "qwen":
                video, meta, vkw = model.load_video(path, nframes=args.nframes, fps=args.fps)
            else:
                indices = frame_indices(path, args.sampling, args.nframes, args.vggt_root)
                if frames_in_sheet(args):
                    check_sheet_frames(group.to_dict("records"), indices, args)
                video, meta, vkw = model.load_video_frames(path, indices)
            docs = group.to_dict("records")
            if args.no_video:
                n_vis, n_frames, frame_hw = 0, 0, None
            elif not args.images:
                n_vis = video.shape[0] * video.shape[2] * video.shape[3] // (2 * 32 * 32)  # visual tokens
                n_frames, frame_hw = int(video.shape[0]), list(video.shape[-2:])
            bs = max(1, min(args.batch_size, args.token_budget // (n_vis + 200)))
            for i in range(0, len(docs), bs):
                batch = docs[i:i + bs]
                parts = [prompt_parts(d, args) for d in batch]
                if args.no_video:
                    preds, n_tok = model.generate_text([p for _, p in parts], pres=[q for q, _ in parts],
                                                       system=system, max_new_tokens=args.max_new_tokens)
                elif args.images:
                    batch_in = {**vis, **model.inputs.text([p for _, p in parts], vis["image_grid_thw"], padding_side="left")}
                    preds = model.generate({k: v.cuda() for k, v in batch_in.items()}, max_new_tokens=args.max_new_tokens)
                    n_tok = int(batch_in["input_ids"].shape[1])
                else:
                    preds, n_tok = model.generate_video(video, meta, vkw, [p for _, p in parts],
                                                        pres=[q for q, _ in parts], system=system,
                                                        max_new_tokens=args.max_new_tokens)
                new_tokens = getattr(model, "last_new_tokens", None)  # QwenVL: (tokens, hit_limit) per reply
                prompt_tokens = getattr(model, "last_prompt_tokens", None)  # QwenVL: each input without padding
                for j, (d, p) in enumerate(zip(batch, preds)):
                    rec = {"id": int(d["id"]), "dataset": d["dataset"], "scene_name": d["scene_name"],
                           "question_type": d["question_type"], "task": task_of(d["question_type"]),
                           "question": d["question"], "options": d["options"] if isinstance(d["options"], list) else None,
                           "ground_truth": d["ground_truth"], "prediction": p,
                           "score": score_final(d, p) if args.final_answer else score(d, p),
                           "n_frames": n_frames, "frame_hw": frame_hw, "n_input_tokens": n_tok,
                           "frame_indices": list(meta["frames_indices"])}
                    if args.final_answer:
                        rec["score_first"] = score(d, p)
                    if new_tokens is not None and not args.images:
                        rec["n_new_tokens"], rec["hit_token_limit"] = new_tokens[j]  # reply length; cut off?
                    if prompt_tokens is not None and not args.images:
                        rec["n_prompt_tokens"] = int(prompt_tokens[j])  # n_input_tokens is the batch's padded length
                    fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n += len(batch)
            if vi % 20 == 0:
                print(f"[{vi + 1} videos, {n} qs, {time.time() - t0:.0f}s] {path.split('/')[-1]} "
                      + (f"frames={n_frames}x{tuple(frame_hw)}" if frame_hw else "no video") + f" tokens={n_tok}",
                      flush=True)

    res = pd.read_json(args.out, lines=True)
    res = res[res["id"].isin(df["id"])]
    summary = summarize(res)
    print(json.dumps({k: round(v, 1) for k, v in summary.items()}, indent=1))
    with open(args.out.replace(".jsonl", "_summary.json"), "w") as f:
        json.dump({"model": args.model, "protocol": "images" if args.images else "text" if args.no_video else "video", "fusion_ckpt": args.fusion_ckpt,
                   "arm": model.arm if args.images else None, "nframes": args.nframes, "sampling": args.sampling, "vggt_root": args.vggt_root,
                   "layout": args.layout, "system": system, "fps": args.fps, "max_new_tokens": args.max_new_tokens,
                   "final_answer": args.final_answer, "reasoning": args.reasoning, "split": args.split,
                   "scene_sheet": {"source": args.sheet_source, "format": args.sheet_format,
                                   "cameras": args.cameras, "time_unit": args.time_unit,
                                   "visibility": args.visibility, "step_order": args.step_order,
                                   "object_directions": args.object_directions,
                                   "metric_scale": args.metric_scale, "root": args.sheets_root}
                   if args.sheets else None, "n": len(res), **summary}, f, indent=1)


if __name__ == "__main__":
    main()
