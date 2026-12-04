"""Head patching between the clean run and the donor runs of one model (contrast C: the VGGT donor intervention).
Runs, directions, scores, hooks and batches are those of patch_donor.py (its Question and Hooks are used unchanged);
this file adds the unit list of the heads, the head screen, patches of several heads at once and their checks.

Units. A unit is (head, layer, position mask):
  decoder head   head h of the token mixer of decoder layer l: the slice [h * w, (h + 1) * w) of the input of the mixer's
                 output projection (site mixh@l; softmax attention: 8 heads of width 256, Gated DeltaNet: 16 heads of
                 width 128), patched at one of the three broad masks V, T_wo_last, last
  fusion head    head h of AlignedXAttn after decoder layer l (site xah@l, xattn_aligned only), patched at V: the module
                 runs on the visual tokens only
The unit list is built from the loaded checkpoint (head_units) and written to <out>/<run>/heads_units.json. A decoder
layer up to the first fusion layer has the same input in every run (the first fusion update is added after it), so a
patch of its heads changes nothing: these units are not run. Per question the stored values of these sites are checked
to be exactly equal in the clean and in every donor run (check noop/expected_units_identical); their effect is 0.

Stages (--stage)
  screen   every unit that is run, alone: one patched pass per (donor, direction, head, mask).
           SpaceTime-VLM (2B_v10_xa3_qknu): (320 * 3 + 48) * 3 * 2 = 6,048 passes per question; additive: 5,760.
  sets     named sets of units (--sets file.json: {"sets": {name: [[site, head or null, mask], ...]}}), every set
           patched jointly in one pass per (donor, direction). head null is the whole site (mix@l, mlp@l, fuse@l, ...),
           so the parent module of a set can be run next to it.
Questions (--ids): the parts of head_screen.json (head_screen_prep.py): screen (30), validation (25) or all (55).
Output <out>/<run>/heads_<tag>_shard{k}of{n}.jsonl, one line per question (a rerun skips finished questions), and
heads_<tag>_summary_shard{k}of{n}.json with the merged checks; exit code 1 if a check fails.

Checks of every question (kinds and tolerances of patch_donor.py, plus "parent": TOL_PARENT logits)
  parent/all_heads_against_module/<family>
                   all heads of a module patched in one pass, one patch per head slice, against the patch of the whole
                   module (mix@l, or fuse@l for a fusion site) at the same mask, donor and direction, in the same scan:
                   largest difference of an option logit ("parent"). Layers CHECK_LAYERS (10 DeltaNet, 11 softmax) at
                   the three masks and every fusion site at V; with --full-checks all 24 decoder layers.
  parent/module_against_stored_map
                   the same module patch against the row of the stored broad map of this question (another job; "logit")
  stored/baseline  the baselines against those of the stored broad map ("logit")
  noop/expected_units_identical   see above ("hard")
  batch/rows_of_a_baseline_agree, batch/unpatched_rows_equal_baseline ("logit"), batch_size/baseline_against_one_row
With --full-checks also, inside the hook, in passes of --batch rows (first donor, both directions):
  hook/selected_equal_source              the patched slice equals the source values ("hard")
  hook/others_untouched                   every other entry of the site, in every row, is unchanged ("hard")
  hook/other_heads_at_patched_positions   the other heads of the row, at the patched positions, are unchanged ("hard")
  hook/received_equals_stored_recipient   rows without a patch upstream receive the recipient's stored value ("tensor")
for one head and for all heads of a softmax layer, a DeltaNet layer and the first fusion site at every mask, and for
one batch with a different site in every row; and the timing of passes with 1, 8 and 32 head patches.

  python -m mvp.mechanistic_interpretability.activation_patching.patch_heads --run 2B_v10_xa3_qknu_s0 --stage screen --rev $(git rev-parse HEAD)
"""
import argparse, glob, hashlib, json, os, sys, time
sys.path.insert(0, "src")
import torch
from mvp.benchmarks.vsibench import load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.explain import ROOT
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample
from mvp.mechanistic_interpretability.activation_patching.patch_donor import ALL, BROAD_MASKS, CHECK_LAYERS, CODE, FRAMES, TOL, Checks, Question, file_sha, tdiff
from mvp.mechanistic_interpretability.activation_patching.patch_modules import component_sites

TOL_PARENT = 1e-3                       # logits; all heads of a module against the module, within one scan
TOLS = {**TOL, "parent": TOL_PARENT}
SHOWN = {k: v for k, v in TOLS.items() if k != "info"}                    # "info" is reported and never fails
CODE = CODE + ["src/mvp/mechanistic_interpretability/activation_patching/patch_heads.py", "src/mvp/mechanistic_interpretability/activation_patching/head_screen_prep.py"]
TIME_SIZES, TIME_JOBS = [1, 8, 32], 64


def failed(ck):
    return sorted(n for n, it in ck.items.items() if it["nan"] or not it["max"] <= TOLS[it["kind"]])


def zd(a, b):
    return (a - b).abs().max().item()


def directions(q):
    """(donor, direction, recipient run, source run)"""
    return [(d, name, rcp, src) for d in q.donors for name, rcp, src in (("D<-C", d, "clean"), ("C<-D", "clean", d))]


def head_units(m, sites, heads, fusion):
    """Every head of the checkpoint: site, layer, family, head, width, the masks it is patched at, and whether it is run."""
    U = []
    for l, layer in enumerate(m.qwen.model.language_model.layers):
        family = "softmax" if layer.block_type == "full_attention" else "deltanet"
        nh, w = heads[f"mixh@{l}"]
        assert nh * w == sites[f"mixh@{l}"][0].in_features
        same = l <= fusion[0]
        why = f"the first fusion update is added after decoder layer {fusion[0]}, so the input of this layer is the same in every run"
        U += [{"site": f"mixh@{l}", "layer": l, "family": family, "head": h, "width": w, "masks": list(BROAD_MASKS), "run": not same,
               "reason": why if same else ""} for h in range(nh)]
    for l in fusion:
        if f"xah@{l}" in heads:
            nh, w = heads[f"xah@{l}"]
            assert nh * w == sites[f"xah@{l}"][0].in_features
            U += [{"site": f"xah@{l}", "layer": l, "family": "fusion", "head": h, "width": w, "masks": ["V"], "run": True, "reason": ""}
                  for h in range(nh)]
    return U


def unit_counts(U):
    out = {}
    for u in U:
        c = out.setdefault(u["family"], {"heads": 0, "heads_run": 0, "heads_not_run": 0, "layers": [], "layers_not_run": [], "units_run": 0})
        c["heads"] += 1
        c["heads_run" if u["run"] else "heads_not_run"] += 1
        c["units_run"] += len(u["masks"]) * u["run"]
        for key, on in (("layers", True), ("layers_not_run", not u["run"])):
            if on and u["layer"] not in c[key]:
                c[key].append(u["layer"])
    out["all"] = {k: sum(c[k] for c in out.values()) for k in ("heads", "heads_run", "heads_not_run", "units_run")}
    return out


def screen_jobs(q, U):
    """[(key, (recipient, [piece]))], key = (donor, direction, site, head, mask): every unit that is run, alone."""
    return [((d, direction, u["site"], u["head"], mk), (rcp, [(u["site"], mk, src, u["head"])]))
            for d, direction, rcp, src in directions(q) for u in U if u["run"] for mk in u["masks"]]


def set_jobs(q, sets):
    """[(key, (recipient, [piece]))], key = (donor, direction, set name): every set jointly."""
    return [((d, direction, name), (rcp, [(site, mk, src, head) for site, head, mk in members]))
            for d, direction, rcp, src in directions(q) for name, members in sets.items()]


def parent_jobs(q, layers):
    """All heads of a module in one pass (one piece per head) and the patch of the module itself.
    key = (donor, direction, module site, mask, "heads" | "module")."""
    jobs = []
    for d, direction, rcp, src in directions(q):
        pairs = [(f"mixh@{l}", f"mix@{l}", mk) for l in layers for mk in BROAD_MASKS]
        if q.aligned:
            pairs += [(f"xah@{l}", f"fuse@{l}", "V") for l in q.fusion]
        for hs, mod, mk in pairs:
            jobs.append(((d, direction, mod, mk, "heads"), (rcp, [(hs, mk, src, h) for h in range(q.heads[hs][0])])))
            jobs.append(((d, direction, mod, mk, "module"), (rcp, [(mod, mk, src, None)])))
    return jobs


def identical_patches(q, U):
    """(donor, site, head, mask) of every unit whose stored values are exactly equal in the clean run and in the donor
    run at the patched positions: such a patch writes what is already there, in both directions."""
    out = set()
    for site in sorted({u["site"] for u in U}):
        nh, w = q.heads[site]
        for mk in next(u["masks"] for u in U if u["site"] == site):
            pos = q.NV if site.startswith("xah@") else q.IX[mk]
            c = q.REC["clean"][site][pos]
            for d in q.donors:
                same = (q.REC[d][site][pos] == c).view(len(pos), nh, w).all(2).all(0)
                out |= {(d, site, h, mk) for h in range(nh) if same[h]}
    return out


def at_hook(q, ck, rcp, pieces, tag, rows):
    """Inside the hook of every patched site. pieces: [(row, piece)]."""
    patch = [(row, *p) for row, p in pieces]
    _, hk = q.forward(rcp, patch, rows=rows, keep=True)
    for name, after in hk.after.items():
        before, sel = hk.before[name], torch.zeros_like(after, dtype=torch.bool)
        here = [(row, pos, sl, val) for row, site, pos, sl, val in patch if site == name]
        for row, pos, sl, val in here:
            sel[row, pos, sl] = True
            ck.add("hook/selected_equal_source", "hard", float(not torch.equal(after[row, pos, sl], val.to(after.dtype))), f"{tag} {name} row {row}")
            if sl != ALL and sum(r == row for r, *_ in here) == 1:
                rest = torch.ones(after.shape[-1], dtype=torch.bool, device=after.device)
                rest[sl] = False
                ck.add("hook/other_heads_at_patched_positions", "hard",
                       float(not torch.equal(after[row, pos][:, rest], before[row, pos][:, rest])), f"{tag} {name} row {row}")
        ck.add("hook/others_untouched", "hard", float(not torch.equal(after[~sel], before[~sel])), f"{tag} {name}")
        for row in range(rows):  # a row whose patches are all at this site has nothing patched upstream of it
            if all(site == name for r, site, *_ in patch if r == row):
                ck.add("hook/received_equals_stored_recipient", "tensor", tdiff(before[row], q.REC[rcp][name]), f"{tag} {name} row {row}")


def hook_checks(q, ck, B):
    picks = [(f"mixh@{l}", 1, BROAD_MASKS) for l in CHECK_LAYERS] + ([(f"xah@{q.fusion[0]}", 3, ["V"])] if q.aligned else [])
    for rcp, src in ((q.donors[0], "clean"), ("clean", q.donors[0])):
        for site, head, masks in picks:
            for mk in masks:
                at_hook(q, ck, rcp, [(B // 2, q.piece(site, mk, src, head))], f"{rcp}<-{src} {mk} one head", B)
                at_hook(q, ck, rcp, [(B - 1, q.piece(site, mk, src, h)) for h in range(q.heads[site][0])], f"{rcp}<-{src} {mk} all heads", B)
        # one batch as in a scan: another unit in every row but the last, which stays unpatched
        cells = [(site, (head + row) % q.heads[site][0], masks[row % len(masks)]) for row, (site, head, masks) in
                 zip(range(B - 1), picks * B)]
        at_hook(q, ck, rcp, [(row, q.piece(site, mk, src, head)) for row, (site, head, mk) in enumerate(cells)], f"{rcp}<-{src} batch", B)


def timing(q, U, B):
    """Seconds per patched pass by the number of head patches in the pass (first donor, D<-C; TIME_JOBS passes each)."""
    run = [(u["site"], u["head"], mk) for u in U if u["run"] for mk in u["masks"]]
    step = 101                                                           # coprime to the number of units: spreads the picks
    assert len(run) % step and max(TIME_SIZES) <= len(run)
    out = []
    q.forward(q.donors[0], rows=B)
    for size in TIME_SIZES:
        sets = {str(j): [run[(j * size + i) * step % len(run)] for i in range(size)] for j in range(TIME_JOBS)}
        jobs = [j for k, j in set_jobs(q, sets) if k[0] == q.donors[0] and k[1] == "D<-C"]
        torch.cuda.synchronize(); t0 = time.time()
        q.scan(jobs, B)
        torch.cuda.synchronize(); dt = time.time() - t0
        out.append({"head_patches_per_pass": size, "passes": len(jobs), "batch": B, "seconds_per_patched_pass": dt / len(jobs)})
        print("   timing", json.dumps(out[-1]), flush=True)
    return out


def stored_broad(folder, ids):
    """The baselines and the module rows of the stored broad map of every question: {id: {...}}."""
    S = {}
    for f in sorted(glob.glob(f"{folder}/broad_shard*of*.jsonl")):
        for r in map(json.loads, open(f)):
            if r["id"] in ids:
                S[r["id"]] = {"letters": r["letters"], "baseline": {s: v["z"] for s, v in r["baseline"].items()},
                              "rows": {(x["donor"], x["dir"], x["site"], x["mask"]): x["z"] for x in r["rows"]}}
    return S


def merge(records):
    out = {}
    for r in records:
        for name, it in r["checks"].items():
            mg = out.setdefault(name, {"kind": it["kind"], "tolerance": SHOWN.get(it["kind"]), "n": 0, "nonzero": 0, "nan": 0, "max": 0.0, "worst": ""})
            mg["n"] += it["n"]; mg["nonzero"] += it["nonzero"]; mg["nan"] += it["nan"]
            if it["max"] >= mg["max"]:
                mg["max"], mg["worst"] = it["max"], f"{r['id']}: {it['worst']}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--stage", choices=["screen", "sets"], required=True)
    ap.add_argument("--ids", choices=["screen", "validation", "all"], default="screen", help="part of head_screen.json")
    ap.add_argument("--sets", help="stage sets: JSON file with the named sets")
    ap.add_argument("--tag", help="name of the output files (default: the stage, with the part of --ids if it is not screen)")
    ap.add_argument("--full-checks", action="store_true", help="parent check on all layers, the checks inside the hook, the timing")
    ap.add_argument("--batch", type=int, default=8, help="rows per forward pass of a scan (8: as the stored broad map)")
    ap.add_argument("--split", default="results/explainability/patch_donor/split.json")
    ap.add_argument("--screen", default="results/explainability/patch_donor/head_screen.json")
    ap.add_argument("--prep", default="results/explainability/forward_conditions", help="folder of donors.json")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th video starting at k")
    ap.add_argument("--limit", type=int, help="stop after this many questions (smoke test)")
    ap.add_argument("--rev", default="", help="commit of the code that runs")
    ap.add_argument("--out", default="results/explainability/patch_donor")
    args = ap.parse_args()
    k, n = map(int, args.shard.split("/"))
    tag = args.tag or (args.stage if args.ids == "screen" else f"{args.stage}_{args.ids}")
    assert (args.stage == "sets") == bool(args.sets), "--sets goes with --stage sets"
    from mvp.fusion.model import ALIGNED, FusionVL
    import transformers

    split, parts = json.load(open(f"{ROOT}/{args.split}")), json.load(open(f"{ROOT}/{args.screen}"))
    assert parts["split_sha256"] == file_sha(f"{ROOT}/{args.split}"), "head_screen.json was made from another split.json"
    ids = sorted(parts["screen"]["ids"] + parts["validation"]["ids"]) if args.ids == "all" else parts[args.ids]["ids"]
    docs = sample(load_vsibench("full"), 0, [], ids)
    assert len(docs) == len(ids) and all(split["videos"][d["scene_name"]]["partition"] == "discovery" for d in docs)
    videos = sorted({d["video_path"] for d in docs})
    assert len(videos) == len(docs)
    docs = [d for d in docs if videos.index(d["video_path"]) % n == k]
    rel = lambda v: os.path.relpath(v, ROOT)
    donors = json.load(open(f"{ROOT}/{args.prep}/donors.json"))["donors"]
    out = f"{ROOT}/{args.out}/{args.run}"
    os.makedirs(out, exist_ok=True)
    path = f"{out}/heads_{tag}_shard{k}of{n}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    fh = open(path, "a")
    print(f"{args.run}: stage {args.stage}, tag {tag}, part {args.ids}: {len(docs)} questions in shard {k}/{n}, {len(done)} done, "
          f"batch {args.batch}, full checks {args.full_checks}", flush=True)

    t0 = time.time()
    ckpt = f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt"
    m = FusionVL.load(ckpt, grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    assert m.vggt is not None and m.arm in ("additive", "xattn_aligned") and not m.text_queries, m.arm
    sites, heads = component_sites(m)
    n_layers = len(m.qwen.model.language_model.layers)
    fusion = sorted(m.pairs)
    aligned = m.arm in ALIGNED
    U = head_units(m, sites, heads, fusion)
    counts = unit_counts(U)
    config = {"run": args.run, "step": args.step, "checkpoint": rel(os.path.realpath(ckpt)), "checkpoint_sha256": file_sha(ckpt),
              "arm": m.arm, "fusion_after": fusion, "model_config": m.config, "frames": FRAMES, "batch": args.batch,
              "precision": "bfloat16 autocast, option logits in float32", "use_cache": False,
              "attn_implementation": getattr(m.qwen.config, "_attn_implementation", None), "tokenizer": m.processor.tokenizer.name_or_path,
              "gpu": torch.cuda.get_device_name(0), "host": os.uname().nodename, "torch": torch.__version__, "cuda": torch.version.cuda,
              "transformers": transformers.__version__, "code_rev": args.rev, "code_sha256": {f: file_sha(f"{ROOT}/{f}") for f in CODE},
              "split_sha256": file_sha(f"{ROOT}/{args.split}"), "head_screen_sha256": file_sha(f"{ROOT}/{args.screen}"),
              "donors_sha256": file_sha(f"{ROOT}/{args.prep}/donors.json"), "stage": args.stage, "ids": args.ids, "tag": tag,
              "full_checks": args.full_checks, "masks": BROAD_MASKS, "tolerance": SHOWN, "unit_counts": counts}
    print(f"arm {m.arm}, fusion after layers {fusion}, {config['gpu']} on {config['host']}, loaded in {time.time() - t0:.0f}s", flush=True)
    print("units", json.dumps(counts), flush=True)
    units_file = {"run": args.run, "step": args.step, "checkpoint": config["checkpoint"], "checkpoint_sha256": config["checkpoint_sha256"],
                  "arm": m.arm, "fusion_after": fusion, "counts": counts, "units": U}
    tmp = f"{out}/heads_units.json.{os.getpid()}"
    json.dump(units_file, open(tmp, "w"), indent=1)
    os.replace(tmp, f"{out}/heads_units.json")

    check_layers = list(range(n_layers)) if args.full_checks else CHECK_LAYERS
    record = {f"{c}@{l}" for c in ("mix", "mixh") for l in check_layers}
    if aligned:
        record |= {f"{c}@{l}" for c in ("fusion", "xah") for l in fusion}
    sets = None
    if args.stage == "screen":
        record |= {u["site"] for u in U}
    else:
        sets = {name: [tuple(x) for x in members] for name, members in json.load(open(args.sets))["sets"].items()}
        config.update(sets_file=args.sets, sets_sha256=file_sha(args.sets), n_sets=len(sets))
        for name, members in sets.items():
            assert len(set(members)) == len(members), name
            for site, head, mk in members:
                kind = site.split("@")[0]
                assert kind == "fuse" or site in sites, (name, site)
                assert mk == "V" if kind in ("fuse", "fusion", "xah") else mk in BROAD_MASKS, (name, site, mk)
                assert head is None or (site in heads and 0 <= head < heads[site][0]), (name, site, head)
                if kind != "fuse":
                    record.add(site)
    record = sorted(record)
    json.dump(config, open(f"{out}/heads_{tag}_config_shard{k}of{n}.json", "w"), indent=1, default=str)
    stored = stored_broad(out, {int(d["id"]) for d in docs})

    written, bad, extra = 0, [], {}
    for qi, doc in enumerate(docs):
        if int(doc["id"]) in done or (args.limit and written >= args.limit):
            continue
        t1 = time.time()
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        video = doc["video_path"]
        frames, frame_idx = uniform_frames(video, FRAMES)
        vis_in = m.inputs.visual(frames)
        donor_images, donor_frames = {}, {}
        for j, dv in enumerate(donors[rel(video)]):
            fr, donor_frames[f"donor{j + 1}"] = uniform_frames(f"{ROOT}/{dv}", FRAMES)
            d = m.inputs.visual(fr)
            assert torch.equal(d["image_grid_thw"], vis_in["image_grid_thw"]), (video, dv, "token grid differs")
            assert d["vggt_images"].shape == vis_in["vggt_images"].shape, (video, dv, "VGGT input shape differs")
            donor_images[f"donor{j + 1}"] = d["vggt_images"].cuda()
        t_load = time.time() - t1
        q = Question(m, sites, heads, doc, vis_in, donor_images, record, off=False)
        B, ck = args.batch, Checks()
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "dataset": doc["dataset"], "video": rel(video), "gt": q.gt,
               "options": list(doc["options"]), "letters": q.letters, "prompt_sha256": hashlib.sha256(q.prompt.encode("utf-8")).hexdigest(),
               "input_ids_sha256": hashlib.sha256(json.dumps(q.ids).encode()).hexdigest(), "n_input_tokens": len(q.ids),
               "grid_thw": vis_in["image_grid_thw"].tolist(), "frame_indices": [int(i) for i in frame_idx],
               "donors": {c: donors[rel(video)][int(c[5:]) - 1] for c in q.donors},
               "donor_frame_indices": {c: [int(i) for i in v] for c, v in donor_frames.items()},
               "n": {s: len(q.S[s]) for s in ("system", "V", "M", "T", "T_wo_last", "last")}, "stage": args.stage, "config": config,
               "one_row": {s: q.read(z) for s, z in q.Z.items()},
               "cache": {"seconds_load_and_preprocess_videos": t_load, "seconds_vision_tower": q.t["vision_tower"],
                         "seconds_geometry_clean_and_donors": q.t["geometry"], "seconds_record_runs": q.t["record_runs"],
                         "record_runs": len(q.states), "stored_sites_per_run": len(record), "stored_gb": q.cached_bytes / 2**30}}
        mark = lambda v: (v.double().sum().item(), v.double().square().sum().item())
        fp = {(s, nm): mark(v) for s, r in q.REC.items() for nm, v in r.items()}

        base = q.baselines(B)
        rec["baseline"] = {s: q.read(z) for s, (z, _) in base.items()}
        for s, (z, spread) in base.items():
            ck.add("batch/rows_of_a_baseline_agree", "logit", spread, s)
            ck.add("batch_size/baseline_against_one_row", "info", zd(z, q.Z[s]), s)
        old = stored.get(rec["id"])
        if old is not None:
            assert old["letters"] == q.letters
            for s, (z, _) in base.items():
                ck.add("stored/baseline", "logit", zd(z, torch.tensor(old["baseline"][s])), s)

        # the units that are not run change nothing; the units that are run and would change nothing are listed
        if args.stage == "screen":
            same = identical_patches(q, U)
            for u in U:
                if not u["run"]:
                    for d in q.donors:
                        for mk in u["masks"]:
                            ck.add("noop/expected_units_identical", "hard", float((d, u["site"], u["head"], mk) not in same), f"{d} {u['site']} head {u['head']} {mk}")
            rec["not_run"] = sorted({u["site"] for u in U if not u["run"]})
            rec["identical_patches_run"] = sorted([d, u["site"], u["head"], mk] for u in U if u["run"] for mk in u["masks"] for d in q.donors
                                                  if (d, u["site"], u["head"], mk) in same)

        # the scan of the stage
        jobs = screen_jobs(q, U) if args.stage == "screen" else set_jobs(q, sets)
        torch.cuda.synchronize(); t2 = time.time()
        zs, pad = q.scan([j for _, j in jobs], B, base)
        torch.cuda.synchronize(); dt = time.time() - t2
        ck.add("batch/unpatched_rows_equal_baseline", "logit", pad, args.stage)
        if args.stage == "screen":
            rec["rows"] = [{"donor": key[0], "dir": key[1], "site": key[2], "head": key[3], "mask": key[4], **q.read(z)} for (key, _), z in zip(jobs, zs)]
        else:
            rec["rows"] = [{"donor": key[0], "dir": key[1], "set": key[2], **q.read(z)} for (key, _), z in zip(jobs, zs)]
        rec["patched_passes"], rec["seconds_scan"], rec["seconds_per_patched_pass"] = len(jobs), dt, dt / len(jobs)

        # all heads of a module against the module, and the module against the stored broad map
        par = parent_jobs(q, check_layers)
        zp, pad = q.scan([j for _, j in par], B, base)
        ck.add("batch/unpatched_rows_equal_baseline", "logit", pad, "parent")
        P = {key: z for (key, _), z in zip(par, zp)}
        family = {f"mix@{u['layer']}": u["family"] for u in U if u["family"] != "fusion"}
        rec["parent"] = []
        for (d, direction, mod, mk, which), z in P.items():
            if which != "heads":
                continue
            zm = P[(d, direction, mod, mk, "module")]
            fam = family.get(mod, "fusion")
            ck.add(f"parent/all_heads_against_module/{fam}", "parent", zd(z, zm), f"{d} {direction} {mod} {mk}")
            if old is not None and (d, direction, mod, mk) in old["rows"]:
                ck.add("parent/module_against_stored_map", "logit", zd(zm, torch.tensor(old["rows"][(d, direction, mod, mk)])), f"{d} {direction} {mod} {mk}")
            rec["parent"].append({"donor": d, "dir": direction, "site": mod, "mask": mk, "family": fam, "heads": q.read(z), "module": q.read(zm)})
        rec["parent_passes"] = len(par)

        if args.full_checks:
            hook_checks(q, ck, B)
            if written == 0 and args.stage == "screen":
                rec["timing"] = extra["timing"] = timing(q, U, B)
        for (s, nm), v in fp.items():
            ck.add("sources/unchanged", "hard", float(mark(q.REC[s][nm]) != v), f"{s} {nm}")
        rec["checks"], rec["failed"] = ck.items, failed(ck)
        bad += [(rec["id"], f) for f in rec["failed"]]
        rec["seconds"], rec["peak_gb"] = time.time() - t1, torch.cuda.max_memory_allocated() / 2**30
        fh.write(json.dumps(rec, default=str) + "\n"); fh.flush()
        written += 1
        par_max = max(it["max"] for nm, it in ck.items.items() if nm.startswith("parent/all_heads"))
        print(f"  [{qi + 1}/{len(docs)}] {doc['id']} gt {q.gt} m clean {rec['baseline']['clean']['m']:+.2f} donors "
              f"{[round(rec['baseline'][d]['m'], 2) for d in q.donors]} {len(jobs)} patched passes {dt / len(jobs):.3f}s each, "
              f"{len(par)} parent passes, heads against module {par_max:.2g}, checks {len(ck.items)}, failed {rec['failed']} "
              f"{rec['seconds']:.0f}s (total {time.time() - t0:.0f}s) peak {rec['peak_gb']:.0f} GB, stored {q.cached_bytes / 2**30:.1f} GB", flush=True)
        del q
    fh.close()

    R = [json.loads(l) for l in open(path)]
    merged = merge(R)
    bad = sorted({(r["id"], f) for r in R for f in r["failed"]})
    summary = {"run": args.run, "tag": tag, "stage": args.stage, "questions": [r["id"] for r in R], "questions_of_the_shard": len(docs),
               "passed": not bad, "failed": bad, "tolerance": SHOWN, "checks": merged, "unit_counts": counts,
               "patched_passes_per_question": sorted({r["patched_passes"] for r in R}),
               "seconds_per_patched_pass": {r["id"]: r["seconds_per_patched_pass"] for r in R},
               "seconds_per_question": {r["id"]: r["seconds"] for r in R}, "peak_gb": max((r["peak_gb"] for r in R), default=None),
               "timing": next((r["timing"] for r in R if "timing" in r), None), "gpu": config["gpu"], "host": config["host"], "code_rev": args.rev}
    json.dump(summary, open(f"{out}/heads_{tag}_summary_shard{k}of{n}.json", "w"), indent=1)
    for name, it in sorted(merged.items()):
        print(f"  {name:48s} {it['kind']:6s} n {it['n']:6d} nonzero {it['nonzero']:6d} nan {it['nan']} max {it['max']:.3g}  {it['worst'] if it['max'] or it['nan'] else ''}", flush=True)
    print("CHECKS", "PASSED" if not bad else f"FAILED: {bad}", f"({len(R)} of {len(docs)} questions)", flush=True)
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
