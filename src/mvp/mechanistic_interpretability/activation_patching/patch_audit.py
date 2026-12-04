"""Audit of single patches of patch_modules.py whose effect on the margin is large: is the effect what the patch is
meant to measure? For each question and each (component, position set), with the clean run (geometry of the video)
and the mirror run (geometry of the mirrored video, patch_both.set_mirrored_geometry) of one model:

  clean_into_mirror   the mirror run with the component's output at the positions set to the clean run's values
                      (the patch of patch_modules.py)
  mirror_into_clean   the reverse: the clean run with the mirror run's values there
  self_patch          each run patched with its own values at the positions: must reproduce the run

Stored for every run: the logit of every option letter, the margin m = z_gt - logsumexp(z_alt), p_gt, the picked
letter and the top token of the vocabulary (forward_conditions.read_answer; float32 logits at the last position).

Stored for every patched run, as largest absolute differences of the recorded component values (bf16):
  site_before_edit_vs_base            the patched component's output as computed, against the unpatched run it is
                                      patched into: 0 if nothing upstream of it changed
  upstream_vs_base                    the same for every component that runs before the patched one
  after_edit_at_positions_vs_source   the value the model continued with, at the patched positions, against the
                                      run the values come from: 0 if the patch wrote what it should
  after_edit_elsewhere_vs_base        the same at all other positions, against the unpatched run: 0 if the patch
                                      wrote nowhere else
  downstream_changed                  how many of the components after the patched one differ from the unpatched run
"Before" and "after" are in the order in which the components ran (recorded by the hooks). Every hook must fire once.
size: norms of the two runs' values at the patched slice and of their difference, and their cosine.
repeat: the mirror run repeated untouched (largest difference of any component, and of the margin): the numerical floor.
pilot: the margins stored by patch_modules.py for the same question and patch (--pilot), and the differences.

  python -m mvp.mechanistic_interpretability.activation_patching.patch_audit --run 2B_v10_xa3_qknu_s0 --ids 1107 1252 --patches "mix@10|V" "mix@7|question"
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, "src")
import torch
from mvp.benchmarks.vsibench import build_prompt, load_vsibench
from mvp.fusion.inputs import uniform_frames
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.behaviour.fusion_conditions import read_answer
from mvp.mechanistic_interpretability.activation_patching.patch_tokens import sample, set_mirrored_geometry
from mvp.mechanistic_interpretability.activation_patching.patch_modules import Sites, component_sites, position_masks

ALL = slice(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, default=5750)
    ap.add_argument("--ids", type=int, nargs="+", default=[1107, 1252])
    ap.add_argument("--patches", nargs="+", default=["mix@10|V", "mix@7|question"], help="<component>@<layer>|<position set>")
    ap.add_argument("--pilot", default="results/explainability/patch_modules_mirror_test", help="results of patch_modules.py to compare with")
    ap.add_argument("--out", default="results/explainability/patch_audit")
    args = ap.parse_args()
    from mvp.fusion.model import FusionVL

    docs = sample(load_vsibench("full"), 0, [], args.ids)
    assert len(docs) == len(args.ids), "unknown question id"
    pilot = {}
    for f in glob.glob(f"{ROOT}/{args.pilot}/{args.run}/modules_shard*.jsonl"):
        pilot.update({json.loads(l)["id"]: json.loads(l) for l in open(f)})
    os.makedirs(f"{ROOT}/{args.out}", exist_ok=True)
    path = f"{ROOT}/{args.out}/{args.run}.jsonl"
    fh = open(path, "w")

    t0 = time.time()
    m = FusionVL.load(f"{ROOT}/results/train/{args.run}/branches/step{args.step}/final.pt", grad_ckpt=False)
    m = m.cuda().eval().requires_grad_(False)
    tok = m.processor.tokenizer
    assert m.vggt is not None and not m.text_queries, m.arm
    sites, _ = component_sites(m)
    assert all(p.split("|")[0] in sites for p in args.patches), args.patches
    print(f"{args.run}: arm {m.arm}, {len(sites)} components, {torch.cuda.get_device_name(0)}, loaded in {time.time() - t0:.0f}s", flush=True)
    diff = lambda a, b: (a.float() - b.float()).abs().max().item()

    for doc in docs:
        t1 = time.time()
        vis_in = m.inputs.visual(uniform_frames(doc["video_path"], 32)[0])
        text = m.inputs.text([build_prompt(doc)], vis_in["image_grid_thw"], padding_side="left")
        batch = {key: v.cuda() for key, v in {**vis_in, **text}.items()}
        ids = batch["input_ids"][0].tolist()
        S = position_masks(tok, ids, doc, m.inputs.image_token_id)
        inp = m.llm_inputs(batch)

        def run(base, record=False, patch=()):
            """One whole forward pass with the geometry of `base` ("clean" or "mirror"); patch: see Sites."""
            m._geo = None
            m.set_geometry(batch) if base == "clean" else set_mirrored_geometry(m, batch)
            try:
                with Sites(sites, record, patch) as hk, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hs = m.qwen.model(**inp, use_cache=False).last_hidden_state
            finally:
                m._geo = None
            assert hk.used == len(patch), (hk.used, len(patch))
            assert not record or set(hk.rec) == set(sites), set(sites) - set(hk.rec)
            return read_answer(m, tok, doc, hs), hk

        ans, R = {}, {}
        for base in ("clean", "mirror"):
            ans[base], hk = run(base, record=True)
            R[base] = hk.rec
        order = list(R["clean"])                                         # the components in the order they ran
        assert order == list(R["mirror"])
        again, hk = run("mirror", record=True)
        rec = {"id": int(doc["id"]), "type": doc["question_type"], "gt": str(doc["ground_truth"]).strip()[0],
               "n_input_tokens": len(ids), "order": order, "clean": ans["clean"], "mirror": ans["mirror"],
               "repeat": {"components": max(diff(hk.rec[s], R["mirror"][s]) for s in order),
                          "margin": abs(again["margin"] - ans["mirror"]["margin"])},
               "clean_vs_mirror_first_difference": next((s for s in order if diff(R["clean"][s], R["mirror"][s]) > 0), None),
               "patches": {}}
        del hk
        for spec in args.patches:
            site, row = spec.split("|")
            pos = torch.tensor(S[row], device="cuda")
            rest = torch.ones(len(ids), dtype=torch.bool, device="cuda")
            rest[pos] = False
            i = order.index(site)
            a, b = R["clean"][site][pos].float(), R["mirror"][site][pos].float()
            out = {"positions": len(S[row]), "width": int(a.shape[-1]),
                   "size": {"norm_clean": a.norm().item(), "norm_mirror": b.norm().item(), "norm_difference": (a - b).norm().item(),
                            "max_abs_difference": (a - b).abs().max().item(),
                            "cosine": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()}}
            for name, base, source in (("clean_into_mirror", "mirror", "clean"), ("mirror_into_clean", "clean", "mirror")):
                res, hk = run(base, record=True, patch=[(site, pos, ALL, R[source][site][pos])])
                B, after = R[base], hk.after[site]
                changed = [s for s in order[i + 1:] if diff(hk.rec[s], B[s]) > 0]
                out[name] = {**res, "margin_change": res["margin"] - ans[base]["margin"], "checks": {
                    "site_before_edit_vs_base": diff(hk.rec[site], B[site]),
                    "upstream_vs_base": max([diff(hk.rec[s], B[s]) for s in order[:i]], default=0.0),
                    "after_edit_at_positions_vs_source": diff(after[pos], R[source][site][pos]),
                    "after_edit_elsewhere_vs_base": diff(after[rest], B[site][rest]),
                    "downstream_changed": [len(changed), len(order) - i - 1], "first_downstream_changed": changed[0] if changed else None}}
                del hk, after
                own, _ = run(base, patch=[(site, pos, ALL, R[base][site][pos])])
                out[name]["self_patch_margin_change"] = own["margin"] - ans[base]["margin"]
            if int(doc["id"]) in pilot and spec in pilot[int(doc["id"])]["modules"]:
                p = pilot[int(doc["id"])]
                out["pilot"] = {"clean": p["clean"][0], "mirror": p["corrupt_run"][0], "clean_into_mirror": p["modules"][spec][0],
                                "difference": {"clean": ans["clean"]["margin"] - p["clean"][0], "mirror": ans["mirror"]["margin"] - p["corrupt_run"][0],
                                               "clean_into_mirror": out["clean_into_mirror"]["margin"] - p["modules"][spec][0]}}
            rec["patches"][spec] = out
            fmt = lambda r: f"{r['margin']:+.2f} {r['pick']} " + " ".join(f"{k}={v:.2f}" for k, v in r["logits"].items())
            print(f"  {doc['id']} gt {rec['gt']} {spec} ({out['positions']} positions)\n    clean             {fmt(ans['clean'])}\n"
                  f"    mirror            {fmt(ans['mirror'])}\n    clean into mirror {fmt(out['clean_into_mirror'])}\n"
                  f"    mirror into clean {fmt(out['mirror_into_clean'])}\n    checks {out['clean_into_mirror']['checks']}\n"
                  f"           {out['mirror_into_clean']['checks']}\n    size {out['size']} pilot {out.get('pilot', {}).get('difference')}", flush=True)
        rec["seconds"] = time.time() - t1
        fh.write(json.dumps(rec) + "\n"); fh.flush()
        del R
    print(f"done {time.time() - t0:.0f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
