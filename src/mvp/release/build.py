"""Export one trained xattn_aligned (pe="3d") checkpoint as a self-contained Hugging Face repo, and verify it.

  python -m mvp.release.build --size 2B --out data/release/SpaceTimeVLM-2B

  1. reference: the checkpoint as trained (FusionVL, LoRA unmerged) answers a few VSI-Bench questions per question
     type (32 frames, one question per batch); answers and first-step logits are kept;
  2. merge: LoRA folded into Qwen's weights (routed experts exactly as PEFT folds them at run time); one state dict
     with Qwen's names plus geometry.{vggt, point_head, mergers, aligned};
  3. write: code (hub/*.py and VGGT's modules, flattened), config, weights (save_pretrained), processor, generation
     config, licenses, model card;
  4. verify: reload with the model card's lines (AutoModel, trust_remote_code), every tensor bitwise equal to step 2,
     the same questions again, through prepare/answer and through chat() on the video file. Report in verify.json.
"""
import argparse
import gc
import json
import os
import re
import shutil
import time
from pathlib import Path

import torch

from mvp.benchmarks.vsibench import build_prompt, load_vsibench, score
from mvp.release import card

HUB = Path(__file__).parent / "hub"
VGGT_SRC = Path(__file__).resolve().parents[3] / "third_party" / "vggt"
# VGGT modules needed by the aggregator and the point head, flattened into the repo root (remote code is flat)
VGGT_FILES = ["models/aggregator.py", "layers/__init__.py", "layers/mlp.py", "layers/patch_embed.py",
              "layers/swiglu_ffn.py", "layers/drop_path.py", "layers/layer_scale.py", "layers/attention.py",
              "layers/block.py", "layers/rope.py", "layers/vision_transformer.py", "heads/dpt_head.py",
              "heads/head_act.py", "heads/utils.py"]
CKPT = "results/train/{size}_ext500_xa3_nu_s0/branches/step16451"
CLASSES = {False: ("SpaceTimeVLMConfig", "SpaceTimeVLMForConditionalGeneration"),
           True: ("SpaceTimeVLMMoeConfig", "SpaceTimeVLMMoeForConditionalGeneration")}


def flat_name(rel):
    d, f = rel.split("/")
    return f"vggt_{d}.py" if f == "__init__.py" else f"vggt_{d}_{f}"


def flatten_imports(text, rel):
    """Rewrite VGGT's package imports to the flat file names; nothing else changes."""
    d = rel.split("/")[0]

    def mod(path):  # "vggt.layers.block" / ".block" / "." (in package d) -> flat module name
        if path.startswith("vggt."):
            parts = path.split(".")[1:]
            return "vggt_" + "_".join(parts)
        rest = path.lstrip(".")
        return f"vggt_{d}" + (f"_{rest}" if rest else "")

    def sub(m):
        return f"{m.group(1)}from .{mod(m.group(2))} import"

    out = re.sub(r"^(\s*)from\s+(vggt(?:\.\w+)+|\.\w*)\s+import", sub, text, flags=re.M)
    assert "from vggt" not in out and "import vggt" not in out, rel
    return out


def write_code(out):
    for f in ("configuration_spacetimevlm.py", "modeling_spacetimevlm.py"):
        shutil.copy(HUB / f, out / f)
    for rel in VGGT_FILES:
        text = (VGGT_SRC / "vggt" / rel).read_text()
        header = f"# Copied from facebookresearch/vggt, vggt/{rel}; only the imports are changed (flat module names).\n"
        (out / flat_name(rel)).write_text(header + flatten_imports(text, rel))


def questions(n_per_type, seed=0):
    df = load_vsibench("full")
    df = df.groupby("question_type", group_keys=False).apply(lambda g: g.sample(n_per_type, random_state=seed))
    return df.to_dict("records")


def run_reference(fusion, docs, frames_of):
    """FusionVL (LoRA unmerged), one question per batch: answers and first-step logits."""
    from mvp.fusion.model import stop_tokens
    res = []
    for d in docs:
        frames = frames_of(d["video_path"])
        b = {k: v.cuda() for k, v in fusion.inputs.build(frames, [build_prompt(d)], padding_side="left").items()}
        fusion._geo = fusion._rows = None
        fusion.set_geometry(b)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = fusion.qwen.generate(**fusion.llm_inputs(b), max_new_tokens=16, do_sample=False, temperature=None,
                                           top_p=None, top_k=None, output_logits=True, return_dict_in_generate=True,
                                           **stop_tokens(fusion.processor.tokenizer))
        finally:
            fusion._geo = None
        pred = fusion.processor.batch_decode(out.sequences[:, b["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        res.append({"pred": pred, "logits": out.logits[0][0].float().cpu(), "input_ids": b["input_ids"].cpu(),
                    "pixel_values": b["pixel_values"].cpu(), "vggt_images": b["vggt_images"].cpu()})
    return res


@torch.no_grad()
def merge_lora(qwen):
    """Fold every LoRA into its base weight, in place. Linear: W + B A * scaling in float32, rounded to W's dtype once.
    Routed experts (PEFT ParamWrapper): the exact tensor PEFT uses at run time (_activate_lora's proxy)."""
    from peft.tuners.lora.layer import Linear as LoraLinear, ParamWrapper, _LoraFactorsProxy, _LoraParameterProxy
    from peft.utils.constants import UPCAST_DTYPES
    n_lin = n_exp = 0
    for _, m in qwen.named_modules():
        if isinstance(m, ParamWrapper):
            assert list(m.lora_A) == ["default"]
            p = m.get_param()
            low = any(getattr(torch, t, None) == p.dtype for t in UPCAST_DTYPES)
            proxy = (_LoraFactorsProxy(*m.get_delta_factors("default")) if m.num_experts > 1 and not low
                     else _LoraParameterProxy(m.get_delta_weight("default")))
            p.data = proxy(p.data)
            n_exp += 1
        elif isinstance(m, LoraLinear):
            assert list(m.lora_A) == ["default"]
            W = m.base_layer.weight
            W.data = (W.data.float() + m.get_delta_weight("default").float()).to(W.dtype)
            n_lin += 1
    return n_lin, n_exp


def clean_state(fusion):
    """FusionVL's state dict (after merge_lora) under the released model's names."""
    prefixes = {"qwen.": "", "vggt.": "geometry.vggt.", "point_head.": "geometry.point_head.",
                "mergers.": "geometry.mergers.", "aligned.": "geometry.aligned."}
    out = {}
    for n, t in fusion.state_dict().items():
        if "lora_" in n:
            continue
        head = next(p for p in prefixes if n.startswith(p))
        name = prefixes[head] + n[len(head):].replace(".base_layer", "")
        assert name not in out, name
        out[name] = t.detach().to("cpu", copy=True)
    return out


def make_config(cfg_cls, model_id, moe):
    from transformers import AutoConfig
    base = AutoConfig.from_pretrained(model_id).to_dict()
    for k in ("model_type", "architectures", "transformers_version", "auto_map", "_name_or_path"):
        base.pop(k, None)
    cfg = cfg_cls(**base)
    c, m = CLASSES[moe]
    cfg.architectures = [m]
    cfg.auto_map = {"AutoConfig": f"configuration_spacetimevlm.{c}", "AutoModel": f"modeling_spacetimevlm.{m}",
                    "AutoModelForImageTextToText": f"modeling_spacetimevlm.{m}"}
    cfg.dtype = torch.bfloat16
    return cfg


def snapshot(repo):
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, local_files_only=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=card.SIZES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-type", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    out = Path(args.out)
    assert not out.exists(), f"{out} exists"
    out.mkdir(parents=True)
    ckpt = Path(CKPT.format(size=args.size))
    report = {"size": args.size, "checkpoint": str(ckpt / "final.pt"), "transformers": __import__("transformers").__version__,
              "gpu": torch.cuda.get_device_name()}

    from mvp.fusion.inputs import uniform_frames
    from mvp.fusion.model import FusionVL
    docs = questions(args.per_type)
    cache = {}
    frames_of = lambda p: cache.setdefault(p, uniform_frames(p, 32)[0])
    stored = {r["id"]: r for r in map(json.loads, open(ckpt / "eval" / "vsi_f32_full.jsonl"))}

    # 1. reference
    fusion = FusionVL.load(str(ckpt / "final.pt")).cuda().eval()
    cfg = fusion.config
    assert cfg["arm"] == "xattn_aligned" and cfg["pe"] == "3d" and not cfg.get("text_queries"), cfg
    model_id = cfg["model_id"]
    moe = "expert_r" in cfg
    log("loaded", model_id, {k: v for k, v in cfg.items() if k != "model_id"})
    ref = run_reference(fusion, docs, frames_of)
    log("reference done")

    # 2. merge, clean state
    n_lin, n_exp = merge_lora(fusion.qwen)
    log(f"merged {n_lin} linear LoRAs, {n_exp} expert LoRAs")
    state = clean_state(fusion)
    processor = fusion.processor
    del fusion
    gc.collect()
    torch.cuda.empty_cache()

    # 3. write
    os.environ.setdefault("HF_MODULES_CACHE", str(Path("data/tmp/hf_modules").resolve()))
    write_code(out)
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    c_name, m_name = CLASSES[moe]
    cfg_cls = get_class_from_dynamic_module(f"configuration_spacetimevlm.{c_name}", str(out))
    model_cls = get_class_from_dynamic_module(f"modeling_spacetimevlm.{m_name}", str(out))
    hf_cfg = make_config(cfg_cls, model_id, moe)
    g = hf_cfg.geometry
    assert (g["vggt_layers"], g["fusion_after"], g["bias_nu"], g["pe_dmax"], g["train_frames"], g["rope3"], g["local_bias"]) == (
        cfg["vggt_layers"], cfg["fusion_after"], list(cfg["bias_nu"]), cfg["pe_dmax"], cfg["train_frames"], cfg["rope3"],
        cfg["local_bias"]), (g, cfg)
    with torch.device("meta"):
        model = model_cls(hf_cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (unexpected[:5], missing[:5])
    model.tie_weights()  # lm_head = embed_tokens where the config ties them (2B, 4B)
    assert not any(t.is_meta for t in model.parameters()), "meta parameters left"
    model.save_pretrained(out, max_shard_size="5GB")
    processor.save_pretrained(out)
    tok = processor.tokenizer
    from transformers import GenerationConfig
    GenerationConfig(eos_token_id=[tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")],
                     pad_token_id=tok.pad_token_id, do_sample=False).save_pretrained(out)
    shutil.copy(snapshot("Qwen/Qwen3.5-2B") / "LICENSE", out / "LICENSE-QWEN")  # the same Apache 2.0 text for every size
    shutil.copy(VGGT_SRC / "LICENSE.txt", out / "LICENSE-VGGT")
    (out / "LICENSE").write_text(card.LICENSE)
    card.check_scores({s: card.summaries_of(Path(CKPT.format(size=s)) / "eval") for s in card.SIZES})
    (out / "README.md").write_text(card.readme(args.size, model_id, snapshot(model_id).name, snapshot("facebook/VGGT-1B").name))
    del model
    gc.collect()
    log("written", sorted(p.name for p in out.iterdir()))

    # 4. verify: the model card's lines
    from transformers import AutoModel
    m = AutoModel.from_pretrained(str(out), trust_remote_code=True, device_map="cuda")
    m.eval()
    loaded = m.state_dict()
    assert set(loaded) == set(state), (sorted(set(loaded) ^ set(state))[:10])
    bad = [n for n, t in state.items() if loaded[n].dtype != t.dtype or not torch.equal(loaded[n].cpu(), t)]
    assert not bad, bad[:10]
    dtypes = {}
    for n, t in loaded.items():
        dtypes.setdefault(("geometry" if n.startswith("geometry.") else "qwen", str(t.dtype)), 0)
        dtypes[("geometry" if n.startswith("geometry.") else "qwen", str(t.dtype))] += 1
    report["tensors"] = len(state)
    report["dtypes"] = {f"{a} {b}": n for (a, b), n in dtypes.items()}
    report["buffers_ok"] = bool(torch.equal(m.geometry.vggt._resnet_mean.flatten().cpu(), torch.tensor([0.485, 0.456, 0.406]))
                                and all(torch.equal(a.rope_freq.cpu(), a.rope_tables()[1]) for a in m.geometry.aligned.values()))
    assert report["buffers_ok"]
    log("reloaded: all", len(state), "tensors bitwise equal", report["dtypes"])
    del state
    gc.collect()

    rows = []
    for d, r in zip(docs, ref):
        frames = frames_of(d["video_path"])
        q = build_prompt(d)
        b = m.prepare(frames, [q])
        same_inputs = all(torch.equal(b[k], r[k]) for k in ("input_ids", "pixel_values", "vggt_images"))
        o = m.answer(b, max_new_tokens=16, return_outputs=True, output_logits=True, return_dict_in_generate=True)
        pred = tok.batch_decode(o.sequences[:, b["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        lg = o.logits[0][0].float().cpu()
        chat = m.chat(d["video_path"], q, max_new_tokens=16)
        s = stored[int(d["id"])]
        rows.append({"id": int(d["id"]), "question_type": d["question_type"], "ground_truth": d["ground_truth"],
                     "stored": s["prediction"], "reference": r["pred"], "package": pred, "chat": chat,
                     "same_inputs": same_inputs, "logit_max_abs_diff": (lg - r["logits"]).abs().max().item(),
                     "logit_scale": r["logits"].abs().max().item(), "top1_same": int(lg.argmax()) == int(r["logits"].argmax()),
                     "score_stored": s["score"], "score_package": score(d, pred)})
        log(rows[-1])
    n = len(rows)
    report["questions"] = n
    report["summary"] = {
        "same_inputs": sum(r["same_inputs"] for r in rows),
        "package_eq_reference": sum(r["package"] == r["reference"] for r in rows),
        "chat_eq_package": sum(r["chat"] == r["package"] for r in rows),
        "reference_eq_stored": sum(r["reference"] == r["stored"] for r in rows),
        "package_eq_stored": sum(r["package"] == r["stored"] for r in rows),
        "first_token_top1_same": sum(r["top1_same"] for r in rows),
        "max_first_logit_abs_diff": max(r["logit_max_abs_diff"] for r in rows),
        "mean_score_stored": sum(r["score_stored"] for r in rows) / n,
        "mean_score_package": sum(r["score_package"] for r in rows) / n,
    }
    report["rows"] = rows
    report["seconds"] = round(time.time() - t0)
    json.dump(report, open(out.parent / f"verify_{args.size}.json", "w"), indent=1)
    log("SUMMARY", json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
