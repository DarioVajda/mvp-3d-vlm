"""Figures of the learned subspaces at the upstream sites (das_method.py) next to the final site (interchange.py),
drawn with PIL after docs/chart_style.md (no GPU). Reads results/explainability/revsi/upstream/report.json and
results/explainability/revsi/interchange/report.json (the terms of das_report.py) and writes PNGs (1920x1080) to
results/explainability/revsi/upstream/figs/. Every number is an estimate on the confirmation rooms.

  sites.png       by site, model and seed: where the answer goes when the whole state or the learned left/right subspace
                  (at k*) is replaced: the source's answer on the same prompt, the source's direction or its letter
                  with the recipient's options re-ordered, and a side-only change with another question as source
  subspace_k.png  mirror sources, printed order: share of pairs whose answer becomes the source's against k, learned
                  subspace and top principal components, by site

  python -m mvp.mechanistic_interpretability.misc.das_figs [--out results/explainability/revsi/upstream]
"""
import argparse, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import KS, MIX
from mvp.mechanistic_interpretability.misc.interchange_figs import colourbar, grid, source
from mvp.mechanistic_interpretability.shared.steering_figs import GREY, INK, MODEL, RULE, Canvas, Panel, kind, seed

COLS = (("Same prompt,", "other video", (("to_src", "to_src"),)),
        ("Options re-ordered:", "source’s direction", (("o123 to_src", "o123 to_src"),)),
        ("Options re-ordered:", "source’s letter", (("o123 to_letter", "o123 to_letter"),)),
        ("Other question:", "side changes only", (("lr", "lr"),)))


def names(site, edit):
    """Metric names of the four columns for a site and an edit (whole or learned), in the report of that site."""
    if site == "final":
        m = "final/mirror/full" if edit == "whole" else "das/LR/star/mirror"
        n = "final/natural/full" if edit == "whole" else "das/LR/star/natural"
        return [f"{m}/to_src", f"o123/{m}/to_src", f"o123/{m}/to_letter", f"{n}/lr"]
    h = "whole" if edit == "whole" else "das/star"
    al = "/text" if site == "options" else ""
    return [f"{h}/mirror/to_src", f"o123/{h}/mirror{al}/to_src", f"o123/{h}/mirror{al}/to_letter", None if site == "question" else f"{h}/natural/text/lr"]


def fig_sites(U, I, runs, path, title):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of confirmation pairs whose answer moves as the column says, by site and by what is replaced", 24, GREY)
    sites = (("question", f"Question tokens", "layer 9"), ("options", "Option lines", "layers 12-13"), ("final", "Final site", f"layer {MIX}, attention"))
    cw, ch, gap, sep, x0, y0 = 128, 40, 30, 26, 700, 280
    x = x0
    for h1, h2, _ in COLS:
        c.text(x + cw, y0 - 92, h1, 21, bold=True, anchor="ma")
        c.text(x + cw, y0 - 66, h2, 21, bold=True, anchor="ma")
        for j, lab in enumerate(("whole", "learned")):
            c.text(x + (j + 0.5) * cw, y0 - 12, lab, 20, anchor="ms")
        x += 2 * cw + sep
    y = y0
    for site, lab, where in sites:
        rs = [r for r in runs if (site, r) in U or site == "final"]
        if site == "question":
            rs = [r for r in rs if kind(r) == "qknu"]
        c.text(96, y + 0.5 * ch, lab, 22, bold=True, anchor="lm")
        c.text(96, y + 1.5 * ch, where, 20, GREY, anchor="lm")
        for i, r in enumerate(rs):
            name, col = MODEL[kind(r)]
            E = I[r]["conf"] if site == "final" else U[site, r]
            ks = I.get("_kstar", {}).get(r) if site == "final" else U[site, r, "k"]
            c.rect(x0 - 384, y + i * ch + 5, x0 - 372, y + (i + 1) * ch - 5, col)
            c.text(x0 - 360, y + (i + 0.5) * ch, f"{name}, seed {seed(r)}", 20, anchor="lm")
            c.text(x0 - 14, y + (i + 0.5) * ch, f"k* = {ks}", 20, GREY, anchor="rm")
        x = x0
        for ci in range(len(COLS)):
            M = np.full((len(rs), 2), np.nan)
            for i, r in enumerate(rs):
                E = I[r]["conf"] if site == "final" else U[site, r]
                for j, edit in enumerate(("whole", "learned")):
                    n = names(site, edit)[ci]
                    e = None if n is None else E.get(n)
                    M[i, j] = np.nan if e is None else e[0]
            grid(c, x, y, cw, ch, M, numbers=True)
            x += 2 * cw + sep
        y += len(rs) * ch + gap
    colourbar(c, 1640, 1792, 84, "Share of pairs")
    source(c, ["ReVSI-32 relative direction · confirmation rooms (held out from subspace fitting, the choice of k and the choice of the layer) · learned = left/right subspace",
               "by distributed alignment search on discovery rooms, at k* · re-ordered: three cyclic shifts of the recipient’s options, source states from the printed order; option lines",
               "aligned by text · other question: diagonally opposite answer, another room, both correct · dash: not defined · results/explainability/revsi/{upstream,interchange}/report.json"])
    c.save(path)


def fig_k(U, runs, path, title):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of mirror pairs whose answer becomes the other video’s answer after a k-dimensional part of the state at the site is replaced", 24, GREY)
    xs = list(range(len(KS)))
    for s, (site, lab) in enumerate((("question", "Question tokens (SpaceTime-VLM only)"), ("options", "Option lines"))):
        p = Panel(c, 196 + s * 880, 196 + s * 880 + 740, 200, 800, (-0.3, len(KS) - 0.7), (0, 1))
        p.frame("", "Dimensions of the replaced subspace, k (of 2,048)", "Share of pairs (answer = source’s answer)",
                [0, 0.2, 0.4, 0.6, 0.8, 1], xnames=[(i, str(k)) for i, k in zip(xs, KS)])
        c.text(p.x0, p.y0 - 48, lab, 26, bold=True)
        for r in [r for r in runs if (site, r) in U]:
            name, col = MODEL[kind(r)]
            E, lw = U[site, r], 4 if seed(r) == 0 else 2.5
            for fam, dash in (("das", None), ("pca", (14, 8))):
                v = [E.get(f"{fam}/k{k}/mirror/to_src") for k in KS]
                c.line([(p.X(x), p.Y(e[0])) for x, e in zip(xs, v)], col, lw, dash)
            for x, k in zip(xs, KS):
                e = E.get(f"das/k{k}/mirror/to_src")
                c.dot(p.X(x), p.Y(e[0]), 10 if k == U[site, r, "k"] else 6, col, hollow=k == U[site, r, "k"])
        if not s:
            items = [(MODEL[kd][0], MODEL[kd][1], None, 0) for kd in ("qknu", "lora")] + \
                    [("learned left/right subspace", INK, None, 4), ("top principal components", INK, (14, 8), 2.5),
                     ("seed 0 (thick), seed 1 (thin)", INK, None, 2.5)]
            p.legend(items, p.x0 + 30, p.y0 + 150, 34)
    source(c, ["ReVSI-32 relative direction · confirmation rooms (held out from subspace fitting, the choice of k and the choice of the layer), mirror pairs whose two unedited",
               "answers differ in side only, printed option order · question tokens: residual state after layer 9; option lines: after layer 13 (SpaceTime-VLM) or 12 (LoRA only) ·",
               "ring = the k chosen on discovery rooms · random subspaces of every k move at most 1% of pairs (not drawn) · results/explainability/revsi/upstream/report.json"])
    c.save(path)


TITLES = {"sites": "Upstream of the final site, the learned subspace moves the side, not the letter",
          "k": "At the question tokens and the option lines, one to four learned dimensions move the side"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/upstream")
    ap.add_argument("--interchange", default="results/explainability/revsi/interchange")
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out)
    R = json.load(open(f"{out}/report.json"))
    RI = json.load(open(os.path.join(ROOT, args.interchange, "report.json")))
    U = {}
    for key, e in R["estimates"].items():
        site, r = key.split("/", 1)
        U[site, r], U[site, r, "k"] = e["conf"], R["info"][key]["k_star"]
    I = {r: RI["estimates"][r] for r in RI["runs"]}
    I["_kstar"] = {r: RI["info"][r]["k_star"]["LR"] for r in RI["runs"]}
    runs = RI["runs"]
    d = f"{out}/figs"
    os.makedirs(d, exist_ok=True)
    fig_sites(U, I, runs, f"{d}/sites.png", TITLES["sites"])
    fig_k(U, runs, f"{d}/subspace_k.png", TITLES["k"])
    print(d)


if __name__ == "__main__":
    main()
