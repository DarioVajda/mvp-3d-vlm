"""Figures of the interchange map and the learned subspaces of interchange.py, drawn with PIL after
docs/chart_style.md (no GPU). Reads results/explainability/revsi/interchange/report.json (interchange_report.py, whose terms are
used here) and writes PNGs (1920x1080) to results/explainability/revsi/interchange/figs/. Every number is an estimate on the
confirmation rooms; intervals are 95% room-bootstrap intervals.

  map_s<seed>.png        to_src by tokens (rows) and layer (columns) of the replaced state, both models
  positions_s<seed>.png  the same for each of the 46 tokens from the question mark to the last prompt position
  subspace_k.png         to_src at the final site against the dimension k of the replaced subspace: learned left/right
                         subspace, principal components, random subspaces, and the whole state
  letter.png             final site: whether the answer takes the source's direction or the direction printed next to
                         the source's letter when the whole state or the learned subspace of an axis (at its k*) is
                         replaced, with mirror and natural sources

  python -m mvp.mechanistic_interpretability.misc.interchange_figs [--out results/explainability/revsi/interchange]
"""
import argparse, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import DAS_AXES, KS, MIX, N_LAYERS, TAIL
from mvp.mechanistic_interpretability.mirror_layer_map.interchange_report import OPT0, OPT_LEN, N_OPT
from mvp.mechanistic_interpretability.shared.states import SOFT
from mvp.mechanistic_interpretability.shared.steering_figs import ACCENT, GREY, GRID, INK, MID, MODEL, RULE, SS, Canvas, Panel, kind, seed

ROWS = (("visual", "Video, read above this layer"), ("vread", "Video, read at this layer only"), None,
        ("seg/lead", "“These are frames of a video.”"), ("seg/anchor", "“If I am standing by the X”"), ("seg/facing", "“and facing the Y”"),
        ("seg/target", "“, is the Z”"), ("seg/qtail", "“to my front-left, … back-right”"), ("joint/question", "Question, all tokens"),
        ("joint/text_not_t", "All text except the last token"), ("joint/text", "All text"), None,
        ("pos/0", "“?”"), ("seg/opthead", "“Options:”"), ("seg/options", "The four option lines"), ("seg/instr", "Answer instruction"),
        ("joint/tail_not_t", "“?” to end, except the last token"), ("joint/tail", "“?” to end"), (f"pos/{TAIL - 1}", "Last token"))
SUB = "conf"


def shade(t, hi=ACCENT):
    """White (0) to the colour (1)."""
    rgb = [int(hi[i:i + 2], 16) for i in (1, 3, 5)]
    t = float(min(max(t, 0.0), 1.0))
    return "#" + "".join(f"{round(255 + (v - 255) * t):02x}" for v in rgb)


def colourbar(c, x0, x1, y, label, hi=ACCENT):
    for i in range(int(x1 - x0)):
        c.rect(x0 + i, y, x0 + i + 1, y + 18, shade(i / (x1 - x0 - 1), hi))
    c.d.rectangle([x0 * SS, y * SS, x1 * SS, (y + 18) * SS], outline=RULE, width=SS)
    for v in (0, 0.5, 1):
        c.text(x0 + v * (x1 - x0), y + 24, f"{v:g}", 20, anchor="ma")
    c.text(x0 - 14, y + 9, label, 22, anchor="rm")


def grid(c, x0, y0, cw, ch, M, hi=ACCENT, numbers=False):
    """Cells of M [rows, cols] (NaN: not run, a short dash) on a light lattice. Returns the x and y of the far edges."""
    R, C = M.shape
    c.rect(x0 - 1, y0 - 1, x0 + C * cw, y0 + R * ch, GRID)
    for i in range(R):
        for j in range(C):
            v = M[i, j]
            c.rect(x0 + j * cw, y0 + i * ch, x0 + (j + 1) * cw - 1, y0 + (i + 1) * ch - 1, "white" if np.isnan(v) else shade(v, hi))
            if np.isnan(v):
                c.line([(x0 + (j + 0.5) * cw - 6, y0 + (i + 0.5) * ch), (x0 + (j + 0.5) * cw + 6, y0 + (i + 0.5) * ch)], RULE, 2)
            elif numbers:
                c.text(x0 + (j + 0.5) * cw, y0 + (i + 0.5) * ch, f"{v:.2f}", 22, fill="white" if v > 0.55 else INK, anchor="mm")
    return x0 + C * cw, y0 + R * ch


def source(c, text):
    """The source line, wrapped to the content width (at most three lines)."""
    lines = [""]
    for w in " ".join(text).split():
        if lines[-1] and c.width(f"{lines[-1]} {w}", 19) > 1728:
            lines.append("")
        lines[-1] = f"{lines[-1]} {w}".strip()
    assert len(lines) <= 3, len(lines)
    for i, s in enumerate(lines):
        c.text(96, 920 + 26 * i, s, 19, GREY)


def est(E, run, name, sub=SUB):
    e = E[run][sub].get(name)
    return np.nan if e is None else e[0]


def n_of(E, run, name, sub=SUB):
    e = E[run][sub].get(name)
    return 0 if e is None else round(e[4])


def layer_axis(c, x0, y1, cw, first, label):
    """Ticks at the full-attention layers under a grid whose first column is layer `first`."""
    for l in SOFT:
        x = x0 + (l - first + 0.5) * cw
        c.line([(x, y1 + 2), (x, y1 + 10)], RULE, 2)
        c.text(x, y1 + 14, str(l), 22, anchor="ma")
    c.text(x0 + (N_LAYERS - first) * cw / 2, y1 + 46, label, 26, anchor="ma")


def panel_title(c, x, y, run, n):
    name, col = MODEL[kind(run)]
    c.rect(x, y - 12, x + 24, y + 12, col)
    c.text(x + 36, y, f"{name}", 26, bold=True, anchor="lm")
    c.text(x + 36 + c.width(name, 26, True) + 14, y, f"n = {n} recipients", 22, GREY, anchor="lm")


def fig_map(E, runs, path, title):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of mirror pairs whose answer becomes the other video’s answer after the state at the row’s tokens is replaced", 24, GREY)
    cw, ch, gap, y0 = 26, 34, 14, 192
    xs = (452, 1142)
    for k, run in enumerate(runs):
        y = y0
        block = []
        for row in ROWS + (None,):
            if row is not None:
                block.append(row)
                continue
            M = np.array([[est(E, run, f"{fam}/L{l}/to_src") for l in range(-1, N_LAYERS)] for fam, _ in block])   # NaN where not run
            if not k:
                for i, (_, lab) in enumerate(block):
                    c.text(xs[0] - 14, y + (i + 0.5) * ch, lab, 22, anchor="rm")
            _, y = grid(c, xs[k], y, cw, ch, M)
            y += gap
            block = []
        y -= gap
        panel_title(c, xs[k], y0 - 34, run, n_of(E, run, "joint/text/L0/to_src"))
        layer_axis(c, xs[k], y, cw, -1, "Layer after which the state is replaced")
    colourbar(c, 1640, 1792, 84, "Share of pairs")
    s = seed(runs[0])
    source(c, [f"ReVSI-32 relative direction, seed {s} · confirmation rooms, mirror pairs whose two unedited answers differ in side only · the residual state after the layer is",
               "copied from the same prompt on the mirrored video (and back) at the row’s tokens; later layers and tokens are recomputed · video rows: the text reads the other",
               "video’s tokens in all layers above the column’s (first column: in all layers), or in that layer alone · ticks: the layers with full attention · "
               "results/explainability/revsi/interchange/report.json"])
    c.save(path)


def fig_positions(E, runs, path, title):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of mirror pairs whose answer becomes the other video’s answer after the state at one token is replaced", 24, GREY)
    ch, cw, x0s, y0 = 14, 26, (330, 1080), 182
    for k, run in enumerate(runs):
        M = np.array([[est(E, run, f"pos/{p}/L{l}/to_src") for l in range(N_LAYERS)] for p in range(TAIL)])
        x1, y1 = grid(c, x0s[k], y0, cw, ch, M)
        panel_title(c, x0s[k], y0 - 34, run, n_of(E, run, "pos/0/L0/to_src"))
        layer_axis(c, x0s[k], y1, cw, 0, "Layer after which the state is replaced")
        groups = [(0, 1, "“?”"), (1, OPT0, "“Options:”")] + [(OPT0 + OPT_LEN * o, OPT0 + OPT_LEN * (o + 1), f"Option {'ABCD'[o]}") for o in range(N_OPT)] + \
                 [(OPT0 + OPT_LEN * N_OPT, TAIL - 1, "Answer instruction"), (TAIL - 1, TAIL, "Last token")]
        for a, b, lab in groups:
            ya, yb = y0 + a * ch, y0 + b * ch - 1
            c.line([(x0s[k] - 10, ya + 1), (x0s[k] - 10, yb - 1)], RULE, 2)
            if not k:
                c.text(x0s[k] - 20, (ya + yb) / 2, lab, 22 if b - a > 1 else 20, anchor="rm")
    colourbar(c, 1640, 1792, 84, "Share of pairs")
    s = seed(runs[0])
    source(c, [f"ReVSI-32 relative direction, seed {s} · confirmation rooms, mirror pairs whose two unedited answers differ in side only · rows: the {TAIL} tokens from the question",
               "mark to the last prompt position; an option line is its letter, a period, the front/back word, the left/right word and a line break · the residual state after",
               "the layer is copied from the same prompt on the mirrored video at that token alone; later layers and tokens are recomputed · ticks: the layers with full attention ·",
               "results/explainability/revsi/interchange/report.json"])
    c.save(path)


def fig_k(E, info, runs, path, title, legend_at):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of mirror pairs whose answer becomes the other video’s answer after a k-dimensional part of the final-site state is replaced", 24, GREY)
    xs = list(range(len(KS)))
    for s in (0, 1):
        p = Panel(c, 196 + s * 880, 196 + s * 880 + 740, 200, 800, (-0.3, len(KS) - 0.7), (0, 1))
        p.frame("", "Dimensions of the replaced subspace, k (of 2,048)", "Share of pairs (answer = source’s answer)",
                [0, 0.2, 0.4, 0.6, 0.8, 1], xnames=[(i, str(k)) for i, k in zip(xs, KS)])
        c.text(p.x0, p.y0 - 48, f"Seed {s}", 26, bold=True)
        items = [(MODEL[kd][0], MODEL[kd][1], None, 0) for kd in ("qknu", "lora")] + \
                [("learned left/right subspace", INK, None, 4), ("top principal components", INK, (14, 8), 2.5), ("random subspaces", INK, (5, 7), 2.5),
                 ("whole state", INK, (3, 5), 2)]
        for run in [r for r in runs if seed(r) == s]:
            name, col = MODEL[kind(run)]
            lw = 4 if kind(run) == "qknu" else 3
            e = [E[run][SUB].get(f"das/LR/k{k}/mirror/to_src") for k in KS]
            c.band([(p.X(x), p.Y(v[2])) for x, v in zip(xs, e)], [(p.X(x), p.Y(v[1])) for x, v in zip(xs, e)], col)
            whole = est(E, run, "final/mirror/full/to_src")
            c.line([(p.X(xs[0]), p.Y(whole)), (p.X(xs[-1]), p.Y(whole))], col, 2, (3, 5))
            for fam, dash, w in (("pca", (14, 8), 2.5), ("rand", (5, 7), 2.5)):
                c.line([(p.X(x), p.Y(est(E, run, f"{fam}/k{k}/mirror/to_src"))) for x, k in zip(xs, KS)], col, w, dash)
            c.line([(p.X(x), p.Y(v[0])) for x, v in zip(xs, e)], col, lw)
            for x, k, v in zip(xs, KS, e):
                c.dot(p.X(x), p.Y(v[0]), 10 if k == info[run]["k_star"]["LR"] else 6, col, hollow=k == info[run]["k_star"]["LR"])
        if not s:
            p.legend(items, p.x0 + legend_at[0], p.y0 + legend_at[1], 34)
    source(c, ["ReVSI-32 relative direction · confirmation rooms (held out from subspace fitting and from the choice of k), mirror pairs whose two unedited answers differ in side",
               f"only · final site = output of the layer-{MIX} attention at the last prompt position · the component of the state inside the subspace is replaced by that of the same",
               "prompt on the mirrored video · learned = distributed alignment search on discovery rooms · bands = 95% room-bootstrap intervals (learned) · ring = the k chosen on",
               "discovery rooms · random = mean of 3 subspaces · results/explainability/revsi/interchange/report.json"])
    c.save(path)


def fig_letter(E, info, runs, path, title):
    c = Canvas()
    c.text(96, 34, title, 34, bold=True)
    c.text(96, 92, "Share of pairs whose answer becomes the source’s direction or the source’s letter, by what is replaced (rows)", 24, GREY)
    labs = {"LR": "Learned left/right subspace", "FB": "Learned front/back subspace", "Q": "Learned quadrant subspace"}
    rows = [("Whole state", "final/{}/full")] + [(labs[ax], "das/%s/star/{}" % ax) for ax in DAS_AXES]
    groups = [("Mirror source,", "same option order", [("Direction = letter", "{m}/to_src")]),
              ("Mirror source,", "recipient’s options re-ordered", [("Direction", "o123/{m}/to_src"), ("Letter", "o123/{m}/to_letter")]),
              ("Natural source,", "its own option order", [("Direction", "{n}/apart/to_dir"), ("Letter", "{n}/apart/to_letter")])]
    cw, ch, gap, y0, x0, sep = 200, 36, 16, 250, 640, 44
    x = x0
    for h1, h2, cols in groups:
        c.text(x, y0 - 96, h1, 22, bold=True)
        c.text(x, y0 - 68, h2, 22, bold=True)
        for j, (lab, _) in enumerate(cols):
            c.text(x + (j + 0.5) * cw, y0 - 14, lab, 20, anchor="ms")
        x += len(cols) * cw + sep
    y = y0
    for run in runs:
        name, col = MODEL[kind(run)]
        ks = info[run]["k_star"]
        c.rect(96, y + 4, 104, y + len(rows) * ch - 5, col)
        c.text(118, y + 0.5 * ch, f"{name}, seed {seed(run)}", 22, bold=True, anchor="lm")
        for i, (lab, _) in enumerate(rows):
            c.text(x0 - 14, y + (i + 0.5) * ch, lab + ("" if not i else f", k = {ks[DAS_AXES[i - 1]]}"), 22, anchor="rm")
        x = x0
        for _, _, cols in groups:
            M = np.array([[est(E, run, f.format(m=t.format("mirror"), n=t.format("natural"))) for _, f in cols] for _, t in rows])
            _, y1 = grid(c, x, y, cw, ch, M, numbers=True)
            x += len(cols) * cw + sep
        y = y1 + gap
    colourbar(c, 1640, 1792, 84, "Share of pairs")
    source(c, [f"ReVSI-32 relative direction · confirmation rooms · final site = layer-{MIX} attention output at the last prompt position · direction: the answer becomes the",
               "direction the source answered; letter: the direction printed next to the source’s answer letter in the recipient’s prompt · mirror source = same question,",
               "mirrored video, pairs differing in side only; re-ordered = three cyclic shifts, pooled · natural source = opposite direction, another room, both correct,",
               "pairs where letter and direction disagree · results/explainability/revsi/interchange/report.json"])
    c.save(path)


TITLES = {"map": "SpaceTime-VLM reads the side from the video at layer 7, LoRA only at layer 11 (seed {s})",
          "positions": "Only the last token moves the answer on its own, from layer 15 (seed {s})",
          "k": "Four principal components move the answer as often as the learned subspace", "letter": "At the final site the replaced state moves the answer to the source’s letter"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/interchange")
    ap.add_argument("--legend", nargs=2, type=int, default=(330, 250))
    args = ap.parse_args()
    out = os.path.join(ROOT, args.out)
    R = json.load(open(f"{out}/report.json"))
    E, info, runs = R["estimates"], R["info"], R["runs"]
    d = f"{out}/figs"
    os.makedirs(d, exist_ok=True)
    for s in sorted({seed(r) for r in runs}):
        rs = [r for r in runs if seed(r) == s]
        fig_map(E, rs, f"{d}/map_s{s}.png", TITLES["map"].format(s=s))
        fig_positions(E, rs, f"{d}/positions_s{s}.png", TITLES["positions"].format(s=s))
    fig_k(E, info, runs, f"{d}/subspace_k.png", TITLES["k"], args.legend)
    fig_letter(E, info, runs, f"{d}/letter.png", TITLES["letter"])
    print(d)


if __name__ == "__main__":
    main()
