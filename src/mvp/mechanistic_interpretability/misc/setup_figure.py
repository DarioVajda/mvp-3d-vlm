"""Set-up figure of the observer-heading exchange (CPU; reads stored results and video frames, loads no model).

Four steps, left to right and top to bottom:
  1  why layer 9: share of discovery mirror pairs whose answer moves to the mirrored side when the whole state of all
     question tokens is exchanged, by layer (results/explainability/revsi/upstream/question/<run>/meta.json, layer_shares_discovery;
     the layer is its argmax, das_method.site_layer)
  2  how the left/right subspace Q is learned (distributed alignment search on the same mirror pairs; das.json)
  3  what one exchange does to a state, drawn in two dimensions
  4  the heading exchange on a real pair: stored logits of results/explainability/revsi/heading_v1/heading/<run>/logits.npy
Layers are counted from 0 (res@l = the output of decoder layer l, l = 0..23), as in the reports.

Output results/explainability/revsi/heading_v1/figs/setup_heading.png

  python -m mvp.mechanistic_interpretability.misc.setup_figure [--pair 3 --recipient 0 --run 2B_v10_xa3_qknu_s0]
"""
import argparse, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from PIL import Image, ImageOps
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.mirror_layer_map.interchange import DAS_FOLDS, KS, TOL
from mvp.mechanistic_interpretability.misc.interchange_figs import source
from mvp.mechanistic_interpretability.shared.steering_figs import ACCENT, GREY, GRID, INK, MID, RULE, SS, Canvas

HEAD, UPQ = "results/explainability/revsi/heading_v1", "results/explainability/revsi/upstream/question"
RUNS2 = ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1")
N_LAYERS = 24
D_MODEL = 2048
LIGHT = "#8fa6ad"                                                          # the accent, lighter: seed 1


def box(c, x0, y0, x1, y1, outline, width=2, fill=None, r=14):
    c.d.rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], radius=r * SS, outline=outline, width=int(width * SS), fill=fill)


def arrow(c, pts, col, width=3, dash=None, head=12):
    c.line(pts, col, width, dash)
    (xa, ya), (xb, yb) = pts[-2], pts[-1]
    a = np.arctan2(yb - ya, xb - xa)
    tip = [(xb, yb), (xb - head * np.cos(a - 0.4), yb - head * np.sin(a - 0.4)), (xb - head * np.cos(a + 0.4), yb - head * np.sin(a + 0.4))]
    c.d.polygon([(x * SS, y * SS) for x, y in tip], fill=col)


def thumbs(c, frames, x, y, h, mirror=False):
    """A strip of frames of height h starting at (x, y); returns the right edge."""
    for f in frames:
        im = ImageOps.mirror(f) if mirror else f
        w = int(h * im.width / im.height)
        c.im.paste(im.resize((w * SS, h * SS), Image.LANCZOS), (int(x * SS), int(y * SS)))
        c.d.rectangle([x * SS, y * SS, (x + w) * SS, (y + h) * SS], outline=RULE, width=SS)
        x += w + 5
    return x


def words(c, x, y, parts, size, width, lh):
    """Wrapped text from (text, bold, colour) runs; returns the y below the last line."""
    cx = x
    for s, bold, col in parts:
        for w in s.split(" "):
            if not w:
                continue
            t = w + " "
            if cx + c.width(t, size, bold) > x + width and cx > x:
                cx, y = x, y + lh
            c.text(cx, y, t, size, col, bold)
            cx += c.width(t, size, bold)
    return y + lh


def math_(c, x, y, runs, size=18, fill=INK, bold=False):
    """Text with sub- and superscripts, left-middle anchored at (x, y): runs of (text, 0 normal | 1 sub | 2 sup)."""
    for t, k in runs:
        sz = size if k == 0 else int(size * 0.7)
        c.text(x, y + (0, size * 0.33, -size * 0.38)[k], t, sz, fill, bold, anchor="lm")
        x += c.width(t, sz, bold)
    return x


EDIT = [("h", 0), ("r", 1), (" + Q Q", 0), ("T", 2), (" (h", 0), ("s", 1), (" − h", 0), ("r", 1), (")", 0)]


def step(c, x, y, n, title):
    c.d.ellipse([x * SS, y * SS, (x + 30) * SS, (y + 30) * SS], fill=ACCENT)
    c.text(x + 15, y + 15, str(n), 18, "white", True, anchor="mm")
    c.text(x + 42, y + 15, title, 23, INK, True, anchor="lm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=int, default=3)
    ap.add_argument("--recipient", type=int, default=0)
    ap.add_argument("--run", default="2B_v10_xa3_qknu_s0")
    args = ap.parse_args()
    from mvp.fusion.inputs import uniform_frames
    I = json.load(open(f"{ROOT}/{HEAD}/select/items.json"))
    Q = I["quadrants"]
    p = I["pairs"][args.pair]
    rc, sc = p["members"][args.recipient], p["members"][1 - args.recipient]
    d = f"{ROOT}/{HEAD}/heading/{args.run}"
    cj = json.load(open(f"{d}/conditions.json"))
    N = cj["names"]
    L = np.load(f"{d}/logits.npy")                                     # [pair, fusion, video, recipient member, condition, quadrant]
    assert cj["pairs"][args.pair] == p["pair_id"] and cj["fusion"][0] == "on" and cj["video"][0] == "original"
    U = {r: (json.load(open(f"{ROOT}/{UPQ}/{r}/meta.json")), json.load(open(f"{ROOT}/{UPQ}/{r}/das.json"))) for r in RUNS2}
    LQ = U[args.run][0]["layer"]
    assert all(m["layer"] == LQ for m, _ in U.values())

    def answer(cond, member=args.recipient):
        z = L[args.pair, 0, 0, member, N.index(cond)].astype(np.float64)
        pr = np.exp(z - z.max())
        pr /= pr.sum()
        k = int(pr.argmax())
        return Q[k], float(pr[k]), next(o.split(".")[0] for o in p["options"] if o.endswith(Q[k]))
    base, das_f, das_t, src = answer("base"), answer("q/das/facing"), answer("q/das/target"), answer("base", 1 - args.recipient)
    assert base[0] == rc["quadrant"] and src[0] == sc["quadrant"], "the example must be answered correctly unedited"
    frames, _ = uniform_frames(p["video"], 32)
    pick = [frames[i] for i in (2, 12, 22)]

    c = Canvas()
    c.text(60, 26, "How the heading exchange works: where we edit, what we exchange, and what happens", 32, bold=True)
    c.text(60, 76, "SpaceTime-VLM (2B); ReVSI-32 relative direction; layers counted from 0. Steps 1–3 come from the earlier mirror study, step 4 is this study.", 21, GREY)

    # ---- 1: why layer 9
    step(c, 60, 118, 1, f"Why layer {LQ}")
    px0, px1, py0, py1 = 120, 560, 190, 380
    sh = {r: U[r][0]["layer_shares_discovery"] for r in RUNS2}
    X = lambda l: px0 + l / (N_LAYERS - 1) * (px1 - px0)
    Y = lambda v: py1 - v * (py1 - py0)
    c.rect(X(LQ) - 9, py0, X(LQ) + 9, py1, GRID)
    for v in (0, 0.5, 1):
        c.line([(px0, Y(v)), (px1, Y(v))], GRID, 1)
        c.text(px0 - 10, Y(v), f"{v:g}", 17, GREY, anchor="rm")
    c.line([(px0, py0), (px0, py1), (px1, py1)], RULE, 2)
    for l in (0, 5, LQ, 15, 20, 23):
        c.text(X(l), py1 + 8, str(l), 17, ACCENT if l == LQ else GREY, l == LQ, anchor="ma")
    A = np.array([sh[r] for r in RUNS2])
    mu, sd = A.mean(0), A.std(0, ddof=1)
    c.band([(X(l), Y(min(1, m + e))) for l, (m, e) in enumerate(zip(mu, sd))], [(X(l), Y(max(0, m - e))) for l, (m, e) in enumerate(zip(mu, sd))], ACCENT, 0.18)
    c.line([(X(l), Y(m)) for l, m in enumerate(mu)], ACCENT, 3)
    v9 = float(mu[LQ])
    c.dot(X(LQ), Y(v9), 6, ACCENT)
    c.text(X(LQ) + 14, Y(v9) + 2, f"layer {LQ}: {v9:.2f} \u00b1 {sd[LQ]:.2f}, the largest", 17, ACCENT, True, anchor="lm")
    c.text((px0 + px1) / 2, py1 + 32, "decoder layer of the exchange", 17, INK, anchor="ma")
    c.vtext(px0 - 56, (py0 + py1) / 2, "share of pairs", 17)
    c.line([(px1 - 150, py0 + 56), (px1 - 124, py0 + 56)], ACCENT, 3)
    c.text(px1 - 118, py0 + 56, "mean of 2 seeds", 15, INK, anchor="lm")
    c.band([(px1 - 150, py0 + 72), (px1 - 124, py0 + 72)], [(px1 - 150, py0 + 84), (px1 - 124, py0 + 84)], ACCENT, 0.18)
    c.text(px1 - 118, py0 + 78, "\u00b1 SD", 15, INK, anchor="lm")
    words(c, 60, 446, [("Replace the whole state of all question tokens with the state from the", False, INK), ("mirrored", True, INK),
                       ("video, and count how often the answer moves to the mirrored side: about 90 % at layers 7–9, then it falls. Layer 9 is the last layer at which the question tokens still carry the side.", False, INK)],
          17, 520, 23)

    # ---- 2: how Q is learned
    step(c, 650, 118, 2, "Learn the left/right subspace Q")
    bx0, bx1 = 650, 1250
    x = thumbs(c, pick[:2], bx0, 166, 44)
    c.text(x + 8, 188, "original video", 16, INK, anchor="lm")
    x = thumbs(c, pick[:2], bx0, 222, 44, mirror=True)
    c.text(x + 8, 236, "mirrored video", 16, INK, anchor="lm")
    c.text(x + 8, 256, "(the side flips)", 15, GREY, anchor="lm")
    ex = 1010
    box(c, ex, 160, bx1, 286, ACCENT, 2)
    c.text(ex + 14, 172, f"after layer {LQ}, at every", 16, INK)
    c.text(ex + 14, 192, "question token:", 16, INK)
    math_(c, ex + 14, 236, EDIT, 19, ACCENT, True)
    c.text(ex + 14, 262, "trained: Q only", 15, GREY, anchor="lm")
    math_(c, ex - 44, 176, [("h", 0), ("r", 1)], 15, GREY)
    math_(c, ex - 44, 232, [("h", 0), ("s", 1)], 15, GREY)
    arrow(c, [(ex - 50, 192), (ex - 4, 192)], MID, 2, head=9)
    arrow(c, [(ex - 50, 248), (ex - 4, 248)], MID, 2, head=9)
    k0, k1 = U[RUNS2[0]][1]["k_star"], U[RUNS2[1]][1]["k_star"]
    a0, a1 = U[RUNS2[0]][1]["score"][str(k0)], U[RUNS2[1]][1]["score"][str(k1)]
    n_ex = U[args.run][1]["n"]["mirror"]
    yy = words(c, bx0, 304, [("Q:", True, ACCENT), (f"{D_MODEL} × k, orthonormal columns. The model stays frozen; Q is fitted so that the edited pass answers with the", False, INK),
                             ("source's side", True, INK), ("(cross-entropy over the four answer letters).", False, INK)], 17, bx1 - bx0, 23)
    yy = words(c, bx0, yy + 4, [(f"Data: {n_ex // 2} mirror pairs from 56 discovery rooms, used in both directions ({n_ex} examples); no room of this study.", False, GREY)], 17, bx1 - bx0, 23)
    words(c, bx0, yy + 4, [("Rank k: the smallest of", False, GREY), (", ".join(map(str, KS)), False, GREY),
                           (f"within {TOL:.2f} of the best held-out accuracy ({DAS_FOLDS} folds by room):", False, GREY),
                           (f"k = {k0} (seed 0), k = {k1} (seed 1),", True, INK), (f"held-out accuracy {a0:.2f} and {a1:.2f}.", False, GREY)], 17, bx1 - bx0, 23)

    # ---- 3: what one exchange does
    step(c, 1330, 118, 3, "What one exchange changes")
    ox, oy, gx1, gy1 = 1400, 392, 1850, 180
    c.line([(ox, oy), (gx1, oy)], ACCENT, 3)
    c.line([(ox, oy), (ox, gy1)], MID, 3)
    c.text(gx1, oy + 22, "position along Q (left/right)", 17, ACCENT, True, anchor="ra")
    c.vtext(ox - 22, (oy + gy1) / 2, "all other directions", 16, GREY)
    hr, hs = (1480, 236), (1770, 346)
    he = (hs[0], hr[1])
    c.line([(hs[0], hs[1] - 10), (he[0], he[1] + 10)], MID, 2, (5, 5))
    c.line([(hr[0], hr[1] + 10), (hr[0], oy)], RULE, 1, (3, 4))
    c.line([(hs[0], hs[1] + 10), (hs[0], oy)], RULE, 1, (3, 4))
    arrow(c, [(hr[0] + 12, hr[1]), (he[0] - 12, he[1])], ACCENT, 3)
    c.dot(*hr, 8, INK)
    c.dot(*hs, 8, MID)
    c.dot(*he, 8, ACCENT)
    math_(c, hr[0] - 14, hr[1] - 26, [("h", 0), ("r", 1), (" recipient", 0)], 17, INK, True)
    math_(c, hs[0] - 132, hs[1], [("h", 0), ("s", 1), (" source", 0)], 17, GREY, True)
    c.text(he[0] - 30, he[1] - 26, "edited", 17, ACCENT, True, anchor="lm")
    words(c, 1330, 446, [("The edit moves the state only along Q: it takes the source's position on Q and keeps everything else. If Q carries the side, the answer flips; a random subspace of the same rank does not move it.", False, INK)], 17, 530, 23)

    c.line([(40, 590), (1880, 590)], RULE, 2)

    # ---- 4: the heading exchange (this study)
    step(c, 60, 606, 4, "This study: exchange Q at one question token between the two headings of a real pair")
    q_pre, q_post = rc["question"].split(rc["facing"], 1)
    s_pre, s_post = sc["question"].split(sc["facing"], 1)
    lead = lambda post: (post[:1], post[1:]) if post[:1] in ",.?" else ("", post)
    qp, q_post = lead(q_post)
    sp, s_post = lead(s_post)
    box(c, 60, 654, 570, 780, ACCENT, 3)
    c.text(76, 664, "Recipient (edited)", 18, ACCENT, True)
    words(c, 76, 692, [(q_pre.strip(), False, INK), (rc["facing"] + qp, True, ACCENT), (q_post.strip(), False, INK)], 17, 480, 23)
    box(c, 60, 792, 570, 900, MID, 2)
    c.text(76, 802, f"Source (same video): answers {src[2]}. {src[0]}", 18, GREY, True)
    words(c, 76, 830, [(s_pre.strip(), False, GREY), (sc["facing"] + sp, True, INK), (s_post.strip(), False, GREY)], 17, 480, 23)

    gx0, gy0 = 900, 654
    rows = [("<32 frames> … and facing the", ""), (rc["facing"], "facing"), (", is the", ""), ("refrigerator", "target"), ("to my … ? Options A–D", ""), ("Answer:", "last")]
    cols = [0, None, LQ - 1, LQ, LQ + 1, None, N_LAYERS - 1]
    cw, rh, gap = 40, 26, 5
    colx = [gx0 + j * (cw + 8) + (26 if j > cols.index(LQ) else 0) for j in range(len(cols))]
    rowy = lambda i: gy0 + 30 + i * (rh + gap)
    for j, l in enumerate(cols):
        c.text(colx[j] + cw / 2, gy0 + 2, "⋯" if l is None else str(l), 18, ACCENT if l == LQ else INK, l == LQ, anchor="ma")
    c.text(gx0 - 16, gy0 + 2, "layer", 17, GREY, anchor="ra")
    for i, (lab, kind) in enumerate(rows):
        y = rowy(i)
        c.text(gx0 - 16, y + rh / 2, lab, 17, ACCENT if kind == "facing" else INK, kind == "facing", anchor="rm")
        for j, l in enumerate(cols):
            x = colx[j]
            if l is None:
                c.text(x + cw / 2, y + rh / 2, "⋯", 17, MID, anchor="mm")
            elif kind == "facing" and l == LQ:
                c.rect(x, y, x + cw, y + rh, ACCENT)
            else:
                c.rect(x, y, x + cw, y + rh, GRID)
                if kind == "target" and l == LQ:
                    c.line([(x, y), (x + cw, y), (x + cw, y + rh), (x, y + rh), (x, y)], ACCENT, 2, (5, 4))
    xe = colx[cols.index(LQ)]
    yf, ya, ybot = rowy(1), rowy(len(rows) - 1), rowy(len(rows) - 1) + rh
    lane = xe + cw + 16
    arrow(c, [(570, 850), (600, 850), (600, ybot + 20), (lane, ybot + 20), (lane, yf + rh / 2), (xe + cw + 3, yf + rh / 2)], MID, 2, head=9)
    math_(c, 616, ybot + 40, [("h", 0), ("s", 1), (": the source's state at the same token and layer", 0)], 16, GREY)
    c.rect(1060, ybot + 30, 1082, ybot + 50, ACCENT)
    c.text(1090, ybot + 40, "edited", 16, INK, anchor="lm")
    c.rect(1160, ybot + 30, 1182, ybot + 50, GRID)
    c.line([(1160, ybot + 30), (1182, ybot + 30), (1182, ybot + 50), (1160, ybot + 50), (1160, ybot + 30)], ACCENT, 2, (4, 3))
    c.text(1190, ybot + 40, "control", 16, INK, anchor="lm")
    xr = colx[-1] + cw + 6

    ox0, ox1 = 1330, 1860
    outs = [("Unedited", MID, f"{base[2]}. {base[0]}", f"{base[1]:.2f}, correct when facing the {rc['facing']}", INK),
            ("Q exchanged at the facing name", ACCENT, f"{das_f[2]}. {das_f[0]}", f"{das_f[1]:.2f}, the source's answer", ACCENT),
            ("Q exchanged at the target name", MID, f"{das_t[2]}. {das_t[0]}", f"{das_t[1]:.2f}, unchanged", INK)]
    for k, (head, col, ans, note, acol) in enumerate(outs):
        y0 = 654 + k * 80
        box(c, ox0, y0, ox1, y0 + 70, col, 3 if col == ACCENT else 2)
        c.text(ox0 + 16, y0 + 9, head, 17, col if col == ACCENT else GREY, True)
        c.text(ox0 + 16, y0 + 33, ans, 23, acol, True)
        c.text(ox1 - 16, y0 + 46, note, 16, GREY, anchor="rm")
    bus = 1300
    arrow(c, [(xr, ya + rh / 2), (bus, ya + rh / 2), (bus, 689), (ox0 - 3, 689)], MID, 2, head=9)
    arrow(c, [(bus, 769), (ox0 - 3, 769)], ACCENT, 2, head=9)
    c.line([(bus, 689), (bus, 849)], MID, 2)
    arrow(c, [(bus, 849), (ox0 - 3, 849)], MID, 2, head=9)
    c.text(ox1, 900, "number: share of the four answer letters", 15, GREY, anchor="ra")

    source(c, [f"Sources: {UPQ}/<run>/meta.json and das.json (steps 1–2); {HEAD}/heading/{args.run}/logits.npy (step 4: pair {args.pair}, room {p['room']}, fusion on, original video).",
               "Step 4 shows a pair whose answer flips; for seed 0 the facing-name exchange flips 22 % of side-only answers and moves the side score by +3.27 logits on average (6/6 rooms).",
               "Step 3 is a two-dimensional sketch, not data. LoRA-only has no question subspace: there the whole state of the question tokens does not move the answer."])
    out = f"{ROOT}/{HEAD}/figs/setup_heading.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    c.save(out)
    print(out, LQ, {r: (m["layer"], round(m["layer_shares_discovery"][m["layer"]], 3)) for r, (m, _) in U.items()}, base, das_f, das_t, src)


if __name__ == "__main__":
    main()
