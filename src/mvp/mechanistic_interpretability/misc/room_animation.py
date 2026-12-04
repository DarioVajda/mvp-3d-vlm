"""A looping animation of the example orientation pair of room_figure.py, for the presentation: the observer stands by
the printer and turns from facing the tv to facing the microwave and back; the four egocentric quadrants turn with
them (the two front ones; the target is in front in both), and the one that holds the refrigerator is filled. Facing the tv the refrigerator is front-left, facing the
microwave front-right (items.json, pair 3). Same scan, boxes, plan frame and colours as the paper figure. No model.

Then the experiment that this pair belongs to: the same question run twice (facing the tv / the microwave), each with
its bird's-eye view, and the layer-9 subspace Q at the faced word copied from the microwave run into the tv run, which
moves the left/right score S = LSE(z_FR, z_BR) - LSE(z_FL, z_BL) and flips the answer; and the control, a random
subspace of the same size, which does not. All scores are this pair's own (results/explainability/revsi/heading_v1/heading/<run>/
logits.npy, fusion on, original video; SpaceTimeVLM seed 0). The state column is a schematic of the 2,048-d state.

Output (16:9, 1920x1080, looping; MP4, GIF and a still for PDF):
  results/explainability/revsi/heading_v1/figs/video1_turn, video2_q_swap, video3_random_swap

  .venv/bin/python -m mvp.mechanistic_interpretability.misc.room_animation          # needs the scan under data/raw/ARKitScenes-3dod (see room_figure)
"""
import json, os, sys
sys.path.insert(0, "src")
import numpy as np
from PIL import Image, ImageDraw
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps import room_figure as R

FIGS = f"{ROOT}/results/explainability/revsi/heading_v1/figs"
VW, VH = 1920, 1080                                                  # 16:9 video
FPS = 30
HOLD, TURN = 2.0, 1.5            # seconds facing each object, seconds turning
RADIUS = 2.3                     # metres, the quadrant disc around the observer
BAND = 150                       # px, caption band under the plan
QUADS = [("front-left", 0, 90), ("front-right", -90, 0)]  # degrees CCW from heading; the back quadrants hold no object of the question


class Frame(R.Page):
    def __init__(self, base):
        self.im = base.copy()
        self.d = ImageDraw.Draw(self.im, "RGBA")
        self.fonts = {}


def rgba(hexc, a):
    return tuple(int(hexc[i:i + 2], 16) for i in (1, 3, 5)) + (a,)


def mix(c0, c1, t):
    a, b = np.array(rgba(c0, 255)[:3]), np.array(rgba(c1, 255)[:3])
    return "#%02x%02x%02x" % tuple((a + (b - a) * t).round().astype(int))


QUAD_ORDER = ["front-left", "front-right", "back-left", "back-right"]      # the last axis of logits.npy


def pair_data(run="2B_v10_xa3_qknu_s0"):
    """This pair's own numbers (fusion on, original video): the option logits of both members as they are, of the tv
    member after the Q swap and after a random-subspace swap at the facing object's name, and the coordinates of the
    layer-9 state at that name along the frozen Q (heading_swaps.frozen) in both members."""
    from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps import frozen
    d = f"{ROOT}/results/explainability/revsi/heading_v1/heading/{run}"
    c, L = json.load(open(f"{d}/conditions.json")), np.load(f"{d}/logits.npy")
    item = json.load(open(R.ITEMS))["pairs"][R.PAIR]
    p, nm = c["pairs"].index(item["pair_id"]), c["names"]
    assert c["quadrants"] == QUAD_ORDER and c["axes"]["logits"][:4] == ["pair", "fusion", "video", "recipient member"]
    fq = frozen(run, "question")
    assert fq["layer"] == c["layers"]["question"] == 9 and fq["names"][0] == c["frozen"]["question"]["names"][0]
    Q = fq["Q"][0][:, :fq["k"]]
    t = item["spans"]["facing"]
    assert t[1] - t[0] == 1, "one facing token in this pair"
    X = np.load(f"{d}/states_q.npy", mmap_mode="r")[p, 0, 0, :, t[0]].astype(np.float32)   # [member, d]
    z = lambda m, cond: L[p, 0, 0, m, nm.index(cond)].astype(np.float64)
    return {"tv": z(0, "base"), "mw": z(1, "base"), "swap": z(0, "q/das/facing"), "rand": z(0, "q/rand0/facing"),
            "q_tv": X[0] @ Q, "q_mw": X[1] @ Q, "k": fq["k"]}


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def S_of(z):
    return float(np.logaddexp(z[1], z[3]) - np.logaddexp(z[0], z[2]))


def write(frames, stem, still):
    """MP4 (mp4v), GIF (half size, every second frame, loops) and one PNG still for a PDF."""
    import cv2
    vw = cv2.VideoWriter(f"{stem}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VW, VH))
    for im in frames:
        vw.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
    vw.release()
    small = [im.resize((VW // 2, VH // 2), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=192) for im in frames[::2]]
    small[0].save(f"{stem}.gif", save_all=True, append_images=small[1:], duration=int(2000 / FPS), loop=0, optimize=True)
    frames[still].save(f"{stem}_still.png")
    print(f"{stem}.mp4: {len(frames)} frames, {len(frames) / FPS:.1f} s")


def swap_video(kind, D, thumbs, names):
    """Two runs, each a row: its bird's-eye view, the question tokens with the faced word, a schematic of the layer-9
    state there (the swapped subspace marked), and the left/right score S with the answer. kind: "q" or "rand"."""
    m_tv, m_mw = names["facing0"], names["facing1"]
    col = {"tv": R.COL["facing0"], "mw": R.COL["facing1"]}
    ACC, GREY, LIGHT = "#133844", "#5f6670", "#e4e7eb"
    sub = {"q": dict(cells=(5, 6), c=ACC, lab="Q", after=D["swap"]),
           "rand": dict(cells=(14, 19), c="#9aa1ab", lab="random", after=D["rand"])}[kind]
    S0, S1, Sx = S_of(D["tv"]), S_of(D["mw"]), S_of(sub["after"])
    p0, p1, px = (QUAD_ORDER[int(D[k].argmax())] if k in D else None for k in ("tv", "mw", "x"))
    px = QUAD_ORDER[int(sub["after"].argmax())]
    rows = {"tv": 70, "mw": 575}
    TS = 26                                                            # token font size

    def row(f, key, y, S, pick, lit, label):
        f.paste(thumbs[key], 40, y + 20, thumbs[key].width, thumbs[key].height)
        x0 = 40 + thumbs[key].width + 40
        f.text(x0, y + 40, label, 32, col[key], "SemiBold", anchor="lm")
        toks = ["standing", "by", "the", "printer", "and", "facing", "the", names["facing0" if key == "tv" else "facing1"], ",", "is", "the",
                "refrigerator", "…"]
        x, fx = x0, None
        for t in toks:
            w = f.width(t, TS) + 18
            hl = t in (m_tv, m_mw)
            f.d.rectangle([x * R.SS, (y + 80) * R.SS, (x + w) * R.SS, (y + 124) * R.SS], fill=rgba(col[key], 60) if hl else rgba("#eceef1", 255))
            f.text(x + w / 2, y + 102, t, TS, R.INK, "SemiBold" if hl else "Regular", anchor="mm")
            fx = x + w / 2 if hl else fx
            x += w + 5
        cx, cy, cw, ch = fx - 15, y + 140, 30, 9
        for i in range(26):
            on = i in sub["cells"]
            f.d.rectangle([cx * R.SS, (cy + i * (ch + 2)) * R.SS, (cx + cw) * R.SS, (cy + i * (ch + 2) + ch) * R.SS],
                          fill=(sub["c"] if lit else "#9aa1ab") if on else LIGHT)
        f.text(cx + cw + 12, cy + sub["cells"][0] * (ch + 2) + 8, sub["lab"], 26, sub["c"] if lit else GREY, "Bold", anchor="lm")
        f.text(cx - 12, cy + 13 * (ch + 2), "layer-9 state", 20, GREY, anchor="rm")
        gx, gy, gw = 1520, y + 260, 340
        f.text(gx, gy - 110, "answer: ", 30, GREY, anchor="lm")
        win = key == "tv" and pick != p0
        f.text(gx + f.width("answer: ", 30), gy - 110, pick, 32, R.COL["target"] if win else R.INK, "Bold", anchor="lm")
        f.line([(gx, gy), (gx + gw, gy)], "#c9ced6", 4)
        f.line([(gx + gw / 2, gy - 14), (gx + gw / 2, gy + 14)], "#c9ced6", 3)
        f.text(gx, gy + 26, "left", 22, GREY, anchor="la")
        f.text(gx + gw, gy + 26, "right", 22, GREY, anchor="ra")
        xm = gx + gw / 2 + np.clip(S / 6, -1, 1) * gw / 2
        f.d.ellipse([(xm - 14) * R.SS, (gy - 14) * R.SS, (xm + 14) * R.SS, (gy + 14) * R.SS], fill=R.COL["target"] if win else col[key])
        f.text(xm, gy - 24, f"S = {S:+.2f}", 24, R.INK, "SemiBold", anchor="mb")
        return cx, cy, cw, ch

    ease = lambda t: t * t * (3 - 2 * t)
    T1, T2, T3, T4 = int(2.0 * FPS), int(1.8 * FPS), int(1.6 * FPS), int(2.6 * FPS)
    frames = []
    for i in range(T1 + T2 + T3 + T4):
        f = Frame(Image.new("RGB", (VW * R.SS, VH * R.SS), "white"))
        t = ease(min(1, max(0, (i - T1) / T2)))
        u = ease(min(1, max(0, (i - T1 - T2) / T3)))
        S = S0 + (Sx - S0) * u
        done = i >= T1 + T2
        lab1 = f"Run 1: facing the {m_tv}" + (f"  (with {'Q' if kind == 'q' else 'a random subspace'} from run 2)" if done else "")
        a = row(f, "tv", rows["tv"], S, px if u > 0.5 else p0, done, lab1)
        b = row(f, "mw", rows["mw"], S1, p1, i >= T1, f"Run 2: facing the {m_mw}")
        if 0 < t < 1:                                                   # the swapped cells travel from run 2 to run 1
            k0 = sub["cells"][0]
            y_from, y_to = b[1] + k0 * (b[3] + 2), a[1] + k0 * (a[3] + 2)
            x_from, x_to = b[0], a[0]
            x, y = x_from + (x_to - x_from) * t, y_from + (y_to - y_from) * t
            n = len(sub["cells"])
            for j, cidx in enumerate(sub["cells"]):
                dy = (cidx - k0) * (b[3] + 2)
                f.d.rectangle([x * R.SS, (y + dy) * R.SS, (x + b[2]) * R.SS, (y + dy + b[3]) * R.SS], fill=sub["c"])
        frames.append(f.im.resize((VW, VH), Image.LANCZOS))
    return frames, len(frames) - 5

def main():
    item = json.load(open(R.ITEMS))["pairs"][R.PAIR]
    assert item["scene"] == R.SCENE and item["pair"] == R.PAIR
    sc = [x for x in json.load(open(f"{R.SNAP}/metadata/3d_annotation.json")) if str(x["scene_id"]) == R.SCENE][0]
    obj = {o["id"]: o for o in sc["objects"]}
    m0, m1 = item["members"]
    ids = {"anchor": item["anchor_id"], "target": item["target_id"], "facing0": m0["facing_id"], "facing1": m1["facing_id"]}
    name = {"anchor": item["anchor"], "target": item["target"], "facing0": m0["facing"], "facing1": m1["facing"]}
    corners = {k: R.box_corners(obj[i]["obb"]) for k, i in ids.items()}
    centre = {k: np.array(obj[i]["obb"]["center"]) for k, i in ids.items()}
    obs = centre["anchor"][:2]
    V = (centre["target"][:2] - obs) / np.linalg.norm(centre["target"][:2] - obs)
    U = np.array([V[1], -V[0]])
    uv = lambda X: np.stack([(X[..., :2] - obs) @ U, (X[..., :2] - obs) @ V], -1)
    poly = uv(np.array([[*p, 0] for p in sc["scene_area_2d_polygon"]]))
    scale = R.MAP["w"] / (R.MAP["u"][1] - R.MAP["u"][0])
    x0, y0 = R.MAP["x0"], R.MAP["y0"]
    to = lambda q: (x0 + (q[0] - R.MAP["u"][0]) * scale, y0 + (R.MAP["v"][1] - q[1]) * scale)

    # the static page: plan, box footprints, labels, line of sight to the target
    import cv2
    pg = R.Page()
    P, C = R.load_mesh()
    plan, _ = R.plan_image(P, C, obs, U, V, poly, uv(corners["target"]), scale)
    pg.paste(plan, x0, y0, plan.width, plan.height)
    for k in ids:
        hull = cv2.convexHull(uv(corners[k]).astype(np.float32))[:, 0]
        pts = [to(q) for q in hull]
        pg.line(pts + [pts[0]], R.COL[k], 4.5, halo=2.5)
    hi = {k: uv(corners[k]) for k in ids}
    pg.plate(*to((hi["target"][:, 0].max() + 0.15, uv(centre["target"])[1])), name["target"], 32, swatch=R.COL["target"])
    pg.plate(*to((0, hi["anchor"][:, 1].min() - 0.35)), name["anchor"], 32, anchor="mm", swatch=R.COL["anchor"])
    t0 = hi["facing0"]
    pg.plate(*to((t0[:, 0].max() + 0.12, t0[:, 1].max() - 0.05)), name["facing0"], 32, swatch=R.COL["facing0"])
    t1 = hi["facing1"]
    pg.plate(*to((uv(centre["facing1"])[0], t1[:, 1].max() + 0.35)), name["facing1"], 32, anchor="mm", swatch=R.COL["facing1"])
    base = Image.new("RGB", (R.W * R.SS, (R.H + BAND) * R.SS), "white")
    base.paste(pg.im, (0, 0))

    tgt = uv(centre["target"])
    th = [np.degrees(np.arctan2(*uv(centre[k])[::-1])) for k in ("facing0", "facing1")]   # heading angles, CCW from +u

    def quadrant(theta):
        h = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
        right = np.array([h[1], -h[0]])
        return ("front" if tgt @ h > 0 else "back") + "-" + ("right" if tgt @ right > 0 else "left")
    assert quadrant(th[0]) == m0["quadrant"] and quadrant(th[1]) == m1["quadrant"], (quadrant(th[0]), quadrant(th[1]), m0["quadrant"], m1["quadrant"])

    def frame(theta, which, turning, band=True):
        f = Frame(base)
        q = quadrant(theta)
        o = np.zeros(2)
        n = int(np.linalg.norm(tgt) / 0.2)                               # line of sight to the target, dashed
        for i in range(0, n, 2):
            f.line([to(tgt * i / n), to(tgt * min(i + 1, n) / n)], R.INK, 3.5, halo=2)
        for lab, a0, a1 in QUADS:
            arc = [o] + [RADIUS * np.array([np.cos(np.radians(theta + a)), np.sin(np.radians(theta + a))]) for a in np.linspace(a0, a1, 30)]
            pts = [to(p) for p in arc]
            f.poly(pts, fill=rgba(R.COL["target"], 95) if lab == q else (255, 255, 255, 70))
            f.line(pts + [pts[0]], "white", 2.5)
            mid = np.radians(theta + (a0 + a1) / 2)
            if lab == q:                                                 # only the quadrant that holds the target is named
                f.plate(*to(0.62 * RADIUS * np.array([np.cos(mid), np.sin(mid)])), lab, 30, "SemiBold", anchor="mm", pad=(6, 3))
        col = mix(R.COL["facing0"], R.COL["facing1"], which)
        d = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta))])
        tip = d * (RADIUS + 0.35)
        nrm = np.array([-d[1], d[0]])
        f.line([to(o), to(tip - d * 0.3)], col, 7, halo=3)
        head = [to(tip), to(tip - d * 0.45 + nrm * 0.2), to(tip - d * 0.45 - nrm * 0.2)]
        f.poly(head, fill="white")
        f.line(head + [head[0]], "white", 5)
        f.poly(head, fill=col)
        xo, yo = to(o)
        for rr, c in ((13, "white"), (10, R.INK)):
            f.d.ellipse([(xo - rr) * R.SS, (yo - rr) * R.SS, (xo + rr) * R.SS, (yo + rr) * R.SS], fill=c)
        # caption band: one line
        y = R.H + 45
        if not band:
            return f.im.crop((0, 0, R.W * R.SS, R.H * R.SS)).resize((R.W, R.H), Image.LANCZOS)
        if turning:
            f.text(R.W / 2, y, "turning", 44, "#9aa1ab", "SemiBold", anchor="mm")
        else:
            facing = name["facing1"] if which > 0.5 else name["facing0"]
            fcol = R.COL["facing1"] if which > 0.5 else R.COL["facing0"]
            parts = [(f"facing the {facing}", fcol, "SemiBold"), ("  —  ", R.INK, "Regular"), (f"{name['target']} {q}", R.COL["target"], "Bold")]
            x = R.W / 2 - sum(f.width(t, 44, wt) for t, _, wt in parts) / 2
            for t, c, wt in parts:
                f.text(x, y, t, 44, c, wt, anchor="lm")
                x += f.width(t, 44, wt)
        return f.im.resize((R.W, R.H + BAND), Image.LANCZOS)

    ease = lambda t: t * t * (3 - 2 * t)
    seq = [(th[0], 0.0, False)] * int(HOLD * FPS)
    seq += [(th[0] + (th[1] - th[0]) * ease(i / (TURN * FPS)), ease(i / (TURN * FPS)), True) for i in range(1, int(TURN * FPS))]
    seq += [(th[1], 1.0, False)] * int(HOLD * FPS)
    seq += [(th[1] + (th[0] - th[1]) * ease(i / (TURN * FPS)), 1 - ease(i / (TURN * FPS)), True) for i in range(1, int(TURN * FPS))]
    # video 1: the turn, plan left, the caption right
    def landscape(theta, which, turning):
        """The plan and a short caption beside it, centred as one group (the caption never reaches the edge)."""
        plan = frame(theta, which, turning, band=False)
        h = VH - 80
        plan = plan.resize((round(plan.width * h / plan.height), h), Image.LANCZOS)
        f = Frame(Image.new("RGB", (VW * R.SS, VH * R.SS), "white"))
        cap_w = max(f.width(t, 60, "Bold") for t in (name["facing0"], name["facing1"], "front-right", "front-left"))
        cap_w = max(cap_w, f.width("refrigerator", 44))
        gap = 80
        x0 = (VW - (plan.width + gap + cap_w)) / 2
        f.paste(plan, x0, 40, plan.width, plan.height)
        x, y = x0 + plan.width + gap, VH / 2
        if turning:
            f.text(x, y, "turning", 52, "#9aa1ab", "SemiBold", anchor="lm")
        else:
            facing, fc = (name["facing1"], R.COL["facing1"]) if which > 0.5 else (name["facing0"], R.COL["facing0"])
            f.text(x, y - 150, "facing the", 44, "#5f6670", anchor="lm")
            f.text(x, y - 85, facing, 60, fc, "Bold", anchor="lm")
            f.text(x, y + 30, name["target"], 44, "#5f6670", anchor="lm")
            f.text(x, y + 95, quadrant(theta), 60, R.COL["target"], "Bold", anchor="lm")
        return f.im.resize((VW, VH), Image.LANCZOS)

    cache, frames = {}, []
    for theta, which, turning in seq:
        key = (round(theta, 4), round(which, 4), turning)
        if key not in cache:
            cache[key] = landscape(theta, which, turning)
        frames.append(cache[key])
    os.makedirs(FIGS, exist_ok=True)
    write(frames, f"{FIGS}/video1_turn", 0)
    print(f"tv {th[0]:.1f} deg, microwave {th[1]:.1f} deg")

    # videos 2 and 3: the Q swap and the random-subspace control
    D = pair_data()
    assert QUAD_ORDER[int(D["tv"].argmax())] == m0["quadrant"] and QUAD_ORDER[int(D["mw"].argmax())] == m1["quadrant"]
    assert QUAD_ORDER[int(D["swap"].argmax())] == m1["quadrant"] and QUAD_ORDER[int(D["rand"].argmax())] == m0["quadrant"]
    th_h = 430
    thumbs = {}
    for key, (theta, which) in (("tv", (th[0], 0.0)), ("mw", (th[1], 1.0))):
        im = frame(theta, which, False, band=False)
        thumbs[key] = im.resize((round(im.width * th_h / im.height), th_h), Image.LANCZOS)
    for kind, stem in (("q", "video2_q_swap"), ("rand", "video3_random_swap")):
        fr, still = swap_video(kind, D, thumbs, name)
        write(fr, f"{FIGS}/{stem}", still)
    print(f"S: tv {S_of(D['tv']):+.2f}, microwave {S_of(D['mw']):+.2f}, tv + Q swap {S_of(D['swap']):+.2f}, tv + random swap {S_of(D['rand']):+.2f}")

if __name__ == "__main__":
    main()
