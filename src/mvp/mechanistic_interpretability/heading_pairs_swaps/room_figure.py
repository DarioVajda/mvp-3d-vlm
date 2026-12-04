"""The example heading pair in its real room: the ARKitScenes scan of the room seen from above with the ReVSI 3D boxes
of the four objects of the question and the two facing directions. A figure for the paper (PIL, after docs/chart_style.md:
Open Sans, direct labels, a simple legend inside the plot; no title or source line, which the paper's caption carries).
No model, no GPU.

Pair: results/explainability/revsi/heading_v1/select/items.json, pair 3 (room arkit_visit_422381, ARKitScenes video 42446540):
"If I am standing by the printer and facing the tv / the microwave, is the refrigerator to my front-left, ...?"
(front-left at 35 degrees left / front-right at 38 degrees right; angles from items.json, between box centres).

Data
  scan     ARKitScenes 3DOD, video 42446540 (Validation split): mesh and 3D box annotation (the archive also holds the
           camera frames), under data/raw/ARKitScenes-3dod/<video>/. Fetched once with --fetch inside a
           Slurm job (CPU only; about 115 MB), never on the login node.
  boxes    ReVSI metadata/3d_annotation.json (Hugging Face snapshot below): the same world frame as the scan (checked:
           the box centres of the tv and the refrigerator equal those of the ARKitScenes annotation).
Plan view  origin at the printer's box centre, v toward the refrigerator, u to the right of v (seen from above, z up:
           a rotation, not a mirror image). Points of the mesh (vertices and face centroids) above ZCUT (the ceiling)
           are dropped; the highest point wins each pixel; outside the room polygon of ReVSI the page is left white.
           The scan did not capture the top of the refrigerator; its footprint is filled in light grey.

  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.room_figure                # writes results/explainability/revsi/heading_v1/figs/room_pair3.png
  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.room_figure --fetch        # downloads the scan (in a Slurm job)
"""
import argparse, json, os, sys, urllib.error, urllib.request, zipfile
sys.path.insert(0, "src")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.shared.steering_figs import FONTS, INK

PAIR = 3
SCENE = "42446540"
ARK = f"{ROOT}/data/raw/ARKitScenes-3dod"
SNAP = "/shared/workspace/povejmo/huggingface_cache/hub/datasets--3dlg-hcvc--ReVSI/snapshots/345a811321e2c9ec2b91a2e8df13e3a124584fa8"
ITEMS = f"{ROOT}/results/explainability/revsi/heading_v1/select/items.json"
OUT = f"{ROOT}/results/explainability/revsi/heading_v1/figs/room_pair3.png"
BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod"
ZCUT = 0.95                     # metres; the ceiling of this scan starts at z = 1.0, the tallest box top is 0.46
UNSCANNED = (222, 224, 226)     # fill of the refrigerator's top, which the scan did not capture
ROLE = {"anchor": "I stand here", "target": "the target"}
COL = {"anchor": "#c98a00", "facing0": "#c0392b", "facing1": "#2f6db3", "target": "#2e8b57"}
SS = 2                          # supersampling
MAP = dict(x0=20, y0=20, w=1200, u=(-4.4, 3.45), v=(-0.95, 7.4))       # plan extent in metres, page position in px
W = MAP["w"] + 2 * MAP["x0"]
H = round(MAP["w"] * (MAP["v"][1] - MAP["v"][0]) / (MAP["u"][1] - MAP["u"][0])) + 2 * MAP["y0"]


def fetch(vid=SCENE):
    """Download and unpack one ARKitScenes 3DOD scene (tries the Training, then the Validation split)."""
    os.makedirs(ARK, exist_ok=True)
    z = f"{ARK}/{vid}.zip"
    if os.path.isdir(f"{ARK}/{vid}"):
        return
    for split in ("Training", "Validation"):
        try:
            with urllib.request.urlopen(f"{BASE}/{split}/{vid}.zip") as r, open(z + ".part", "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            os.replace(z + ".part", z)
            break
        except urllib.error.HTTPError as e:
            print(f"{split}: HTTP {e.code}", flush=True)
    else:
        sys.exit(f"{vid} not found")
    with zipfile.ZipFile(z) as a:
        a.extractall(ARK)
    os.remove(z)


# ---------------------------------------------------------------------------------------------------- scene data
def load_mesh():
    with open(f"{ARK}/{SCENE}/{SCENE}_3dod_mesh.ply", "rb") as f:
        n = nf = None
        while (line := f.readline().decode().strip()) != "end_header":
            if line.startswith("element vertex"): n = int(line.split()[-1])
            if line.startswith("element face"): nf = int(line.split()[-1])
        v = np.frombuffer(f.read(n * 16), dtype=np.dtype([("xyz", "<f4", 3), ("rgba", "u1", 4)]))
        fc = np.frombuffer(f.read(nf * 13), dtype=np.dtype([("k", "u1"), ("idx", "<i4", 3)]))
    assert (fc["k"] == 3).all()
    xyz, rgb, faces = v["xyz"].astype(np.float64), v["rgba"][:, :3], fc["idx"]
    return np.vstack([xyz, xyz[faces].mean(1)]), np.vstack([rgb, rgb[faces].astype(np.float32).mean(1).astype(np.uint8)])


def box_corners(obb):
    c, e, R = np.array(obb["center"]), np.array(obb["extent"]) / 2, np.array(obb["rotation"])
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    return c + (s * e) @ R                                               # the rows of R are the box axes


# ---------------------------------------------------------------------------------------------------- drawing
class Page:
    def __init__(self):
        self.im = Image.new("RGB", (W * SS, H * SS), "white")
        self.d = ImageDraw.Draw(self.im, "RGBA")
        self.fonts = {}

    def font(self, size, weight="Regular"):
        if (size, weight) not in self.fonts:
            self.fonts[size, weight] = ImageFont.truetype(f"{FONTS}/OpenSans-{weight}.ttf", int(size * SS))
        return self.fonts[size, weight]

    def text(self, x, y, s, size=26, fill=INK, weight="Regular", anchor="la"):
        self.d.text((x * SS, y * SS), s, font=self.font(size, weight), fill=fill, anchor=anchor)

    def width(self, s, size=26, weight="Regular"):
        return self.d.textlength(s, font=self.font(size, weight)) / SS

    def line(self, pts, fill, width, halo=0):
        pts = [(x * SS, y * SS) for x, y in pts]
        if halo:
            self.d.line(pts, fill="white", width=int((width + 2 * halo) * SS), joint="curve")
        self.d.line(pts, fill=fill, width=int(width * SS), joint="curve")

    def poly(self, pts, fill=None, outline=None, width=0):
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=fill)
        if outline:
            self.line(list(pts) + [pts[0]], outline, width)

    def plate(self, x, y, s, size, weight="SemiBold", anchor="lm", pad=(10, 6), swatch=None):
        """A label on a white plate (square corners, no border); (x, y) anchors the text."""
        x0, y0, x1, y1 = (v / SS for v in self.d.textbbox((x * SS, y * SS), s, font=self.font(size, weight), anchor=anchor))
        sw = 26 if swatch else 0
        self.d.rectangle([(x0 - pad[0] - sw) * SS, (y0 - pad[1]) * SS, (x1 + pad[0]) * SS, (y1 + pad[1]) * SS], fill=(255, 255, 255, 235))
        if swatch:
            self.d.rectangle([(x0 - sw) * SS, ((y0 + y1) / 2 - 8) * SS, (x0 - sw + 16) * SS, ((y0 + y1) / 2 + 8) * SS], fill=swatch)
        self.text(x, y, s, size, INK, weight, anchor)

    def paste(self, img, x, y, w, h):
        self.im.paste(img.resize((int(w * SS), int(h * SS)), Image.LANCZOS), (int(x * SS), int(y * SS)))

    def save(self, path):
        self.im.resize((W, H), Image.LANCZOS).save(path)


def plan_image(P, C, obs, U, V, poly, target_box, scale):
    """Top view of the scan in the plan frame, cropped to MAP, white outside the room polygon (plus a 20 cm margin)."""
    import cv2
    (u0, u1), (v0, v1) = MAP["u"], MAP["v"]
    w, h = int(round((u1 - u0) * scale)), int(round((v1 - v0) * scale))
    keep = P[:, 2] < ZCUT
    P, C = P[keep], C[keep]
    u, v = (P[:, :2] - obs) @ U, (P[:, :2] - obs) @ V
    px, py = ((u - u0) * scale).astype(int), ((v1 - v) * scale).astype(int)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    order = np.argsort(P[ok, 2], kind="stable")                         # the highest point is drawn last and wins
    img = np.full((h, w, 3), 255, np.uint8)
    hit = np.zeros((h, w), bool)
    img[py[ok][order], px[ok][order]] = C[ok][order]
    hit[py[ok][order], px[ok][order]] = True
    near = cv2.dilate(hit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    img = cv2.inpaint(img, ((~hit) & near).astype(np.uint8), 3, cv2.INPAINT_TELEA)
    to_px = lambda q: np.stack([(q[:, 0] - u0) * scale, (v1 - q[:, 1]) * scale], 1)
    hull = cv2.convexHull(to_px(target_box).astype(np.float32)).round().astype(np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [hull], 255)
    img[(m > 0) & (img.min(-1) > 240)] = UNSCANNED                       # the top of the refrigerator was not scanned
    room = np.zeros((h, w), np.uint8)
    cv2.fillPoly(room, [to_px(poly).round().astype(np.int32)], 255)
    room = cv2.dilate(room, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.4 * scale) | 1,) * 2))
    a = cv2.GaussianBlur(room, (0, 0), 2).astype(np.float32)[..., None] / 255
    return Image.fromarray((img * a + 255 * (1 - a)).astype(np.uint8)), float(hit.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    if args.fetch:
        return fetch()
    item = json.load(open(ITEMS))["pairs"][PAIR]
    assert item["scene"] == SCENE and item["pair"] == PAIR
    sc = [x for x in json.load(open(f"{SNAP}/metadata/3d_annotation.json")) if str(x["scene_id"]) == SCENE][0]
    obj = {o["id"]: o for o in sc["objects"]}
    m0, m1 = item["members"]
    ids = {"anchor": item["anchor_id"], "target": item["target_id"], "facing0": m0["facing_id"], "facing1": m1["facing_id"]}
    name = {"anchor": item["anchor"], "target": item["target"], "facing0": m0["facing"], "facing1": m1["facing"]}
    corners = {k: box_corners(obj[i]["obb"]) for k, i in ids.items()}
    centre = {k: np.array(obj[i]["obb"]["center"]) for k, i in ids.items()}
    obs = centre["anchor"][:2]
    V = (centre["target"][:2] - obs) / np.linalg.norm(centre["target"][:2] - obs)
    U = np.array([V[1], -V[0]])
    uv = lambda X: np.stack([(X[..., :2] - obs) @ U, (X[..., :2] - obs) @ V], -1)
    for m, k in ((m0, "facing0"), (m1, "facing1")):                    # the angles of items.json, from the boxes
        f = uv(centre[k]); ang = np.degrees(np.arctan2(f[0], f[1]))
        assert abs(abs(ang) - m["margin_deg"]) < 0.5, (k, ang, m["margin_deg"])
    poly = uv(np.array([[*p, 0] for p in sc["scene_area_2d_polygon"]]))

    pg = Page()
    scale = MAP["w"] / (MAP["u"][1] - MAP["u"][0])
    P, C = load_mesh()
    plan, cover = plan_image(P, C, obs, U, V, poly, uv(corners["target"]), scale)
    x0, y0 = MAP["x0"], MAP["y0"]
    pg.paste(plan, x0, y0, plan.width, plan.height)
    to = lambda q: (x0 + (q[0] - MAP["u"][0]) * scale, y0 + (MAP["v"][1] - q[1]) * scale)
    # footprints of the four boxes
    import cv2
    for k in ids:
        hull = cv2.convexHull(uv(corners[k]).astype(np.float32))[:, 0]
        pts = [to(q) for q in hull]
        pg.line(pts + [pts[0]], COL[k], 4.5, halo=2.5)
    # line of sight to the target, facing arrows, angle arcs
    o, tgt = np.zeros(2), uv(centre["target"])
    n = int(np.linalg.norm(tgt) / 0.2)
    for i in range(0, n, 2):
        pg.line([to(tgt * i / n), to(tgt * min(i + 1, n) / n)], INK, 3.5, halo=2)
    for k, m in (("facing0", m0), ("facing1", m1)):
        c = uv(centre[k]); d = c / np.linalg.norm(c); tip = c - d * 0.45; nrm = np.array([-d[1], d[0]])
        pg.line([to(o), to(tip - d * 0.25)], COL[k], 6, halo=3)
        head = [to(tip), to(tip - d * 0.42 + nrm * 0.18), to(tip - d * 0.42 - nrm * 0.18)]
        pg.poly(head, fill="white"); pg.line(head + [head[0]], "white", 5)
        pg.poly(head, fill=COL[k])
        th = np.degrees(np.arctan2(d[1], d[0]))
        arc = [to(1.15 * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])) for a in np.linspace(90, th, 40)]
        pg.line(arc, INK, 3, halo=2)
        mid = np.radians((90 + th) / 2)
        pg.plate(*to(1.62 * np.array([np.cos(mid), np.sin(mid)])), f"{m['margin_deg']:.0f}°", 30, "SemiBold", anchor="mm", pad=(6, 3))
    r = 9
    xo, yo = to(o)
    pg.d.ellipse([(xo - r - 3) * SS, (yo - r - 3) * SS, (xo + r + 3) * SS, (yo + r + 3) * SS], fill="white")
    pg.d.ellipse([(xo - r) * SS, (yo - r) * SS, (xo + r) * SS, (yo + r) * SS], fill=INK)
    # direct labels
    hi = {k: uv(corners[k]) for k in ids}
    pg.plate(*to((hi["target"][:, 0].max() + 0.15, uv(centre["target"])[1])), f"{name['target']} · {ROLE['target']}", 32, swatch=COL["target"])
    pg.plate(*to((0, hi["anchor"][:, 1].min() - 0.35)), f"{name['anchor']} · {ROLE['anchor']}", 32, anchor="mm", swatch=COL["anchor"])
    t0 = hi["facing0"]
    pg.plate(*to((t0[:, 0].max() + 0.12, t0[:, 1].max() - 0.05)), name["facing0"], 32, swatch=COL["facing0"])
    t1 = hi["facing1"]
    pg.plate(*to((uv(centre["facing1"])[0], t1[:, 1].max() + 0.35)), name["facing1"], 32, anchor="mm", swatch=COL["facing1"])
    # scale bar
    sx, sy = to((MAP["u"][1] - 1.35, MAP["v"][0] + 0.45))
    pg.line([(sx, sy), (sx + scale, sy)], INK, 4)
    pg.text(sx + scale / 2, sy + 10, "1 m", 30, INK, anchor="ma")

    # legend: bottom left, outside the room
    lx, ly = to((MAP["u"][0] + 0.15, MAP["v"][0] + 1.55))
    for i, (k, m) in enumerate((("facing0", m0), ("facing1", m1))):
        y = ly + i * 52
        pg.line([(lx, y), (lx + 50, y)], COL[k], 6)
        pg.poly([(lx + 68, y), (lx + 46, y - 12), (lx + 46, y + 12)], fill=COL[k])
        pg.text(lx + 86, y, f"facing the {m['facing']}", 32, INK, anchor="lm")
    y = ly + 2 * 52
    for i in range(3):
        pg.line([(lx + i * 24, y), (lx + i * 24 + 13, y)], INK, 3.5)
    pg.text(lx + 86, y, "to the target", 32, INK, anchor="lm")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pg.save(args.out)
    print(args.out, f"{W}x{H}, scan coverage of the plan {cover:.2f}")


if __name__ == "__main__":
    main()
