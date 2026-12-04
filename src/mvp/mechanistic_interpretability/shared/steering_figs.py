"""Figures of the interventions of steering.py, drawn with PIL after docs/chart_style.md (no GPU).

Reads results/explainability/revsi/steer/<run>/ through steering_report.load and writes PNGs (1920x1080) to results/explainability/revsi/steer/figs/.
Terms are those of steering_report.py. Every point is a mean over confirmation recipients; bands and error bars are
95% intervals from 2,000 bootstrap resamples of rooms.

  steer_LR.png   mean P(right) and mean P(front) against the signed strength alpha of steering along u_LR at the site
  steer_FB.png   the same for u_FB (exploratory)
  transfer.png   mirror transfer: share of side-differing pairs whose pick becomes the source's pick, by projection set

  python -m mvp.mechanistic_interpretability.shared.steering_figs [--out results/explainability/revsi/steer]
"""
import argparse, os, sys
sys.path.insert(0, "src")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.shared.readouts import AXES, RUNS
from mvp.mechanistic_interpretability.shared.steering import ALPHAS, N_CTRL, SETS
from mvp.mechanistic_interpretability.shared.steering_report import Boot, load, subsets, values

FONTS = "/shared/workspace/povejmo/fonts/open-sans"
INK, GREY, RULE, GRID, ACCENT, LORA, MID = "#232830", "#5f6670", "#c9ced6", "#eceef1", "#133844", "#7d60b6", "#9aa1ab"
SS = 2                                                                   # supersampling factor
W, H = 1920, 1080
MODEL = {"qknu": ("SpaceTime-VLM", ACCENT), "lora": ("LoRA only", LORA)}
NAME = {"LR": "left/right", "FB": "front/back"}
POS = {"LR": "right", "FB": "front"}


def kind(run):
    return "qknu" if "qknu" in run else "lora"


def seed(run):
    return int(run[-1])


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * SS, H * SS), "white")
        self.d = ImageDraw.Draw(self.im, "RGBA")
        self.fonts = {}

    def font(self, size, bold=False):
        k = (size, bold)
        if k not in self.fonts:
            self.fonts[k] = ImageFont.truetype(f"{FONTS}/OpenSans-{'Bold' if bold else 'Regular'}.ttf", size * SS)
        return self.fonts[k]

    def text(self, x, y, s, size=22, fill=INK, bold=False, anchor="la"):
        self.d.text((x * SS, y * SS), s, font=self.font(size, bold), fill=fill, anchor=anchor)

    def width(self, s, size=22, bold=False):
        return self.d.textlength(s, font=self.font(size, bold)) / SS

    def vtext(self, x, y, s, size=26, fill=INK):
        """Text rotated by 90 degrees, centred on (x, y)."""
        f = self.font(size)
        w, h = int(self.d.textlength(s, font=f)) + 4 * SS, int(size * SS * 1.5)
        t = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        ImageDraw.Draw(t).text((w // 2, h // 2), s, font=f, fill=fill, anchor="mm")
        t = t.rotate(90, expand=True)
        self.im.paste(t, (int(x * SS - t.width / 2), int(y * SS - t.height / 2)), t)

    def line(self, pts, fill, width, dash=None):
        pts = [(x * SS, y * SS) for x, y in pts]
        if dash is None:
            self.d.line(pts, fill=fill, width=int(width * SS), joint="curve")
            return
        on, off = dash[0] * SS, dash[1] * SS
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):                  # dashes restart on every segment
            n = float(np.hypot(x1 - x0, y1 - y0))
            t = 0.0
            while t < n:
                e = min(t + on, n)
                self.d.line([(x0 + (x1 - x0) * t / n, y0 + (y1 - y0) * t / n), (x0 + (x1 - x0) * e / n, y0 + (y1 - y0) * e / n)],
                            fill=fill, width=int(width * SS))
                t += on + off

    def band(self, upper, lower, fill, alpha=0.2):
        rgb = tuple(int(fill[i:i + 2], 16) for i in (1, 3, 5))
        self.d.polygon([(x * SS, y * SS) for x, y in upper + lower[::-1]], fill=(*rgb, int(255 * alpha)))

    def dot(self, x, y, r, fill, hollow=False):
        box = [(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS]
        self.d.ellipse(box, fill="white" if hollow else fill, outline=fill, width=int(2.5 * SS))

    def rect(self, x0, y0, x1, y1, fill):
        self.d.rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=fill)

    def save(self, path):
        self.im.resize((W, H), Image.LANCZOS).save(path)


class Panel:
    """A plot area with left and bottom axes, horizontal gridlines, a title, axis labels and a legend inside."""

    def __init__(self, c, x0, x1, y0, y1, xr, yr):
        self.c, self.x0, self.x1, self.y0, self.y1, self.xr, self.yr = c, x0, x1, y0, y1, xr, yr

    def X(self, v):
        return self.x0 + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * (self.x1 - self.x0)

    def Y(self, v):
        return self.y1 - (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * (self.y1 - self.y0)

    def frame(self, title, xlabel, ylabel, yticks, xticks=None, xnames=None, yfmt="{:g}"):
        c = self.c
        c.text(self.x0 - 78, self.y0 - 84, title, 34, bold=True)
        for v in yticks:
            c.line([(self.x0, self.Y(v)), (self.x1, self.Y(v))], GRID, 1)
            c.text(self.x0 - 14, self.Y(v), yfmt.format(v), 22, anchor="rm")
        c.line([(self.x0, self.y0), (self.x0, self.y1)], RULE, 2)
        c.line([(self.x0, self.y1), (self.x1, self.y1)], RULE, 2)
        for v in xticks or []:
            c.line([(self.X(v), self.y1), (self.X(v), self.y1 + 8)], RULE, 2)
            c.text(self.X(v), self.y1 + 16, f"{v:g}", 22, anchor="ma")
        for v, s in xnames or []:
            c.text(self.X(v), self.y1 + 16, s, 22, anchor="ma")
        c.text((self.x0 + self.x1) / 2, self.y1 + 62, xlabel, 26, anchor="ma")
        c.vtext(self.x0 - 92, (self.y0 + self.y1) / 2, ylabel, 26)

    def legend(self, items, x, y, step=36):
        """items: (label, colour, dash, line width); on a white box with no border."""
        c = self.c
        w = max(c.width(s[0], 22) for s in items) + 92
        c.rect(x - 12, y - 10, x + w, y + step * len(items) - 2, "white")
        for i, (label, col, dash, lw) in enumerate(items):
            yy = y + i * step + 14
            if lw:
                c.line([(x, yy), (x + 56, yy)], col, lw, dash)
            else:
                c.rect(x + 14, yy - 12, x + 42, yy + 12, col)
            c.text(x + 72, yy, label, 22, anchor="lm")


SITES = {"site": "end-of-question site", "comparison": "pre-option site", "final": "final site"}


def steering(Ss, ax, path, sub="conf"):
    """Two panels (end-of-question site, final site): the summed option probability on the steered axis against signed strength."""
    c = Canvas()
    alphas = sorted({0.0, *ALPHAS})
    n = int(subsets(Ss[RUNS[0]])[sub].sum())
    for k, site in enumerate(("site", "final")):
        p = Panel(c, 196 + k * 880, 196 + k * 880 + 740, 200, 800, (-4.3, 4.3), (0, 1))
        p.frame(f"{NAME[ax].capitalize()} steering, {SITES[site]}", f"Steering strength (class gaps; + = towards {POS[ax]})",
                f"Mean P({POS[ax]}) (probability)", [0, 0.2, 0.4, 0.6, 0.8, 1], [-4, -2, -1, 0, 1, 2, 4])
        items = []
        for r in RUNS:
            S = Ss[r]
            bt = Boot(S["room"], subsets(S)[sub])
            name, col = MODEL[kind(r)]
            est = [bt.est(S["prob"][ax][:, S["ix"]["base" if a == 0 else f"{site}/steer/{ax}/dom/{a:+g}"]]) for a in alphas]
            if not seed(r):
                c.band([(p.X(a), p.Y(e[2])) for a, e in zip(alphas, est)], [(p.X(a), p.Y(e[1])) for a, e in zip(alphas, est)], col)
            dash, lw = (None if not seed(r) else (14, 8)), (4 if kind(r) == "qknu" else 3)
            c.line([(p.X(a), p.Y(e[0])) for a, e in zip(alphas, est)], col, lw, dash)
            for a, e in zip(alphas, est):
                c.dot(p.X(a), p.Y(e[0]), 6, col, hollow=bool(seed(r)))
            items.append((f"{name}, seed {seed(r)}", col, dash, lw))
        if site == "site":                                                # the control directions exist at this site only
            for r in RUNS[::2]:
                S = Ss[r]
                mask = subsets(S)[sub]
                ys = [np.mean([S["prob"][ax][mask, S["ix"]["base" if a == 0 else f"site/perm{i}/{ax}/{a:+g}"]].mean() for i in range(N_CTRL)]) for a in alphas]
                dash = None if kind(r) == "qknu" else (6, 6)
                c.line([(p.X(a), p.Y(y)) for a, y in zip(alphas, ys)], MID, 2, dash)
                items.append((f"label-permuted direction, {MODEL[kind(r)][0]}", MID, dash, 2))
        p.legend(items, p.x0 + 24, p.y0 + 6 if ax == "LR" else p.y1 - 36 * len(items) - 16)
    c.text(118, 920, f"ReVSI-32 relative direction · {n} confirmation prompts (original and mirrored video; rooms held out from readout fitting and steering selection) · "
           "direction = difference of class means,", 19, GREY)
    c.text(118, 946, "strength in units of the class gap · end-of-question site = residual state at the question mark, final site = layer-15 attention output at the last "
           "prompt position ·", 19, GREY)
    c.text(118, 972, f"bands = 95% room-bootstrap intervals (seed 0) · label-permuted = mean of {N_CTRL} directions, seed 0 · results/explainability/revsi/steer/<run>/logits.npy", 19, GREY)
    c.save(path)


def transfer(Ss, path, sub="conf"):
    """Bars: mirror transfer by site and by what is copied; the share of pairs whose pick becomes the source's pick."""
    c = Canvas()
    groups = [("site", "full", "End of question\nwhole state"), ("comparison", "full", "Before options\nwhole state"), ("final", "LR", "Final site\nleft/right projection"),
              ("final", "both", "Final site\nboth projections"), ("final", "full", "Final site\nwhole attention output")]
    p = Panel(c, 196, 1816, 200, 780, (0, len(groups)), (0, 1))
    p.frame("Mirror transfer changes the answer only at the final site, and only with the whole state", "",
            "Share of pairs (pick = source's pick)", [0, 0.2, 0.4, 0.6, 0.8, 1])
    for i, (_, _, lab) in enumerate(groups):
        for k, line in enumerate(lab.split("\n")):
            c.text(p.X(i + 0.5), p.y1 + 16 + 30 * k, line, 22, anchor="ma")
    c.text((p.x0 + p.x1) / 2, p.y1 + 92, "Site and what is copied from the same question on the mirrored video", 26, anchor="ma")
    Vs = {r: values(Ss[r]) for r in RUNS}
    bw, items = 120, []
    for j, kd in enumerate(("qknu", "lora")):
        name, col = MODEL[kd]
        items.append((f"{name} (bar = mean of 2 seeds, dots = seeds)", col, None, 0))
        for i, (site, s, _) in enumerate(groups):
            es = [Boot(Ss[r]["room"], subsets(Ss[r])[sub]).est(Vs[r][f"{site}.dom.o0.mirror/{s}/to_src"])[0] for r in RUNS if kind(r) == kd]
            x = p.X(i + 0.5) + (j - 1) * (bw + 8) + 4
            m = float(np.mean(es))
            c.rect(x, min(p.Y(m), p.y1 - 3), x + bw, p.y1 - 1, col)
            for q, e in enumerate(es):
                c.d.ellipse([(x + bw / 2 + (q - 0.5) * 36 - 7) * SS, (p.Y(e) - 7) * SS, (x + bw / 2 + (q - 0.5) * 36 + 7) * SS, (p.Y(e) + 7) * SS],
                            fill="white", outline=INK, width=int(2 * SS))
            c.text(x + bw / 2, p.Y(max(es)) - 16, f"{m:.2f}", 22, anchor="ms")
    p.legend(items, p.x0 + 24, p.y0 + 6)
    c.text(118, 920, "ReVSI-32 relative direction · confirmation prompts whose unedited pick differs from the mirrored prompt's pick in side only (192 to 228 of 246 per run; rooms held out "
           "from readout fitting and", 19, GREY)
    c.text(118, 946, "steering selection) · end of question = residual state at the question mark, before options = residual state at the line break after 'Options:', each at its "
           "frozen layer;", 19, GREY)
    c.text(118, 972, "final site = layer-15 attention output at the last prompt position · projections on difference-of-class-means directions · results/explainability/revsi/steer/<run>/logits.npy", 19, GREY)
    c.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/explainability/revsi/steer")
    args = ap.parse_args()
    Ss = {r: load(r, args.out) for r in RUNS}
    d = os.path.join(ROOT, args.out, "figs")
    os.makedirs(d, exist_ok=True)
    for ax in AXES:
        steering(Ss, ax, f"{d}/steer_{ax}.png")
    transfer(Ss, f"{d}/transfer.png")
    print(d)


if __name__ == "__main__":
    main()
