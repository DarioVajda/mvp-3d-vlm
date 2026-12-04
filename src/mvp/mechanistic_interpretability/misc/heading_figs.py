"""Figures of the heading study (heading_report.py), drawn with PIL after docs/chart_style.md (no GPU). Every dot is
one room (the unit of the study); a bar is the mean over rooms. Nothing is fitted or selected here.

  results/explainability/revsi/heading_v1/figs/
    layer9_rooms.png   SpaceTime-VLM, edit after layer 9, original video, fusion on: transfer toward the source by room.
                       Side-only pairs: the learned subspace at the target name against random subspaces, principal
                       components and the whole state, then the other locations. Front/back-only pairs: what the same
                       edit does to front/back (specificity of the left/right subspace).
                       Exploratory columns: "between names" and "whole question" (not among the pre-specified locations).
    option_lines.png   the four checkpoints, edit at the option lines, by label shift: side transfer counted by the
                       direction text of each line and by the letter it showed in the source (label-only control)
    wording.png        front/back score F on the published confirmation questions, agreements against exceptions of the
                       wording guess (stored unedited logits)

  python -m mvp.mechanistic_interpretability.misc.heading_figs [--smoke]
"""
import argparse, json, math, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps import OUT as HEAD
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_report import RUNS
from mvp.mechanistic_interpretability.misc.interchange_figs import source
from mvp.mechanistic_interpretability.shared.steering_figs import ACCENT, GREY, GRID, INK, MID, MODEL, RULE, SS, Canvas, Panel, kind, seed

ITEMS = "results/explainability/revsi/heading_v1/select/items.json"                    # the heading pairs (construct_heading_pairs.py)
LAB = lambda run: f"{MODEL[kind(run)][0]}, seed {seed(run)}"
COLOUR = lambda run: MODEL[kind(run)][1]


def ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 5, 10) if s * mag >= raw - 1e-12)
    a, b = math.floor(lo / step + 1e-9), math.ceil(hi / step - 1e-9)
    return [round(i * step, 10) for i in range(a, b + 1)]


def span(vals, pad=0.08, top=0.0):
    """Range of the finite values with zero inside, padded (top: extra head room for a legend, as a fraction)."""
    v = [float(x) for x in vals if x is not None and np.isfinite(x)] + [0.0]
    lo, hi = min(v), max(v)
    if hi - lo < 1e-9:
        hi = lo + 1.0
    return lo - (pad * (hi - lo) if lo < 0 else 0), hi + (pad + top) * (hi - lo)


def axes(c, P, yt, title="", sub="", ylabel=None, yfmt="{:g}"):
    """Gridlines, the zero line and the two axes of a panel; tick labels unless ylabel is None."""
    for v in yt:
        c.line([(P.x0, P.Y(v)), (P.x1, P.Y(v))], GRID, 1)
        if ylabel is not None:
            c.text(P.x0 - 14, P.Y(v), yfmt.format(v), 22, anchor="rm")
    if P.yr[0] < 0 < P.yr[1]:
        c.line([(P.x0, P.Y(0)), (P.x1, P.Y(0))], RULE, 2)
    c.line([(P.x0, P.y0), (P.x0, P.y1)], RULE, 2)
    c.line([(P.x0, P.y1), (P.x1, P.y1)], RULE, 2)
    if title:
        c.text(P.x0, P.y0 - 62, title, 24, bold=True)
    if sub:
        c.text(P.x0 + (c.width(title + "   ", 24, True) if title else 0), P.y0 - 60, sub, 21, GREY)
    if ylabel:
        c.vtext(P.x0 - 100, (P.y0 + P.y1) / 2, ylabel, 26)


def rdot(c, x, y, r, col, hollow=False):
    c.d.ellipse([(x - r - 1.5) * SS, (y - r - 1.5) * SS, (x + r + 1.5) * SS, (y + r + 1.5) * SS], fill="white")
    c.dot(x, y, r, col, hollow)


RAD = lambda n: 4 + 2.2 * math.sqrt(n)


def column(c, P, x, s, col, order, w=64, hollow=False, r=None, bar=INK):
    """The rooms of a nest() summary at column x, spread in a fixed order; radius by the number of pairs; mean as a bar."""
    if s is None:
        return c.text(P.X(x), (P.y0 + P.y1) / 2, "n/a", 20, GREY, anchor="mm")
    rooms = [k for k in order if k in s["rooms"]]
    for i, k in enumerate(rooms):
        dx = (i - (len(rooms) - 1) / 2) * w / max(len(rooms), 1)
        rdot(c, P.X(x) + dx, P.Y(s["rooms"][k]), r or RAD(s["n_pairs"][k]), col, hollow)
    c.line([(P.X(x) - w / 2 - 8, P.Y(s["mean"])), (P.X(x) + w / 2 + 8, P.Y(s["mean"]))], bar, 4)


def room_values(*stats):
    return [v for s in stats if s for v in list(s["rooms"].values()) + [s["mean"]]]


def size_legend(c, x, y, col, sizes=(1, 8), unit="pair"):
    """One row: two dot sizes and the mean bar."""
    for n in sizes:
        r = RAD(n)
        c.dot(x + r, y, r, col)
        s = f"room with {n} {unit}{'s' if n > 1 else ''}"
        c.text(x + 2 * r + 10, y, s, 21, anchor="lm")
        x += 2 * r + 10 + c.width(s, 21) + 34
    c.line([(x, y), (x + 44, y)], INK, 4)
    c.text(x + 56, y, "mean over rooms", 21, anchor="lm")


# ---------------------------------------------------------------- heading study

COLS1 = (("side-only", "eff_S", "q/das/target", "Learned", "target name"), ("side-only", "eff_S", "q/rand/target", "Random", "target name"),
         ("side-only", "eff_S", "q/pca/target", "Principal", "target name"), ("side-only", "eff_S", "q/whole/target", "Whole state", "target name"),
         ("side-only", "eff_S", "q/das/facing", "Learned", "facing name"), ("side-only", "eff_S", "q/whole/facing", "Whole state", "facing name"),
         ("side-only", "eff_S", "q/das/post", "Learned", "after target"), ("side-only", "eff_S", "q/das/shared", "Learned", "before facing"),
         ("side-only", "eff_S", "q/das/between", "Learned", "between *"), ("side-only", "eff_S", "q/das/joint", "Learned", "question *"),
         ("front/back-only", "eff_F", "q/das/target", "Learned", "target name"), ("front/back-only", "eff_F", "q/das/facing", "Learned", "facing name"),
         ("front/back-only", "eff_F", "q/rand/facing", "Random", "facing name"), ("front/back-only", "eff_F", "q/whole/facing", "Whole state", "facing name"))
GROUPS1 = ((0, 4, "Side-only pairs, side: target name (primary)"), (4, 10, "Side-only pairs, side: other locations"), (10, 14, "Front/back-only pairs, front/back"))


def fig_layer9(R, rooms, path, part="on/original"):
    runs = [r for r in R["runs"] if kind(r) == "qknu" and R["runs"][r].get("patch", {}).get(part)]
    if not runs:
        return print("layer9_rooms: no SpaceTime-VLM heading output")
    get = lambda run, col: (R["runs"][run]["patch"][part]["conditions"].get(col[2]) or {}).get(col[0], {}).get("all", {}).get(col[1])
    yt = ticks(*span([v for run in runs for col in COLS1 for v in room_values(get(run, col))], top=0.22))
    c = Canvas()
    c.text(96, 34, "Layer-9 exchange between the two headings of a pair, by room (SpaceTime-VLM)", 34, bold=True)
    c.text(96, 92, "Change of the answer toward the source after replacing the state at the named question tokens; original video, fusion on", 24, GREY)
    x0, x1, h = 200, 1830, 230
    for i, run in enumerate(runs[:2]):
        y0 = 236 + i * (h + 98)
        P = Panel(c, x0, x1, y0, y0 + h, (0, len(COLS1)), (yt[0], yt[-1]))
        k = R["runs"][run]["frozen"]["question"]["k"]
        axes(c, P, yt, "", "", "Toward the source (logits)" if i == 0 else "")
        c.text(P.x0, P.y0 - (88 if i == 0 else 44), LAB(run), 24, bold=True)
        c.text(P.x0 + c.width(LAB(run) + "   ", 24, True), P.y0 - (86 if i == 0 else 42), f"learned subspace of rank {k}", 21, GREY)
        for a, b, lab in GROUPS1:
            if a:
                c.line([(P.X(a), P.y0), (P.X(a), P.y1)], RULE, 2, (6, 6))
            if i == 0:
                c.text(P.X((a + b) / 2), P.y0 - 26, lab, 20, GREY, anchor="ms")
        for j, col in enumerate(COLS1):
            column(c, P, j + 0.5, get(run, col), COLOUR(run) if "das" in col[2] else MID, rooms, w=56)
        if i == 0:
            size_legend(c, P.x0 + 24, P.y0 + 22, COLOUR(run))
    for j, col in enumerate(COLS1):
        c.text(P.X(j + 0.5), P.y1 + 14, col[3], 18, anchor="ma")
        c.text(P.X(j + 0.5), P.y1 + 37, col[4], 18, anchor="ma")
    c.text((x0 + x1) / 2, P.y1 + 72, "What is replaced after layer 9, and at which tokens of the question", 26, anchor="ma")
    n = R["runs"][runs[0]]["patch"][part]["conditions"]["q/das/target"]
    cnt = lambda t: "n/a" if not n[t]["all"]["eff_S"] else f"{n[t]['all']['eff_S']['pairs']} pairs in {n[t]['all']['eff_S']['n_rooms']} rooms"
    source(c, ["Source: results/explainability/revsi/heading_v1/report/report.json. Side-only:", cnt("side-only") + "; front/back-only:", cnt("front/back-only") + ".",
               "Effect: sign of the source's correct side (or front/back) times the change of S (or F), directions averaged within a pair, pairs within a room.",
               "Learned: left/right subspace fitted on the discovery rooms of the mirror study; random: mean of three random subspaces of that rank; principal: top principal components.",
               "Before facing: identical states, must give 0. * exploratory locations (between the two names; all question tokens)."])
    c.save(path)
    print(path)


def fig_options(R, rooms, path, part="on/original"):
    runs = [r for r in RUNS if R["runs"].get(r, {}).get("shifts", {}).get(part)]
    if not runs:
        return print("option_lines: no output")
    def get(run, s, fam, key):
        e = R["runs"][run]["shifts"][part]["edit"].get(("" if s == 0 else f"s{s}/") + f"o/{fam}")
        return (e or {}).get("side-only", {}).get(key) if e else None
    series = (("das", "eff_S", "Learned subspace, by text", None, 4), ("das", "eff_S_letter", "Learned subspace, by letter", (10, 7), 4),
              ("rand", "eff_S", "Random subspaces, by text", None, 3), ("whole", "eff_S", "Whole state, by text", (3, 5), 3))
    vals = [v for run in runs for s in range(4) for v in room_values(get(run, s, "das", "eff_S")) + [(get(run, s, f, k) or {}).get("mean") for f, k, *_ in series]]
    yt = ticks(*span(vals, top=0.5), n=8)
    c = Canvas()
    c.text(96, 34, "Exchange at the option lines under a label shift, by checkpoint", 34, bold=True)
    c.text(96, 92, "Side-only pairs: change of the side score toward the source after replacing the state of the 20 option-line tokens; original video, fusion on", 24, GREY)
    gap, x0, y0, y1 = 44, 200, 250, 760
    w = (1824 - x0 - gap * (len(runs) - 1)) / len(runs)
    for i, run in enumerate(runs):
        P = Panel(c, x0 + i * (w + gap), x0 + i * (w + gap) + w, y0, y1, (-0.5, 3.5), (yt[0], yt[-1]))
        fz = R["runs"][run]["frozen"]["options"]
        axes(c, P, yt, LAB(run), "", "Side transfer toward the source (logits)" if i == 0 else None)
        c.text(P.x0, P.y0 - 30, f"after layer {fz['layer']}, rank {fz['k']}", 21, GREY)
        col = COLOUR(run)
        for s in range(4):
            c.text(P.X(s), P.y1 + 16, str(s), 22, anchor="ma")
            st = get(run, s, "das", "eff_S")
            if st:
                order = [k for k in rooms if k in st["rooms"]]
                for q, k in enumerate(order):
                    rdot(c, P.X(s) + (q - (len(order) - 1) / 2) * 9, P.Y(st["rooms"][k]), 5, MID)
        for fam, key, _, dash, lw in series:
            pts = [(P.X(s), P.Y(get(run, s, fam, key)["mean"])) for s in range(4) if get(run, s, fam, key)]
            cc = col if fam == "das" else (MID if fam == "rand" else INK)
            if len(pts) > 1:
                c.line(pts, cc, lw, dash)
            for x, y in pts:
                rdot(c, x, y, 7, cc, hollow=key == "eff_S_letter")
        if i == 0:
            c.text((x0 + 1824) / 2, P.y1 + 62, "Label shift of the recipient (line j shows the letter j + shift; the source always shows the printed letters)", 26, anchor="ma")
    xx, yy = x0 + 18, y0 + 22
    for fam, key, lab, dash, lw in series:
        cc = ACCENT if fam == "das" else (MID if fam == "rand" else INK)
        c.line([(xx, yy), (xx + 48, yy)], cc, lw, dash)
        c.dot(xx + 24, yy, 6, cc, key == "eff_S_letter")
        c.text(xx + 60, yy, lab, 20, anchor="lm")
        yy += 30
    c.dot(xx + 24, yy, 5, MID)
    c.text(xx + 60, yy, "One room (learned, by text)", 20, anchor="lm")
    source(c, ["Source: results/explainability/revsi/heading_v1/report/report.json (heading_report.py). Lines: mean over rooms; small grey dots: single rooms. By text: the sides are those of the direction text on each line;",
               "by letter: the sides are those of the letters the lines showed in the source. At shift 0 the two coincide. Under a shift the text stays on its line, so line and text cannot be told apart.",
               "In the legend the learned subspace is drawn in the colour of SpaceTime-VLM; in each panel it takes the colour of the model. Seeds and shifts are repeated measurements on the same rooms."])
    c.save(path)
    print(path)


def fig_wording(R, path):
    runs = [r for r in RUNS if R["runs"].get(r, {}).get("wording")]
    if not runs:
        return print("wording: no output")
    G = (("toward/agreement", "toward", "truth front"), ("toward/exception", "toward", "truth back"), ("away/agreement", "away", "truth back"), ("away/exception", "away", "truth front"))
    g = lambda run, k: R["runs"][run]["wording"]["groups"][k]
    yt = ticks(*span([v for run in runs for k, *_ in G for v in room_values(g(run, k)["F"])], top=0.3), n=8)
    c = Canvas()
    c.text(96, 34, "Front/back score on agreements and exceptions of the wording guess, by room", 34, bold=True)
    c.text(96, 92, "Published confirmation questions, unedited (original video, fusion on); wording guess: toward, front; away, back", 24, GREY)
    gap, x0, y0, y1 = 44, 200, 230, 730
    w = (1824 - x0 - gap * (len(runs) - 1)) / len(runs)
    for i, run in enumerate(runs):
        P = Panel(c, x0 + i * (w + gap), x0 + i * (w + gap) + w, y0, y1, (0, 4), (yt[0], yt[-1]))
        axes(c, P, yt, LAB(run), "", "F = front minus back (logits)" if i == 0 else None)
        c.line([(P.X(2), P.y0), (P.X(2), P.y1)], RULE, 2, (6, 6))
        for j, (k, wd, truth) in enumerate(G):
            s = g(run, k)
            column(c, P, j + 0.5, s["F"], COLOUR(run), sorted(s["F"]["rooms"]) if s["F"] else [], w=70, hollow=k.endswith("exception"), r=4.5)
            c.text(P.X(j + 0.5), P.y1 + 14, wd, 20, anchor="ma", bold=True)
            c.text(P.X(j + 0.5), P.y1 + 40, truth.split()[1], 20, anchor="ma")
            c.text(P.X(j + 0.5), P.y1 + 66, f"{s['n']} in {s['rooms']}", 18, GREY, anchor="ma")
        if i == 0:
            xx, yy = P.x0 + 20, P.y0 + 22
            for lab, hol in (("room, agreement", False), ("room, exception", True)):
                c.dot(xx + 6, yy, 6, COLOUR(run), hol)
                c.text(xx + 22, yy, lab, 21, anchor="lm")
                yy += 32
            c.line([(xx - 8, yy), (xx + 20, yy)], INK, 4)
            c.text(xx + 30, yy, "mean over rooms", 21, anchor="lm")
    c.text((x0 + 1824) / 2, y1 + 104, "Wording of the question (bold), correct answer, and number of questions in rooms", 26, anchor="ma")
    source(c, ["Source: results/explainability/revsi/heading_v1/report/report.json, from the stored logits of results/explainability/revsi/states/<run>/records.jsonl. One dot per room (mean of its questions);",
               "bar: mean over rooms. 232 questions: 209 agreements and 23 exceptions of the wording guess. A score above zero prefers a front answer. Descriptive; no intervention."])
    c.save(path)
    print(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sfx = "_smoke" if args.smoke else ""
    I = json.load(open(f"{ROOT}/{ITEMS}"))
    rooms = sorted({p["room"] for p in I["pairs"]})
    hp = f"{ROOT}/{HEAD}/report{sfx}/report.json"
    if os.path.exists(hp):
        R = json.load(open(hp))
        out = f"{ROOT}/{HEAD}/figs{sfx}"
        os.makedirs(out, exist_ok=True)
        fig_layer9(R, rooms, f"{out}/layer9_rooms.png")
        fig_options(R, rooms, f"{out}/option_lines.png")
        fig_wording(R, f"{out}/wording.png")


if __name__ == "__main__":
    main()
