"""Report of the observer-heading study on ReVSI-32 (CPU). Reads the outputs of heading_swaps (calib, heading), the
masks of object_masks, the stored states and logits of the published questions (results/explainability/revsi/states) and the published
index of the hand-off; fits nothing on the confirmation rooms.

Terms (as in heading_swaps)
  heading pair   two generated questions on one video with the same anchor and target and two facing objects. Pair type
                 side-only: the correct answers of the two members differ in left/right only; front/back-only: in
                 front/back only.
  recipient      the member whose pass is edited; source: the other member (same video, same fusion setting)
  S, F           side score  S = logsumexp(z_FR, z_BR) - logsumexp(z_FL, z_BL)  (right positive) and front/back score
                 F = logsumexp(z_FR, z_FL) - logsumexp(z_BR, z_BL)  (front positive) of the four option logits
  side effect    sign(source's correct side) x (S_edited - S_unedited): positive when the edit moves the recipient's
                 answer toward the source's side.  F effect: the same with the source's front/back and F.
  room mean      directions (recipient 0, 1) averaged within pair, pairs within room, rooms equally. The rooms are the
                 independent units; seeds, videos (original, reflected), fusion settings and label shifts are not.
  readout        a scalar read from the frozen question subspace Q (layer 9) at the last target token: Fisher
                 discriminant of left against right within Q, fitted on the published direction questions of the
                 discovery rooms only (for rank one: the orientation and the threshold of the single coordinate)

Sections of report.json / report.md (per checkpoint)
  calibration   the frozen question edit by token location on the mirror pairs (same question, original against
                mirrored video), confirmation and discovery rooms separately
  unpatched     accuracy on the 184 inputs (46 pairs x 2 members x 2 videos), fully correct four-condition sets by room
  wording       front/back preference on the published confirmation questions, wording exceptions against agreements
  readout       the layer-9 readout on the heading pairs, against the correct side and the model's unedited choice
  patch         the heading edits: side-only pairs (effect) and front/back-only pairs (specificity), controls, locations,
                jointly correct subset, leave-one-room-out
  options       the option-line edit in both models, with the label shifts (letter against line and text)
  fusion off    the same tables with the geometry not set (SpaceTime-VLM only)
  screen        screen side of the target (SAM 3 masks, not verified by hand) against the correct side

  python -m mvp.mechanistic_interpretability.heading_pairs_swaps.heading_report [--smoke]
"""
import argparse, csv, json, os, sys
sys.path.insert(0, "src")
import numpy as np
from mvp.mechanistic_interpretability import ROOT
from mvp.mechanistic_interpretability.heading_pairs_swaps.heading_swaps import LQ, OUT, UP, VIDEOS, frozen, sha_file
from mvp.mechanistic_interpretability.shared.steering import QUADS

RUNS = ("2B_v10_xa3_qknu_s0", "2B_v10_xa3_qknu_s1", "2B_v9_fmix_lora_s0", "2B_v9_fmix_lora_s1")
MODEL = lambda run: "SpaceTime-VLM" if "qknu" in run else "Additive" if "additive" in run else "LoRA only"
SEED = lambda run: int(run[-1])
INDEX = f"{OUT}/handoff/inputs/published_direction_index.csv"
MASKS = "results/explainability/revsi/masks_v1/masks.json"
RIGHT = np.array([q.endswith("right") for q in QUADS])
FRONT = np.array([q.startswith("front") for q in QUADS])
LEFT_X, RIGHT_X, MIN_FRAMES = 0.45, 0.55, 3            # screen side of an object: median centre of the frames with a mask
RIDGE = 1e-2                                           # of the mean within-class variance, fixed (not tuned)
PTYPES = ("side-only", "front/back-only")
SGN = lambda b: np.where(b, 1.0, -1.0)


def lse(z, m):
    x = z[..., m]
    mx = x.max(-1)
    return mx + np.log(np.exp(x - mx[..., None]).sum(-1))


side = lambda z: lse(z, RIGHT) - lse(z, ~RIGHT)
fb = lambda z: lse(z, FRONT) - lse(z, ~FRONT)


def nest(vals, pair, room):
    """Mean of the units within pair, pairs within room, rooms equally; per room, leave-one-room-out. NaN units are left out."""
    by = {}
    for v, p, r in zip(np.ravel(vals), np.ravel(pair), np.ravel(room)):
        if np.isfinite(v):
            by.setdefault(str(r), {}).setdefault(p, []).append(float(v))
    if not by:
        return None
    rm = {r: float(np.mean([np.mean(x) for x in d.values()])) for r, d in sorted(by.items())}
    v = np.array(list(rm.values()))
    out = {"mean": float(v.mean()), "rooms": rm, "n_rooms": len(rm), "n_pairs": {r: len(d) for r, d in sorted(by.items())},
           "pairs": sum(len(d) for d in by.values()), "units": sum(len(x) for d in by.values() for x in d.values()),
           "rooms_positive": int((v > 0).sum()), "pair_mean": float(np.mean([np.mean(x) for d in by.values() for x in d.values()]))}
    if len(rm) > 1:
        out["leave_one_room_out"] = {r: float((v.sum() - x) / (len(v) - 1)) for r, x in rm.items()}
    return out


class Heading:
    """The heading output of one run with the labels of its pairs."""
    def __init__(self, run, I, base):
        d = f"{base}/heading/{run}"
        self.run, self.dir = run, d
        self.cj = json.load(open(f"{d}/conditions.json"))
        self.meta = json.load(open(f"{d}/meta.json")) if os.path.exists(f"{d}/meta.json") else {}
        by = {p["pair_id"]: p for p in I["pairs"]}
        self.pairs = [by[i] for i in self.cj["pairs"]]
        self.names, self.cond = self.cj["names"], self.cj["conditions"]
        self.ci = {n: k for k, n in enumerate(self.names)}
        self.Z, self.done = np.load(f"{d}/logits.npy"), np.load(f"{d}/done.npy")
        self.mass = np.load(f"{d}/mass.npy")
        assert self.Z.shape[:4] == (len(self.pairs), 2, 2, 2) and self.Z.shape[4:] == (len(self.names), 4), self.Z.shape
        self.fusions = [f for f in self.cj["fusions"] if self.done[:, self.cj["fusion"].index(f)].all()]
        P = len(self.pairs)
        # correct quadrant [pair, video, member]: the reflected video swaps left and right
        self.quad = np.array([[[QUADS.index(m["quadrant" if b == 0 else "quadrant_reflected"]) for m in p["members"]] for b in (0, 1)] for p in self.pairs])
        assert (FRONT[self.quad[:, 0]] == FRONT[self.quad[:, 1]]).all() and (RIGHT[self.quad[:, 0]] != RIGHT[self.quad[:, 1]]).all()
        self.room = np.array([p["room"] for p in self.pairs])
        self.ptype = np.array([p["pair_type"] for p in self.pairs])
        self.pid = np.arange(P)
        for p, q in zip(self.pairs, self.quad):                             # the pair types as labelled
            same_s, same_f = RIGHT[q[0, 0]] == RIGHT[q[0, 1]], FRONT[q[0, 0]] == FRONT[q[0, 1]]
            assert (p["pair_type"] == "side-only") == (not same_s and same_f) and (p["pair_type"] == "front/back-only") == (same_s and not same_f), p["pair_id"]

    def base(self, f, b, shift=0):
        return self.Z[:, f, b, :, self.ci["base" if not shift else f"s{shift}/base"]]      # [P, member, 4]

    def units(self, f, b, name, shift=0):
        """Per pair and recipient member [P, 2]: the changes of an edit condition against the unedited pass with the
        same letters. 'rand' in a name stands for the mean over the three random subspaces."""
        if "rand" in name.split("/"):
            parts = [self.units(f, b, "/".join(f"rand{r}" if x == "rand" else x for x in name.split("/")), shift) for r in range(3)]
            return {k: np.mean([x[k] for x in parts], 0) for k in parts[0]}
        z0, z1 = self.base(f, b, shift), self.Z[:, f, b, :, self.ci[name]]
        qr = self.quad[:, b]
        qs = qr[:, ::-1]                                                    # the source: the other member
        dS, dF = side(z1) - side(z0), fb(z1) - fb(z0)
        p0, p1 = z0.argmax(-1), z1.argmax(-1)
        nan = ~np.isfinite(z1).all(-1)
        U = {"dS": dS, "dF": dF, "eff_S": SGN(RIGHT[qs]) * dS, "eff_F": SGN(FRONT[qs]) * dF, "abs_dS": np.abs(dS), "abs_dF": np.abs(dF),
             "to_src": (p1 == qs).astype(float), "side_to_src": (RIGHT[p1] == RIGHT[qs]).astype(float), "fb_to_src": (FRONT[p1] == FRONT[qs]).astype(float),
             "side_switch": (RIGHT[p1] != RIGHT[p0]).astype(float), "fb_kept": (FRONT[p1] == FRONT[p0]).astype(float),
             "correct_after": (p1 == qr).astype(float)}
        for k in U:
            U[k] = np.where(nan, np.nan, U[k])
        return U

    def correct(self, f, b, shift=0):
        z = self.base(f, b, shift)
        return np.where(np.isfinite(z).all(-1), z.argmax(-1) == self.quad[:, b], False)

    def summary(self, U, keys, mask, unit_mask=None):
        """nest() of the chosen unit arrays over the pairs of mask (and the units of unit_mask)."""
        m = np.repeat(mask[:, None], 2, 1) if unit_mask is None else (mask[:, None] & unit_mask)
        pid, room = np.repeat(self.pid[:, None], 2, 1), np.repeat(self.room[:, None], 2, 1)
        return {k: nest(U[k][m], pid[m], room[m]) for k in keys}


EDIT_KEYS = ("eff_S", "eff_F", "abs_dS", "abs_dF", "to_src", "side_to_src", "fb_to_src", "side_switch", "fb_kept", "correct_after")


def unpatched(H):
    """Accuracy of the unedited passes on pair x member x video, per fusion setting, and the fully correct sets."""
    out = {}
    for f, fus in enumerate(H.cj["fusion"]):
        if fus not in H.fusions:
            continue
        C = np.stack([H.correct(f, b) for b in (0, 1)], 1)                  # [P, video, member]
        Z = np.stack([H.base(f, b) for b in (0, 1)], 1)
        pick = Z.argmax(-1)
        sd, fr = RIGHT[pick] == RIGHT[H.quad], FRONT[pick] == FRONT[H.quad]
        o = {"inputs": int(C.size), "correct": int(C.sum()), "accuracy": float(C.mean()),
             "side_accuracy": float(sd.mean()), "front_back_accuracy": float(fr.mean()), "by": {}}
        for b, vid in enumerate(VIDEOS):
            for t in PTYPES:
                m = H.ptype == t
                room2 = np.repeat(H.room[m][:, None], 2, 1)
                pid2 = np.repeat(H.pid[m][:, None], 2, 1)
                o["by"][f"{vid}/{t}"] = {"inputs": int(C[m, b].size), "correct": int(C[m, b].sum()),
                                         "quadrant": nest(C[m, b].astype(float), pid2, room2), "side": nest(sd[m, b].astype(float), pid2, room2),
                                         "front_back": nest(fr[m, b].astype(float), pid2, room2)}
        full = C.all((1, 2))
        o["four_condition_sets"] = {"sets": int(len(full)), "fully_correct": int(full.sum()),
                                    "by_room": {r: {"sets": int((H.room == r).sum()), "fully_correct": int(full[H.room == r].sum())} for r in sorted(set(H.room))},
                                    "by_pair_type": {t: {"sets": int((H.ptype == t).sum()), "fully_correct": int(full[H.ptype == t].sum())} for t in PTYPES},
                                    "correct_per_set": {str(k): int((C.sum((1, 2)) == k).sum()) for k in range(5)}}
        o["pair_both_members_correct"] = {vid: {t: int(C[H.ptype == t, b].all(1).sum()) for t in PTYPES} for b, vid in enumerate(VIDEOS)}
        out[fus] = o
    return out


def patch(H, f, b):
    """The edits of one fusion setting and video: per condition and pair type the room means; the jointly correct
    subset (both members answered correctly without an edit)."""
    both = H.correct(f, b).all(1)
    fams_q = sorted({c["family"] for c in H.cond if c.get("site") == "question" and c["family"] != "identity"} - {"rand0", "rand1", "rand2"})
    if any(c.get("family") == "rand0" and c.get("site") == "question" for c in H.cond):
        fams_q.append("rand")
    names = [f"q/{fam}/{loc}" for fam in fams_q for loc in H.cj["locations"]] + ["q/identity/target", "o/identity"] + \
            [f"o/{fam}" for fam in ("das", "rand", "pca", "whole")]
    out = {"jointly_correct_pairs": {t: int((both & (H.ptype == t)).sum()) for t in PTYPES}, "conditions": {}}
    for nm in names:
        U = H.units(f, b, nm)
        out["conditions"][nm] = {t: {"all": H.summary(U, EDIT_KEYS, H.ptype == t), "jointly_correct": H.summary(U, EDIT_KEYS, (H.ptype == t) & both)} for t in PTYPES}
    return out


def shifts(H, f, b):
    """Label shifts: unedited answers (does the pick stay with the direction text and its line, or with the letter),
    and the option-line edit from the printed letters into a relabelled recipient."""
    line = np.array([[p["option_texts"].index(q) for q in QUADS] for p in H.pairs])      # [P, quadrant] -> line
    text = np.array([[QUADS.index(t) for t in p["option_texts"]] for p in H.pairs])      # [P, line] -> quadrant
    P = len(H.pairs)
    ar = np.arange(P)[:, None]
    z0 = H.base(f, b)
    p0 = z0.argmax(-1)                                                      # [P, member]
    out = {"note": "under a shift the direction text stays on its line, so line and text cannot be told apart here; the letter can", "unedited": {}, "edit": {}}
    pid, room = np.repeat(H.pid[:, None], 2, 1), np.repeat(H.room[:, None], 2, 1)
    for s in (0, 1, 2, 3):
        zs = H.base(f, b, s)
        ps = zs.argmax(-1)
        by_letter = text[ar, (line[ar, p0] - s) % 4]                        # the quadrant that now shows the letter picked at shift 0
        o = {"accuracy": nest((ps == H.quad[:, b]).astype(float), pid, room), "same_quadrant_as_printed": nest((ps == p0).astype(float), pid, room),
             "same_letter_as_printed": nest((ps == by_letter).astype(float), pid, room), "n": int(ps.size),
             "counts": {"same quadrant (text and line)": int((ps == p0).sum()), "same letter": int(((ps == by_letter) & (ps != p0)).sum()),
                        "other": int(((ps != by_letter) & (ps != p0)).sum())}}
        out["unedited"][str(s)] = o
        qs = H.quad[:, b][:, ::-1]                                          # the source's correct quadrant
        src_letter_q = text[ar, (line[ar, qs] - s) % 4]                     # the quadrant that shows the source's printed letter
        for fam in ("das", "rand", "pca", "whole"):
            nm = ("" if not s else f"s{s}/") + f"o/{fam}"
            U = H.units(f, b, nm, s)
            fams = [fam] if fam != "rand" else ["rand0", "rand1", "rand2"]
            z1 = np.stack([H.Z[:, f, b, :, H.ci[nm.replace("rand", x) if fam == "rand" else nm]] for x in fams])   # [n, P, member, 4]
            # the side score with the logits regrouped by the letter each quadrant showed at shift 0
            idx = text[ar[:, :, None], (line[:, None, :] - s) % 4]          # [P, 1, quadrant] -> quadrant showing that letter now
            idx = np.broadcast_to(idx, zs.shape)
            re = lambda z: np.take_along_axis(z, idx, -1)
            eff_letter = np.mean([SGN(RIGHT[qs]) * (side(re(z)) - side(re(zs))) for z in z1], 0)
            p1 = z1.argmax(-1)
            U["eff_S_letter"] = eff_letter
            U["to_src_letter"] = np.mean([(p == src_letter_q) for p in p1], 0).astype(float)
            out["edit"][nm] = {t: H.summary(U, ("eff_S", "eff_S_letter", "to_src", "to_src_letter", "eff_F", "abs_dS"), H.ptype == t) for t in PTYPES}
    return out


def fit_readout(run):
    """The discovery-fitted scalar readouts within the frozen question subspace (None without a question subspace).
    absolute: Fisher discriminant of right against left over the published direction rows of the discovery rooms.
    paired:   the same with the differences within mirror pairs (the row whose correct side is right minus the row of
              the same question on the other video), which removes what is constant within a question; only
              differences of this score are meaningful.
    A readout counts as valid when its leave-one-room-out accuracy on discovery is above one half by more than two
    standard errors over rooms; this uses discovery only."""
    from mvp.mechanistic_interpretability.shared import question_states as RQ
    fq = frozen(run, "question")
    if fq is None:
        return None
    k = fq["k"]
    Q = fq["Q"][0][:, :k].astype(np.float64)
    D = RQ.load(run)
    X = np.load(f"{RQ.BASE}/states/{run}/res_target_last.npy", mmap_mode="r")[LQ]
    P = np.asarray(X, np.float64) @ Q
    y, room = D["lab"]["LR"] == 1, D["room"]
    reg = lambda S: S + RIDGE * np.trace(S) / k * np.eye(k)

    def fit_abs(rows):
        mu1, mu0 = P[rows][y[rows]].mean(0), P[rows][~y[rows]].mean(0)
        R = np.concatenate([P[rows][y[rows]] - mu1, P[rows][~y[rows]] - mu0])
        Sw = reg(R.T @ R / len(R))
        w = np.linalg.solve(Sw, mu1 - mu0)
        return w, float(w @ (mu1 + mu0) / 2), float(np.sqrt(w @ Sw @ w))

    def mirror(mask):
        """Rows (right version, left version) of the questions with both videos."""
        by = {}
        for i in np.nonzero(mask)[0]:
            by.setdefault(int(D["qid"][i]), {})[D["cond"][i]] = i
        a = np.array([(v["original"], v["mirrored"]) for v in by.values() if len(v) == 2])
        assert (y[a[:, 0]] != y[a[:, 1]]).all()
        return np.where(y[a[:, 0]], a[:, 0], a[:, 1]), np.where(y[a[:, 0]], a[:, 1], a[:, 0])

    def fit_pair(r, l):
        d = P[r] - P[l]
        S = reg(np.atleast_2d(np.cov(d.T)))
        w = np.linalg.solve(S, d.mean(0))
        return w, float(np.sqrt(w @ S @ w))

    def above(v, rooms):
        """Room mean of a 0/1 array and whether it is above one half by more than two standard errors over rooms."""
        n = nest(np.asarray(v, float), np.arange(len(v)), rooms)
        rv = np.array(list(n["rooms"].values()))
        se = float(rv.std(ddof=1) / np.sqrt(len(rv)))
        return {"pooled": float(np.mean(v)), "room_mean": n["mean"], "rooms": n["n_rooms"], "se": se, "above_chance": bool(n["mean"] - 0.5 > 2 * se)}

    tr = np.nonzero(D["train"])[0]
    cf = np.nonzero(D["conf"] & D["direction"])[0]
    w, thr, sd = fit_abs(tr)
    r_t, l_t = mirror(D["train"])
    r_c, l_c = mirror(D["conf"] & D["direction"])
    wp, sdp = fit_pair(r_t, l_t)
    lro_a, lro_p = np.zeros(len(tr), bool), np.zeros(len(r_t), bool)
    for rm in sorted(set(room[tr])):
        m = room[tr] != rm
        w_, t_, _ = fit_abs(tr[m])
        lro_a[~m] = ((P[tr[~m]] @ w_ - t_) > 0) == y[tr[~m]]
        mp = room[r_t] != rm
        wp_, _ = fit_pair(r_t[mp], l_t[mp])
        lro_p[~mp] = (P[r_t[~mp]] - P[l_t[~mp]]) @ wp_ > 0
    pick = D["pick"]["LR"] == 1
    info = {"k": k, "layer": LQ, "ridge": RIDGE, "position": "last target token", "fit_rows": int(len(tr)), "fit_mirror_pairs": int(len(r_t)), "fit_rooms": int(len(set(room[tr]))),
            "absolute": {"fit": "Fisher discriminant of right against left within Q on the published direction rows of the discovery rooms (both videos); threshold at the midpoint of the class means; unit: within-class standard deviation",
                         "discovery_in_sample": float((((P[tr] @ w - thr) > 0) == y[tr]).mean()), "discovery_leave_one_room_out": above(lro_a, room[tr]),
                         "published_confirmation": {"rows": int(len(cf)), "against_correct_side": above(((P[cf] @ w - thr) > 0) == y[cf], room[cf]),
                                                    "against_model_choice": above(((P[cf] @ w - thr) > 0) == pick[cf], room[cf])}},
            "paired": {"fit": "Fisher discriminant of the differences within mirror pairs (right version minus left version) of the same rows; unit: standard deviation of the discovery differences; only differences of the score are meaningful",
                       "discovery_in_sample": float(((P[r_t] - P[l_t]) @ wp > 0).mean()), "discovery_leave_one_room_out": above(lro_p, room[r_t]),
                       "published_confirmation": {"mirror_pairs": int(len(r_c)), "right_version_higher": above((P[r_c] - P[l_c]) @ wp > 0, room[r_c])}}}
    for nm in ("absolute", "paired"):
        info[nm]["valid"] = info[nm]["discovery_leave_one_room_out"]["above_chance"]
    by_id = {(int(r["id"]), r["condition"]): r["row"] for r in D["recs"]}
    return {"Q": Q, "scores": {"absolute": lambda Pr: (Pr @ w - thr) / sd, "paired": lambda Pr: Pr @ wp / sdp}, "info": info, "X": X, "by_id": by_id}


def readout(H, RO):
    """The readouts on the heading pairs: accuracy against the correct side and against the model's unedited choice
    (absolute readout), the change between the members of a pair (both readouts), and the cases where the correct side
    and the model's choice differ."""
    tl = np.array([p["spans"]["target"][1] - 1 for p in H.pairs])
    St = np.load(f"{H.dir}/states_q.npy", mmap_mode="r")
    out = {"fit": RO["info"], "by": {}}
    # the same state as stored for the published questions (members that are published, original video, fusion on)
    dif = []
    for pn, p in enumerate(H.pairs):
        for m, mb in enumerate(p["members"]):
            row = RO["by_id"].get((mb["published_id"], "original")) if mb["published_id"] is not None else None
            if row is not None and H.done[pn, 0]:
                a, b_ = np.asarray(St[pn, 0, 0, m, tl[pn]], np.float64), np.asarray(RO["X"][row], np.float64)
                dif.append(float(np.linalg.norm(a - b_) / np.linalg.norm(b_)))
    out["state_against_stored"] = {"n": len(dif), "max_relative_difference": max(dif) if dif else None, "median": float(np.median(dif)) if dif else None,
                                   "note": "last target token after layer 9, heading run against results/explainability/revsi/states (published members only)"}
    pid, room = np.repeat(H.pid[:, None], 2, 1), np.repeat(H.room[:, None], 2, 1)
    for f, fus in enumerate(H.cj["fusion"]):
        if fus not in H.fusions:
            continue
        for b, vid in enumerate(VIDEOS):
            h = np.stack([[np.asarray(St[pn, f, b, m, tl[pn]], np.float64) for m in (0, 1)] for pn in range(len(H.pairs))])   # [P, member, d]
            SC = {nm: fn(h @ RO["Q"]) for nm, fn in RO["scores"].items()}   # [P, member]
            sc = SC["absolute"]
            true_r = RIGHT[H.quad[:, b]]
            pick_r = RIGHT[H.base(f, b).argmax(-1)]
            o = {"scores": sc.tolist(), "scores_paired": SC["paired"].tolist(), "types": {}}
            for t in PTYPES:
                m = H.ptype == t
                e = {"against_correct_side": nest(((sc > 0) == true_r)[m].astype(float), pid[m], room[m]),
                     "against_model_choice": nest(((sc > 0) == pick_r)[m].astype(float), pid[m], room[m]),
                     "model_side_accuracy": nest((pick_r == true_r)[m].astype(float), pid[m], room[m]), "pairs": int(m.sum())}
                for nm, s_ in SC.items():
                    e[f"abs_change_between_members/{nm}"] = nest(np.abs(s_[m, 0] - s_[m, 1]), H.pid[m], H.room[m])
                    if t == "side-only":                                    # right member minus left member: expected positive
                        d = np.where(true_r[m, 0], s_[m, 0] - s_[m, 1], s_[m, 1] - s_[m, 0])
                        e[f"change_right_minus_left/{nm}"] = nest(d, H.pid[m], H.room[m])
                        e[f"pairs_in_expected_direction/{nm}"] = int((d > 0).sum())
                dis = m[:, None] & (pick_r != true_r)
                e["choice_differs_from_correct"] = {"units": int(dis.sum()), "readout_with_correct_side": int((dis & ((sc > 0) == true_r)).sum()),
                                                    "readout_with_model_choice": int((dis & ((sc > 0) == pick_r)).sum())}
                o["types"][t] = e
            o["disagreements"] = [{"pair_id": H.pairs[pn]["pair_id"], "room": H.pairs[pn]["room"], "pair_type": H.pairs[pn]["pair_type"], "member": m,
                                   "question": H.pairs[pn]["members"][m]["question"], "correct_side": "right" if true_r[pn, m] else "left",
                                   "model_side": "right" if pick_r[pn, m] else "left", "readout": float(sc[pn, m]),
                                   "readout_side": "right" if sc[pn, m] > 0 else "left"}
                                  for pn in range(len(H.pairs)) for m in (0, 1) if pick_r[pn, m] != true_r[pn, m]]
            out["by"][f"{fus}/{vid}"] = o
    return out


def screen_sides(I, masks):
    """Screen side of the target of every pair on the original video (None without masks)."""
    out = []
    for p in I["pairs"]:
        ob = masks["scenes"].get(p["scene"], {}).get("objects", {}).get(p["target"])
        xs = [x for x in (ob["cx"] if ob else []) if x is not None]
        if len(xs) < MIN_FRAMES:
            out.append({"side": "absent", "frames": len(xs), "median": None, "crossing": False})
            continue
        med = float(np.median(xs))
        out.append({"side": "left" if med < LEFT_X else "right" if med > RIGHT_X else "middle", "frames": len(xs), "median": med,
                    "crossing": bool(min(xs) < LEFT_X and max(xs) > RIGHT_X)})
    return {p["pair_id"]: o for p, o in zip(I["pairs"], out)}


def screen(H, SC, RO_scores):
    """Screen side of the target against the correct side: the model's unedited side and the layer-9 readout where the
    two agree and where they differ. The reflected video flips both the screen side and the correct side."""
    flip = {"left": "right", "right": "left"}
    out = {"rule": f"median horizontal centre of the target's mask over the frames with a mask (at least {MIN_FRAMES}): below {LEFT_X} left, above {RIGHT_X} right, else middle; "
                   "crossing: centres on both sides of the band in different frames. Masks: SAM 3 by category name, not verified by hand",
           "targets": {}, "by": {}}
    sc = [SC[p["pair_id"]] for p in H.pairs]
    cl = {}
    for p, s in zip(H.pairs, sc):
        cl.setdefault(s["side"], set()).add((p["scene"], p["target"]))
    out["targets"] = {"pairs": {k: int(sum(s["side"] == k for s in sc)) for k in ("left", "right", "middle", "absent")},
                      "scene_targets": {k: len(v) for k, v in cl.items()}, "crossing_pairs": int(sum(s["crossing"] for s in sc)),
                      "scene_targets_total": len({(p["scene"], p["target"]) for p in H.pairs})}
    for f, fus in enumerate(H.cj["fusion"]):
        if fus not in H.fusions:
            continue
        for b, vid in enumerate(VIDEOS):
            pick_r, true_r = RIGHT[H.base(f, b).argmax(-1)], RIGHT[H.quad[:, b]]
            rs = RO_scores.get(f"{fus}/{vid}") if RO_scores else None
            o = {}
            for rel in ("agree", "differ", "middle", "absent"):
                rows = []
                for pn, s in enumerate(sc):
                    sd = s["side"] if b == 0 or s["side"] not in flip else flip[s["side"]]
                    for m in (0, 1):
                        r = "middle" if sd == "middle" else "absent" if sd == "absent" else "agree" if (sd == "right") == true_r[pn, m] else "differ"
                        if r == rel:
                            rows.append((pn, m, sd))
                e = {"units": len(rows), "pairs": len({pn for pn, _, _ in rows}), "rooms": len({H.room[pn] for pn, _, _ in rows}),
                     "scene_targets": len({(H.pairs[pn]["scene"], H.pairs[pn]["target"]) for pn, _, _ in rows})}
                if rows:
                    pn_, m_ = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
                    key = np.array([f"{H.pairs[pn]['scene']}/{H.pairs[pn]['target']}" for pn in pn_])
                    e["model_side_correct"] = nest((pick_r[pn_, m_] == true_r[pn_, m_]).astype(float), key, H.room[pn_])
                    if rel in ("agree", "differ"):
                        scr = np.array([r[2] == "right" for r in rows])
                        e["model_side_is_screen_side"] = nest((pick_r[pn_, m_] == scr).astype(float), key, H.room[pn_])
                    if rs is not None:
                        r_ = np.asarray(rs)[pn_, m_] > 0
                        e["readout_side_correct"] = nest((r_ == true_r[pn_, m_]).astype(float), key, H.room[pn_])
                        if rel in ("agree", "differ"):
                            e["readout_side_is_screen_side"] = nest((r_ == scr).astype(float), key, H.room[pn_])
                o[rel] = e
            out["by"][f"{fus}/{vid}"] = o
    return out


def calibration(run, base):
    """The question edit by location on the mirror pairs: side effect toward the source (the same question on the
    other video, whose correct side is the opposite one) and the share of picks that become the source's answer."""
    d = f"{base}/calib/{run}"
    if not os.path.exists(f"{d}/meta.json"):
        return None
    cj, R = json.load(open(f"{d}/conditions.json")), json.load(open(f"{d}/recipients.json"))
    Z, done = np.load(f"{d}/logits.npy"), np.load(f"{d}/done.npy")
    assert len(R) == len(Z) and all(R[i]["pair"] == R[i ^ 1]["pair"] and R[i]["id"] == R[i ^ 1]["id"] for i in range(len(R)))
    ok = np.repeat(done, 2)
    q = np.array([QUADS.index(r["quadrant"]) for r in R])
    qs = q.reshape(-1, 2)[:, ::-1].reshape(-1)                              # the source: the other video
    assert (RIGHT[q] != RIGHT[qs]).all() and (FRONT[q] == FRONT[qs]).all()
    part, room, pair = np.array([r["partition"] for r in R]), np.array([r["room"] for r in R]), np.array([r["pair"] for r in R])
    z0 = Z[:, cj["names"].index("base")]
    out = {"layer": cj["layer"], "frozen": cj["frozen"], "recipients": int(ok.sum()), "partitions": {}, "meta": json.load(open(f"{d}/meta.json"))}
    for pt in ("confirmation", "discovery"):
        m = ok & (part == pt)
        o = {"recipients": int(m.sum()), "mirror_pairs": int(len(set(pair[m]))), "rooms": int(len(set(room[m]))),
             "unedited_accuracy": nest((z0.argmax(-1) == q)[m].astype(float), pair[m], room[m]), "conditions": {}}
        for c in cj["conditions"]:
            if "family" not in c or c["family"] in ("rand1", "rand2"):
                continue
            fams = ["rand0", "rand1", "rand2"] if c["family"] == "rand0" else [c["family"]]
            zs = [Z[:, cj["names"].index(c["name"].replace("rand0", x))] for x in fams]
            eff = np.mean([SGN(RIGHT[qs]) * (side(z) - side(z0)) for z in zs], 0)
            dF = np.mean([np.abs(fb(z) - fb(z0)) for z in zs], 0)
            to = np.mean([(z.argmax(-1) == qs) for z in zs], 0).astype(float)
            nm = c["name"].replace("rand0", "rand")
            o["conditions"][nm] = {"eff_S": nest(eff[m], pair[m], room[m]), "to_src": nest(to[m], pair[m], room[m]), "abs_dF": nest(dF[m], pair[m], room[m])}
        out["partitions"][pt] = o
    return out


def calib_checks(run, base):
    """Numerical checks of the calibration stage over its recipients: per check the median, the 99th percentile, the
    largest value and the number beyond the runner's tolerance; for the comparisons with the stored passes of the
    earlier studies (the same recipients and edits, another job) also the mean signed difference and the number of
    recipients whose top answer differs."""
    d = f"{base}/calib/{run}"
    if not os.path.exists(f"{d}/meta.json"):
        return None
    cj, meta, R = json.load(open(f"{d}/conditions.json")), json.load(open(f"{d}/meta.json")), json.load(open(f"{d}/recipients.json"))
    C, Z = np.load(f"{d}/checks.npy"), np.load(f"{d}/logits.npy")
    tol = meta["tolerance"]
    out = {"tolerance": tol, "gpu": meta.get("gpu"), "batch": meta.get("batch"), "checks": {}}
    for k, nm in enumerate(cj["checks"]):
        v = C[:, k][np.isfinite(C[:, k])]
        if len(v):
            out["checks"][nm] = {"n": int(len(v)), "median": float(np.median(v)), "q99": float(np.quantile(v, 0.99)), "max": float(v.max()), "over": int((v > tol).sum())}
    fq = cj.get("frozen")
    ref = [(f"{UP}/question/{run}", "base", "base", "base_vs_stored"), (f"{UP}/question/{run}", f"das/k{fq['k']}/mirror", "q/das/joint", "das_joint_vs_stored"),
           (f"{UP}/question/{run}", "whole/mirror", "q/whole/joint", "whole_joint_vs_stored")] if fq else \
          [(f"results/explainability/revsi/interchange/{run}", "base", "base", "base_vs_stored"), (f"results/explainability/revsi/interchange/{run}", f"joint/question/L{LQ}", "q/whole/joint", "whole_joint_vs_stored")]
    for d_, theirs, mine, nm in ref:
        sj = json.load(open(f"{ROOT}/{d_}/conditions.json"))
        if theirs not in sj["names"] or nm not in out["checks"]:
            continue
        Zr, at = np.load(f"{ROOT}/{d_}/logits.npy"), {r: i for i, r in enumerate(sj["recipients"])}
        rows = [(i, at[r["row"]]) for i, r in enumerate(R) if r["row"] in at and np.isfinite(C[i, cj["checks"].index(nm)])]
        a, b = Z[[i for i, _ in rows], cj["names"].index(mine)], Zr[[j for _, j in rows], sj["names"].index(theirs)]
        assert len(rows) == out["checks"][nm]["n"] and abs(float(np.abs(a - b).max(-1).max()) - out["checks"][nm]["max"]) < 1e-4
        sm = json.load(open(f"{ROOT}/{d_}/meta.json")) if os.path.exists(f"{ROOT}/{d_}/meta.json") else {}
        out["checks"][nm].update(stored=d_, stored_gpu=sm.get("gpu"), stored_batch=sm.get("batch"), mean_signed=float((a - b).mean()),
                                 top_answer_differs=int((a.argmax(-1) != b.argmax(-1)).sum()))
    out["flagged"] = [nm for nm, v in out["checks"].items() if v["over"]]
    return out


def wording(run):
    """Front/back preference F on the published confirmation questions, wording exceptions against agreements, from
    the stored unedited logits (original video, fusion on)."""
    idx = [r for r in csv.DictReader(open(f"{ROOT}/{INDEX}")) if r["partition"] == "confirmation"]
    recs = {}
    for l in open(f"{ROOT}/results/explainability/revsi/states/{run}/records.jsonl"):
        r = json.loads(l)
        if r["condition"] == "original" and r["kind"] in ("direction", "away"):
            recs[int(r["id"])] = r
    rows = []
    for x in idx:
        r = recs[int(x["published_id"])]
        assert r["quadrant"] == x["correct_quadrant"] and (r["kind"] == "direction") == (x["wording"] == "toward") and r["gt"] == x["correct_letter"], x
        l2d = r["letter_to_direction"]
        z = np.array([r["logits"][next(a for a, d in l2d.items() if d == q)] for q in QUADS])
        front = x["correct_quadrant"].startswith("front")
        assert (x["wording_guess"] == "front") == (x["wording"] == "toward") and (int(x["wording_exception"]) == 1) == (front != (x["wording_guess"] == "front")), x
        rows.append({"id": int(x["published_id"]), "room": x["room_id"], "dataset": x["dataset"], "wording": x["wording"], "exception": int(x["wording_exception"]),
                     "correct": x["correct_quadrant"], "F": float(fb(z)), "S": float(side(z)), "pick": QUADS[int(z.argmax())],
                     "pick_front": bool(FRONT[int(z.argmax())]), "quadrant_correct": QUADS[int(z.argmax())] == x["correct_quadrant"],
                     "front_back_correct": bool(FRONT[int(z.argmax())]) == front, "side_correct": bool(RIGHT[int(z.argmax())]) == x["correct_quadrant"].endswith("right"),
                     "F_toward_truth": float(fb(z)) * (1 if front else -1)})
    out = {"source": f"results/explainability/revsi/states/{run}/records.jsonl (unedited four-letter logits, original video, fusion on) joined to {INDEX}",
           "questions": len(rows), "groups": {}, "rows": rows}
    for w in ("toward", "away"):
        for e in (0, 1):
            g = [r for r in rows if r["wording"] == w and r["exception"] == e]
            ids, rooms = [r["id"] for r in g], [r["room"] for r in g]
            col = lambda k: np.array([float(r[k]) for r in g])
            out["groups"][f"{w}/{'exception' if e else 'agreement'}"] = {
                "n": len(g), "rooms": len(set(rooms)), "truth": ("back" if e else "front") if w == "toward" else ("front" if e else "back"),
                "F": nest(col("F"), ids, rooms), "pick_front": nest(col("pick_front"), ids, rooms), "quadrant_correct": nest(col("quadrant_correct"), ids, rooms),
                "front_back_correct": nest(col("front_back_correct"), ids, rooms), "side_correct": nest(col("side_correct"), ids, rooms),
                "F_pooled": float(col("F").mean()) if g else None, "pick_front_count": int(col("pick_front").sum()) if g else 0,
                "front_back_correct_count": int(col("front_back_correct").sum()) if g else 0, "quadrant_correct_count": int(col("quadrant_correct").sum()) if g else 0}
        # within rooms that hold both: F on the questions whose truth is front minus F on those whose truth is back
        d = {}
        for r in rows:
            if r["wording"] == w:
                d.setdefault(r["room"], {}).setdefault(r["correct"].startswith("front"), []).append(r["F"])
        both = {k: float(np.mean(v[True]) - np.mean(v[False])) for k, v in sorted(d.items()) if True in v and False in v}
        out["groups"][f"{w}/F_truth_front_minus_truth_back_within_room"] = {"rooms": len(both), "mean": float(np.mean(list(both.values()))) if both else None,
                                                                             "rooms_positive": int(sum(v > 0 for v in both.values())), "by_room": both}
    p = f"{ROOT}/results/explainability/revsi/{run}/away_report.json"
    if os.path.exists(p):
        a = json.load(open(p))
        out["toward_away_pairs"] = {"source": f"results/explainability/revsi/{run}/away_report.json (stored; all published toward/away pairs)", "pairs": a["pairs"], "scenes": a["scenes"],
                                    **{c: {k: a[c][k] for k in ("categories", "toward_correct", "away_correct", "away_aligned_correct")} for c in ("on", "off") if c in a}}
    return out


def records(H, path):
    """One row per fusion, video, pair, recipient member and condition."""
    line = [[p["option_texts"].index(q) for q in QUADS] for p in H.pairs]
    n = 0
    with open(path, "w") as fh:
        for pn, p in enumerate(H.pairs):
            for f, fus in enumerate(H.cj["fusion"]):
                if fus not in H.fusions:
                    continue
                for b, vid in enumerate(VIDEOS):
                    for r in (0, 1):
                        for c in H.cond:
                            s = c["shift"]
                            z0, z1 = H.base(f, b, s)[pn, r], H.Z[pn, f, b, r, H.ci[c["name"]]]
                            fam = c.get("family")
                            src = None if fam is None else r if fam == "identity" else 1 - r
                            row = {"run": H.run, "model": MODEL(H.run), "seed": SEED(H.run), "fusion": fus, "video": vid,
                                   "transform": "none" if b == 0 else "every frame reflected left-right", "pair_id": p["pair_id"], "room": p["room"], "dataset": p["dataset"],
                                   "scene": p["scene"], "pair_type": p["pair_type"], "recipient": r, "source": src, "input_sha256": p["ids_sha256"][r],
                                   "anchor": p["anchor"], "target": p["target"], "facing": p["members"][r]["facing"], "source_facing": None if src is None else p["members"][src]["facing"],
                                   "condition": c["name"], "site": c.get("site"), "family": fam, "location": c.get("location"), "label_shift": s,
                                   "layer": None if "site" not in c else H.cj["layers"][c["site"]],
                                   "letters_by_line": ["ABCD"[(j + s) % 4] for j in range(4)], "texts_by_line": p["option_texts"],
                                   "letter_of_quadrant": {q: "ABCD"[(line[pn][k] + s) % 4] for k, q in enumerate(QUADS)},
                                   "correct": QUADS[H.quad[pn, b, r]], "source_correct": None if src is None else QUADS[H.quad[pn, b, src]],
                                   "logits_unedited": [round(float(x), 4) for x in z0], "logits": [round(float(x), 4) for x in z1],
                                   "S_unedited": round(float(side(z0)), 4), "S": round(float(side(z1)), 4), "F_unedited": round(float(fb(z0)), 4), "F": round(float(fb(z1)), 4),
                                   "pick_unedited": QUADS[int(z0.argmax())], "pick": QUADS[int(z1.argmax())], "letter_mass": round(float(H.mass[pn, f, b, r, H.ci[c["name"]]]), 4)}
                            fh.write(json.dumps(row) + "\n")
                            n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------- text
def num(x, f="+.2f"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, f)


def cell(s, f="+.2f", loo=False):
    """Room mean with the rooms above zero, e.g. +1.23 (5/6)."""
    if s is None:
        return "n/a"
    t = f"{format(s['mean'], f)} ({s['rooms_positive']}/{s['n_rooms']})"
    if loo and "leave_one_room_out" in s:
        v = list(s["leave_one_room_out"].values())
        t += f" [{format(min(v), f)}, {format(max(v), f)}]"
    return t


def share(s):
    return "n/a" if s is None else f"{s['mean']:.2f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows] + [""]


def text(R, I):
    L = ["# Observer-heading study on ReVSI-32: report", ""]
    L += ["Generated by `src/mvp/mechanistic_interpretability/heading_pairs_swaps/heading_report.py` from `results/explainability/revsi/heading_v1/{calib,heading}`. A follow-up to the mirror study; nothing is fitted on the confirmation rooms.", ""]
    L += ["## Terms", ""] + table(["term", "meaning"], [
        ["heading pair", "two generated questions on one video with the same anchor and target and two facing objects (members 0, 1); one option list"],
        ["pair type", "side-only: the two correct answers differ in left/right only; front/back-only: in front/back only"],
        ["recipient / source", "the member whose pass is edited / the other member (same video, same fusion setting)"],
        ["$S$, $F$", "$S=\\mathrm{logsumexp}(z_{FR},z_{BR})-\\mathrm{logsumexp}(z_{FL},z_{BL})$ (right positive), $F=\\mathrm{logsumexp}(z_{FR},z_{FL})-\\mathrm{logsumexp}(z_{BR},z_{BL})$ (front positive)"],
        ["side effect", "$\\mathrm{sign}(\\text{source's correct side})\\,(S_\\text{edited}-S_\\text{unedited})$, logits; positive: toward the source's side"],
        ["room mean", "directions within pair, pairs within room, rooms equally. Shown as mean (rooms above zero / rooms) and, where given, [smallest, largest leave-one-room-out mean]"],
        ["edit families", "das: the frozen left/right subspace; rand: mean of three random subspaces of the same rank; pca: top principal components of the same rank; whole: the state is replaced"],
        ["locations", "target, facing (object names), post (after the target name), shared (before the facing name), between, joint (all question tokens)"],
        ["readout", "discovery-fitted Fisher discriminant within the frozen question subspace at the last target token, layer 9; unit: within-class standard deviation on discovery"]])
    pop = {}
    for p in I["pairs"]:
        pop.setdefault(p["room"], {t: 0 for t in PTYPES})[p["pair_type"]] += 1
    L += ["## Population", "", f"{len(I['pairs'])} heading pairs in {len(pop)} rooms (the confirmation rooms of the mirror study with eligible pairs). "
          "The rooms are the independent units; two seeds, the reflected video, fusion settings and label shifts do not add rooms.", ""]
    L += table(["room", *PTYPES], [[r, *(v[t] for t in PTYPES)] for r, v in sorted(pop.items())] + [["total", *(sum(v[t] for v in pop.values()) for t in PTYPES)]])
    for run in RUNS:
        if run not in R["runs"]:
            continue
        X = R["runs"][run]
        L += [f"## {MODEL(run)}, seed {SEED(run)} (`{run}`)", ""]
        if X.get("frozen"):
            fz = X["frozen"]
            L += ["Frozen sites: " + "; ".join(f"{s}: layer {v['layer']}, rank {v['k']}" for s, v in fz.items() if v) +
                  ("" if fz.get("question") else "; no question subspace was fitted for this model (whole-state edits only at the question)") + ".", ""]
        if X.get("checks"):
            L += ["Checks (largest absolute logit difference; *_states_*: largest relative difference of the states): " + ", ".join(f"{k} {v['max']:.3f}" for k, v in X["checks"].items() if v) + ".", ""]
        c = X.get("calibration")
        if c:
            L += ["### Calibration on the mirror pairs (question edit after layer 9, by location)", "",
                  "Source: the same question on the other video (original against mirrored), so the source's correct side is the opposite one. "
                  "The subspace was fitted on the discovery rooms with the joint location; the discovery column is in-sample.", ""]
            for pt in ("confirmation", "discovery"):
                o = c["partitions"][pt]
                if not o["recipients"]:
                    continue
                fams = sorted({k.split("/")[1] for k in o["conditions"]} - {"identity"}, key=["das", "rand", "pca", "whole"].index)
                locs = [l for l in ("joint", "shared", "anchor", "facing", "between", "target", "post", "rest") if f"q/{fams[0]}/{l}" in o["conditions"]]
                L += [f"{pt}: {o['mirror_pairs']} mirror pairs in {o['rooms']} rooms, unedited accuracy {share(o['unedited_accuracy'])}. Side effect (logits), then share of picks that become the source's answer.", ""]
                L += table(["location", *(f"{f} effect" for f in fams), *(f"{f} to source" for f in fams)],
                           [[l, *(cell(o["conditions"][f"q/{f}/{l}"]["eff_S"]) for f in fams), *(share(o["conditions"][f"q/{f}/{l}"]["to_src"]) for f in fams)] for l in locs])
        k = X.get("calib_checks")
        if k:
            L += [f"Numerical checks of the calibration (largest absolute logit difference per recipient; tolerance {k['tolerance']}; this run: {k['gpu']}, batch {k['batch']}). "
                  "`*_vs_stored`: against the stored passes of the earlier job on the same recipients and edits.", ""]
            L += table(["check", "recipients", "median", "99th percentile", "largest", "beyond tolerance", "mean signed difference", "top answer differs"],
                       [[f"`{nm}`", v["n"], f"{v['median']:.3f}", f"{v['q99']:.3f}", f"{v['max']:.3f}", v["over"], f"{v['mean_signed']:+.3f}" if "mean_signed" in v else "",
                         v.get("top_answer_differs", "")] for nm, v in k["checks"].items()])
        u = X.get("unpatched")
        if u:
            L += ["### Unedited answers on the 184 inputs (pair x member x video)", ""]
            rows = []
            for fus, o in u.items():
                for k, e in o["by"].items():
                    rows.append([fus, *k.split("/", 1), f"{e['correct']}/{e['inputs']}", share(e["quadrant"]), share(e["side"]), share(e["front_back"])])
            L += table(["fusion", "video", "pair type", "correct", "quadrant (room mean)", "side", "front/back"], rows)
            for fus, o in u.items():
                fs = o["four_condition_sets"]
                L += [f"Fusion {fus}: {o['correct']}/{o['inputs']} correct; fully correct four-condition sets (both members x both videos): {fs['fully_correct']}/{fs['sets']} "
                      "(" + ", ".join(f"{t} {v['fully_correct']}/{v['sets']}" for t, v in fs["by_pair_type"].items()) + "); by room: " +
                      ", ".join(f"{r} {v['fully_correct']}/{v['sets']}" for r, v in fs["by_room"].items()) + ".", ""]
        w = X.get("wording")
        if w:
            L += ["### Wording prior on the published confirmation questions", "",
                  f"{w['questions']} published questions, unedited stored logits (original video, fusion on). Wording guess: toward wording, front; away wording, back. "
                  "An exception is a question whose correct answer is on the other side of the guess.", ""]
            L += table(["wording", "group", "truth", "n", "rooms", "$F$ (room mean)", "$F$ pooled", "picks front", "front/back correct", "quadrant correct"],
                       [[*k.split("/"), g["truth"], g["n"], g["rooms"], num(g["F"]["mean"]) if g["F"] else "n/a", num(g["F_pooled"]), f"{g['pick_front_count']}/{g['n']}",
                         f"{g['front_back_correct_count']}/{g['n']}", f"{g['quadrant_correct_count']}/{g['n']}"] for k, g in w["groups"].items() if "n" in g])
            for wd in ("toward", "away"):
                g = w["groups"][f"{wd}/F_truth_front_minus_truth_back_within_room"]
                L += [f"{wd}: $F$ on truth-front minus truth-back questions within the {g['rooms']} rooms that hold both: {num(g['mean'])} ({g['rooms_positive']}/{g['rooms']} rooms above zero)."]
            L += [""]
            if "toward_away_pairs" in w:
                t = w["toward_away_pairs"]
                L += [f"Matched toward/away pairs (stored behavioural diagnostic, {t['pairs']} pairs): " +
                      "; ".join(f"fusion {c}: toward correct {t[c]['toward_correct']}, away correct {t[c]['away_correct']}, categories {t[c]['categories']}" for c in ("on", "off") if c in t) + ".", ""]
        ro = X.get("readout")
        if ro:
            fi = ro["fit"]
            ab, pa = fi["absolute"], fi["paired"]
            fmt = lambda v: f"{v['room_mean']:.2f} (room mean over {v['rooms']} rooms, standard error {v['se']:.2f}; pooled {v['pooled']:.2f})"
            L += ["### Layer-9 readout at the last target token", "",
                  f"Two scalar readouts within the frozen question subspace (rank {fi['k']}), fitted on {fi['fit_rows']} published direction rows ({fi['fit_mirror_pairs']} mirror pairs) of {fi['fit_rooms']} discovery rooms. "
                  "A readout counts as valid when its leave-one-room-out accuracy on discovery is above one half by more than two standard errors over rooms.", "",
                  f"- absolute (right against left): discovery in-sample {ab['discovery_in_sample']:.2f}, leave-one-room-out {fmt(ab['discovery_leave_one_room_out'])}; "
                  f"published confirmation rows ({ab['published_confirmation']['rows']}): {fmt(ab['published_confirmation']['against_correct_side'])} against the correct side, "
                  f"{fmt(ab['published_confirmation']['against_model_choice'])} against the model's choice. **{'Valid' if ab['valid'] else 'Not valid: at chance on discovery'}.**",
                  f"- paired (right version minus left version of a mirror pair): share of pairs with the right version higher: discovery in-sample {pa['discovery_in_sample']:.2f}, "
                  f"leave-one-room-out {fmt(pa['discovery_leave_one_room_out'])}; published confirmation mirror pairs ({pa['published_confirmation']['mirror_pairs']}): "
                  f"{fmt(pa['published_confirmation']['right_version_higher'])}. **{'Valid' if pa['valid'] else 'Not valid: at chance on discovery'}.**", "",
                  f"State check against the stored states: {ro['state_against_stored']['n']} published members, largest relative difference {num(ro['state_against_stored']['max_relative_difference'], '.3f')}.", ""]
            if not (ab["valid"] or pa["valid"]):
                L += ["Neither readout separates left from right on the discovery rooms, so the rows below cannot be read as the model's layer-9 side: "
                      "the subspace moves the answer when it is exchanged, but the correct side is not linearly readable from it at this position.", ""]
            rows = []
            for k, o in ro["by"].items():
                for t in PTYPES:
                    e = o["types"][t]
                    d = e["choice_differs_from_correct"]
                    ch = lambda nm: cell(e.get(f"change_right_minus_left/{nm}"), loo=True) if t == "side-only" else "n/a"
                    ac = lambda nm: num(e[f"abs_change_between_members/{nm}"]["mean"], ".2f") if e[f"abs_change_between_members/{nm}"] else "n/a"
                    rows.append([*k.split("/"), t, share(e["against_correct_side"]), share(e["against_model_choice"]), share(e["model_side_accuracy"]),
                                 ch("absolute"), ch("paired"), ac("absolute"), ac("paired"), f"{d['readout_with_correct_side']} / {d['readout_with_model_choice']} of {d['units']}"])
            L += table(["fusion", "video", "pair type", "absolute readout = correct side", "= model's side", "model's side correct", "change right - left member (absolute)",
                        "(paired)", "abs. change between members (absolute)", "(paired)", "where model is wrong: readout with truth / with model"], rows)
        for fus in ("on", "off"):
            for vid in VIDEOS:
                pt = X.get("patch", {}).get(f"{fus}/{vid}")
                if not pt:
                    continue
                tag = "primary" if (fus, vid) == ("on", "original") else "secondary: fusion off" if fus == "off" and vid == "original" else "diagnostic: reflected video"
                L += [f"### Heading edits, fusion {fus}, {vid} video ({tag})", "",
                      f"Jointly correct pairs (both members answered correctly unedited): " + ", ".join(f"{t} {n}" for t, n in pt["jointly_correct_pairs"].items()) + ".", ""]
                C = pt["conditions"]
                qn = [k for k in C if k.startswith("q/") and k.endswith("/target")] + [k for k in C if k.startswith("q/das/") and not k.endswith("/target")] + \
                     [k for k in C if k.startswith("q/whole/") and not k.endswith("/target")] + [k for k in C if k.startswith("o/")]
                rows = []
                for k in qn:
                    so, fo_ = C[k]["side-only"], C[k]["front/back-only"]
                    rows.append([k, cell(so["all"]["eff_S"], loo=True), num(so["all"]["eff_S"]["pair_mean"]) if so["all"]["eff_S"] else "n/a", share(so["all"]["to_src"]), share(so["all"]["fb_kept"]),
                                 cell(so["jointly_correct"]["eff_S"]), num(fo_["all"]["abs_dS"]["mean"], ".2f") if fo_["all"]["abs_dS"] else "n/a",
                                 cell(fo_["all"]["eff_F"]), share(fo_["all"]["to_src"])])
                L += table(["condition", "side-only: side effect [leave-one-room-out]", "pair mean", "to source", "front/back kept", "jointly correct",
                            "front/back-only: abs. side shift", "$F$ effect", "to source"], rows)
                pr = C.get("q/das/target") or C.get("q/whole/target")
                key = "q/das/target" if "q/das/target" in C else "q/whole/target"
                s = pr["side-only"]["all"]["eff_S"]
                if s:
                    L += [f"`{key}`, side-only pairs by room: " + ", ".join(f"{r} {v:+.2f} ({s['n_pairs'][r]} pairs)" for r, v in s["rooms"].items()) + ".", ""]
                sh = X.get("shifts", {}).get(f"{fus}/{vid}")
                if sh:
                    L += [f"Label shifts (fusion {fus}, {vid} video). Unedited answers: " +
                          "; ".join(f"shift {s}: accuracy {share(o['accuracy'])}, {o['counts']}" for s, o in sh["unedited"].items()) + ".", "",
                          "Option-line edit from the printed letters into a relabelled recipient, side-only pairs: side effect by direction text (and line), "
                          "then with the logits regrouped by the letter each quadrant showed at shift 0.", ""]
                    rows = []
                    for fam in ("das", "rand", "pca", "whole"):
                        for s in (0, 1, 2, 3):
                            e = sh["edit"][("" if not s else f"s{s}/") + f"o/{fam}"]["side-only"]
                            rows.append([fam, s, cell(e["eff_S"]), cell(e["eff_S_letter"]), share(e["to_src"]), share(e["to_src_letter"])])
                    L += table(["family", "shift", "side effect (text and line)", "side effect (letter)", "to source's quadrant", "to source's letter"], rows)
        sc = X.get("screen")
        if sc:
            t = sc["targets"]
            L += ["### Screen side of the target against the correct side", "", sc["rule"] + ".", "",
                  f"Pairs by the target's screen side: {t['pairs']}; distinct scene-targets {t['scene_targets_total']} ({t['scene_targets']}); pairs with a crossing target: {t['crossing_pairs']}.", ""]
            rows = []
            for k, o in sc["by"].items():
                for rel, e in o.items():
                    rows.append([*k.split("/"), rel, e["units"], e["scene_targets"], e["rooms"], share(e.get("model_side_correct")), share(e.get("model_side_is_screen_side")),
                                 share(e.get("readout_side_correct")), share(e.get("readout_side_is_screen_side"))])
            L += table(["fusion", "video", "screen against correct side", "units", "scene-targets", "rooms", "model's side correct", "model's side = screen side",
                        "readout = correct side", "readout = screen side"], rows)
    L += ["## Flags", ""] + [f"- {x}" for x in R["flags"]] + [""]
    return "\n".join(L)


def main():
    global RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="read the smoke outputs (results under report_smoke)")
    ap.add_argument("--no-records", action="store_true")
    ap.add_argument("--runs", nargs="+", default=list(RUNS), help="checkpoints to report (default: the original four)")
    ap.add_argument("--out-name", default="report", help="output directory under heading_v1 (e.g. report_with_additive)")
    args = ap.parse_args()
    RUNS = tuple(args.runs)
    base = f"{ROOT}/{OUT}" + ("/smoke" if args.smoke else "")
    out = f"{ROOT}/{OUT}/{args.out_name}" + ("_smoke" if args.smoke else "")
    os.makedirs(out, exist_ok=True)
    I = json.load(open(f"{ROOT}/{OUT}/select/items.json"))
    masks = json.load(open(f"{ROOT}/{MASKS}")) if os.path.exists(f"{ROOT}/{MASKS}") else None
    SC = screen_sides(I, masks) if masks else None
    R = {"rule": "see src/mvp/mechanistic_interpretability/heading_pairs_swaps/heading_report.py", "quadrants": QUADS, "runs": {}, "flags": [], "inputs": {"items_sha256": sha_file(f"{ROOT}/{OUT}/select/items.json")}}
    if SC:
        R["screen_sides"] = SC
        json.dump(SC, open(f"{out}/screen_sides.json", "w"), indent=1)
    else:
        R["flags"].append("no object masks (results/explainability/revsi/masks_v1): the screen-position section is missing")
    for run in RUNS:
        X = {"model": MODEL(run), "seed": SEED(run)}
        X["calibration"] = calibration(run, base)
        X["calib_checks"] = calib_checks(run, base)
        for nm in (X["calib_checks"] or {}).get("flagged", []):
            v = X["calib_checks"]["checks"][nm]
            R["flags"].append(f"{run}: calibration check {nm}: {v['over']} of {v['n']} recipients beyond the tolerance of {X['calib_checks']['tolerance']} logits (median {v['median']:.3f}, largest {v['max']:.3f}"
                              + (f", top answer differs in {v['top_answer_differs']}" if "top_answer_differs" in v else "") + "); the output of the run is complete, the job counts the run as failed")
        X["wording"] = wording(run)
        os.makedirs(f"{out}/wording", exist_ok=True)
        json.dump(X["wording"], open(f"{out}/wording/{run}.json", "w"), indent=1)
        X["wording"] = {k: v for k, v in X["wording"].items() if k != "rows"}
        if os.path.exists(f"{base}/heading/{run}/done.npy"):
            H = Heading(run, I, base)
            if not H.fusions:
                R["flags"].append(f"{run}: the heading run is incomplete")
            else:
                X["frozen"], X["checks"], X["pairs"] = H.cj["frozen"], H.meta.get("checks"), len(H.pairs)
                X["gpu"], X["rev"] = H.meta.get("gpu"), H.meta.get("rev")
                X["unpatched"] = unpatched(H)
                X["patch"] = {f"{fus}/{vid}": patch(H, H.cj["fusion"].index(fus), b) for fus in H.fusions for b, vid in enumerate(VIDEOS)}
                X["shifts"] = {f"{fus}/{vid}": shifts(H, H.cj["fusion"].index(fus), b) for fus in H.fusions for b, vid in enumerate(VIDEOS)}
                RO = fit_readout(run)
                if RO:
                    X["readout"] = readout(H, RO)
                if SC:
                    X["screen"] = screen(H, SC, {k: v["scores"] for k, v in X["readout"]["by"].items()} if RO else None)
                if not args.no_records:
                    os.makedirs(f"{out}/records", exist_ok=True)
                    X["records"] = {"path": f"{OUT}/report/records/{run}.jsonl", "rows": records(H, f"{out}/records/{run}.jsonl")}
                if len(H.pairs) != len(I["pairs"]):
                    R["flags"].append(f"{run}: {len(H.pairs)} of {len(I['pairs'])} pairs (smoke run)")
        else:
            R["flags"].append(f"{run}: no heading output")
        R["runs"][run] = X
    R["flags"] += ["object masks come from SAM 3 with the category name as prompt and are not verified by hand",
                   "the side-only pairs lie in six rooms, 16 of 20 in two rooms; no interval is given, only the rooms and the leave-one-room-out means",
                   "front/back-only pairs test the specificity of the side subspace; they do not establish a front/back subspace",
                   "the reflected video, fusion off and the label shifts are diagnostics on the same rooms, not further evidence",
                   "the framing intervention and the VSI component studies (runbook stage 7) were not run"]
    json.dump(R, open(f"{out}/report.json", "w"), indent=1)
    open(f"{out}/report.md", "w").write(text(R, I))
    print(f"report -> {out}/report.md, report.json; runs with heading output: {[r for r, x in R['runs'].items() if 'patch' in x]}")


if __name__ == "__main__":
    main()
