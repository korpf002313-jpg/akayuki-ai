#!/usr/bin/env python3
"""
AKAYUKI synthetic duel sessions for the anticipation net (Prompt 6: "proven on synthetic data").

Makes recorder-v2-shaped sessions with known answers, so the labeller -> training -> metrics chain
can be tested before Prompts 3c and 4 deliver real keypoints and the blood bar:

  per frame  t_ms (30/s with jitter by default), your blood bar (20 segments, with 1-3 frame dips
             where a blade passes over it), death screen, clash, Shift, the opponent's tip / hilt /
             box / chest / poise, your 7 keypoints, all with reading noise and dropouts
  clips      96x96 crops around the opponent (like recorder v2's clips/), only around swings
  truth      the real contact frames, kinds and zones, swing outcomes

Swings follow test 18 (pull-back 100-200 ms away from the target, arc 60-170 ms, test 15) and the
game's wound rules (game_notes.md): head/chest slash -> killed outright (or a graze -> bleed),
arm/leg -> bleed, two limbs -> bled out. Outcomes: contact, clash, miss, or you dash away.

It is a stand-in shaped like the footage, not the game: numbers from it prove the code works, not
that the net will pass 5.5 on real sessions.

    python tools/akayuki_anticip_synth.py --sessions 2 --minutes 1 --out debug/synth_anticip
"""
import argparse
import pathlib

import numpy as np

ZONES = ["none", "head", "torso", "left_arm", "right_arm", "legs"]
ASPECT = 16 / 9
# your fighter, bottom-centre (third person): head, chest, hips, l hand, r hand, hilt, tip
OWN = np.array([[0.50, 0.60], [0.50, 0.69], [0.50, 0.81], [0.455, 0.735], [0.545, 0.735],
                [0.53, 0.70], [0.56, 0.62]])
# direction the opponent pulls back toward, per target zone (body frame, x right, y down)
PULL = {1: (0.0, -1.0), 2: (-1.0, 0.0), 3: (1.0, 0.0), 4: (-0.7, -0.7), 5: (0.7, -0.7)}
SEG = 1 / 20


def own_zone_points(k):
    head, chest, hips, lh, rh = k[0], k[1], k[2], k[3], k[4]
    return {1: head, 2: (chest + hips) / 2, 3: lh, 4: rh, 5: hips + 0.9 * (hips - chest)}


def _palette(rng):
    """one session's look: background light, outfit, blade colour (red glow or white steel)"""
    return dict(bg=rng.uniform(0.15, 0.85, 3), bg2=rng.uniform(0.1, 0.9, 3), body=rng.uniform(0.05, 0.35, 3),
                blade=np.array([1.0, 0.15, 0.1]) if rng.random() < 0.7 else np.array([0.9, 0.9, 1.0]))


def make_session(seed=0, minutes=2.0, fps=30.0, jitter=0.15, crop=96, p_out=(0.55, 0.15, 0.18, 0.12)):
    """-> dict(track, clips, truth). p_out: probabilities of contact, clash, miss, dashed-away."""
    rng = np.random.default_rng(seed)
    pal = _palette(rng)
    T = minutes * 60
    # timestamps
    dts = (1 / fps) * (1 + rng.uniform(-jitter, jitter, int(T * fps * 1.3)))
    t = np.cumsum(np.r_[0, dts])
    t = t[t < T]
    n = len(t)
    t_ms = np.round(t * 1000).astype(float)

    box = np.zeros((n, 3))
    opp_chest = np.zeros((n, 2))
    tip = np.zeros((n, 2))
    hilt = np.zeros((n, 2))
    own = np.repeat(OWN[None], n, 0) + rng.normal(0, 0.002, (n, 7, 2))
    own += np.cumsum(rng.normal(0, 0.0006, (n, 1, 2)), 0).clip(-0.02, 0.02)
    blood = np.ones(n)
    death = np.zeros(n)
    clash = np.zeros(n)
    dash = np.zeros(n)
    poise = np.zeros(n)

    # opponent position and size: slow random walk
    cx, cy, h = 0.5, 0.42, 0.34
    for i in range(n):
        cx = np.clip(cx + rng.normal(0, 0.002), 0.35, 0.65)
        cy = np.clip(cy + rng.normal(0, 0.0015), 0.36, 0.46)
        h = np.clip(h + rng.normal(0, 0.002), 0.26, 0.42)
        box[i] = cx, cy, h
        opp_chest[i] = cx, cy - 0.2 * h

    def idle_tip(i):
        c = opp_chest[i]
        hh = box[i, 2]
        hand = c + np.array([0.15 * hh / ASPECT, 0.12 * hh])
        return hand, hand + np.array([0.05 * hh / ASPECT, -0.38 * hh])

    for i in range(n):
        hilt[i], tip[i] = idle_tip(i)

    truth_contacts, swings = [], []
    i = int(rng.uniform(0.8, 2.0) * fps)
    limbs, last_cut = 0, 0
    while i < n - int(fps):
        lo = int(np.searchsorted(t, t[i] - 0.5))
        if death[lo:i + 1].any():                          # dead, or just respawned
            i += 1
            continue
        if death[last_cut:i].any():
            limbs = 0
        z = int(rng.integers(1, 6))
        out = rng.choice(["contact", "clash", "miss", "dodged"], p=p_out)
        pull_s, arc_s = rng.uniform(0.10, 0.20), rng.uniform(0.06, 0.17)
        s0 = i
        s1 = np.searchsorted(t, t[s0] + pull_s)
        s2 = np.searchsorted(t, t[s1] + arc_s)
        if s2 + 2 >= n:
            break
        target = own_zone_points(own[s2])[z]
        if out == "contact":
            end_frac = 1.0
        elif out == "clash":
            end_frac = rng.uniform(0.75, 0.9)
        else:
            end_frac = rng.uniform(0.35, 0.6)            # stops short (or you were gone)
        hh = box[s1, 2]
        d = np.array(PULL[z], float)
        d /= np.linalg.norm(d)
        back = opp_chest[s1] + np.array([d[0] * 0.42 * hh / ASPECT, d[1] * 0.42 * hh]) \
            + rng.normal(0, 0.03 * hh, 2) * np.array([1 / ASPECT, 1])
        _, start_tip = idle_tip(s0)
        for j in range(s0, s1 + 1):                      # pull-back, eased
            a = (t[j] - t[s0]) / max(t[s1] - t[s0], 1e-6)
            e = a * a * (3 - 2 * a)
            tip[j] = start_tip + e * (back - start_tip)
        end = back + end_frac * (target - back)
        if out == "miss" and rng.random() < 0.5:           # or it sails past you
            end = back + (target - back) * 1.0 + np.array([rng.choice([-1, 1]) * 0.12, 0])
        ctrl = (back + end) / 2 + np.array([-(end - back)[1], (end - back)[0]]) * 0.25
        for j in range(s1, s2 + 1):                      # curved arc
            a = (t[j] - t[s1]) / max(t[s2] - t[s1], 1e-6)
            tip[j] = (1 - a) ** 2 * back + 2 * (1 - a) * a * ctrl + a ** 2 * end
        for j in range(s0, s2 + 1):
            ch = opp_chest[j]
            v = tip[j] - ch
            hilt[j] = ch + 0.45 * v
        # recover to idle over 0.3 s
        s3 = min(n - 1, np.searchsorted(t, t[s2] + 0.3))
        for j in range(s2 + 1, s3 + 1):
            a = (t[j] - t[s2]) / max(t[s3] - t[s2], 1e-6)
            h_i, t_i = idle_tip(j)
            tip[j] = (1 - a) * tip[s2] + a * t_i
            hilt[j] = (1 - a) * hilt[s2] + a * h_i
        poise[s0:] = np.minimum(1, poise[s0] + 0.12)
        rec = dict(s=int(s0), arc=int(s1), e=int(s2), zone=z, outcome=str(out))
        if out == "dodged":
            k = int(rng.integers(s0, s2 + 1))
            dash[k:min(n, k + int(0.15 * fps) + 1)] = 1
        if out == "clash":
            clash[s2:s2 + 2] = 1
            truth_contacts.append(dict(i=int(s2), kind="clash", zone=z))
            rec["contact"] = int(s2)
        if out == "contact":
            rec["contact"] = int(s2)
            # a new cut rewrites the future: stop any drain and any bled-out death already scheduled
            truth_contacts[:] = [c for c in truth_contacts if c["i"] < s2]
            death[s2:] = 0
            blood[s2:] = blood[s2 - 1]
            if z in (1, 2) and rng.random() < 0.6:          # head/chest slash: dead at once
                truth_contacts.append(dict(i=int(s2), kind="killed_outright", zone=z))
                k = int(np.searchsorted(t, t[s2] + 0.05))
                kend = int(np.searchsorted(t, t[s2] + 2.5))
                death[k:kend] = 1
                blood[kend:] = 1.0
            else:                                           # limb cut, graze: bleed
                truth_contacts.append(dict(i=int(s2), kind="bleed_start", zone=z))
                last_cut = int(s2)
                limbs += z in (3, 4, 5)
                rate = SEG / (0.25 if limbs >= 2 else 0.5)  # bar per second
                b = blood[s2] - SEG                         # the cut itself
                j = s2
                while j < n and b > 0:
                    blood[j] = b
                    j += 1
                    if j < n:
                        b -= rate * (t[j] - t[j - 1])
                if j < n:                                   # bled out
                    blood[j:] = 0
                    kend = int(np.searchsorted(t, t[j] + 2.5))
                    death[j:kend] = 1
                    blood[kend:] = 1.0
                    truth_contacts.append(dict(i=int(j), kind="bled_out", zone=None, from_i=int(s2)))
        swings.append(rec)
        i = s2 + int(rng.uniform(0.8, 2.2) * fps)

    # poise decays
    for j in range(1, n):
        poise[j] = max(poise[j], poise[j - 1] - 0.08 * (t[j] - t[j - 1]))

    truth_tip = tip.copy()
    # readings: quantised bar with glitches, noisy positions, dropouts
    blood_r = np.floor(blood / SEG + 1e-6) * SEG
    for _ in range(int(T * 0.2)):
        k = int(rng.integers(0, n - 3))
        blood_r[k:k + int(rng.integers(1, 4))] -= SEG * int(rng.integers(1, 3))
    blood_r[rng.random(n) < 0.01] = np.nan
    tip_r = tip + rng.normal(0, 0.004, tip.shape)
    hilt_r = hilt + rng.normal(0, 0.004, hilt.shape)
    drop = rng.random(n) < 0.03
    tip_r[drop] = np.nan
    hilt_r[drop] = np.nan
    own_r = own + rng.normal(0, 0.003, own.shape)
    own_r[rng.random(n) < 0.03] = np.nan

    track = dict(t_ms=t_ms, blood=blood_r, death=death, clash=clash, dash=dash, opp_tip=tip_r,
                 opp_hilt=hilt_r, opp_box=box.copy(), opp_chest=opp_chest.copy(), opp_poise=poise,
                 own_kpts=own_r)

    # clips around swings, like recorder v2 (30 readings before, 15 after the last contact / 1 s)
    clips = []
    for rec in swings:
        a = max(0, rec["s"] - int(fps))
        b = min(n, (rec.get("contact", rec["e"])) + int(0.5 * fps))
        if clips and a <= clips[-1]["frames"][-1]:
            a = clips[-1]["frames"][-1] + 1
            if b - a < 8:
                continue
        frames = np.arange(a, b)
        crops = np.stack([render_crop(pal, box[j], opp_chest[j], hilt[j], truth_tip[j], crop, rng, t[j])
                          for j in frames])
        clips.append(dict(frames=frames, crops=crops))
    truth = dict(contacts=truth_contacts, swings=swings, tip=truth_tip)
    return dict(track=track, clips=clips, truth=truth, fps=fps)


# --------------------------------------------------------------------------- rendering
def _to_px(p, box, S):
    cx, cy, h = box
    side = 1.4 * h
    return ((p[0] - cx) * ASPECT / side + 0.5) * S, ((p[1] - cy) / side + 0.5) * S


def _line(img, a, b, col, width=1.5, alpha=1.0):
    S = img.shape[0]
    L = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) * 1.5))
    s = np.linspace(0, 1, L)
    xs = a[0] + s * (b[0] - a[0])
    ys = a[1] + s * (b[1] - a[1])
    r = int(np.ceil(width))
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy > width * width:
                continue
            xi = np.round(xs + dx).astype(int)
            yi = np.round(ys + dy).astype(int)
            ok = (xi >= 0) & (xi < S) & (yi >= 0) & (yi < S)
            img[yi[ok], xi[ok]] = (1 - alpha) * img[yi[ok], xi[ok]] + alpha * col


def _rect(img, p, half_w, half_h, col):
    S = img.shape[0]
    x0, x1 = int(max(0, p[0] - half_w)), int(min(S, p[0] + half_w))
    y0, y1 = int(max(0, p[1] - half_h)), int(min(S, p[1] + half_h))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = col


def render_crop(pal, box, chest, hilt, tip, S, rng, t):
    """a blocky opponent with a glowing blade, on a lit background -> (3,S,S) uint8"""
    yy = np.linspace(0, 1, S)[:, None, None]
    img = (1 - yy) * pal["bg"] + yy * pal["bg2"]
    img = np.broadcast_to(img, (S, S, 3)).copy()
    img *= 0.85 + 0.15 * np.sin(t * 0.3)                 # slow lighting drift
    u = S / (1.4 * box[2])                                # px per frame-height unit
    c = np.array(_to_px(chest, box, S))
    body = pal["body"]
    _rect(img, c + [0, -0.2 * box[2] * u], 0.06 * box[2] * u, 0.06 * box[2] * u, body * 1.3)   # head
    _rect(img, c + [0, 0.1 * box[2] * u], 0.09 * box[2] * u, 0.16 * box[2] * u, body)          # torso
    _rect(img, c + [-0.04 * box[2] * u, 0.42 * box[2] * u], 0.04 * box[2] * u, 0.16 * box[2] * u, body * 0.8)
    _rect(img, c + [0.04 * box[2] * u, 0.42 * box[2] * u], 0.04 * box[2] * u, 0.16 * box[2] * u, body * 0.8)
    h = np.array(_to_px(hilt, box, S))
    tp = np.array(_to_px(tip, box, S))
    sh = c + [0.07 * box[2] * u, -0.06 * box[2] * u]
    _line(img, sh, h, body * 1.1, width=0.05 * box[2] * u)           # sword arm (shows the pull-back)
    _line(img, c + [-0.07 * box[2] * u, -0.06 * box[2] * u], h, body * 1.1, width=0.04 * box[2] * u)
    _line(img, h, tp, pal["blade"] * 0.6 + 0.2, width=2.2, alpha=0.5)   # glow
    _line(img, h, tp, pal["blade"], width=1.0)
    img += rng.normal(0, 0.02, img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8).transpose(2, 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", default="debug/synth_anticip")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(a.sessions):
        s = make_session(seed=k, minutes=a.minutes, fps=a.fps)
        kinds = {}
        for c in s["truth"]["contacts"]:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        outs = {}
        for r in s["truth"]["swings"]:
            outs[r["outcome"]] = outs.get(r["outcome"], 0) + 1
        print(f"session {k}: {len(s['track']['t_ms'])} frames, {len(s['clips'])} clips, contacts {kinds}, swings {outs}")


if __name__ == "__main__":
    main()
