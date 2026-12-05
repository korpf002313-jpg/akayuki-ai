#!/usr/bin/env python3
"""
AKAYUKI auto-labeller for the anticipation net (Prompt 6, design 5.2, game notes "Wounds and bleeding").

Turns one session's per-frame readings into training labels, with no hand work:

  contacts   bleed_start      your blood bar starts dropping (a cut limb, a graze or a stab)
             killed_outright  you die with the bar still high (a head or chest slash)
             bled_out         you die with the bar empty (not a new blade contact: it is tied to
                              the bleed start that caused it, for the report)
             clash            your blade meets the opponent's
  swing      the opponent's blade tip moves toward you faster than a threshold (windup_active)
  tti        seconds until the next blade contact (bleed_start / killed_outright / clash), for
             every frame up to 1 s before it; NaN otherwise
  zone       the zone of YOUR fighter nearest the opponent's blade tip at the contact frame,
             given to the frames up to 0.4 s before it ("none" when nothing lands within 1 s,
             -1 unknown: 0.4-1 s before a contact, misses, dodged swings)
  miss       a swing that ends with no contact (this replaces the old "feint" label)
  mask       swings where you dashed away are masked as a whole (what would have happened is unknown)

Everything runs on timestamps (ms), so a 30/s recorder, a 60 fps video and a 180 fps capture all
label the same way. Positions are fractions of the game frame (like VIS_COLS), distances are
measured with x scaled by the frame's aspect ratio.

Inputs per frame (missing data = NaN, the labeller copes):
  t_ms        timestamps
  blood       your blood bar, 0..1 (Prompt 4's hud reader; 20 segments)
  death       1 on frames of the death screen
  clash       1 on frames where the blades meet
  dash        1 while Shift is held (or a dash is seen)
  opp_tip     (N,2) opponent blade tip, opp_hilt (N,2), opp_box (N,3) cx, cy, height
  own_kpts    (N,7,2) your fighter's keypoints (Prompt 3c): head, chest, hips, l hand, r hand, hilt, tip
  opp_poise   opponent's poise 0..1 (aux input for the net)

    python tools/akayuki_labeller.py data/sessions/20261205_1     label one recorder-v2 folder
    python tools/akayuki_labeller.py --all                        every folder in data/sessions (+ heldout)

Writes <folder>/labels_anticip_v1.npz and <folder>/contacts_v1.json next to states.npz.
Reads <folder>/hud.npz (Prompt 4: blood = HudReader blood / 20, NaN while the bar is gone; death,
opp_poise, own_poise, dashes) and <folder>/pose.npz (Prompt 3c) when they exist; without
them it falls back to what states.npz has (the coach's clash / death / hit columns, no zones) and
says so in the output.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ZONES = ["none", "head", "torso", "left_arm", "right_arm", "legs"]
KPTS = ["head", "chest", "hips", "l_hand", "r_hand", "hilt", "tip"]
CONTACT_KINDS = ("bleed_start", "killed_outright", "bled_out", "clash")
STRIKES = ("bleed_start", "killed_outright", "clash")       # blade contacts that end a swing
LETHAL_ZONES = (1, 2)                                         # head, torso: a slash kills outright

CFG = dict(
    aspect=16 / 9,          # frame width / height, for distances in fraction units
    segment=1 / 20,         # one blood-bar segment
    persist_ms=500,         # a bar drop must stay down this long (a blade passing over the bar)
    refine_bar_ms=0,        # a bar drop is moved back up to this far, to the tip's closest approach
                            # (0 until Prompt 4's hand-checked events show the bar lags the cut)
    refine_death_ms=300,    # ... a death screen up to this far
    refine_tol=0.01,        # "as close as it gets", in frame heights
    refine_second_ms=400,   # ... a second cut while bleeding (seen only when the drain speeds up)
    step_segments=2,        # while bleeding, a drop of >= this many segments at once is a new cut
    step_ms=120,            # ... within this time
    early_step=0.45,        # ... or a one-segment step this much sooner than the usual drain step
    high_blood=0.15,        # a death above this level is "killed outright"
    clash_merge_ms=200,     # clash frames closer than this are one clash
    death_merge_ms=1500,    # death-screen frames closer than this are one death
    swing_speed=1.2,        # tip speed toward you, in opponent heights per second
    swing_gap_ms=70,        # gaps up to this inside a swing are filled
    swing_min_ms=50,        # shorter swings are noise
    tip_gap_ms=70,          # tip dropouts up to this long are interpolated
    link_ms=250,            # a contact up to this long after a swing ends belongs to it
    dash_after_ms=250,      # a dash up to this long after a swing masks it
    dash_before_ms=250,     # ... or this long before it (you dodged as the windup began)
    bleed_stop_ms=2500,     # a bar that stops dropping this long means the bleeding stopped
    horizon_s=1.0,          # tti is given up to this long before a contact
    zone_horizon_s=0.4,     # the zone is given up to this long before it (pull-back + arc: 160-370 ms);
                            # earlier frames are unknown (-1), not "none": nothing shows the cut yet
    zone_search_ms=60,      # look this far around the contact frame for a visible tip
)


# --------------------------------------------------------------------------- small helpers
def _segments(active):
    """bool (N,) -> list of [s, e) runs of True"""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(active, np.int8), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _rising(flag, t_ms, merge_ms):
    """frame indices where a 0/1 flag turns on, merging onsets closer than merge_ms"""
    on = np.nan_to_num(np.asarray(flag, float)) > 0.5
    out, last = [], -np.inf
    for s, _ in _segments(on):
        if t_ms[s] - last > merge_ms:
            out.append(s)
        last = t_ms[s]
    return out


def _ffill(x):
    """forward-fill NaNs (leading NaNs stay)"""
    x = np.asarray(x, float).copy()
    ok = ~np.isnan(x)
    idx = np.where(ok, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    filled = x[idx]
    filled[~ok & (np.cumsum(ok) == 0)] = np.nan
    return filled


def _scaled(p, aspect):
    """positions in frame fractions -> same units on both axes (x * aspect)"""
    q = np.asarray(p, float).copy()
    q[..., 0] *= aspect
    return q


def zone_points(kpts, aspect=CFG["aspect"]):
    """own keypoints (...,7,2) -> one point per zone 1..5 (...,5,2): head, torso, l arm, r arm, legs.
    Torso is the chest-hips midpoint; legs are below the hips by 0.9 of the chest-hips distance."""
    k = _scaled(kpts, aspect)
    head, chest, hips, lh, rh = (k[..., i, :] for i in range(5))
    torso = (chest + hips) / 2
    legs = hips + 0.9 * (hips - chest)
    return np.stack([head, torso, lh, rh, legs], -2)


# --------------------------------------------------------------------------- contacts
def persist_filter(t_ms, x, persist_ms):
    """Each frame -> the highest reading over the next persist_ms. A dip that comes back within
    persist_ms (a blade passing over the bar) disappears; a real drop stays (a falling bar is
    unchanged, since its highest later value is its current one). NaNs are filled forward first."""
    t = np.asarray(t_ms, float)
    v = _ffill(x)
    j = np.searchsorted(t, t + persist_ms, "right")              # window [i, j)
    out = v.copy()
    k = 1
    while True:
        idx = np.arange(len(t)) + k
        live = idx < j
        if not live.any():
            break
        out[live] = np.fmax(out[live], v[idx[live]])
        k += 1
    return out


def blood_contacts(t_ms, blood, death, cfg=CFG):
    """-> list of contact dicts from the blood bar and the death screen.

    The bar goes through persist_filter first (0.5 s, design 5.2). bleed_start: the bar drops half a
    segment or more below its steady level, or, while already bleeding, drops step_segments at once
    (a second cut). The bleeding ends when the bar refills (new round) or stops dropping for
    bleed_stop_ms. A death above high_blood is killed_outright (a bar dip within link_ms before it is
    the same cut); a death with the bar (nearly) empty is bled_out, tied to the last bleed start.
    """
    t = np.asarray(t_ms, float)
    b = persist_filter(t, blood, cfg["persist_ms"])
    n = len(t)
    seg = cfg["segment"]
    out = []
    ref = np.nan             # steady level (lowest level while bleeding)
    bleeding = False
    changed = -np.inf        # time the bar last went down
    for i in range(n):
        v = b[i]
        if np.isnan(v):
            continue
        if np.isnan(ref) or v > ref + 1.5 * seg:              # first reading or a refill
            ref, bleeding = v, False
            continue
        if not bleeding:
            if v < ref - 0.5 * seg:
                out.append(dict(i=i, kind="bleed_start", level=float(ref)))
                bleeding, changed, ref, steps = True, t[i], v, []
            continue
        if v < ref - 0.25 * seg:                              # the bar went down a step
            gap = t[i] - changed
            steps.append(gap)
            j0 = np.searchsorted(t, t[i] - cfg["step_ms"], "left")
            big = b[j0] - v >= cfg["step_segments"] * seg - 1e-6
            usual = np.median(steps[-5:-1]) if len(steps) >= 3 else np.nan
            early = gap < cfg["early_step"] * usual               # sooner than the drain explains
            if (big or early) and t[i] - t[out[-1]["i"]] > cfg["step_ms"]:
                out.append(dict(i=i, kind="bleed_start", level=float(ref), second_cut=True))
                steps = []
            changed = t[i]
        elif t[i] - changed > cfg["bleed_stop_ms"]:
            bleeding, ref = False, v                          # the bar stopped dropping
            continue
        ref = min(ref, v)

    for d in _rising(death, t, cfg["death_merge_ms"]):
        lo = np.searchsorted(t, t[d] - 250, "left")
        level = np.nanmax(b[lo:d + 1]) if not np.isnan(b[lo:d + 1]).all() else np.nan
        recent = [c for c in out if c["kind"] == "bleed_start" and 0 <= t[d] - t[c["i"]] <= cfg["link_ms"]]
        if np.isnan(level) or level > cfg["high_blood"]:
            for c in recent:                                   # the dip as you die is the same cut
                out.remove(c)
            first = min([c["i"] for c in recent] + [d])
            out.append(dict(i=first, kind="killed_outright", level=None if np.isnan(level) else float(level),
                            screen_i=d))
        else:
            src = [c for c in out if c["kind"] == "bleed_start" and c["i"] < d]
            out.append(dict(i=d, kind="bled_out", level=float(level),
                            from_i=src[-1]["i"] if src else None))
    return sorted(out, key=lambda c: c["i"])


def refine_contacts(t_ms, contacts, opp_tip, zone_pts, cfg=CFG):
    """Move bar / death-screen contacts back to the frame where the opponent's tip came closest to
    you (the cut itself): the death screen shows up a little after the blade lands. Looks back
    refine_death_ms for a death screen (distance to head / torso only: only those kill at once),
    refine_bar_ms for a bar drop and refine_second_ms for a second cut found from the drain speeding up. zone_pts: (N,5,2) from zone_points. Frames without a tip are skipped."""
    t = np.asarray(t_ms, float)
    tip = _scaled(opp_tip, cfg["aspect"])[:, None, :]
    d = np.linalg.norm(zone_pts - tip, axis=-1)                   # (N,5)
    for c in contacts:
        back = dict(killed_outright=cfg["refine_death_ms"], bleed_start=cfg["refine_bar_ms"]).get(c["kind"], 0)
        if c.get("second_cut"):
            back = max(back, cfg["refine_second_ms"])
        if back <= 0:
            continue
        dd = d[:, :2] if c["kind"] == "killed_outright" else d
        lo = np.searchsorted(t, t[c["i"]] - back, "left")
        win = np.nanmin(np.where(np.isnan(dd[lo:c["i"] + 1]), np.inf, dd[lo:c["i"] + 1]), axis=1)
        if not np.isfinite(win).any():
            continue
        near = win <= win.min() + cfg["refine_tol"]
        if not near[0]:                              # the tip came closer inside the window: the cut is
            c["i"] = int(lo + np.argmax(near))       # the first frame it got (nearly) as close as it gets
    return contacts


def clash_contacts(t_ms, clash, cfg=CFG):
    return [dict(i=i, kind="clash") for i in _rising(clash, np.asarray(t_ms, float), cfg["clash_merge_ms"])]


# --------------------------------------------------------------------------- swings
def swing_mask(t_ms, opp_tip, target, scale, cfg=CFG):
    """windup_active: the opponent's tip closes on `target` (your chest, or a fixed point) faster than
    swing_speed opponent heights per second. Short gaps filled, short blips dropped."""
    t = np.asarray(t_ms, float) / 1000
    p = _fill_gaps(t * 1000, _scaled(opp_tip, cfg["aspect"]), cfg["tip_gap_ms"])
    c = _scaled(target, cfg["aspect"])
    d = np.linalg.norm(p - c, axis=-1)
    dt = np.diff(t, prepend=np.nan)
    closing = -np.diff(d, prepend=np.nan) / np.where(dt > 0, dt, np.nan)
    s = np.asarray(scale, float)
    s = np.where(np.isfinite(s) & (s > 1e-3), s, np.nan)
    speed = closing / s
    act = np.nan_to_num(speed, nan=0.0) > cfg["swing_speed"]
    # fill short gaps
    segs = _segments(act)
    for (s0, e0), (s1, _) in zip(segs, segs[1:]):
        if (t[s1] - t[e0 - 1]) * 1000 <= cfg["swing_gap_ms"] + 1e-6:
            act[e0:s1] = True
    for s0, e0 in _segments(act):
        if (t[e0 - 1] - t[s0]) * 1000 + _frame_ms(t, s0) < cfg["swing_min_ms"]:
            act[s0:e0] = False
    return act


def _fill_gaps(t_ms, p, max_ms):
    """linear interpolation over NaN runs in (N,2) positions no longer than max_ms"""
    p = np.asarray(p, float).copy()
    bad = ~np.isfinite(p).all(1)
    for s, e in _segments(bad):
        if s == 0 or e == len(p) or t_ms[e] - t_ms[s - 1] > max_ms + 1e-6 + (t_ms[e] - t_ms[e - 1]):
            continue
        a = (t_ms[s:e] - t_ms[s - 1]) / (t_ms[e] - t_ms[s - 1])
        p[s:e] = p[s - 1] + a[:, None] * (p[e] - p[s - 1])
    return p


def _frame_ms(t, i):
    """typical frame length in ms around frame i (t in seconds)"""
    lo, hi = max(0, i - 3), min(len(t), i + 4)
    d = np.diff(t[lo:hi])
    return float(np.median(d) * 1000) if len(d) else 0.0


# --------------------------------------------------------------------------- the labeller
def label_frames(t_ms, contacts, windup_active, dashed, contact_zone=None, cfg=CFG):
    """Core labeller (design 5.2, segment-level dash masking from test 9c).

    t_ms: (N,), contacts: list of {i, kind}, windup_active / dashed: bool (N,),
    contact_zone: {frame index: zone id} for blade contacts (missing = -1, unknown).
    -> dict of per-frame arrays: tti (s, NaN = none coming), zone (int8, -1 unknown), miss (bool),
       mask (bool: frame usable), swing_id (int32, -1 outside swings), and per-swing records.
    """
    t = np.asarray(t_ms, float)
    n = len(t)
    windup_active = np.asarray(windup_active, bool)
    dashed = np.asarray(dashed, bool)
    strike_i = sorted(c["i"] for c in contacts if c["kind"] in STRIKES)
    contact_zone = contact_zone or {}

    # time to the next blade contact, within the horizon
    nxt = np.full(n, -1)
    last = -1
    s_set = set(strike_i)
    for i in range(n - 1, -1, -1):
        if i in s_set:
            last = i
        nxt[i] = last
    has = nxt >= 0
    tti = np.full(n, np.nan)
    tti[has] = (t[nxt[has]] - t[has]) / 1000
    tti[tti > cfg["horizon_s"] + 1e-9] = np.nan
    zone = np.zeros(n, np.int8)
    att = ~np.isnan(tti)
    zone[att] = -1
    near = att & (tti <= cfg.get("zone_horizon_s", cfg["horizon_s"]) + 1e-9)
    zone[near] = [contact_zone.get(int(j), -1) for j in nxt[near]]

    miss = np.zeros(n, bool)
    mask = np.ones(n, bool)
    swing_id = np.full(n, -1, np.int32)
    swings = []
    for k, (s, e) in enumerate(_segments(windup_active)):
        swing_id[s:e] = k
        end_t = t[e - 1]
        hit = [j for j in strike_i if t[s] <= t[j] <= end_t + cfg["link_ms"]]
        rec = dict(id=k, s=s, e=e, t_ms=float(t[s]), contact=hit[0] if hit else None)
        if hit:
            rec["outcome"] = next(c["kind"] for c in contacts if c["i"] == hit[0] and c["kind"] in STRIKES)
        else:
            j0 = np.searchsorted(t, t[s] - cfg.get("dash_before_ms", 0), "left")
            j = np.searchsorted(t, end_t + cfg["dash_after_ms"], "right")
            if dashed[j0:j].any():                       # you dodged: unknown, skip the whole swing
                mask[s:e] = False
                zone[s:e] = -1
                tti[s:e] = np.nan
                rec["outcome"] = "dodged"
            else:
                miss[s:e] = True
                zone[s:e] = -1                          # no contact: the zone it aimed at is unknown
                rec["outcome"] = "miss"
        swings.append(rec)
    return dict(tti=tti, zone=zone, miss=miss, mask=mask, swing_id=swing_id, swings=swings)


def time_to_impact_labels(windup_active, impact, dashed, fps=60, horizon_s=1.0):
    """Same call as design 5.2 / test 9c, on the real labeller: -> (tti, miss, mask)."""
    n = len(impact)
    t_ms = np.arange(n) * 1000.0 / fps
    contacts = [dict(i=int(i), kind="bleed_start") for i in np.flatnonzero(impact)]
    cfg = dict(CFG, horizon_s=horizon_s, link_ms=15 * 1000.0 / fps, dash_after_ms=15 * 1000.0 / fps,
               dash_before_ms=0)
    r = label_frames(t_ms, contacts, windup_active, dashed, cfg=cfg)
    mask = np.asarray(windup_active, bool) & r["mask"]          # 9c's mask covers swing frames
    return r["tti"], r["miss"], mask


def _swing_start(t, windup, j, cfg):
    """first frame of the swing that frame j belongs to, or that ended up to link_ms before j"""
    if windup is None:
        return None
    k = j
    while k >= 0 and not windup[k] and t[j] - t[k] <= cfg["link_ms"]:
        k -= 1
    if k < 0 or not windup[k]:
        return None
    while k > 0 and windup[k - 1]:
        k -= 1
    return k


def contact_zones(t_ms, contacts, opp_tip, own_kpts, cfg=CFG, windup=None):
    """zone of your fighter nearest the opponent's tip at each blade contact -> {i: zone id}.
    Uses the nearest frame within zone_search_ms that has both the tip and your keypoints.
    killed_outright is restricted to head / torso (only those kill at once)."""
    if own_kpts is None:
        return {}
    t = np.asarray(t_ms, float)
    tip = _scaled(opp_tip, cfg["aspect"])
    zp = zone_points(own_kpts, cfg["aspect"])                  # (N,5,2)
    out = {}
    for c in contacts:
        if c["kind"] not in STRIKES:
            continue
        i = c["i"]
        lo = np.searchsorted(t, t[i] - cfg["zone_search_ms"], "left")
        hi = np.searchsorted(t, t[i] + cfg["zone_search_ms"], "right")
        cand = sorted(range(lo, hi), key=lambda j: abs(t[j] - t[i]))
        for j in cand:
            if not (np.isfinite(tip[j]).all() and np.isfinite(zp[j]).all()):
                continue
            if c["kind"] == "clash":
                # blades met before the cut landed: the zone the swing was heading for (nearest to the
                # ray from the tip where the swing started through the tip now), not the zone
                # nearest to where the blade stopped
                k = _swing_start(t, windup, j, cfg)
                while k is not None and k < j and not np.isfinite(tip[k]).all():
                    k += 1
                v = tip[j] - tip[k] if k is not None else np.zeros(2)
                if np.linalg.norm(v) > 1e-6:
                    u = v / np.linalg.norm(v)
                    rel = zp[j] - tip[j]
                    along = rel @ u
                    d = np.where(along > 0, np.linalg.norm(rel - along[:, None] * u, axis=1), np.inf)
                    if np.isfinite(d).any():
                        out[i] = int(np.argmin(d)) + 1
                        break
            d = np.linalg.norm(zp[j] - tip[j], axis=-1)
            if c["kind"] == "killed_outright":
                d[[2, 3, 4]] = np.inf
            out[i] = int(np.argmin(d)) + 1
            break
    return out


def label_session(tr, cfg=CFG):
    """tr: dict of per-frame arrays (see the module doc) -> labels dict + contacts list."""
    t = np.asarray(tr["t_ms"], float)
    n = len(t)
    nan2 = np.full((n, 2), np.nan)
    contacts = []
    if tr.get("blood") is not None:
        contacts += blood_contacts(t, tr["blood"], tr.get("death", np.zeros(n)), cfg)
    elif tr.get("death") is not None:            # no bar reading: every death counts as killed outright (unknown kind)
        contacts += [dict(i=i, kind="killed_outright", level=None, guessed=True)
                     for i in _rising(tr["death"], t, cfg["death_merge_ms"])]
    if tr.get("hit") is not None and tr.get("blood") is None:   # coach's hit flash, a bleed-start stand-in
        contacts += [dict(i=i, kind="bleed_start", guessed=True) for i in _rising(tr["hit"], t, cfg["persist_ms"])]
    if tr.get("clash") is not None:
        contacts += clash_contacts(t, tr["clash"], cfg)
    contacts.sort(key=lambda c: c["i"])

    tip = tr.get("opp_tip", nan2)
    own = tr.get("own_kpts")
    if own is not None:
        target = np.asarray(own, float)[:, 1, :]               # your chest
    else:
        target = np.tile(np.array(tr.get("own_ref", (0.5, 0.75)), float), (n, 1))  # your body, bottom-centre
    box = tr.get("opp_box")
    scale = np.asarray(box, float)[:, 2] if box is not None else np.full(n, 0.3)
    if own is not None:
        contacts = refine_contacts(t, contacts, tip, zone_points(own, cfg["aspect"]), cfg)
    contacts.sort(key=lambda c: c["i"])
    windup = swing_mask(t, tip, target, scale, cfg)
    dash = np.nan_to_num(np.asarray(tr.get("dash", np.zeros(n)), float)) > 0.5
    zones = contact_zones(t, contacts, tip, own, cfg, windup)
    lab = label_frames(t, contacts, windup, dash, zones, cfg)
    lab["windup"] = windup
    for c in contacts:
        c["t_ms"] = float(t[c["i"]])
        if c["i"] in zones:
            c["zone"] = ZONES[zones[c["i"]]]
    return lab, contacts


# --------------------------------------------------------------------------- recorder v2 folders
def track_from_folder(folder):
    """states.npz (+ hud.npz, pose.npz when they exist) -> track dict for label_session, notes."""
    folder = pathlib.Path(folder)
    st = np.load(folder / "states.npz", allow_pickle=False)
    cols = [str(c) for c in st["vis_cols"]]
    vis = st["vis"].astype(np.float32)
    col = {c: vis[:, k] for k, c in enumerate(cols)}
    keys = [str(k) for k in st["key_names"]]
    bits = np.unpackbits(st["keys"], axis=1, bitorder="little")[:, :len(keys)]
    n = len(vis)
    notes = []

    def xy(a, b):
        p = np.stack([col[a], col[b]], 1).astype(float)
        p[(p == 0).all(1)] = np.nan                       # 0,0 = not seen
        return p

    tr = dict(t_ms=st["t_ms"].astype(float), opp_tip=xy("en_tip_x", "en_tip_y"),
              opp_hilt=xy("en_hilt_x", "en_hilt_y"), clash=col.get("clash"), death=col.get("death"),
              dash=bits[:, keys.index("shift")] if "shift" in keys else None)
    hud = folder / "hud.npz"
    if hud.exists():
        h = np.load(hud, allow_pickle=False)
        for k in ("blood", "death", "opp_poise", "own_poise", "dashes"):   # Prompt 4's HudReader fields
            if k in h.files:
                tr[k] = h[k].astype(float)
    else:
        notes.append("no hud.npz (Prompt 4): bleed starts come from the coach's hit flash, deaths are all 'killed_outright?'")
        tr["hit"] = (np.nan_to_num(col.get("hit", np.zeros(n))) > 0.5).astype(float)
    pose = folder / "pose.npz"
    if pose.exists():
        p = np.load(pose, allow_pickle=False)
        tr["own_kpts"] = p["own_kpts"].astype(float)
        if "opp_box" in p.files:
            tr["opp_box"] = p["opp_box"].astype(float)
        if "opp_kpts" in p.files:
            tr["opp_kpts"] = p["opp_kpts"].astype(float)
    else:
        notes.append("no pose.npz (Prompt 3c): no zones, swings measured toward the bottom-centre")
    return tr, notes


def save_labels(folder, lab, contacts, notes=()):
    folder = pathlib.Path(folder)
    np.savez_compressed(folder / "labels_anticip_v1.npz", tti=lab["tti"].astype(np.float32),
                        zone=lab["zone"], miss=lab["miss"], mask=lab["mask"], swing_id=lab["swing_id"],
                        windup=lab["windup"])
    info = dict(version=1, zones=ZONES, contact_kinds=list(CONTACT_KINDS), notes=list(notes),
                contacts=[{k: v for k, v in c.items()} for c in contacts],
                swings=lab["swings"], config=CFG)
    (folder / "contacts_v1.json").write_text(json.dumps(info, indent=1, default=float))


def summary(lab, contacts):
    kinds = {k: sum(c["kind"] == k for c in contacts) for k in CONTACT_KINDS}
    outs = {}
    for s in lab["swings"]:
        outs[s["outcome"]] = outs.get(s["outcome"], 0) + 1
    return dict(contacts=kinds, swings=outs, attack_frames=int(np.isfinite(lab["tti"]).sum()),
                zone_known=int((lab["zone"] > 0).sum()))


def main():
    import akayuki_paths as P
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--all", action="store_true", help="every recorder-v2 folder in data/sessions and data/heldout")
    a = ap.parse_args()
    folders = [pathlib.Path(f) for f in a.folders]
    if a.all:
        folders += sorted(p.parent for root in (P.SESSIONS, P.HELDOUT) for p in root.glob("*/states.npz"))
    if not folders:
        ap.error("give a folder or --all (no recorder-v2 folders found)")
    for f in folders:
        tr, notes = track_from_folder(f)
        lab, contacts = label_session(tr)
        save_labels(f, lab, contacts, notes)
        print(f"{f}: {json.dumps(summary(lab, contacts))}")
        for n in notes:
            print("   note:", n)


if __name__ == "__main__":
    main()
