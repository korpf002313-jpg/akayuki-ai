"""Test 26 (Prompt 6 gate): the real auto-labeller, tools/akayuki_labeller.py.

1. Test 9c's cases, unchanged, on the real labeller (time_to_impact_labels wrapper): attack TTI,
   a swing with no contact is a miss, a swing you dashed away from is masked as a whole.
2. Contact kinds from the blood bar and the death screen (game_notes.md "Wounds and bleeding"):
   bleed start (bar drops and stays down 0.5 s; a 2-frame dip from a blade over the bar doesn't
   count), killed outright (death with the bar high, moved back to the cut), bled out (death with
   the bar empty, tied to its bleed start), clash, and a second cut while bleeding.
3. Zones from your keypoints, and on synthetic sessions with known answers: >= 90% of contacts
   found on the right frame (+-70 ms), >= 95% of those of the right kind, >= 85% with the right zone.

    python tests/verify/t26_labeller.py
"""
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_labeller as L  # noqa: E402

# 1. test 9c on the real labeller ------------------------------------------------------------
n = 300
w = np.zeros(n, bool); imp = np.zeros(n, bool); d = np.zeros(n, bool)  # noqa: E702
w[10:30] = True; imp[31] = True  # noqa: E702
w[100:120] = True
w[200:220] = True; d[205:215] = True  # noqa: E702
tti, miss, mask = L.time_to_impact_labels(w, imp, d)
assert abs(tti[10] - 21 / 60) < 1e-9
assert miss[100:120].all() and not miss[10:30].any()
assert not miss[200:220].any() and not mask[200:220].any()
assert mask[10:30].all() and mask[100:120].all()
print("1. t9c on the real labeller: passed (attack TTI", round(tti[10] * 1000), "ms; miss frames", int(miss.sum()),
      "; dodged swing frames masked", int((w & ~mask).sum()), ")")

# 2. contact kinds -----------------------------------------------------------------------------
fps = 60
t = np.arange(0, 30 * fps) * 1000 / fps
blood = np.ones(len(t))
death = np.zeros(len(t))
f = lambda s: int(s * fps)  # noqa: E731
blood[f(2.0):f(2.0) + 2] = 0.85            # a blade passing over the bar: 2 frames, must not count
blood[f(4.0):] = 0.95                      # bleed start at 4 s
for k in range(f(4.0), f(9.0)):            # draining 1 segment / 0.5 s
    blood[k] = 0.95 - 0.05 * int((t[k] - 4000) // 500)
blood[f(6.2):f(9.0)] -= 0.05               # second cut at 6.2 s (one extra segment, mid-step)
blood[f(9.0):f(12.0)] = 0.95 - 0.05 * 10   # stops for a while (still alive)
blood[f(12.0):] = 1.0                      # refill (new round)
death[f(14.1):f(16.0)] = 1                 # killed outright: bar full; cut at 14.0 s
blood[f(16.0):] = 1.0
blood[f(18.0):f(20.0)] = np.linspace(0.95, 0.0, f(20.0) - f(18.0))   # bleed start at 18 s, bled out at 20 s
blood[f(20.0):f(22.0)] = 0
death[f(20.0):f(22.0)] = 1
blood[f(22.0):] = 1.0
clash = np.zeros(len(t)); clash[f(25.0):f(25.0) + 3] = 1  # noqa: E702
tip = np.full((len(t), 2), 0.5)
own = np.tile(np.array([[0.5, 0.6], [0.5, 0.69], [0.5, 0.81], [0.45, 0.73], [0.55, 0.73], [0.53, 0.7], [0.56, 0.62]]),
              (len(t), 1, 1))
tip[f(13.8):f(14.0) + 1] = np.linspace([0.25, 0.75], [0.5, 0.75], f(14.0) + 1 - f(13.8))   # from the side into the torso at 14.0 s
tip[f(14.0) + 1:f(14.3)] = [0.5, 0.75]
tr = dict(t_ms=t, blood=blood, death=death, clash=clash, opp_tip=tip, own_kpts=own)
lab, con = L.label_session(tr)
got = [(c["kind"], round(c["t_ms"] / 1000, 2)) for c in con]
print("2. contacts:", got)
kinds = [k for k, _ in got]
assert kinds == ["bleed_start", "bleed_start", "killed_outright", "bleed_start", "bled_out", "clash"], kinds
assert abs(got[0][1] - 4.0) < 0.02 and abs(got[1][1] - 6.2) < 0.4 and abs(got[2][1] - 14.0) < 0.06
assert abs(got[3][1] - 18.0) < 0.1 and abs(got[4][1] - 20.0) < 0.02 and abs(got[5][1] - 25.0) < 0.02
bo = next(c for c in con if c["kind"] == "bled_out")
assert abs(t[bo["from_i"]] - 18000) < 100, "bled out must point at its bleed start"
ko = next(c for c in con if c["kind"] == "killed_outright")
assert ko.get("zone") == "torso", ko
print("   kinds, times, bled-out source and killed-outright zone: passed")

# 3. synthetic sessions with known answers -------------------------------------------------------
import akayuki_anticip_synth as S  # noqa: E402
tp = total = kind_ok = zone_ok = zone_n = 0
for seed in range(3):
    s = S.make_session(seed=seed, minutes=2)
    lab, con = L.label_session(s["track"])
    t = s["track"]["t_ms"]
    used = set()
    for c in s["truth"]["contacts"]:
        total += 1
        m = [k for k, d_ in enumerate(con) if k not in used and abs(t[d_["i"]] - t[c["i"]]) <= 70]
        if not m:
            continue
        used.add(m[0])
        tp += 1
        kind_ok += con[m[0]]["kind"] == c["kind"]
        if c["zone"]:
            zone_n += 1
            zone_ok += con[m[0]].get("zone") == L.ZONES[c["zone"]]
print(f"3. synthetic: contacts found {tp}/{total} ({tp / total:.0%}), right kind {kind_ok}/{tp} "
      f"({kind_ok / tp:.0%}), right zone {zone_ok}/{zone_n} ({zone_ok / zone_n:.0%})")
assert tp / total >= 0.90 and kind_ok / tp >= 0.95 and zone_ok / zone_n >= 0.85
print("t26 passed")
