#!/usr/bin/env python3
"""
AKAYUKI footage check (always-on design section 6; milestone M5): is a session video Akayuki footage
at all? Your decision 3: footage is never deleted, except COMPLETELY unusable footage, which is first
moved to data/unusable/ and deleted 14 days later (by the always-on loop, unless you move it back).

A video is completely unusable only if:
  - no frame can be decoded at all (akayuki_videoread.open_video reads 0 frames), or
  - not one frame sampled every 2 s over the whole video is in-game: colour on screen (death and impact
    screens are grey) and the game's own HUD bar at the bottom (akayuki_bladenet._hud_bar, the check
    self-labelling uses). Menus, the desktop and other games fail it.
A video that is only partly bad (cut off, some menus) is kept: one in-game frame is enough.
Only the video and its .times.npy move; the session's .npz and meta.json never do.

    python tools/akayuki_footage.py check <video>            say what it is (moves nothing)
    python tools/akayuki_footage.py check --move <video>     ... and move it if completely unusable
                                                             (what the always-on loop runs per new video)
    python tools/akayuki_footage.py list                     what is in data/unusable/ and when it goes
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

EVERY_S = 2.0
GREY_MAX = 0.85          # = selftrain's in_game(): death / impact screens have no colour
UNUSABLE_DAYS = 14       # = akayuki_always.UNUSABLE_DAYS


def in_game(rgb):
    import numpy as np
    import akayuki_bladenet as B
    a = np.asarray(rgb)
    s = a[::4, ::4].astype(np.int16)
    grey = ((s.max(2) - s.min(2)) <= 12).mean()
    return grey < GREY_MAX and B._hud_bar(a)


def check(video, every=EVERY_S, post=print):
    """-> {"usable": bool, "reason": text, "decoded": frames read, "sampled": n, "in_game": n}"""
    import cv2
    import akayuki_videoread as VR
    video = pathlib.Path(video)
    cap = VR.open_video(video, post=None)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(every * (fps if 1 <= fps <= 1000 else 30.0)))
    decoded = sampled = game = 0
    i = 0
    while True:
        if i % step:
            ok = cap.grab()
        else:
            ok, f = cap.read()
            if ok and f is not None:
                sampled += 1
                if in_game(f[..., ::-1]):
                    game += 1
                    if game >= 3:                     # clearly Akayuki footage: no need to read on
                        decoded += 1
                        break
        if not ok:
            break
        decoded += 1
        i += 1
    cap.release()
    if decoded == 0:
        return {"usable": False, "reason": "no frame can be decoded", "decoded": 0, "sampled": 0, "in_game": 0}
    if game == 0:
        return {"usable": False, "reason": f"not one of {sampled} frames sampled every {every:g} s is Akayuki gameplay",
                "decoded": decoded, "sampled": sampled, "in_game": 0}
    return {"usable": True, "reason": f"Akayuki footage ({game} in-game frames found)", "decoded": decoded,
            "sampled": sampled, "in_game": game}


def registry():
    return P.UNUSABLE / "unusable.json"


def _read(path, default):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def move_unusable(video, reason, now=None):
    """move the video (and its .times.npy) to data/unusable/, recorded with the date it may be deleted"""
    video = pathlib.Path(video)
    now = dt.datetime.now() if now is None else now
    P.UNUSABLE.mkdir(parents=True, exist_ok=True)
    moved = []
    for f in (video, video.with_suffix(".times.npy")):
        if f.exists():
            os.replace(f, P.UNUSABLE / f.name)
            moved.append(f.name)
    reg = _read(registry(), {})
    gone = now + dt.timedelta(days=UNUSABLE_DAYS)
    reg[video.name] = {"from": str(video.parent), "moved": f"{now:%Y-%m-%d %H:%M}", "reason": reason,
                       "files": moved, "delete_after": f"{gone:%Y-%m-%d}", "delete_after_t": gone.timestamp()}
    _write(registry(), reg)
    return moved


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--move", action="store_true", help="move it to data/unusable/ if completely unusable")
    c.add_argument("video")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "list":
        reg = _read(registry(), {})
        for n, e in sorted(reg.items()):
            print(f"{n}: moved {e['moved']} ({e['reason']}); "
                  + (f"deleted {e['deleted']}" if e.get("deleted") else f"deleted on {e['delete_after']} unless moved back"))
        if not reg:
            print("data/unusable/ is empty")
        return 0
    v = pathlib.Path(a.video)
    if P.is_lfs_pointer(v):
        msg = f"{v.name}: not downloaded (Git LFS pointer): not checked"
        r = {"usable": True}
    else:
        r = check(v)
        msg = f"{v.name}: {'usable' if r['usable'] else 'COMPLETELY UNUSABLE'}: {r['reason']}"
        if not r["usable"] and a.move:
            moved = move_unusable(v, r["reason"])
            msg += f"; moved {', '.join(moved)} to data/unusable/ (deleted in {UNUSABLE_DAYS} days unless moved back)"
    print(msg)
    job = os.environ.get("AKAYUKI_JOB")
    if job:
        _write(P.ALWAYS_STAGE / job / "result.json", {"title": "Footage check", "msg": msg, **r})
    return 0


if __name__ == "__main__":
    sys.exit(main())
