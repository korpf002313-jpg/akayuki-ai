"""Test 53: unattended reliability (tools/akayuki_always.py, tools/akayuki_footage.py; always-on design 6; M5).

    .venv-live\\Scripts\\python tests\\verify\\t53_unattended.py
    .venv-lab\\Scripts\\python  tests\\verify\\t53_unattended.py

No game, no GPU: fake jobs (small Python processes) in a temporary project folder; night school's chain
is switched off in the test supervisor so nothing real runs. Checks:
  1. on -> off ends a running fake job within 5 s; the next switch-on reports it and it is queued again;
  2. closing the launcher (killing its process) leaves the loop running;
  3. a fake reboot (new boot time) leaves the switch off and says "was on when the PC restarted";
  4. a supervisor that crashes is restarted; after 3 crashes in an hour the switch shows off and the
     run report has the tracebacks;
  5. the disk budget prunes in the documented order and never touches footage, labels or champions;
  6. unusable-footage check on fixtures: a 0-frame video and an all-desktop video are moved to
     data/unusable/; a video cut off halfway, and one with menus and gameplay, are kept; the npz is
     never moved; a moved file is deleted only after 14 days, and not if you moved it back;
  7. a report built from a fixture history has every section of design 6;
  8. watchdog: a job silent for too long is killed and queued again (failed the second time); a GPU job
     that won't die after a kill holds GPU jobs; heartbeat / status line text.
"""
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import akayuki_paths as P  # noqa: E402
import akayuki_always as A  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def wait_for(cond, secs=20.0, step=0.05):
    t_end = time.time() + secs
    while time.time() < t_end:
        if cond():
            return True
        time.sleep(step)
    return cond()


PY = sys.executable
NAMES = ("ROOT", "DATA", "SESSIONS", "VIDEO", "FRAMES", "LEGACY_META", "REPORTS", "DEBUG", "ALWAYS", "ALWAYS_STAGE",
         "ALWAYS_JOBS", "ALWAYS_LOGS", "MODELS", "BACKUPS", "UNUSABLE", "PACK_DIR", "PACK")
SAVED = {k: getattr(P, k) for k in NAMES}
SAVED_A = {k: getattr(A, k) for k in ("MIN_FREE_GB", "BUDGET_GB", "SILENT_S", "KILL_WAIT_S", "RESTART_PAUSE_S",
                                      "CHILD_CMD", "kill_tree", "NIGHT_CHAIN", "LABELS_CHAIN")}
QUIET = lambda *a: None  # noqa: E731

POINT = '''import akayuki_paths as P
def point(td):
    P.ROOT, P.DATA = td, td / "data"
    P.SESSIONS, P.VIDEO, P.FRAMES = P.DATA / "sessions", P.DATA / "video", P.DATA / "blade_frames"
    P.LEGACY_META = P.SESSIONS / "legacy_meta.json"
    P.REPORTS, P.DEBUG = td / "reports", td / "debug"
    P.ALWAYS, P.ALWAYS_STAGE = P.REPORTS / "always", P.DEBUG / "always"
    P.ALWAYS_JOBS, P.ALWAYS_LOGS = P.ALWAYS / "jobs", P.ALWAYS / "logs"
    P.MODELS, P.BACKUPS, P.UNUSABLE = td / "models", td / "backups", P.DATA / "unusable"
    P.PACK_DIR, P.PACK = None, {}
'''
WRAPPER = '''import sys, pathlib
sys.path.insert(0, {tools!r}); sys.path.insert(0, {here!r})
import t53_paths as T
td = pathlib.Path({td!r}); T.point(td)
import akayuki_always as A
A.NIGHT_CHAIN, A.LABELS_CHAIN = [], []          # nothing real runs
A.MIN_FREE_GB, A.POLL_S = 0.0, 1
A.CHILD_CMD = [sys.executable, __file__, "--watch", "--child"]
sys.exit(A.main(sys.argv[1:]))
'''

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    here = td / "helper"
    here.mkdir()
    (here / "t53_paths.py").write_text(POINT)
    wrapper = here / "t53_sup.py"
    wrapper.write_text(WRAPPER.format(tools=str(TOOLS), here=str(here), td=str(td)))
    sys.path.insert(0, str(here))
    import t53_paths as T  # noqa: E402
    T.point(td)
    for d in (P.ALWAYS_JOBS, P.SESSIONS, P.VIDEO, P.FRAMES, P.MODELS):
        d.mkdir(parents=True, exist_ok=True)
    A.NIGHT_CHAIN, A.LABELS_CHAIN, A.MIN_FREE_GB = [], [], 0.0

    def state(j):
        return json.loads((P.ALWAYS_JOBS / f"{j['id']}.json").read_text())

    # 1. on -> off within 5 s; next on reports and re-queues
    started = td / "started"
    long_job = A.enqueue("long fake job", "cpu",
                         [PY, "-c", f"import pathlib, time; pathlib.Path({str(started)!r}).touch(); "
                                    "[(print('working', flush=True), time.sleep(0.5)) for _ in range(240)]"],
                         key="long")
    par = subprocess.Popen([PY, str(wrapper), "--on"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = wait_for(lambda: started.exists() and state(long_job)["state"] == "running", 30)
    check(ok and A.switch_state()["on"], "--on: switch.json on, the supervisor runs the queued job")
    check(wait_for(lambda: A.status_line().startswith("Learning: on (CPU job: long fake job"), 10),
          f"status line while it runs: {A.status_line()!r}")
    job_pid = state(long_job)["pid"]
    t0 = time.time()
    A.run_off(post=QUIET, wait=0)
    ok = wait_for(lambda: state(long_job)["state"] == "queued" and not A.pid_alive(job_pid), 10, 0.02)
    took = time.time() - t0
    check(ok and took <= 5.0, f"switch off ends the running job within 5 s (took {took:.1f} s); it is queued again")
    check(wait_for(lambda: par.poll() is not None, 15), "...and the --on parent exits")
    check(not A.switch_state()["on"] and A.status_line() == "Learning: off", "status line: Learning: off")
    runs = sorted(P.ALWAYS.glob("run_*.md"))
    check(len(runs) == 1, "a run report is written at switch-off")
    stopped = json.loads(A.stopped_path().read_text())
    check([x["id"] for x in stopped] == [long_job["id"]] and stopped[0]["why"] == "switched off",
          "the stopped job is noted for the next switch-on")
    par = subprocess.Popen([PY, str(wrapper), "--on"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check(wait_for(lambda: A.switch_state()["on"] and A.read_switch().get("resumed"), 20)
          and A.read_switch()["resumed"][0]["id"] == long_job["id"] and not A.stopped_path().exists(),
          "the next switch-on reports which job was stopped (it runs again)")
    check(wait_for(lambda: state(long_job)["state"] == "running", 20), "...and runs it again")
    second = subprocess.run([PY, str(wrapper), "--on"], capture_output=True, text=True, timeout=30)
    check("already on" in second.stdout, "a second --on while it's on does nothing")
    (P.ALWAYS / "STOP").touch()
    check(wait_for(lambda: par.poll() is not None, 20) and not A.read_switch().get("on")
          and A.read_switch().get("off_reason") == "STOP file",
          "the STOP file does what the button does (switch off, parent exits)")
    out = par.stdout.read()
    check("Queued again after the last switch-off: long fake job" in out, "--on prints the re-queued job")

    # 2. the launcher closes: the loop keeps running
    launcher = subprocess.Popen([PY, "-c", f"import sys; sys.path.insert(0, {str(TOOLS)!r}); sys.path.insert(0, {str(here)!r}); "
                                 f"import t53_paths as T, pathlib; T.point(pathlib.Path({str(td)!r})); "
                                 "import akayuki_always as A; "
                                 f"A.launch_on(cmd=[sys.executable, {str(wrapper)!r}, '--on']); import time; time.sleep(60)"])
    check(wait_for(lambda: A.switch_state()["on"], 30), "the launcher's button starts the loop as its own process")
    launcher.kill()
    launcher.wait()
    time.sleep(2)
    check(A.switch_state()["on"], "closing (killing) the launcher leaves the loop on")
    sw = A.read_switch()
    A.run_off(post=QUIET)
    check(wait_for(lambda: not A.pid_alive(sw["parent_pid"]), 20), "(switched off again)")

    # 3. a reboot leaves it off
    sw = A.read_switch()
    sw.update(on=True, boot=A.boot_time() - 3600, parent_pid=os.getpid(), parent_start=A.proc_start(os.getpid()))
    A._write(A.switch_path(), sw)
    st = A.switch_state()
    check(not st["on"] and st.get("was_on_at_reboot") and "was on when the PC restarted" in A.status_line(),
          f"after a reboot the switch shows off: {A.status_line()!r}")
    sw.update(boot=A.boot_time(), parent_pid=999999999, parent_start=1.0)
    A._write(A.switch_path(), sw)
    check(not A.switch_state()["on"] and "stopped unexpectedly" in A.status_line(),
          "on, but its parent is gone: shown as off (stopped unexpectedly)")
    sw.update(on=False)
    A._write(A.switch_path(), sw)

    # 4. crashes: restarted, then off after 3 in an hour
    for f in P.ALWAYS_JOBS.glob("*.json"):
        f.unlink()
    count = td / "count"
    A.CHILD_CMD = [PY, "-c", f"import pathlib, sys; f = pathlib.Path({str(count)!r}); "
                             "n = int(f.read_text()) if f.exists() else 0; f.write_text(str(n + 1)); "
                             "print('Traceback (most recent call last):', flush=True); "
                             "print('RuntimeError: boom', n, flush=True); sys.exit(0 if n >= 1 else 7)"]
    A.RESTART_PAUSE_S = 0
    A.run_on(post=QUIET)
    check(count.read_text() == "2" and len(A.read_switch()["crashes"]) == 1,
          "a supervisor that crashes once is restarted (and its clean exit ends the run)")
    count.unlink()
    A.CHILD_CMD = [PY, "-c", "import sys; print('Traceback (most recent call last):'); "
                             "print('ValueError: always broken'); sys.exit(5)"]
    A.run_on(post=QUIET)
    sw = A.read_switch()
    rep = max(P.ALWAYS.glob("run_*.md"), key=lambda f: f.stat().st_mtime).read_text(encoding="utf-8")
    check(not sw["on"] and sw["off_reason"] == "crashed 3 times in an hour" and len(sw["crashes"]) == 3
          and "off: crashed 3 times in an hour" in A.status_line(),
          f"3 crashes in an hour: switched off ({A.status_line()!r})")
    check("## Supervisor crashes" in rep and "ValueError: always broken" in rep, "...the run report has the tracebacks")
    A.CHILD_CMD = None

    # 5. disk budget: prune order
    for d in (P.DEBUG / "frame_cache", P.ALWAYS_STAGE / "done1", P.ALWAYS_STAGE / "run1", P.BACKUPS / "models"):
        d.mkdir(parents=True, exist_ok=True)
    MB = b"x" * 1_000_000
    (P.DEBUG / "frame_cache" / "a.bin").write_bytes(MB)
    (P.ALWAYS_STAGE / "done1" / "out.bin").write_bytes(MB)
    (P.ALWAYS_STAGE / "done1" / "result.json").write_text("{}")
    (P.ALWAYS_STAGE / "run1" / "out.bin").write_bytes(MB)
    A._write(P.ALWAYS_JOBS / "done1.json", {"id": "done1", "title": "x", "kind": "cpu", "key": "done1", "state": "done", "history": []})
    A._write(P.ALWAYS_JOBS / "run1.json", {"id": "run1", "title": "y", "kind": "cpu", "key": "run1", "state": "running", "history": []})
    for k in range(1, 9):                                  # 7 rejected blade_net versions + champion v8
        d = P.MODELS / f"blade_net_v{k}"
        d.mkdir()
        (d / "blade_net.pt").write_bytes(MB)
        A._write(d / "metrics.json", {"decision": "keep" if k < 8 else "installed"})
    A._write(P.MODELS / "champions.json", {"blade": {"version": "blade_net_v8", "previous": ["blade_net_v1"]}})
    for k in range(7):
        (P.BACKUPS / "models" / f"blade_net_2026120{k}_1200.pt").write_bytes(MB)
    (P.BACKUPS / "models" / "blade_net_damaged_20261201_120000.pt").write_bytes(MB)
    video = P.VIDEO / "session_20300101_200000.mp4"
    video.write_bytes(MB * 3)
    (P.FRAMES / "labels.json").write_text("{}")
    u = A.loop_usage()
    total = sum(v for k, v in u.items() if not k.startswith("_"))
    notes = A.prune_budget((total - 0.5e6) / 1e9, post=QUIET)
    check(len(notes) == 1 and "frame cache" in notes[0] and not (P.DEBUG / "frame_cache").exists()
          and (P.ALWAYS_STAGE / "done1" / "out.bin").exists(), "just over budget: only the frame cache goes (step 1)")
    (P.DEBUG / "frame_cache").mkdir()
    (P.DEBUG / "frame_cache" / "a.bin").write_bytes(MB)
    notes = A.prune_budget((total - 1.5e6) / 1e9, post=QUIET)
    check(len(notes) == 2 and "staging" in notes[1] and not (P.ALWAYS_STAGE / "done1" / "out.bin").exists()
          and (P.ALWAYS_STAGE / "done1" / "result.json").exists() and (P.ALWAYS_STAGE / "run1" / "out.bin").exists()
          and (P.MODELS / "blade_net_v1" / "blade_net.pt").exists() and (P.MODELS / "blade_net_v2" / "blade_net.pt").exists(),
          "then staging of finished jobs (result.json kept; a running job's staging untouched), not yet the models")
    notes = A.prune_budget(0.0, post=QUIET)
    left = sorted(d.name for d in P.MODELS.iterdir() if (d / "blade_net.pt").exists())
    backups = sorted(f.name for f in (P.BACKUPS / "models").iterdir())
    check([n.split(" (")[0] for n in notes] == ["staging of finished jobs",
                                               "rejected challengers' weights beyond the newest 5",
                                               "model backups beyond the newest 5 each"]
          and left == ["blade_net_v1", "blade_net_v3", "blade_net_v4", "blade_net_v5", "blade_net_v6",
                       "blade_net_v7", "blade_net_v8"]
          and all((P.MODELS / f"blade_net_v{k}" / "metrics.json").exists() for k in range(1, 9)),
          f"then rejected weights beyond 5 (champion v8 and past champion v1 kept, every metrics.json kept): {left}")
    check(len([b for b in backups if "_damaged_" not in b]) == 5 and "blade_net_damaged_20261201_120000.pt" in backups,
          "then backups beyond 5 per model (a damaged copy is never pruned)")
    check(video.exists() and video.stat().st_size == 3_000_000 and (P.FRAMES / "labels.json").exists(),
          "footage and labels are never touched")
    A.MIN_FREE_GB = 1e9
    ok, msg = A.disk_ok(post=QUIET)
    check(not ok and "Your footage is never deleted" in msg and "disk short" in msg,
          "disk still short after pruning: jobs wait and say what uses space")
    A.MIN_FREE_GB = 0.0

    # 6. unusable footage
    try:
        import cv2
        import numpy as np
        import akayuki_footage as FT
        have_cv = True
    except Exception as e:  # noqa: BLE001
        have_cv = False
        print(f"SKIP 6 (no OpenCV / torch here: {type(e).__name__})")
    if have_cv:
        rng = np.random.default_rng(0)

        def game_frame():
            f = np.zeros((540, 960, 3), np.uint8)
            for y in range(0, 540, 60):
                for x in range(0, 960, 80):
                    f[y:y + 60, x:x + 80] = rng.integers(40, 220, 3)
            for y in range(int(0.905 * 540), int(0.975 * 540)):
                for x in range(int(0.18 * 960), int(0.48 * 960), 12):
                    f[y, x:x + 6] = 220
                    f[y, x + 6:x + 12] = 30
            return f

        def desktop_frame():
            f = np.full((540, 960, 3), 200, np.uint8)
            f[:, :, 0] = 120
            f[100:300, 200:600] = (30, 90, 200)
            return f
        check(FT.in_game(game_frame()[..., ::-1]) and not FT.in_game(desktop_frame()),
              "(fixture frames: the synthetic game frame passes the in-game check, the desktop frame doesn't)")

        def write(path, frames, fps=10):
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
            for f in frames:
                w.write(f)
            w.release()
            np.save(path.with_suffix(".times.npy"), np.arange(len(frames), dtype=np.float64) / fps)
            (P.SESSIONS / (path.stem + ".npz")).write_bytes(b"npz")
        V = P.VIDEO
        (V / "session_20300201_000000.mp4").write_bytes(b"\x00" * 4096)          # nothing decodes
        np.save(V / "session_20300201_000000.times.npy", np.zeros(1))
        (P.SESSIONS / "session_20300201_000000.npz").write_bytes(b"npz")
        write(V / "session_20300202_000000.mp4", [desktop_frame()] * 80)
        # cut off halfway (a crash mid-recording). Matroska decodes up to the cut; an .mp4 whose index
        # (moov) was never written has no safe frame (akayuki_videoread), the "nothing decodes" case above.
        write(V / "session_20300203_000000.mkv", [game_frame() for _ in range(80)])
        cut = V / "session_20300203_000000.mkv"
        data = cut.read_bytes()
        cut.write_bytes(data[:len(data) // 2])
        write(V / "session_20300204_000000.mp4", [desktop_frame()] * 60 + [game_frame() for _ in range(40)])
        results = {}
        for v in sorted(V.glob("session_203002*.mp4")) + sorted(V.glob("session_203002*.mkv")):
            r = FT.check(v)
            results[v.stem] = r
            if not r["usable"]:
                FT.move_unusable(v, r["reason"])
        U = P.UNUSABLE
        check(not results["session_20300201_000000"]["usable"] and (U / "session_20300201_000000.mp4").exists()
              and "no frame can be decoded" in results["session_20300201_000000"]["reason"],
              "a video that doesn't decode at all is moved to data/unusable/")
        check(not results["session_20300202_000000"]["usable"] and (U / "session_20300202_000000.mp4").exists()
              and (U / "session_20300202_000000.times.npy").exists(),
              "an all-desktop video is moved (with its .times.npy)")
        check(results["session_20300203_000000"]["usable"] and (V / "session_20300203_000000.mkv").exists(),
              f"a video cut off halfway is kept ({results['session_20300203_000000']['reason']})")
        check(results["session_20300204_000000"]["usable"] and (V / "session_20300204_000000.mp4").exists(),
              "menus then gameplay: kept")
        check(all((P.SESSIONS / f"session_2030020{k}_000000.npz").exists() for k in (1, 2, 3, 4)),
              "the sessions' npz files are never moved")
        reg = json.loads(A.unusable_registry().read_text())
        moved_t = reg["session_20300202_000000.mp4"]["delete_after_t"]
        check(A.purge_unusable(now=moved_t - 3600, post=QUIET) == [] and (U / "session_20300202_000000.mp4").exists(),
              "not deleted before 14 days")
        os.replace(U / "session_20300201_000000.mp4", V / "session_20300201_000000.mp4")     # you moved it back
        notes = A.purge_unusable(now=moved_t + 60, post=QUIET)
        check(not (U / "session_20300202_000000.mp4").exists() and not (U / "session_20300202_000000.times.npy").exists()
              and (V / "session_20300201_000000.mp4").exists() and any("forgotten" in n for n in notes),
              "deleted 14 days after the move; one you moved back is left alone")

    # 7. report sections
    jobs_hist = A.enqueue("BladeNet retraining", "gpu", [PY, "-c", "pass"], key="r1")
    j = state(jobs_hist)
    now = A._now()
    j.update(state="done", result="installed", minutes=12.5, gpu_reading={"temp_c": 70.0, "power_w": 188.0, "time": A._stamp(now - 60)},
             history=[{"time": A._stamp(now - 60), "event": "done", "code": 0}])
    A.save_job(j)
    with open(P.ALWAYS / "metrics_history.jsonl", "a", encoding="utf-8") as h:
        h.write(json.dumps({"time": A._stamp(now - 30), "model": "blade_net", "version": "blade_net_v9", "role": "challenger",
                            "metric": "f1", "value": 0.41, "ci_low": 0.01, "ci_high": 0.2, "n": 151, "decision": "install"}) + "\n")
    f = A.write_report("morning", since=now - 3600, until=now)
    text = f.read_text(encoding="utf-8")
    missing = [s for s in A.REPORT_SECTIONS if f"## {s}" not in text]
    check(not missing and "peak 70 C, 188 W" in text and "blade_net_v9: install" in text and "done 1 (12 min)" in text,
          f"a report from a fixture history has every section of design 6 ({len(A.REPORT_SECTIONS)}){' missing ' + str(missing) if missing else ''}")
    check(f.name == f"morning_{dt.datetime.fromtimestamp(now):%Y-%m-%d}.md" and A.report_line().startswith("morning"),
          "morning_<date>.md, and the launcher's one line comes from the newest report")

    # 8. watchdog + heartbeat
    for g in P.ALWAYS_JOBS.glob("*.json"):
        g.unlink()
    A.SILENT_S = 2
    quiet = A.enqueue("quiet job", "cpu", [PY, "-c", "import time; time.sleep(30)"], key="quiet")
    A.run_queue(post=QUIET, limit=1)
    s1 = state(quiet)
    check(s1["state"] == "queued" and "no progress line" in s1["result"], "a job silent past the limit is killed and queued again")
    A.run_queue(post=QUIET, limit=1)
    check(state(quiet)["state"] == "failed", "...and fails the second time")
    A.SILENT_S = SAVED_A["SILENT_S"]
    A.kill_tree, A.KILL_WAIT_S = (lambda pid: None), 1
    saved_playing, A.playing = A.playing, (lambda cmdlines=True: None)
    A.new_run()
    hung = A.enqueue("hung gpu job", "gpu", [PY, "-c", "import time; time.sleep(8)"], key="hung")
    (P.ALWAYS / "STOP").touch()                      # makes run_job kill it; the stubbed kill does nothing
    A.run_job(state(hung))
    (P.ALWAYS / "STOP").unlink()
    check(state(hung)["state"] == "failed" and "won't end" in state(hung)["result"] and A.HOLD["gpu_error"]
          and "reboot" in A.HOLD["gpu_error"]["error"], "a GPU job that won't die after a kill: GPU jobs held (reboot)")
    A.kill_tree, A.KILL_WAIT_S, A.playing = SAVED_A["kill_tree"], SAVED_A["KILL_WAIT_S"], saved_playing
    time.sleep(8)
    sw = {"on": True, "boot": A.boot_time(), "parent_pid": os.getpid(), "parent_start": A.proc_start(os.getpid())}
    A._write(A.switch_path(), sw)
    A.beat("waiting", why="Roblox is open", force=True)
    check(A.status_line() == "Learning: on, GPU error (GPU jobs held until you switch off and on)",
          f"heartbeat with a GPU hold: {A.status_line()!r}")
    A.HOLD["gpu_error"] = None
    A.beat("waiting", why="Roblox is open", force=True)
    check(A.status_line() == "Learning: on, waiting: Roblox is open", f"heartbeat waiting: {A.status_line()!r}")
    A._write(A.switch_path(), {"on": False, "off_reason": "switched off"})

for k, v in SAVED.items():
    setattr(P, k, v)
for k, v in SAVED_A.items():
    setattr(A, k, v)

print()
print(f"{len(FAILS)} failed" if FAILS else "ALL PASS")
sys.exit(1 if FAILS else 0)
