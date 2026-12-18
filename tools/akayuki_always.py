#!/usr/bin/env python3
"""
AKAYUKI always-on learning loop: the supervisor (docs/always_on_design.md section 1; milestone M2).

Watches for sessions you finish recording, queues the work they need (HUD reading, tag check, then
night school's steps one at a time) and runs every job as its own process, so a crash or a broken
GPU state dies with that process. Night school (akayuki_night.py) stays as it is: the jobs call its
steps with --step.

    python tools/akayuki_always.py --once          one sweep: queue what's new, run it, exit
    python tools/akayuki_always.py --once --force  ... night's steps run even if their inputs haven't changed
    python tools/akayuki_always.py --once --no-gpu CPU jobs only
    python tools/akayuki_always.py --watch         keep sweeping every 60 s until Ctrl+C or reports/always/STOP
    python tools/akayuki_always.py --status        the switch, the queue, what ran, untagged sessions
    python tools/akayuki_always.py --on            switch the loop on (= the launcher's "Always-on learning"
                                                   button): runs until --off / the button / reports/always/STOP;
                                                   closing the launcher doesn't stop it; a reboot leaves it off
    python tools/akayuki_always.py --off           switch it off: the running job is stopped and queued again

M5 (design 6): --on is a thin parent that runs the supervisor (--watch) as its child and restarts it
after a crash (3 crashes in an hour: switched off, tracebacks in the run report). The supervisor
writes heartbeat.json every 30 s, kills a job that prints nothing for 10 min (queued again once), holds
GPU jobs if a killed GPU job won't die (hung driver: reboot), keeps Windows awake only while a job runs,
checks free disk before every job and keeps its own folders under a 30 GB budget (never your footage),
moves completely unusable footage to data/unusable/ (deleted 14 days later unless you move it back),
and writes reports/always/morning_<date>.md at 07:30 and a run report at every switch-off.

GPU jobs (M3): one at a time under reports/always/gpu.lease. None starts, and a running one is killed
and queued again, while Roblox is open or running, the coach's window is open (checked every 5 s), or
a coach / bot / duel process or a whole night-school run of this project runs (command lines, every
15 s). A whole night run takes the same lease itself. The first CUDA error (exit 4, or CUDA words in a crashed GPU job's log) writes
reports/always/gpu_error.json and holds all GPU jobs for the rest of this run; CPU jobs carry on; the
next start of the supervisor clears it.

Safety: this file imports only the standard library and akayuki_paths. It never imports torch and
never sends input (t50 checks both). The supervisor is the only writer of reports/always/jobs/*.json;
a job reports through its exit code (0 done, 2 skipped: nothing new, 4 GPU error, other = failed)
and, if it writes one, debug/always/<job>/result.json.
Crash-resume: a job left "running" by a crash or reboot is marked interrupted and queued once more;
a second interruption marks it failed, so a crash never loops.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

POLL_S = 60                  # sweep interval in --watch
SETTLE_S = 600               # a legacy session file / video unchanged this long (and no coach running) is closed
LABELS_DEBOUNCE_S = 1800     # labels.json unchanged this long before a retrain (you may be mid-labelling)
MAX_INTERRUPTIONS = 1        # re-queued this many times after a crash / reboot, then failed
JOB_LIMIT_S = {"cpu": 3 * 3600, "gpu": 3 * 3600}   # killed and failed past this (a setting). The design's 30 min
                                                   # GPU limit needs resumable training chunks: not there yet
PLAY_CHECK_S = 5             # while a GPU job runs: look for Roblox / coach / bot this often (window, process names)
CMDLINE_CHECK_S = 15         # ... and for this project's coach / bot / duel processes this often (slower to read)
GPU_READING_AT_S = 60        # read nvidia-smi once per GPU job, this far into it (or at its end if shorter)
EXIT_DONE, EXIT_FAILED, EXIT_SKIPPED, EXIT_GPU = 0, 1, 2, 4
GPU_ERROR_WORDS = ("cuda", "cudnn", "cublas", "out of memory", "device-side", "nvml", "acceleratorerror")  # = night's
PLAY_PROCESSES = ("robloxplayerbeta.exe",)
PLAY_SCRIPTS = ("akayuki_coach", "akayuki_agent", "akayuki_duel")
PLAY_WINDOWS = {"Roblox": "Roblox is open", "AKAYUKI Coach": "the coach is open", "AKAYUKI HUD": "the coach is open"}
# Seen within PLAY_CHECK_S: Roblox, RobloxPlayerBeta.exe and the coach's windows. Seen within
# CMDLINE_CHECK_S: the bot, the duel tool, a windowless coach (--train-only from the launcher) and a
# night school run started by hand or by its 03:30 task (it takes the GPU lease itself too).

# night school's steps, in its order (akayuki_night.plan); kind = which slot runs it
NIGHT_CHAIN = [("Re-read sessions", "gpu"), ("BladeNet self-labelling", "gpu"), ("RangeNet (enemy distance)", "gpu"),
               ("BladeNet retraining", "gpu"), ("Re-read with the new BladeNet", "gpu"),
               ("Coach + sword model", "gpu"), ("Laptop bundle", "cpu")]
LABELS_CHAIN = [("BladeNet retraining", "gpu"), ("RangeNet (enemy distance)", "gpu")]
FORCE = False                # --force: night steps run even if their inputs haven't changed


def _now():
    return time.time()


def _stamp(t=None):
    return dt.datetime.fromtimestamp(_now() if t is None else t).strftime("%Y-%m-%d %H:%M:%S")


def _read(path, default=None):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# ------------------------------------------------------------------------ the machine
def boot_time():
    """when this PC last started (s since epoch, to 10 s): a job started before it ran before a reboot"""
    if sys.platform == "win32":
        import ctypes
        up = ctypes.windll.kernel32.GetTickCount64() / 1000.0
        return round((_now() - up) / 10) * 10
    try:
        for line in open("/proc/stat", encoding="ascii"):
            if line.startswith("btime"):
                return float(line.split()[1])
    except OSError:
        pass
    return 0.0


def pid_alive(pid):
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259               # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:                                                    # a zombie (exited, not yet reaped) is gone
        st = pathlib.Path(f"/proc/{int(pid)}/stat").read_text()
        return st.rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def proc_start(pid):
    """when process `pid` started (s since epoch), or None if it can't be read. With the pid this
    names one process: Windows reuses pids quickly, so a pid alone may be another program now."""
    if not pid:
        return None
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))
        if not h:
            return None
        c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
        ok = k.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut))
        k.CloseHandle(h)
        if not ok:
            return None
        ticks = (c.dwHighDateTime << 32) | c.dwLowDateTime          # 100 ns since 1601
        return ticks / 1e7 - 11644473600.0
    try:
        st = pathlib.Path(f"/proc/{int(pid)}/stat").read_text()
        ticks = int(st.rsplit(")", 1)[1].split()[19])
        return boot_time() + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


def same_process(pid, started):
    """pid is still the process that started at `started` (within 2 s)"""
    t = proc_start(pid)
    return pid_alive(pid) and t is not None and started is not None and abs(t - started) <= 2.0


def process_cmdlines():
    """command lines of running processes (best effort; [] if they can't be read)"""
    if sys.platform == "win32":
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"],
                               capture_output=True, text=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return [ln for ln in r.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            return []
    out = []
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            out.append((d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"))
        except OSError:
            pass
    return out


def coach_running():
    """a coach (it is still writing its session file) is running"""
    return any("akayuki_coach" in c for c in process_cmdlines())


def window_titles():
    """titles of visible top-level windows (Windows; empty elsewhere)"""
    if sys.platform != "win32":
        return set()
    try:
        import ctypes
        from ctypes import wintypes
        u = ctypes.windll.user32
        found = set()

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(h, _):
            if u.IsWindowVisible(h):
                b = ctypes.create_unicode_buffer(64)
                u.GetWindowTextW(h, b, 64)
                if b.value:
                    found.add(b.value)
            return True
        u.EnumWindows(cb, 0)
        return found
    except Exception:
        return set()


def roblox_window():
    """a window titled exactly "Roblox" exists (akayuki_vision.roblox_rect's rule, minimised included)"""
    return "Roblox" in window_titles()


def process_names():
    """lower-case executable names of running processes (fast; no command lines)"""
    if sys.platform == "win32":
        try:
            r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return {ln.split('","')[0].strip('"').lower() for ln in r.stdout.splitlines() if ln.startswith('"')}
        except (OSError, subprocess.SubprocessError):
            return set()
    out = set()
    for d in pathlib.Path("/proc").glob("[0-9]*"):
        try:
            out.add((d / "comm").read_text().strip().lower())
        except OSError:
            pass
    return out


_CMDLINE_CACHE = {"t": -1e9, "hit": None}


def playing(cmdlines=True):
    """-> why the GPU must be left alone right now (Roblox, the coach, the bot ...), or None (design 1.5)"""
    titles = window_titles()
    for t, why in PLAY_WINDOWS.items():
        if t in titles:
            return why
    if PLAY_PROCESSES[0] in process_names():
        return "Roblox is running"
    if cmdlines:
        now = time.monotonic()
        if now - _CMDLINE_CACHE["t"] >= CMDLINE_CHECK_S:
            hit = None
            for c in process_cmdlines():
                if "akayuki_always" in c:
                    continue
                for s in PLAY_SCRIPTS:
                    if s in c:
                        hit = s
                if "akayuki_night" in c and "--step" not in c and "--schedule" not in c:
                    hit = "night school"         # a whole night run (its own lease), not one of our steps
            _CMDLINE_CACHE.update(t=now, hit=hit)
        if _CMDLINE_CACHE["hit"]:
            h = _CMDLINE_CACHE["hit"]
            return "night school is running" if h == "night school" else f"{h.replace('akayuki_', 'the ')} is running"
    return None


def gpu_reading():
    """temperature (C) and power (W) from nvidia-smi, read by a plain process with no CUDA context"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        t, w = (x.strip() for x in r.stdout.strip().splitlines()[0].split(","))
        return {"temp_c": float(t), "power_w": float(w), "time": _stamp()}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


# ------------------------------------------------------------------- GPU lease / hold
def lease_path():
    return P.ALWAYS / "gpu.lease"


def take_lease(job_id):
    """exclusive GPU lease (O_EXCL) for this process; a stale one (holder gone, or from before a reboot)
    is taken over. -> True if held"""
    f = lease_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w") as h:
                h.write(json.dumps({"pid": os.getpid(), "pid_start": proc_start(os.getpid()), "job": job_id,
                                    "boot": boot_time(), "since": _stamp()}))
            return True
        except FileExistsError:
            old = _read(f, {}) or {}
            fresh = abs((old.get("boot") or 0) - boot_time()) <= 30
            if fresh and same_process(old.get("pid"), old.get("pid_start")):
                return False                      # really held by a live program
            f.unlink(missing_ok=True)             # stale: taken over
    return False


def release_lease():
    old = _read(lease_path(), {}) or {}
    if old.get("pid") == os.getpid():
        lease_path().unlink(missing_ok=True)


HOLD = {"gpu_error": None}       # this run's GPU-error hold (a fresh run = a new supervisor start clears it)


def gpu_error_path():
    return P.ALWAYS / "gpu_error.json"


def new_run():
    """a fresh run: the GPU-error hold of the last run is cleared (kept in gpu_error_history.jsonl)"""
    HOLD["gpu_error"] = None
    old = _read(gpu_error_path())
    if old:
        with open(P.ALWAYS / "gpu_error_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**old, "cleared": _stamp()}) + "\n")
        gpu_error_path().unlink(missing_ok=True)


def set_gpu_error(job, text):
    HOLD["gpu_error"] = {"time": _stamp(), "job": job["id"], "title": job["title"], "error": text[-2000:]}
    _write(gpu_error_path(), HOLD["gpu_error"])


def lab_python():
    """training runs on .venv-lab (CLAUDE.md); its python if it exists, else the one running this"""
    for p in (P.ROOT / ".venv-lab" / "Scripts" / "python.exe", P.ROOT / ".venv-lab" / "bin" / "python"):
        if p.exists():
            return str(p)
    return sys.executable


# ----------------------------------------------------------------------------- jobs
def jobs_dir():
    return P.ALWAYS_JOBS


def load_jobs():
    """-> [job dict] in queue order"""
    if not jobs_dir().exists():
        return []
    jobs = [_read(f) for f in sorted(jobs_dir().glob("*.json"))]
    return [j for j in jobs if j]


def save_job(job):
    _write(jobs_dir() / f"{job['id']}.json", job)


def _next_id(title):
    n = 1 + max([int(f.name[:6]) for f in jobs_dir().glob("*.json") if f.name[:6].isdigit()] or [0])
    slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:40]
    return f"{n:06d}_{slug}"


def enqueue(title, kind, cmd, key, deps=(), session=None, why=""):
    """queue a job; if one with the same key is still queued, mark it dirty instead (coalesce)"""
    for j in load_jobs():
        if j["key"] == key and j["state"] == "queued":
            j["dirty"] = True
            j.setdefault("why", []).append(why)
            save_job(j)
            return j
    jobs_dir().mkdir(parents=True, exist_ok=True)
    j = {"id": _next_id(title), "title": title, "kind": kind, "key": key, "cmd": list(cmd),
         "deps": list(deps), "session": session, "why": [why], "state": "queued", "queued": _stamp(),
         "attempt": 0, "interruptions": 0, "pid": None, "started": None, "boot": None, "history": []}
    save_job(j)
    return j


NIGHT_GATE = "v1"     # "v2": BladeNet / RangeNet steps use the promotion rule (akayuki_promote.py, M4)


def night_cmd(title, job_id):
    cmd = [lab_python(), str(HERE / "akayuki_night.py"), "--step", title,
           "--result", str(P.ALWAYS_STAGE / job_id / "result.json")]
    return cmd + (["--force"] if FORCE else []) + (["--gate", NIGHT_GATE] if NIGHT_GATE != "v1" else [])


def queue_chain(chain, why):
    """night steps one after another (each waits for the one before)"""
    prev = None
    out = []
    for title, kind in chain:
        jid = _next_id(title)
        j = enqueue(title, kind, night_cmd(title, jid), key=f"night:{title}",
                    deps=[prev] if prev else [], why=why)
        if j["id"] != jid:                     # coalesced into a queued one: its deps stay
            if prev and prev not in j["deps"]:
                j["deps"].append(prev)
                save_job(j)
        prev = j["id"]
        out.append(j)
    return out


# ------------------------------------------------------------------------- watcher
def sessions_file():
    return P.ALWAYS / "sessions.json"


def _settled(paths, now):
    try:
        return all(now - pathlib.Path(p).stat().st_mtime >= SETTLE_S for p in paths)
    except OSError:
        return False


def closed_sessions(now=None, coach=None):
    """-> {session id: {"kind": ..., "video": path or None, "files": [...]}} for sessions whose
    recording has ended (design 1.2). `coach`: whether a coach is running (None = look)."""
    now = _now() if now is None else now
    out = {}
    if P.SESSIONS.exists():
        for d in sorted(p for p in P.SESSIONS.iterdir() if p.is_dir()):        # recorder v2
            meta, states = d / "meta.json", d / "states.npz"
            busy = any(f.suffix in (".saving", ".tmp") or f.name.endswith((".saving", ".tmp")) for f in d.rglob("*"))
            if meta.exists() and states.exists() and not busy:
                out[d.name] = {"kind": "recorder_v2", "video": None, "files": [str(meta), str(states)]}
        legacy = sorted(P.SESSIONS.glob("session_*.npz"))
        if legacy:
            if coach is None:
                coach = coach_running()
            for f in legacy:
                if not coach and _settled([f], now):
                    out[f.stem] = {"kind": "legacy", "video": None, "files": [str(f)]}
    if P.VIDEO.exists():
        for pat, kind in (("session_*.mp4", "video"), ("raw_*.mkv", "raw")):
            for v in sorted(P.VIDEO.glob(pat)):
                t = v.with_suffix(".times.npy")
                if t.exists() and _settled([v, t], now):
                    e = out.setdefault(v.stem, {"kind": kind, "video": None, "files": []})
                    e["video"] = str(v)
                    e["files"] += [str(v), str(t)]
    return out


def _labels_fp():
    h = hashlib.sha1()
    newest = 0.0
    for f in (P.FRAMES / "labels.json", P.FRAMES / "labels_pseudo.json"):
        try:
            st = f.stat()
        except OSError:
            continue
        h.update(f"{f.name}|{st.st_size}|{st.st_mtime_ns}".encode())
        newest = max(newest, st.st_mtime)
    return h.hexdigest(), newest


def hud_cmd(video):
    return [lab_python(), str(HERE / "hud.py"), "read", str(video)]


def footage_cmd(video):
    """is the video Akayuki footage at all? Completely unusable ones are moved to data/unusable/ (design 6)"""
    return [lab_python(), str(HERE / "akayuki_footage.py"), "check", "--move", str(video)]


def task_cmd(task, *args):
    return [sys.executable, str(pathlib.Path(__file__).resolve()), "--task", task, *map(str, args)]


def scan(catchup=False, now=None, coach=None):
    """one watcher pass: queue the pipeline for each newly closed session, a retrain for changed
    labels, and (catchup) night's whole chain. -> list of what was queued (text)"""
    now = _now() if now is None else now
    st = _read(sessions_file(), {}) or {}
    seen = st.setdefault("sessions", {})
    queued = []
    new = {k: v for k, v in closed_sessions(now, coach).items() if k not in seen}
    for sid, info in new.items():
        jobs = [enqueue("Tag check", "cpu", task_cmd("tag_check", sid), key=f"tag:{sid}", session=sid,
                        why=f"new session {sid}")]
        if info["video"]:
            fc = enqueue("Footage check", "cpu", footage_cmd(info["video"]), key=f"footage:{sid}", session=sid,
                         why=f"new session {sid}")
            jobs += [fc, enqueue("HUD read", "cpu", hud_cmd(info["video"]), key=f"hud:{sid}", session=sid,
                                 deps=[fc["id"]], why=f"new session {sid}")]
        seen[sid] = {"kind": info["kind"], "found": _stamp(now), "jobs": [j["id"] for j in jobs]}
        queued.append(f"session {sid} ({info['kind']})")
    if new or catchup:
        why = "new session(s): " + ", ".join(new) if new else "switched on: catch-up sweep"
        chain = queue_chain(NIGHT_CHAIN, why)
        for sid in new:
            seen[sid]["jobs"] += [j["id"] for j in chain]
        queued.append("night chain (" + why + ")")
    fp, newest = _labels_fp()
    if fp != st.get("labels_fp") and newest and now - newest >= LABELS_DEBOUNCE_S:
        if st.get("labels_fp") is not None and not (new or catchup):
            queue_chain(LABELS_CHAIN, "labels changed")
            queued.append("retrain BladeNet, then RangeNet (labels changed)")
        st["labels_fp"] = fp
    _write(sessions_file(), st)
    return queued


# -------------------------------------------------------------------------- recovery
def kill_tree(pid):
    """end a job's process and its children (DataLoader workers ...). Jobs start in their own process
    group (POSIX) / are ended with taskkill /T (Windows). Only call it for a process you know is the
    job's (same_process), never for a bare pid that may have been reused."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    else:
        import signal
        try:
            os.killpg(int(pid), signal.SIGKILL)         # the job's own group (start_new_session)
        except OSError:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except OSError:
                pass
    for _ in range(50):
        if not pid_alive(pid):
            break
        time.sleep(0.1)


def recover(boot=None):
    """At supervisor start (it holds the lock, so no other supervisor watches any job): every job
    still marked running was left by a crash or a reboot. Its process, if still alive, is an orphan
    and is ended (outputs are staged, so that's safe). The job is queued once more; a second
    interruption marks it failed. -> list of notes"""
    boot = boot_time() if boot is None else boot
    notes = []
    for j in load_jobs():
        if j["state"] != "running":
            continue
        rebooted = j.get("boot") is not None and abs(j["boot"] - boot) > 30
        if not rebooted and same_process(j.get("pid"), j.get("pid_start")):
            kill_tree(j["pid"])               # still the job's own process (not a reused pid): end it
        j["interruptions"] = j.get("interruptions", 0) + 1
        what = "reboot during " + ("GPU job" if j["kind"] == "gpu" else "job") if rebooted else "supervisor or job crashed"
        j["history"].append({"time": _stamp(), "event": "interrupted", "why": what})
        if j["interruptions"] > MAX_INTERRUPTIONS:
            j["state"], j["result"] = "failed", f"interrupted {j['interruptions']} times ({what}): not retried"
        else:
            j["state"] = "queued"
        j["pid"] = None
        save_job(j)
        notes.append(f"{j['id']}: {what} -> {j['state']}")
    return notes


# --------------------------------------------------------------------------- running
def _runnable(jobs, allow_gpu, gpu_block=None):
    """next job that may start. gpu_block: why GPU jobs can't start now (playing, GPU error) or None"""
    by_id = {j["id"]: j for j in jobs}
    for j in jobs:
        if j["state"] != "queued" or (j["kind"] == "gpu" and (not allow_gpu or gpu_block)):
            continue
        deps = [by_id.get(d) for d in j["deps"]]
        if any(d is not None and d["state"] == "failed" for d in deps):
            j["state"], j["result"] = "failed", "a job it waits for failed"
            save_job(j)
            continue
        if all(d is None or d["state"] == "done" for d in deps):
            return j
    return None


def _skip_by_inputs(j):
    """CPU jobs whose output is already newer than their input are done without running"""
    if j["title"] == "HUD read":
        v = pathlib.Path(j["cmd"][-1])
        out = v.with_suffix(".hud.npz")
        try:
            return out.exists() and out.stat().st_mtime >= v.stat().st_mtime
        except OSError:
            return False
    return False


def run_job(j, boot=None):
    """run one job to its end as a subprocess; the supervisor records the state"""
    boot = boot_time() if boot is None else boot
    stage = P.ALWAYS_STAGE / j["id"]
    stage.mkdir(parents=True, exist_ok=True)
    if _skip_by_inputs(j):
        j.update(state="done", result="skipped: output already up to date", ended=_stamp())
        save_job(j)
        return j
    if j["title"] in ("HUD read", "Footage check") and not pathlib.Path(j["cmd"][-1]).exists():
        j.update(state="done", result="skipped: video no longer there (moved to data/unusable?)", ended=_stamp())
        save_job(j)
        return j
    if j["title"] == "HUD read" and P.is_lfs_pointer(pathlib.Path(j["cmd"][-1])):
        j.update(state="failed", result="video not downloaded (Git LFS pointer): git lfs pull it first",
                 ended=_stamp())
        save_job(j)
        return j
    P.ALWAYS_LOGS.mkdir(parents=True, exist_ok=True)
    log = P.ALWAYS_LOGS / f"{j['id']}.log"
    env = dict(os.environ, AKAYUKI_JOB=j["id"], PYTHONIOENCODING="utf-8")
    t0 = _now()
    with open(log, "a", encoding="utf-8") as lf:
        lf.write(f"== {_stamp()} {' '.join(j['cmd'])}\n")
        lf.flush()
        proc = subprocess.Popen(j["cmd"], stdout=lf, stderr=subprocess.STDOUT, cwd=str(P.ROOT), env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                start_new_session=(sys.platform != "win32"))
        j.update(state="running", pid=proc.pid, pid_start=proc_start(proc.pid), started=_stamp(t0), boot=boot,
                 attempt=j.get("attempt", 0) + 1)
        save_job(j)
        gpu = j["kind"] == "gpu"
        timed_out, yielded, stopped, silent, hung = False, None, None, False, False
        read_at, play_at = t0 + GPU_READING_AT_S, t0 + PLAY_CHECK_S
        last_size, last_change = -1, t0
        keep_awake(True)
        try:
            while True:
                try:
                    code = proc.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = _now()
                beat("running", job=j)
                try:
                    size = log.stat().st_size
                except OSError:
                    size = last_size
                if size != last_size:
                    last_size, last_change = size, now
                if now - t0 > JOB_LIMIT_S[j["kind"]]:
                    timed_out = True
                elif now - last_change > SILENT_S:
                    silent = True                  # no progress line for SILENT_S: stuck (watchdog, design 6)
                elif gpu and now >= play_at:
                    play_at = now + PLAY_CHECK_S
                    yielded = playing()
                    if not yielded and now >= read_at and "gpu_reading" not in j:
                        j["gpu_reading"] = gpu_reading()
                stopped = stop_reason()
                if timed_out or silent or yielded or stopped:
                    kill_tree(proc.pid)            # the job and its children (outputs are staged: safe)
                    try:
                        code = proc.wait(timeout=KILL_WAIT_S)
                    except subprocess.TimeoutExpired:
                        hung, code = True, None    # won't die: on a GPU job, a hung driver
                    break
        finally:
            keep_awake(False)
        if gpu and "gpu_reading" not in j and not hung:
            j["gpu_reading"] = gpu_reading()
    if hung:
        msg = f"won't end after a kill ({KILL_WAIT_S} s)" + (": the GPU driver may be hung, reboot the PC" if gpu else "")
        if gpu:
            j["gpu_error"] = True
            set_gpu_error(j, msg)
        j.update(state="failed", result=msg, pid=None, ended=_stamp())
        j["history"].append({"time": _stamp(), "event": "hung"})
        save_job(j)
        return j
    if silent and not (yielded or stopped):
        j["silent"] = j.get("silent", 0) + 1
        again = j["silent"] <= MAX_INTERRUPTIONS
        j.update(state="queued" if again else "failed", pid=None, ended=None if again else _stamp(),
                 result=f"killed: no progress line for {SILENT_S // 60} min" + (" (queued again)" if again else ""))
        j["history"].append({"time": _stamp(), "event": "silent"})
        save_job(j)
        return j
    if stopped and not timed_out and code not in (EXIT_DONE, EXIT_SKIPPED):
        minutes = round((_now() - t0) / 60, 2)
        j.update(state="queued", result=f"stopped: {stopped} (killed after {minutes:.1f} min, queued again)",
                 pid=None, code=None)
        j["history"].append({"time": _stamp(), "event": "stopped", "why": stopped})
        save_job(j)
        note_stopped(j, stopped)
        return j
    res = _read(stage / "result.json") or {}
    minutes = round((_now() - t0) / 60, 2)
    if yielded:
        why = yielded
        j.update(state="queued", result=f"yielded: {why} (killed after {minutes:.1f} min, queued again)",
                 pid=None, code=None, yielded=j.get("yielded", 0) + 1)
        j["history"].append({"time": _stamp(), "event": "yielded", "why": why})
        save_job(j)
        return j
    if timed_out:
        lim = JOB_LIMIT_S[j["kind"]]
        state, msg = "failed", "killed: over its " + (f"{lim / 60:.0f} min" if lim >= 60 else f"{lim:g} s") + " limit"
    elif code == EXIT_DONE:
        state, msg = "done", res.get("msg", "done")
    elif code == EXIT_SKIPPED:
        state, msg = "done", res.get("msg", "skipped: nothing new")
    else:
        state, msg = "failed", res.get("msg") or f"exit code {code} (see {log.relative_to(P.ROOT).as_posix()})"
        try:          # the error line a crash ends with (not the whole traceback: its file paths say "cuda" too)
            lines = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            last = lines[-1] if lines else ""
        except OSError:
            last = ""
        if code == EXIT_GPU or (gpu and any(w in last.lower() for w in GPU_ERROR_WORDS)):
            j["gpu_error"] = True
            set_gpu_error(j, res.get("msg") or last)
    j.update(state=state, result=msg, code=code, minutes=minutes, pid=None, ended=_stamp())
    j["history"].append({"time": _stamp(), "event": state, "code": code})
    save_job(j)
    return j


def run_queue(allow_gpu=False, post=print, limit=None):
    """run runnable jobs one at a time until none is left (or `limit` ran)"""
    n = 0
    boot = boot_time()
    told = set()
    while limit is None or n < limit:
        why = stop_reason()
        if why:
            post(f"{why}: stopping")
            break
        block = None
        if HOLD["gpu_error"]:
            block = f"GPU error in {HOLD['gpu_error']['title']}: GPU jobs held until the loop is switched off and on"
        elif allow_gpu:
            block = playing()
        if not any(q["state"] == "queued" for q in load_jobs()):
            break
        ok, disk_msg = disk_ok(post)
        if not ok:
            beat("waiting", why=disk_msg)
            if disk_msg not in told:
                post("Jobs waiting: " + disk_msg)
                told.add(disk_msg)
            break
        j = _runnable(load_jobs(), allow_gpu, block)
        if j is None:
            if block:
                beat("waiting", why=block)
            if block and block not in told and any(q["state"] == "queued" and q["kind"] == "gpu" for q in load_jobs()):
                post(f"GPU jobs waiting: {block}")
                told.add(block)
            break
        lease = j["kind"] == "gpu"
        if lease and not take_lease(j["id"]):
            post("GPU jobs waiting: another program holds the GPU lease")
            break
        try:
            post(f"== {j['id']} ({j['kind']}): {j['title']}")
            j = run_job(j, boot)
            post(f"   -> {j['state']}: {j['result']}")
        finally:
            if lease:
                release_lease()
        n += 1
    return n


# ---------------------------------------------------------------------------- tasks
def task_tag_check(sid):
    """is the session tagged with game version and control mode (CLAUDE.md)? writes result.json"""
    meta = {}
    for f in (P.SESSIONS / sid / "meta.json", P.VIDEO / f"{sid}.meta.json"):    # recorder v2, raw recording
        if f.exists():
            meta = _read(f, {}) or {}
            break
    else:
        meta = ((_read(P.LEGACY_META, {}) or {}).get("sessions", {}) or {}).get(sid, {}) or {}
    missing = [k for k in ("game_version", "control_mode") if not meta.get(k)]
    msg = ("tagged: game " + str(meta.get("game_version")) + ", " + str(meta.get("control_mode"))
           if not missing else "UNTAGGED (missing " + ", ".join(missing) + "): tag it; from M7 untagged "
           "sessions are held out of training (not enforced yet)")
    job = os.environ.get("AKAYUKI_JOB")
    if job:
        _write(P.ALWAYS_STAGE / job / "result.json", {"title": "Tag check", "msg": msg, "untagged": bool(missing)})
    print(msg)
    return EXIT_DONE


# ------------------------------------------------------- M5: the switch, heartbeat, watchdog (design 6)
HEARTBEAT_S = 30             # heartbeat.json at least this often while the supervisor runs
SILENT_S = 600               # a job that prints nothing for this long is killed and queued again
KILL_WAIT_S = 30             # a killed job still alive after this: hung (a GPU job: driver hung, GPU held)
MAX_CRASHES = 3              # supervisor crashes within CRASH_WINDOW_S before the switch shows off
CRASH_WINDOW_S = 3600
RESTART_PAUSE_S = 5          # the --on parent waits this long before restarting a crashed supervisor
SUP_LOG_MAX = 10 * 1024 ** 2  # supervisor.log is rotated (to supervisor.log.1) past this, at each (re)start
LOG_DAYS = 30                # job logs older than this are removed
CHILD = False                # this supervisor runs under --on: switching off stops it
CHILD_CMD = None             # (tests) the command the --on parent runs as its supervisor


def switch_path():
    return P.ALWAYS / "switch.json"


def heartbeat_path():
    return P.ALWAYS / "heartbeat.json"


def stopped_path():
    return P.ALWAYS / "stopped.json"


def supervisor_log():
    return P.ALWAYS / "supervisor.log"


def read_switch():
    return _read(switch_path(), {}) or {}


def switch_state():
    """the switch as the launcher shows it -> {"on": bool, "label": text, ...switch.json}. On only if
    switch.json says on, it was switched on since this boot, and its --on parent is still running."""
    s = read_switch()
    if not s.get("on"):
        why = s.get("off_reason")
        label = "off" + (f": {why}" if why and why not in ("switched off", "STOP file") else "")
        return {**s, "on": False, "label": label}
    if abs((s.get("boot") or 0) - boot_time()) > 30:
        return {**s, "on": False, "was_on_at_reboot": True,
                "label": "off: was on when the PC restarted, press to resume"}
    if s.get("parent_pid") and not same_process(s.get("parent_pid"), s.get("parent_start")):
        return {**s, "on": False, "stopped_unexpectedly": True,
                "label": "off: the loop stopped unexpectedly (see reports/always/supervisor.log)"}
    return {**s, "on": True, "label": "on"}


def stop_reason():
    """why the supervisor must stop now: the STOP file, or (under --on) the switch is off"""
    if (P.ALWAYS / "STOP").exists():
        return "STOP file"
    if CHILD and not read_switch().get("on"):
        return "switched off"
    return None


_BEAT = {"t": 0.0, "key": None}


def beat(state, job=None, why=None, force=False):
    """heartbeat.json: what the supervisor is doing (written on a change, else every HEARTBEAT_S)"""
    key = (state, job["id"] if job else None, why)
    now = _now()
    if not force and key == _BEAT["key"] and now - _BEAT["t"] < HEARTBEAT_S:
        return
    _BEAT.update(t=now, key=key)
    hb = {"time": _stamp(now), "t": now, "pid": os.getpid(), "state": state, "why": why,
          "gpu_error": bool(HOLD["gpu_error"])}
    if job:
        hb.update(job=job["title"], kind=job["kind"], job_id=job["id"], job_started=job.get("started"),
                  job_t0=job.get("_t0"))
    try:
        _write(heartbeat_path(), hb)
    except OSError:
        pass


def status_line():
    """the launcher's one line: "Learning: on (GPU job: BladeNet retraining, 12 min)", "on, waiting:
    Roblox is open", "on, GPU error", "off", "off: was on when the PC restarted, press to resume" ..."""
    st = switch_state()
    if not st["on"]:
        return "Learning: " + st["label"]
    hb = _read(heartbeat_path(), {}) or {}
    if not hb or _now() - (hb.get("t") or 0) > 3 * HEARTBEAT_S:
        return "Learning: on (starting)"
    if hb.get("gpu_error"):
        return "Learning: on, GPU error (GPU jobs held until you switch off and on)"
    if hb.get("state") == "running":
        try:
            mins = (_now() - dt.datetime.strptime(hb.get("job_started") or "", "%Y-%m-%d %H:%M:%S").timestamp()) / 60
        except ValueError:
            mins = 0
        return f"Learning: on ({'GPU' if hb.get('kind') == 'gpu' else 'CPU'} job: {hb.get('job')}, {mins:.0f} min)"
    if hb.get("state") == "waiting":
        return f"Learning: on, waiting: {hb.get('why')}"
    return "Learning: on, idle (nothing new to learn from)"


def note_stopped(job, why):
    """a job killed by switching off: the next switch-on reports it (it is already queued again)"""
    lst = _read(stopped_path(), []) or []
    lst.append({"id": job["id"], "title": job["title"], "why": why, "time": _stamp()})
    _write(stopped_path(), lst)


def keep_awake(on):
    """while a job runs, Windows doesn't sleep (the display may still turn off); released when idle"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001  (never stop a job over this)
        pass


def _rotate(path, limit=SUP_LOG_MAX):
    try:
        if path.stat().st_size > limit:
            os.replace(path, path.with_name(path.name + ".1"))
    except OSError:
        pass


def free_gb(path=None):
    try:
        return shutil.disk_usage(path or P.ROOT).free / 1e9
    except OSError:
        return float("inf")


def run_on(post=print):
    """--on: the thin parent. Writes switch.json, runs the supervisor as its child and restarts it if it
    crashes (at most MAX_CRASHES times in CRASH_WINDOW_S; then the switch shows off). Ends when the
    switch goes off (button, --off, STOP file). Imports nothing but the standard library."""
    st = switch_state()
    if st["on"]:
        post(f"The always-on loop is already on (since {st.get('since')}).")
        return 0
    P.ALWAYS.mkdir(parents=True, exist_ok=True)
    (P.ALWAYS / "STOP").unlink(missing_ok=True)          # pressing on overrides an old STOP file
    stopped = _read(stopped_path(), []) or []
    stopped_path().unlink(missing_ok=True)
    sw = {"on": True, "since": _stamp(), "t0": _now(), "boot": boot_time(), "parent_pid": os.getpid(),
          "parent_start": proc_start(os.getpid()), "crashes": [], "disk_start_gb": round(free_gb(), 1),
          "resumed": stopped, "was_on_at_reboot": bool(st.get("was_on_at_reboot"))}
    _write(switch_path(), sw)
    post("Always-on learning: ON." + (f" Queued again after the last switch-off: "
                                      + ", ".join(f"{x['title']} ({x['id']})" for x in stopped) if stopped else ""))
    crashes = []
    while True:
        _rotate(supervisor_log())
        cmd = CHILD_CMD or [sys.executable, str(pathlib.Path(__file__).resolve()), "--watch", "--child"]
        with open(supervisor_log(), "a", encoding="utf-8") as lf:
            lf.write(f"== {_stamp()} supervisor start\n")
            lf.flush()
            child = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(P.ROOT),
                                     env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            sw = read_switch()
            if sw.get("on"):
                sw.update(child_pid=child.pid, child_start=proc_start(child.pid))
                _write(switch_path(), sw)
            while True:
                try:
                    code = child.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if not read_switch().get("on"):
                    try:                                   # it stops by itself within a few seconds
                        code = child.wait(timeout=KILL_WAIT_S)
                    except subprocess.TimeoutExpired:
                        kill_tree(child.pid)
                        code = child.wait()
                    break
        sw = read_switch()
        if not sw.get("on") or code == 0:
            break
        now = _now()
        crashes = [c for c in crashes if now - c["t"] < CRASH_WINDOW_S]
        try:
            tail = supervisor_log().read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        except OSError:
            tail = []
        crashes.append({"t": now, "time": _stamp(now), "code": code, "tail": tail})
        sw["crashes"] = sw.get("crashes", []) + [crashes[-1]]
        if len(crashes) >= MAX_CRASHES:
            sw.update(on=False, off_reason=f"crashed {MAX_CRASHES} times in an hour", off_at=_stamp())
            _write(switch_path(), sw)
            post(f"The supervisor crashed {MAX_CRASHES} times in an hour: switched off (see the run report).")
            break
        _write(switch_path(), sw)
        post(f"The supervisor stopped (exit {code}): restarting it in {RESTART_PAUSE_S} s")
        time.sleep(RESTART_PAUSE_S)
    sw = read_switch()
    if sw.get("on"):                                       # ended cleanly but still marked on (STOP file)
        sw.update(on=False, off_reason=sw.get("off_reason") or "STOP file", off_at=_stamp())
        _write(switch_path(), sw)
    try:
        f = write_report("run", since=sw.get("t0"), switch=sw)
        post(f"Run report: {f.relative_to(P.ROOT).as_posix()}")
    except Exception as e:  # noqa: BLE001
        post(f"(run report failed: {e!r})")
    return 0


def run_off(why="switched off", post=print, wait=10.0):
    """--off: the switch goes off; the supervisor stops its job (queued again) within a few seconds"""
    sw = read_switch()
    if not sw.get("on"):
        post("The always-on loop is already off.")
        return 0
    sw.update(on=False, off_reason=why, off_at=_stamp())
    _write(switch_path(), sw)
    t_end = _now() + wait
    while _now() < t_end and sw.get("parent_pid") and same_process(sw.get("parent_pid"), sw.get("parent_start")):
        time.sleep(0.2)
    post("Always-on learning: OFF.")
    return 0


def launch_on(python=None, cmd=None):
    """the launcher's button: start `--on` as its own process (it outlives the launcher). -> Popen"""
    cmd = cmd or [python or lab_python(), str(pathlib.Path(__file__).resolve()), "--on"]
    P.ALWAYS.mkdir(parents=True, exist_ok=True)
    kw = {"cwd": str(P.ROOT), "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if sys.platform == "win32":
        kw["creationflags"] = 0x00000008 | 0x00000200 | 0x08000000   # DETACHED, NEW_PROCESS_GROUP, NO_WINDOW
    else:
        kw["start_new_session"] = True
    return subprocess.Popen(cmd, **kw)


def toggle(python=None):
    """the launcher's button press: on -> off, off -> on. -> the new state ("on" / "off")"""
    if switch_state()["on"]:
        run_off(post=lambda *a: None, wait=0)
        return "off"
    launch_on(python)
    return "on"


# ------------------------------------------------------------------- M5: disk rules (design 6)
MIN_FREE_GB = 10.0           # before every job (night school's default)
BUDGET_GB = 30.0             # the loop's own folders in total (a setting)
KEEP_REJECTED = 5            # = akayuki_promote.KEEP_REJECTED
KEEP_BACKUPS = 5             # = akayuki_night.KEEP_BACKUPS
UNUSABLE_DAYS = 14


def frame_cache():
    return P.DEBUG / "frame_cache"


def _size(path):
    path = pathlib.Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    if path.exists():
        for f in path.rglob("*"):
            try:
                if f.is_file():
                    total += f.stat().st_size
            except OSError:
                pass
    return total


def _versions_root():
    """= akayuki_promote.versions_root (this file imports no project module but akayuki_paths)"""
    if P.PACK_DIR is not None and P.PACK.get("locked", True):
        return P.PACK_DIR / "mine"
    return P.MODELS


def _rejected_weights():
    """[(folder, [weight files])] of rejected challengers, newest last, per model name"""
    root = _versions_root()
    ch = _read(root / "champions.json", {}) or {}
    used = set()
    for c in ch.values():
        used |= {c.get("version")} | set(c.get("previous", []))
    groups = {}
    if root.exists():
        for d in root.iterdir():
            m = re.fullmatch(r"(.+)_v(\d+)", d.name)
            if not (m and d.is_dir()) or d.name in used:
                continue
            if (_read(d / "metrics.json", {}) or {}).get("decision") != "keep":
                continue
            w = [f for f in d.iterdir() if f.suffix in (".pt", ".onnx")]
            groups.setdefault(m.group(1), []).append((int(m.group(2)), d, w))
    return {k: [(d, w) for _, d, w in sorted(v)] for k, v in groups.items()}


def _backup_groups():
    """backups/models/<name>_YYYYmmdd_HHMM<suffix> by model, oldest first (damaged copies not included)"""
    folder = P.BACKUPS / "models"
    groups = {}
    if folder.exists():
        for f in folder.iterdir():
            m = re.fullmatch(r"(.+)_(\d{8}_\d{4})(\.[^.]+)", f.name)
            if m and "_damaged_" not in f.name and f.is_file():
                groups.setdefault((m.group(1), m.group(3)), []).append(f)
    return {k: sorted(v) for k, v in groups.items()}


def loop_usage():
    """bytes per part of the loop's own budget (design 6). Your footage is not part of it."""
    jobs = {j["id"]: j for j in load_jobs()}
    stage = sum(_size(d) for d in P.ALWAYS_STAGE.glob("*")) if P.ALWAYS_STAGE.exists() else 0
    return {"frame cache": _size(frame_cache()),
            "job staging": stage,
            "self-labelled frames": sum(f.stat().st_size for f in P.FRAMES.glob("self_*") if f.is_file())
            if P.FRAMES.exists() else 0,
            "rejected challengers": sum(_size(f) for v in _rejected_weights().values() for _, w in v for f in w),
            "model backups": sum(f.stat().st_size for v in _backup_groups().values() for f in v),
            "_jobs": len(jobs)}


def prune_budget(budget_gb=None, post=print):
    """over the budget: prune in the design's order (frame cache, staging of finished jobs, rejected
    weights beyond KEEP_REJECTED, backups beyond KEEP_BACKUPS) until under it. Never footage, never
    labels, never a champion. -> [notes]"""
    budget = (BUDGET_GB if budget_gb is None else budget_gb) * 1e9

    def total():
        u = loop_usage()
        return sum(v for k, v in u.items() if not k.startswith("_"))
    notes = []
    if total() <= budget:
        return notes
    if frame_cache().exists():
        n = _size(frame_cache())
        shutil.rmtree(frame_cache(), ignore_errors=True)
        notes.append(f"frame cache ({n / 1e9:.1f} GB)")
    if total() > budget and P.ALWAYS_STAGE.exists():
        states = {j["id"]: j["state"] for j in load_jobs()}
        freed = 0
        for d in sorted(P.ALWAYS_STAGE.iterdir()):
            if d.is_dir() and states.get(d.name) in ("done", "failed", None):
                for f in d.rglob("*"):
                    if f.is_file() and f.name != "result.json":      # the result stays (status reads it)
                        freed += f.stat().st_size
                        f.unlink()
        notes.append(f"staging of finished jobs ({freed / 1e9:.1f} GB)")
    if total() > budget:
        freed = 0
        for name, lst in _rejected_weights().items():
            for d, w in lst[:-KEEP_REJECTED] if KEEP_REJECTED else lst:
                for f in w:
                    freed += f.stat().st_size
                    f.unlink()
        notes.append(f"rejected challengers' weights beyond the newest {KEEP_REJECTED} ({freed / 1e9:.1f} GB)")
    if total() > budget:
        freed = 0
        for lst in _backup_groups().values():
            for f in lst[:-KEEP_BACKUPS]:
                freed += f.stat().st_size
                f.unlink()
        notes.append(f"model backups beyond the newest {KEEP_BACKUPS} each ({freed / 1e9:.1f} GB)")
    for n in notes:
        post("Disk budget: pruned " + n)
    return notes


def disk_ok(post=print):
    """before every job: enough free space? Prunes the loop's own folders if over budget or short.
    -> (ok, message)"""
    if free_gb() >= MIN_FREE_GB and sum(v for k, v in loop_usage().items() if not k.startswith("_")) <= BUDGET_GB * 1e9:
        return True, ""
    prune_budget(0 if free_gb() < MIN_FREE_GB else None, post)
    gb = free_gb()
    if gb >= MIN_FREE_GB:
        return True, ""
    u = loop_usage()
    big = ", ".join(f"{k} {v / 1e9:.1f} GB" for k, v in sorted(u.items(), key=lambda kv: -kv[1]) if not k.startswith("_"))
    return False, (f"disk short: {gb:.1f} GB free (jobs need {MIN_FREE_GB:.0f} GB). The loop's own folders: {big}. "
                   "Your footage is never deleted for space")


def unusable_registry():
    return P.UNUSABLE / "unusable.json"


def purge_unusable(now=None, post=print):
    """footage moved to data/unusable/ is deleted UNUSABLE_DAYS after the move, unless you moved it
    back (then it is just forgotten). Only the video and its .times.npy. -> [notes]"""
    reg = _read(unusable_registry(), {}) or {}
    if not reg:
        return []
    now = _now() if now is None else now
    notes, changed = [], False
    for name, e in list(reg.items()):
        f = P.UNUSABLE / name
        if e.get("deleted"):
            continue
        if not f.exists():
            del reg[name]
            changed = True
            notes.append(f"{name}: no longer in data/unusable (moved back?): forgotten")
            continue
        if now >= e.get("delete_after_t", float("inf")):
            for g in (f, f.with_suffix(".times.npy")):
                g.unlink(missing_ok=True)
            e.update(deleted=_stamp(now))
            changed = True
            notes.append(f"{name}: deleted ({UNUSABLE_DAYS} days after it was moved: {e.get('reason')})")
    if changed:
        _write(unusable_registry(), reg)
    for n in notes:
        post("Unusable footage: " + n)
    return notes


def prune_logs(now=None):
    now = _now() if now is None else now
    n = 0
    if P.ALWAYS_LOGS.exists():
        for f in P.ALWAYS_LOGS.glob("*.log"):
            try:
                if now - f.stat().st_mtime > LOG_DAYS * 86400:
                    f.unlink()
                    n += 1
            except OSError:
                pass
    return n


# ------------------------------------------------------------------ M5: reports (design 6)
MORNING_AT = (7, 30)
REPORT_SECTIONS = ("Jobs", "Promotions and rejections", "Rollbacks", "GPU", "Disk", "Sessions",
                   "Pseudo-label precision", "Review queue", "Unusable footage")


def _t(stamp):
    try:
        return dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError):
        return None


def write_report(kind, since=None, until=None, switch=None):
    """reports/always/morning_<date>.md or run_<date>_<time>.md: what the loop did since `since`
    (design 6). Every section is always there, saying "none" or "not built yet" when empty."""
    until = _now() if until is None else until
    since = until - 86400 if since is None else since
    sw = read_switch() if switch is None else switch

    def inside(stamp):
        t = _t(stamp)
        return t is not None and since <= t <= until
    jobs = load_jobs()
    L = [f"# Always-on learning: {'morning report' if kind == 'morning' else 'run report'} "
         f"{dt.datetime.fromtimestamp(until):%Y-%m-%d %H:%M}",
         "", f"Covers {_stamp(since)} to {_stamp(until)}."
         + (f" Switched off: {sw.get('off_reason')}." if kind == "run" and sw.get("off_reason") else ""), ""]
    # jobs
    from collections import Counter
    ev = Counter()
    mins = Counter()
    lines = []
    for j in jobs:
        for h in j.get("history", []):
            if inside(h.get("time")):
                e = h.get("event")
                e = "skipped" if e == "done" and str(j.get("result", "")).startswith("skipped") else e
                ev[e] += 1
                if e in ("done", "skipped", "failed"):
                    mins[e] += j.get("minutes") or 0
                    lines.append(f"- {j['title']}" + (f" ({j['session']})" if j.get("session") else "")
                                 + f": {e}, {j.get('minutes') or 0:.1f} min. {j.get('result') or ''}")
    L += ["## Jobs", ""]
    L.append(", ".join(f"{k} {ev[k]}" + (f" ({mins[k]:.0f} min)" if mins[k] else "")
                       for k in ("done", "skipped", "failed", "yielded", "stopped", "silent", "interrupted")
                       if ev[k]) or "none")
    L += lines[-40:] + [""]
    # promotions
    hist = []
    try:
        for ln in (P.ALWAYS / "metrics_history.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                h = json.loads(ln)
            except ValueError:
                continue
            if inside(h.get("time")):
                hist.append(h)
    except OSError:
        pass
    L += ["## Promotions and rejections", ""]
    pr = [h for h in hist if h.get("role") in ("challenger", "baseline", "decision", "experiment")]
    L += [f"- {h.get('model')} {h.get('version') or ''}: {h.get('decision')}, {h.get('metric')} "
          + (f"{h['value']:.3f}" if isinstance(h.get("value"), (int, float)) else "-")
          + (f" (95 % CI of the gain {h['ci_low']:+.3f}..{h['ci_high']:+.3f})" if h.get("ci_low") is not None else "")
          + (f", n {h['n']}" if h.get("n") is not None else "") for h in pr] or ["none"]
    L += ["", "## Rollbacks", ""]
    L += [f"- {h.get('model')}: back to {h.get('version')} ({h.get('why')})" for h in hist
          if h.get("decision") == "rollback"] or ["none"]
    # GPU
    L += ["", "## GPU", ""]
    errs = []
    cur = _read(gpu_error_path())
    if cur and inside(cur.get("time")):
        errs.append(cur)
    try:
        for ln in (P.ALWAYS / "gpu_error_history.jsonl").read_text(encoding="utf-8").splitlines():
            e = json.loads(ln)
            if inside(e.get("time")):
                errs.append(e)
    except (OSError, ValueError):
        pass
    L += [f"- GPU error in {e.get('title')} at {e.get('time')}: {str(e.get('error'))[-200:]}" for e in errs] \
        or ["- no GPU errors"]
    reads = [j["gpu_reading"] for j in jobs if j.get("gpu_reading") and inside(j["gpu_reading"].get("time"))]
    if reads:
        L.append(f"- peak {max(r['temp_c'] for r in reads):.0f} C, {max(r['power_w'] for r in reads):.0f} W "
                 f"({len(reads)} readings)")
    else:
        L.append("- no nvidia-smi readings")
    rb = [j for j in jobs for h in j.get("history", []) if inside(h.get("time")) and "reboot during GPU" in str(h.get("why"))]
    L.append(f"- reboot during a GPU job: {', '.join(j['title'] for j in rb)}" if rb else "- no reboot during a GPU job")
    # disk
    L += ["", "## Disk", ""]
    L.append(f"- free at the start: {sw.get('disk_start_gb', '?')} GB; now: {free_gb():.1f} GB")
    u = loop_usage()
    L.append("- the loop's own folders: " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in u.items()
                                                      if not k.startswith("_")) + f" (budget {BUDGET_GB:.0f} GB)")
    # sessions
    L += ["", "## Sessions", ""]
    ss = (_read(sessions_file(), {}) or {}).get("sessions", {})
    got = [k for k, v in ss.items() if inside(v.get("found"))]
    L.append("- processed: " + (", ".join(got) if got else "none new"))
    unt = []
    for j in jobs:
        if j["title"] == "Tag check" and j["state"] == "done":
            if (_read(P.ALWAYS_STAGE / j["id"] / "result.json", {}) or {}).get("untagged"):
                unt.append(j["session"])
    L.append("- untagged (please tag in legacy_meta.json / meta.json): " + (", ".join(sorted(set(unt))) or "none"))
    L.append("- drift alarms: none (drift checks come with M7)")
    L += ["", "## Pseudo-label precision", "", "not measured yet (the audits come with M8)"]
    L += ["", "## Review queue", "", "not built yet (M11)"]
    L += ["", "## Unusable footage", ""]
    reg = _read(unusable_registry(), {}) or {}
    L += [f"- {n}: moved {e.get('moved')} ({e.get('reason')}); "
          + (f"deleted {e['deleted']}" if e.get("deleted") else f"will be deleted on {e.get('delete_after')} "
             "unless you move it back") for n, e in sorted(reg.items())] or ["none"]
    if kind == "run":
        if sw.get("resumed"):
            L += ["", "Queued again at switch-on (stopped by the switch-off before): "
                  + ", ".join(f"{x['title']} ({x['id']})" for x in sw["resumed"])]
        if sw.get("crashes"):
            L += ["", "## Supervisor crashes", ""]
            for c in sw["crashes"]:
                L += [f"- {c.get('time')}: exit {c.get('code')}", "```", *c.get("tail", [])[-15:], "```"]
    P.ALWAYS.mkdir(parents=True, exist_ok=True)
    name = (f"morning_{dt.datetime.fromtimestamp(until):%Y-%m-%d}.md" if kind == "morning"
            else f"run_{dt.datetime.fromtimestamp(until):%Y%m%d_%H%M%S}.md")
    f = P.ALWAYS / name
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text("\n".join(L) + "\n", encoding="utf-8")
    os.replace(tmp, f)
    return f


def maybe_morning(now=None):
    """07:30 local, once a day, while the loop is on -> path or None"""
    now = _now() if now is None else now
    d = dt.datetime.fromtimestamp(now)
    if (d.hour, d.minute) < MORNING_AT:
        return None
    f = P.ALWAYS / f"morning_{d:%Y-%m-%d}.md"
    if f.exists():
        return None
    prev = sorted(P.ALWAYS.glob("morning_*.md"))
    since = prev[-1].stat().st_mtime if prev else now - 86400
    return write_report("morning", since=max(since, now - 7 * 86400), until=now)


def report_line():
    """one line from the newest report, for the launcher"""
    reps = sorted(P.ALWAYS.glob("morning_*.md")) + sorted(P.ALWAYS.glob("run_*.md")) if P.ALWAYS.exists() else []
    if not reps:
        return ""
    f = max(reps, key=lambda x: x.stat().st_mtime)
    try:
        lines = f.read_text(encoding="utf-8").splitlines()
        jobs = lines[lines.index("## Jobs") + 2]
    except (OSError, ValueError, IndexError):
        return f.name
    return f"{f.stem.replace('_', ' ')}: jobs {jobs}"


# --------------------------------------------------------------------------- the lock
class AlreadyRunning(RuntimeError):
    pass


class SupervisorLock:
    """one supervisor at a time: reports/always/supervisor.lock with pid + boot time"""

    def __init__(self):
        self.f = P.ALWAYS / "supervisor.lock"

    def __enter__(self):
        P.ALWAYS.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w") as h:
                    h.write(json.dumps({"pid": os.getpid(), "boot": boot_time(), "since": _stamp()}))
                return self
            except FileExistsError:
                old = _read(self.f, {}) or {}
                if pid_alive(old.get("pid")) and abs((old.get("boot") or 0) - boot_time()) <= 30:
                    raise AlreadyRunning(f"another supervisor is running (pid {old.get('pid')})")
                self.f.unlink(missing_ok=True)       # left by a crash or a previous boot
        raise AlreadyRunning("couldn't take reports/always/supervisor.lock")

    def __exit__(self, *a):
        self.f.unlink(missing_ok=True)


# --------------------------------------------------------------------------- status
def status(post=print):
    post(status_line())
    st = switch_state()
    if st.get("resumed") and st["on"]:
        post("  queued again at switch-on: " + ", ".join(f"{x['title']} ({x['id']})" for x in st["resumed"]))
    rl = report_line()
    if rl:
        post("  " + rl)
    jobs = load_jobs()
    from collections import Counter
    c = Counter(j["state"] for j in jobs)
    post(f"Jobs: {dict(c) or 'none'}")
    for j in jobs[-15:]:
        post(f"  {j['id']}  [{j['state']}] {j['title']}" + (f" ({j['session']})" if j.get("session") else "")
             + (f": {j.get('result')}" if j.get("result") else ""))
    unt = []
    for j in jobs:
        if j["title"] == "Tag check" and j["state"] == "done":
            r = _read(P.ALWAYS_STAGE / j["id"] / "result.json", {}) or {}
            if r.get("untagged"):
                unt.append(j["session"])
    if unt:
        post("Untagged sessions (please tag; holding them out of training comes in M7): " + ", ".join(unt))


def main(argv=None):
    global FORCE, CHILD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--on", action="store_true", help="switch the loop on (what the launcher button does); "
                   "it keeps running after you close the launcher, and stays off after a reboot")
    g.add_argument("--off", action="store_true", help="switch it off: the running job stops and is queued again")
    g.add_argument("--once", action="store_true", help="one sweep, run what's runnable, exit")
    g.add_argument("--watch", action="store_true", help="sweep every 60 s until Ctrl+C or reports/always/STOP")
    g.add_argument("--status", action="store_true")
    g.add_argument("--task", nargs="+", metavar="ARG", help=argparse.SUPPRESS)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)      # run by --on
    ap.add_argument("--no-gpu", action="store_true", help="CPU jobs only (GPU jobs stay queued)")
    ap.add_argument("--gpu", action="store_true", help=argparse.SUPPRESS)       # (M2's opt-in; now the default)
    ap.add_argument("--force", action="store_true", help="night steps run even if their inputs haven't changed")
    a = ap.parse_args(argv)
    FORCE = a.force
    CHILD = a.child
    if a.task:
        if a.task[0] == "tag_check":
            return task_tag_check(a.task[1])
        raise SystemExit(f"unknown task {a.task[0]}")
    if a.on:
        return run_on()
    if a.off:
        return run_off()
    if a.status:
        status()
        return 0
    try:
        with SupervisorLock():
            new_run()
            beat("starting", force=True)
            for n in recover():
                print("recovered:", n, flush=True)
            first = True
            while True:
                for q in scan(catchup=first):
                    print("queued:", q, flush=True)
                first = False
                purge_unusable()
                prune_logs()
                run_queue(allow_gpu=not a.no_gpu, post=lambda m: print(m, flush=True))
                if CHILD:
                    maybe_morning()
                why = stop_reason()
                if a.once or why:
                    break
                beat("idle")
                t_next = _now() + POLL_S
                while _now() < t_next and not stop_reason():
                    beat("idle")
                    time.sleep(1.0)
                if stop_reason():
                    break
            why = stop_reason()
            if CHILD and why == "STOP file":           # the STOP file does what the button does
                sw = read_switch()
                sw.update(on=False, off_reason="STOP file", off_at=_stamp())
                _write(switch_path(), sw)
            beat("stopped", why=why, force=True)
    except AlreadyRunning as e:
        print(e)
        return 3
    except KeyboardInterrupt:
        print("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
