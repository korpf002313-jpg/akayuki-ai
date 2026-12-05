#!/usr/bin/env python3
"""
AKAYUKI anticipation net training (Prompt 6, design 5.3, 5.5, 14.5). Lab only (.venv-lab).

    python tools/akayuki_anticip_train.py                         real sessions -> models/anticip_v1/
    python tools/akayuki_anticip_train.py --compare               the one-off 4-encoder comparison
    python tools/akayuki_anticip_train.py --synthetic 6 --out debug/anticip_synth --steps 300
                                                                  proof run on synthetic sessions

Real data: every recorder-v2 folder (data/sessions/<date>_<n>/ with states.npz + clips/) is
labelled with tools/akayuki_labeller.py (re-run each time, so a labeller fix needs no extra step);
folders under data/heldout are never trained on and give the metrics. Clips are decoded once into
a uint8 memory-mapped cache next to the tar shards (crops_v1.npy, 14.5).

Training (5.3): windows of up to 32 frames cut from the clips at random starts ("clips cut short":
every window starts with an empty GRU state, so the net learns to answer from partial swings),
brightness/colour jitter, +-8 px shifts, +-10% scale, 5% of frames dropped (frame gaps follow).
Losses: class-weighted cross-entropy on the zone, Huber on time to contact (attack frames only),
binary cross-entropy on miss (swing frames), smooth-L1 on the tip path, MSE on the summary's
next-frame prediction. AdamW 3e-4, 5% linear warm-up, cosine to 1%, weight decay 0.01 and 0.05
(both are tried with --wd 0.01,0.05; the better on held-out is kept). bfloat16 autocast on CUDA;
--compile only after a bench/compile.json-style check shows it helps.

Metrics (models/<out>/metrics.json) are checked against 5.5: zone accuracy >= 90% on attack frames,
time-to-contact median error <= 40 ms, miss recall >= 60% with <= 10% of real attacks flagged.
Never overwrites a model: an existing <out>/model.pt stops the run (pick a new --out).
"""
import argparse
import io
import json
import math
import pathlib
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_anticip as A  # noqa: E402
import akayuki_labeller as L  # noqa: E402

CRITERIA = dict(zone_acc=0.90, tti_median_ms=40.0, miss_recall=0.60, miss_false_rate=0.10)
OUT_NONE, OUT_CONTACT, OUT_MISS, OUT_DODGED = 0, 1, 2, 3
OUTCOME_CODE = dict(bleed_start=OUT_CONTACT, killed_outright=OUT_CONTACT, clash=OUT_CONTACT,
                    miss=OUT_MISS, dodged=OUT_DODGED)


# --------------------------------------------------------------------------- clips
def make_clip(frames, crops, tr, aux, path, path_m, lab):
    """one clip's arrays (all indexed by position in the clip)"""
    f = np.asarray(frames)
    sw = lab["swing_id"][f]
    code = np.zeros(len(lab["swings"]) + 1, np.int8)
    for s in lab["swings"]:
        code[s["id"]] = OUTCOME_CODE.get(s["outcome"], OUT_NONE)
    swing_out = np.where(sw >= 0, code[sw], OUT_NONE).astype(np.int8)
    na = np.r_[aux[f[1:], :A.N_NEXT], np.zeros((1, A.N_NEXT), np.float32)]
    na_m = np.r_[np.diff(f) == 1, False] & (aux[f, A.AUX_COLS.index("tip_seen")] > 0)
    return dict(t_ms=np.asarray(tr["t_ms"], float)[f], crops=crops, feats=None,
                aux=aux[f], zone=lab["zone"][f].astype(np.int64), tti=lab["tti"][f].astype(np.float32),
                miss=lab["miss"][f].astype(np.float32), mask=lab["mask"][f], swing=sw, swing_out=swing_out,
                path=path[f], path_m=path_m[f], next_aux=na, next_m=na_m)


def clips_from_track(tr, clip_list, lab):
    """clip_list: [(frames, crops uint8 (L,3,S,S))] -> list of clip dicts"""
    aux = A.build_aux(tr)
    path, path_m = A.path_targets(tr)
    return [make_clip(fr, cr, tr, aux, path, path_m, lab) for fr, cr in clip_list]


def synthetic_clips(seeds, minutes=2.0, crop=96, fps=30.0):
    """synthetic sessions -> (clips, labeller-vs-truth summary)"""
    import akayuki_anticip_synth as S
    clips, found, total = [], 0, 0
    for sd in seeds:
        s = S.make_session(seed=sd, minutes=minutes, crop=crop, fps=fps)
        lab, con = L.label_session(s["track"])
        t = s["track"]["t_ms"]
        for c in s["truth"]["contacts"]:
            total += 1
            found += any(abs(t[d["i"]] - t[c["i"]]) <= 70 and d["kind"] == c["kind"] for d in con)
        clips += clips_from_track(s["track"], [(c["frames"], c["crops"]) for c in s["clips"]], lab)
    return clips, dict(contacts_found=found, contacts_total=total)


def _crop_cache(folder):
    """decode clips/*.tar once into <folder>/crops_v1.npy (uint8, memory-mapped) + index"""
    from PIL import Image
    folder = pathlib.Path(folder)
    cache, idx_file = folder / "crops_v1.npy", folder / "crops_v1_index.json"
    if cache.exists() and idx_file.exists():
        return np.load(cache, mmap_mode="r"), json.loads(idx_file.read_text())
    metas, jpgs = [], {}
    for shard in sorted((folder / "clips").glob("clips_*.tar")):
        with tarfile.open(shard) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".json"):
                    metas.append(json.loads(tf.extractfile(m).read()))
                elif m.name.endswith(".jpg"):
                    jpgs[m.name] = tf.extractfile(m).read()
    n = len(jpgs)
    size = metas[0]["size"] if metas else 96
    arr = np.lib.format.open_memmap(cache, mode="w+", dtype=np.uint8, shape=(max(n, 1), 3, size, size))
    index, k = [], 0
    for m in sorted(metas, key=lambda m: m["clip"]):
        rows = []
        for fr in m["frames"]:
            name = f"clip_{m['clip']:06d}/{fr:07d}.jpg"
            if name in jpgs:
                arr[k] = np.asarray(Image.open(io.BytesIO(jpgs[name])).convert("RGB")).transpose(2, 0, 1)
                rows.append([fr, k])
                k += 1
        index.append(dict(clip=m["clip"], rows=rows))
    arr.flush()
    idx_file.write_text(json.dumps(index))
    return np.load(cache, mmap_mode="r"), index


def folder_clips(folder):
    tr, notes = L.track_from_folder(folder)
    lab, con = L.label_session(tr)
    L.save_labels(folder, lab, con, notes)
    arr, index = _crop_cache(folder)
    lst = []
    for c in index:
        if len(c["rows"]) >= 4:
            fr = np.array([r[0] for r in c["rows"]])
            rows = np.array([r[1] for r in c["rows"]])
            lst.append((fr, arr[rows[0]:rows[-1] + 1] if (np.diff(rows) == 1).all() else arr[rows]))
    return clips_from_track(tr, lst, lab), notes


def real_clips(root_sessions, root_heldout):
    """recorder-v2 folders with clips -> (training clips, held-out clips, labeller notes)"""
    notes = set()

    def gather(root):
        out = []
        for p in sorted(root.glob("*/states.npz")):
            if (p.parent / "clips").exists():
                c, n = folder_clips(p.parent)
                out += c
                notes.update(n)
        return out
    return gather(root_sessions), gather(root_heldout), sorted(notes)


# --------------------------------------------------------------------------- DINOv2 features
class DinoEmbedder:
    """frozen DINOv2-S CLS embeddings for 96 px crops (resized to 112, a multiple of the 14 px patch)"""

    def __init__(self, device, name="facebook/dinov2-small"):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device
        self.mean = torch.tensor(A.IMNET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(A.IMNET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops_u8):
        x = torch.as_tensor(np.asarray(crops_u8), device=self.device).float() / 255
        x = F.interpolate(x, size=112, mode="bilinear", align_corners=False)
        return self.m(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 0].float().cpu().numpy()


class StubEmbedder:
    """stand-in for DINOv2 when it can't be downloaded (tests only): a frozen random conv net"""

    def __init__(self, device):
        torch.manual_seed(123)
        self.net = torch.nn.Sequential(torch.nn.Conv2d(3, 64, 8, 8), torch.nn.GELU(), torch.nn.Conv2d(64, A.DINO_DIM, 3, 2),
                                       torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, crops_u8):
        return self.net(torch.as_tensor(np.asarray(crops_u8), device=self.device).float() / 255).cpu().numpy()


def add_features(clips, embedder, batch=512):
    """compute the frozen embeddings once per clip frame (14.5: >98% less training time)"""
    for c in clips:
        out = [embedder(c["crops"][k:k + batch]) for k in range(0, len(c["crops"]), batch)]
        c["feats"] = np.concatenate(out).astype(np.float16)


# --------------------------------------------------------------------------- batches + augmentation
def sample_batch(clips, rng, B, T, drop_p=0.05):
    """B windows of up to T frames at random starts; 5% of frames dropped (frame gaps follow)."""
    picks = []
    for _ in range(B):
        c = clips[rng.integers(len(clips))]
        n = len(c["zone"])
        L_ = min(n, int(T * 1.06) + 1)
        s = int(rng.integers(0, n - L_ + 1))
        idx = np.arange(s, s + L_)
        keep = rng.random(len(idx)) >= drop_p
        keep[0] = True
        idx = idx[keep][:T]
        picks.append((c, idx))
    return collate(picks, T)


def collate(picks, T):
    B = len(picks)
    c0 = picks[0][0]
    use_feats = c0.get("feats") is not None
    if use_feats:
        X = np.zeros((B, T, c0["feats"].shape[1]), np.float32)
    else:
        S = c0["crops"].shape[-1]
        X = np.zeros((B, T, 3, S, S), np.uint8)
    out = dict(aux=np.zeros((B, T, len(A.AUX_COLS)), np.float32), zone=np.full((B, T), -1, np.int64),
               tti=np.full((B, T), np.nan, np.float32), miss=np.zeros((B, T), np.float32),
               valid=np.zeros((B, T), bool), swing_out=np.zeros((B, T), np.int8),
               path=np.zeros((B, T, 2 * A.PATH_N), np.float32), path_m=np.zeros((B, T), bool),
               next_aux=np.zeros((B, T, A.N_NEXT), np.float32), next_m=np.zeros((B, T), bool))
    dt_col = A.AUX_COLS.index("dt")
    for b, (c, idx) in enumerate(picks):
        k = len(idx)
        X[b, :k] = (c["feats"] if use_feats else c["crops"])[idx]
        a = c["aux"][idx].copy()
        tt = c["t_ms"][idx]
        a[1:, dt_col] = np.clip(np.diff(tt) * 30 / 1000, 0, 5)          # gaps after dropped frames
        out["aux"][b, :k] = a
        out["zone"][b, :k] = c["zone"][idx]
        out["tti"][b, :k] = c["tti"][idx]
        out["miss"][b, :k] = c["miss"][idx]
        out["valid"][b, :k] = c["mask"][idx]
        out["swing_out"][b, :k] = c["swing_out"][idx]
        out["path"][b, :k] = c["path"][idx]
        out["path_m"][b, :k] = c["path_m"][idx]
        contiguous = np.r_[np.diff(idx) == 1, False]
        out["next_aux"][b, :k] = c["next_aux"][idx]
        out["next_m"][b, :k] = c["next_m"][idx] & contiguous
    out["x"] = X
    return out


def to_device(batch, device):
    return {k: torch.as_tensor(v).to(device, non_blocking=True) for k, v in batch.items()}


def augment(x, gen):
    """crops (B,T,3,S,S) uint8 on the device -> same, jittered per window: brightness / colour,
    +-8 px (at 96 px) shift, +-10% scale. No flips (attacks aren't mirror-symmetric)."""
    B, T, C, S, _ = x.shape
    dev = x.device
    f = x.float().flatten(0, 1)
    gain = (1 + 0.25 * (torch.rand(B, 1, 3, 1, 1, device=dev, generator=gen) * 2 - 1)).expand(B, T, 3, 1, 1)
    bias = (20 * (torch.rand(B, 1, 1, 1, 1, device=dev, generator=gen) * 2 - 1)).expand(B, T, 1, 1, 1)
    scale = 1 + 0.1 * (torch.rand(B, device=dev, generator=gen) * 2 - 1)
    shift = (8 / 96) * 2 * (torch.rand(B, 2, device=dev, generator=gen) * 2 - 1)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = theta[:, 1, 1] = 1 / scale
    theta[:, :, 2] = shift
    theta = theta.repeat_interleave(T, 0)
    grid = F.affine_grid(theta, (B * T, C, S, S), align_corners=False)
    f = F.grid_sample(f, grid, mode="bilinear", padding_mode="border", align_corners=False)
    f = f.view(B, T, C, S, S) * gain + bias
    return f.clamp_(0, 255).to(torch.uint8)


# --------------------------------------------------------------------------- loss
def zone_weights(clips):
    cnt = np.ones(len(A.ZONES))
    for c in clips:
        z = c["zone"][(c["zone"] >= 0) & c["mask"]]
        cnt += np.bincount(z, minlength=len(A.ZONES))
    w = 1 / np.sqrt(cnt / cnt.sum())
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def losses(o, b, zw):
    valid = b["valid"]
    zl = b["zone"].clone()
    zl[~valid] = -1
    l_zone = F.cross_entropy(o["zone"].flatten(0, 1).float(), zl.flatten(), weight=zw, ignore_index=-1)
    att = valid & torch.isfinite(b["tti"])
    l_tti = F.huber_loss(o["tti"][att].float(), b["tti"][att], delta=0.05) if att.any() else o["tti"].sum() * 0
    sw = valid & ((b["swing_out"] == OUT_CONTACT) | (b["swing_out"] == OUT_MISS))
    l_miss = (F.binary_cross_entropy_with_logits(o["miss"][sw].float(), b["miss"][sw]) if sw.any()
              else o["miss"].sum() * 0)
    pm = valid & b["path_m"]
    l_path = F.smooth_l1_loss(o["path"][pm].float(), b["path"][pm], beta=0.05) if pm.any() else o["path"].sum() * 0
    nm = b["next_m"]
    l_next = F.mse_loss(o["next_aux"][nm].float(), b["next_aux"][nm]) if nm.any() else o["next_aux"].sum() * 0
    parts = dict(zone=l_zone, tti=l_tti, miss=l_miss, path=l_path, next=l_next)
    total = l_zone + 4 * l_tti + 0.5 * l_miss + l_path + 0.1 * l_next
    return total, {k: float(v.detach()) for k, v in parts.items()}


def lr_lambda(total, warm_frac=0.05, floor=0.01):
    warm = max(1, int(total * warm_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


# --------------------------------------------------------------------------- evaluation (5.5)
@torch.no_grad()
def predict_clip(model, c, device):
    x = c["feats"] if model.uses_features else c["crops"]
    x = torch.as_tensor(np.asarray(x)[None]).to(device)
    a = torch.as_tensor(c["aux"][None]).to(device)
    o = model(x, a)
    return dict(zone=torch.softmax(o["zone"][0].float(), -1).cpu().numpy(), tti=o["tti"][0].float().cpu().numpy(),
                miss=torch.sigmoid(o["miss"][0].float()).cpu().numpy(), path=o["path"][0].float().cpu().numpy())


def evaluate(model, clips, device):
    model.eval()
    zc = zn = 0
    lead_bins = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 1000)]
    lb = {f"{a}-{b}ms": [0, 0] for a, b in lead_bins}
    tti_err, tti_err_all, path_err, cv_err, leads = [], [], [], [], []
    miss_tp = miss_n = false_flag = contact_n = 0
    z_all_c = z_all_n = 0
    for c in clips:
        p = predict_clip(model, c, device)
        v = c["mask"]
        pz = p["zone"].argmax(-1)
        known = v & (c["zone"] >= 0)
        z_all_c += int((pz[known] == c["zone"][known]).sum())
        z_all_n += int(known.sum())
        att = v & (c["swing_out"] == OUT_CONTACT) & (c["zone"] > 0) & np.isfinite(c["tti"])
        zc += int((pz[att] == c["zone"][att]).sum())
        zn += int(att.sum())
        for (a_, b_), key in zip(lead_bins, lb):
            m = att & (c["tti"] * 1000 >= a_) & (c["tti"] * 1000 < b_)
            lb[key][0] += int((pz[m] == c["zone"][m]).sum())
            lb[key][1] += int(m.sum())
        tm = v & (c["swing_out"] == OUT_CONTACT) & np.isfinite(c["tti"])
        tti_err += list(np.abs(p["tti"][tm] - c["tti"][tm]) * 1000)
        ta = v & np.isfinite(c["tti"])
        tti_err_all += list(np.abs(p["tti"][ta] - c["tti"][ta]) * 1000)
        # tip path at +150 ms vs constant velocity (opponent heights)
        pm = c["path_m"] & v
        if pm.any():
            tgt = c["path"][pm][:, -2:]
            path_err += list(np.linalg.norm(p["path"][pm][:, -2:] - tgt, axis=1))
            tip = c["aux"][:, 3:5]
            vel = np.r_[np.zeros((1, 2)), np.diff(tip, axis=0)]
            dt = np.maximum(c["aux"][:, A.AUX_COLS.index("dt")], 1e-3) / 30
            cv = vel / dt[:, None] * (A.PATH_MS / 1000)          # constant velocity, chest-relative
            cv_err += list(np.linalg.norm(cv[pm] - tgt, axis=1))
        # per swing: miss flag at the swing's last frame; earliest confident correct zone (the tell)
        for sid in np.unique(c["swing"][c["swing"] >= 0]):
            fr = np.flatnonzero((c["swing"] == sid) & v)
            if not len(fr):
                continue
            out = c["swing_out"][fr[0]]
            flagged = p["miss"][fr[-1]] > 0.5
            if out == OUT_MISS:
                miss_n += 1
                miss_tp += int(flagged)
            elif out == OUT_CONTACT:
                contact_n += 1
                false_flag += int(flagged)
                z = c["zone"][fr[0]]
                if z > 0:
                    pre = np.flatnonzero(np.isfinite(c["tti"]) & (c["zone"] == z) & v)
                    pre = pre[pre <= fr[-1]]
                    ok = (pz[pre] == z) & (p["zone"][pre, z] >= 0.7)
                    if len(pre) and ok[-1]:
                        k = len(ok) - 1
                        while k > 0 and ok[k - 1]:
                            k -= 1
                        leads.append(float(c["tti"][pre[k]] * 1000))
    med = lambda x: float(np.median(x)) if len(x) else None  # noqa: E731
    m = dict(zone_acc=zc / zn if zn else None, zone_frames=zn, zone_acc_all_frames=z_all_c / z_all_n if z_all_n else None,
             zone_acc_by_lead={k: (a / n if n else None) for k, (a, n) in lb.items()},
             tti_median_ms=med(tti_err), tti_p90_ms=float(np.percentile(tti_err, 90)) if tti_err else None,
             tti_median_ms_all_attack_frames=med(tti_err_all),
             miss_recall=miss_tp / miss_n if miss_n else None, miss_swings=miss_n,
             miss_false_rate=false_flag / contact_n if contact_n else None, contact_swings=contact_n,
             path150_median=med(path_err), path150_const_velocity_median=med(cv_err),
             tell_lead_ms_median=med(leads), tell_found_share=len(leads) / contact_n if contact_n else None)
    m["pass"] = {
        "zone_acc>=0.90": m["zone_acc"] is not None and m["zone_acc"] >= CRITERIA["zone_acc"],
        "tti_median<=40ms": m["tti_median_ms"] is not None and m["tti_median_ms"] <= CRITERIA["tti_median_ms"],
        "miss_recall>=0.60": m["miss_recall"] is not None and m["miss_recall"] >= CRITERIA["miss_recall"],
        "miss_false<=0.10": m["miss_false_rate"] is not None and m["miss_false_rate"] <= CRITERIA["miss_false_rate"],
    }
    m["parry_ready"] = bool(m["zone_acc"] is not None and m["zone_acc"] >= 0.85)
    return m


# --------------------------------------------------------------------------- training
def train_one(train_c, val_c, encoder="scratch", steps=2000, B=32, T=32, lr=3e-4, wd=0.01, device="cpu",
              amp=None, compile_=False, seed=0, pretrained=True, post=print, log_every=100):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = A.make(encoder, pretrained=pretrained).to(device)
    if model.note:
        post(f"  {encoder}: {model.note}")
    if not model.uses_features:
        model = model.to(memory_format=torch.channels_last)
    run = model
    if compile_:
        import akayuki_compile as C
        run = C.compile_model(model, post=post)
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0)],
                            lr=lr, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps))
    zw = zone_weights(train_c).to(device)
    amp = (device == "cuda") if amp is None else amp
    t0 = time.perf_counter()
    hist = []
    for step in range(steps):
        model.train()
        b = to_device(sample_batch(train_c, rng, B, T), device)
        x = b["x"] if model.uses_features else augment(b["x"], gen)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=amp):
            o = run(x, b["aux"])
        loss, parts = losses(o, b, zw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == steps - 1:
            hist.append(dict(step=step + 1, loss=float(loss.detach()), **parts))
            post(f"  [{encoder} wd={wd}] step {step + 1}/{steps} loss {float(loss.detach()):.3f} "
                 + " ".join(f"{k} {v:.3f}" for k, v in parts.items()))
    train_s = time.perf_counter() - t0
    met = evaluate(model, val_c, device)
    met.update(encoder=encoder, weight_decay=wd, steps=steps, batch=B, window=T, train_s=round(train_s, 1),
               ms_per_step=round(1000 * train_s / steps, 1), params_m=round(A.n_params(model) / 1e6, 3),
               trainable_m=round(A.n_params(model, True) / 1e6, 3), init_note=model.note, history=hist)
    p50, p95 = A.latency(model, device, crop=96 if model.uses_features else val_c[0]["crops"].shape[-1])
    met["step_latency_ms"] = dict(device=device, p50=round(p50, 3), p95=round(p95, 3),
                                  note="model only; dinov2 also needs the frozen DINOv2-S pass live" if model.uses_features else "")
    return model, met


def _score(m):
    """higher is better: zone accuracy first, then time-to-contact error"""
    return ((m["zone_acc"] or 0), -(m["tti_median_ms"] or 1e9))


def table(rows):
    head = f"{'run':22s} {'zone acc':>8s} {'TTI med ms':>10s} {'miss rec':>8s} {'miss false':>10s} {'tell ms':>8s} {'step p95 ms':>11s}"
    lines = [head]
    for name, m in rows:
        f = lambda v, s="{:.3f}": ("-" if v is None else s.format(v))  # noqa: E731
        lines.append(f"{name:22s} {f(m['zone_acc']):>8s} {f(m['tti_median_ms'], '{:.1f}'):>10s} "
                     f"{f(m['miss_recall']):>8s} {f(m['miss_false_rate']):>10s} {f(m['tell_lead_ms_median'], '{:.0f}'):>8s} "
                     f"{f(m['step_latency_ms']['p95'], '{:.2f}'):>11s}")
    return "\n".join(lines)


def main():
    import akayuki_paths as P
    ap = argparse.ArgumentParser(description="train the anticipation net (design 5)")
    ap.add_argument("--encoder", default="scratch", choices=A.ENCODERS)
    ap.add_argument("--compare", action="store_true", help="train all four encoders once and compare (5.3)")
    ap.add_argument("--encoders", default=",".join(A.ENCODERS), help="subset for --compare")
    ap.add_argument("--wd", default="0.01,0.05", help="weight decays to try; the better on held-out is kept")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", choices=["auto", "on", "off"], default="auto", help="bfloat16 autocast (auto: CUDA only)")
    ap.add_argument("--compile", action="store_true", help="torch.compile (only after a compile check shows it helps)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init for resnet18 / mnv3s")
    ap.add_argument("--synthetic", type=int, default=0, help="N synthetic sessions instead of real ones (+1 held out)")
    ap.add_argument("--minutes", type=float, default=2.0, help="length of each synthetic session")
    ap.add_argument("--heldout-sessions", type=int, default=1, help="synthetic held-out sessions")
    ap.add_argument("--crop", type=int, default=96, help="synthetic crop size")
    ap.add_argument("--dino-stub", action="store_true", help="tests: a frozen random net instead of DINOv2")
    ap.add_argument("--out", default=None, help="output folder (default models/anticip_v1)")
    a = ap.parse_args()

    out = pathlib.Path(a.out) if a.out else P.ANTICIP_V1
    if (out / "model.pt").exists():
        sys.exit(f"{out / 'model.pt'} exists: models are never overwritten. Pick a new --out (e.g. anticip_v2).")
    out.mkdir(parents=True, exist_ok=True)
    amp = None if a.amp == "auto" else a.amp == "on"
    info = dict(date=time.strftime("%Y-%m-%d %H:%M"), python=sys.version.split()[0], torch=torch.__version__,
                device=a.device, criteria=CRITERIA, labeller_config=L.CFG)
    if a.synthetic:
        print(f"making {a.synthetic} + {a.heldout_sessions} synthetic sessions ({a.minutes} min each) and labelling them ...")
        train_c, lt = synthetic_clips(range(a.synthetic), a.minutes, a.crop)
        val_c, lv = synthetic_clips(range(1000, 1000 + a.heldout_sessions), a.minutes, a.crop)
        info.update(data="synthetic (tools/akayuki_anticip_synth.py): proves the code, not the game",
                    labeller_vs_truth=dict(train=lt, heldout=lv))
    else:
        train_c, val_c, notes = real_clips(P.SESSIONS, P.HELDOUT)
        info.update(data="recorder-v2 sessions", labeller_notes=notes)
        if not train_c or not val_c:
            sys.exit("no recorder-v2 clips found in data/sessions/<date>_<n>/ (training) and data/heldout/<...>/ "
                     "(metrics). Record with: python tools/akayuki_coach.py --rec-v2 --control-mode free")
    info.update(train_clips=len(train_c), train_frames=int(sum(len(c["zone"]) for c in train_c)),
                heldout_clips=len(val_c), heldout_frames=int(sum(len(c["zone"]) for c in val_c)))
    print(f"train: {info['train_clips']} clips / {info['train_frames']} frames; held-out: "
          f"{info['heldout_clips']} clips / {info['heldout_frames']} frames")

    encoders = a.encoders.split(",") if a.compare else [a.encoder]
    wds = [float(w) for w in a.wd.split(",")]
    runs, best, best_wd = [], None, None
    feats_done = False
    for enc in encoders:
        if enc == "dinov2" and not feats_done:
            try:
                emb = StubEmbedder(a.device) if a.dino_stub else DinoEmbedder(a.device)
                t0 = time.perf_counter()
                add_features(train_c + val_c, emb)
                info["dinov2_features"] = dict(stub=a.dino_stub, seconds=round(time.perf_counter() - t0, 1))
                feats_done = True
            except Exception as e:
                runs.append((enc, dict(skipped=f"DINOv2 not available here: {type(e).__name__}: {e}"[:300])))
                print(f"  dinov2 skipped: {e}")
                continue
        for wd in (wds if best_wd is None else [best_wd]):
            model, m = train_one(train_c, val_c, enc, a.steps, a.batch, a.window, a.lr, wd, a.device, amp,
                                 a.compile, pretrained=not a.no_pretrained)
            runs.append((f"{enc} wd={wd}", m))
            if best is None or _score(m) > _score(best[1]):
                best = (model, m)
        if best_wd is None:
            best_wd = max((r for r in runs if r[0].startswith(enc) and "skipped" not in r[1]),
                          key=lambda r: _score(r[1]))[1]["weight_decay"]
            info["weight_decay_kept"] = best_wd
    model, m = best
    A.save(model, out / "model.pt", extra=dict(metrics=m))
    rows = [(n, r) for n, r in runs if "skipped" not in r]
    res = dict(info, best=m, runs={n: r for n, r in runs}, table=table(rows).splitlines())
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print()
    print(table(rows))
    print()
    for k, v in m["pass"].items():
        print(f"  {k:18s} {'PASS' if v else 'FAIL'}")
    print(f"\nsaved {out / 'model.pt'} ({m['encoder']}) and {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
