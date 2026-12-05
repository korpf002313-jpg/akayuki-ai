#!/usr/bin/env python3
"""
AKAYUKI anticipation net (Prompt 6, design 5.1 and 5.4). Coach-side model: it sends nothing.

Watches the opponent's 96x96 crop and a few numbers per frame (box, blade tip / hilt relative to
the chest, poise, frame gap) and predicts, every frame:
  zone      which of your zones the next cut threatens (none, head, torso, left arm, right arm, legs)
  path      where the blade tip will be at +0..+150 ms (9 points, relative to the tip now)
  tti       seconds until contact (0..1)
  miss      chance that the swing under way ends with no contact
  emb       a 16-number summary of the opponent for the policy (trained as a bottleneck that has
            to predict the next frame's numbers, so it carries what the opponent is doing)

One encoder pass and one GRU step per frame live (step()). Encoders, compared once (5.3):
  scratch   the design's small CNN (5.1), ~16 M multiply-adds at 96 px
  resnet18  ImageNet ResNet-18 (torchvision)
  mnv3s     MobileNetV3-Small, early layers frozen
  dinov2    frozen DINOv2-S: embeddings computed once and stored (14.5), so the model reads features

    python tools/akayuki_anticip.py             self-test: shapes, one step, latency per encoder
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ZONES = ["none", "head", "torso", "left_arm", "right_arm", "legs"]
AUX_COLS = ["box_h", "box_dx", "box_dy", "tip_dx", "tip_dy", "hilt_dx", "hilt_dy", "opp_poise",
            "dt", "tip_seen"]
N_NEXT = 7                      # emb predicts the next frame's first 7 aux numbers (box + blade)
PATH_N, PATH_MS = 9, 150.0      # tip at +0, +18.75, ... +150 ms
TTI_MAX = 1.0                   # seconds
ASPECT = 16 / 9
DINO_DIM = 384
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- per-frame numbers
def _chest(tr, n):
    if tr.get("opp_kpts") is not None:
        return np.asarray(tr["opp_kpts"], float)[:, 1, :]
    if tr.get("opp_chest") is not None:
        return np.asarray(tr["opp_chest"], float)
    if tr.get("opp_box") is not None:
        b = np.asarray(tr["opp_box"], float)
        return np.stack([b[:, 0], b[:, 1] - 0.2 * b[:, 2]], 1)
    return np.full((n, 2), np.nan)


def _rel(p, chest, h):
    """position relative to the chest, in opponent heights (x scaled to height units)"""
    d = (np.asarray(p, float) - chest) / h[:, None]
    d[:, 0] *= ASPECT
    return d


def build_aux(tr):
    """track dict -> (N, len(AUX_COLS)) float32. Unknown values are 0, tip_seen says if the tip is."""
    t = np.asarray(tr["t_ms"], float)
    n = len(t)
    box = np.asarray(tr["opp_box"], float) if tr.get("opp_box") is not None else np.full((n, 3), np.nan)
    h = np.where(np.isfinite(box[:, 2]) & (box[:, 2] > 1e-3), box[:, 2], 0.3)
    chest = _chest(tr, n)
    nan2 = np.full((n, 2), np.nan)
    tip = _rel(tr.get("opp_tip", nan2), chest, h)
    hilt = _rel(tr.get("opp_hilt", nan2), chest, h)
    poise = np.asarray(tr["opp_poise"], float) if tr.get("opp_poise") is not None else np.zeros(n)
    dt = np.diff(t, prepend=t[0] - 1000 / 30) * 30 / 1000        # 1.0 at 30 readings per second
    a = np.column_stack([box[:, 2], (box[:, 0] - 0.5) * ASPECT, box[:, 1] - 0.5, tip, hilt, poise,
                         np.clip(dt, 0, 5), np.isfinite(tip).all(1)])
    return np.nan_to_num(a, nan=0.0).astype(np.float32)


def path_targets(tr):
    """-> (N, 2*PATH_N) future tip offsets (opponent heights) and (N,) bool: all of them known"""
    t = np.asarray(tr["t_ms"], float)
    n = len(t)
    box = np.asarray(tr["opp_box"], float) if tr.get("opp_box") is not None else np.full((n, 3), 0.3)
    h = np.where(np.isfinite(box[:, 2]) & (box[:, 2] > 1e-3), box[:, 2], 0.3)
    tip = np.asarray(tr.get("opp_tip", np.full((n, 2), np.nan)), float)
    ok = np.isfinite(tip).all(1)
    out = np.full((n, PATH_N, 2), np.nan)
    if ok.sum() >= 2:
        for k in range(PATH_N):
            tq = t + k * PATH_MS / (PATH_N - 1)
            for c in range(2):
                out[:, k, c] = np.interp(tq, t[ok], tip[ok, c], left=np.nan, right=np.nan)
            # no interpolating across a dropout longer than 2 frames: need a real reading nearby
            j = np.searchsorted(t[ok], tq)
            j0, j1 = np.clip(j - 1, 0, ok.sum() - 1), np.clip(j, 0, ok.sum() - 1)
            gap = t[ok][j1] - t[ok][j0]
            out[gap > 80, k] = np.nan
    rel = (out - tip[:, None, :]) / h[:, None, None]
    rel[..., 0] *= ASPECT
    m = np.isfinite(rel).all((1, 2))
    return np.nan_to_num(rel.reshape(n, -1)).astype(np.float32), m


# --------------------------------------------------------------------------- encoders
def cbs(i, o, k, s):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class ScratchCNN(nn.Module):
    """design 5.1: 96x96 -> 96 numbers"""
    out_dim = 96

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbs(3, 24, 5, 2), cbs(24, 48, 3, 2), cbs(48, 64, 3, 2), cbs(64, 96, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class TorchvisionEnc(nn.Module):
    """ResNet-18 or MobileNetV3-Small. pretrained: ImageNet weights when they can be loaded."""

    def __init__(self, kind, pretrained=True, freeze_early=True):
        super().__init__()
        import torchvision.models as tvm
        self.note = ""
        weights = None
        if pretrained:
            weights = "IMAGENET1K_V1"
        try:
            m = tvm.resnet18(weights=weights) if kind == "resnet18" else tvm.mobilenet_v3_small(weights=weights)
        except Exception as e:                      # no internet / no cached weights
            self.note = f"ImageNet weights not loaded ({type(e).__name__}); random init"
            m = tvm.resnet18(weights=None) if kind == "resnet18" else tvm.mobilenet_v3_small(weights=None)
        if kind == "resnet18":
            m.fc = nn.Identity()
            self.net, self.out_dim = m, 512
            early = [m.conv1, m.bn1, m.layer1]
        else:
            self.net = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.out_dim = 576
            early = [m.features[:4]]
        if freeze_early and kind == "mnv3s":
            for mod in early:
                for p in mod.parameters():
                    p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


ENCODERS = ("scratch", "resnet18", "mnv3s", "dinov2")


# --------------------------------------------------------------------------- the net
class Anticipator(nn.Module):
    def __init__(self, encoder="scratch", aux_dim=len(AUX_COLS), hid=128, emb=16, pretrained=True,
                 feat_dim=DINO_DIM):
        super().__init__()
        self.encoder_kind = encoder
        self.note = ""
        if encoder == "scratch":
            self.enc = ScratchCNN()
            z = self.enc.out_dim
        elif encoder in ("resnet18", "mnv3s"):
            self.enc = TorchvisionEnc(encoder, pretrained)
            self.note = self.enc.note
            z = self.enc.out_dim
        elif encoder == "dinov2":                    # precomputed, frozen features
            self.enc = nn.LayerNorm(feat_dim)
            z = feat_dim
        else:
            raise ValueError(f"unknown encoder {encoder!r}; one of {ENCODERS}")
        self.uses_features = encoder == "dinov2"
        self.fuse = nn.Linear(z + aux_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.zone_head = nn.Linear(hid, len(ZONES))
        self.path_head = nn.Linear(hid, 2 * PATH_N)
        self.tti_head = nn.Linear(hid, 1)
        self.miss_head = nn.Linear(hid, 1)
        self.emb_head = nn.Linear(hid, emb)
        self.next_head = nn.Linear(emb, N_NEXT)     # trains the summary (bottleneck)

    def encode(self, x):
        """crops (B,T,3,S,S) uint8 or features (B,T,D) -> (B,T,z)"""
        B, T = x.shape[:2]
        if self.uses_features:
            return self.enc(x.float())
        im = x.flatten(0, 1).float().div_(255).contiguous(memory_format=torch.channels_last)
        return self.enc(im).float().view(B, T, -1)

    def forward(self, x, aux, h=None):
        z = self.encode(x)
        y = F.silu(self.fuse(torch.cat([z, aux.to(z.dtype)], -1)))
        # the GRU runs in float32 (bf16 autocast and GRUs don't mix well; it is tiny anyway)
        with torch.autocast(device_type=y.device.type, enabled=False):
            out, h = self.gru(y.float(), h)
        emb = torch.tanh(self.emb_head(out))
        return dict(zone=self.zone_head(out), path=self.path_head(out),
                    tti=torch.sigmoid(self.tti_head(out)).squeeze(-1) * TTI_MAX,
                    miss=self.miss_head(out).squeeze(-1), emb=emb, next_aux=self.next_head(emb), h=h)

    @torch.no_grad()
    def step(self, x, aux, h=None):
        """live: one frame (B,1,...) -> outputs for that frame + the new GRU state. Reset h (None)
        when the opponent has been lost for 30 frames (5.4)."""
        return self.forward(x, aux, h)


def make(encoder="scratch", pretrained=True, **kw):
    return Anticipator(encoder, pretrained=pretrained, **kw)


def save(model, path, extra=None):
    torch.save(dict(state=model.state_dict(), encoder=model.encoder_kind, aux_cols=AUX_COLS, zones=ZONES,
                    path_n=PATH_N, path_ms=PATH_MS, extra=extra or {}), path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = Anticipator(ck["encoder"], pretrained=False)
    m.load_state_dict(ck["state"])
    return m.to(device).eval(), ck


def latency(model, device="cpu", crop=96, n=100, warm=10):
    """one live step (B=1, T=1): p50 / p95 in ms"""
    model = model.to(device).eval()
    x = (torch.zeros(1, 1, DINO_DIM, device=device) if model.uses_features else
         torch.zeros(1, 1, 3, crop, crop, dtype=torch.uint8, device=device))
    a = torch.zeros(1, 1, len(AUX_COLS), device=device)
    h = None
    ts = []
    for k in range(n + warm):
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = model.step(x, a, h)
        h = o["h"]
        if device != "cpu":
            torch.cuda.synchronize()
        if k >= warm:
            ts.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def n_params(model, trainable=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable)


if __name__ == "__main__":
    torch.manual_seed(0)
    for enc in ENCODERS:
        m = make(enc, pretrained=False).eval()
        x = torch.zeros(2, 5, DINO_DIM) if m.uses_features else torch.zeros(2, 5, 3, 96, 96, dtype=torch.uint8)
        o = m(x, torch.zeros(2, 5, len(AUX_COLS)))
        assert o["zone"].shape == (2, 5, 6) and o["path"].shape == (2, 5, 18) and o["tti"].shape == (2, 5)
        p50, p95 = latency(m)
        print(f"{enc:9s} params {n_params(m) / 1e6:5.2f} M (trainable {n_params(m, True) / 1e6:5.2f} M)  "
              f"CPU step p50 {p50:6.2f} ms  p95 {p95:6.2f} ms")
    sys.exit(0)
