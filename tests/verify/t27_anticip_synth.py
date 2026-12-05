"""Test 27 (Prompt 6): the whole anticipation chain on synthetic sessions, without the game or a GPU.

synthetic sessions (tools/akayuki_anticip_synth.py) -> the real labeller -> clips -> training with
every encoder (scratch, resnet18, mnv3s, and the DINOv2 path with a stand-in embedder, since the
DINOv2 weights may not be downloadable) -> held-out metrics.json with the 5.5 pass/fail keys.
It checks that the code runs end to end and writes what Prompt 6 asks for; the numbers from such
a short run mean nothing. Also checks: augmentation keeps shapes / dtype, the LR schedule
(5% warm-up, cosine to 1%), a live step() carries the GRU state, and an existing model is never
overwritten. Writes to a temporary folder only.

    python tests/verify/t27_anticip_synth.py          (about 1-2 minutes on a CPU)
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_anticip as A  # noqa: E402
import akayuki_anticip_train as TR  # noqa: E402

# schedule: warm-up to the peak over 5% of the steps, cosine to 1%
f = TR.lr_lambda(1000)
assert abs(f(0) - 1 / 50) < 1e-9 and abs(f(49) - 1.0) < 1e-9 and abs(f(999) - 0.01) < 1e-3
assert 0.4 < f(525) < 0.6
print("schedule: passed")

# augmentation keeps shape and dtype, and changes the pixels
x = torch.randint(0, 255, (2, 4, 3, 64, 64), dtype=torch.uint8)
y = TR.augment(x, torch.Generator().manual_seed(0))
assert y.shape == x.shape and y.dtype == torch.uint8 and (y != x).any()
print("augment: passed")

# live step carries the GRU state: stepping frame by frame == running the whole clip
m = A.make("scratch", pretrained=False).eval()
crops = torch.randint(0, 255, (1, 6, 3, 96, 96), dtype=torch.uint8)
aux = torch.randn(1, 6, len(A.AUX_COLS))
full = m(crops, aux)
h, zs = None, []
for k in range(6):
    o = m.step(crops[:, k:k + 1], aux[:, k:k + 1], h)
    h = o["h"]
    zs.append(o["zone"])
assert torch.allclose(torch.cat(zs, 1), full["zone"], atol=1e-4)
print("live step == full clip: passed")

with tempfile.TemporaryDirectory() as td:
    out = pathlib.Path(td) / "anticip_test"
    cmd = [sys.executable, str(ROOT / "tools" / "akayuki_anticip_train.py"), "--synthetic", "1", "--minutes", "0.5",
           "--crop", "64", "--steps", "6", "--batch", "4", "--window", "12", "--compare", "--dino-stub",
           "--no-pretrained", "--device", "cpu", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    print(r.stdout[-1500:])
    assert r.returncode == 0, r.stderr[-3000:]
    met = json.loads((out / "metrics.json").read_text())
    names = list(met["runs"])
    for enc in A.ENCODERS:
        assert any(n.startswith(enc) for n in names), (enc, names)
    assert set(met["best"]["pass"]) == {"zone_acc>=0.90", "tti_median<=40ms", "miss_recall>=0.60", "miss_false<=0.10"}
    assert met["labeller_vs_truth"]["train"]["contacts_total"] > 0
    assert (out / "model.pt").exists()
    model, ck = A.load(out / "model.pt")
    assert ck["zones"] == A.ZONES
    # never overwrite a model
    r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r2.returncode != 0 and "never overwritten" in (r2.stderr + r2.stdout)
print("t27 passed")
