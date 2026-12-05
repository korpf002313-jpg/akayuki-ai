# Anticipation net v1 (Prompt 6): labeller, model, training, encoder comparison

Written 5 Dec 2026 in a cloud session (no GPU, no game, no recorder-v2 sessions with clips except
the bench run). The code is complete and proven on **synthetic** sessions. The real metrics wait
for Prompt 3c (your fighter keypoints, for zones) and Prompt 4 (blood bar, poise). Nothing here
sends input to the game.

## Files

| File | What it does |
| --- | --- |
| `tools/akayuki_labeller.py` | The auto-labeller (design 5.2 + game_notes "Wounds and bleeding"): contacts, swings, time to contact, zone, miss, dash masking. Works on timestamps, so 30/s, 60 fps and 180 fps data label the same way |
| `tools/akayuki_anticip.py` | The net (5.1) with 4 encoders: `scratch`, `resnet18`, `mnv3s`, `dinov2` (precomputed features). Live `step()` carries the GRU state |
| `tools/akayuki_anticip_train.py` | Training (5.3), held-out metrics against 5.5, the one-off encoder comparison, `--synthetic` proof runs |
| `tools/akayuki_anticip_synth.py` | Synthetic recorder-v2-shaped sessions with known answers (stand-in until 3c/4) |
| `tests/verify/t26_labeller.py` | The Prompt 6 gate: test 9c's cases on the real labeller, contact kinds, synthetic accuracy |
| `tests/verify/t27_anticip_synth.py` | The whole chain end to end on synthetic data, every encoder, metrics.json keys, no-overwrite rule |

`tools/akayuki_paths.py` gains `ANTICIP_V1` (models/anticip_v1). `.gitignore` gains the decoded crop
cache (`crops_v1.npy`, rebuilt from `clips/*.tar`), so it doesn't go into Git LFS.

## Labels (what the labeller writes)

Per recorder-v2 folder: `labels_anticip_v1.npz` (per frame: `tti`, `zone`, `miss`, `mask`, `swing_id`,
`windup`) and `contacts_v1.json` (every contact and swing, with times, kinds, zones, notes).

| Contact | How it is found |
| --- | --- |
| bleed start | the blood bar drops half a segment below its steady level and stays down 0.5 s (a 1-3 frame dip from a blade over the bar is ignored). A second cut while already bleeding: a 2-segment drop at once, or a step that comes much sooner than the drain explains; it is then moved back to where the tip came closest to you |
| killed outright | the death screen with the bar above 15%; moved back up to 300 ms to the frame where the tip came closest to your head or chest; zone limited to head / torso |
| bled out | the death screen with the bar (nearly) empty. Not a blade contact: it points at the bleed start that caused it (for Prompt 7's "how I died") |
| clash | the blades meet (the coach's clash column); zone = where the swing was heading (ray from the tip at swing start through the tip at the clash), since the blade stops before it reaches you |

A **swing** is the opponent's tip closing on your chest faster than 1.2 opponent heights per second
(short dropouts interpolated, gaps up to 70 ms filled, blips under 50 ms dropped). A swing with no
contact within 250 ms is a **miss**; if you dashed from 250 ms before it to 250 ms after, the whole
swing is masked. **tti** is given up to 1 s before a contact; **zone** only up to 0.4 s before it
(pull-back + arc). Earlier frames are "unknown", not "none", because nothing on screen shows the cut
yet: labelling them "none" made the zone loss unlearnable in the first synthetic run.

Without `hud.npz` (Prompt 4) the labeller falls back to the coach's hit flash and death columns and
says so; without `pose.npz` (Prompt 3c) there are no zones. Expected file contents (the Prompt 4 / 3c
threads can write these, or tell me their names and I'll adapt `track_from_folder`):
`hud.npz`: `blood` (0..1 per states.npz row), `opp_poise`, `own_poise`, `dashes`;
`pose.npz`: `own_kpts` (N,7,2), `opp_kpts` (N,7,2), `opp_box` (N,3: cx, cy, height), frame fractions.

## Synthetic results (proof that the chain works, not that it will pass on the game)

Labeller against the generator's truth (`t26`): 97% of contacts found on the right frame (+-70 ms),
99% of those with the right kind, 92% with the right zone (3 sessions). Every swing outcome
(contact, clash, miss, dodged) comes out right in most cases; the misses are mostly second cuts
while already bleeding (see the review below).

Encoder comparison, run here on a 4-core CPU: 8 synthetic 2-minute sessions for training
(437 clips, 21,448 frames), 2 held-out sessions (106 clips, 5,283 frames; 80 contact swings, 40 misses),
1,200 steps of 16 windows x 24 frames, 64 px crops (96 px was too slow for ResNet-18 on a CPU),
lr 1e-3 (shorter run than the design's 3e-4 schedule), weight decay 0.01 only. **No ImageNet or
DINOv2 weights could be downloaded here**: ResNet-18 and MobileNetV3 started from random weights,
and the "dinov2" row is a frozen random stand-in, so it only proves the precomputed-feature path
works. Full numbers: `docs/anticipation_v1_synth_metrics.json`.

| Encoder | Zone acc (>= 90%) | TTI median (<= 40 ms) | Miss recall (>= 60%) | Contacts flagged as miss (<= 10%) | Tell, median ms before contact | Tip +150 ms error (const. velocity 0.181) | CPU step p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scratch (5.1) | 87.3% | 40.6 ms | 47.5% | 10.0% | 159 | 0.056 | 1.06 ms |
| resnet18 (random init) | **90.8%** | 32.6 ms | **60.0%** | 13.8% | 232 | 0.072 | 5.63 ms |
| mnv3s (random init) | 87.9% | **30.1 ms** | 47.5% | 10.0% | 148 | 0.058 | 2.63 ms |
| dinov2 path (stand-in features) | 57.5% | 44.4 ms | 52.5% | 16.3% | 139 | 0.122 | 0.16 ms + backbone |

What this shows: the labeller -> clips -> training -> metrics chain works, the net learns zone and
time to contact from crops plus the aux numbers, the learned tip path is 2.5-3x more accurate than
constant-velocity extrapolation at +150 ms (as test 18 found), and the zone becomes readable
150-230 ms before contact. On this synthetic data the best run (ResNet-18) passes 3 of the 4 5.5
criteria and fails "contacts flagged as miss" (13.8% vs <= 10%). None of these numbers predicts the
real game: the real comparison (with pretrained weights and 96 px crops) runs on your PC.

## Run it on your PC (after 3c and 4)

```powershell
# 1. label every recorder-v2 folder (data/sessions/<date>_<n>/ and data/heldout/<...>/)
.venv-lab\Scripts\python tools\akayuki_labeller.py --all
# 2. the gate
.venv-lab\Scripts\python tests\verify\t9c_autolabel_segments.py
.venv-lab\Scripts\python tests\verify\t26_labeller.py
# 3. check 10 contacts by hand: open contacts_v1.json, compare each time with the video (+-1 frame)
# 4. the one-off encoder comparison (downloads ImageNet + DINOv2-S weights once)
.venv-lab\Scripts\python tools\akayuki_anticip_train.py --compare --out models\anticip_v1
# 5. later runs: only the winner, e.g.
.venv-lab\Scripts\python tools\akayuki_anticip_train.py --encoder scratch --out models\anticip_v2
```

`models/anticip_v1/metrics.json` then holds the held-out numbers, the pass/fail per 5.5 criterion,
the encoder table (zone accuracy, TTI error, miss recall / false rate, earliest confident frame,
step latency) and the weight decay kept (0.01 vs 0.05). bfloat16 autocast is on with CUDA. Try
`--compile` only after timing it the way bench/compile.json did; the GRU stays float32 either way.

Needs a held-out recorder-v2 session in `data/heldout/<date>_<n>/` (the first 1.4.4 session, per
game_notes). The legacy sessions (4 readings per second, 64x112 frames) cannot train this net: one
reading lasts longer than a whole arc (60-170 ms).

## Metrics, exactly

- zone accuracy: frames inside swings that ended in a contact, with a known zone (5.5 asks >= 90%);
  also split by time before contact (0-50, 50-100, 100-200, 200-400 ms)
- TTI median error: the same frames (<= 40 ms); also over every frame with a tti
- miss recall / false rate: per swing, the miss probability at the swing's last frame > 0.5
  (>= 60% of misses, <= 10% of contact swings)
- tell: per contact swing, how long before contact the zone became right with >= 70% and stayed right
- tip path: error of the +150 ms point vs constant-velocity extrapolation (opponent heights)

## Code review: redundancy, bloat, waste, and what would help the models most

Nothing below was changed in the existing code (one task per session, and the live-loop items
must be timed on the replay bench, which needs your GPU and videos). Each is a candidate task.

**What would help the anticipation net most (in this order)**

1. **Steady crops in recorder v2 clips.** `_box` in `tools/akayuki_recorder.py` centres the 96x96 crop on
   the main enemy blade's midpoint, else the nearest name tag, else the last box. On the bench recording
   (`bench/runs/rec_raw_20261201_193435_py3.13`, 38 clips) **293 of 2,078 reading-to-reading steps (14%)
   move the crop by more than half its width**: it jumps between enemies and between blade and tag.
   The net's GRU then sees a different person or background in the middle of a swing. Fix: follow one
   opponent (the locked target; after 3c the fighter box), with a jump gate and light smoothing, and
   store that opponent's box per frame (the aux numbers need its height). Keep the old box behind a
   switch. This is the biggest lever on real accuracy I can see.
2. **More readings per second inside clips.** States and clips are written at ~30/s, so a 60-170 ms
   arc is only 2-5 readings and the 100-200 ms pull-back 3-6. Test 18 found the zone readable after
   ~67 ms of pull-back at 60 fps. Writing clip frames at the capture rate (60-120/s) gives the net the
   pull-back it needs. Clips are small (7 MB for 2 minutes on the bench run), so 2-4x is affordable.
3. **Keypoints (3c) and the blood bar (4)** turn zones and contact kinds on. Until then labels from
   states.npz alone have no zones and guess "killed outright" for every death.
4. **Second cuts while bleeding** are the labeller's weakest point (most of the 3% of synthetic contacts
   it misses): the bar shows them only as the drain speeding up. When the Prompt 4 thread hand-checks
   events, include a few double cuts, and set `refine_bar_ms` / `early_step` from them.

**Redundancy, bloat and rule breaks in the existing code**

| Where | What | Suggested fix |
| --- | --- | --- |
| `tools/akayuki_autolabel.py` `find_dot` | Hard-codes the cyan aim dot (R<120, G>190, B>180). CLAUDE.md: never assume the dot's colour | Use `akayuki_watch`'s calibrated profile / DotFinder, like the coach does |
| `tools/akayuki_recorder.py:357` and `tools/akayuki_watch.py:122` | Two `load_dot_profile` functions with different rules: the watcher ignores a profile without `colors`, the recorder accepts any JSON, so meta.json can record a profile the dot finder doesn't use | Keep the watcher's, import it in the recorder |
| `tools/akayuki_vision.py` `FrameReader._hit` and `_death` | 1 + up to 5 `float(tensor)` reads per frame: each is a GPU-to-CPU sync that waits for the queue (`blobs` already packs its results into one copy) | Stack the six numbers and copy once, and run `_death` only when the frame is grey. Time on the replay bench (read p50 8.85 / p95 12.19 ms now) and keep only if p95 drops |
| `pose/export.py` and `studio/compare_abcd.py` | Two copies of `iou` | Minor; share one if either changes |
| `tools/akayuki_bladenet.py` and `tools/akayuki_range.py` | Two `crop_box` with different meanings | Rename one rather than merge |
| `bench/runs/rec_raw_..._py3.13` and `_py3.15` | The same recording twice in Git LFS (identical JPEGs are stored once, the tar and states are not: ~7 MB) | Minor; keep one if LFS quota gets tight |

**Speed and size choices in the new code**

- Crops stay uint8 until the GPU; augmentation (colour, shift, scale) is one `grid_sample` per batch on the GPU.
- Clip JPEGs are decoded once into a memory-mapped `crops_v1.npy` (14.5), kept out of git.
- DINOv2 embeddings are computed once per frame and stored as float16 (14.5); the model then reads 384 numbers.
- bfloat16 autocast for the encoders on CUDA, the GRU in float32 (it is tiny and GRUs and bf16 autocast don't mix well); fused AdamW on CUDA; no weight decay on norms and biases.
- `--compile` is off by default (Prompt 6: only after a compile check shows it helps).
- Live cost of the scratch net on this cloud CPU: ~1 ms per step (encoder + GRU, B=1). On your GPU, Prompt 10's CUDA graph / TensorRT applies.
