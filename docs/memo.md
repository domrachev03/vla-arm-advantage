# ARM experiment memo

## Scope

- 100 camera-only human demonstrations, 30,000 frames, front and side views.
- Demonstrations include clean successes and failure followed by recovery.
- Frozen split: 80 train / 10 validation / 10 test episodes.
- No joint, action, or fabricated state inputs.

## Selected strict estimator

The best progress-fidelity result is a DINOv2 visual-memory ensemble: 72.5%
side-view local retrieval (`k=16`) plus 27.5% causal front+side retrieval
(`k=4`). It is non-parametric and therefore has no single learned ARM
checkpoint.

| split | frame-weighted MAE | regression recall | regression precision |
|---|---:|---:|---:|
| validation | 0.0554 | 0.75 | 0.43 |
| test | 0.0497 | 0.75 | 0.75 |

The strict checks cover curve error, per-episode rank agreement, improvement
over a linear ramp, temporal regression-event matching, and regression-episode
coverage. Train leave-one-episode-out stress still fails; this result should not
be read as a 100-episode leave-one-out generalization claim.

## Learned checkpoint

The separate learned jointless ARM checkpoint is not stored in Git:

```text
arm_manual_jointless_final.safetensors
SHA-256 d285b3d15885cd05054f8301f0b17bb2913dd86aae5fe3388fa22cd2628d3284
```

Its final FluxVLA config and implementation are included through
`patches/fluxvla-arm.patch`.

## Important data fix

LeRobot v3 episodes can share one MP4 while episode timestamps restart at zero.
Decoding must add each episode's `videos/<camera>/from_timestamp`; otherwise
every episode can decode episode 0. The FluxVLA patch includes this fix and its
regression test. Precomputed CLIP features remove the video-decoding bottleneck
from training.
