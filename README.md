# Advantage Reward Modelling from Human Demonstrations

Camera-only Advantage Reward Modelling (ARM) for estimating task progress and
detecting degradation in demonstrations containing both success and
failure/recovery. No robot joints or fabricated state features are used.

The repository contains the standalone experiment/evaluation tools and a patch
that adds the corresponding model, dataset, cached-feature path, final config,
and tests to [FluxVLA](https://github.com/FluxVLA/FluxVLA).

## Layout

- `tools/arm_data`: validation, split analysis, and CLIP/DINOv2 feature caches.
- `tools/arm_train`: compact DINOv2 temporal and metric-progress experiments.
- `tools/arm_eval`: strict progress/event evaluation and interactive reports.
- `splits/manual_failure_recovery_split.json`: deterministic 80/10/10 split.
- `patches/fluxvla-arm.patch`: complete FluxVLA ARM implementation patch.
- `docs/memo.md`: concise result and artifact memo.

Datasets, cached features, generated reports, videos, and checkpoints are
intentionally excluded from Git.

## Setup

Create a Python environment and install the lightweight data dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r tools/arm_data/requirements.txt pytest pillow
```

PyTorch and TorchVision should match the FluxVLA environment. To reproduce the
learned ARM model, apply the included patch to the pinned upstream revision:

```bash
git clone https://github.com/FluxVLA/FluxVLA.git
cd FluxVLA
git checkout 61509d3ea28aa977c3b3e4563e96fce406bb4878
git am ../patches/fluxvla-arm.patch
```

The final learned configuration is:

```text
configs/arm/arm_clip_manual_jointless_multiview_concat275_cached_zero_bias.py
```

## Test

```bash
pytest -q tools/arm_data/tests tools/arm_eval/tests
```

Standalone publication validation: **163 passed, 12 skipped**. With the local
FluxVLA checkout configured, the full experiment workspace passes 168 tests
with seven environment-dependent skips.

## Strict progress report

Once local evaluation artifacts exist:

```bash
python3 tools/arm_eval/build_advantage_overlay_videos.py \
  --artifact results/dino_retrieval_final/all.artifact.json \
  --strict-report results/dino_retrieval_final/all.strict.json \
  --dataset dataset-manual-test \
  --output-dir results/reports/media

python3 tools/arm_eval/build_progress_fidelity_report.py \
  --results-dir results/dino_retrieval_final \
  --overlay-manifest results/reports/media/overlay_manifest.json \
  --output results/reports/arm_progress_fidelity.html
```

The hosted report is available at
[sinew.tail23daca.ts.net/arm/progress_fidelity](https://sinew.tail23daca.ts.net/arm/progress_fidelity/)
behind the existing Sinew authentication gateway.
