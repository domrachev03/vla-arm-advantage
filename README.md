# Advantage Reward Modelling from Human Demonstrations

Camera-only Advantage Reward Modelling (ARM) for estimating task progress and
detecting degradation in demonstrations containing both success and
failure/recovery. No robot joints or fabricated state features are used.

The repository contains the standalone experiment/evaluation tools and a patch
that adds the corresponding model, dataset, cached-feature path, final config,
and tests to [FluxVLA](https://github.com/FluxVLA/FluxVLA).

## Layout

- `tools/arm_data`: dataset validation, split creation, and CLIP/DINOv2
  feature caches.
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
pip install -r tools/arm_data/requirements.txt pytest
```

Install a CUDA-enabled PyTorch build appropriate for the host before running
the DINOv2 cache or retrieval commands. The data tools' requirements file does
not pin PyTorch because that version must match the local CUDA runtime.

## Reproduce the selected result

The strongest result is not the learned CLIP head. It is a camera-only,
non-parametric DINOv2 visual-memory ensemble selected on validation:

- 72.5% side-view retrieval with `k=16`, time weight `0.1`, and smoothing 25;
- 27.5% front+side causal retrieval with `k=4`, time weight `0.1`, history
  offsets `0,30,60,90,120`, and smoothing 21.

It has no learned checkpoint. Its memory bank is the frozen DINOv2 features of
the 80 training episodes and their annotated progress. The commands below
reproduce the validation and sealed-test artifacts from a local copy of the
100-episode, 30,000-frame `dataset-manual-test` dataset.

First cache both camera videos in front/side order:

```bash
ARM_DATASET=dataset-manual-test
ARM_FEATURES=cache/arm_dinov2_front_side_features.npy
ARM_SPLIT=splits/manual_failure_recovery_split.json
ARM_RUNS=results/dino_retrieval_final

python3 tools/arm_data/cache_dinov2_features.py \
  --videos \
    "$ARM_DATASET/videos/observation.images.front/chunk-000/file-000.mp4" \
    "$ARM_DATASET/videos/observation.images.side/chunk-000/file-000.mp4" \
  --output "$ARM_FEATURES" \
  --model facebook/dinov2-base \
  --batch-size 128 \
  --expected-frames 30000 \
  --device cuda:0
```

Then retrieve progress from the fixed training bank, ensemble the two selected
estimators, and run the strict checks:

```bash
for ARM_QUERY in val test; do
  mkdir -p "$ARM_RUNS/$ARM_QUERY/single" "$ARM_RUNS/$ARM_QUERY/temporal"

  python3 tools/arm_eval/diagnose_feature_progress.py \
    --dataset-root "$ARM_DATASET" \
    --feature-path "$ARM_FEATURES" \
    --split-file "$ARM_SPLIT" \
    --split "$ARM_QUERY" \
    --output-dir "$ARM_RUNS/$ARM_QUERY/single" \
    --views side --ks 16 --time-weights 0.1 --smoothings 25 \
    --history-offsets 0 --device cuda

  python3 tools/arm_eval/diagnose_feature_progress.py \
    --dataset-root "$ARM_DATASET" \
    --feature-path "$ARM_FEATURES" \
    --split-file "$ARM_SPLIT" \
    --split "$ARM_QUERY" \
    --output-dir "$ARM_RUNS/$ARM_QUERY/temporal" \
    --views concat --ks 4 --time-weights 0.1 --smoothings 21 \
    --history-offsets 0,30,60,90,120 --device cuda

  python3 tools/arm_eval/combine_progress_artifacts.py \
    --input 0.725 "$ARM_RUNS/$ARM_QUERY/single/${ARM_QUERY}_side_k16_time0.1_smooth25.json" \
    --input 0.275 "$ARM_RUNS/$ARM_QUERY/temporal/${ARM_QUERY}_concat_k4_time0.1_smooth21.json" \
    --output "$ARM_RUNS/$ARM_QUERY.artifact.json"

  python3 tools/arm_eval/evaluate_progress_fidelity.py \
    "$ARM_RUNS/$ARM_QUERY.artifact.json" \
    --output "$ARM_RUNS/$ARM_QUERY.strict.json"
done
```

Expected headline results are:

| split | frame-weighted MAE | regression recall | regression precision |
|---|---:|---:|---:|
| validation | 0.0554 | 0.75 | 0.4286 |
| test | 0.0497 | 0.75 | 0.75 |

Both strict reports should finish with `overall: PASS`. The test result was
opened once after model selection; do not tune ensemble settings against it.
An end-to-end rerun from the raw MP4s produced MAE 0.055397/0.049698 on
validation/test. Last-digit variation is expected across compatible
PyTorch/Transformers builds because the feature cache is stored as float16.

The fitted training-bank result also passes, but leave-one-training-episode-out
stress does not. See `docs/memo.md` for that limitation and interpretation.

## Learned FluxVLA ARM model

PyTorch and TorchVision should match the FluxVLA environment. To reproduce the
learned ARM model, apply the included patch to the pinned upstream revision:

```bash
git clone https://github.com/FluxVLA/FluxVLA.git
cd FluxVLA
git checkout 61509d3ea28aa977c3b3e4563e96fce406bb4878
git apply ../patches/fluxvla-arm.patch
```

The patch contains one self-contained learned configuration:

```text
configs/arm/arm_clip_manual_jointless_multiview_concat275_cached_zero_bias.py
```

Its default paths are portable. Override them when needed:

```bash
export ARM_DATA_ROOT=/path/to/dataset-manual-test
export ARM_CLIP_FEATURES=/path/to/arm_clip_front_side_features.npy
export ARM_CLIP_CHECKPOINT=/path/to/clip-vit-base-patch32
```

## Test

```bash
pytest -q tools/arm_data/tests tools/arm_eval/tests
```

The test suite skips checks whose optional video, PyArrow, or training
dependencies are unavailable. The trimmed standalone suite currently reports
124 passed and 12 skipped.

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
