#!/usr/bin/env python3
"""Integrity checks for the unpacked kuka_assemble ARM LeRobot v3 export.

Validates that the metadata, the frame table and the encoded videos agree with
each other, that the annotated ``progress`` column is usable as an ARM training
signal, and that AV1 clips decode with the backends FluxVLA actually uses.

Two properties of this export are labelling facts rather than defects and are
reported at severity ``info``: progress decreases inside four episodes (the only
source of ``-1`` interval supervision) and six episodes reach progress 1.0
without an annotator-marked completion.

Writes a JSON report next to the dataset and exits non-zero if any error-level
check fails.

Usage::

    tools/arm_data/.venv/bin/python tools/arm_data/validate_dataset.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / 'datasets' / 'kuka_assemble_arm_v3'
REPORT_FILENAME = 'validation_report.json'

EXPECTED_ACTION_DIM = 7
EXPECTED_STATE_DIM = 10
COMPLETION_PROGRESS = 1.0

# progress is stored as float32, so compare it against the manifest's float64
# max_progress with a matching slack.
MAX_PROGRESS_TOLERANCE = 1e-6

# Video segment boundaries are quantised to the frame grid, so allow one frame
# of slack when comparing episode timestamps against the container duration.
DEFAULT_TIMESTAMP_TOLERANCE_S = 1.0 / 30.0

MAX_REPORTED_EPISODES = 32


# --------------------------------------------------------------------------- #
# Check bookkeeping
# --------------------------------------------------------------------------- #
@dataclass
class CheckResult:
    name: str
    passed: bool
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    severity: str = 'error'

    def as_dict(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'passed': self.passed,
            'severity': self.severity,
            'summary': self.summary,
            'details': self.details,
        }


def _truncate(values: Sequence[Any]) -> List[Any]:
    """Keep reports readable when a check fails for many episodes."""
    listed = list(values)
    if len(listed) <= MAX_REPORTED_EPISODES:
        return listed
    return listed[:MAX_REPORTED_EPISODES] + [f'... +{len(listed) - MAX_REPORTED_EPISODES} more']


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #
@dataclass
class Dataset:
    root: Path
    info: Dict[str, Any]
    manifest: Optional[Dict[str, Any]]
    episodes: Any  # pyarrow.Table, one row per episode
    frames: Any  # pyarrow.Table, one row per frame
    camera_keys: Tuple[str, ...]
    data_files: Tuple[Path, ...]


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _camera_keys(info: Mapping[str, Any]) -> Tuple[str, ...]:
    features = info.get('features', {})
    return tuple(
        key for key, spec in features.items() if spec.get('dtype') == 'video')


def _episode_column(table: Any, name: str) -> Optional[np.ndarray]:
    if name not in table.column_names:
        return None
    return table.column(name).to_numpy(zero_copy_only=False)


def _data_file_path(root: Path, info: Mapping[str, Any], chunk_index: int,
                    file_index: int) -> Path:
    template = str(info['data_path'])
    return root / template.format(chunk_index=chunk_index,
                                  file_index=file_index)


def video_file_path(root: Path, info: Mapping[str, Any], video_key: str,
                    chunk_index: int, file_index: int) -> Path:
    """Resolve a LeRobot v3 video path the same way FluxVLA does."""
    template = str(info['video_path'])
    return root / template.format(video_key=video_key,
                                  chunk_index=chunk_index,
                                  file_index=file_index)


def load_dataset(root: Path) -> Dataset:
    info = _read_json(root / 'meta' / 'info.json')

    manifest_path = root / 'meta' / 'arm_export_manifest.json'
    manifest = _read_json(manifest_path) if manifest_path.exists() else None

    episode_files = sorted((root / 'meta' / 'episodes').rglob('*.parquet'))
    if not episode_files:
        raise FileNotFoundError(f'no episode metadata parquet under {root}')
    episodes = pq.read_table(episode_files).sort_by('episode_index')

    chunk_index = _episode_column(episodes, 'data/chunk_index')
    file_index = _episode_column(episodes, 'data/file_index')
    if chunk_index is None or file_index is None:
        raise ValueError('episode metadata is missing data/chunk_index or '
                         'data/file_index')
    referenced = sorted({(int(c), int(f))
                         for c, f in zip(chunk_index, file_index)})
    data_files = tuple(
        _data_file_path(root, info, c, f) for c, f in referenced)
    missing = [str(p) for p in data_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f'missing data parquet files: {missing}')

    frames = pq.read_table(list(data_files)).sort_by([('episode_index',
                                                       'ascending'),
                                                      ('frame_index',
                                                       'ascending')])
    return Dataset(root=root,
                   info=info,
                   manifest=manifest,
                   episodes=episodes,
                   frames=frames,
                   camera_keys=_camera_keys(info),
                   data_files=data_files)


def episode_slices(episode_index: np.ndarray) -> Dict[int, Tuple[int, int]]:
    """Map episode index to the ``[start, stop)`` row range in the frame table."""
    boundaries = np.flatnonzero(np.diff(episode_index)) + 1
    starts = np.concatenate(([0], boundaries))
    stops = np.concatenate((boundaries, [episode_index.size]))
    return {
        int(episode_index[start]): (int(start), int(stop))
        for start, stop in zip(starts, stops)
    }


# --------------------------------------------------------------------------- #
# ffprobe / decode helpers
# --------------------------------------------------------------------------- #
@dataclass
class VideoProbe:
    codec: Optional[str]
    duration: Optional[float]
    nb_frames: Optional[int]
    width: Optional[int]
    height: Optional[int]


def ffprobe_video(path: Path) -> VideoProbe:
    command = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,width,height,nb_frames,duration', '-show_entries',
        'format=duration', '-of', 'json',
        str(path)
    ]
    completed = subprocess.run(command,
                               capture_output=True,
                               text=True,
                               check=True)
    payload = json.loads(completed.stdout)
    streams = payload.get('streams') or [{}]
    stream = streams[0]

    def _as_float(value: Any) -> Optional[float]:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _as_int(value: Any) -> Optional[int]:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    duration = _as_float(stream.get('duration'))
    if duration is None:
        duration = _as_float((payload.get('format') or {}).get('duration'))
    return VideoProbe(codec=stream.get('codec_name'),
                      duration=duration,
                      nb_frames=_as_int(stream.get('nb_frames')),
                      width=_as_int(stream.get('width')),
                      height=_as_int(stream.get('height')))


def _decode_with_torchcodec(path: Path, timestamp: float) -> Dict[str, Any]:
    from torchcodec.decoders import VideoDecoder  # noqa: PLC0415

    decoder = VideoDecoder(str(path), device='cpu', seek_mode='approximate')
    index = round(timestamp * float(decoder.metadata.average_fps))
    batch = decoder.get_frames_at(indices=[index])
    frame = batch.data[0]
    return {
        'frame_shape': list(frame.shape),
        'frame_pts_s': float(batch.pts_seconds[0]),
        'dtype': str(frame.dtype),
    }


def _decode_with_torchvision_pyav(path: Path, timestamp: float) -> Dict[str, Any]:
    """Mirror ``decode_video_frames_torchvision`` with ``backend='pyav'``.

    This is the exact fallback FluxVLA takes when torchcodec is missing or
    raises: ``torchvision.set_video_backend`` followed by a
    ``torchvision.io.VideoReader`` seek. The torchvision video API is deprecated
    and was removed in torchvision 0.24, so it has to be probed through
    torchvision rather than through PyAV directly.
    """
    import torchvision  # noqa: PLC0415

    torchvision.set_video_backend('pyav')
    reader = torchvision.io.VideoReader(str(path), 'video')
    reader.seek(timestamp, keyframes_only=True)
    try:
        for frame in reader:
            data = frame['data']
            return {
                'frame_shape': list(data.shape),
                'frame_pts_s': float(frame['pts']),
                'dtype': str(data.dtype),
                'torchvision_version': torchvision.__version__,
            }
    finally:
        reader.container.close()
    raise RuntimeError(f'no frame decoded from {path}')


def _decode_with_pyav(path: Path, timestamp: float) -> Dict[str, Any]:
    """Decode straight through PyAV.

    FluxVLA never calls PyAV directly, so this is a diagnostic only: it
    separates "libdav1d cannot decode this stream" from "the torchvision video
    API is unavailable in this environment".
    """
    import av  # noqa: PLC0415

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(timestamp / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            array = frame.to_ndarray(format='rgb24')
            return {
                'frame_shape': list(array.shape),
                'frame_pts_s': float(frame.pts * stream.time_base),
                'dtype': str(array.dtype),
                'decoder': stream.codec_context.name,
            }
    raise RuntimeError(f'no frame decoded from {path}')


# FluxVLA (fluxvla/datasets/utils/video_decode.py:189) selects torchcodec when
# importable and otherwise falls back to decode_video_frames_torchvision with
# backend='pyav'; the same fallback runs when torchcodec raises. Both of those
# code paths must work here, so probe them in FluxVLA's own order. The raw PyAV
# probe is a diagnostic that FluxVLA itself never uses.
FLUXVLA_DECODE_BACKENDS: Tuple[str, ...] = ('torchcodec', 'torchvision_pyav')

DECODE_BACKENDS: Tuple[Tuple[str, Callable[[Path, float], Dict[str, Any]]],
                       ...] = (
                           ('torchcodec', _decode_with_torchcodec),
                           ('torchvision_pyav', _decode_with_torchvision_pyav),
                           ('pyav', _decode_with_pyav),
                       )


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_totals(dataset: Dataset) -> CheckResult:
    info_episodes = int(dataset.info['total_episodes'])
    info_frames = int(dataset.info['total_frames'])
    meta_episodes = dataset.episodes.num_rows
    meta_frames = int(np.sum(_episode_column(dataset.episodes, 'length')))
    data_frames = dataset.frames.num_rows

    details = {
        'info_total_episodes': info_episodes,
        'info_total_frames': info_frames,
        'meta_episode_rows': meta_episodes,
        'meta_length_sum': meta_frames,
        'data_parquet_rows': data_frames,
        'data_files': [str(p.relative_to(dataset.root)) for p in dataset.data_files],
    }
    mismatches = []
    if info_episodes != meta_episodes:
        mismatches.append('info.total_episodes != meta episode rows')
    if info_frames != meta_frames:
        mismatches.append('info.total_frames != sum(meta episode length)')
    if info_frames != data_frames:
        mismatches.append('info.total_frames != data parquet rows')
    details['mismatches'] = mismatches

    return CheckResult(
        name='totals',
        passed=not mismatches,
        summary=(f'{info_episodes} episodes / {info_frames} frames consistent '
                 'across info.json, meta/episodes and data parquet'
                 if not mismatches else '; '.join(mismatches)),
        details=details)


def check_episode_ranges(dataset: Dataset,
                         slices: Mapping[int, Tuple[int, int]]) -> CheckResult:
    episode_index = _episode_column(dataset.episodes, 'episode_index')
    lengths = _episode_column(dataset.episodes, 'length')
    from_index = _episode_column(dataset.episodes, 'dataset_from_index')
    to_index = _episode_column(dataset.episodes, 'dataset_to_index')

    expected = np.arange(dataset.episodes.num_rows, dtype=episode_index.dtype)
    non_contiguous = [] if np.array_equal(episode_index, expected) else _truncate(
        [int(e) for e in episode_index])

    bad_lengths: List[Dict[str, int]] = []
    bad_ranges: List[Dict[str, int]] = []
    cursor = 0
    for idx, length, start, stop in zip(episode_index, lengths, from_index,
                                        to_index):
        idx, length = int(idx), int(length)
        start, stop = int(start), int(stop)
        if stop - start != length:
            bad_ranges.append({
                'episode_index': idx,
                'dataset_from_index': start,
                'dataset_to_index': stop,
                'length': length,
            })
        if start != cursor:
            bad_ranges.append({
                'episode_index': idx,
                'expected_from_index': cursor,
                'dataset_from_index': start,
            })
        cursor = stop
        observed = slices.get(idx)
        if observed is None or observed[1] - observed[0] != length:
            bad_lengths.append({
                'episode_index': idx,
                'meta_length': length,
                'data_rows': 0 if observed is None else observed[1] - observed[0],
            })

    failures = bool(non_contiguous or bad_lengths or bad_ranges)
    return CheckResult(
        name='episode_ranges',
        passed=not failures,
        summary=('episode indices are 0..N-1 and dataset_from/to_index match '
                 'the per-episode row counts' if not failures else
                 f'{len(bad_lengths)} length mismatches, '
                 f'{len(bad_ranges)} range mismatches'),
        details={
            'non_contiguous_episode_indices': non_contiguous,
            'length_mismatches': _truncate(bad_lengths),
            'range_mismatches': _truncate(bad_ranges),
        })


def check_frame_indexing(dataset: Dataset,
                         slices: Mapping[int, Tuple[int, int]]) -> CheckResult:
    """Frames must be a contiguous, fps-aligned prefix of each episode.

    FluxVLA reads frame ``t`` at ``from_timestamp + t / fps``, so a gap in
    ``frame_index`` or a ``timestamp`` off the fps grid would silently sample
    the wrong video frame.
    """
    fps = float(dataset.info['fps'])
    global_index = dataset.frames.column('index').to_numpy(zero_copy_only=False)
    frame_index = dataset.frames.column('frame_index').to_numpy(
        zero_copy_only=False)
    timestamp = dataset.frames.column('timestamp').to_numpy(
        zero_copy_only=False).astype(np.float64)

    index_ok = bool(
        np.array_equal(global_index, np.arange(global_index.size,
                                               dtype=global_index.dtype)))
    non_contiguous: List[int] = []
    off_grid: List[Dict[str, Any]] = []
    for episode, (start, stop) in sorted(slices.items()):
        local = frame_index[start:stop]
        if not np.array_equal(local, np.arange(local.size, dtype=local.dtype)):
            non_contiguous.append(episode)
        error = float(np.abs(timestamp[start:stop] - local / fps).max())
        if error > 0.5 / fps:
            off_grid.append({'episode_index': episode, 'max_error_s': error})

    passed = index_ok and not non_contiguous and not off_grid
    return CheckResult(
        name='frame_indexing',
        passed=passed,
        summary=('index is a global 0..N-1 range, frame_index restarts at 0 '
                 'per episode and timestamp matches frame_index / fps'
                 if passed else
                 f'index_contiguous={index_ok}, '
                 f'{len(non_contiguous)} episodes with gaps, '
                 f'{len(off_grid)} episodes off the fps grid'),
        details={
            'global_index_contiguous': index_ok,
            'episodes_with_frame_index_gaps': _truncate(non_contiguous),
            'episodes_off_fps_grid': _truncate(off_grid),
        })


def check_video_files(dataset: Dataset) -> Tuple[CheckResult, Dict[str, Path]]:
    """Resolve every episode/camera video reference; return the unique paths."""
    episode_index = _episode_column(dataset.episodes, 'episode_index')
    missing: List[Dict[str, Any]] = []
    unresolved: List[Dict[str, Any]] = []
    resolved: Dict[str, Path] = {}
    references = 0

    for camera in dataset.camera_keys:
        chunks = _episode_column(dataset.episodes, f'videos/{camera}/chunk_index')
        files = _episode_column(dataset.episodes, f'videos/{camera}/file_index')
        if chunks is None or files is None:
            unresolved.append({'camera': camera, 'reason': 'missing index columns'})
            continue
        for idx, chunk, file_idx in zip(episode_index, chunks, files):
            references += 1
            path = video_file_path(dataset.root, dataset.info, camera,
                                   int(chunk), int(file_idx))
            if not path.exists():
                missing.append({
                    'episode_index': int(idx),
                    'camera': camera,
                    'path': str(path),
                })
            else:
                resolved[str(path)] = path

    failures = bool(missing or unresolved)
    return CheckResult(
        name='video_files_exist',
        passed=not failures,
        summary=(f'{references} episode/camera references across '
                 f'{len(dataset.camera_keys)} cameras resolve to '
                 f'{len(resolved)} existing mp4 files' if not failures else
                 f'{len(missing)} unresolved video references'),
        details={
            'cameras': list(dataset.camera_keys),
            'references_checked': references,
            'unique_files': sorted(
                str(Path(p).relative_to(dataset.root)) for p in resolved),
            'missing': _truncate(missing),
            'unresolved_cameras': unresolved,
        }), resolved


def check_video_timestamps(dataset: Dataset, probes: Mapping[str, VideoProbe],
                           tolerance_s: float) -> CheckResult:
    episode_index = _episode_column(dataset.episodes, 'episode_index')
    lengths = _episode_column(dataset.episodes, 'length')
    fps = float(dataset.info['fps'])

    violations: List[Dict[str, Any]] = []
    span_mismatches: List[Dict[str, Any]] = []

    for camera in dataset.camera_keys:
        chunks = _episode_column(dataset.episodes, f'videos/{camera}/chunk_index')
        files = _episode_column(dataset.episodes, f'videos/{camera}/file_index')
        starts = _episode_column(dataset.episodes,
                                 f'videos/{camera}/from_timestamp')
        stops = _episode_column(dataset.episodes, f'videos/{camera}/to_timestamp')
        if any(column is None for column in (chunks, files, starts, stops)):
            violations.append({'camera': camera, 'reason': 'missing columns'})
            continue
        for idx, length, chunk, file_idx, start, stop in zip(
                episode_index, lengths, chunks, files, starts, stops):
            path = video_file_path(dataset.root, dataset.info, camera,
                                   int(chunk), int(file_idx))
            probe = probes.get(str(path))
            if probe is None or probe.duration is None:
                violations.append({
                    'episode_index': int(idx),
                    'camera': camera,
                    'reason': 'no ffprobe duration',
                    'path': str(path),
                })
                continue
            start, stop = float(start), float(stop)
            reason = None
            if start < -tolerance_s:
                reason = 'from_timestamp < 0'
            elif stop < start:
                reason = 'to_timestamp < from_timestamp'
            elif stop > probe.duration + tolerance_s:
                reason = 'to_timestamp beyond container duration'
            if reason is not None:
                violations.append({
                    'episode_index': int(idx),
                    'camera': camera,
                    'reason': reason,
                    'from_timestamp': start,
                    'to_timestamp': stop,
                    'duration_s': probe.duration,
                    'path': str(path.relative_to(dataset.root)),
                })
            # Frame ``t`` of an episode is read at ``from_timestamp + t / fps``,
            # so the segment must be at least as long as the episode. The
            # exporter copies video streams, so a segment may be longer than
            # the retained data rows; that is harmless and only informational.
            span_frames = int(round((stop - start) * fps))
            if span_frames < int(length):
                violations.append({
                    'episode_index': int(idx),
                    'camera': camera,
                    'reason': 'video segment shorter than episode',
                    'span_frames': span_frames,
                    'length': int(length),
                })
            elif span_frames != int(length):
                span_mismatches.append({
                    'episode_index': int(idx),
                    'camera': camera,
                    'span_frames': span_frames,
                    'length': int(length),
                })

    return CheckResult(
        name='video_timestamp_bounds',
        passed=not violations,
        summary=('every episode from/to timestamp lies inside the referenced '
                 'mp4 duration and spans at least the episode length'
                 if not violations else
                 f'{len(violations)} timestamp violations'),
        details={
            'tolerance_s': tolerance_s,
            'violations': _truncate(violations),
            'longer_than_episode_count': len(span_mismatches),
            'longer_than_episode': _truncate(span_mismatches),
        })


def check_video_codecs(dataset: Dataset,
                       probes: Mapping[str, VideoProbe]) -> CheckResult:
    expected: Dict[str, Dict[str, Any]] = {}
    for camera in dataset.camera_keys:
        spec = dataset.info['features'][camera].get('info', {})
        expected[camera] = {
            'codec': spec.get('video.codec'),
            'height': spec.get('video.height'),
            'width': spec.get('video.width'),
        }

    mismatches: List[Dict[str, Any]] = []
    summaries: Dict[str, Dict[str, Any]] = {}
    for path_str, probe in sorted(probes.items()):
        relative = str(Path(path_str).relative_to(dataset.root))
        camera = Path(path_str).parts[-3]
        summaries[relative] = {
            'codec': probe.codec,
            'duration_s': probe.duration,
            'nb_frames': probe.nb_frames,
            'width': probe.width,
            'height': probe.height,
        }
        declared = expected.get(camera)
        if declared is None:
            continue
        if probe.codec != declared['codec']:
            mismatches.append({
                'path': relative,
                'declared_codec': declared['codec'],
                'probed_codec': probe.codec,
            })
        if (probe.width, probe.height) != (declared['width'],
                                           declared['height']):
            mismatches.append({
                'path': relative,
                'declared_size': [declared['width'], declared['height']],
                'probed_size': [probe.width, probe.height],
            })

    return CheckResult(
        name='video_codecs',
        passed=not mismatches,
        summary=('all mp4 streams match the codec and frame size declared in '
                 'info.json' if not mismatches else
                 f'{len(mismatches)} codec/size mismatches'),
        details={
            'declared': expected,
            'probed': summaries,
            'mismatches': mismatches,
        })


def check_feature_dims(dataset: Dataset,
                       slices: Mapping[int, Tuple[int, int]]) -> CheckResult:
    features = dataset.info['features']
    expected_names = ('action', 'observation.state')
    available_names = tuple(name for name in expected_names if name in features)
    if not available_names:
        camera_only = dataset.info.get('robot_type') == 'camera_only'
        return CheckResult(
            name='feature_dims',
            passed=camera_only,
            summary=('camera-only dataset intentionally has no action or '
                     'observation.state features' if camera_only else
                     'action and observation.state features are both absent'),
            details={
                'robot_type': dataset.info.get('robot_type'),
                'declared_shapes': {},
                'observed': {},
                'problems': ([] if camera_only else [{
                    'reason': 'missing action and observation.state features'
                }]),
            })

    declared = {
        name: list(features[name]['shape']) for name in available_names
    }
    expectations = {
        'action': EXPECTED_ACTION_DIM,
        'observation.state': EXPECTED_STATE_DIM,
    }

    problems: List[Dict[str, Any]] = []
    observed: Dict[str, Any] = {}
    for name, expected_dim in expectations.items():
        if name not in features:
            problems.append({
                'feature': name,
                'reason': 'feature absent',
                'expected_shape': [expected_dim],
            })
            continue
        if declared[name] != [expected_dim]:
            problems.append({
                'feature': name,
                'reason': 'info.json shape mismatch',
                'declared_shape': declared[name],
                'expected_shape': [expected_dim],
            })
        column = dataset.frames.column(name)
        null_count = column.null_count
        widths = pc.list_value_length(column).to_numpy(zero_copy_only=False)
        unique_widths = sorted({int(w) for w in np.unique(widths)})
        observed[name] = {
            'null_rows': int(null_count),
            'row_widths': unique_widths,
        }
        offending = np.flatnonzero(widths != expected_dim)
        if null_count or offending.size:
            episodes = sorted({
                episode
                for episode, (start, stop) in slices.items()
                if np.any((offending >= start) & (offending < stop))
            })
            problems.append({
                'feature': name,
                'reason': 'row width != expected dim' if offending.size else
                          'null rows',
                'expected_dim': expected_dim,
                'offending_rows': int(offending.size),
                'episodes': _truncate(episodes),
            })

    return CheckResult(
        name='feature_dims',
        passed=not problems,
        summary=(f'observation.state dim {EXPECTED_STATE_DIM} and action dim '
                 f'{EXPECTED_ACTION_DIM} on all {dataset.frames.num_rows} rows'
                 if not problems else f'{len(problems)} dimension problems'),
        details={
            'declared_shapes': declared,
            'observed': observed,
            'problems': problems,
        })


def check_progress_values(dataset: Dataset,
                          slices: Mapping[int, Tuple[int, int]],
                          progress: np.ndarray) -> CheckResult:
    null_count = int(dataset.frames.column('progress').null_count)
    nan_rows = int(np.count_nonzero(~np.isfinite(progress)))
    out_of_range = np.flatnonzero((progress < 0.0) | (progress > 1.0))
    out_of_range_episodes = sorted({
        episode
        for episode, (start, stop) in slices.items()
        if np.any((out_of_range >= start) & (out_of_range < stop))
    })
    problems = bool(null_count or nan_rows or out_of_range.size)
    return CheckResult(
        name='progress_values',
        passed=not problems,
        summary=('progress is finite, non-null and inside [0, 1]' if not
                 problems else f'{null_count} nulls, {nan_rows} non-finite '
                 f'rows and {out_of_range.size} out-of-range rows'),
        details={
            'null_rows': null_count,
            'non_finite_rows': nan_rows,
            'min': float(progress.min()),
            'max': float(progress.max()),
            'out_of_range_rows': int(out_of_range.size),
            'out_of_range_episodes': _truncate(out_of_range_episodes),
        })


def check_progress_starts(slices: Mapping[int, Tuple[int, int]],
                          progress: np.ndarray) -> CheckResult:
    """Report partial demonstrations that begin after progress zero.

    A non-zero start is valid for relative-advantage supervision, but absolute
    reconstruction anchors at zero and therefore cannot recover that initial
    offset. Keep it visible without rejecting otherwise valid human demos.
    """
    nonzero = [{
        'episode_index': episode,
        'first_progress': float(progress[start]),
    } for episode, (start, _) in sorted(slices.items())
               if progress[start] != 0.0]
    return CheckResult(
        name='progress_starts',
        passed=not nonzero,
        severity='info',
        summary=('every episode starts at progress 0.0' if not nonzero else
                 f'{len(nonzero)} partial demonstrations start above 0.0'),
        details={'episodes_not_starting_at_zero': _truncate(nonzero)},
    )


def check_progress_regressions(slices: Mapping[int, Tuple[int, int]],
                               progress: np.ndarray,
                               severity: str) -> CheckResult:
    """Enumerate episodes whose annotated progress decreases.

    ARM's interval head predicts ``{-1, 0, +1}``; the ``-1`` class exists
    precisely for regressive segments, so decreasing progress is valid data and
    is reported informationally. ``--strict-monotonic-progress`` promotes it to
    a failure for anyone who wants the stricter reading.
    """
    regressive: List[Dict[str, Any]] = []
    for episode, (start, stop) in sorted(slices.items()):
        deltas = np.diff(progress[start:stop].astype(np.float64))
        decreasing = np.flatnonzero(deltas < 0.0)
        if decreasing.size == 0:
            continue
        regressive.append({
            'episode_index': episode,
            'decreasing_steps': int(decreasing.size),
            'min_delta': float(deltas.min()),
            'total_decrease': float(-deltas[decreasing].sum()),
            'first_frame_index': int(decreasing[0]),
            'last_frame_index': int(decreasing[-1]),
        })

    episodes = [entry['episode_index'] for entry in regressive]
    if severity == 'info':
        passed = True
        summary = (
            f'{len(regressive)} episodes carry decreasing progress '
            f'({", ".join(str(e) for e in episodes)}) — the only source of -1 '
            'interval supervision' if regressive else
            'no episode carries decreasing progress, so there is no -1 '
            'interval supervision anywhere in the dataset')
    else:
        passed = not regressive
        summary = ('progress is non-decreasing within every episode'
                   if passed else
                   f'{len(regressive)} episodes contain decreasing progress: '
                   + ', '.join(str(e) for e in episodes))

    return CheckResult(
        name='progress_regressions',
        passed=passed,
        severity=severity,
        summary=summary,
        details={
            'regressive_episodes': episodes,
            'regressive_episode_count': len(episodes),
            'per_episode': _truncate(regressive),
        })


@dataclass
class CompletionState:
    """Who reaches progress 1.0, per the frame table and per the manifest."""
    reaching_completion: List[int]
    manifest_reaching_completion: List[int]
    marked: List[int]
    max_progress_mismatches: List[Dict[str, Any]]


def completion_state(dataset: Dataset, slices: Mapping[int, Tuple[int, int]],
                     progress: np.ndarray,
                     tolerance: float) -> CompletionState:
    observed_max = {
        episode: float(progress[start:stop].max())
        for episode, (start, stop) in slices.items()
    }
    reaching = sorted(episode for episode, value in observed_max.items()
                      if value >= COMPLETION_PROGRESS)

    manifest_details = (dataset.manifest or {}).get('episode_detail', ())
    marked: List[int] = []
    manifest_reaching: List[int] = []
    mismatches: List[Dict[str, Any]] = []
    for entry in manifest_details:
        index = int(entry['episode_index'])
        declared = float(entry.get('max_progress', 0.0))
        if (entry.get('completion') or {}).get('state') == 'marked':
            marked.append(index)
        if declared >= COMPLETION_PROGRESS:
            manifest_reaching.append(index)
        if index in observed_max and abs(observed_max[index] -
                                         declared) > tolerance:
            mismatches.append({
                'episode_index': index,
                'data_max_progress': observed_max[index],
                'manifest_max_progress': declared,
            })
    return CompletionState(reaching_completion=reaching,
                           manifest_reaching_completion=sorted(manifest_reaching),
                           marked=sorted(marked),
                           max_progress_mismatches=mismatches)


def check_progress_completions(dataset: Dataset,
                               state: CompletionState) -> CheckResult:
    """The frame table and the manifest must agree on per-episode max progress.

    This is the integrity property: whether a completion was *marked* by the
    annotator is a separate, informational question (see
    ``check_completion_marking``).
    """
    details: Dict[str, Any] = {
        'completion_progress': COMPLETION_PROGRESS,
        'episodes_reaching_completion': state.reaching_completion,
        'episodes_reaching_completion_count': len(state.reaching_completion),
        'manifest_max_progress_reaching_completion':
            state.manifest_reaching_completion,
        'max_progress_mismatches': _truncate(state.max_progress_mismatches),
    }

    if dataset.manifest is None:
        return CheckResult(
            name='progress_completions',
            passed=False,
            summary='meta/arm_export_manifest.json missing; cannot cross-check '
                    'per-episode max progress',
            details=details)

    agrees = (state.reaching_completion == state.manifest_reaching_completion
              and not state.max_progress_mismatches)
    return CheckResult(
        name='progress_completions',
        passed=agrees,
        summary=(f'{len(state.reaching_completion)} episodes reach progress '
                 '1.0 in the frame table, matching the per-episode '
                 'max_progress the manifest declares' if agrees else
                 f'{len(state.max_progress_mismatches)} episodes disagree with '
                 'the manifest max_progress'),
        details=details)


def check_completion_marking(dataset: Dataset,
                             state: CompletionState) -> CheckResult:
    """Report which completed episodes carry an annotator-marked completion.

    Episodes that reach 1.0 without a marked completion came through the
    exporter's never-completion scaling path, so their success-head ground truth
    is weaker than the marked ones. That is a labelling property, not a
    corruption, so it is informational.
    """
    unmarked_but_complete = sorted(
        set(state.reaching_completion) - set(state.marked))
    marked_but_incomplete = sorted(
        set(state.marked) - set(state.reaching_completion))
    details = {
        'manifest_marked_completions': state.marked,
        'manifest_marked_completions_count': len(state.marked),
        'manifest_declared_marked_total':
            (dataset.manifest or {}).get('totals', {}).get('marked_completions'),
        'reaching_completion_without_marked_completion': unmarked_but_complete,
        'marked_completion_not_reaching_completion': marked_but_incomplete,
    }
    return CheckResult(
        name='completion_marking',
        passed=True,
        severity='info',
        summary=(f'{len(state.marked)} of {len(state.reaching_completion)} '
                 'episodes reaching progress 1.0 carry an annotator-marked '
                 f'completion; unmarked but complete: {unmarked_but_complete}'
                 if unmarked_but_complete else
                 f'all {len(state.marked)} episodes reaching progress 1.0 '
                 'carry an annotator-marked completion'),
        details=details)


def check_av1_decode(dataset: Dataset, probes: Mapping[str, VideoProbe],
                     clip: Optional[Path]) -> List[CheckResult]:
    """Decode one frame with every backend and report primary vs fallback.

    FluxVLA runs on torchcodec and only reaches the torchvision/pyav path when
    torchcodec is absent or raises, so a broken fallback is a warning while a
    broken primary is a failure.
    """
    if clip is None:
        candidates = sorted(probes)
        if not candidates:
            return [
                CheckResult(name='av1_decode',
                            passed=False,
                            summary='no video files available to decode',
                            details={})
            ]
        clip = Path(candidates[0])

    probe = probes.get(str(clip)) or ffprobe_video(clip)
    timestamp = min(10.0, (probe.duration or 1.0) / 2.0)

    attempts: Dict[str, Dict[str, Any]] = {}
    working: List[str] = []
    for name, decode in DECODE_BACKENDS:
        try:
            result = decode(clip, timestamp)
        except Exception as err:  # noqa: BLE001 - backends fail in many ways
            attempts[name] = {
                'backend': name,
                'ok': False,
                'error': f'{type(err).__name__}: {err}'.splitlines()[0],
            }
            continue
        attempts[name] = {'backend': name, 'ok': True, **result}
        working.append(name)

    shared = {
        'clip': str(clip.relative_to(dataset.root)),
        'codec': probe.codec,
        'duration_s': probe.duration,
        'seek_timestamp_s': timestamp,
    }
    primary, fallback = FLUXVLA_DECODE_BACKENDS
    primary_ok = attempts[primary]['ok']
    fallback_ok = attempts[fallback]['ok']

    results = [
        CheckResult(
            name='av1_decode',
            passed=primary_ok,
            summary=(f'{probe.codec} single-frame decode at t={timestamp:.2f}s '
                     f'succeeded with {primary} (FluxVLA\'s primary backend)'
                     if primary_ok else
                     f'{primary} did not decode {clip.name} '
                     f'(codec={probe.codec})'),
            details={
                **shared,
                'fluxvla_backend_order': list(FLUXVLA_DECODE_BACKENDS),
                'backends_tried': [name for name, _ in DECODE_BACKENDS],
                'working_backends': working,
                'attempts': [attempts[name] for name, _ in DECODE_BACKENDS],
            }),
        CheckResult(
            name='av1_decode_fluxvla_fallback',
            passed=fallback_ok,
            severity='warning',
            summary=(f'{fallback} fallback (torchvision.io.VideoReader, the '
                     'path FluxVLA takes when torchcodec is unavailable) '
                     'decoded the clip'
                     if fallback_ok else
                     f'{fallback} fallback unavailable: '
                     f"{attempts[fallback]['error']}"),
            details={
                **shared,
                'backend': fallback,
                'mirrors': 'fluxvla/datasets/utils/video_decode.py '
                           'decode_video_frames_torchvision(backend="pyav")',
                'attempt': attempts[fallback],
                'raw_pyav_attempt': attempts['pyav'],
            }),
    ]
    return results


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_checks(dataset: Dataset, tolerance_s: float, decode_clip: Optional[Path],
               regression_severity: str) -> List[CheckResult]:
    frame_episode_index = dataset.frames.column('episode_index').to_numpy(
        zero_copy_only=False)
    if np.any(np.diff(frame_episode_index) < 0):
        raise ValueError('frame table is not grouped by episode_index')
    slices = episode_slices(frame_episode_index)
    progress = dataset.frames.column('progress').to_numpy(
        zero_copy_only=False).astype(np.float64)

    results = [
        check_totals(dataset),
        check_episode_ranges(dataset, slices),
        check_frame_indexing(dataset, slices),
    ]
    video_check, resolved = check_video_files(dataset)
    results.append(video_check)

    probes = {path_str: ffprobe_video(path) for path_str, path in resolved.items()}
    results.append(check_video_codecs(dataset, probes))
    results.append(check_video_timestamps(dataset, probes, tolerance_s))
    results.append(check_feature_dims(dataset, slices))
    results.append(check_progress_values(dataset, slices, progress))
    results.append(check_progress_starts(slices, progress))
    results.append(
        check_progress_regressions(slices, progress, regression_severity))

    state = completion_state(dataset, slices, progress,
                             MAX_PROGRESS_TOLERANCE)
    results.append(check_progress_completions(dataset, state))
    results.append(check_completion_marking(dataset, state))
    results.extend(check_av1_decode(dataset, probes, decode_clip))
    return results


def build_report(dataset: Dataset, results: Sequence[CheckResult]) -> Dict[str, Any]:
    failed = [r.name for r in results if not r.passed and r.severity == 'error']
    warned = [r.name for r in results if not r.passed and r.severity == 'warning']
    informational = [r.name for r in results if r.severity == 'info']
    return {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'dataset_root': str(dataset.root),
        'passed': not failed,
        'failed_checks': failed,
        'warning_checks': warned,
        'informational_checks': informational,
        'dataset': {
            'codebase_version': dataset.info.get('codebase_version'),
            'robot_type': dataset.info.get('robot_type'),
            'fps': dataset.info.get('fps'),
            'total_episodes': dataset.info.get('total_episodes'),
            'total_frames': dataset.info.get('total_frames'),
            'camera_keys': list(dataset.camera_keys),
            'annotation_mode': (dataset.manifest or {}).get('annotation_mode'),
            'completion_threshold': (dataset.manifest or {}).get(
                'completion_threshold'),
        },
        'checks': [r.as_dict() for r in results],
    }


def print_summary(report: Mapping[str, Any]) -> None:
    print(f"dataset: {report['dataset_root']}")
    meta = report['dataset']
    print(f"  {meta['codebase_version']} · {meta['robot_type']} · "
          f"{meta['fps']} fps · {meta['total_episodes']} episodes · "
          f"{meta['total_frames']} frames")
    print()
    for check in report['checks']:
        if check['severity'] == 'info':
            marker = 'INFO'
        elif check['passed']:
            marker = 'PASS'
        elif check['severity'] == 'warning':
            marker = 'WARN'
        else:
            marker = 'FAIL'
        print(f"  [{marker}] {check['name']}: {check['summary']}")
    print()
    if report['failed_checks']:
        print(f"FAILED: {', '.join(report['failed_checks'])}")
    else:
        print('All checks passed.')
    if report['warning_checks']:
        print(f"WARNINGS: {', '.join(report['warning_checks'])}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset-root',
                        type=Path,
                        default=DEFAULT_DATASET_ROOT,
                        help='root holding meta/, data/ and videos/')
    parser.add_argument('--report',
                        type=Path,
                        default=None,
                        help=f'report path (default: <root>/{REPORT_FILENAME})')
    parser.add_argument('--timestamp-tolerance-s',
                        type=float,
                        default=DEFAULT_TIMESTAMP_TOLERANCE_S,
                        help='slack when comparing episode timestamps against '
                             'the mp4 duration')
    parser.add_argument('--decode-clip',
                        type=Path,
                        default=None,
                        help='mp4 to use for the AV1 single-frame decode check')
    parser.add_argument('--strict-monotonic-progress',
                        action='store_true',
                        help='fail when progress decreases inside an episode; '
                             'by default regressions are reported as '
                             'informational because they are the only source '
                             'of -1 interval supervision')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.dataset_root.resolve()
    report_path = args.report or (root / REPORT_FILENAME)

    dataset = load_dataset(root)
    results = run_checks(
        dataset,
        tolerance_s=args.timestamp_tolerance_s,
        decode_clip=args.decode_clip,
        regression_severity='error' if args.strict_monotonic_progress else 'info')
    report = build_report(dataset, results)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')

    print_summary(report)
    print(f'report: {report_path}')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
