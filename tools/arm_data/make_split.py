#!/usr/bin/env python3
"""Build the deterministic train/val/test episode split for kuka_assemble.

Episode lengths come from ``meta/episodes/**/*.parquet``, the completion state
from ``meta/arm_export_manifest.json`` and the per-episode progress curve from
``data/**/*.parquet``. Episodes are bucketed into short/median/long length
tertiles and val/test draw an equal share from each bucket, so both held-out
sets span the full duration range instead of collecting whichever episodes
happen to be shortest.

Two episode properties are too scarce to leave to the random fill, so one
episode of each is reserved for val and one for test first:

* **regressive** — progress decreases somewhere inside the episode. Those
  episodes are the only source of ``-1`` interval supervision, so held-out
  three-class interval accuracy is unmeasurable without them.
* **without a marked completion** — the episode reaches progress 1.0 through
  the exporter's never-completion path, so its success-head ground truth is
  weaker and worth evaluating on.

The written document is a pure function of the dataset metadata and the seed:
running the tool twice yields byte-identical JSON.

Usage::

    tools/arm_data/.venv/bin/python tools/arm_data/make_split.py
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import (Any, Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence)

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_ROOT = REPO_ROOT / 'datasets' / 'kuka_assemble_arm_v3'
DEFAULT_OUTPUT = REPO_ROOT / 'splits' / 'kuka_assemble_split.json'

DEFAULT_SEED = 20260804
DEFAULT_VAL_SIZE = 6
DEFAULT_TEST_SIZE = 6

SPLIT_NAMES = ('train', 'val', 'test')
HELD_OUT_SPLITS = ('val', 'test')
TERTILE_NAMES = ('short', 'median', 'long')

# progress is stored as float32; anything below this is float noise rather than
# an annotated regression.
REGRESSION_DELTA_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Dataset metadata
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    marked_completion: bool
    decreasing_frames: int = 0
    total_decrease: float = 0.0

    @property
    def regressive(self) -> bool:
        """Whether annotated progress decreases anywhere in this episode."""
        return self.decreasing_frames > 0


@dataclass(frozen=True)
class ReservedTrait:
    """A property scarce enough to hand-place into val and test."""
    name: str
    holds: Callable[[Episode], bool]


# Ordered scarcest first: four episodes are regressive, six lack a marked
# completion, so the regressive reservation has the least room to manoeuvre.
RESERVED_TRAITS = (
    ReservedTrait('regressive', lambda episode: episode.regressive),
    ReservedTrait('without_marked_completion',
                  lambda episode: not episode.marked_completion),
)


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def _manifest_details(manifest: Mapping[str, Any]) -> Dict[int, Mapping[str, Any]]:
    """Map episode index to its ``episode_detail`` entry."""
    return {
        int(detail['episode_index']): detail
        for detail in manifest.get('episode_detail', ())
    }


@dataclass(frozen=True)
class Regression:
    """How much annotated progress an episode gives back."""
    decreasing_frames: int
    total_decrease: float


def load_regressions(root: Path,
                     delta_eps: float = REGRESSION_DELTA_EPS
                     ) -> Dict[int, Regression]:
    """Find the episodes whose annotated progress decreases.

    Returns episode index -> :class:`Regression` for regressive episodes only;
    an absent key means the episode is monotonically non-decreasing. Episodes
    are grouped by ``episode_index`` and ordered by ``frame_index`` rather than
    trusting the parquet row order.
    """
    data_files = sorted((root / 'data').rglob('*.parquet'))
    if not data_files:
        raise FileNotFoundError(f'no frame data parquet under {root}')
    table = pq.read_table(
        data_files, columns=['episode_index', 'frame_index', 'progress'])

    episode_index = table.column('episode_index').to_numpy(zero_copy_only=False)
    frame_index = table.column('frame_index').to_numpy(zero_copy_only=False)
    progress = table.column('progress').to_numpy(
        zero_copy_only=False).astype(np.float64)
    order = np.lexsort((frame_index, episode_index))
    episode_index, progress = episode_index[order], progress[order]

    regressions: Dict[int, Regression] = {}
    for index in np.unique(episode_index):
        deltas = np.diff(progress[episode_index == index])
        decreasing = deltas[deltas < -delta_eps]
        if decreasing.size:
            regressions[int(index)] = Regression(
                decreasing_frames=int(decreasing.size),
                total_decrease=float(-decreasing.sum()))
    return regressions


def load_episodes(root: Path) -> List[Episode]:
    """Read per-episode length, completion state and progress regressions."""
    episode_files = sorted((root / 'meta' / 'episodes').rglob('*.parquet'))
    if not episode_files:
        raise FileNotFoundError(f'no episode metadata parquet under {root}')
    table = pq.read_table(episode_files, columns=['episode_index', 'length'])

    manifest_path = root / 'meta' / 'arm_export_manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'missing ARM export manifest: {manifest_path}')
    details = _manifest_details(_read_json(manifest_path))
    regressions = load_regressions(root)

    episodes = []
    for index, length in zip(table.column('episode_index').to_pylist(),
                             table.column('length').to_pylist()):
        index, length = int(index), int(length)
        detail = details.get(index)
        if detail is None:
            raise ValueError(f'episode {index} is absent from {manifest_path}')
        if int(detail['frames']) != length:
            raise ValueError(
                f'episode {index} length disagrees between the episode '
                f'metadata ({length}) and the manifest ({detail["frames"]})')
        completion = detail.get('completion') or {}
        regression = regressions.get(index)
        episodes.append(
            Episode(index=index,
                    length=length,
                    marked_completion=completion.get('state') == 'marked',
                    decreasing_frames=(0 if regression is None
                                       else regression.decreasing_frames),
                    total_decrease=(0.0 if regression is None
                                    else regression.total_decrease)))
    known = {episode.index for episode in episodes}
    unknown = sorted(set(regressions) - known)
    if unknown:
        raise ValueError(f'data parquet holds episodes absent from the episode '
                         f'metadata: {unknown}')
    episodes.sort(key=lambda episode: episode.index)
    return episodes


# --------------------------------------------------------------------------- #
# Stratification
# --------------------------------------------------------------------------- #
def assign_tertiles(episodes: Sequence[Episode]) -> Dict[int, str]:
    """Bucket episodes into short/median/long thirds by length.

    Ties are broken by episode index so the bucketing does not depend on the
    input order.
    """
    ordered = sorted(episodes, key=lambda episode: (episode.length, episode.index))
    total = len(ordered)
    base, remainder = divmod(total, len(TERTILE_NAMES))
    sizes = [base + (1 if i < remainder else 0) for i in range(len(TERTILE_NAMES))]

    tertiles: Dict[int, str] = {}
    start = 0
    for name, size in zip(TERTILE_NAMES, sizes):
        for episode in ordered[start:start + size]:
            tertiles[episode.index] = name
        start += size
    return tertiles


def tertile_quotas(size: int) -> Dict[str, int]:
    """Split ``size`` slots as evenly as possible over the three tertiles."""
    base, remainder = divmod(size, len(TERTILE_NAMES))
    return {
        name: base + (1 if i < remainder else 0)
        for i, name in enumerate(TERTILE_NAMES)
    }


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #
def _reserve_trait(trait: ReservedTrait, episodes: Sequence[Episode],
                   by_index: Mapping[int, Episode],
                   tertiles: Mapping[int, str],
                   quotas: Mapping[str, Mapping[str, int]],
                   taken: Dict[str, Dict[str, List[int]]],
                   assigned: Dict[int, str], rng: random.Random) -> None:
    """Place one episode carrying ``trait`` into each held-out split.

    A split that already holds such an episode (a single episode can carry two
    traits) is left alone. Running out of candidates is tolerated — the trait
    may be rarer than the number of held-out splits — but failing to place one
    while candidates remain means the tertile quotas cannot accommodate the
    trait, which is a split configuration error and is raised.
    """
    candidates = [
        episode.index
        for episode in sorted(episodes, key=lambda episode: episode.index)
        if trait.holds(episode)
    ]
    rng.shuffle(candidates)

    for split in HELD_OUT_SPLITS:
        held = [index for index, name in assigned.items() if name == split]
        if any(trait.holds(by_index[index]) for index in held):
            continue
        remaining = [index for index in candidates if index not in assigned]
        for index in remaining:
            tertile = tertiles[index]
            if len(taken[split][tertile]) < quotas[split][tertile]:
                taken[split][tertile].append(index)
                assigned[index] = split
                break
        else:
            if remaining:
                raise ValueError(
                    f'cannot reserve a {trait.name} episode for {split}: '
                    f'candidates {remaining} all fall in length tertiles whose '
                    f'{split} quota is already full')


def make_split(episodes: Sequence[Episode],
               seed: int = DEFAULT_SEED,
               val_size: int = DEFAULT_VAL_SIZE,
               test_size: int = DEFAULT_TEST_SIZE) -> Dict[str, List[int]]:
    """Assign every episode to exactly one of train/val/test.

    Held-out episodes are drawn per length tertile, after one episode of each
    :data:`RESERVED_TRAITS` has been reserved for val and for test. The result
    passes :func:`verify_split` or the call raises.

    Returns split name -> ascending episode indices.
    """
    if val_size < 0 or test_size < 0:
        raise ValueError('val_size and test_size must be non-negative')
    if val_size + test_size > len(episodes):
        raise ValueError(f'val_size + test_size ({val_size + test_size}) exceeds '
                         f'the {len(episodes)} available episodes')

    tertiles = assign_tertiles(episodes)
    quotas = {'val': tertile_quotas(val_size), 'test': tertile_quotas(test_size)}

    pools: Dict[str, List[int]] = {name: [] for name in TERTILE_NAMES}
    for episode in sorted(episodes, key=lambda episode: episode.index):
        pools[tertiles[episode.index]].append(episode.index)
    for name in TERTILE_NAMES:
        needed = quotas['val'][name] + quotas['test'][name]
        if needed > len(pools[name]):
            raise ValueError(f'{name} tertile holds {len(pools[name])} episodes '
                             f'but val+test need {needed}')

    rng = random.Random(seed)
    for name in TERTILE_NAMES:
        rng.shuffle(pools[name])

    taken: Dict[str, Dict[str, List[int]]] = {
        split: {name: [] for name in TERTILE_NAMES} for split in HELD_OUT_SPLITS
    }
    assigned: Dict[int, str] = {}
    by_index = {episode.index: episode for episode in episodes}

    for trait in RESERVED_TRAITS:
        _reserve_trait(trait, episodes, by_index, tertiles, quotas, taken,
                       assigned, rng)

    for split in HELD_OUT_SPLITS:
        for name in TERTILE_NAMES:
            for index in pools[name]:
                if len(taken[split][name]) >= quotas[split][name]:
                    break
                if index in assigned:
                    continue
                taken[split][name].append(index)
                assigned[index] = split

    split_indices = {
        split: sorted(index for index, name in assigned.items() if name == split)
        for split in HELD_OUT_SPLITS
    }
    split_indices['train'] = sorted(episode.index for episode in episodes
                                    if episode.index not in assigned)
    split = {name: split_indices[name] for name in SPLIT_NAMES}
    verify_split(episodes, split)
    return split


def verify_split(episodes: Sequence[Episode],
                 split: Mapping[str, Sequence[int]]) -> None:
    """Raise unless the split is disjoint, total and trait-stratified."""
    seen: Dict[int, str] = {}
    for name in SPLIT_NAMES:
        for index in split[name]:
            if index in seen:
                raise ValueError(f'episode {index} appears in both {seen[index]} '
                                 f'and {name}')
            seen[index] = name
    expected = {episode.index for episode in episodes}
    if set(seen) != expected:
        raise ValueError('the split does not cover every episode exactly once: '
                         f'missing {sorted(expected - set(seen))}, '
                         f'unknown {sorted(set(seen) - expected)}')

    by_index = {episode.index: episode for episode in episodes}
    for trait in RESERVED_TRAITS:
        available = sum(1 for episode in episodes if trait.holds(episode))
        if available < len(HELD_OUT_SPLITS):
            continue
        for name in HELD_OUT_SPLITS:
            if not any(trait.holds(by_index[index]) for index in split[name]):
                raise ValueError(
                    f'{name} holds no {trait.name} episode although the dataset '
                    f'has {available}')


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _round(value: float) -> float:
    return round(float(value), 3)


def split_statistics(indices: Sequence[int],
                     by_index: Mapping[int, Episode],
                     tertiles: Mapping[int, str]) -> Dict[str, Any]:
    lengths = [by_index[index].length for index in indices]
    counts = {name: 0 for name in TERTILE_NAMES}
    for index in indices:
        counts[tertiles[index]] += 1
    unmarked = sorted(index for index in indices
                      if not by_index[index].marked_completion)
    regressive = sorted(index for index in indices if by_index[index].regressive)
    stats: Dict[str, Any] = {
        'episodes': len(indices),
        'frames': sum(lengths),
        'tertiles': counts,
        'marked_completion': len(indices) - len(unmarked),
        'without_marked_completion': len(unmarked),
        'without_marked_completion_episodes': unmarked,
        'regressive': len(regressive),
        'regressive_episodes': regressive,
        'regressive_decreasing_frames': sum(by_index[index].decreasing_frames
                                            for index in regressive),
        'regressive_total_decrease': _round(
            sum(by_index[index].total_decrease for index in regressive)),
    }
    if lengths:
        stats['length'] = {
            'min': min(lengths),
            'max': max(lengths),
            'mean': _round(statistics.fmean(lengths)),
            'median': _round(statistics.median(lengths)),
            'std': _round(statistics.pstdev(lengths)) if len(lengths) > 1 else 0.0,
        }
    else:
        stats['length'] = None
    return stats


def _tertile_bounds(episodes: Iterable[Episode],
                    tertiles: Mapping[int, str]) -> Dict[str, Dict[str, int]]:
    bounds: Dict[str, Dict[str, int]] = {}
    for name in TERTILE_NAMES:
        lengths = [episode.length for episode in episodes
                   if tertiles[episode.index] == name]
        if lengths:
            bounds[name] = {
                'episodes': len(lengths),
                'min_length': min(lengths),
                'max_length': max(lengths),
            }
    return bounds


def build_document(episodes: Sequence[Episode],
                   split: Mapping[str, Sequence[int]],
                   seed: int,
                   dataset_root: Path) -> Dict[str, Any]:
    by_index = {episode.index: episode for episode in episodes}
    tertiles = assign_tertiles(episodes)
    episode_list = sorted(episodes, key=lambda episode: episode.index)

    document: Dict[str, Any] = {
        'generated_by': 'tools/arm_data/make_split.py',
        'seed': seed,
        'dataset_root': _relative_to_repo(dataset_root),
        'stratification': {
            'key': 'episode length tertile',
            'tertiles': _tertile_bounds(episode_list, tertiles),
            'reserved_per_held_out_split': {
                trait.name: 1
                for trait in RESERVED_TRAITS
            },
            'regression_delta_epsilon': REGRESSION_DELTA_EPS,
        },
        'totals': {
            'episodes': len(episode_list),
            'frames': sum(episode.length for episode in episode_list),
            'without_marked_completion': sum(1 for episode in episode_list
                                             if not episode.marked_completion),
            'without_marked_completion_episodes': [
                episode.index for episode in episode_list
                if not episode.marked_completion
            ],
            'regressive': sum(1 for episode in episode_list
                              if episode.regressive),
            'regressive_episodes': [
                episode.index for episode in episode_list if episode.regressive
            ],
        },
    }
    document['regressive_episode_detail'] = [{
        'episode_index': episode.index,
        'split': next(name for name in SPLIT_NAMES if episode.index in split[name]),
        'decreasing_frames': episode.decreasing_frames,
        'total_decrease': _round(episode.total_decrease),
    } for episode in episode_list if episode.regressive]
    for name in SPLIT_NAMES:
        document[name] = list(split[name])
    document['statistics'] = {
        name: split_statistics(split[name], by_index, tertiles)
        for name in SPLIT_NAMES
    }
    return document


def _relative_to_repo(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(resolved)


def print_summary(document: Mapping[str, Any]) -> None:
    print(f"dataset: {document['dataset_root']}  seed: {document['seed']}")
    totals = document['totals']
    print(f"  {totals['episodes']} episodes · {totals['frames']} frames · "
          f"{totals['without_marked_completion']} without marked completion · "
          f"{totals['regressive']} regressive "
          f"{totals['regressive_episodes']}")
    print()
    for name in SPLIT_NAMES:
        stats = document['statistics'][name]
        length = stats['length'] or {}
        tertiles = '/'.join(str(stats['tertiles'][t]) for t in TERTILE_NAMES)
        print(f"  {name:<5} {stats['episodes']:>3} episodes · "
              f"{stats['frames']:>6} frames · "
              f"length {length.get('min')}-{length.get('max')} "
              f"(median {length.get('median')}) · "
              f"tertiles {tertiles} · "
              f"unmarked {stats['without_marked_completion_episodes']} · "
              f"regressive {stats['regressive_episodes']}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--dataset-root',
                        type=Path,
                        default=DEFAULT_DATASET_ROOT,
                        help='root holding meta/, data/ and videos/')
    parser.add_argument('--output',
                        type=Path,
                        default=DEFAULT_OUTPUT,
                        help='split JSON to write')
    parser.add_argument('--seed',
                        type=int,
                        default=DEFAULT_SEED,
                        help='seed recorded in the split file')
    parser.add_argument('--val-size',
                        type=int,
                        default=DEFAULT_VAL_SIZE,
                        help='number of validation episodes')
    parser.add_argument('--test-size',
                        type=int,
                        default=DEFAULT_TEST_SIZE,
                        help='number of test episodes')
    return parser.parse_args(argv)


def write_document(document: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(document, handle, indent=2)
        handle.write('\n')


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.dataset_root.resolve()

    episodes = load_episodes(root)
    split = make_split(episodes,
                       seed=args.seed,
                       val_size=args.val_size,
                       test_size=args.test_size)
    document = build_document(episodes, split, seed=args.seed, dataset_root=root)

    write_document(document, args.output)
    print_summary(document)
    print(f'split: {args.output}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
