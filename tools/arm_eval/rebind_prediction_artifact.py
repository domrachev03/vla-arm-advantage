#!/usr/bin/env python3
"""Regenerate a prediction artifact against a different dataset binding.

The binding triple ``(repo_id, revision, subpath)`` in a ``schema_version`` 1
artifact names the registered dataset the upload endpoint resolves
(``annotation/app/prediction_artifact.bind_dataset``). An export written before
the dataset was registered carries a placeholder triple and a null
``dataset_id``, and the upload answers 404 until they name a real row.

The obvious fix is to re-run ``evaluate_arm.py --export-artifact`` with the
``--dataset-*`` flags set, which rebuilds the whole document from the
checkpoint. When the checkpoint is unreachable that is not possible, and the
artifact is lossy with respect to the ``EpisodeRecord`` objects the exporter
consumes -- it keeps the maximum success probability per episode rather than
the per-keyframe probabilities -- so the records cannot be reconstructed from
it either.

This tool regenerates the parts of the document that do not depend on the
model. The ``dataset`` block is rebuilt from ``meta/info.json`` under the
dataset root and the binding arguments, using the same field derivation as
``evaluate_arm.write_prediction_artifact``; ``fps``, ``total_episodes`` and
``total_frames`` are read from the dataset rather than copied across, so a
binding that names a different dataset cannot silently keep the old totals.
Everything the model produced -- the curves, the interval labels, the success
answers and every metric -- is carried over untouched, and the result is
re-validated against the exporter's own invariant check and, when it is
importable, against the server's pydantic contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_arm as ev  # noqa: E402

# The exporter writes the nine permitted top-level keys in this order.
TOP_LEVEL_ORDER = (
    'schema_version',
    'artifact_kind',
    'generated_at',
    'tool',
    'run',
    'dataset',
    'grid',
    'episodes',
    'aggregate_metrics',
)


def build_dataset_block(source: Mapping[str, Any], dataset_root: Path,
                        *, repo_id: str, revision: str, subpath: str,
                        source_url: str | None,
                        dataset_id: int | None) -> Dict[str, Any]:
    """The ``dataset`` block, derived exactly as the exporter derives it."""
    info = json.loads((dataset_root / 'meta' / 'info.json').read_text(
        encoding='utf-8'))
    block = {
        'repo_id': repo_id,
        'revision': revision,
        'subpath': subpath,
        'source_url': source_url if source_url is not None
        else source.get('source_url'),
        'dataset_id': dataset_id,
        'fps': float(info['fps']),
        'total_episodes': int(info['total_episodes']),
        'total_frames': int(info['total_frames']),
    }
    if set(block) != set(source):
        raise SystemExit(
            f'rebuilt dataset block keys {sorted(block)} do not match the '
            f'source artifact keys {sorted(source)}')
    return block


def rebind(document: Mapping[str, Any], dataset_root: Path, *, repo_id: str,
           revision: str, subpath: str, source_url: str | None,
           dataset_id: int | None,
           generated_at: str) -> Dict[str, Any]:
    if int(document['schema_version']) != ev.ARTIFACT_SCHEMA_VERSION:
        raise SystemExit(
            f'this tool understands schema_version {ev.ARTIFACT_SCHEMA_VERSION}, '
            f'not {document["schema_version"]}')
    if document['artifact_kind'] != ev.ARTIFACT_KIND:
        raise SystemExit(f'unexpected artifact_kind {document["artifact_kind"]}')
    rebuilt = dict(document)
    rebuilt['generated_at'] = generated_at
    rebuilt['dataset'] = build_dataset_block(
        document['dataset'], dataset_root, repo_id=repo_id, revision=revision,
        subpath=subpath, source_url=source_url, dataset_id=dataset_id)
    if set(rebuilt) != set(TOP_LEVEL_ORDER):
        raise SystemExit(
            f'rebuilt document carries keys {sorted(rebuilt)}, not the nine '
            f'the contract permits')
    return {key: rebuilt[key] for key in TOP_LEVEL_ORDER}


def _check_against_server_contract(payload: bytes) -> str:
    """Validate with ``app.prediction_artifact.parse`` when it is importable."""
    annotation_root = Path(__file__).resolve().parents[3] / 'annotation'
    if not (annotation_root / 'app' / 'prediction_artifact.py').is_file():
        return 'annotation/app not found; server contract not checked'
    sys.path.insert(0, str(annotation_root))
    try:
        from app.prediction_artifact import parse  # type: ignore
    except Exception as exc:  # noqa: BLE001 - optional dependency path
        return f'app.prediction_artifact not importable ({exc}); not checked'
    parsed = parse(payload)
    return f'app.prediction_artifact.parse accepted {len(parsed["episodes"])} episodes'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', type=Path,
                        help='the artifact to rebind')
    parser.add_argument('destination', type=Path,
                        help='where to write the rebound artifact')
    parser.add_argument('--dataset-root', type=Path, required=True,
                        help='the LeRobot v3 root whose meta/info.json fixes '
                             'fps and the dataset totals')
    parser.add_argument('--dataset-repo-id', type=str, required=True)
    parser.add_argument('--dataset-revision', type=str, default='main')
    parser.add_argument('--dataset-subpath', type=str, default='')
    parser.add_argument('--dataset-source-url', type=str, default=None,
                        help='keeps the source artifact value when omitted')
    parser.add_argument('--dataset-id', type=int, default=None,
                        help='the registered dataset row id; the server '
                             'refuses a mismatch with a 409')
    parser.add_argument('--generated-at', type=str, default=None,
                        help='RFC 3339 UTC stamp; defaults to now, because '
                             'this document is generated now')
    args = parser.parse_args(argv)

    document = json.loads(args.source.read_text(encoding='utf-8'))
    generated_at = args.generated_at or datetime.now(timezone.utc).isoformat(
        timespec='seconds')
    rebuilt = rebind(
        document, args.dataset_root.resolve(),
        repo_id=args.dataset_repo_id, revision=args.dataset_revision,
        subpath=args.dataset_subpath, source_url=args.dataset_source_url,
        dataset_id=args.dataset_id, generated_at=generated_at)

    problems = ev.validate_prediction_artifact(rebuilt)
    if problems:
        for problem in problems[:20]:
            print(f'artifact invariant violated: {problem}', file=sys.stderr)
        raise SystemExit(f'{len(problems)} artifact invariant violations; '
                         'nothing written')

    payload = json.dumps(rebuilt, allow_nan=False,
                         separators=(',', ':')).encode('utf-8') + b'\n'
    print(_check_against_server_contract(payload))

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(payload)
    print(f'rebound artifact written to {args.destination} '
          f'({len(payload)} bytes, {len(rebuilt["episodes"])} episodes)')
    print(f'binding: repo_id={rebuilt["dataset"]["repo_id"]!r} '
          f'revision={rebuilt["dataset"]["revision"]!r} '
          f'subpath={rebuilt["dataset"]["subpath"]!r} '
          f'dataset_id={rebuilt["dataset"]["dataset_id"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
