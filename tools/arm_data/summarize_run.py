"""Summarise an ARM training run from its VLAMetric JSONL.

Reports the loss trajectory of both heads, whether the interval head beat the
majority-class collapse plateau, and the best / final windowed losses.
"""
import argparse
import glob
import json
import math
import os

# Induced-interval label prior at frame_gap=30 / interval_eps=1e-2 over the
# training split (analysis/interval_label_stats.md).
PRIOR = (0.0017, 0.1350, 0.8633)
PRIOR_CE = -sum(p * math.log(p) for p in PRIOR)
MAJORITY_ACC = PRIOR[2]

KEYS = {
    'step': 'VLA Train/Step',
    'loss': 'VLA Train/Loss',
    'raw': 'VLA Train/Loss (Raw)',
    'iloss': 'VLA Train/Arm Interval Loss',
    'iacc': 'VLA Train/Arm Interval Acc',
    'closs': 'VLA Train/Arm Cls Loss',
    'cacc': 'VLA Train/Arm Cls Acc',
    'lr': 'VLA Train/Learning Rate',
    'st': 'VLA Train/Step Time',
}


def load(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def get(row, key):
    value = row.get(KEYS[key])
    if isinstance(value, str):
        return float(value)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work_dir')
    args = parser.parse_args()

    matches = sorted(glob.glob(os.path.join(args.work_dir, '*.jsonl')))
    matches = [m for m in matches if 'run-metrics' not in m]
    if not matches:
        raise SystemExit(f'no metric jsonl under {args.work_dir}')
    path = matches[-1]
    rows = load(path)
    print(f'jsonl        : {path}')
    print(f'logged steps : {len(rows)} '
          f'({get(rows[0], "step")} .. {get(rows[-1], "step")})')
    print()
    print(f'majority-class collapse plateau: interval CE {PRIOR_CE:.4f} nats '
          f'at interval acc {MAJORITY_ACC:.4f}')
    print()

    head = ('step', 'loss', 'raw', 'interval_loss', 'interval_acc',
            'cls_loss', 'cls_acc', 'lr', 'step_s')
    print('{:>6} {:>8} {:>8} {:>13} {:>12} {:>9} {:>8} {:>10} {:>7}'.format(
        *head))
    marks = [1, 10, 50, 100, 250, 500, 1000, 2000, 3000, 4000, 5000, 6000,
             7000, 8000]
    by_step = {int(get(r, 'step')): r for r in rows}
    for m in marks:
        row = by_step.get(m)
        if row is None:
            continue
        print('{:>6} {:>8.4f} {:>8.4f} {:>13.4f} {:>12.4f} {:>9.4f} '
              '{:>8.4f} {:>10.7f} {:>7.3f}'.format(
                  m, get(row, 'loss'), get(row, 'raw'), get(row, 'iloss'),
                  get(row, 'iacc'), get(row, 'closs'), get(row, 'cacc'),
                  get(row, 'lr'), get(row, 'st')))

    print()
    best = min(rows, key=lambda r: get(r, 'loss'))
    best_raw = min(rows, key=lambda r: get(r, 'raw'))
    final = rows[-1]
    print(f'best windowed loss  : {get(best, "loss"):.6f} '
          f'at step {int(get(best, "step"))}')
    print(f'best raw step loss  : {get(best_raw, "raw"):.6f} '
          f'at step {int(get(best_raw, "step"))}')
    print(f'final windowed loss : {get(final, "loss"):.6f} '
          f'at step {int(get(final, "step"))}')
    print(f'final interval loss : {get(final, "iloss"):.6f} '
          f'acc {get(final, "iacc"):.6f}')
    print(f'final cls loss      : {get(final, "closs"):.6f} '
          f'acc {get(final, "cacc"):.6f}')

    print()
    iacc = get(final, 'iacc')
    iloss = get(final, 'iloss')
    collapsed = iacc <= MAJORITY_ACC + 0.005 and iloss >= PRIOR_CE - 0.02
    print(f'interval head collapsed to constant +1? {collapsed}')
    print(f'  final interval acc {iacc:.4f} vs majority {MAJORITY_ACC:.4f} '
          f'-> margin {iacc - MAJORITY_ACC:+.4f}')
    print(f'  final interval CE  {iloss:.4f} vs prior CE {PRIOR_CE:.4f} '
          f'-> margin {iloss - PRIOR_CE:+.4f}')

    total_time = sum(get(r, 'st') for r in rows if get(r, 'st') is not None)
    print()
    print(f'summed logged step time: {total_time:.1f} s')
    finite = all(
        math.isfinite(get(r, k)) for r in rows
        for k in ('loss', 'iloss', 'closs'))
    print(f'all losses finite: {finite}')


if __name__ == '__main__':
    main()
