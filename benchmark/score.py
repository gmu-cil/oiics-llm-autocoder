#!/usr/bin/env python
"""
Score benchmark runs: exact-match accuracy with bootstrap confidence intervals.

Each run directory holds the test_predictions.csv written by
benchmark/train_eval.py. A prediction counts as correct only when the full
code equals the reference code. The 95% interval is a percentile bootstrap
over test reports; all runs are resampled with the same draws, so the script
also reports, for each run, the paired difference from the first run given
(and from any run named with --also-versus).

    python benchmark/score.py "Label A=runs/a" "Label B=runs/b" ...

The interval covers which test reports were drawn. It does not cover the
variation between two training runs of the same condition; train a condition
with more than one seed to see that. Only aggregate numbers are printed.
"""
import argparse
import json

import numpy as np
import pandas as pd

LABELS = {'nature_code': 'Nature', 'part_code': 'Part of body',
          'event_code': 'Event', 'source_code': 'Source'}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='"label=run directory", reference run first')
    parser.add_argument('--id-column', default='UPA')
    parser.add_argument('--n-boot', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--also-versus', action='append', default=[],
                        help='label of another run to show paired differences from')
    parser.add_argument('--predictions', default='test_predictions.csv',
                        help='file name inside each run directory')
    parser.add_argument('--json', help='also write the numbers to this file')
    args = parser.parse_args()

    correct, ids = {}, None
    for item in args.runs:
        name, path = item.split('=', 1)
        pred = pd.read_csv(path.rstrip('/') + '/' + args.predictions, dtype=str,
                           na_filter=False).sort_values(args.id_column)
        assert pred[args.id_column].is_unique, '%s: a report was predicted twice' % name
        if ids is None:
            ids = list(pred[args.id_column])
        assert list(pred[args.id_column]) == ids, '%s: different test reports' % name
        hits = np.column_stack([(pred[c] == pred['pred_' + c]).to_numpy() for c in LABELS])
        correct[name] = np.column_stack([hits, hits.mean(axis=1)])  # last column: mean of four

    n = len(ids)
    draws = np.random.default_rng(args.seed).integers(0, n, size=(args.n_boot, n))
    boot = {name: c[draws].mean(axis=1) for name, c in correct.items()}  # [n_boot, 5]
    reference = args.runs[0].split('=', 1)[0]
    columns = list(LABELS.values()) + ['Mean of four']
    order = sorted(correct, key=lambda k: -correct[k][:, -1].mean())
    out = {'n_test': n, 'n_boot': args.n_boot, 'reference': reference, 'runs': {}}
    print('%d test reports, %d bootstrap samples\n' % (n, args.n_boot))
    print('| Narratives | ' + ' | '.join(columns) + ' |')
    print('|---|' + '---|' * len(columns))
    best = np.max([correct[k].mean(axis=0) for k in order], axis=0)
    for name in order:
        acc = correct[name].mean(axis=0)
        lo, hi = np.percentile(boot[name], [2.5, 97.5], axis=0)
        cells = []
        for j in range(len(columns)):
            value = '%.3f' % acc[j]
            if round(acc[j], 3) == round(best[j], 3):
                value = '**%s**' % value
            cells.append('%s (%.3f–%.3f)' % (value, lo[j], hi[j]))
        print('| %s | %s |' % (name, ' | '.join(cells)))
        out['runs'][name] = {col: {'accuracy': float(acc[j]), 'ci95': [float(lo[j]), float(hi[j])]}
                             for j, col in enumerate(columns)}
    out['differences'] = {}
    for ref in [reference] + args.also_versus:
        print('\nPaired difference from "%s" (95%% interval):\n' % ref)
        print('| Narratives | ' + ' | '.join(columns) + ' |')
        print('|---|' + '---|' * len(columns))
        out['differences'][ref] = {}
        for name in order:
            if name == ref:
                continue
            diff = correct[name].mean(axis=0) - correct[ref].mean(axis=0)
            dlo, dhi = np.percentile(boot[name] - boot[ref], [2.5, 97.5], axis=0)
            out['differences'][ref][name] = {
                col: {'difference': float(diff[j]), 'ci95': [float(dlo[j]), float(dhi[j])]}
                for j, col in enumerate(columns)}
            print('| %s | %s |' % (name, ' | '.join(
                '%+.3f (%+.3f to %+.3f)' % (diff[j], dlo[j], dhi[j])
                for j in range(len(columns)))))
    if args.json:
        json.dump(out, open(args.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
