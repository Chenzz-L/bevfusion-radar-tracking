"""Independent file-level checks of saved predictions, metrics and frozen IDs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    summary = json.loads((args.output / 'summary.json').read_text())
    report = {'branches': {}, 'status': 'passed',
              'summary_sha256': hashlib.sha256((args.output / 'summary.json').read_bytes()).hexdigest(),
              'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    baseline = {}
    for branch, branch_report in summary['branches'].items():
        counts, sums, fallback = Counter(), {}, Counter()
        ids = set()
        for row in rows(args.output / (branch + '_forecasts.jsonl.gz')):
            key = (row['sample_token'], row['detection_index'])
            assert key not in ids, ('duplicate prediction', key)
            ids.add(key)
            counts['forecasts'] += 1
            fallback[row['ctrv_fallback'] or 'ctrv_used'] += 1
            pred = {m: np.asarray(p) for m, p in row['predictions'].items()}
            for p in pred.values():
                assert p.shape == (6, 2) and np.isfinite(p).all()
            if row['ctrv_fallback']:
                np.testing.assert_array_equal(pred['cv'], pred['ctrv'])
            if branch == 'no_radar':
                baseline[key] = row['tracking_id']
            if branch == 'radar_fixed':
                assert row['tracking_id'] == baseline[key]
            if row['evaluation'] is None:
                assert row['errors_m'] is None
                continue
            counts['scored'] += 1
            target = np.asarray(row['evaluation']['future_xy'])
            for method, xy in pred.items():
                errors = np.sqrt(np.square(xy - target).sum(axis=-1))
                np.testing.assert_allclose(errors, row['errors_m'][method], rtol=0., atol=1e-10)
                sums.setdefault(method, np.zeros(6))
                sums[method] += errors
        assert counts['forecasts'] == summary['coverage']['prediction_anchors']
        assert counts['scored'] == summary['coverage']['scored_prediction_anchors']
        assert dict(fallback) == branch_report['ctrv_usage_all_predictions']
        for method, total in sums.items():
            mean = total / counts['scored']
            published = branch_report['models'][method]['all']
            np.testing.assert_allclose([mean.mean(), mean[1], mean[3], mean[5]],
                [published['ade_3s_m'], published['fde_1s_m'], published['fde_2s_m'], published['fde_3s_m']],
                rtol=0., atol=1e-10)
        states = Counter()
        previous = {}
        for row in rows(args.output / (branch + '_states.jsonl.gz')):
            key = (row['scene'], row['tracking_id'])
            if key in previous:
                assert row['timestamp_us'] > previous[key]
            previous[key] = row['timestamp_us']
            assert row['observed'] == (row['detection_index'] is not None)
            state, covariance = np.array(row['state']), np.array(row['covariance'])
            assert state.shape == (4,) and covariance.shape == (4, 4)
            assert np.isfinite(state).all() and np.isfinite(covariance).all()
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-10, rtol=0.)
            assert np.linalg.eigvalsh(covariance).min() >= -1e-9
            states['observed' if row['observed'] else 'coasted'] += 1
        report['branches'][branch] = dict(counts=counts, states=states, metric_recomputation='passed')
        print(branch + ': audit passed', flush=True)
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
