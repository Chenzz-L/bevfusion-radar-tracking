"""Recompute final GRU metrics from exported prediction records and verify provenance."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from train_gru import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.output/'summary.json').read_text())
    training = json.loads((args.training/'training_summary.json').read_text())
    config = json.loads((args.training/'config.json').read_text())
    split = json.loads((args.data/'split.json').read_text())
    assert set(split['train_scenes']).isdisjoint(split['dev_scenes'])
    assert (set(split['train_scenes']) | set(split['dev_scenes'])).isdisjoint(split['official_val_scenes'])
    assert len(split['train_scenes']) == 560 and len(split['dev_scenes']) == 140
    assert sha256(args.training/'best.pt') == summary['checkpoint_sha256'] == training['checkpoint_sha256']
    for name, digest in config['dataset_sha256'].items():
        assert sha256(args.data/name) == digest, name
    assert training['model_frozen_before_val'] and not training['val_used_for_selection']
    counts, keys, sums = Counter(), set(), {m: np.zeros(6) for m in ('cv', 'ctrv', 'gru')}
    with gzip.open(args.output/'forecasts.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = (row['sample_token'], row['detection_index'])
            assert key not in keys
            keys.add(key)
            counts['anchors'] += 1
            counts['gru_used' if row['used_gru'] else 'cv_fallback'] += 1
            if not row['used_gru']:
                np.testing.assert_array_equal(row['predictions']['gru'], row['predictions']['cv'])
            if not row['labeled']:
                assert row['target'] is None and row['errors'] is None
                continue
            counts['labeled'] += 1
            for method in sums:
                xy = np.asarray(row['predictions'][method])
                assert xy.shape == (6, 2) and np.isfinite(xy).all()
                error = np.sqrt(np.sum((xy-np.asarray(row['target']))**2, axis=1))
                np.testing.assert_allclose(error, row['errors'][method], atol=1e-10, rtol=0.)
                sums[method] += error
    assert counts['labeled'] == summary['coverage']['scored_prediction_anchors']
    for name in ('anchors', 'gru_used', 'cv_fallback'):
        assert counts[name] == summary['usage'][name]
    for method, total in sums.items():
        mean = total/counts['labeled']
        m = summary['models'][method]['all']
        np.testing.assert_allclose([mean.mean(), mean[1], mean[3], mean[5]],
            [m['ade_3s_m'], m['fde_1s_m'], m['fde_2s_m'], m['fde_3s_m']], atol=1e-10, rtol=0.)
    report = dict(status='passed', counts=dict(counts), scene_split_disjoint=True,
                  checkpoint_and_training_datasets_verified=True, metrics_recomputed=True,
                  summary_sha256=sha256(args.output/'summary.json'), source_sha256=sha256(Path(__file__)))
    (args.output/'audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
