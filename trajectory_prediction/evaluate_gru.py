"""Frozen GRU versus identical CV/CTRV anchors; same full-val forecast protocol."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from gru_model import ResidualGRU
from run_baselines import Metrics
from train_gru import load_arrays, predict_residuals, errors_from_residuals, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    frozen_hash = sha256(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    baseline = json.loads(args.baseline.read_text())
    assert baseline['split'] == 'val' and baseline['position_source'] == 'detection'
    data = load_arrays(args.data)
    model = ResidualGRU(checkpoint['config']['hidden_size']).to(args.device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval().requires_grad_(False)
    tick = time.perf_counter()
    residuals = predict_residuals(model, data, args.device)
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-tick
    gru_errors, gru_xy = errors_from_residuals(data, residuals)
    predictions = {'cv': data['cv'], 'ctrv': data['ctrv'], 'gru': gru_xy}
    masks = dict(all=data['labeled'], moving=data['labeled'] & data['moving'],
                 stationary=data['labeled'] & ~data['moving'],
                 radar_supported=data['labeled'] & data['has_radar'],
                 no_current_radar=data['labeled'] & ~data['has_radar'],
                 moving_radar_supported=data['labeled'] & data['moving'] & data['has_radar'])
    for name in ('turning', 'straight_steady', 'accelerating_or_braking'):
        masks[name] = data['labeled'] & (data['motion'] == name)
    report = dict(protocol=baseline['protocol'], split='val', tracking_branch='penalty8',
        checkpoint_sha256=frozen_hash, checkpoint_epoch=checkpoint['epoch'],
        dev_selection_ade_m=checkpoint['dev_ade_m'], dataset_sha256=sha256(args.data),
        baseline_summary_sha256=sha256(args.baseline), coverage=baseline['coverage'],
        models={}, per_scene={},
        usage=dict(anchors=len(data['labeled']), gru_used=int(data['usable'].sum()),
                   cv_fallback=int((~data['usable']).sum()),
                   scored_gru_used=int((data['usable'] & data['labeled']).sum())),
        batch_inference=dict(device=args.device, seconds=elapsed, batch_size=1024,
                             note='Excludes tracking, features and I/O; not online per-object latency'),
        caveats=['Conditional forecasting errors, not official prediction challenge.',
                 'Penalty 8 was previously tuned on val.',
                 'One training seed; no statistical significance claim.',
                 'No map or interaction inputs; no BEVFusion retraining.'])
    assert len(data['labeled']) == baseline['coverage']['prediction_anchors']
    assert int(data['labeled'].sum()) == baseline['coverage']['scored_prediction_anchors']
    all_errors = {}
    for method, xy in predictions.items():
        errors = np.linalg.norm(xy-data['target_global'], axis=-1)
        all_errors[method] = errors
        report['models'][method] = {}
        for group, mask in masks.items():
            result = Metrics.summarize_errors(errors[mask])
            result['distinct_targets'] = len(set(data['instance_token'][mask]))
            report['models'][method][group] = result
            if method in ('cv', 'ctrv'):
                old = baseline['branches']['penalty8']['models'][method][group]
                assert result['count'] == old['count'] and result['distinct_targets'] == old['distinct_targets']
                for key in ('ade_3s_m', 'fde_1s_m', 'fde_2s_m', 'fde_3s_m'):
                    np.testing.assert_allclose(result[key], old[key], rtol=0., atol=1e-9)
        for scene in sorted(set(data['scene'])):
            mask = data['labeled'] & (data['scene'] == scene)
            report['per_scene'].setdefault(scene, {})[method] = Metrics.summarize_errors(errors[mask])
    np.testing.assert_array_equal(gru_xy[~data['usable']], data['cv'][~data['usable']])
    with gzip.open(args.output/'forecasts.jsonl.gz', 'wt', encoding='utf-8') as stream:
        for i in range(len(data['labeled'])):
            row = dict(scene=str(data['scene'][i]), sample_token=str(data['sample_token'][i]),
                detection_index=int(data['detection_index'][i]), tracking_id=str(data['tracking_id'][i]),
                instance_token=str(data['instance_token'][i]), labeled=bool(data['labeled'][i]),
                used_gru=bool(data['usable'][i]), predictions={m: p[i].tolist() for m, p in predictions.items()},
                target=data['target_global'][i].tolist() if data['labeled'][i] else None,
                errors={m: e[i].tolist() for m, e in all_errors.items()} if data['labeled'][i] else None)
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n')
    assert sha256(args.checkpoint) == frozen_hash
    report['cv_ctrv_reference_reproduced'] = True
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report['models']), flush=True)


if __name__ == '__main__':
    main()
