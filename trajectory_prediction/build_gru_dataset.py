"""Build tracked-history arrays; GT is used only for labels/evaluation metadata."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gru_model import encode_history, FEATURES, MAX_STEPS
from motion import HISTORY_SECONDS, forecast, yaw_from_quaternion
from run_baselines import build_labels, file_hash


def json_rows(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def array_row(history, predictions, label, scene, token, j, has_radar):
    features, length, usable, origin, rotation, cv_local = encode_history(history)
    cv_global = np.asarray(predictions['cv'])
    np.testing.assert_allclose(origin + cv_local @ rotation.T, cv_global, atol=2e-5, rtol=0.)
    labeled = label is not None
    target = np.asarray(label['future_xy']) if labeled else np.zeros((6, 2))
    residual = (target-cv_global) @ rotation if labeled else np.zeros((6, 2))
    return dict(features=features, length=length, usable=usable, labeled=labeled,
        target_residual=residual.astype(np.float32), target_global=target, rotation=rotation,
        cv=cv_global, ctrv=np.asarray(predictions['ctrv']), scene=scene, sample_token=token,
        detection_index=j, instance_token=label['instance_token'] if labeled else '',
        tracking_id=history[-1]['tracking_id'], moving=label['moving'] if labeled else False,
        motion=label['motion'] if labeled else 'unlabeled', has_radar=has_radar)


def save_arrays(path, rows):
    if rows:
        data = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    else:
        # A valid scene may contain no in-range car predictions. Keep its
        # explicit empty record without inventing anchors or dropping the scene.
        data = {key: np.empty(0, dtype='U1') for key in
                ('scene', 'sample_token', 'instance_token', 'tracking_id', 'motion')}
        data.update({key: np.empty(0, dtype=bool) for key in
                     ('usable', 'labeled', 'moving', 'has_radar')})
        data.update({key: np.empty(0, dtype=np.int64) for key in ('length', 'detection_index')})
        data.update({key: np.empty((0, 6, 2), dtype=np.float64) for key in
                     ('target_residual', 'target_global', 'cv', 'ctrv')})
        data['features'] = np.empty((0, MAX_STEPS, FEATURES), dtype=np.float32)
        data['rotation'] = np.empty((0, 2, 2), dtype=np.float64)
    for key in ('features', 'target_residual'):
        data[key] = data[key].astype(np.float32)
    np.savez_compressed(path, **data)
    return dict(anchors=len(rows), labeled=int(data['labeled'].sum()),
                usable_labeled=int((data['usable'] & data['labeled']).sum()),
                scenes=len(set(data['scene'])), instances=len(set(data['instance_token'][data['labeled']])))


def build_val(baseline, output):
    summary = json.loads((baseline/'summary.json').read_text())
    assert summary['split'] == 'val' and summary['position_source'] == 'detection'
    states = defaultdict(list)
    for row in json_rows(baseline/'penalty8_states.jsonl.gz'):
        states[(row['scene'], row['sample_token'])].append(row)
    history, encoded = defaultdict(list), {}
    for (scene, token), records in states.items():
        for row in records:
            key = (scene, row['tracking_id'])
            history[key].append(row)
            history[key] = [h for h in history[key] if row['timestamp_us']-h['timestamp_us'] <= HISTORY_SECONDS*1e6]
            if row['observed']:
                encoded[(token, row['detection_index'])] = list(history[key])
    rows = []
    for record in json_rows(baseline/'penalty8_forecasts.jsonl.gz'):
        token, j = record['sample_token'], record['detection_index']
        rows.append(array_row(encoded[(token, j)], record['predictions'], record['evaluation'],
                              record['scene'], token, j, record['current_has_radar']))
    report = save_arrays(output/'val.npz', rows)
    assert report['anchors'] == summary['coverage']['prediction_anchors']
    assert report['labeled'] == summary['coverage']['scored_prediction_anchors']
    report.update(baseline_summary_sha256=file_hash(baseline/'summary.json'),
                  baseline_manifest_sha256=file_hash(baseline/'manifest.json'))
    (output/'val_dataset.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


WORK = {}


def build_scene(item):
    from nuscenes.eval.common.config import config_factory
    from run_bevfusion_radar_tracking import build_observations, ALL_RADARS, MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED
    from run_bevfusion_tracking import track_scene
    from run_bevfusion_optional_matching import matcher
    scene, frames = item
    output = WORK['output']
    path = output/'scenes'/(scene+'.npz')
    done = output/'scenes'/(scene+'.json')
    if path.exists() and done.exists():
        return json.loads(done.read_text())
    nusc, all_detections = WORK['nusc'], WORK['detections']
    detections = {f['token']: all_detections[f['token']] for f in frames}
    classes = config_factory('tracking_nips_2019').class_range
    radar, radar_stats = build_observations(nusc, {scene: frames}, detections, classes, ALL_RADARS)
    labels, coverage = build_labels(nusc, {scene: frames}, detections)
    states = defaultdict(list)
    birth = {}

    def capture(token, timestamp, tid, track, j, obs):
        if track.last_box['detection_name'] != 'car':
            return
        birth.setdefault(tid, timestamp)
        states[token].append(dict(scene=scene, sample_token=token, timestamp_us=timestamp,
            tracking_id=tid, detection_index=j, observed=j is not None, missed_frames=track.missed,
            track_age_s=(timestamp-birth[tid])/1e6, state=track.state.tolist(), covariance=track.covariance.tolist(),
            yaw_rad=yaw_from_quaternion(track.last_box['rotation']),
            detection_xy=track.last_box['translation'][:2] if j is not None else None,
            score=track.last_box['detection_score'], radar_updated=obs is not None,
            radar_channel=obs['channel'] if obs else None))

    track_scene(frames, detections, classes, MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED,
                radar=radar, match_fn=matcher(8.), publish_filtered_velocity=True, on_state=capture)
    history, rows = defaultdict(list), []
    with gzip.open(output/'scenes'/(scene+'_states.jsonl.gz'), 'wt', encoding='utf-8') as stream:
        for frame in frames:
            token = frame['token']
            selected = set(labels[token]['indices'])
            for row in states[token]:
                stream.write(json.dumps(row, separators=(',', ':'))+'\n')
                tid = row['tracking_id']
                history[tid].append(row)
                history[tid] = [h for h in history[tid] if row['timestamp_us']-h['timestamp_us'] <= HISTORY_SECONDS*1e6]
                j = row['detection_index']
                if row['observed'] and j in selected:
                    predictions, _, _ = forecast(history[tid])
                    rows.append(array_row(history[tid], predictions, labels[token]['matches'].get(j),
                                          scene, token, j, j in radar[token]))
    report = save_arrays(path, rows)
    report.update(scene=scene, coverage=coverage, radar=radar_stats[scene])
    done.write_text(json.dumps(report, indent=2))
    return report


def build_train(data_root, train_data, output, workers):
    from nuscenes import NuScenes
    from nuscenes.utils.splits import train
    from nuscenes.eval.common.config import config_factory
    from run_bevfusion_tracking import eligible_boxes
    manifest = dict(detections_sha256=file_hash(train_data/'detections.json'),
        detector_manifest_sha256=file_hash(train_data/'detector_manifest.json'),
        split_sha256=file_hash(train_data/'split.json'),
        source_sha256={name: file_hash(Path(__file__).parent/name) for name in
                       ('build_gru_dataset.py', 'gru_model.py', 'motion.py', 'run_baselines.py')},
        tracker_sha256=file_hash(ROOT/'run_bevfusion_tracking.py'),
        tracking_sources_sha256={name: file_hash(ROOT/name) for name in
            ('run_bevfusion_radar_tracking.py', 'run_bevfusion_optional_matching.py',
             'run_bevfusion_radar_association.py', 'audit_bevfusion_front_radar.py')})
    manifest_path = output/'train_build_manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Dataset cache source/input mismatch'
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    nusc = NuScenes('v1.0-trainval', dataroot=str(data_root), verbose=False)
    scenes = {}
    for scene in nusc.scene:
        if scene['name'] not in train:
            continue
        frames, token = [], scene['first_sample_token']
        while token:
            frame = nusc.get('sample', token)
            frames.append(frame)
            token = frame['next']
        scenes[scene['name']] = frames
    assert len(scenes) == 700
    raw = json.loads((train_data/'detections.json').read_text())['results']
    assert set(raw) == {f['token'] for frames in scenes.values() for f in frames}
    classes = config_factory('tracking_nips_2019').class_range
    detections = {token: eligible_boxes(boxes, classes, .1) for token, boxes in raw.items()}
    del raw
    split = json.loads((train_data/'split.json').read_text())
    assert set(split['train_scenes']).isdisjoint(split['dev_scenes'])
    assert set(split['train_scenes']+split['dev_scenes']) == set(scenes)
    assert not set(scenes) & set(split['official_val_scenes'])
    WORK.update(nusc=nusc, detections=detections, output=output)
    (output/'scenes').mkdir(exist_ok=True)
    reports = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('fork')) as pool:
        for index, report in enumerate(pool.map(build_scene, sorted(scenes.items())), 1):
            reports.append(report)
            if index % 20 == 0:
                print(f'Tracking/features: {index}/700 scenes', flush=True)
    summary = dict(branch='penalty8', features='causal estimated track states only',
                   detections_sha256=file_hash(train_data/'detections.json'), split_sha256=file_hash(train_data/'split.json'))
    for subset in ('train', 'dev'):
        pieces = [np.load(output/'scenes'/(scene+'.npz'), allow_pickle=False) for scene in split[subset+'_scenes']]
        merged = {key: np.concatenate([d[key] for d in pieces]) for key in pieces[0].files}
        for piece in pieces:
            piece.close()
        np.savez_compressed(output/(subset+'.npz'), **merged)
        summary[subset] = dict(anchors=len(merged['labeled']), labeled=int(merged['labeled'].sum()),
            usable_labeled=int((merged['labeled'] & merged['usable']).sum()),
            scenes=len(split[subset+'_scenes']), scenes_with_predictions=len(set(merged['scene'])),
            empty_prediction_scenes=sorted(set(split[subset+'_scenes'])-set(merged['scene'])),
            distinct_targets=len(set(merged['instance_token'][merged['labeled']])),
            moving_labeled=int((merged['labeled'] & merged['moving']).sum()),
            stationary_labeled=int((merged['labeled'] & ~merged['moving']).sum()),
            turning_labeled=int((merged['labeled'] & (merged['motion'] == 'turning')).sum()))
    summary['per_scene'] = reports
    (output/'train_dataset.json').write_text(json.dumps(summary, indent=2))
    (output/'split.json').write_text(json.dumps(split, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_scene'}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=('train', 'val'))
    parser.add_argument('--output', type=Path, default=ROOT/'trajectory_prediction/gru_data_v1')
    parser.add_argument('--train-data', type=Path, default=ROOT/'trajectory_prediction/train_data_v1')
    location = ROOT/'trajectory_prediction/train_data_v1/data_root.json'
    default_data = Path(json.loads(location.read_text())['path']) if location.exists() else ROOT.parent/'nuscenes_trainval_val'
    parser.add_argument('--data-root', type=Path, default=default_data)
    parser.add_argument('--baseline', type=Path, default=ROOT/'trajectory_prediction/outputs/val_v1')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.subset == 'val':
        build_val(args.baseline, args.output)
    else:
        build_train(args.data_root, args.train_data, args.output, args.workers)


if __name__ == '__main__':
    main()
