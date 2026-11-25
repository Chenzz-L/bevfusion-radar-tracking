"""Replay saved BEVFusion detections and evaluate causal car CV/CTRV forecasts.

Run from any directory; defaults resolve relative to the BEVFusion project root.
No inference, GPU, model training or official prediction benchmark is involved.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from run_bevfusion_tracking import eligible_boxes, split_scenes, track_scene, VALIDATION_SPLITS
from run_bevfusion_radar_tracking import MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED
from run_bevfusion_radar_association import build_matcher
from run_bevfusion_optional_matching import matcher
from motion import (OFFSETS, HISTORY_SECONDS, MIN_HISTORY_SPAN, MAX_HISTORY_GAP,
                    MIN_TURN_SPEED, MAX_YAW_RATE, yaw_from_quaternion, forecast,
                    future_xy, label_motion)

BRANCHES = ('no_radar', 'radar_fixed', 'radar_position', 'radar_association', 'penalty8')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')


def build_labels(nusc, scenes, detections):
    """Score-ordered 1:1 current-frame matching, then a fixed future GT identity."""
    labels, counts = {}, Counter()
    for frames in scenes.values():
        for sample in frames:
            token = sample['token']
            lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            ego = nusc.get('ego_pose', lidar['ego_pose_token'])['translation'][:2]
            annotations = [nusc.get('sample_annotation', a) for a in sample['anns']]
            annotations = [a for a in annotations if a['category_name'] == 'vehicle.car'
                           and a['num_lidar_pts'] + a['num_radar_pts'] > 0
                           and np.linalg.norm(np.asarray(a['translation'][:2]) - ego) <= 50.]
            counts['current_visible_in_range_gt_cars'] += len(annotations)
            targets = {}
            for i, ann in enumerate(annotations):
                future = future_xy(nusc, ann, sample['timestamp'])
                if future is not None:
                    moving, motion = label_motion(ann['translation'][:2], future)
                    targets[i] = dict(instance_token=ann['instance_token'], future_xy=future.tolist(),
                                      origin_xy=ann['translation'][:2], moving=moving, motion=motion)
            counts['eligible_gt_anchors_full_3s'] += len(targets)
            counts['gt_anchors_excluded_incomplete_future'] += len(annotations) - len(targets)
            boxes = detections[token]
            indices = [j for j, b in enumerate(boxes) if b['detection_name'] == 'car'
                       and np.linalg.norm(np.asarray(b['translation'][:2]) - ego) <= 50.]
            counts['prediction_anchors'] += len(indices)
            centers = np.array([a['translation'][:2] for a in annotations]).reshape(-1, 2)
            used, matches = set(), {}
            for j in sorted(indices, key=lambda j: (-boxes[j]['detection_score'], j)):
                if not len(centers):
                    break
                distances = np.linalg.norm(centers - boxes[j]['translation'][:2], axis=1)
                for i in used:
                    distances[i] = np.inf
                i = int(np.argmin(distances))
                if distances[i] < 2.:
                    used.add(i)
                    if i in targets:
                        matches[j] = dict(targets[i], current_match_distance_m=float(distances[i]))
            counts['matched_current_gt_anchors'] += len(used)
            counts['scored_prediction_anchors'] += len(matches)
            counts['matched_but_incomplete_future'] += len(used) - len(matches)
            counts['unmatched_prediction_anchors'] += len(indices) - len(used)
            labels[token] = dict(indices=indices, matches=matches)
    counts = dict(counts)
    denominator = counts['eligible_gt_anchors_full_3s']
    counts['eligible_gt_coverage'] = counts['scored_prediction_anchors'] / denominator if denominator else None
    return labels, counts


class Metrics:
    def __init__(self):
        self.errors = defaultdict(list)
        self.instances = defaultdict(set)
        self.fallback = Counter()
        self.scored_fallback = Counter()
        self.latencies = []
        self.scenes = defaultdict(list)
        self.paired = {}

    def add(self, scene, token, j, label, predictions, fallback, has_radar):
        groups = ['all', 'moving' if label['moving'] else 'stationary', label['motion'],
                  'radar_supported' if has_radar else 'no_current_radar']
        if has_radar and label['moving']:
            groups.append('moving_radar_supported')
        self.scored_fallback[fallback or 'ctrv_used'] += 1
        per_method = {}
        for method, pred in predictions.items():
            errors = np.linalg.norm(pred - np.asarray(label['future_xy']), axis=1)
            per_method[method] = errors.tolist()
            for group in set(groups):
                self.errors[(method, group)].append(errors)
                self.instances[group].add(label['instance_token'])
            self.scenes[(scene, method)].append(errors)
        key = (token, label['instance_token'])
        if key in self.paired:
            raise RuntimeError('Two detections matched the same current GT instance')
        self.paired[key] = per_method
        return per_method

    @staticmethod
    def summarize_errors(rows):
        if not len(rows):
            return dict(count=0)
        values = np.asarray(rows)
        return dict(count=len(values), ade_3s_m=float(values.mean()),
                    ade_1s_m=float(values[:, :2].mean()), ade_2s_m=float(values[:, :4].mean()),
                    fde_1s_m=float(values[:, 1].mean()), fde_2s_m=float(values[:, 3].mean()),
                    fde_3s_m=float(values[:, 5].mean()))

    def summary(self):
        models = {method: {} for method in ('cv', 'ctrv')}
        for (method, group), rows in self.errors.items():
            models[method][group] = dict(self.summarize_errors(rows),
                                        distinct_targets=len(self.instances[group]))
        per_scene = defaultdict(dict)
        for (scene, method), rows in self.scenes.items():
            per_scene[scene][method] = self.summarize_errors(rows)
        latency = np.array(self.latencies) * 1e3
        return dict(models=models, ctrv_usage_all_predictions=dict(self.fallback),
                    ctrv_usage_scored_predictions=dict(self.scored_fallback), per_scene=dict(per_scene),
                    joint_cv_ctrv_python_latency_ms=dict(count=len(latency),
                        mean=float(latency.mean()), p50=float(np.median(latency)),
                        p95=float(np.percentile(latency, 95))))


def compare_pair(left, right):
    common = sorted(left.paired.keys() & right.paired.keys())
    result = dict(common_anchors=len(common), left_only=len(left.paired.keys() - right.paired.keys()),
                  right_only=len(right.paired.keys() - left.paired.keys()), models={})
    for method in ('cv', 'ctrv'):
        a = np.array([left.paired[k][method] for k in common])
        b = np.array([right.paired[k][method] for k in common])
        if not len(common):
            continue
        result['models'][method] = dict(
            left=Metrics.summarize_errors(a), right=Metrics.summarize_errors(b),
            ade_change_m=float((b-a).mean()), fde_3s_change_m=float((b[:, -1]-a[:, -1]).mean()),
            fde_3s_improved_fraction=float(np.mean(b[:, -1] < a[:, -1])))
    return result


def verify_reference(results, reference):
    count = 0
    for token, rows in results.items():
        expected = reference[token]
        if len(rows) != len(expected):
            raise RuntimeError('Reference output count changed at ' + token)
        for actual, old in zip(rows, expected):
            if {k: v for k, v in actual.items() if k != 'velocity'} != {
                    k: v for k, v in old.items() if k != 'velocity'}:
                raise RuntimeError('Reference geometry or identity changed at ' + token)
            np.testing.assert_allclose(actual['velocity'], old['velocity'], rtol=0., atol=1e-10)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('mini_val', 'val'), required=True)
    parser.add_argument('--project-root', type=Path, default=ROOT)
    parser.add_argument('--dataroot', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--position-source', choices=('detection', 'filtered'), default='detection')
    args = parser.parse_args()
    project = args.project_root.resolve()
    split_root = project / ('mini_val' if args.split == 'mini_val' else 'full_val')
    dataroot = args.dataroot or (project.parent if args.split == 'mini_val'
                               else project.parent / 'nuscenes_trainval_val')
    detection_path = split_root / ('camera_selection_v1/all6/pred_instances_3d/results_nusc.json'
                                   if args.split == 'mini_val' else 'predictions/pred_instances_3d/results_nusc.json')
    radar_path = split_root / 'tracking_five_radars_v1/five_radar_updates.json'
    args.output.mkdir(parents=True, exist_ok=False)
    paths = {'detections': detection_path, 'radar_cache': radar_path}
    paths.update({path.name: path for path in Path(__file__).parent.glob('*.py')})
    for name in ('run_bevfusion_tracking.py', 'run_bevfusion_radar_tracking.py',
                 'run_bevfusion_radar_association.py', 'run_bevfusion_optional_matching.py'):
        paths[name] = project / name
    manifest = {key: dict(path=str(path), sha256=file_hash(path), bytes=path.stat().st_size)
                for key, path in paths.items()}
    dump(args.output / 'manifest.json', manifest)
    nusc = NuScenes(VALIDATION_SPLITS[args.split][0], dataroot=str(dataroot), verbose=False)
    scenes = split_scenes(nusc, args.split)
    raw = json.loads(detection_path.read_text())['results']
    expected = {s['token'] for frames in scenes.values() for s in frames}
    if set(raw) != expected:
        raise ValueError('Detection frame tokens differ from the complete requested split')
    classes = config_factory('tracking_nips_2019').class_range
    detections = {t: eligible_boxes(rows, classes, MIN_TRACK_SCORE) for t, rows in raw.items()}
    del raw
    radar = {t: {} for t in detections}
    for obs in json.loads(radar_path.read_text()):
        token, j = obs['sample_token'], obs['detection_index']
        if j in radar[token] or not 0 <= j < len(detections[token]):
            raise ValueError('Invalid cached radar detection index')
        if not np.isclose(np.dot(detections[token][j]['velocity'], obs['direction_xy']), obs['detector_radial_mps']):
            raise ValueError('Radar cache and detector velocities differ')
        radar[token][j] = obs
    print(f'Loaded {args.split}: {len(scenes)} scenes, {len(expected)} frames', flush=True)
    labels, coverage = build_labels(nusc, scenes, detections)
    print('GT cohort: ' + json.dumps(coverage), flush=True)
    report = dict(schema_version=1, split=args.split, num_scenes=len(scenes), num_frames=len(expected),
        protocol='Custom car forecasting from tracked detections; NOT official nuScenes prediction evaluation',
        position_source=args.position_source, horizon_s=3., offsets_s=OFFSETS.tolist(),
        history_s=HISTORY_SECONDS, min_history_span_s=MIN_HISTORY_SPAN, min_history_observations=3,
        max_history_gap_s=MAX_HISTORY_GAP, min_ctrv_speed_mps=MIN_TURN_SPEED, max_abs_yaw_rate_rad_s=MAX_YAW_RATE,
        prediction_score_threshold=MIN_TRACK_SCORE, range_m=50., gt_match_distance_strictly_less_than_m=2.,
        gt_current_visibility='num_lidar_pts + num_radar_pts > 0',
        gt_future='Same instance; actual timestamps; linear interpolation; max gap 0.75s; complete 3s required',
        grouping='Moving: mean GT future segment speed >=1m/s; turning: heading change >=15deg; '
                 'acceleration/braking: last vs first two segment mean speeds differ >=1m/s. Evaluation only.',
        caveats=['Penalty 8 was previously selected on val.', 'No GRU training performed.',
                 'Conditional ADE/FDE do not penalize unmatched predictions; coverage and unmatched counts reported.',
                 'All horizons share the full-3s eligible cohort; no official prediction-split claim.',
                 'Timing covers joint CV/CTRV prediction only, including history filtering; excludes tracking and I/O.'],
        coverage=coverage, branches={}, comparisons={})
    metrics, frozen, frozen_ids = {}, {}, {}
    references = {'no_radar': split_root / 'tracking_five_radars_v1/kalman_tracks.json',
                  'radar_position': split_root / 'tracking_five_radars_v1/kalman_five_radars_tracks.json'}
    if args.split == 'val':
        references.update(radar_association=split_root / 'radar_association_v1/radar_association_tracks.json',
                          penalty8=split_root / 'official_penalty8_pair/penalty8_tracks.json')
    for branch in BRANCHES:
        started = time.perf_counter()
        stats = Metrics()
        reference_path = references.get(branch)
        reference = json.loads(reference_path.read_text())['results'] if reference_path else None
        if reference_path:
            manifest['reference_' + branch] = dict(path=str(reference_path), sha256=file_hash(reference_path))
        verified_boxes = 0
        with gzip.open(args.output / (branch + '_states.jsonl.gz'), 'wt', encoding='utf-8') as state_file, \
             gzip.open(args.output / (branch + '_forecasts.jsonl.gz'), 'wt', encoding='utf-8') as pred_file:
            for scene_index, (scene_name, frames) in enumerate(scenes.items(), 1):
                states = defaultdict(list)
                birth = {}

                def capture(token, timestamp, tid, track, j, obs):
                    if track.last_box['detection_name'] != 'car':
                        return
                    birth.setdefault(tid, timestamp)
                    row = dict(sample_token=token, timestamp_us=timestamp, tracking_id=tid,
                               detection_index=j, observed=j is not None, missed_frames=track.missed,
                               track_age_s=(timestamp-birth[tid])/1e6, state=track.state.tolist(),
                               covariance=track.covariance.tolist(), yaw_rad=yaw_from_quaternion(track.last_box['rotation']),
                               detection_xy=track.last_box['translation'][:2] if j is not None else None,
                               score=track.last_box['detection_score'], radar_updated=obs is not None,
                               radar_channel=obs['channel'] if obs else None)
                    states[token].append(row)
                    write_row(state_file, dict(scene=scene_name, **row))

                def remember(token, tracks, predicted, boxes, matches, observations):
                    frozen[token] = list(matches)

                # track_scene invokes the matcher in frame order. Fixed indices are safe
                # because the same assignments reproduce births, deletions and active order.
                cursor = iter(frames)

                def fixed_match(tracks, predicted, boxes, gate, observations):
                    token = next(cursor)['token']
                    return frozen[token]

                match_fn = {'no_radar': None, 'radar_fixed': fixed_match, 'radar_position': None,
                            'radar_association': build_matcher(.5, 4.), 'penalty8': matcher(8.)}[branch]
                results = track_scene(frames, detections, classes, MODE, TRACK_GATE_M, MIN_TRACK_SCORE,
                                      MAX_MISSED, radar=None if branch == 'no_radar' else radar,
                                      publish_filtered_velocity=True, match_fn=match_fn,
                                      on_match=remember if branch == 'no_radar' else None, on_state=capture)
                if reference is not None:
                    verified_boxes += verify_reference(results, reference)
                for token, rows in results.items():
                    ids = [r['tracking_id'] for r in rows]
                    if branch == 'no_radar':
                        frozen_ids[token] = ids
                    elif branch == 'radar_fixed' and ids != frozen_ids[token]:
                        raise RuntimeError('Fixed-association branch changed identity history')
                history = defaultdict(list)
                for sample in frames:
                    token = sample['token']
                    selected = set(labels[token]['indices'])
                    for row in states[token]:
                        tid = row['tracking_id']
                        history[tid].append(row)
                        history[tid] = [h for h in history[tid]
                                        if row['timestamp_us'] - h['timestamp_us'] <= HISTORY_SECONDS * 1e6]
                        j = row['detection_index']
                        if not row['observed'] or j not in selected:
                            continue
                        tick = time.perf_counter()
                        predictions, rate, fallback = forecast(history[tid], args.position_source)
                        stats.latencies.append(time.perf_counter() - tick)
                        stats.fallback[fallback or 'ctrv_used'] += 1
                        label = labels[token]['matches'].get(j)
                        errors = stats.add(scene_name, token, j, label, predictions, fallback, j in radar[token]) if label else None
                        write_row(pred_file, dict(scene=scene_name, sample_token=token, detection_index=j,
                            tracking_id=tid, observed_history_count=sum(h['observed'] for h in history[tid]),
                            current_has_radar=j in radar[token],
                            yaw_rate_rad_s=rate, ctrv_fallback=fallback,
                            predictions={m: xy.tolist() for m, xy in predictions.items()},
                            evaluation=label, errors_m=errors))
                if scene_index % 25 == 0 or scene_index == len(scenes):
                    print(f'{branch}: {scene_index}/{len(scenes)} scenes', flush=True)
        if len(stats.paired) != coverage['scored_prediction_anchors']:
            raise RuntimeError('Scored anchors were dropped by predictor')
        metrics[branch] = stats
        report['branches'][branch] = dict(stats.summary(), verified_reference_boxes=verified_boxes,
            reference_path=str(reference_path) if reference_path else None,
            elapsed_including_replay_io_s=time.perf_counter()-started)
        dump(args.output / 'summary.partial.json', report)
        del reference
    for left, right in [('no_radar', 'radar_fixed'), ('radar_association', 'penalty8'),
                        ('no_radar', 'radar_position')]:
        report['comparisons'][left + '__vs__' + right] = compare_pair(metrics[left], metrics[right])
    report['comparisons']['no_radar__vs__radar_fixed']['interpretation'] = (
        'Velocity update with frozen association and identical detection anchors' if args.position_source == 'detection'
        else 'State update with frozen association; both filtered position and velocity may change')
    dump(args.output / 'manifest.json', manifest)
    dump(args.output / 'summary.json', report)
    print(json.dumps({branch: report['branches'][branch]['models'] for branch in BRANCHES}), flush=True)


if __name__ == '__main__':
    main()
