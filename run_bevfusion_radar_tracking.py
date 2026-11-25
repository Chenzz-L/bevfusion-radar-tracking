"""Compare Kalman tracking with and without radar radial updates."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.eval.detection.utils import category_to_detection_name

from audit_bevfusion_front_radar import BOX_MARGIN_M, MIN_SCORE, RADIAL_GATE_MPS
from audit_bevfusion_front_radar import align_boxes, associate, load_radar
from run_bevfusion_tracking import ACCELERATION_STD_MPS2, DETECTIONS, PROJECT, VALIDATION_SPLITS
from run_bevfusion_tracking import eligible_boxes, evaluate, split_scenes, track_scene


MODE = 'kalman_position_velocity'
MIN_TRACK_SCORE = 0.1
TRACK_GATE_M = 4.0
MAX_MISSED = 1
RADAR_MAX_AGE_MS = 150.0
RADAR_STD_MPS = 1.0
GT_MATCH_DISTANCE_M = 2.0
FRONT_RADAR = 'RADAR_FRONT'
ALL_RADARS = (FRONT_RADAR, 'RADAR_FRONT_LEFT', 'RADAR_FRONT_RIGHT',
              'RADAR_BACK_LEFT', 'RADAR_BACK_RIGHT')


def channel_observations(frame, indexed, channel):
    observations, _ = associate(frame, align_boxes(frame, indexed))
    candidates = defaultdict(list)
    for measurement in observations:
        if measurement['passed_speed_gate']:
            candidates[int(measurement['tracking_id'])].append(measurement)

    age = -frame['delta_s']
    # Treat the short radar-to-LiDAR age as additional velocity uncertainty.
    variance = RADAR_STD_MPS ** 2 + (age * ACCELERATION_STD_MPS2) ** 2
    result = {}
    for j, measurements in candidates.items():
        speeds = np.array([m['radar_radial_mps'] for m in measurements])
        median = np.median(speeds)
        deviations = np.abs(speeds - median)
        representative = measurements[int(np.argmin(deviations))]
        direction = frame['rays'][representative['point_index'], :2].tolist()
        result[j] = dict(channel=channel, direction_xy=direction, variance=variance,
                         radar_radial_mps=representative['radar_radial_mps'],
                         detector_radial_mps=representative['detector_radial_mps'],
                         supporting_returns=len(measurements), radar_age_ms=age * 1000,
                         radial_mad_mps=float(np.median(deviations)))
    return result


def observation_priority(obs):
    return obs['supporting_returns'], -obs['radial_mad_mps'], -obs['radar_age_ms']


def build_observations(nusc, scenes, detections, classes, channels=(FRONT_RADAR,)):
    by_frame = {}
    scene_stats = {}
    for scene_index, (name, samples) in enumerate(scenes.items(), 1):
        stats = dict(frames=len(samples), radar_frames=0, frames_with_update=0,
                     measurements=0, max_used_radar_age_ms=None)
        ages = []
        selected_channels = Counter()
        for sample in samples:
            token = sample['token']
            lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            if lidar['timestamp'] != sample['timestamp']:
                raise ValueError('This replay expects the sample time to equal the LiDAR keyframe time')
            boxes = eligible_boxes(detections[token], classes, MIN_TRACK_SCORE)
            indexed = [dict(box, tracking_id=str(j), tracking_name=box['detection_name'],
                            tracking_score=box['detection_score']) for j, box in enumerate(boxes)]
            selected = {}
            available = False
            for channel in channels:
                frame = load_radar(nusc, sample, RADAR_MAX_AGE_MS, channel)
                if frame['radar'] is None:
                    continue
                available = True
                for j, obs in channel_observations(frame, indexed, channel).items():
                    if j not in selected or observation_priority(obs) > observation_priority(selected[j]):
                        selected[j] = obs
            by_frame[token] = selected
            stats['radar_frames'] += int(available)
            if selected:
                stats['frames_with_update'] += 1
                stats['measurements'] += len(selected)
                ages.extend(obs['radar_age_ms'] for obs in selected.values())
                selected_channels.update(obs['channel'] for obs in selected.values())
        stats['max_used_radar_age_ms'] = max(ages, default=None)
        stats['selected_by_channel'] = dict(selected_channels)
        scene_stats[name] = stats
        if scene_index % 25 == 0 or scene_index == len(scenes):
            print(f'Radar observations ({len(channels)} channels): {scene_index}/{len(scenes)} scenes',
                  flush=True)
    return by_frame, scene_stats


def match_annotations(nusc, sample, boxes):
    annotations = [nusc.get('sample_annotation', token) for token in sample['anns']]
    if not annotations:
        return {}
    centers = np.array([ann['translation'][:2] for ann in annotations])
    classes = np.array([category_to_detection_name(ann['category_name']) for ann in annotations])
    matched = np.zeros(len(annotations), dtype=bool)
    result = {}
    indices = sorted(range(len(boxes)), key=lambda j: boxes[j]['tracking_score'], reverse=True)
    for j in indices:
        box = boxes[j]
        distances = np.linalg.norm(centers - box['translation'][:2], axis=1)
        distances[matched | (classes != box['tracking_name'])] = np.inf
        k = int(np.argmin(distances))
        if distances[k] < GT_MATCH_DISTANCE_M:
            matched[k] = True
            result[j] = annotations[k]
    return result


def velocity_metrics(nusc, scenes, baseline, fused, radar, front=None):
    rows = []
    for sample in (s for seq in scenes.values() for s in seq):
        token = sample['token']
        before = baseline[token]
        after = fused[token]
        geometry = ('translation', 'rotation', 'size', 'tracking_name', 'tracking_score')
        if len(before) != len(after) or any(a[key] != b[key] for a, b in zip(before, after)
                                            for key in geometry):
            raise ValueError(f'Detection boxes changed between branches at {token}')
        for j, ann in match_annotations(nusc, sample, before).items():
            gt = nusc.box_velocity(ann['token'])[:2]
            if not np.isfinite(gt).all():
                continue
            delta_before = np.asarray(before[j]['velocity']) - gt
            delta_after = np.asarray(after[j]['velocity']) - gt
            radar_observation = radar[token].get(j)
            row = dict(before=float(np.linalg.norm(delta_before)), after=float(np.linalg.norm(delta_after)),
                       instance=ann['instance_token'], has_radar=radar_observation is not None,
                       moving=bool(np.linalg.norm(gt) >= 1), has_front=front is not None and j in front[token])
            if radar_observation is not None:
                ray = np.asarray(radar_observation['direction_xy'])
                row.update(radial_before=abs(float(ray @ delta_before)),
                           radial_after=abs(float(ray @ delta_after)))
            rows.append(row)

    result = {}
    groups = dict(all_gt_matches=rows, radar_supported=[r for r in rows if r['has_radar']],
                  moving_radar_supported=[r for r in rows if r['has_radar'] and r['moving']])
    if front is not None:
        groups['moving_newly_covered'] = [r for r in groups['moving_radar_supported'] if not r['has_front']]
    for key, samples in groups.items():
        metrics = ('before', 'after') if key == 'all_gt_matches' else (
            'before', 'after', 'radial_before', 'radial_after')
        means = {metric: float(np.mean([r[metric] for r in samples])) for metric in metrics} if samples else {}
        result[key] = dict(count=len(samples), distinct_targets=len({r['instance'] for r in samples}), **means)
    return result


def evaluate_track_file(path, output, dataroot, split):
    return evaluate(path, output, dataroot, config_factory('tracking_nips_2019'), split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, default=PROJECT.parent)
    parser.add_argument('--detections', type=Path, default=DETECTIONS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=VALIDATION_SPLITS, default='mini_val')
    parser.add_argument('--all-radars', action='store_true', help='Add a five-channel comparison branch')
    args = parser.parse_args()
    version, _ = VALIDATION_SPLITS[args.split]
    nusc = NuScenes(version, dataroot=str(args.dataroot), verbose=False)
    scenes = split_scenes(nusc, args.split)
    cfg = config_factory('tracking_nips_2019')
    data = json.loads(args.detections.read_text())
    detections = data['results']
    if set(detections) != {s['token'] for frames in scenes.values() for s in frames}:
        raise ValueError(f'Prediction tokens do not match the official {args.split} split')
    args.output.mkdir(parents=True, exist_ok=False)
    print(f'Tracking {args.split}: {len(scenes)} scenes, {len(detections):,} keyframes', flush=True)
    radar, scene_stats = build_observations(nusc, scenes, detections, cfg.class_range)
    observations = {'kalman': None, 'kalman_radar': radar}
    radar_stats = {'kalman_radar': scene_stats}
    if args.all_radars:
        five, five_stats = build_observations(nusc, scenes, detections, cfg.class_range, ALL_RADARS)
        if any(set(radar[token]) - set(five[token]) for token in radar):
            raise RuntimeError('Five-radar coverage must contain every front-radar observation opportunity')
        observations['kalman_five_radars'] = five
        radar_stats['kalman_five_radars'] = five_stats

    outputs, updates_by_branch = {}, {}
    for name, branch in observations.items():
        print(f'Replaying {name}', flush=True)
        results, updates = {}, []
        for frames in scenes.values():
            results.update(track_scene(frames, detections, cfg.class_range, MODE, TRACK_GATE_M,
                                       MIN_TRACK_SCORE, MAX_MISSED, radar=branch, radar_updates=updates,
                                       publish_filtered_velocity=True))
        outputs[name] = results
        if branch is not None:
            if len(updates) != sum(v['measurements'] for v in radar_stats[name].values()):
                raise RuntimeError('Every selected radar measurement must update exactly one track')
            updates_by_branch[name] = updates

    before = outputs['kalman']
    after = outputs['kalman_radar']
    updates = updates_by_branch['kalman_radar']
    report = dict(split=args.split, num_scenes=len(scenes), num_frames=len(detections),
                  scenes=scene_stats, radar_channel=FRONT_RADAR, measurement_std_mps=RADAR_STD_MPS,
                  max_radar_age_ms=RADAR_MAX_AGE_MS, radar_box_score_min=MIN_SCORE,
                  radar_box_margin_m=BOX_MARGIN_M, radar_speed_gate_mps=RADIAL_GATE_MPS,
                  gt_match_distance_m=GT_MATCH_DISTANCE_M, gt_moving_threshold_mps=1.0,
                  radar_keyframe_update='Causal recent sweep, with age-dependent measurement variance',
                  velocity_error_mps=velocity_metrics(nusc, scenes, before, after, radar))
    if args.split == 'mini_val':
        example_token = scenes['scene-0103'][20]['token']
        report['example_frame_21'] = next((row for row in updates if row['sample_token'] == example_token and
                                          before[example_token][row['detection_index']]['tracking_id'] == 'fcbccedd-72'),
                                         None)
    if args.all_radars:
        report['five_radar_scenes'] = five_stats
        report['five_radar_channels'] = ALL_RADARS
        report['five_radar_selection'] = 'Most supporting returns, smallest radial MAD, lowest age'
        report['five_radar_cohort'] = {
            'front_against_kalman': velocity_metrics(nusc, scenes, before, after, five, front=radar),
            'five_against_kalman': velocity_metrics(nusc, scenes, before, outputs['kalman_five_radars'],
                                                   five, front=radar),
        }
    if args.split == 'mini_val':
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    (args.output / 'radar_updates.json').write_text(json.dumps(updates, indent=2, allow_nan=False))
    if args.all_radars:
        (args.output / 'five_radar_updates.json').write_text(
            json.dumps(updates_by_branch['kalman_five_radars'], indent=2, allow_nan=False))
    track_paths = {}
    for name, results in outputs.items():
        path = args.output / f'{name}_tracks.json'
        meta = dict(data['meta'], use_radar=(name != 'kalman'))
        path.write_text(json.dumps(dict(meta=meta, results=results), allow_nan=False))
        track_paths[name] = path
    print(f'Evaluating {len(track_paths)} tracking branches on {args.split}', flush=True)
    del nusc
    report['tracking'] = {}
    with ProcessPoolExecutor(max_workers=len(track_paths), mp_context=get_context('spawn')) as pool:
        jobs = {pool.submit(evaluate_track_file, path, args.output / name, args.dataroot, args.split): name
                for name, path in track_paths.items()}
        for job in as_completed(jobs):
            name = jobs[job]
            report['tracking'][name] = job.result()
            print(f'Finished evaluating {name}', flush=True)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report['tracking'], indent=2), flush=True)


if __name__ == '__main__':
    main()
