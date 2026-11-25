"""Audit Doppler-assisted assignment using fixed detections and cached radar observations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory

from run_bevfusion_radar_tracking import MAX_MISSED, MIN_TRACK_SCORE, MODE, TRACK_GATE_M
from run_bevfusion_radar_tracking import match_annotations
from run_bevfusion_tracking import VALIDATION_SPLITS, evaluate, position_cost, solve_assignment
from run_bevfusion_tracking import split_scenes, track_scene


def doppler_terms(tracks, candidates, obs):
    ray = np.asarray(obs['direction_xy'])
    state = np.array([tracks[i].state[2:] for i in candidates])
    cov = np.array([tracks[i].covariance[2:, 2:] for i in candidates])
    predicted = state @ ray
    variance = (ray @ cov @ ray) + obs['variance']
    residual = obs['radar_radial_mps'] - predicted
    return predicted, variance, residual**2 / variance


def radar_cost(tracks, distance, allowed, observations, weight, nis_cap):
    """Use Doppler for ambiguous boxes; keep the baseline's positional gate."""
    cost = distance.copy()
    for j, obs in observations.items():
        candidates = np.flatnonzero(allowed[:, j])
        if len(candidates) >= 2:
            _, _, nis = doppler_terms(tracks, candidates, obs)
            cost[candidates, j] += weight * np.minimum(nis, nis_cap)
    return cost


def build_matcher(weight, nis_cap):
    def match(tracks, predicted, boxes, gate, observations):
        if not tracks or not boxes:
            return []
        distance, allowed = position_cost(tracks, predicted, boxes, gate)
        return solve_assignment(radar_cost(tracks, distance, allowed, observations, weight, nis_cap), allowed)
    return match


class SameFrameAudit:
    """Score both assignments off the history of the position-only tracker."""

    def __init__(self, labels, weight, nis_cap, collect_example, diagnose=None):
        self.labels = labels
        self.weight = weight
        self.nis_cap = nis_cap
        self.counts = Counter()
        self.collect_example = collect_example
        self.diagnose = diagnose

    def __call__(self, token, tracks, predicted, boxes, matches, observations):
        self.counts['frames'] += 1
        if not tracks or not boxes or not observations:
            return
        distance, allowed = position_cost(tracks, predicted, boxes, TRACK_GATE_M)
        identity = [self.labels.get(id(t.last_box)) for t in tracks]
        position = {int(j): int(i) for i, j in matches}
        cost = radar_cost(tracks, distance, allowed, observations, self.weight, self.nis_cap)
        alternative = {int(j): int(i) for i, j in solve_assignment(cost, allowed)}
        for j, box in enumerate(boxes):
            truth = self.labels.get(id(box))
            candidates = np.flatnonzero(allowed[:, j])
            if j not in observations or truth is None or len(candidates) < 2:
                continue
            self.counts['radar_ambiguous_gt_boxes'] += 1
            if not any(identity[i] == truth for i in candidates):
                self.counts['no_correct_track_in_gate'] += 1
                continue

            def status(i):
                if i is None:
                    return 'unmatched'
                if identity[i] is None:
                    return 'unknown_identity'
                return 'correct' if identity[i] == truth else 'wrong'

            before, after = position.get(j), alternative.get(j)
            first, second = status(before), status(after)
            if self.diagnose is not None and first == second == 'wrong':
                self.diagnose(token, j, boxes, tracks, identity, truth, before, after, observations[j],
                              candidates, distance, allowed, cost, alternative)
            self.counts['scorable'] += 1
            self.counts[f'position_{first}'] += 1
            self.counts[f'radar_{second}'] += 1
            self.counts[f'{first}_to_{second}'] += 1
            if before != after:
                self.counts['assignment_changed'] += 1
            if (first == 'correct') != (second == 'correct'):
                obs = observations[j]
                ray = np.asarray(obs['direction_xy'])
                self.collect_example(dict(
                    sample_token=token, detection_index=j, radar_channel=obs['channel'],
                    radar_radial_mps=obs['radar_radial_mps'], before=first, after=second,
                    candidates=[dict(
                        center_distance_m=float(distance[i, j]),
                        predicted_radial_mps=float(ray @ tracks[i].state[2:]),
                        is_correct=identity[i] == truth,
                        position_choice=bool(i == before), radar_choice=bool(i == after))
                        for i in candidates]))


def adjacent_id_audit(frames, labels, detections, results):
    """Count switches between consecutive GT-matched detections, at the tracker score cut."""
    previous = {}
    compared = switches = 0
    for sample in frames:
        token = sample['token']
        current = {labels[id(box)]: tracked['tracking_id']
                   for box, tracked in zip(detections[token], results[token])
                   if id(box) in labels}
        common = previous.keys() & current.keys()
        compared += len(common)
        switches += sum(previous[k] != current[k] for k in common)
        previous = current
    return Counter(compared=compared, switches=switches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, required=True)
    parser.add_argument('--detections', type=Path, required=True)
    parser.add_argument('--radar-updates', type=Path, required=True)
    parser.add_argument('--reference-tracks', type=Path, help='Check the position baseline against a saved run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=VALIDATION_SPLITS, default='val')
    parser.add_argument('--weight', type=float, default=0.5, help='Meters per unit of capped NIS')
    parser.add_argument('--nis-cap', type=float, default=4.)
    parser.add_argument('--official', action='store_true', help='Also run nuScenes official evaluation')
    parser.add_argument('--diagnose-misses', action='store_true', help='Record confirmed wrong-to-wrong cases')
    args = parser.parse_args()
    if not np.isfinite([args.weight, args.nis_cap]).all() or min(args.weight, args.nis_cap) < 0:
        parser.error('Weight and NIS limit must be finite and nonnegative')
    args.output.mkdir(parents=True, exist_ok=False)
    version, _ = VALIDATION_SPLITS[args.split]
    nusc = NuScenes(version, dataroot=str(args.dataroot), verbose=False)
    scenes = split_scenes(nusc, args.split)
    cfg = config_factory('tracking_nips_2019')
    data = json.loads(args.detections.read_text())
    if set(data['results']) != {s['token'] for seq in scenes.values() for s in seq}:
        raise ValueError(f'Detection tokens do not match the official {args.split} split')
    detections = {token: [b for b in boxes if b['detection_score'] >= MIN_TRACK_SCORE
                          and b['detection_name'] in cfg.class_range]
                  for token, boxes in data['results'].items()}
    reference = json.loads(args.reference_tracks.read_text())['results'] if args.reference_tracks else None
    radar = {token: {} for token in detections}
    for obs in json.loads(args.radar_updates.read_text()):
        token, j = obs['sample_token'], obs['detection_index']
        if j in radar[token] or not 0 <= j < len(detections[token]):
            raise ValueError('Radar cache does not index the supplied detections')
        box = detections[token][j]
        if not np.isclose(np.dot(obs['direction_xy'], box['velocity']), obs['detector_radial_mps']):
            raise ValueError('Radar cache was generated from another detection file or order')
        radar[token][j] = obs
    print(f'Replaying {len(scenes)} scenes; radar observations cached for {sum(map(len, radar.values()))} boxes',
          flush=True)

    totals = Counter()
    adjacent = defaultdict(Counter)
    examples = defaultdict(list)
    per_scene = {}
    results = {}
    radar_matcher = build_matcher(args.weight, args.nis_cap)
    diagnose = None
    if args.diagnose_misses:
        from audit_bevfusion_radar_association_misses import MissAudit

        diagnose = MissAudit(nusc, args.nis_cap, doppler_terms)

    for scene_index, (name, frames) in enumerate(scenes.items(), 1):
        labels = {}
        for sample in frames:
            token = sample['token']
            boxes = detections[token]
            projected = [dict(box, tracking_score=box['detection_score'],
                              tracking_name=box['detection_name']) for box in boxes]
            labels.update((id(boxes[j]), a['instance_token'])
                          for j, a in match_annotations(nusc, sample, projected).items())

        def collect(row):
            key = f"{row['before']}_to_{row['after']}"
            if len(examples[key]) < 3:
                examples[key].append(dict(row, scene=name))

        common = (frames, detections, cfg.class_range, MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED)
        audit = SameFrameAudit(labels, args.weight, args.nis_cap, collect, diagnose)
        baseline = track_scene(*common, radar=radar, publish_filtered_velocity=True, on_match=audit)
        if reference is not None:
            for token, boxes in baseline.items():
                expected = reference[token]
                if len(boxes) != len(expected) or any(
                    {k: v for k, v in a.items() if k != 'velocity'} !=
                    {k: v for k, v in b.items() if k != 'velocity'}
                    or not np.allclose(a['velocity'], b['velocity'], rtol=0., atol=1e-10)
                    for a, b in zip(boxes, expected)
                ):
                    raise RuntimeError(f'Position baseline did not reproduce the saved run at {token}')
        enhanced = track_scene(*common, radar=radar, publish_filtered_velocity=True, match_fn=radar_matcher)
        totals.update(audit.counts)
        per_scene[name] = dict(audit.counts)
        adjacent['position'].update(adjacent_id_audit(frames, labels, detections, baseline))
        adjacent['radar'].update(adjacent_id_audit(frames, labels, detections, enhanced))
        results.update(enhanced)
        if scene_index % 25 == 0 or scene_index == len(scenes):
            print(f'Replayed {scene_index}/{len(scenes)} scenes', flush=True)

    if adjacent['position']['compared'] != adjacent['radar']['compared']:
        raise RuntimeError('ID comparison must use exactly the same GT detections in both branches')
    report = dict(split=args.split, scenes=len(scenes), weight_m=args.weight, nis_cap=args.nis_cap,
                  position_gate_m=TRACK_GATE_M, detections_min_score=MIN_TRACK_SCORE,
                  verified_against_reference=reference is not None,
                  same_frame=dict(totals), adjacent_ids=dict(adjacent), examples=dict(examples),
                  per_scene=per_scene)
    report_path = args.output / 'summary.json'
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    if diagnose is not None:
        if len(diagnose.cases) != totals['wrong_to_wrong']:
            raise RuntimeError('Missing wrong-to-wrong diagnostic cases')
        misses = diagnose.report(totals['no_correct_track_in_gate'])
        (args.output / 'misses.json').write_text(json.dumps(misses, indent=2, allow_nan=False))
        print(json.dumps(misses['counts'], indent=2), flush=True)
    (args.output / 'radar_association_tracks.json').write_text(json.dumps(
        dict(meta=dict(data['meta'], use_radar=True), results=results), allow_nan=False))
    print(json.dumps({key: report[key] for key in ('same_frame', 'adjacent_ids')}, indent=2), flush=True)
    if args.official:
        del nusc, results, data, detections, radar, reference
        metrics_dir = args.output / 'official'
        evaluate(args.output / 'radar_association_tracks.json', metrics_dir, args.dataroot, cfg, args.split)
        metrics = json.loads((metrics_dir / 'metrics_summary.json').read_text())
        report['official'] = {key: metrics[key] for key in ('amota', 'ids', 'recall', 'fp', 'fn')}
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(report['official'], indent=2), flush=True)


if __name__ == '__main__':
    main()
