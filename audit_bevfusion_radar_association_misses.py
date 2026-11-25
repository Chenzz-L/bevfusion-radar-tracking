"""Explain confirmed same-frame association misses with forced assignments and GT checks."""

from collections import Counter

import numpy as np
from pyquaternion import Quaternion

from audit_bevfusion_front_radar import load_radar
from run_bevfusion_radar_tracking import RADAR_MAX_AGE_MS
from run_bevfusion_tracking import solve_assignment


EPS = 1e-8


def compare(correct, chosen):
    delta = correct - chosen
    return 'favors_correct' if delta < -EPS else 'favors_wrong' if delta > EPS else 'tie'


def forced_assignment(cost, allowed, row, col, chosen):
    """Reoptimize the frame with one correct track-to-box edge held fixed."""
    rows = np.flatnonzero(np.arange(cost.shape[0]) != row)
    cols = np.flatnonzero(np.arange(cost.shape[1]) != col)
    index = np.ix_(rows, cols)
    fixed = {col: row}
    fixed.update({int(cols[j]): int(rows[i])
                  for i, j in solve_assignment(cost[index], allowed[index])})
    return dict(
        lost_matches=len(chosen) - len(fixed),
        extra_total_cost=float(sum(cost[i, j] for j, i in fixed.items()) -
                               sum(cost[i, j] for j, i in chosen.items())),
        changed_boxes=sorted(int(j) for j in fixed.keys() | chosen.keys() if fixed.get(j) != chosen.get(j)),
    )


def ground_truth_velocity(nusc, annotation, timestamp):
    """Use the adjacent annotation interval containing the selected radar capture."""
    sample_time = nusc.get('sample', annotation['sample_token'])['timestamp']
    direction = 'prev' if timestamp <= sample_time else 'next'
    if annotation[direction]:
        other = nusc.get('sample_annotation', annotation[direction])
        other_time = nusc.get('sample', other['sample_token'])['timestamp']
        start, end = sorted((sample_time, other_time))
        if start <= timestamp <= end and 0 < end - start <= 1_500_000:
            velocity = (np.asarray(other['translation'][:2]) - annotation['translation'][:2]) / (
                (other_time - sample_time) / 1e6)
            return velocity, 'bracketed_annotations'
    velocity = nusc.box_velocity(annotation['token'])[:2]
    if np.isfinite(velocity).all():
        return velocity, 'devkit_box_velocity_fallback'
    return None, 'unavailable'


def inspect_return(nusc, token, obs, instance):
    sample = nusc.get('sample', token)
    annotations = [nusc.get('sample_annotation', a) for a in sample['anns']]
    truth = next(a for a in annotations if a['instance_token'] == instance)
    frame = load_radar(nusc, sample, RADAR_MAX_AGE_MS, obs['channel'])
    if frame['radar'] is None or not np.isclose(-frame['delta_s'] * 1e3, obs['radar_age_ms']):
        raise RuntimeError('The selected radar sweep does not match the cached observation')
    ray = np.asarray(obs['direction_xy'])
    candidates = np.flatnonzero(np.isclose(frame['radial'], obs['radar_radial_mps'], atol=1e-8, rtol=0.) &
                                np.all(np.isclose(frame['rays'][:, :2], ray, atol=1e-8, rtol=0.), axis=1))
    truth_velocity, method = ground_truth_velocity(nusc, truth, frame['radar']['timestamp'])
    result = dict(gt_speed_source=method, same_speed_and_ray_returns=len(candidates),
                  gt_category=truth['category_name'])
    if truth_velocity is None:
        return result
    radial = float(ray @ truth_velocity)
    result.update(gt_radial_mps=radial, radar_minus_gt_mps=obs['radar_radial_mps'] - radial)
    if len(candidates) == 1:
        point = frame['points'][candidates[0], :2]
        center = np.asarray(truth['translation'][:2]) + frame['delta_s'] * truth_velocity
        yaw = Quaternion(truth['rotation']).yaw_pitch_roll[0]
        c, s = np.cos(yaw), np.sin(yaw)
        local = (point - center) @ np.array([[c, -s], [s, c]])
        width, length = truth['size'][:2]
        margin = float(np.max(np.abs(local) - np.array([length, width]) / 2))
        result.update(estimated_gt_box_signed_margin_m=margin, point_in_estimated_gt_box=margin <= 0.)
    return result


class MissAudit:
    def __init__(self, nusc, nis_cap, doppler_terms):
        self.nusc = nusc
        self.nis_cap = nis_cap
        self.doppler_terms = doppler_terms
        self.cases = []

    def __call__(self, token, col, boxes, tracks, identities, truth, before, after, obs,
                 candidates, distance, allowed, cost, assignment):
        radial, variance, nis = self.doppler_terms(tracks, candidates, obs)
        clipped = np.minimum(nis, self.nis_cap)
        correct = [k for k, i in enumerate(candidates) if identities[i] == truth]
        chosen = int(np.flatnonzero(candidates == after)[0])
        residuals = np.abs(radial - obs['radar_radial_mps'])
        ids = candidates.tolist()
        forcing = {k: forced_assignment(cost, allowed, ids[k], col, assignment) for k in correct}
        best = min(correct, key=lambda k: (forcing[k]['lost_matches'], forcing[k]['extra_total_cost']))
        locally_best_correct = min(cost[ids[k], col] for k in correct)
        wrong = [i for i in ids if identities[i] != truth]
        local_vs_all = compare(locally_best_correct, min(cost[i, col] for i in wrong))
        local_vs_chosen = compare(locally_best_correct, cost[after, col])
        explanation = ('correct_edge_cheaper_but_global_tradeoff' if local_vs_chosen == 'favors_correct'
                       else 'local_combined_cost_favors_wrong' if local_vs_chosen == 'favors_wrong'
                       else 'local_combined_cost_tie')
        radar_evidence = compare(min(residuals[correct]), residuals[chosen])
        measurement = inspect_return(self.nusc, token, obs, truth)
        if 'gt_radial_mps' in measurement:
            measurement['closest_correct_track_minus_gt_mps'] = float(
                min(abs(radial[correct] - measurement['gt_radial_mps'])))
        assigned_box_by_track = {i: j for j, i in assignment.items()}
        sample = self.nusc.get('sample', token)
        scene = self.nusc.get('scene', sample['scene_token'])['name']
        self.cases.append(dict(
            scene=scene, sample_token=token, detection_index=col, detection_class=boxes[col]['detection_name'],
            radar_channel=obs['channel'], radar_radial_mps=obs['radar_radial_mps'],
            radar_age_ms=obs['radar_age_ms'], support=obs['supporting_returns'],
            radar_evidence=radar_evidence, nis_evidence=compare(min(nis[correct]), nis[chosen]),
            clipped_nis_evidence=compare(min(clipped[correct]), clipped[chosen]),
            local_vs_all=local_vs_all, local_vs_chosen=local_vs_chosen, explanation=explanation,
            best_forced_correct=forcing[best], measurement=measurement,
            candidates=[dict(index=i, center_distance_m=float(distance[i, col]),
                             predicted_radial_mps=float(radial[k]), abs_radial_residual_mps=float(residuals[k]),
                             radial_variance=float(variance[k]), nis=float(nis[k]),
                             capped_nis=float(clipped[k]), total_cost=float(cost[i, col]),
                             missed_frames=tracks[i].missed, known_identity=identities[i] is not None,
                             same_target=identities[i] == truth, position_choice=i == before,
                             radar_choice=i == after, radar_assigned_box=assigned_box_by_track.get(i),
                             forced_assignment=forcing.get(k)) for k, i in enumerate(ids)],
        ))

    def report(self, no_correct_track_in_gate):
        counts = dict(total=len(self.cases), scenes=len({r['scene'] for r in self.cases}),
                      separate_boxes_with_no_correct_track_in_gate=no_correct_track_in_gate)
        for key in ('radar_evidence', 'nis_evidence', 'clipped_nis_evidence', 'explanation', 'local_vs_all'):
            counts[key] = dict(Counter(row[key] for row in self.cases))
        counts['radar_favors_correct_breakdown'] = dict(Counter(
            row['explanation'] for row in self.cases if row['radar_evidence'] == 'favors_correct'))
        counts['forcing_correct_loses_matches'] = sum(
            r['best_forced_correct']['lost_matches'] > 0 for r in self.cases)
        measurements = [r['measurement'] for r in self.cases]
        for key in ('radar_minus_gt_mps', 'closest_correct_track_minus_gt_mps'):
            values = [abs(m[key]) for m in measurements if key in m]
            counts[key] = dict(available=len(values), over_2_mps=sum(v > 2. for v in values),
                               median_abs_mps=float(np.median(values)) if values else None)
        counts['point_location'] = dict(Counter(
            'inside' if m['point_in_estimated_gt_box'] else 'outside'
            for m in measurements if 'point_in_estimated_gt_box' in m))
        return dict(counts=counts, cases=self.cases)
