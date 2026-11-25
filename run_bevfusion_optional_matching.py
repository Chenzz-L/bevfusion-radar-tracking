"""Compare fixed unmatched costs on nuScenes val, using identical cached radar and boxes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from scipy.optimize import linear_sum_assignment

from run_bevfusion_radar_tracking import MAX_MISSED, MIN_TRACK_SCORE, MODE, TRACK_GATE_M, match_annotations
from run_bevfusion_radar_association import radar_cost
from run_bevfusion_tracking import eligible_boxes, position_cost, solve_assignment, split_scenes, track_scene


def optional_assignment(cost, allowed, penalty):
    # Each detection can take its own dummy track. Unused real tracks cost zero.
    n, m = cost.shape
    dummy = np.full((m, m), np.inf)
    np.fill_diagonal(dummy, penalty)
    extended = np.vstack((np.where(allowed, cost, np.inf), dummy))
    rows, cols = linear_sum_assignment(extended)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if i < n]


def costs(tracks, predicted, boxes, observations):
    distance, allowed = position_cost(tracks, predicted, boxes, TRACK_GATE_M)
    return radar_cost(tracks, distance, allowed, observations, 0.5, 4.0), allowed


def matcher(penalty):
    def match(tracks, predicted, boxes, gate, observations):
        if not tracks or not boxes:
            return []
        cost, allowed = costs(tracks, predicted, boxes, observations)
        return optional_assignment(cost, allowed, penalty)
    return match


def continuity(frames, labels, boxes, results):
    counts = Counter()
    seen = set()
    previous = {}
    for frame in frames:
        token = frame['token']
        rows = results[token]
        assert len(rows) == len(boxes[token])
        ids = {row['tracking_id'] for row in rows}
        counts['tracks_started'] += len(ids - seen)
        current = {labels[id(box)]: row['tracking_id'] for box, row in zip(boxes[token], rows)
                   if id(box) in labels}
        for obj in current.keys() & previous.keys():
            counts['pairs'] += 1
            if current[obj] != previous[obj]:
                counts['id_changes'] += 1
                counts['changed_to_new_id'] += current[obj] not in seen
        seen.update(ids)
        previous = current
    return counts


def run(root, out):
    data = root / 'full_val'
    penalties = (4., 8., 16.)
    saved = json.loads((data / 'radar_association_v1/radar_association_tracks.json').read_text())['results']
    misses = json.loads((data / 'radar_association_miss_audit_v1/misses.json').read_text())['cases']
    target_keys = {(c['sample_token'], c['detection_index']) for c in misses}
    nusc = NuScenes('v1.0-trainval', dataroot=str(root.parent / 'nuscenes_trainval_val'), verbose=False)
    scenes = split_scenes(nusc, 'val')
    classes = config_factory('tracking_nips_2019').class_range
    raw = json.loads((data / 'predictions/pred_instances_3d/results_nusc.json').read_text())['results']
    boxes = {t: eligible_boxes(rows, classes, MIN_TRACK_SCORE) for t, rows in raw.items()}
    radar = {t: {} for t in boxes}
    for obs in json.loads((data / 'tracking_five_radars_v1/five_radar_updates.json').read_text()):
        t, j = obs['sample_token'], obs['detection_index']
        if j in radar[t] or not np.isclose(np.dot(boxes[t][j]['velocity'], obs['direction_xy']), obs['detector_radial_mps']):
            raise ValueError('Radar cache mismatch')
        radar[t][j] = obs
    assert set(boxes) == set(saved) == {f['token'] for seq in scenes.values() for f in seq}
    same = {p: Counter() for p in penalties}
    sequence = {p: Counter() for p in ('baseline', *penalties)}
    original_cases = []
    for k, frames in enumerate(scenes.values(), 1):
        labels = {}
        for frame in frames:
            t = frame['token']
            projected = [dict(b, tracking_score=b['detection_score'], tracking_name=b['detection_name']) for b in boxes[t]]
            labels.update({id(boxes[t][j]): a['instance_token'] for j, a in match_annotations(nusc, frame, projected).items()})

        def audit(t, tracks, pred, detections, matches, obs):
            if not tracks or not detections or not obs:
                return
            cost, allowed = costs(tracks, pred, detections, obs)
            old = {j: i for i, j in solve_assignment(cost, allowed)}
            identities = [labels.get(id(track.last_box)) for track in tracks]
            ambiguous = []
            for j in obs:
                truth = labels.get(id(detections[j]))
                candidates = np.flatnonzero(allowed[:, j])
                if truth and len(candidates) >= 2 and any(identities[i] == truth for i in candidates):
                    ambiguous.append((j, truth))
            if not ambiguous:
                return
            for p in penalties:
                new = {j: i for i, j in optional_assignment(cost, allowed, p)}
                for j, truth in ambiguous:
                    def status(links):
                        if j not in links:
                            return 'unmatched'
                        who = identities[links[j]]
                        return ('correct' if who == truth else 'wrong') if who else 'unknown'
                    a, b = status(old), status(new)
                    same[p][f'{a}_to_{b}'] += 1
                    if (t, j) in target_keys:
                        assert a == 'wrong'
                        original_cases.append(dict(sample_token=t, detection_index=j, penalty=p, outcome=b))

        common = (frames, boxes, classes, MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED)
        # Freeze the same position-only assignment history used to identify the 25 misses.
        track_scene(*common, radar=radar, on_match=audit)
        sequence['baseline'].update(continuity(frames, labels, boxes, saved))
        for p in penalties:
            results = track_scene(*common, radar=radar, match_fn=matcher(p))
            sequence[p].update(continuity(frames, labels, boxes, results))
        if k % 25 == 0:
            print(f'Replayed {k}/{len(scenes)} scenes', flush=True)
    for p in penalties:
        cases = [r for r in original_cases if r['penalty'] == p]
        assert {(r['sample_token'], r['detection_index']) for r in cases} == target_keys and len(cases) == 25
        assert sum(same[p].values()) == 5775 and sequence[p]['pairs'] == sequence['baseline']['pairs']
    assert sequence['baseline']['id_changes'] == 2650
    summary = dict(scenes=len(scenes), frames=len(boxes), same_frame=same, full_replay=sequence, original_cases=original_cases)
    with out.open('x') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(dict(same=same, sequence=sequence), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, args.output)
