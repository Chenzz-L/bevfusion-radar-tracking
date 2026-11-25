"""Export the penalty-8 replay and score either branch with the nuScenes tracking devkit."""
import argparse
import json
from pathlib import Path

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory

from run_bevfusion_optional_matching import matcher
from run_bevfusion_radar_tracking import MAX_MISSED, MIN_TRACK_SCORE, MODE, TRACK_GATE_M
from run_bevfusion_tracking import eligible_boxes, evaluate, split_scenes, track_scene


def export(root, dataroot, baseline, output, classes):
    nusc = NuScenes('v1.0-trainval', dataroot=str(dataroot), verbose=False)
    scenes = split_scenes(nusc, 'val')
    raw = json.loads((root / 'predictions/pred_instances_3d/results_nusc.json').read_text())['results']
    boxes = {t: eligible_boxes(rows, classes, MIN_TRACK_SCORE) for t, rows in raw.items()}
    ref = json.loads(baseline.read_text())
    assert set(boxes) == set(ref['results']) == {f['token'] for seq in scenes.values() for f in seq}
    radar = {t: {} for t in boxes}
    for obs in json.loads((root / 'tracking_five_radars_v1/five_radar_updates.json').read_text()):
        t, j = obs['sample_token'], obs['detection_index']
        assert j not in radar[t] and np.isclose(np.dot(boxes[t][j]['velocity'], obs['direction_xy']),
                                                obs['detector_radial_mps'])
        radar[t][j] = obs
    total = 0
    geom = ('translation', 'size', 'rotation', 'tracking_name', 'tracking_score')
    for frames in scenes.values():
        results = track_scene(frames, boxes, classes, MODE, TRACK_GATE_M, MIN_TRACK_SCORE, MAX_MISSED,
                              radar=radar, match_fn=matcher(8.), publish_filtered_velocity=True)
        total += len({b['tracking_id'] for rows in results.values() for b in rows})
        for t, rows in results.items():
            old = ref['results'][t]
            assert len(rows) == len(old) and all(a[k] == b[k] for a, b in zip(rows, old) for k in geom)
            ref['results'][t] = rows
    expected = json.loads((root / 'optional_matching_v1.json').read_text())['full_replay']['8.0']['tracks_started']
    assert total == expected
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(ref, allow_nan=False))
    tmp.replace(output)
    print(f'Export verified: {len(boxes)} frames, {total} tracks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', choices=('baseline', 'penalty8', 'export'))
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    data = project / 'full_val'
    dataroot = project.parent / 'nuscenes_trainval_val'
    root = data / 'official_penalty8_pair'
    root.mkdir(exist_ok=True)
    baseline = data / 'radar_association_v1/radar_association_tracks.json'
    exported = root / 'penalty8_tracks.json'
    cfg = config_factory('tracking_nips_2019')
    if args.branch == 'export':
        export(data, dataroot, baseline, exported, cfg.class_range)
    else:
        results = evaluate(baseline if args.branch == 'baseline' else exported, root / args.branch,
                           dataroot, cfg, 'val')
        print(json.dumps(results), flush=True)
