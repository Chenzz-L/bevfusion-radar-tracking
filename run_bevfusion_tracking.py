"""Track the saved BEVFusion boxes on nuScenes mini_val."""

import argparse
import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
from nuscenes import NuScenes
from nuscenes.eval.common.config import config_factory
from nuscenes.utils.splits import mini_val, val
from scipy.optimize import linear_sum_assignment


PROJECT = Path(__file__).resolve().parent
DETECTIONS = PROJECT / 'mini_val/camera_selection_v1/all6/pred_instances_3d/results_nusc.json'
FORBIDDEN_COST = 1e6
MODES = ('center', 'velocity', 'kalman_position', 'kalman_position_velocity')
POSITION_STD_M = 1.0
VELOCITY_STD_MPS = 2.0
ACCELERATION_STD_MPS2 = 2.0
VALIDATION_SPLITS = {'mini_val': ('v1.0-mini', mini_val), 'val': ('v1.0-trainval', val)}


@dataclass
class Track:
    last_box: dict
    last_timestamp: int
    use_velocity: bool = False
    missed: int = 0

    def predict(self, timestamp):
        center = np.asarray(self.last_box['translation'][:2])
        if self.use_velocity:
            dt = (timestamp - self.last_timestamp) / 1e6
            center = center + dt * np.asarray(self.last_box['velocity'])
        return center

    def update(self, box, timestamp):
        self.last_box = box
        self.last_timestamp = timestamp
        self.missed = 0


class KalmanTrack(Track):
    """Filter the global ground-plane state [x, y, vx, vy] of one track."""

    def __init__(self, box, timestamp, observe_velocity):
        super().__init__(box, timestamp)
        self.state = np.array(box['translation'][:2] + box['velocity'], dtype=float)
        std = np.array([POSITION_STD_M, POSITION_STD_M, VELOCITY_STD_MPS, VELOCITY_STD_MPS])
        self.covariance = np.diag(std ** 2)
        self.observation_dims = 4 if observe_velocity else 2
        self.measurement_covariance = np.diag(std[:self.observation_dims] ** 2)

    def predict(self, timestamp):
        dt = (timestamp - self.last_timestamp) / 1e6
        transition = np.eye(4)
        transition[:2, 2:] = dt * np.eye(2)
        # Allow one unknown acceleration per axis during this frame interval.
        acceleration = np.vstack((0.5 * dt ** 2 * np.eye(2), dt * np.eye(2)))
        process_covariance = ACCELERATION_STD_MPS2 ** 2 * (acceleration @ acceleration.T)
        self.state = transition @ self.state
        self.covariance = transition @ self.covariance @ transition.T + process_covariance
        # The state is now at this frame's time, including when the track is unmatched.
        self.last_timestamp = timestamp
        return self.state[:2]

    def update(self, box, timestamp):
        dims = self.observation_dims
        observed = np.array(box['translation'][:2] + box['velocity'])[:dims]
        residual = observed - self.state[:dims]
        residual_covariance = self.covariance[:dims, :dims] + self.measurement_covariance
        gain = np.linalg.solve(residual_covariance, self.covariance[:, :dims].T).T
        self.state += gain @ residual
        # Joseph covariance update keeps measurement noise in the uncertainty estimate.
        correction = np.eye(4)
        correction[:, :dims] -= gain
        self.covariance = (correction @ self.covariance @ correction.T +
                           gain @ self.measurement_covariance @ gain.T)
        super().update(box, timestamp)

    def update_radial(self, direction_xy, measured_speed, variance):
        """Fuse one signed speed measurement along the radar line of sight."""
        observation = np.r_[0.0, 0.0, direction_xy]
        predicted_speed = float(observation @ self.state)
        projected_covariance = self.covariance @ observation
        gain = projected_covariance / (observation @ projected_covariance + variance)
        self.state += gain * (measured_speed - predicted_speed)
        correction = np.eye(4) - np.outer(gain, observation)
        self.covariance = (correction @ self.covariance @ correction.T +
                           variance * np.outer(gain, gain))
        return predicted_speed, float(observation @ self.state)


def position_cost(tracks, predicted, boxes, gate):
    centers = np.array([box['translation'][:2] for box in boxes])
    distance = np.linalg.norm(predicted[:, None, :] - centers[None, :, :], axis=2)
    track_classes = np.array([track.last_box['detection_name'] for track in tracks])
    box_classes = np.array([box['detection_name'] for box in boxes])
    allowed = (distance <= gate) & (track_classes[:, None] == box_classes[None, :])
    return distance, allowed


def solve_assignment(cost, allowed):
    rows, cols = linear_sum_assignment(np.where(allowed, cost, FORBIDDEN_COST))
    return [(i, j) for i, j in zip(rows, cols) if allowed[i, j]]


def match_tracks(tracks, predicted, boxes, gate):
    if not tracks or not boxes:
        return []
    return solve_assignment(*position_cost(tracks, predicted, boxes, gate))


def eligible_boxes(boxes, classes, min_score):
    return [box for box in boxes
            if box['detection_name'] in classes and box['detection_score'] >= min_score]


def track_scene(frames, detections, classes, mode, gate, min_score, max_missed, *,
                radar=None, radar_updates=None, publish_filtered_velocity=False,
                match_fn=None, on_match=None, on_state=None):
    if not mode.startswith('kalman_') and (radar is not None or publish_filtered_velocity):
        raise ValueError('Radar updates and filtered velocities require a Kalman mode')
    active = {}
    results = {}
    next_id = 0
    for frame in frames:
        token = frame['token']
        time = frame['timestamp']
        boxes = eligible_boxes(detections[token], classes, min_score)
        observations = radar[token] if radar is not None else {}
        track_ids = list(active)
        tracks = list(active.values())
        predicted = np.array([track.predict(time) for track in tracks])
        matches = (match_tracks(tracks, predicted, boxes, gate) if match_fn is None else
                   match_fn(tracks, predicted, boxes, gate, observations))
        if on_match is not None:
            on_match(token, tracks, predicted, boxes, matches, observations)
        assigned = {j: track_ids[i] for i, j in matches}

        # An unmatched track can be associated again after a short gap.
        for track in active.values():
            track.missed += 1
        output = []
        detection_indices = {}
        for j, box in enumerate(boxes):
            tid = assigned.get(j)
            if tid is None:
                tid = f"{frame['scene_token'][:8]}-{next_id}"
                next_id += 1
                if mode.startswith('kalman_'):
                    active[tid] = KalmanTrack(box, time, mode == 'kalman_position_velocity')
                else:
                    active[tid] = Track(box, time, use_velocity=(mode == 'velocity'))
            else:
                active[tid].update(box, time)
            track = active[tid]
            detection_indices[tid] = j
            if j in observations:
                measurement = observations[j]
                before, after = track.update_radial(measurement['direction_xy'],
                                                    measurement['radar_radial_mps'],
                                                    measurement['variance'])
                if radar_updates is not None:
                    radar_updates.append(dict(measurement, sample_token=token, detection_index=j,
                                              tracking_id=tid, before_mps=before, after_mps=after))
            published = {key: box[key] for key in ('translation', 'size', 'rotation', 'velocity')}
            if publish_filtered_velocity:
                published['velocity'] = track.state[2:].tolist()
            output.append(dict(published, sample_token=token, tracking_id=tid,
                               tracking_name=box['detection_name'], tracking_score=box['detection_score']))
        active = {tid: track for tid, track in active.items() if track.missed <= max_missed}
        if on_state is not None:
            for tid, track in active.items():
                j = detection_indices.get(tid)
                on_state(token, time, tid, track, j, observations.get(j))
        results[token] = output
    return results


def split_scenes(nusc, split='mini_val'):
    version, names = VALIDATION_SPLITS[split]
    if nusc.version != version:
        raise ValueError(f'{split} requires the {version} metadata')
    names = set(names)
    result = {}
    for scene in nusc.scene:
        if scene['name'] not in names:
            continue
        frames = []
        token = scene['first_sample_token']
        while token:
            sample = nusc.get('sample', token)
            if frames and sample['timestamp'] <= frames[-1]['timestamp']:
                raise ValueError('Expected increasing timestamps within each scene')
            frames.append(sample)
            token = sample['next']
        if len(frames) != scene['nbr_samples']:
            raise ValueError(f"Incomplete scene {scene['name']}")
        result[scene['name']] = frames
    if set(result) != names:
        raise ValueError(f'Missing scenes in the official {split} split: {sorted(names - result.keys())}')
    return result


def first_pair_example(frames, results):
    first, second = frames[:2]
    before = {box['tracking_id']: box for box in results[first['token']]}
    paired = [(before[box['tracking_id']], box) for box in results[second['token']]
              if box['tracking_name'] == 'car' and box['tracking_id'] in before]
    if not paired:
        return None
    old, new = max(paired, key=lambda pair: min(box['tracking_score'] for box in pair))
    dt = (second['timestamp'] - first['timestamp']) / 1e6
    start = np.asarray(old['translation'][:2])
    velocity = np.asarray(old['velocity'])
    end = np.asarray(new['translation'][:2])
    return dict(track_id=old['tracking_id'], dt_s=dt, first_xy_m=start.tolist(),
                first_velocity_mps=velocity.tolist(), second_xy_m=end.tolist(),
                center_distance_m=float(np.linalg.norm(end - start)),
                prediction_distance_m=float(np.linalg.norm(end - (start + dt * velocity))))


@contextmanager
def merge_nonempty_tracking_events():
    """Preserve the frame/event MultiIndex when a scene has no events for a class."""
    from nuscenes.eval.tracking.mot import MOTAccumulatorCustom

    original = MOTAccumulatorCustom.merge_event_dataframes

    def merge(frames):
        events = (frame.events if isinstance(frame, MOTAccumulatorCustom) else frame for frame in frames)
        return original(frame for frame in events if not frame.empty)

    with patch.object(MOTAccumulatorCustom, 'merge_event_dataframes', staticmethod(merge)):
        yield


def evaluate(path, output, dataroot, config, split='mini_val'):
    from nuscenes.eval.tracking.evaluate import TrackingEval

    version, _ = VALIDATION_SPLITS[split]
    evaluator = TrackingEval(config=config, result_path=str(path), eval_set=split,
                             output_dir=str(output), nusc_version=version,
                             nusc_dataroot=str(dataroot), verbose=False)
    with merge_nonempty_tracking_events():
        evaluator.main(render_curves=False)
    data = json.loads((output / 'metrics_summary.json').read_text())
    return {key: data[key] for key in ('amota', 'amotp', 'ids', 'frag')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, default=PROJECT.parent)
    parser.add_argument('--detections', type=Path, default=DETECTIONS)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--gate', type=float, default=4.0, help='Maximum BEV center distance in meters')
    parser.add_argument('--min-score', type=float, default=0.1)
    parser.add_argument('--max-missed', type=int, default=1)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--skip-eval', action='store_true')
    args = parser.parse_args()
    if args.gate <= 0 or not 0 <= args.min_score <= 1 or args.max_missed < 0:
        parser.error('Use a positive gate, a score in [0, 1], and a nonnegative missed-frame limit')

    cfg = config_factory('tracking_nips_2019')
    nusc = NuScenes('v1.0-mini', dataroot=str(args.dataroot), verbose=False)
    scenes = split_scenes(nusc)
    detections = json.loads(args.detections.read_text())
    frames = {frame['token'] for sequence in scenes.values() for frame in sequence}
    if set(scenes) != set(mini_val) or set(detections['results']) != frames:
        raise ValueError('Prediction tokens do not match the official mini_val split')

    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(scenes={name: len(sequence) for name, sequence in scenes.items()},
                  gate_m=args.gate, min_score=args.min_score, max_missed_frames=args.max_missed)
    if any(mode.startswith('kalman_') for mode in args.modes):
        report['kalman_noise'] = dict(position_std_m=POSITION_STD_M, velocity_std_mps=VELOCITY_STD_MPS,
                                      acceleration_std_mps2=ACCELERATION_STD_MPS2)
    files = {}
    for mode in dict.fromkeys(args.modes):
        results = {}
        for sequence in scenes.values():
            results.update(track_scene(sequence, detections['results'], cfg.class_range,
                                       mode, args.gate, args.min_score, args.max_missed))
        for token, boxes in results.items():
            if len({box['tracking_id'] for box in boxes}) != len(boxes):
                raise ValueError(f'Duplicate tracking ID in frame {token}')
        path = args.output / f'{mode}_tracks.json'
        path.write_text(json.dumps(dict(meta=detections['meta'], results=results), allow_nan=False))
        files[mode] = path
        report[mode] = dict(tracks=len({box['tracking_id'] for boxes in results.values() for box in boxes}),
                            boxes=sum(map(len, results.values())),
                            first_pair=first_pair_example(scenes[sorted(scenes)[0]], results))
    (args.output / 'tracking_summary.json').write_text(json.dumps(report, indent=2))
    if not args.skip_eval:
        for mode, path in files.items():
            report[mode]['metrics'] = evaluate(path, args.output / mode, args.dataroot, cfg)
        (args.output / 'tracking_summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
