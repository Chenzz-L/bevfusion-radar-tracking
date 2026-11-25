"""Audit front-radar associations in one nuScenes scene and render a BEV replay."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from nuscenes import NuScenes
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.data_classes import RadarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from PIL import Image
from pyquaternion import Quaternion

from render_virtual_camera import sensor_to_global
from run_bevfusion_tracking import PROJECT, split_scenes


TRACKS = PROJECT / 'mini_val/tracking_kalman_v1/kalman_position_velocity_tracks.json'
VEHICLES = {'car', 'truck', 'bus', 'trailer', 'motorcycle', 'bicycle'}
MIN_SCORE = 0.3
BOX_MARGIN_M = 0.5
RADIAL_GATE_MPS = 2.0


def load_radar(nusc, sample, max_age_ms, channel='RADAR_FRONT'):
    lidar = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    radar = nusc.get('sample_data', sample['data'][channel])
    while radar['timestamp'] > lidar['timestamp'] and radar['prev']:
        radar = nusc.get('sample_data', radar['prev'])
    delta_s = (radar['timestamp'] - lidar['timestamp']) / 1e6
    usable = -max_age_ms / 1000 <= delta_s <= 0
    reference = radar if usable else lidar
    pose = nusc.get('ego_pose', reference['ego_pose_token'])
    global_from_ego = transform_matrix(pose['translation'], Quaternion(pose['rotation']))
    if not usable:
        return dict(sample=sample, radar=None, lidar=lidar, delta_s=None, points=np.empty((0, 3)),
                    radial=np.empty(0), rays=np.empty((0, 3)), global_from_ego=global_from_ego,
                    radar_origin=None, rejected_offset_ms=delta_s * 1000)
    global_from_radar = sensor_to_global(nusc, radar)
    cloud = RadarPointCloud.from_file(nusc.get_sample_data_path(radar['token'])).points.T
    ranges = np.linalg.norm(cloud[:, :2], axis=1)
    valid = (ranges > 0.1) & np.isfinite(cloud[:, [0, 1, 2, 8, 9]]).all(axis=1)
    cloud = cloud[valid]
    local_ray = cloud[:, :2] / ranges[valid, None]
    # Project the ego-compensated velocity field onto the direction of this radar return.
    radial = np.einsum('ij,ij->i', cloud[:, 8:10], local_ray)
    global_ray = local_ray @ global_from_radar[:3, :2].T
    points = cloud[:, :3] @ global_from_radar[:3, :3].T + global_from_radar[:3, 3]
    return dict(sample=sample, radar=radar, lidar=lidar, delta_s=delta_s, points=points,
                radial=radial, rays=global_ray, global_from_ego=global_from_ego,
                radar_origin=global_from_radar[:3, 3])


def align_boxes(frame, predictions):
    boxes = []
    for box in predictions:
        if box['tracking_name'] not in VEHICLES or box['tracking_score'] < MIN_SCORE:
            continue
        velocity = np.asarray(box['velocity'])
        center = np.asarray(box['translation']).copy()
        center[:2] += (frame['delta_s'] or 0.0) * velocity
        yaw = Quaternion(box['rotation']).yaw_pitch_roll[0]
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        width, length, _ = box['size']
        boxes.append(dict(box, center_at_radar=center, rotation_xy=rotation,
                          half_size=np.array([length, width]) / 2))
    return boxes


def associate(frame, boxes):
    points, radial, rays = (frame[key] for key in ('points', 'radial', 'rays'))
    inside = np.zeros((len(points), len(boxes)), dtype=bool)
    for index, box in enumerate(boxes):
        local_xy = (points[:, :2] - box['center_at_radar'][:2]) @ box['rotation_xy']
        inside[:, index] = (np.abs(local_xy) <= box['half_size'] + BOX_MARGIN_M).all(axis=1)
    counts = inside.sum(axis=1)
    observations = []
    for i, j in zip(*np.nonzero(inside & (counts[:, None] == 1))):
        box = boxes[j]
        predicted_radial = float(rays[i, :2] @ box['velocity'])
        residual = float(radial[i] - predicted_radial)
        observations.append(dict(point_index=int(i), tracking_id=box['tracking_id'],
                                 radar_radial_mps=float(radial[i]), detector_radial_mps=predicted_radial,
                                 residual_mps=residual, passed_speed_gate=abs(residual) <= RADIAL_GATE_MPS))
    return observations, int((counts > 1).sum())


def moving_runs(frames):
    visible = defaultdict(list)
    for i, frame in enumerate(frames):
        accepted = {o['tracking_id'] for o in frame['observations'] if o['passed_speed_gate']}
        for box in frame['boxes']:
            tid = box['tracking_id']
            if tid in accepted and box['tracking_name'] == 'car' and np.linalg.norm(box['velocity']) >= 1:
                visible[tid].append(i)
    best = (None, [])
    for tid, indices in visible.items():
        current = []
        for i in indices:
            if current and i != current[-1] + 1:
                current = []
            current.append(i)
            if len(current) > len(best[1]):
                best = (tid, current.copy())
    return best


def audit_example(nusc, frames, track_id, indices):
    examples = []
    for i in indices:
        frame = frames[i]
        box = next(b for b in frame['boxes'] if b['tracking_id'] == track_id)
        observations = [o for o in frame['observations'] if o['tracking_id'] == track_id]
        annotations = (nusc.get('sample_annotation', token) for token in frame['sample']['anns'])
        cars = [a for a in annotations if category_to_detection_name(a['category_name']) == 'car']
        center = np.asarray(box['translation'][:2])
        nearest = min(cars, key=lambda a: np.linalg.norm(center - a['translation'][:2]), default=None)
        gt_distance = float(np.linalg.norm(center - nearest['translation'][:2])) if nearest else None
        gt_match = nearest if gt_distance is not None and gt_distance < 2 else None
        gt_velocity = nusc.box_velocity(gt_match['token']) if gt_match else np.full(3, np.nan)
        example = dict(frame=i + 1, time_offset_ms=frame['delta_s'] * 1000,
                       gt_instance=gt_match['instance_token'] if gt_match else None,
                       gt_center_distance_m=gt_distance, observations=[])
        for obs in observations:
            ray = frame['rays'][obs['point_index'], :2]
            gt_radial = float(ray @ gt_velocity[:2]) if np.isfinite(gt_velocity[:2]).all() else None
            example['observations'].append(dict(obs, gt_radial_mps=gt_radial))
        examples.append(example)
    return examples


def render(frame, scene, index, total, highlighted):
    def to_plot(xyz, is_vector=False):
        pose = frame['global_from_ego']
        xyz = np.atleast_2d(xyz)
        local = (xyz if is_vector else xyz - pose[:3, 3]) @ pose[:3, :3]
        return np.column_stack((-local[:, 1], local[:, 0]))

    fig, ax = plt.subplots(figsize=(6.5, 8.0), dpi=105)
    ax.set(xlim=(-22, 22), ylim=(-1, 59), aspect='equal', xlabel='Right of ego (m)',
           ylabel='Forward from ego (m)')
    ax.grid(lw=0.5, alpha=0.35)
    timing = (f'Radar {frame["delta_s"] * 1000:+.0f} ms relative to LiDAR'
              if frame['radar'] else 'No earlier radar sweep within the age limit')
    ax.set_title(f'{scene}  |  frame {index + 1:02d}/{total}  |  RADAR_FRONT\n{timing}', loc='left')
    xy = to_plot(frame['points'])
    ax.scatter(*xy.T, s=9, c='#9ca3af', zorder=2)
    if frame['radar_origin'] is not None:
        radar_xy = to_plot(frame['radar_origin'])[0]
        ax.scatter(*radar_xy, marker='^', c='#1e3a8a', s=45, zorder=5)
    accepted = {o['tracking_id'] for o in frame['observations'] if o['passed_speed_gate']}
    for box in frame['boxes']:
        center = box['center_at_radar']
        c = to_plot(center)[0]
        if abs(c[0]) > 24 or not -3 < c[1] < 61:
            continue
        half = box['half_size']
        corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * half
        global_xy = center[:2] + corners @ box['rotation_xy'].T
        polygon = to_plot(np.column_stack((global_xy, np.full(4, center[2]))))
        tid = box['tracking_id']
        color = '#d97706' if tid == highlighted else '#047857' if tid in accepted else '#64748b'
        ax.add_patch(Polygon(polygon, fill=False, ec=color, lw=2 if tid == highlighted else 1))
        if tid == highlighted or tid in accepted:
            ax.annotate(tid.rsplit('-', 1)[-1], c, xytext=(7, 2), textcoords='offset points',
                        fontsize=8, color=color, clip_on=True)
        if tid == highlighted:
            vx = to_plot([*box['velocity'], 0], is_vector=True)[0]
            ax.quiver(*c, *vx, color='#2563eb', angles='xy', scale_units='xy', scale=1, zorder=6)
    for obs in frame['observations']:
        i = obs['point_index']
        passed = obs['passed_speed_gate']
        color = '#0f766e' if passed else '#dc2626'
        ax.scatter(*xy[i], s=18, c=color, zorder=4)
    highlighted_returns = [o for o in frame['observations']
                           if o['tracking_id'] == highlighted and o['passed_speed_gate']]
    if highlighted_returns:
        median = np.median([o['radar_radial_mps'] for o in highlighted_returns])
        representative = min(highlighted_returns, key=lambda o: abs(o['radar_radial_mps'] - median))
        i = representative['point_index']
        ray_velocity = frame['rays'][i] * representative['radar_radial_mps']
        vec = to_plot(ray_velocity, is_vector=True)[0]
        ax.quiver(*xy[i], *vec, color='#be185d', angles='xy', scale_units='xy', scale=1, zorder=7)
    legend = [Line2D([0], [0], color=color, marker=marker, lw=lw, label=text)
              for color, marker, lw, text in [('#9ca3af', '.', 0, 'Radar return'),
                                               ('#0f766e', 'o', 0, 'Passed position and speed gates'),
                                               ('#dc2626', 'o', 0, 'Outside speed gate'),
                                               ('#d97706', None, 2, 'Highlighted track'),
                                               ('#2563eb', None, 2, 'Detector velocity'),
                                               ('#be185d', None, 2, 'Radar radial velocity')]]
    ax.legend(handles=legend, loc='upper right', fontsize=7, framealpha=0.95)
    fig.tight_layout()
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB')
    plt.close(fig)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, default=PROJECT.parent)
    parser.add_argument('--tracks', type=Path, default=TRACKS)
    parser.add_argument('--scene', default='scene-0103')
    parser.add_argument('--max-age-ms', type=float, default=150)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    nusc = NuScenes('v1.0-mini', dataroot=str(args.dataroot), verbose=False)
    samples = split_scenes(nusc)[args.scene]
    tracks = json.loads(args.tracks.read_text())['results']
    args.output.mkdir(parents=True, exist_ok=False)
    frames = []
    for sample in samples:
        frame = load_radar(nusc, sample, args.max_age_ms)
        frame['boxes'] = align_boxes(frame, tracks[sample['token']])
        frame['observations'], frame['ambiguous'] = associate(frame, frame['boxes'])
        frames.append(frame)
    tid, indices = moving_runs(frames)
    example = audit_example(nusc, frames, tid, indices)
    summary_frames = [dict(frame=i + 1, token=f['sample']['token'],
                           radar_file=f['radar']['filename'] if f['radar'] else None,
                           radar_age_ms=-f['delta_s'] * 1000 if f['radar'] else None,
                           rejected_offset_ms=f.get('rejected_offset_ms'), points=len(f['points']),
                           ambiguous_returns=f['ambiguous'], observations=f['observations'])
                      for i, f in enumerate(frames)]
    summary = dict(scene=args.scene, frames=len(frames), min_score=MIN_SCORE, box_margin_m=BOX_MARGIN_M,
                   radial_gate_mps=RADIAL_GATE_MPS, max_radar_age_ms=args.max_age_ms,
                   frames_with_radar=sum(f['radar'] is not None for f in frames),
                   radar_returns=sum(len(f['points']) for f in frames),
                   unique_matches=sum(len(f['observations']) for f in frames),
                   passed_speed_gate=sum(o['passed_speed_gate'] for f in frames for o in f['observations']),
                   frames_without_unique_association=sum(not f['observations'] for f in frames),
                   example_track_id=tid, example=example, per_frame=summary_frames)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    images = [render(f, args.scene, i, len(frames), tid) for i, f in enumerate(frames)]
    preview_index = indices[len(indices) // 2] if indices else 0
    images[preview_index].save(args.output / 'front_radar_preview.png')
    images[0].save(args.output / 'front_radar_replay.gif', save_all=True,
                   append_images=images[1:], duration=500, loop=0)
    print(f'{args.scene}: {len(frames)} frames, example {tid}, {len(example)} consecutive frames, '
          f'preview frame {preview_index + 1}', flush=True)


if __name__ == '__main__':
    main()
