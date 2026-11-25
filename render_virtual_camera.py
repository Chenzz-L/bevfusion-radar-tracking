"""Render a virtual nuScenes camera from observed LiDAR points and image colors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion


def sensor_to_global(nusc, record):
    calibration = nusc.get('calibrated_sensor', record['calibrated_sensor_token'])
    pose = nusc.get('ego_pose', record['ego_pose_token'])
    return (transform_matrix(pose['translation'], Quaternion(pose['rotation']))
            @ transform_matrix(calibration['translation'],
                               Quaternion(calibration['rotation'])))


def project(points, camera_to_lidar, intrinsic, shape):
    height, width = shape
    lidar_to_camera = np.linalg.inv(camera_to_lidar)
    camera = points @ lidar_to_camera[:3, :3].T + lidar_to_camera[:3, 3]
    idx = np.flatnonzero(camera[:, 2] > 0.1)
    pixels = camera[idx] @ intrinsic.T
    uv = pixels[:, :2] / pixels[:, 2:3]
    inside = ((uv[:, 0] >= 0) & (uv[:, 0] <= width - 1)
              & (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1))
    idx = idx[inside]
    return idx, uv[inside], camera[idx, 2]


def get_point_colors(points, cameras):
    best_score = np.full(len(points), -np.inf)
    colors = np.zeros((len(points), 3), dtype=np.uint8)
    counts = []
    for image, pose, intrinsic in cameras:
        height, width = image.shape[:2]
        idx, uv, z = project(points, pose, intrinsic, (height, width))
        pixel = np.rint(uv).astype(int)
        x, y = pixel.T
        z_buffer = np.full((height, width), np.inf, dtype=np.float32)
        np.minimum.at(z_buffer, (y, x), z)
        near = cv2.erode(z_buffer, np.ones((3, 3), dtype=np.uint8))[y, x]
        visible = z <= near + 0.20 + 0.01 * z
        # Prefer the camera in which this point is closer to the optical axis.
        ray = (uv - intrinsic[:2, 2]) / np.diag(intrinsic)[:2]
        score = -np.sum(ray ** 2, axis=1)
        replace = visible & (score > best_score[idx])
        colors[idx[replace]] = image[y[replace], x[replace]]
        best_score[idx[replace]] = score[replace]
        counts.append(int(visible.sum()))
    return colors, np.isfinite(best_score), counts


def splat(uv, depth, colors, shape, radius):
    """Screen-space Gaussian footprint with a nearest-depth visibility test."""
    height, width = shape
    offset = np.arange(-radius, radius + 1)
    dx, dy = np.meshgrid(offset, offset)
    centers = np.rint(uv).astype(int)
    x = centers[:, :1] + dx.ravel()
    y = centers[:, 1:2] + dy.ravel()
    point_ids, footprint_ids = np.nonzero(
        (x >= 0) & (x < width) & (y >= 0) & (y < height))
    x = x[point_ids, footprint_ids]
    y = y[point_ids, footprint_ids]
    pixels = y * width + x
    z = depth[point_ids]
    nearest = np.full(height * width, np.inf)
    np.minimum.at(nearest, pixels, z)
    keep = z <= nearest[pixels] + 0.15 + 0.005 * z
    pixels = pixels[keep]
    point_ids = point_ids[keep]
    d2 = ((x[keep] - uv[point_ids, 0]) ** 2
          + (y[keep] - uv[point_ids, 1]) ** 2)
    weights = np.exp(-0.5 * d2 / max(radius / 2, 0.5) ** 2)
    total = np.bincount(pixels, weights=weights, minlength=height * width)
    valid = total > 0
    image = np.zeros((height * width, 3), dtype=np.uint8)
    for c in range(3):
        sums = np.bincount(pixels, weights=weights * colors[point_ids, c],
                           minlength=height * width)
        image[valid, c] = np.rint(sums[valid] / total[valid]).astype(np.uint8)
    return image.reshape(height, width, 3), valid.reshape(height, width)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataroot', type=Path, default='/path/to/workspace')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-index', type=int, default=0)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--width', type=int, default=704)
    parser.add_argument('--radius', type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1 or args.width <= 0 or args.radius < 0:
        parser.error('alpha must be in [0, 1], width positive and radius nonnegative')

    nusc = NuScenes('v1.0-mini', dataroot=str(args.dataroot), verbose=False)
    if not 0 <= args.sample_index < len(nusc.sample):
        parser.error('sample index out of range')
    sample = nusc.sample[args.sample_index]
    lidar_token = sample['data']['LIDAR_TOP']
    lidar = nusc.get('sample_data', lidar_token)
    global_to_lidar = np.linalg.inv(sensor_to_global(nusc, lidar))
    points = LidarPointCloud.from_file(nusc.get_sample_data_path(lidar_token)).points[:3].T

    cameras = []
    names = ('CAM_FRONT', 'CAM_FRONT_LEFT')
    for name in names:
        token = sample['data'][name]
        record = nusc.get('sample_data', token)
        cal = nusc.get('calibrated_sensor', record['calibrated_sensor_token'])
        image = cv2.imread(nusc.get_sample_data_path(token))
        if image is None:
            raise FileNotFoundError(nusc.get_sample_data_path(token))
        pose = global_to_lidar @ sensor_to_global(nusc, record)
        cameras.append((image, pose, np.asarray(cal['camera_intrinsic'])))
    if cameras[0][0].shape != cameras[1][0].shape:
        raise ValueError('Source images must share a resolution for intrinsics interpolation')

    start = perf_counter()
    first, second = (camera[1] for camera in cameras)
    alpha = args.alpha
    pose = Quaternion.slerp(Quaternion(matrix=first), Quaternion(matrix=second),
                            amount=alpha).transformation_matrix
    pose[:3, 3] = (1 - alpha) * first[:3, 3] + alpha * second[:3, 3]
    intrinsic = (1 - alpha) * cameras[0][2] + alpha * cameras[1][2]
    source_h, source_w = cameras[0][0].shape[:2]
    height = round(args.width * source_h / source_w)
    intrinsic = np.diag([args.width / source_w, height / source_h, 1]) @ intrinsic
    shape = (height, args.width)

    colors, colored, source_counts = get_point_colors(points, cameras)
    idx, uv, z = project(points[colored], pose, intrinsic, shape)
    image, mask = splat(uv, z, colors[colored][idx], shape, args.radius)
    render_ms = (perf_counter() - start) * 1000

    args.output.mkdir(parents=True, exist_ok=True)
    panels = [cv2.resize(camera[0], (args.width, height), interpolation=cv2.INTER_AREA)
              for camera in cameras]
    panels.insert(1, image.copy())
    for panel, title in zip(panels, [names[0], f'Virtual view | alpha={alpha:.2f}', names[1]]):
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 29), (26, 26, 26), -1)
        cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.60, (245, 245, 245), 1, cv2.LINE_AA)
    artifacts = {
        'virtual_rgb.png': image,
        'valid_mask.png': mask.astype(np.uint8) * 255,
        'comparison.png': np.hstack(panels),
    }
    for name, pixels in artifacts.items():
        if not cv2.imwrite(str(args.output / name), pixels):
            raise OSError(f'Unable to write {args.output / name}')
    metadata = dict(
        sample_token=sample['token'], sources=names, alpha=alpha,
        resolution_hw=shape, virtual_cam2lidar=pose.tolist(),
        virtual_intrinsics=intrinsic.tolist(), lidar_points=len(points),
        source_visible_points=source_counts, colored_points=int(colored.sum()),
        projected_points=len(idx), valid_pixel_fraction=float(mask.mean()),
        cpu_geometry_and_render_ms=render_ms)
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
