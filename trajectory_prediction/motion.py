"""Causal single-trajectory baselines. Inputs and outputs use global XY meters."""
import math

import numpy as np


OFFSETS = np.arange(1, 7, dtype=float) * 0.5
HISTORY_SECONDS = 2.0
MIN_HISTORY_SPAN = 0.9
MAX_HISTORY_GAP = 0.75
MIN_TURN_SPEED = 1.0
MAX_YAW_RATE = 0.6  # rad/s; reject unreliable heading histories, do not clip them.


def yaw_from_quaternion(rotation):
    w, x, y, z = np.asarray(rotation, dtype=float)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def cv(position, velocity, offsets=OFFSETS):
    return np.asarray(position)[None, :] + np.asarray(offsets)[:, None] * np.asarray(velocity)


def ctrv(position, velocity, yaw_rate, offsets=OFFSETS):
    """Integrate a velocity vector rotating at constant yaw rate; stable at zero rate.

    Initial motion direction comes from velocity, not box yaw (supports reversing).
    The rate is estimated separately from unwrapped box yaw observations.
    """
    time = np.asarray(offsets, dtype=float)
    angle = yaw_rate * time
    a = time * np.sinc(angle / np.pi)
    b = time * 0.5 * angle * np.sinc(angle / (2 * np.pi)) ** 2
    vx, vy = velocity
    return np.asarray(position) + np.column_stack((a * vx - b * vy, b * vx + a * vy))


def estimate_yaw_rate(history, now_us):
    """Only actual observations in the same tracking ID; never repair IDs with GT."""
    if any(row['timestamp_us'] > now_us for row in history):
        raise ValueError('Future state passed to predictor')
    rows = [r for r in history if r['observed'] and
            0 <= now_us - r['timestamp_us'] <= HISTORY_SECONDS * 1e6]
    if len(rows) < 3:
        return 0., 'short_history'
    times = np.array([r['timestamp_us'] - now_us for r in rows]) / 1e6
    if np.any(np.diff(times) <= 0):
        raise ValueError('History timestamps must increase strictly')
    if times[-1] != 0 or np.max(np.diff(times)) > MAX_HISTORY_GAP:
        return 0., 'history_gap'
    if times[-1] - times[0] < MIN_HISTORY_SPAN:
        return 0., 'short_history'
    if np.linalg.norm(rows[-1]['state'][2:]) < MIN_TURN_SPEED:
        return 0., 'low_speed'
    yaw = np.unwrap([r['yaw_rad'] for r in rows])
    local_rates = np.diff(yaw) / np.diff(times)
    if np.max(np.abs(local_rates)) > MAX_YAW_RATE:
        return 0., 'unstable_heading'
    centered = times - times.mean()
    rate = float(centered @ (yaw - yaw.mean()) / (centered @ centered))
    return rate, None


def forecast(history, position_source='detection'):
    current = history[-1]
    if not current['observed']:
        raise ValueError('Forecast anchors must be observed detections')
    position = (current['detection_xy'] if position_source == 'detection'
                else current['state'][:2])
    velocity = current['state'][2:]
    values = np.r_[position, velocity]
    if not np.isfinite(values).all():
        raise ValueError('Non-finite forecast state')
    rate, fallback = estimate_yaw_rate(history, current['timestamp_us'])
    linear = cv(position, velocity)
    curved = linear.copy() if fallback else ctrv(position, velocity, rate)
    return {'cv': linear, 'ctrv': curved}, rate, fallback


def future_xy(nusc, annotation, anchor_us, offsets=OFFSETS, max_gap=0.75):
    """Evaluation labels only: interpolate one GT instance, without extrapolation."""
    times, positions = [0.], [annotation['translation'][:2]]
    ann = annotation
    if nusc.get('sample', ann['sample_token'])['timestamp'] != anchor_us:
        raise ValueError('Annotation and anchor time differ')
    while times[-1] < float(offsets[-1]):
        if not ann['next']:
            return None
        following = nusc.get('sample_annotation', ann['next'])
        if following['instance_token'] != annotation['instance_token']:
            raise ValueError('GT instance changed along annotation chain')
        sample = nusc.get('sample', following['sample_token'])
        time = (sample['timestamp'] - anchor_us) / 1e6
        if not 0 < time - times[-1] <= max_gap:
            return None
        times.append(time)
        positions.append(following['translation'][:2])
        ann = following
    positions = np.asarray(positions)
    return np.column_stack([np.interp(offsets, times, positions[:, dim]) for dim in (0, 1)])


def label_motion(origin, future):
    """Descriptive GT future-motion strata, never predictor inputs."""
    segments = np.diff(np.vstack((origin, future)), axis=0) / 0.5
    speeds = np.linalg.norm(segments, axis=1)
    moving = float(np.mean(speeds)) >= 1.
    if not moving:
        return False, 'stationary'
    valid = segments[speeds >= 1.]
    angle = 0.
    if len(valid) >= 2:
        headings = np.unwrap(np.arctan2(valid[:, 1], valid[:, 0]))
        angle = abs(float(headings[-1] - headings[0]))
    if angle >= np.deg2rad(15):
        return True, 'turning'
    if abs(float(np.mean(speeds[-2:]) - np.mean(speeds[:2]))) >= 1.:
        return True, 'accelerating_or_braking'
    return True, 'straight_steady'
