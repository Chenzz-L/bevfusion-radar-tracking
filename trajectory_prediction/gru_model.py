"""Small GRU predicting residuals relative to CV; no GT enters features."""
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from motion import OFFSETS, HISTORY_SECONDS

MAX_STEPS = 6
FEATURES = 15


def encode_history(history):
    current = history[-1]
    now = current['timestamp_us']
    if not current['observed']:
        raise ValueError('Prediction requires a current detection')
    if any(h['timestamp_us'] > now for h in history):
        raise ValueError('Future history is forbidden')
    rows = [h for h in history if 0 <= now-h['timestamp_us'] <= HISTORY_SECONDS*1e6][-MAX_STEPS:]
    times = [h['timestamp_us'] for h in rows]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Duplicate or decreasing timestamps')
    origin = np.asarray(current['detection_xy'], dtype=float)
    yaw = current['yaw_rad']
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    covariance_rotation = np.zeros((4, 4))
    covariance_rotation[:2, :2] = rotation.T
    covariance_rotation[2:, 2:] = rotation.T
    features = np.zeros((MAX_STEPS, FEATURES), dtype=np.float32)
    for i, row in enumerate(rows):
        state = np.asarray(row['state'])
        covariance = covariance_rotation @ np.asarray(row['covariance']) @ covariance_rotation.T
        features[i] = np.r_[((state[:2]-origin) @ rotation)/10.,
            (state[2:] @ rotation)/10., np.sin(row['yaw_rad']-yaw), np.cos(row['yaw_rad']-yaw),
            (row['timestamp_us']-now)/2e6, float(row['observed']), float(row['radar_updated']),
            row['score'], min(row['track_age_s'], 2.)/2.,
            np.sqrt(np.maximum(np.diag(covariance), 0.))/5.]
    observed = [r for r in rows if r['observed']]
    usable = len(observed) >= 3 and (observed[-1]['timestamp_us']-observed[0]['timestamp_us']) >= 900000
    cv_local = OFFSETS[:, None] * (np.asarray(current['state'][2:]) @ rotation)[None, :]
    if not np.isfinite(features).all() or not np.isfinite(cv_local).all():
        raise ValueError('Non-finite features')
    return features, len(rows), usable, origin, rotation, cv_local.astype(np.float32)


class ResidualGRU(nn.Module):
    def __init__(self, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(FEATURES, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 12))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer('horizon_scale', torch.tensor(OFFSETS/3., dtype=torch.float32).view(1, 6, 1))

    def forward(self, features, lengths):
        packed = pack_padded_sequence(features, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]).view(-1, 6, 2) * self.horizon_scale
