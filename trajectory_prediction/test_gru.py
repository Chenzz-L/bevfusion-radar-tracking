"""Feature causality, rigid-transform equivariance and CV initialization checks."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from gru_model import encode_history, ResidualGRU
from train_gru import errors_from_residuals


def history():
    return [dict(timestamp_us=i*500000, state=[i, .2*i, 2., .4], covariance=np.eye(4).tolist(),
                 observed=True, detection_xy=[i+.1, .2*i], yaw_rad=.2, score=.9,
                 radar_updated=True, track_age_s=i*.5) for i in range(5)]


class GRUTests(unittest.TestCase):
    def test_empty_scene_can_merge_without_inventing_anchors(self):
        from build_gru_dataset import array_row, save_arrays
        rows = history()
        rows[-1]['tracking_id'] = 'estimated-track'
        _, _, _, origin, rotation, local = encode_history(rows)
        cv = origin + local @ rotation.T
        row = array_row(rows, dict(cv=cv, ctrv=cv), None, 'scene-test', 'sample-test', 0, True)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            empty_report = save_arrays(root/'empty.npz', [])
            save_arrays(root/'one.npz', [row])
            self.assertEqual(empty_report['anchors'], 0)
            self.assertEqual(empty_report['labeled'], 0)
            with np.load(root/'empty.npz', allow_pickle=False) as empty, np.load(root/'one.npz', allow_pickle=False) as one:
                self.assertEqual(set(empty.files), set(one.files))
                for key in one.files:
                    np.testing.assert_array_equal(np.concatenate([empty[key], one[key], empty[key]]), one[key])

    def test_rotation_translation_invariance(self):
        rows = history()
        first = encode_history(rows)
        angle = .7
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        moved = copy.deepcopy(rows)
        for row in moved:
            state = np.asarray(row['state'])
            row['state'] = np.r_[rotation @ state[:2] + [100, -30], rotation @ state[2:]].tolist()
            row['detection_xy'] = (rotation @ np.asarray(row['detection_xy']) + [100, -30]).tolist()
            row['yaw_rad'] += angle
        second = encode_history(moved)
        np.testing.assert_allclose(first[0], second[0], atol=1e-6)
        np.testing.assert_allclose(first[-1], second[-1], atol=1e-6)

    def test_future_rejected_and_labels_ignored(self):
        rows = history()
        future = dict(rows[-1], timestamp_us=3000000)
        with self.assertRaises(ValueError):
            encode_history([future] + rows)
        before = encode_history(rows)[0]
        for row in rows:
            row['evaluation'] = {'future_xy': [[1e9, -1e9]]*6}
            row['instance_token'] = 'not-a-feature'
        np.testing.assert_array_equal(before, encode_history(rows)[0])
        self.assertFalse(encode_history(rows[-1:])[2])

    def test_initial_model_cv_and_padding_invariant(self):
        model = ResidualGRU().eval()
        features, length, *_ = encode_history(history())
        x = torch.from_numpy(features)[None]
        lengths = torch.tensor([length])
        torch.testing.assert_close(model(x, lengths), torch.zeros(1, 6, 2))
        # Nonzero head verifies padded slots are not consumed by the GRU.
        nn = model.head[-1]
        torch.nn.init.normal_(nn.weight, std=.1)
        original = model(x, lengths)
        x[:, length:] = 10000.
        torch.testing.assert_close(original, model(x, lengths))

    def test_local_residual_rotates_back_to_global(self):
        angle = np.pi/2
        rotation = np.array([[[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]])
        data = dict(cv=np.zeros((1, 6, 2)), rotation=rotation,
                    target_global=np.tile([0., 2.], (1, 6, 1)))
        residuals = np.tile([2., 0.], (1, 6, 1))
        errors, xy = errors_from_residuals(data, residuals)
        np.testing.assert_allclose(errors, 0., atol=1e-12)
        np.testing.assert_allclose(xy, data['target_global'], atol=1e-12)

    def test_residual_head_can_learn(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        model = ResidualGRU()
        features, length, *_ = encode_history(history())
        x = torch.from_numpy(features)[None].repeat(8, 1, 1)
        lengths = torch.tensor([length]*8)
        target = torch.full((8, 6, 2), .5)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        initial = float(torch.nn.functional.mse_loss(model(x, lengths), target))
        for _ in range(60):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x, lengths), target)
            loss.backward()
            optimizer.step()
        final = float(torch.nn.functional.mse_loss(model(x, lengths), target))
        self.assertLess(final, initial*.05)


if __name__ == '__main__':
    unittest.main()
