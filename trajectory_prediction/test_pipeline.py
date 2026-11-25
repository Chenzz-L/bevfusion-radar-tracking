"""Integration tests require the project's nuScenes/scipy runtime."""
import unittest
import numpy as np

from run_baselines import Metrics, compare_pair, build_labels
from run_bevfusion_tracking import track_scene
from test_motion import FakeNuScenes


def box(x, velocity=2., score=.9):
    return dict(translation=[x, 0., 0.], velocity=[velocity, 0.], size=[2., 4., 1.5],
                rotation=[1., 0., 0., 0.], detection_name='car', detection_score=score)


class PipelineTests(unittest.TestCase):
    def test_state_capture_does_not_change_tracker_and_marks_missing(self):
        frames = [dict(token=str(i), timestamp=i*500000, scene_token='testscene') for i in range(4)]
        boxes = {'0': [box(0)], '1': [box(1)], '2': [], '3': [box(3)]}
        inputs = (frames, boxes, {'car': 50}, 'kalman_position_velocity', 4., .1, 1)
        plain = track_scene(*inputs, publish_filtered_velocity=True)
        states = []
        observed = track_scene(*inputs, publish_filtered_velocity=True,
            on_state=lambda token, timestamp, tid, track, j, obs:
                states.append((token, timestamp, tid, j, track.missed, track.state.copy(), track.covariance.copy())))
        self.assertEqual(plain, observed)
        self.assertEqual(len(states), 4)
        self.assertIsNone(states[2][3])
        self.assertEqual(states[2][4], 1)
        self.assertEqual(states[0][2], states[3][2])
        for row in states:
            self.assertTrue(np.isfinite(row[5]).all())
            self.assertGreaterEqual(np.linalg.eigvalsh(row[6]).min(), -1e-10)

    def test_current_match_unique_and_future_identity_fixed(self):
        times = np.arange(8) * .5
        nusc = FakeNuScenes(times, [[2*t, 0.] for t in times])
        nusc.records['sample_data'] = {'lidar': {'ego_pose_token': 'ego'}}
        nusc.records['ego_pose'] = {'ego': {'translation': [0., 0., 0.]}}
        for ann in nusc.records['sample_annotation'].values():
            ann.update(category_name='vehicle.car', num_lidar_pts=1, num_radar_pts=0)
        frame = dict(token='0', timestamp=0, data={'LIDAR_TOP': 'lidar'}, anns=['0'])
        labels, coverage = build_labels(nusc, {'scene': [frame]}, {'0': [box(.1), box(.2, score=.8)]})
        self.assertEqual(coverage['eligible_gt_anchors_full_3s'], 1)
        self.assertEqual(coverage['unmatched_prediction_anchors'], 1)
        self.assertEqual(set(labels['0']['matches']), {0})
        np.testing.assert_allclose(labels['0']['matches'][0]['future_xy'][-1], [6., 0.])

    def test_metric_horizons_and_paired_intersection(self):
        summary = Metrics.summarize_errors([[1., 2., 3., 4., 5., 6.]])
        self.assertEqual(summary['ade_3s_m'], 3.5)
        self.assertEqual(summary['fde_1s_m'], 2.)
        self.assertEqual(summary['fde_2s_m'], 4.)
        self.assertEqual(summary['fde_3s_m'], 6.)
        left, right = Metrics(), Metrics()
        left.paired = {('a', 'x'): {'cv': [2.]*6, 'ctrv': [2.]*6},
                       ('b', 'x'): {'cv': [100.]*6, 'ctrv': [100.]*6}}
        right.paired = {('a', 'x'): {'cv': [1.]*6, 'ctrv': [1.]*6}}
        pair = compare_pair(left, right)
        self.assertEqual(pair['common_anchors'], 1)
        self.assertEqual(pair['left_only'], 1)
        self.assertEqual(pair['models']['cv']['ade_change_m'], -1.)


if __name__ == '__main__':
    unittest.main()
