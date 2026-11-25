"""Analytical tests for geometry, causality and GT target construction."""
import unittest

import numpy as np

from motion import cv, ctrv, estimate_yaw_rate, forecast, future_xy


class FakeNuScenes:
    def __init__(self, times, positions, instances=None):
        self.records = {'sample': {}, 'sample_annotation': {}}
        instances = instances or ['car'] * len(times)
        for i, (time, xy, instance) in enumerate(zip(times, positions, instances)):
            self.records['sample'][str(i)] = {'timestamp': round(time * 1e6)}
            self.records['sample_annotation'][str(i)] = dict(
                sample_token=str(i), instance_token=instance, translation=xy,
                next=str(i + 1) if i + 1 < len(times) else '')

    def get(self, table, token):
        return self.records[table][token]


def history(times, yaw, speed=4.):
    return [dict(timestamp_us=int(t * 1e6), observed=True, yaw_rad=y,
                 state=[0., 0., speed, 0.], detection_xy=[0., 0.]) for t, y in zip(times, yaw)]


class MotionTests(unittest.TestCase):
    def test_straight_and_zero_rate(self):
        expected = np.array([[3., 1.], [5., 0.]])
        np.testing.assert_allclose(cv([1., 2.], [2., -1.], [1., 2.]), expected)
        np.testing.assert_allclose(ctrv([1., 2.], [2., -1.], 0., [1., 2.]), expected)
        np.testing.assert_allclose(ctrv([1., 2.], [2., -1.], 1e-12, [1., 2.]), expected, atol=1e-10)

    def test_quarter_circle_both_directions(self):
        np.testing.assert_allclose(ctrv([0., 0.], [2., 0.], 1., [np.pi / 2]), [[2., 2.]])
        np.testing.assert_allclose(ctrv([0., 0.], [2., 0.], -1., [np.pi / 2]), [[2., -2.]])

    def test_wrapped_heading(self):
        rows = history([0, .5, 1.], [3.1, 3.2 - 2*np.pi, 3.3 - 2*np.pi])
        rate, fallback = estimate_yaw_rate(rows, 1000000)
        self.assertIsNone(fallback)
        self.assertAlmostEqual(rate, .2)

    def test_causality_and_fallbacks(self):
        rows = history([0, .5, 1.], [0., .1, .2])
        with self.assertRaises(ValueError):
            estimate_yaw_rate(rows, 500000)
        self.assertEqual(estimate_yaw_rate(rows[:2], 500000)[1], 'short_history')
        gap = history([0, .5, 1.5], [0., .1, .2])
        self.assertEqual(estimate_yaw_rate(gap, 1500000)[1], 'history_gap')
        low = history([0, .5, 1.], [0., .1, .2], speed=.2)
        self.assertEqual(estimate_yaw_rate(low, 1000000)[1], 'low_speed')
        flip = history([0, .5, 1.], [0., 0., np.pi])
        self.assertEqual(estimate_yaw_rate(flip, 1000000)[1], 'unstable_heading')
        predictions, _, _ = forecast(rows[:1])
        np.testing.assert_array_equal(predictions['cv'], predictions['ctrv'])

    def test_label_interpolation_real_timestamps(self):
        times = [0, .49, 1.02, 1.5, 2.01, 2.5, 3.01]
        nusc = FakeNuScenes(times, [[2*t, -t] for t in times])
        target = future_xy(nusc, nusc.get('sample_annotation', '0'), 0)
        np.testing.assert_allclose(target, cv([0., 0.], [2., -1.]))

    def test_labels_no_extrapolation_no_switch_no_gap(self):
        short = FakeNuScenes([0, .5], [[0, 0], [1, 0]])
        self.assertIsNone(future_xy(short, short.get('sample_annotation', '0'), 0))
        gap = FakeNuScenes([0, 1., 2., 3.], [[0, 0]]*4)
        self.assertIsNone(future_xy(gap, gap.get('sample_annotation', '0'), 0))
        switch = FakeNuScenes([0, .5], [[0, 0], [1, 0]], ['a', 'b'])
        with self.assertRaises(ValueError):
            future_xy(switch, switch.get('sample_annotation', '0'), 0)


if __name__ == '__main__':
    unittest.main()
