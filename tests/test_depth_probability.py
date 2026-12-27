import unittest
from activeprobe.depth_probability import cdf, three_states, recovery_probability, statistical_quotas


class DepthProbabilityTests(unittest.TestCase):
    def test_three_states_are_partition_and_outside_is_not_lost(self):
        p = [.1, .2, .3, .1, .3]
        self.assertEqual(three_states(p, 2), {'sufficient_now': .30000000000000004,
                                             'recoverable_within_horizon': .4, 'outside_horizon': .3})
        curve = cdf(p)
        self.assertAlmostEqual(curve[-1], .7)
        self.assertTrue(all(a <= b for a, b in zip(curve, curve[1:])))

    def test_recovery_is_conditional_and_horizon_bounded(self):
        p = [.1, .2, .3, .1, .3]
        self.assertAlmostEqual(recovery_probability(p, 2, 1), .3 / .7)
        self.assertAlmostEqual(recovery_probability(p, 2, 100), .4 / .7)
        self.assertIsNone(recovery_probability([1., 0., 0.], 1, 1))

    def test_budget_follows_remaining_gain_not_current_success(self):
        result = statistical_quotas({'table': [.95, .03, .01, .005, .005],
                                    'image': [.05, .15, .3, .4, .1]}, budget=5)
        self.assertEqual(result, {'table': 1, 'image': 4})

    def test_invalid_distributions_fail(self):
        for p in ([.3, .3], [-.1, 1.1], [float('nan'), 1]):
            with self.assertRaises(ValueError):
                cdf(p)


if __name__ == '__main__':
    unittest.main()
