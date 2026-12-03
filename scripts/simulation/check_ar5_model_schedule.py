"""Pure-stdlib checks for simulation-time model action scheduling."""
import math
import unittest

from ar5_operator.model_action_scheduler import BlockScheduler


def block(request, observation_time, return_ns, invalid=()):
    return {'request_index': request, 'sim_time_s': observation_time,
            'return_monotonic_ns': return_ns,
            'action_values_rad': [[float(request)] * 16 for _ in range(16)],
            'row_valid': [index not in invalid for index in range(16)]}


class TestBlockScheduler(unittest.TestCase):
    def test_late_response_skips_expired_bins_and_no_duplicate(self):
        scheduler = BlockScheduler()
        source = block(0, 3.71, 100)
        self.assertTrue(scheduler.offer(source))
        source['action_values_rad'][3][0] = -999.0
        decision = scheduler.choose(3.88)
        self.assertEqual((decision.reason, decision.row_index), ('ready', 3))
        self.assertEqual(decision.action_values_rad[0], 0.0)  # copied
        self.assertEqual(scheduler.snapshot()['counters']['expired_rows'], 3)
        self.assertEqual(scheduler.choose(3.89).reason, 'same_row_already_handled')
        self.assertEqual(scheduler.choose(3.91).row_index, 4)
        self.assertEqual(scheduler.choose(4.51).reason, 'block_exhausted')
        self.assertEqual(scheduler.snapshot()['counters']['expired_rows'], 14)

    def test_invalid_row_rejected_once_then_next_row_available(self):
        scheduler = BlockScheduler()
        scheduler.offer(block(0, 0.0, 1, invalid=(3,)))
        decision = scheduler.choose(0.17)
        self.assertEqual((decision.reason, decision.row_index), ('invalid_row', 3))
        self.assertIsNone(decision.action_values_rad)
        self.assertEqual(scheduler.choose(0.18).reason, 'same_row_already_handled')
        self.assertEqual(scheduler.choose(0.20).row_index, 4)
        self.assertEqual(scheduler.snapshot()['counters']['invalid_rows'], 1)

    def test_newer_block_supersedes_and_old_result_rejected(self):
        scheduler = BlockScheduler()
        self.assertTrue(scheduler.offer(block(4, 0.0, 10)))
        self.assertEqual(scheduler.choose(0.05).request_index, 4)
        self.assertTrue(scheduler.offer(block(5, 0.06, 20)))
        self.assertEqual(scheduler.choose(0.11).request_index, 5)
        self.assertFalse(scheduler.offer(block(4, 0.0, 11)))
        self.assertEqual(scheduler.snapshot()['counters']['superseded_blocks'], 1)
        self.assertEqual(scheduler.snapshot()['counters']['out_of_order_results'], 1)

    def test_future_observation_and_sim_clock_rollback(self):
        scheduler = BlockScheduler()
        scheduler.offer(block(0, 1.0, 10))
        self.assertEqual(scheduler.choose(0.9).reason, 'observation_in_future')
        self.assertEqual(scheduler.choose(1.0).row_index, 0)
        with self.assertRaises(ValueError):
            scheduler.choose(0.5)

    def test_bad_result_metadata_or_shape(self):
        scheduler = BlockScheduler()
        for bad in ({**block(0, 0.0, 1), 'sim_time_s': math.nan},
                    {**block(0, 0.0, 1), 'row_valid': [True] * 15},
                    {**block(0, 0.0, 1), 'return_monotonic_ns': -1}):
            with self.assertRaises(ValueError):
                scheduler.offer(bad)


if __name__ == '__main__':
    unittest.main()
