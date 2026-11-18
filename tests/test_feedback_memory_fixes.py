import unittest

import newtonwars_bot as bot
from aim_feedback import AimFeedback
from gravity import Point
from strategy import AimContext, ShotPlan


class FeedbackMemoryFixTests(unittest.TestCase):
    def test_round_clear_discards_recent_trajectories(self) -> None:
        feedback = AimFeedback()
        feedback.record_shot(Point(10.0, 20.0), 30.0, 12.0)

        feedback.clear()
        feedback.clear_recent_shots()

        self.assertEqual(feedback.recent_trajectories(), ())

    def test_capped_trace_does_not_create_planet_crash_memory(self) -> None:
        feedback = AimFeedback()
        origin = Point(100.0, 100.0)
        target = Point(500.0, 100.0)
        context = AimContext(origin, (target,), 0)
        plan = ShotPlan(0.0, 10.0, False, target)
        path = (origin, *(Point(200.0 + index * 0.1, 300.0) for index in range(1998)))

        feedback.observe((context, plan), path)

        self.assertEqual(feedback.crashed_for_origin(origin), ())

    def test_ambiguous_same_target_records_match_oldest_first(self) -> None:
        origin = Point(100.0, 100.0)
        target = Point(500.0, 100.0)
        context = AimContext(origin, (target,), 0)
        plan = ShotPlan(0.0, 10.0, False, target)
        records = [
            bot.ShotRecord(0.0, 10.0, origin, (context, plan, 2, 0), 2, 0, target, 100.0),
            bot.ShotRecord(0.0, 10.0, origin, (context, plan, 2, 0), 2, 0, target, 100.0),
        ]

        self.assertEqual(bot._matching_shot_index(records, 0.0, 10.0, origin), 0)

    def test_ambiguous_different_target_records_remain_unassigned(self) -> None:
        origin = Point(100.0, 100.0)
        target_a = Point(500.0, 100.0)
        target_b = Point(500.0, 200.0)
        context_a = AimContext(origin, (target_a,), 0)
        context_b = AimContext(origin, (target_b,), 0)
        plan_a = ShotPlan(0.0, 10.0, False, target_a)
        plan_b = ShotPlan(0.0, 10.0, False, target_b)
        records = [
            bot.ShotRecord(0.0, 10.0, origin, (context_a, plan_a, 2, 0), 2, 0, target_a, 100.0),
            bot.ShotRecord(0.0, 10.0, origin, (context_b, plan_b, 3, 0), 3, 0, target_b, 100.0),
        ]

        self.assertIsNone(bot._matching_shot_index(records, 0.0, 10.0, origin))


if __name__ == "__main__":
    unittest.main()
