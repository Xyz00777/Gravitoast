import math
import unittest

from aim_feedback import AimFeedback, ShotKey, evaluate_miss, measure_miss
from gravity import Point
from strategy import AimContext, PLAYER_RADIUS, ShotPlan


ORIGIN = Point(0.0, 0.0)
TARGET = Point(100.0, 0.0)
KEY = ShotKey(ORIGIN, TARGET, 10.0)


def path_at(x: float, y: float) -> tuple[Point, ...]:
    return (ORIGIN, Point(x / 2.0, y / 2.0), Point(x, y))


def make_attempt(
    target: Point = TARGET,
    speed: float = 10.0,
    angle: float = 0.0,
) -> tuple[AimContext, ShotPlan]:
    context = AimContext(ORIGIN, (target,), 1)
    plan = ShotPlan(angle, speed, False, target)
    return context, plan


class MissMeasurementTests(unittest.TestCase):
    def test_measure_and_evaluate_perpendicular_miss_sign(self) -> None:
        path = path_at(100.0, 12.0)

        measured = measure_miss(KEY, path)
        evaluated, reason = evaluate_miss(KEY, path)

        self.assertIsNotNone(measured)
        self.assertAlmostEqual(measured[0], 12.0, delta=0.1)
        self.assertAlmostEqual(measured[1], 12.0, delta=0.1)
        self.assertEqual(evaluated, measured)
        self.assertEqual(reason, "")

    def test_geometry_distinguishes_short_long_and_angular_misses(self) -> None:
        short = measure_miss(KEY, path_at(80.0, 0.0))
        long = measure_miss(KEY, path_at(120.0, 0.0))
        angular = measure_miss(KEY, path_at(100.0, 12.0))

        self.assertEqual(short, (0.0, 20.0))
        self.assertEqual(long, (0.0, 0.0))
        self.assertIsNotNone(angular)
        self.assertAlmostEqual(angular[0], 12.0, delta=0.1)
        self.assertAlmostEqual(angular[1], 12.0, delta=0.1)

    def test_exact_hit_is_within_player_radius_but_clear_miss_is_not(self) -> None:
        hit = measure_miss(KEY, path_at(100.0, 0.0))
        miss = measure_miss(KEY, path_at(100.0, PLAYER_RADIUS + 2.0))

        self.assertIsNotNone(hit)
        if hit is None or miss is None:
            self.fail("valid target crossings must produce a measured miss")
        self.assertLessEqual(hit[1], PLAYER_RADIUS)
        self.assertGreater(miss[1], PLAYER_RADIUS)

    def test_evaluate_rejects_short_trace_bad_origin_and_near_origin_target(self) -> None:
        too_short, short_reason = evaluate_miss(KEY, (ORIGIN, TARGET))
        bad_origin, origin_reason = evaluate_miss(KEY, (Point(2.0, 0.0), TARGET, TARGET))
        close_key = ShotKey(ORIGIN, Point(2.0, 0.0), 10.0)
        close, close_reason = evaluate_miss(close_key, path_at(2.0, 0.0))

        self.assertIsNone(too_short)
        self.assertIn("only 2 points", short_reason)
        self.assertIsNone(bad_origin)
        self.assertIn("launch origin", origin_reason)
        self.assertIsNone(close)
        self.assertIn("within the player radius", close_reason)


class AimFeedbackTests(unittest.TestCase):
    def test_recent_shots_wrap_angles_and_evict_oldest_after_sixteen(self) -> None:
        feedback = AimFeedback()
        feedback.record_shot(ORIGIN, -10.0, 1.0)
        self.assertEqual(feedback.recent_trajectories(), ((0.0, 0.0, 350.0, 1.0),))

        for index in range(17):
            feedback.record_shot(Point(float(index), 0.0), 360.0 + index, float(index))

        trajectories = feedback.recent_trajectories()
        self.assertEqual(len(trajectories), 16)
        self.assertEqual(trajectories[0], (1.0, 0.0, 1.0, 1.0))
        self.assertEqual(trajectories[-1], (16.0, 0.0, 16.0, 16.0))

    def test_observe_records_outcome_and_updates_matching_attempt(self) -> None:
        feedback = AimFeedback()
        attempt = make_attempt(angle=20.0)
        key = ShotKey.for_plan(*attempt)
        feedback._record_attempt(key, 20.0)

        outcome = feedback.observe(attempt, path_at(100.0, 2.0))

        self.assertIsNotNone(outcome)
        self.assertAlmostEqual(outcome.signed_miss, 2.0, delta=0.1)
        self.assertAlmostEqual(outcome.distance, 2.0, delta=0.1)
        self.assertEqual(feedback.observations[key], (outcome,))
        self.assertAlmostEqual(feedback.attempts[key][0].miss or 0.0, 2.0, delta=0.1)
        self.assertEqual(feedback.best_outcome[key], outcome)
        self.assertEqual(feedback.engage_stall[key], 0)

    def test_correct_dampens_and_bounds_secant_adjustment_after_misses(self) -> None:
        feedback = AimFeedback()
        context = AimContext(ORIGIN, (TARGET,), 1)
        first = ShotPlan(0.0, 10.0, False, TARGET)
        second = ShotPlan(2.0, 10.0, False, TARGET)
        feedback.observe((context, first), path_at(100.0, 10.0))
        feedback.observe((context, second), path_at(100.0, 6.0))

        corrected = feedback.correct(context, second)

        self.assertNotEqual(corrected.angle, second.angle)
        self.assertLessEqual(abs((corrected.angle - second.angle + 180.0) % 360.0 - 180.0), 2.2)

    def test_hit_uses_small_avoidance_offset_instead_of_reusing_hit_angle(self) -> None:
        feedback = AimFeedback()
        context = AimContext(ORIGIN, (TARGET,), 1)
        plan = ShotPlan(0.0, 10.0, False, TARGET)
        feedback.observe((context, plan), path_at(100.0, 0.0))

        corrected = feedback.correct(context, plan)

        self.assertAlmostEqual(corrected.angle, 0.05)

    def test_feedback_is_isolated_by_target_and_speed_and_missing_key_is_noop(self) -> None:
        feedback = AimFeedback()
        other_target = Point(0.0, 100.0)
        context = AimContext(ORIGIN, (TARGET, other_target), 1)
        original = ShotPlan(0.0, 10.0, False, TARGET)
        distinct = ShotPlan(0.0, 20.0, False, TARGET)
        feedback.observe((context, original), path_at(100.0, 10.0))
        feedback.observe((context, distinct), path_at(100.0, 15.0))
        before = len(feedback.observations)

        missing = feedback.correct(
            AimContext(ORIGIN, (other_target,), 1),
            ShotPlan(90.0, 10.0, False, other_target),
        )

        self.assertEqual(len(feedback.observations), before)
        self.assertEqual(missing.angle, 90.0)
        self.assertEqual(len(feedback.observations[ShotKey(ORIGIN, TARGET, 10.0)]), 1)
        self.assertEqual(len(feedback.observations[ShotKey(ORIGIN, TARGET, 20.0)]), 1)

    def test_angle_matching_and_miss_geometry_wrap_across_zero_degrees(self) -> None:
        feedback = AimFeedback()
        context = AimContext(ORIGIN, (TARGET,), 1)
        prior = ShotPlan(359.9, 10.0, False, TARGET)
        current = ShotPlan(0.1, 10.0, False, TARGET)
        key = ShotKey.for_plan(context, prior)
        feedback._record_attempt(key, 359.9)

        outcome = feedback.observe((context, current), path_at(100.0, 5.0))

        self.assertIsNotNone(outcome)
        self.assertAlmostEqual(feedback.attempts[key][0].miss or 0.0, 5.0, delta=0.1)

    def test_unmeasurable_nonexistent_key_does_not_create_outcome(self) -> None:
        feedback = AimFeedback()
        outcome = feedback.observe(make_attempt(), (ORIGIN, TARGET))

        self.assertIsNone(outcome)
        self.assertEqual(feedback.observations, {})
        self.assertEqual(feedback.history, {})

    def test_clear_resets_all_feedback_state(self) -> None:
        feedback = AimFeedback()
        attempt = make_attempt()
        key = ShotKey.for_plan(*attempt)
        feedback.observe(attempt, path_at(100.0, 3.0))
        feedback._record_attempt(key, 12.0)
        feedback.probe_streak[key] = 4
        feedback.crashed_angles[ORIGIN] = [(10.0, 15.0)]
        feedback.engage_stall[key] = 2
        feedback.record_shot(ORIGIN, 12.0, 10.0)
        recent = feedback.recent_trajectories()

        feedback.clear()

        self.assertEqual(feedback.observations, {})
        self.assertEqual(feedback.attempts, {})
        self.assertEqual(feedback.probe_streak, {})
        self.assertEqual(feedback.crashed_angles, {})
        self.assertEqual(feedback.history, {})
        self.assertEqual(feedback.best_outcome, {})
        self.assertEqual(feedback.engage_stall, {})
        self.assertEqual(feedback.recent_trajectories(), recent)

    def test_discard_position_clears_matching_feedback_but_preserves_recent_shots(self) -> None:
        feedback = AimFeedback()
        attempt = make_attempt()
        key = ShotKey.for_plan(*attempt)
        feedback.observe(attempt, path_at(100.0, 3.0))
        feedback._record_attempt(key, 12.0)
        feedback.probe_streak[key] = 4
        feedback.crashed_angles[ORIGIN] = [(10.0, 15.0)]
        feedback.engage_stall[key] = 2
        feedback.record_shot(ORIGIN, 370.0, 10.0)
        recent = feedback.recent_trajectories()

        feedback.discard_position(ORIGIN)

        self.assertEqual(feedback.observations, {})
        self.assertEqual(feedback.attempts, {})
        self.assertEqual(feedback.probe_streak, {})
        self.assertEqual(feedback.crashed_angles, {})
        self.assertEqual(feedback.history, {})
        self.assertEqual(feedback.best_outcome, {})
        self.assertEqual(feedback.engage_stall, {})
        self.assertEqual(feedback.recent_trajectories(), recent)


if __name__ == "__main__":
    unittest.main()
