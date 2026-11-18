from __future__ import annotations

import struct
import threading
import unittest
from collections.abc import Mapping
from unittest.mock import patch

import newtonwars_bot as bot
import hidden_wire
from aim_feedback import AimFeedback
from gravity import GravityField, Point
from strategy import AimContext, Planet, ShotPlan
from test_bot_protocol import ProtocolHarness, packet, position


class HiddenWireRegressionTests(unittest.TestCase):
    def test_live_bot_requests_alternate_shortlist_only_when_accuracy_flag_is_enabled(self) -> None:
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                harness = ProtocolHarness(self)
                target = Point(100.0, 0.0)
                original = ShotPlan(0.0, 20.0, False, target, 0, 5.0)
                choice = hidden_wire.WirePlanChoice(
                    original, hidden_wire.WireChoiceReason.CORRECTED_ELIGIBLE, (),
                )
                with (
                    patch.dict("os.environ", {"NW_HIDDEN_ACCURACY": "1" if enabled else "0"}),
                    patch.object(bot, "choose_hidden_shot", return_value=original) as choose_hidden,
                    patch.object(AimFeedback, "correct", return_value=original),
                    patch.object(hidden_wire, "validate_hidden_wire_plan", return_value=choice),
                ):
                    harness.send(packet(1, 1) + position(1, 0.0, 0.0) + position(2, target.x, target.y))
                    harness.send(packet(8, 1, struct.pack("<d", 100.0)))
                    harness.wait_shot()

                self.assertEqual(choose_hidden.call_count, 1)
                self.assertEqual(choose_hidden.call_args.kwargs["alternate_plans"] is not None, enabled)

    def _fire_hidden_plan(self, corrected: ShotPlan, evaluations: Mapping[float, float]) -> tuple[float, float]:
        harness = ProtocolHarness(self)
        origin = Point(0.0, 0.0)
        target = Point(100.0, 0.0)
        original = ShotPlan(10.00006, 20.0, False, target, 0, 5.0)

        def evaluate(
            _origin_x: float,
            _origin_y: float,
            _ex: float,
            _ey: float,
            _speed: float,
            angle: float,
            _dt: float,
            _max_steps: int,
            _gravity: GravityField,
            _obstacle_data: tuple[tuple[float, float, float, float], ...],
            _min_slingshots: int = 0,
            _all_enemies: tuple[tuple[float, float], ...] = (),
        ) -> tuple[float, float, float, float, int]:
            miss = evaluations.get(round(angle % 360.0, 4), float("inf"))
            return miss, miss, 1.0, 5.0, 0

        with (
            patch.object(bot, "choose_hidden_shot", return_value=original),
            patch.object(AimFeedback, "correct", return_value=corrected),
            patch.object(hidden_wire, "_single_target_eval", side_effect=evaluate),
        ):
            harness.send(packet(1, 1) + position(1, origin.x, origin.y) + position(2, target.x, target.y))
            harness.send(packet(8, 1, struct.pack("<d", 100.0)))
            angle, speed = harness.wait_shot()
        return angle, speed

    def test_wire_angle_is_the_angle_in_active_attempt_and_shot_record(self) -> None:
        harness = ProtocolHarness(self)
        target = Point(100.0, 0.0)
        plan = ShotPlan(359.99999, 20.0, False, target, 0, 5.0)
        recorded_attempt_angles: list[float] = []
        recorded_records: list[bot.ShotRecord] = []
        observed = threading.Event()
        shot_record = bot.ShotRecord

        def capture_observation(
            attempt: tuple[AimContext, ShotPlan],
            _path: tuple[Point, ...],
            _planets: tuple[Planet, ...] = (),
        ) -> None:
            recorded_attempt_angles.append(attempt[1].angle)
            observed.set()

        def capture_record(
            angle: float,
            speed: float,
            attempt: tuple[AimContext, ShotPlan, int | None, int],
            target_pid: int | None,
            target_generation: int,
            target_point: Point,
            safety_expires_at: float,
            target_moved: bool = False,
        ) -> bot.ShotRecord:
            record = shot_record(
                angle,
                speed,
                attempt,
                target_pid,
                target_generation,
                target_point,
                safety_expires_at,
                target_moved,
            )
            recorded_records.append(record)
            return record

        with (
            patch.object(bot, "choose_hidden_shot", return_value=plan),
            patch.object(AimFeedback, "correct", return_value=plan),
            patch.object(AimFeedback, "observe", side_effect=capture_observation),
            patch.object(bot, "ShotRecord", side_effect=capture_record),
        ):
            harness.send(packet(1, 1) + position(1, 0.0, 0.0) + position(2, target.x, target.y))
            angle, speed = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", angle, speed)))
            path = struct.pack("<ddI", angle, speed, 3) + struct.pack("<ffffff", 0.0, 0.0, 50.0, 0.0, 100.0, 0.0)
            harness.send(packet(6, 1, path))
            self.assertTrue(observed.wait(2.0))

        self.assertEqual(angle, 0.0)
        self.assertEqual(recorded_attempt_angles, [angle])
        self.assertEqual([record.angle for record in recorded_records], [angle])

    def test_wire_angle_normalizes_rounded_wrap_and_negative_epsilon(self) -> None:
        # Given wrap-boundary angles, When formatted for the wire, Then the canonical value stays in [0, 360).
        self.assertEqual(
            tuple(hidden_wire.wire_angle(angle) for angle in (359.99999, -0.00001, 360.0, 12.34567)),
            (0.0, 0.0, 0.0, 12.3457),
        )

    def test_original_wire_hit_is_preserved_when_corrected_wire_angle_misses(self) -> None:
        # Given a predicted hit, When correction misses after wire rounding, Then send the original.
        corrected = ShotPlan(10.00004, 20.0, False, Point(100.0, 0.0), 0, 5.0)

        angle, speed = self._fire_hidden_plan(corrected, {10.0001: 2.0, 10.0: 40.0})

        self.assertEqual((angle, speed), (10.0001, 20.0))

    def test_unmeasurable_correction_keeps_measurable_original(self) -> None:
        # Given a measurable original hit and an invalid correction, When validated, Then keep the original.
        corrected = ShotPlan(10.23456, 20.0, False, Point(100.0, 0.0), 0, 5.0)

        angle, speed = self._fire_hidden_plan(corrected, {10.0001: 2.0})

        self.assertEqual((angle, speed), (10.0001, 20.0))

    def test_valid_corrected_nonhit_is_retained(self) -> None:
        # Given measurable misses, When feedback corrects, Then retain the real observation.
        corrected = ShotPlan(10.23456, 20.0, False, Point(100.0, 0.0), 0, 5.0)

        angle, speed = self._fire_hidden_plan(corrected, {10.0001: 18.0, 10.2346: 22.0})

        self.assertEqual((angle, speed), (10.2346, 20.0))

    def test_corrected_wire_hit_is_accepted(self) -> None:
        # Given a miss followed by a corrected wire hit, When validating, Then send the corrected angle.
        corrected = ShotPlan(10.23456, 20.0, False, Point(100.0, 0.0), 0, 5.0)

        angle, speed = self._fire_hidden_plan(corrected, {10.0001: 18.0, 10.2346: 2.0})

        self.assertEqual((angle, speed), (10.2346, 20.0))

    def test_wire_validation_uses_exact_context_and_deduplicates_same_candidate(self) -> None:
        # Given a shared wire candidate and constrained context, When evaluated, Then call the exact evaluator once.
        context = AimContext(Point(2.0, 3.0), (Point(100.0, 3.0),), 0, 2)
        plan = ShotPlan(359.99999, 20.0, False, context.enemies[0], 2, 5.0)
        gravity = GravityField()
        calls: list[tuple[float, ...]] = []

        def evaluate(
            origin_x: float,
            origin_y: float,
            target_x: float,
            target_y: float,
            speed: float,
            angle: float,
            dt: float,
            max_steps: int,
            _gravity: GravityField,
            _obstacles: tuple[tuple[float, float, float, float], ...],
            min_slingshots: int,
            enemies: tuple[tuple[float, float], ...],
        ) -> tuple[float, float, float, float, int]:
            calls.append((origin_x, origin_y, target_x, target_y, speed, angle, dt, float(max_steps), float(min_slingshots), float(len(enemies))))
            return 20.0, 2.0, 1.0, 5.0, 0

        with patch.object(hidden_wire, "_single_target_eval", side_effect=evaluate):
            choice = hidden_wire.validate_hidden_wire_plan(
                plan,
                plan,
                hidden_wire.WireValidationContext(context.origin, ((100.0, 3.0),), gravity, (), context.min_slingshots),
            )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:7], (2.0, 3.0, 100.0, 3.0, 20.0, 0.0, 0.04))
        self.assertEqual(calls[0][8:], (2.0, 1.0))
        self.assertLessEqual(calls[0][7], 1100 / 0.04)
        self.assertEqual(choice.plan.angle, 0.0)
        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.CORRECTED_ELIGIBLE)

    def test_unmeasurable_candidates_do_not_block_exploration_correction(self) -> None:
        # Given no measurable candidate, When correction is explored, Then keep it sendable.
        corrected = ShotPlan(10.23456, 20.0, False, Point(100.0, 0.0), 0, 5.0)

        angle, speed = self._fire_hidden_plan(corrected, {})

        self.assertEqual((angle, speed), (10.2346, 20.0))

    def test_warm_opted_in_retry_replaces_only_with_exact_alternate_wire_hit(self) -> None:
        gravity = GravityField()
        gravity.paths_seen = 4
        original = ShotPlan(25.0, 20.0, False, Point(100.0, 0.0), 0, 5.0)
        context = hidden_wire.WireValidationContext(
            Point(0.0, 0.0), ((100.0, 0.0), (200.0, 0.0)), gravity, (), 0,
        )
        calls: list[tuple[float, float, float]] = []

        def evaluate(
            _ox: float, _oy: float, target_x: float, _target_y: float, speed: float, angle: float,
            _dt: float, _steps: int, _gravity: GravityField,
            _obstacles: tuple[tuple[float, float, float, float], ...], _minimum: int,
            _enemies: tuple[tuple[float, float], ...],
        ) -> tuple[float, float, float, float, int]:
            calls.append((target_x, speed, angle))
            miss = 2.0 if target_x == 200.0 and speed == 20.0 and angle == 0.0 else 5.0
            return miss, miss, 1.0, 12.0, 0

        with patch.dict("os.environ", {"NW_HIDDEN_ROUTE_RETRY": "1"}), patch.object(
            hidden_wire, "_single_target_eval", side_effect=evaluate,
        ):
            choice = hidden_wire.retry_hidden_route(original, context)

        self.assertIsNotNone(choice)
        assert choice is not None
        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.ALTERNATE_WIRE_HIT)
        self.assertEqual((choice.plan.angle, choice.plan.speed, choice.plan.target), (0.0, 20.0, Point(200.0, 0.0)))
        self.assertLessEqual(len(calls), 6)

    def test_retry_keeps_fallback_when_disabled_cold_or_no_wire_hit(self) -> None:
        gravity = GravityField()
        original = ShotPlan(25.0, 20.0, False, Point(100.0, 0.0), 0, 5.0)
        context = hidden_wire.WireValidationContext(
            Point(0.0, 0.0), ((100.0, 0.0), (200.0, 0.0)), gravity, (), 0,
        )
        with patch.dict("os.environ", {"NW_HIDDEN_ROUTE_RETRY": "1"}):
            self.assertIsNone(hidden_wire.retry_hidden_route(original, context))
            gravity.paths_seen = 4
            with patch.object(hidden_wire, "_single_target_eval", return_value=(5.0, 5.0, 1.0, 12.0, 0)):
                self.assertIsNone(hidden_wire.retry_hidden_route(original, context))
        with patch.dict("os.environ", {"NW_HIDDEN_ROUTE_RETRY": "0"}):
            self.assertIsNone(hidden_wire.retry_hidden_route(original, context))

    def test_shortlist_alternate_replaces_wire_miss_with_same_obstacle_margin(self) -> None:
        origin = Point(0.0, 0.0)
        target = Point(100.0, 0.0)
        original = ShotPlan(25.0, 20.0, False, target, 0, 5.0)
        alternate = ShotPlan(0.0, 20.0, False, Point(200.0, 0.0), 0, 12.0)
        context = hidden_wire.WireValidationContext(origin, ((100.0, 0.0), (200.0, 0.0)), GravityField(), ((150.0, 50.0, 30.0),), 0)
        seen_obstacles: list[tuple[tuple[float, float, float, float], ...]] = []

        def evaluate(
            _ox: float, _oy: float, target_x: float, _target_y: float, _speed: float, angle: float,
            _dt: float, _steps: int, _gravity: GravityField,
            obstacles: tuple[tuple[float, float, float, float], ...], _minimum: int,
            _enemies: tuple[tuple[float, float], ...],
        ) -> tuple[float, float, float, float, int]:
            seen_obstacles.append(obstacles)
            miss = 2.0 if target_x == 200.0 else 20.0
            return miss, miss, 1.0, 12.0, 0

        with patch.object(hidden_wire, "_single_target_eval", side_effect=evaluate):
            choice = hidden_wire.validate_hidden_wire_plan(original, original, context, (alternate,))

        self.assertEqual(choice.plan, alternate)
        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.ALTERNATE_WIRE_HIT)
        self.assertEqual(len(seen_obstacles), 2)
        self.assertEqual(seen_obstacles[-1][0][:2], (150.0, 50.0))
        self.assertGreater(seen_obstacles[-1][0][2], 30.0)

    def test_shortlist_alternate_does_not_replace_a_nominal_wire_hit(self) -> None:
        original = ShotPlan(0.0, 20.0, False, Point(100.0, 0.0), 0, 5.0)
        alternate = ShotPlan(0.0, 20.0, False, Point(200.0, 0.0), 0, 12.0)
        context = hidden_wire.WireValidationContext(Point(0.0, 0.0), ((100.0, 0.0),), GravityField(), (), 0)

        with patch.object(hidden_wire, "_single_target_eval", return_value=(2.0, 2.0, 1.0, 5.0, 0)):
            choice = hidden_wire.validate_hidden_wire_plan(original, original, context, (alternate,))

        self.assertEqual(choice.plan, original)
        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.CORRECTED_ELIGIBLE)


if __name__ == "__main__":
    unittest.main()
