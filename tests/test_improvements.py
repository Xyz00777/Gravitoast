from __future__ import annotations

import ctypes
import math
import struct
import unittest
from unittest.mock import patch

import hidden_wire
import newtonwars_bot as bot
import strategy
from aim_feedback import AimFeedback, ShotKey, ShotOutcome
from gravity import GravityField, Point
from strategy import AimContext, Planet, ShotPlan, _CEvalResult, _exploration_shot, choose_informed_shot
from test_bot_protocol import ProtocolHarness, packet, position


class BotImprovementTests(unittest.TestCase):
    def test_early_exploration_with_warm_probe_ranking_never_repeats_recent_angle(self) -> None:
        origin = Point(200.0, 200.0)
        enemies = (Point(600.0, 200.0), Point(600.0, 400.0), Point(200.0, 600.0))
        gravity = GravityField()
        context = AimContext(origin, enemies, 0, 0)

        first = _exploration_shot(
            context, (10.0, 15.0, 20.0), gravity=gravity, rank_warm_probes=True
        )
        second = _exploration_shot(
            context,
            (10.0, 15.0, 20.0),
            gravity=gravity,
            recent_trajectories=((origin.x, origin.y, first.angle, first.speed),),
            rank_warm_probes=True,
        )

        angle_delta = abs((second.angle - first.angle + 180.0) % 360.0 - 180.0)
        self.assertGreater(angle_delta, 5.0)

    def test_two_point_fractional_impact_does_not_corrupt_cell_acceleration(self) -> None:
        field = GravityField()
        # Debris or shot colliding within 1 frame: path has only 2 points (origin and fractional impact).
        path = (Point(400.0, 400.0), Point(401.2, 400.0))
        added = field.observe_path(path, angle=0.0, speed=3.0)

        self.assertEqual(added, 0)
        self.assertEqual(field.samples, 0)
        self.assertGreater(field.dropped, 0)
        self.assertEqual(len(field.impact_clusters), 1)

    def test_hidden_wire_uses_physical_margin_instead_of_capture_radius_and_retries_observed_miss(self) -> None:
        origin = Point(0.0, 0.0)
        target = Point(200.0, 0.0)
        original = ShotPlan(10.0, 10.0, True, target, 0, 20.0)
        corrected = ShotPlan(10.5, 10.0, True, target, 0, 20.0)
        feedback = AimFeedback()
        ctx = AimContext(origin, (target,), 1, 0)
        outcome = feedback.observe((ctx, ShotPlan(10.2, 10.0, True, target)), (origin, Point(100.0, 10.0), Point(200.0, 20.0)))
        assert outcome is not None

        seen_radii: list[float] = []

        def evaluate(
            _ox: float, _oy: float, _tx: float, _ty: float, _speed: float, angle: float,
            _dt: float, _steps: int, _gravity: GravityField,
            obstacles: tuple[tuple[float, float, float, float], ...], _min_s: int,
            _enemies: tuple[tuple[float, float], ...],
        ) -> tuple[float, float, float, float, int]:
            if obstacles:
                seen_radii.append(obstacles[0][2])
            miss = 2.0 if math.isclose(angle, 10.0, abs_tol=1e-4) else 15.0
            return miss, miss, 0.5, 20.0, 0

        wire_ctx = hidden_wire.WireValidationContext(
            origin, ((200.0, 0.0),), GravityField(), ((100.0, 50.0, 30.0),), 0, observations=(outcome,)
        )
        with patch.object(hidden_wire, "_single_target_eval", side_effect=evaluate):
            choice = hidden_wire.validate_hidden_wire_plan(original, corrected, wire_ctx)

        self.assertEqual(choice.reason, hidden_wire.WireChoiceReason.OBSERVED_MISS_RETRY)
        self.assertAlmostEqual(choice.plan.angle, 10.5)
        # Physical margin (+4.0 -> 34.0), NOT straight-line _capture_radius (~56+ at speed=10).
        self.assertTrue(all(30.0 < r < 38.0 for r in seen_radii))

    def test_feedback_matches_small_wire_speed_drift_without_crossing_tiers(self) -> None:
        feedback = AimFeedback()
        origin = Point(0.0, 0.0)
        target = Point(100.0, 0.0)
        ctx = AimContext(origin, (target,), 1)
        feedback.observe((ctx, ShotPlan(0.0, 20.0, True, target)), (origin, Point(50.0, 8.0), Point(100.0, 16.0)))

        near = feedback.matching_observations(ShotKey(origin, target, 19.75))
        far = feedback.matching_observations(ShotKey(origin, target, 10.0))

        self.assertEqual(len(near), 1)
        self.assertEqual(far, ())

    def test_slingshot_grid_octet_matches_scalar_at_dt_1(self) -> None:
        fastsim = strategy._FASTSIM
        if fastsim is None:
            self.skipTest("C fastsim unavailable")
        planets = (
            Planet(500.0, 500.0, 30.0, 2700.0),
            Planet(750.0, 420.0, 25.0, 1562.5),
            Planet(620.0, 720.0, 35.0, 4287.5),
        )
        enemies = (Point(900.0, 520.0), Point(820.0, 800.0))
        ox, oy = 250.0, 500.0
        angles = tuple(float(i * 15) for i in range(24))
        np, ne, na = len(planets), len(enemies), len(angles)
        px = (ctypes.c_double * np)(*(p.x for p in planets))
        py = (ctypes.c_double * np)(*(p.y for p in planets))
        pr = (ctypes.c_double * np)(*(p.radius for p in planets))
        pr_sq = (ctypes.c_double * np)(*(p.radius ** 2 for p in planets))
        pm = (ctypes.c_double * np)(*(p.mass for p in planets))
        ex = (ctypes.c_double * ne)(*(e.x for e in enemies))
        ey = (ctypes.c_double * ne)(*(e.y for e in enemies))
        ang_a = (ctypes.c_double * na)(*angles)

        res_grid = (_CEvalResult * na)()
        res_scalar = (_CEvalResult * na)()
        fastsim.eval_informed_batch(
            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
            ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(na), ang_a,
            ctypes.c_double(15.0), ctypes.c_double(1.0), ctypes.c_double(500.0),
            ctypes.c_int(1), ctypes.c_int(1), res_grid,
        )
        fastsim.eval_informed_scalar(
            ctypes.c_double(ox), ctypes.c_double(oy), ctypes.c_int(np), px, py, pr, pr_sq, pm,
            ctypes.c_int(ne), ex, ey, ctypes.c_int(-1), ctypes.c_int(na), ang_a,
            ctypes.c_double(15.0), ctypes.c_double(1.0), ctypes.c_double(500.0),
            ctypes.c_int(1), ctypes.c_int(1), res_scalar,
        )
        for i in range(na):
            if res_scalar[i].miss < 1e20:
                self.assertAlmostEqual(res_grid[i].miss, res_scalar[i].miss, delta=0.5)
                self.assertEqual(res_grid[i].slingshots, res_scalar[i].slingshots)
            else:
                self.assertGreater(res_grid[i].miss, 1e20)

    def test_blocked_enemies_prevent_premature_slingshot_hit(self) -> None:
        if strategy._FASTSIM is None:
            self.skipTest("C fastsim unavailable")
        # Straight path from (100, 500) to (800, 500) passes right through blocked enemy at (300, 500).
        origin = Point(100.0, 500.0)
        target = Point(800.0, 500.0)
        blocked = Point(300.0, 500.0)
        planet = Planet(500.0, 540.0, 25.0, 1562.5)
        ctx = AimContext(origin, (target,), 0, min_slingshots=1, blocked_enemies=(blocked,))
        plan = choose_informed_shot(ctx, (planet,), 30.0)
        if plan is not None:
            # Verify the chosen shot does not hit the blocked enemy before completing its slingshot.
            t_idx, miss, _ = strategy.simulate_live_shot(origin.x, origin.y, plan.angle, plan.speed, (planet,), (blocked, target))
            self.assertNotEqual(t_idx, 0)

    def test_unrelated_traffic_during_planning_does_not_cancel_valid_shot(self) -> None:
        harness = ProtocolHarness(self)
        plan_calls = 0
        real_select = bot.select.select
        injected = False

        def plan_once(ctx: AimContext, *_args) -> ShotPlan:
            nonlocal plan_calls
            plan_calls += 1
            return ShotPlan(0.0, 20.0, False, ctx.enemies[0], 0, 10.0)

        def inject_unrelated(readers, writers, exceptional, timeout=None):
            nonlocal injected
            if timeout == 0.0 and harness.peer is not None and not injected:
                injected = True
                # Unrelated opponent shot begin arrives while our plan is ready to send.
                harness.send(packet(5, 3, struct.pack("<dd", 45.0, 10.0)))
                return real_select(readers, writers, exceptional, timeout)
            return real_select(readers, writers, exceptional, timeout)

        with (
            patch.object(bot, "choose_informed_shot", side_effect=plan_once),
            patch.object(bot.select, "select", side_effect=inject_unrelated),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 500, 500))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            angle, speed = harness.wait_shot()

        self.assertTrue(injected)
        self.assertEqual((angle, speed), (0.0, 20.0))
        self.assertEqual(plan_calls, 1)

    def test_engaged_finalize_never_repeats_tried_angle_even_when_obstacles_block_offsets(self) -> None:
        fb = AimFeedback()
        origin = Point(100.0, 500.0)
        target = Point(600.0, 500.0)
        key = ShotKey(origin, target, 5.0)
        best = ShotOutcome(key, 181.17, 12.82, 12.82)
        other = ShotOutcome(key, 180.56, 60.12, 60.12)
        fb.best_outcome[key] = best
        fb.history[key] = [other, best]
        fb._record_attempt(key, 181.17)
        fb._record_attempt(key, 180.56)
        ctx = AimContext(origin, (target,), 0, min_slingshots=0)
        # Even if a conservative obstacle check rejects every offset, engagement must nudge away from 181.17.
        with patch.object(AimFeedback, "_ray_hits_obstacle", return_value=True):
            plan, wait = fb.engagement_plan(ctx, 10.0, 0.0, None, ((350.0, 500.0, 40.0),))
        self.assertFalse(wait)
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertGreater(abs(((plan.angle - 181.17 + 180.0) % 360.0) - 180.0), 0.03)


if __name__ == "__main__":
    unittest.main()
