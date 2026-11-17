from __future__ import annotations

import unittest
from unittest.mock import patch

from gravity import Point
import strategy
from server_reference import (
    DT,
    MAX_LIVE_TICKS,
    STEPS_PER_FRAME,
    TRACE_CAP,
    Launch,
    MissileState,
    Planet,
    Scene,
    Vec,
    acceleration,
    euler_step,
    simulate,
    verlet_step,
)


class ServerReferenceTests(unittest.TestCase):
    def test_server_reference_velocity_verlet_and_collision_order(self) -> None:
        origin = Vec(0.0, 0.0)
        one_planet = (Planet(origin, 1.0, 100.0),)
        two_planets = one_planet + (Planet(Vec(10.0, 10.0), 1.0, 100.0),)
        self.assertAlmostEqual(acceleration(Vec(10.0, 0.0), one_planet).x, -1.0)
        two_acceleration = acceleration(Vec(10.0, 0.0), two_planets)
        self.assertAlmostEqual(two_acceleration.x, -1.0)
        self.assertAlmostEqual(two_acceleration.y, 1.0)

        verlet_planet = (Planet(Vec(100.0, 0.0), 1.0, 1000.0),)
        start_acceleration = acceleration(origin, verlet_planet)
        state = verlet_step(
            MissileState(origin, Vec(10.0, 0.0), start_acceleration), verlet_planet
        )
        self.assertAlmostEqual(state.position.x, 0.40008, places=10)
        self.assertAlmostEqual(state.acceleration.x, 0.10080498766427541, places=12)
        self.assertAlmostEqual(state.velocity.x, 10.004016099753285, places=12)
        self.assertNotAlmostEqual(state.position.x, euler_step(origin, Vec(10.0, 0.0), verlet_planet).x)

        no_planets: tuple[Planet, ...] = ()
        large_scene = Scene(no_planets, (origin,), Vec(1000.0, 1000.0), 0.0)
        downward = simulate(
            Launch(origin, 90.0, 10.0), large_scene
        )
        self.assertLess(downward.points[1].y, 0.0)
        direct = simulate(
            Launch(origin, 0.0, 10.0),
            Scene(no_planets, (origin, Vec(1000.0, 0.0)), Vec(100000.0, 100000.0), 0.0),
        )
        self.assertEqual((direct.terminal, direct.terminal_substep), ("player", 2491))
        source_threshold = simulate(
            Launch(origin, 0.0, 10.0),
            Scene(no_planets, (origin, Vec(9.2, 0.0)), Vec(1000.0, 1000.0), 0.0),
        )
        self.assertEqual((source_threshold.terminal, source_threshold.terminal_substep), ("player", 13))
        source_adjacent = simulate(
            Launch(origin, 0.0, 10.0),
            Scene(no_planets, (origin, Vec(-2.0, 0.0)), Vec(1000.0, 1000.0), 0.0),
        )
        self.assertNotEqual(source_adjacent.terminal, "player")
        self.assertEqual(STEPS_PER_FRAME, 25)
        self.assertEqual(100 * STEPS_PER_FRAME, 2500)
        self.assertNotEqual(100 * STEPS_PER_FRAME, 100)
        self.assertEqual((MAX_LIVE_TICKS, MAX_LIVE_TICKS * STEPS_PER_FRAME), (1998, 49950))

        planet_crossing = simulate(
            Launch(origin, 0.0, 10.0),
            Scene((Planet(Vec(10.2, 0.0), 0.05, 0.0),), (origin,), Vec(1000.0, 1000.0), 0.0),
        )
        self.assertNotEqual(planet_crossing.terminal, "planet")

    def test_server_reference_endpoint_collision_and_frame_cap(self) -> None:
        origin = Vec(0.0, 0.0)
        no_planets: tuple[Planet, ...] = ()
        cap = simulate(
            Launch(origin, 0.0, 10.0),
            Scene(no_planets, (origin,), Vec(100000.0, 100000.0), 0.0),
        )
        self.assertEqual(cap.terminal, "trace_cap")
        self.assertEqual(len(cap.points), TRACE_CAP)
        self.assertEqual(len(cap.points), 2000)
        self.assertEqual(cap.terminal_substep, 49950)
        self.assertEqual(len(cap.points) - 2, 1998)
        self.assertAlmostEqual(cap.points[100].x, 1000.0, places=9)

        bounds = simulate(
            Launch(Vec(2384.8, 100.0), 0.0, 10.0),
            Scene(no_planets, (Vec(2384.8, 100.0),), Vec(1885.0, 1060.0), 500.0),
        )
        self.assertEqual(bounds.terminal, "bounds")
        self.assertEqual(100.0 / DT, 2500.0)
        self.assertEqual(1500.0 / DT, 37500.0)
        self.assertEqual(1998.0 / DT, 49950.0)

        self.assertIsNotNone(strategy._FASTSIM)
        center = (Point(1000.0, 0.0),)
        native_hit = strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), center)
        with patch.object(strategy, "_FASTSIM", None):
            scalar_hit = strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), center)
        self.assertEqual((native_hit[0], scalar_hit[0]), (0, 0))
        self.assertAlmostEqual(native_hit[2], 100.0, delta=0.04)
        self.assertAlmostEqual(scalar_hit[2], 100.0, delta=0.04)
        self.assertLessEqual(abs(native_hit[2] - scalar_hit[2]), DT)
        self.assertAlmostEqual(native_hit[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(scalar_hit[1], 0.0, delta=1e-6)

        gravity_planets = (Planet(Vec(500.0, 1000.0), 1.0, 10000.0),)
        gravity_trace = simulate(
            Launch(Vec(0.0, 0.0), 0.0, 10.0),
            Scene(gravity_planets, (), Vec(100000.0, 100000.0), 0.0),
        )
        gravity_target = Point(1006.6139984341397, 45.344681018511565)
        self.assertAlmostEqual(gravity_trace.points[100].x, gravity_target.x, places=9)
        self.assertAlmostEqual(gravity_trace.points[100].y, gravity_target.y, places=9)
        native_gravity_hit = strategy.simulate_live_shot(
            0.0, 0.0, 0.0, 10.0,
            (strategy.Planet(500.0, 1000.0, 1.0, 10000.0),),
            (Point(gravity_target.x, gravity_target.y),),
        )
        with patch.object(strategy, "_FASTSIM", None):
            scalar_gravity_hit = strategy.simulate_live_shot(
                0.0, 0.0, 0.0, 10.0,
                (strategy.Planet(500.0, 1000.0, 1.0, 10000.0),),
                (Point(gravity_target.x, gravity_target.y),),
            )
        self.assertEqual((native_gravity_hit[0], scalar_gravity_hit[0]), (0, 0))
        self.assertAlmostEqual(native_gravity_hit[2], 100.0, delta=0.04)
        self.assertAlmostEqual(scalar_gravity_hit[2], 100.0, delta=0.04)
        self.assertLessEqual(abs(native_gravity_hit[2] - scalar_gravity_hit[2]), DT)

        off_axis = (Point(1000.0, 10.0),)
        native_miss = strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), off_axis)
        with patch.object(strategy, "_FASTSIM", None):
            scalar_miss = strategy.simulate_live_shot(0.0, 0.0, 0.0, 10.0, (), off_axis)
        self.assertEqual((native_miss[0], scalar_miss[0]), (-1, -1))
        self.assertEqual((native_miss[2], scalar_miss[2]), (0.0, 0.0))

    def test_server_reference_returning_missile_hits_shooter(self) -> None:
        origin = Vec(0.0, 0.0)
        orbit_radius = 5.0
        orbital_speed = 10.0
        initial_state = MissileState(
            Vec(10.0, 0.0),
            Vec(0.0, orbital_speed),
            Vec(-orbital_speed**2 / orbit_radius, 0.0),
        )
        scene = Scene(
            (Planet(Vec(5.0, 0.0), 0.5, orbital_speed**2 * orbit_radius),),
            (origin,),
            Vec(100.0, 100.0),
            0.0,
        )

        trace = simulate(Launch(origin, 0.0, orbital_speed), scene, initial_state)

        self.assertEqual(trace.terminal, "player")
        self.assertGreater(trace.points[0].x, 5.0)
        self.assertLessEqual(
            (trace.points[-1].x**2 + trace.points[-1].y**2) ** 0.5,
            4.0,
        )

    def test_server_reference_planet_is_first_terminal_result(self) -> None:
        origin = Vec(0.0, 0.0)
        collision_point = Vec(0.4, 0.0)
        overlap_scene = Scene(
            (Planet(Vec(0.45, 0.0), 0.1, 0.0),),
            (collision_point,),
            Vec(100.0, 100.0),
            0.0,
        )

        trace = simulate(Launch(origin, 0.0, 10.0), overlap_scene)

        self.assertEqual((trace.terminal, trace.terminal_substep), ("planet", 1))


if __name__ == "__main__":
    unittest.main()
