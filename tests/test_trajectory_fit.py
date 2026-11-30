from __future__ import annotations

import math
import unittest
from unittest.mock import patch

from gravity import GravityField, ImpactCluster, Point
from tests.server_reference import Launch, Scene, Vec, simulate
from tests.server_reference import Planet as ReferencePlanet
from trajectory_fit import (
    FitResult,
    PlanetFit,
    TrajectoryObservation,
    _fit_window,
    _window_loss,
    fit_planets_to_trajectories,
)


class TrajectoryFitTests(unittest.TestCase):
    def test_fit_resolves_center_shift_smaller_than_coarse_search_step(self) -> None:
        true_planet = ReferencePlanet(Vec(206.0, 50.0), 30.0, 2_700.0)
        scene = Scene((true_planet,), (), Vec(2_000.0, 2_000.0), 500.0)
        observations = tuple(
            TrajectoryObservation(
                tuple(Point(p.x, p.y) for p in simulate(Launch(Vec(0.0, y), 0.0, 10.0), scene).points[:21]),
                0.0,
                10.0,
            )
            for y in (5.0, 95.0, 110.0)
        )

        result = fit_planets_to_trajectories(observations, (PlanetFit(200.0, 50.0, 30.0, 2_700.0),))

        self.assertLess(math.hypot(result.planets[0].x - 206.0, result.planets[0].y - 50.0), 1.0)

    def test_long_trace_uses_late_curvature_instead_of_launch_prefix(self) -> None:
        path = tuple(Point(float(i), float(max(0, i - 110) ** 2)) for i in range(128))
        window = _fit_window(TrajectoryObservation(path, 0.0, 1.0))

        self.assertGreater(window.focus.x, 110.0)
        self.assertGreater(window.path[-1].x, 110.0)

    def test_fractional_terminal_is_not_a_full_frame_sample(self) -> None:
        path = (Point(0.0, 0.0), Point(10.0, 0.0), Point(20.0, 0.0), Point(21.0, 0.0))
        observation = TrajectoryObservation(path, 0.0, 10.0, terminal_sample=True)

        self.assertAlmostEqual(_window_loss(_fit_window(observation), ()), 0.0)

    def test_rejects_fit_that_hurts_newest_independent_trace(self) -> None:
        initial = PlanetFit(200.0, 0.0, 30.0, 2_700.0)
        training_planet = ReferencePlanet(Vec(212.0, 0.0), 30.0, 2_700.0)
        held_out_planet = ReferencePlanet(Vec(initial.x, initial.y), initial.radius, initial.mass)
        observations: list[TrajectoryObservation] = []
        for y, planet in ((15.0, training_planet), (35.0, training_planet), (55.0, held_out_planet)):
            trace = simulate(
                Launch(Vec(-100.0, y), 0.0, 10.0),
                Scene((planet,), (), Vec(2_000.0, 2_000.0), 500.0),
            )
            observations.append(TrajectoryObservation(tuple(Point(p.x, p.y) for p in trace.points[:21]), 0.0, 10.0))

        result = fit_planets_to_trajectories(tuple(observations), (initial,))

        self.assertEqual(result.planets, (initial,))

    def test_position_fit_improves_perturbed_planet_model(self) -> None:
        # Given a server-generated curved path and a perturbed planet, When fitting positions, Then the model moves closer with lower loss.
        true_planet = ReferencePlanet(Vec(200.0, 100.0), 30.0, 2_700.0)
        trace = simulate(
            Launch(Vec(-200.0, 100.0), 20.0, 10.0),
            Scene((true_planet,), (), Vec(2_000.0, 2_000.0), 500.0),
        )
        observation = TrajectoryObservation(
            tuple(Point(point.x, point.y) for point in trace.points[:81]),
            20.0,
            10.0,
        )
        initial = PlanetFit(188.0, 107.0, 30.0, 2_700.0)

        result = fit_planets_to_trajectories((observation,), (initial,))

        self.assertLess(result.final_loss, result.initial_loss * 0.98)
        fitted = result.planets[0]
        self.assertLess(math.hypot(fitted.x - 200.0, fitted.y - 100.0), math.hypot(initial.x - 200.0, initial.y - 100.0))
        self.assertAlmostEqual(fitted.mass, fitted.radius**3 / 10.0)

    def test_gravity_field_applies_periodic_fit_and_clears_observations(self) -> None:
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(100.0, 100.0, 30.0, 2_700.0, hits=2))
        observation = TrajectoryObservation(
            (Point(-100.0, 0.0), Point(-99.0, 0.0), Point(-98.0, 0.0), Point(-97.0, 0.0)),
            0.0,
            10.0,
        )
        fitted = PlanetFit(112.0, 100.0, 30.0, 2_700.0)

        with (
            patch.dict("os.environ", {}, clear=True),
            patch("trajectory_fit.fit_planets_to_trajectories", return_value=FitResult((fitted,), 5.0, 2.0, 1)) as fit,
        ):
            for _ in range(4):
                field.observe_path(observation.path, (), observation.angle, observation.speed)

        self.assertEqual(fit.call_count, 1)
        self.assertEqual(field.impact_clusters[0].center_x, 112.0)
        field.clear()
        self.assertEqual(field.trajectory_observations, ())

    def test_trajectory_fit_waits_for_four_completed_paths(self) -> None:
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(100.0, 100.0, 30.0, 2_700.0, hits=2))
        path = (Point(-100.0, 0.0), Point(-99.0, 0.0), Point(-98.0, 0.0), Point(-97.0, 0.0))

        with (
            patch.dict("os.environ", {}, clear=True),
            patch("trajectory_fit.fit_planets_to_trajectories") as fit,
        ):
            for _ in range(3):
                field.observe_path(path, (), 0.0, 10.0)

        fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
