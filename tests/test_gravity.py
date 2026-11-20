import math
import unittest
from unittest.mock import patch

from gravity import (
    MAX_ACCELERATION,
    AccelerationCell,
    GravityField,
    ImpactCluster,
    PlanetRegion,
    Point,
)


class GravityDataTests(unittest.TestCase):
    def test_point_and_planet_region_are_immutable_records(self):
        point = Point(1.5, -2.0)
        region = PlanetRegion(10.0, 20.0, 2, 3, False)
        self.assertEqual((point.x, point.y), (1.5, -2.0))
        self.assertEqual((region.mass, region.radius, region.contacts, region.hits), (2000.0, 30.0, (), 0))
        with self.assertRaises((AttributeError, TypeError)):
            point.x = 4.0

    def test_impact_cluster_and_acceleration_cell_records(self):
        cluster = ImpactCluster(10.0, 20.0, 30.0, 2700.0)
        self.assertEqual((cluster.contacts, cluster.pre_points, cluster.normals, cluster.hits), ([], [], [], 0))
        cell = AccelerationCell()
        cell.add(Point(10.0, 20.0), Point(2.0, -1.0))
        cell.add(Point(14.0, 24.0), Point(4.0, 1.0))
        self.assertEqual(cell.count, 2)
        self.assertEqual((cell.mean_ax, cell.mean_ay), (3.0, 0.0))
        self.assertEqual(cell.position, Point(12.0, 22.0))
        self.assertGreaterEqual(cell.consistency, 0.0)
        self.assertLessEqual(cell.consistency, 1.0)


class GravityFieldTests(unittest.TestCase):
    @staticmethod
    def orbit_path(center=Point(500.0, 500.0), radius=75.0, frames=120):
        mass = radius**3 / 10.0
        speed = math.sqrt(mass / radius)
        points = []
        x, y = center.x + radius, center.y
        vx, vy = 0.0, speed
        dt = 0.04
        for _ in range(frames):
            points.append(Point(x, y))
            dx, dy = center.x - x, center.y - y
            d2 = max(dx * dx + dy * dy, radius * radius)
            ax, ay = dx * mass / d2**1.5, dy * mass / d2**1.5
            vx += ax * dt
            vy += ay * dt
            x += vx * dt
            y += vy * dt
        return tuple(points)

    def test_observe_curved_flight_records_samples_cells_and_paths(self):
        field = GravityField()
        path = self.orbit_path()
        observed = field.observe_path(path, angle=270.0, speed=math.sqrt(75.0**2 / 10.0))
        self.assertGreater(observed, 0)
        self.assertEqual(field.samples, observed)
        self.assertEqual(field.paths_seen, 1)
        self.assertTrue(field.cells)
        self.assertTrue(any(cell.path_ids == {0} for cell in field.cells.values()))
        self.assertEqual(field.observe_path(path, angle=270.0, speed=math.sqrt(75.0**2 / 10.0)), observed)
        self.assertEqual(field.paths_seen, 2)

    def test_short_and_degenerate_paths_are_safe(self):
        field = GravityField()
        for path in ((), (Point(1.0, 1.0),), (Point(1.0, 1.0), Point(1.0, 1.0))):
            self.assertGreaterEqual(field.observe_path(path, angle=0.0, speed=1.0), 0)
        self.assertEqual(field.paths_seen, 3)
        self.assertTrue(all(math.isfinite(v) for cell in field.cells.values() for v in (cell.mean_ax, cell.mean_ay)))

    def test_linear_flight_records_free_space_without_false_acceleration(self):
        field = GravityField()
        path = tuple(Point(100.0 + i * 10.0, 100.0) for i in range(6))
        field.observe_path(path, angle=0.0, speed=10.0)
        self.assertGreater(field.samples, 0)
        self.assertTrue(all(math.hypot(cell.mean_ax, cell.mean_ay) < 1e-9 for cell in field.cells.values()))
        self.assertTrue(field.free_space)

    def test_terminal_impact_updates_cluster_and_region(self):
        field = GravityField()
        path = tuple(Point(x, 400.0) for x in (400.0, 420.0, 440.0, 460.0, 480.0, 490.0))
        field.observe_path(path, angle=0.0, speed=20.0)
        self.assertTrue(field.impact_clusters)
        cluster = field.impact_clusters[0]
        self.assertEqual(cluster.hits, 1)
        self.assertEqual(cluster.contacts[-1], path[-1])
        regions = field.planet_regions()
        self.assertTrue(regions)
        self.assertAlmostEqual(regions[0].mass, regions[0].radius**3 / 10.0)

    def test_acceleration_evaluation_is_finite_bounded_and_deterministic(self):
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(500.0, 500.0, 30.0, 30.0**3 / 10.0, hits=2))
        first = field.acceleration_at(Point(560.0, 500.0))
        second = field.acceleration_at(Point(560.0, 500.0))
        self.assertEqual(first, second)
        self.assertTrue(all(math.isfinite(value) for value in first))
        self.assertLess(first[0], 0.0)
        self.assertGreaterEqual(first[2], 0.0)
        self.assertLessEqual(first[2], 1.0)
        self.assertEqual(field.analytic_at_xy(560.0, 500.0), (-0.75, 0.0))

    def test_planet_tuple_scales_weak_inferred_gravity_but_preserves_supported_geometry(self):
        field = GravityField()
        with patch.object(
            GravityField,
            "planet_regions",
            return_value=(
                PlanetRegion(100.0, 100.0, 2, 3, False, mass=1000.0, radius=20.0),
                PlanetRegion(200.0, 100.0, 4, 8, False, mass=1000.0, radius=20.0, hits=2),
            ),
        ):
            with patch.dict("os.environ", {"NW_HIDDEN_ACCURACY": "1"}):
                experimental_planets = field.planet_tuple()
            field._planet_tuple = None
            with patch.dict("os.environ", {"NW_HIDDEN_ACCURACY": "0"}):
                default_planets = field.planet_tuple()

        self.assertEqual(experimental_planets, ((100.0, 100.0, 400.0, 500.0), (200.0, 100.0, 400.0, 1000.0)))
        self.assertEqual(default_planets, ((100.0, 100.0, 400.0, 1000.0), (200.0, 100.0, 400.0, 1000.0)))

    def test_acceleration_includes_residual_and_confidence_tracks_coverage(self):
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(500.0, 500.0, 30.0, 2700.0, hits=2))
        analytic = field.analytic_at_xy(560.0, 500.0)
        with patch.object(GravityField, "residual_at_xy", return_value=(25.0, -17.0, 0.0)):
            ax, ay, confidence_without_observations = field._estimate_at_xy(560.0, 500.0)
        self.assertEqual((ax, ay), (analytic[0] + 25.0, analytic[1] - 17.0))
        with patch.object(GravityField, "residual_at_xy", return_value=(-90.0, 60.0, 0.75)):
            ax_with_coverage, ay_with_coverage, confidence_with_observations = field._estimate_at_xy(560.0, 500.0)
        self.assertEqual((ax_with_coverage, ay_with_coverage), (analytic[0] - 90.0, analytic[1] + 60.0))
        self.assertGreater(confidence_with_observations, confidence_without_observations)
        self.assertLessEqual(confidence_with_observations, 1.0)

    def test_acceleration_sample_clamping_drops_excessive_curvature(self):
        field = GravityField()
        path = (Point(100.0, 100.0), Point(100.0, 100.0))
        field.observe_path(path, angle=0.0, speed=MAX_ACCELERATION + 1.0)
        self.assertEqual(field.samples, 0)
        self.assertGreater(field.dropped, 0)

    def test_Given_cached_field_When_drop_acceleration_is_observed_Then_local_estimate_cache_is_invalidated(self):
        field = GravityField()
        field.acceleration_cache[(5, 5)] = (1.0, 2.0, 0.5)
        field.residual_cache[(5, 5)] = (1.0, 2.0, 0.5)

        field.observe_drop_acceleration(Point(110.0, 110.0), Point(0.2, 0.3))

        self.assertNotIn((5, 5), field.acceleration_cache)
        self.assertNotIn((5, 5), field.residual_cache)

    def test_clear_resets_learned_and_cached_state(self):
        field = GravityField()
        field.observe_path(self.orbit_path(), angle=270.0, speed=math.sqrt(75.0**2 / 10.0))
        field.acceleration_at(Point(500.0, 600.0))
        field.clear()
        self.assertEqual((field.samples, field.paths_seen, field.dropped), (0, 0, 0))
        self.assertFalse(field.cells)
        self.assertFalse(field.impact_clusters)
        self.assertFalse(field.free_space)
        self.assertFalse(field.acceleration_cache)
        self.assertFalse(field.residual_cache)
        self.assertFalse(field._residual_cells)
        self.assertIsNone(field._cached_planets)
        self.assertIsNone(field._planet_tuple)
        self.assertEqual(field.planet_regions(), ())


if __name__ == "__main__":
    unittest.main()
