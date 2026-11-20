import unittest
from unittest.mock import patch

from gravity import (
    GravityField,
    ImpactCluster,
    PlanetRegion,
    Point,
    spawn_band_ok,
    spawn_potential,
)


class HandoutGravityTests(unittest.TestCase):
    def test_Given_point_inside_planet_When_potential_is_computed_Then_potential_is_zero(self):
        planets = ((0.0, 0.0, 10.0, 100.0),)
        self.assertEqual(spawn_potential(planets, Point(3.0, 4.0)), 0.0)

    def test_Given_spawn_band_spread_of_forty_When_checked_Then_band_passes_inclusively(self):
        planets = ((0.0, 0.0, 0.0, 2400.0),)
        spawns = (Point(30.0, 0.0), Point(60.0, 0.0))
        self.assertTrue(spawn_band_ok(planets, spawns))

    def test_Given_spawn_band_spread_over_tolerance_When_checked_Then_band_fails(self):
        planets = ((0.0, 0.0, 0.0, 2400.0),)
        spawns = (Point(30.0, 0.0), Point(2400.0 / 38.0, 0.0))
        self.assertFalse(spawn_band_ok(planets, spawns, tolerance=1.0))

    def test_Given_spawn_inside_planet_clearance_When_checked_Then_band_fails(self):
        planets = ((0.0, 0.0, 10.0, 100.0),)
        self.assertFalse(spawn_band_ok(planets, (Point(13.0, 0.0), Point(100.0, 0.0))))

    def test_Given_zero_speed_drop_When_observed_Then_one_cell_mean_sample_is_recorded(self):
        field = GravityField()
        origin = Point(125.0, 245.0)
        field.acceleration_cache[(1, 2)] = (0.0, 0.0, 0.0)
        field.residual_cache[(1, 2)] = (0.0, 0.0, 0.0)

        field.observe_drop_acceleration(origin, Point(0.4, -0.2))

        cell = field.cells[(1, 2)]
        self.assertEqual(field.samples, 1)
        self.assertEqual(cell.count, 1)
        self.assertEqual((cell.mean_ax, cell.mean_ay), (0.4, -0.2))
        self.assertEqual(cell.path_ids, set())
        self.assertFalse(field.acceleration_cache)
        self.assertFalse(field.residual_cache)
        self.assertEqual(field.paths_seen, 0)

    def test_Given_handout_spawn_filter_enabled_When_regions_are_requested_Then_near_spawn_region_is_removed(self):
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(100.0, 100.0, 30.0, 2700.0, hits=2))
        spawn = Point(133.0, 100.0)
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "handout", "NW_HANDOUT_SPAWN": "1"}):
            regions = field.planet_regions(spawn_points=(spawn,))
        self.assertEqual(regions, ())

    def test_Given_handout_spawn_filter_disabled_When_cached_regions_are_requested_Then_region_is_unchanged(self):
        field = GravityField()
        region = PlanetRegion(100.0, 100.0, 2, 3, False, radius=30.0)
        field._cached_planets = (region,)
        spawn = Point(500.0, 500.0)
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "handout", "NW_HANDOUT_SPAWN": "0"}):
            regions = field.planet_regions(spawn_points=(spawn,))
        self.assertEqual(regions, (region,))


if __name__ == "__main__":
    unittest.main()
