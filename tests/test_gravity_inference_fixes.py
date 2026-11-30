import unittest
from unittest.mock import patch

from gravity import AccelerationCell, GravityField, ImpactCluster, Point, PlanetRegion


class GravityInferenceFixTests(unittest.TestCase):
    def test_bent_path_impact_merges_with_known_planet(self) -> None:
        field = GravityField()
        contact = Point(470.0, 500.0)
        cluster = ImpactCluster(500.0, 500.0, 30.0, 2700.0, contacts=[contact] * 8, hits=8)
        field.impact_clusters.append(cluster)

        with patch.object(GravityField, "_merge_overlapping_clusters"):
            field.observe_path((Point(440.0, 490.0), Point(460.0, 500.0), contact), angle=180.0, speed=20.0)

        self.assertEqual(cluster.hits, 9)

    def test_weak_inferred_regions_do_not_become_full_size_obstacles(self):
        field = GravityField()
        region = PlanetRegion(500.0, 500.0, 1, 1, False, radius=30.0, hits=0)
        with patch.object(GravityField, "planet_regions", return_value=(region,)):
            with patch.dict("os.environ", {"NW_HIDDEN_ACCURACY": "1"}):
                self.assertEqual(field.obstacles(), ())

    def test_surviving_flyby_does_not_cap_inferred_radius(self):
        field = GravityField()
        field.impact_clusters.append(ImpactCluster(500.0, 500.0, 30.0, 2700.0, hits=3))
        field._record_free_point(525.0, 500.0)
        region = field.planet_regions()[0]
        self.assertEqual(region.radius, 30.0)

    def test_impact_fallback_uses_last_incoming_segment_not_launch_angle(self):
        field = GravityField()
        path = (Point(400.0, 400.0), Point(420.0, 400.0), Point(440.0, 410.0), Point(450.0, 430.0))
        field.observe_path(path, angle=0.0, speed=20.0)
        cluster = field.impact_clusters[0]
        center_dx = cluster.center_x - path[-1].x
        center_dy = cluster.center_y - path[-1].y
        incoming_dx = path[-1].x - path[-2].x
        incoming_dy = path[-1].y - path[-2].y
        self.assertGreater(center_dx * incoming_dx + center_dy * incoming_dy, 0.0)
        self.assertGreater(center_dy, center_dx)

    def test_ray_votes_require_distinct_path_pairs(self):
        field = GravityField()
        for position, acceleration in (
            (Point(400.0, 400.0), Point(0.12, 0.12)),
            (Point(600.0, 400.0), Point(-0.12, 0.12)),
            (Point(400.0, 600.0), Point(0.12, -0.12)),
            (Point(600.0, 600.0), Point(-0.12, -0.12)),
        ):
            cell = AccelerationCell()
            cell.add(position, acceleration)
            cell.path_ids.update((1, 2))
            field.cells[(int(position.x), int(position.y))] = cell
        with patch.object(GravityField, "max_clear_radius", return_value=41.0):
            self.assertEqual(field.planet_regions(), ())


if __name__ == "__main__":
    unittest.main()
