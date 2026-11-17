import ctypes
import math
import unittest

import strategy


GRID_WIDTH = 290
GRID_HEIGHT = 208
GRID_CELLS = GRID_WIDTH * GRID_HEIGHT


class InformedGridSimdBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = strategy._FASTSIM
        if cls.lib is None:
            raise unittest.SkipTest("native fastsim library is unavailable")
        cls.scalar = cls.lib.ensure_informed_grid_scalar_reference
        cls.snapshot = cls.lib.ensure_informed_grid_snapshot
        cls.builder = getattr(cls.lib, "ensure_informed_grid_snapshot_avx512", None)
        cls.avx512_supported = getattr(cls.lib, "informed_grid_avx512_supported", None)
        cls.get_calls = getattr(cls.lib, "get_informed_grid_simd_builder_calls", None)
        cls.reset_calls = getattr(cls.lib, "reset_informed_grid_simd_builder_calls", None)
        cls.eval_grid = cls.lib.eval_informed_batch
        cls.builder.restype = ctypes.c_int
        cls.get_calls.restype = ctypes.c_ulonglong
        cls.reset_calls.restype = None
        cls.get_rebuilds = cls.lib.get_informed_grid_rebuild_calls
        cls.get_rebuilds.restype = ctypes.c_ulonglong
        cls.reset_rebuilds = cls.lib.reset_informed_grid_rebuild_calls
        cls.reset_rebuilds.restype = None
        cls.avx512_supported.restype = ctypes.c_int
        double_pointer = ctypes.POINTER(ctypes.c_double)
        cls.eval_grid.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_int,
            double_pointer, double_pointer, double_pointer, double_pointer, double_pointer,
            ctypes.c_int, double_pointer, double_pointer, ctypes.c_int, ctypes.c_int,
            double_pointer, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(strategy._CEvalResult),
        ]
        cls.eval_grid.restype = None
        cls.fesetround = ctypes.CDLL(None).fesetround
        cls.fesetround.argtypes = [ctypes.c_int]
        cls.fesetround.restype = ctypes.c_int

    def _require_builder_api(self) -> None:
        self.assertIsNotNone(
            self.builder,
            "native SIMD builder API ensure_informed_grid_snapshot_avx512 is required",
        )
        self.assertIsNotNone(
            self.get_calls,
            "native SIMD-builder counter get_informed_grid_simd_builder_calls is required",
        )
        self.assertIsNotNone(
            self.reset_calls,
            "native SIMD-builder counter reset_informed_grid_simd_builder_calls is required",
        )
        self.assertIsNotNone(
            self.avx512_supported,
            "native informed_grid_avx512_supported runtime probe is required",
        )

    @staticmethod
    def _arrays(planets: tuple[tuple[float, float, float, float], ...]):
        count = max(1, len(planets))
        doubles = ctypes.c_double * count
        px = doubles(*(planet[0] for planet in planets))
        py = doubles(*(planet[1] for planet in planets))
        radii = doubles(*(planet[2] for planet in planets))
        masses = doubles(*(planet[3] for planet in planets))
        floats = ctypes.c_float * GRID_CELLS
        masks = ctypes.c_ulonglong * GRID_CELLS
        return px, py, radii, masses, floats(), floats(), masks(), masks()

    def _run_builder(self, mode: int, planets: tuple[tuple[float, float, float, float], ...]):
        self._require_builder_api()
        px, py, radii, masses, ax, ay, close, flyby = self._arrays(planets)
        dispatched = self.builder(
            mode, len(planets), px, py, radii, masses, ax, ay, close, flyby,
        )
        return dispatched, (bytes(ax), bytes(ay), tuple(close), tuple(flyby))

    def _run_scalar(self, planets: tuple[tuple[float, float, float, float], ...]):
        px, py, radii, masses, ax, ay, close, flyby = self._arrays(planets)
        self.scalar(len(planets), px, py, radii, masses, ax, ay, close, flyby)
        return bytes(ax), bytes(ay), tuple(close), tuple(flyby)

    def _run_normal_grid_evaluation(self, planets: tuple[tuple[float, float, float, float], ...]) -> None:
        count = max(1, len(planets))
        doubles = ctypes.c_double * count
        px = doubles(*(planet[0] for planet in planets))
        py = doubles(*(planet[1] for planet in planets))
        radii = doubles(*(planet[2] for planet in planets))
        radii_sq = doubles(*(planet[2] * planet[2] for planet in planets))
        masses = doubles(*(planet[3] for planet in planets))
        enemies_x = (ctypes.c_double * 1)(1800.0)
        enemies_y = (ctypes.c_double * 1)(900.0)
        angles = (ctypes.c_double * 8)(*(index * 7.0 for index in range(8)))
        results = (strategy._CEvalResult * 8)()
        self.eval_grid(
            100.0, 100.0, len(planets), px, py, radii, radii_sq, masses,
            1, enemies_x, enemies_y, -1, 8, angles, 15.0, 0.25, 1.0, 0, 1, results,
        )

    @staticmethod
    def _planets(count: int) -> tuple[tuple[float, float, float, float], ...]:
        positions = (
            (289.5, 0.5), (290.5, 1.5), (579.5, 207.5), (580.5, 206.5),
            (144.5, 103.5), (870.5, 104.5), (1450.5, 52.5), (1884.5, 1059.5),
        )
        return tuple(
            (positions[i % len(positions)][0], positions[i % len(positions)][1],
             3.0 + (i % 7) * 4.0, 1000.0 + i * 37.0)
            for i in range(count)
        )

    def test_builder_matches_scalar_for_requested_planet_counts_and_all_cells(self) -> None:
        """Given real planet counts, When building, Then every output byte and mask agrees."""
        self._require_builder_api()
        for count in (0, 1, 3, 24, 64):
            with self.subTest(real_planets=count):
                planets = self._planets(count)
                dispatched, output = self._run_builder(0, planets)
                self.assertEqual(output, self._run_scalar(planets))
                self.assertIn(dispatched, (0, 1))

    def test_builder_masks_include_real_planets_only(self) -> None:
        """Given 64 real planets, When building, Then no padding bit contributes."""
        self._require_builder_api()
        planets = self._planets(64)
        _, simd = self._run_builder(0, planets)
        scalar = self._run_scalar(planets)
        self.assertEqual(simd[2:], scalar[2:])
        self.assertTrue(any(mask & (1 << 63) for mask in simd[2]))

    def test_builder_counter_tracks_actual_dispatch_only(self) -> None:
        """Given a fresh physical scene, When selected, Then only real SIMD calls increment the counter."""
        self._require_builder_api()
        planets = self._planets(3)
        self._run_scalar(planets)
        self.reset_calls()
        dispatched, selected = self._run_builder(7, planets)
        self.assertEqual(self.get_calls(), dispatched)
        self.assertEqual(selected, self._run_scalar(planets))

    def test_unsupported_avx512_selection_falls_back_without_builder_calls(self) -> None:
        """Given unsupported AVX-512, When selected, Then fallback occurs without target calls."""
        self._require_builder_api()
        self.reset_calls()
        if self.avx512_supported() != 0:
            self.skipTest("host supports AVX-512; unsupported fallback is not applicable")
        planets = self._planets(3)
        px, py, radii, masses, ax, ay, close, flyby = self._arrays(planets)
        dispatched = self.builder(0, len(planets), px, py, radii, masses, ax, ay, close, flyby)
        self.assertEqual(dispatched, 0)
        self.assertEqual(self.get_calls(), 0)
        self.assertEqual((bytes(ax), bytes(ay), tuple(close), tuple(flyby)), self._run_scalar(planets))

    def test_cache_reuse_is_independent_of_mode_and_cap_matches_64_planets(self) -> None:
        """Given repeated physical inputs, When mode changes or count exceeds cap, Then cache/output are stable."""
        self._require_builder_api()
        planets = self._planets(64)
        _, first = self._run_builder(0, planets)
        _, mode_changed = self._run_builder(1, planets)
        self.assertEqual(mode_changed, first)
        capped = self._planets(65)
        _, capped_output = self._run_builder(0, capped)
        self.assertEqual(capped_output, first)
        self.assertEqual(self._run_scalar(capped), self._run_scalar(planets))

    def test_boundary_cells_and_inclusive_envelope_edges_match_reference(self) -> None:
        """Given exact grid and envelope boundaries, When building, Then every snapshot byte agrees."""
        self._require_builder_api()
        planets = (
            (-400.0, -400.0, 2.0, 1000.0),
            (1000.0, 500.0, 10.0, 1400.0),
        )
        _, selected = self._run_builder(0, planets)
        self.assertEqual(selected, self._run_scalar(planets))
        close_masks, flyby_masks = selected[2], selected[3]
        cell = lambda x, y: (int((y + 500.0) / 10.0) * GRID_WIDTH) + int((x + 500.0) / 10.0)
        close_edge = cell(-370.0, -400.0)
        outside_close_edge = cell(-360.0, -400.0)
        flyby_edge = cell(1100.0, 500.0)
        outside_flyby_edge = cell(1110.0, 500.0)
        self.assertTrue(close_masks[close_edge] & 1)
        self.assertTrue(flyby_masks[close_edge] & 1)
        self.assertFalse(close_masks[outside_close_edge] & 1)
        self.assertTrue(flyby_masks[outside_close_edge] & 1)
        self.assertTrue(flyby_masks[flyby_edge] & 2)
        self.assertFalse(flyby_masks[outside_flyby_edge] & 2)

    def test_nonfinite_geometry_falls_back_to_scalar_snapshot(self) -> None:
        """Given a nonfinite planet position, When selected, Then scalar bytes return with no SIMD call."""
        self._require_builder_api()
        planets = ((math.nan, 123.0, 4.0, 900.0),)
        self._run_scalar(self._planets(1))
        self.reset_calls()
        dispatched, selected = self._run_builder(0, planets)
        expected = self._run_scalar(planets)
        self.assertEqual(dispatched, 0)
        self.assertEqual(self.get_calls(), 0)
        self.assertEqual(selected, expected)

    def test_normal_evaluator_builds_once_then_reuses_mode_independent_cache(self) -> None:
        """Given an eligible scene, When normal grid evaluation runs, Then it builds once and reuses across modes."""
        self._require_builder_api()
        planets = self._planets(3)
        self._run_scalar(planets)
        self.reset_calls()
        self.reset_rebuilds()
        self._run_normal_grid_evaluation(planets)
        dispatched = int(self.avx512_supported() != 0)
        self.assertEqual(self.get_calls(), dispatched)
        self.assertEqual(self.get_rebuilds(), 1)

        arrays = self._arrays(planets)
        px, py, radii, masses, ax, ay, close, flyby = arrays
        before_calls = self.get_calls()
        before_rebuilds = self.get_rebuilds()
        self.builder(1, len(planets), px, py, radii, masses, ax, ay, close, flyby)
        self.builder(0, len(planets), px, py, radii, masses, ax, ay, close, flyby)
        self.assertEqual(self.get_calls(), before_calls)
        self.assertEqual(self.get_rebuilds(), before_rebuilds)
        self.assertEqual((bytes(ax), bytes(ay), tuple(close), tuple(flyby)), self._run_scalar(planets))

    def test_non_nearest_rounding_uses_scalar_snapshot_and_restores_environment(self) -> None:
        """Given upward rounding, When the snapshot API builds, Then scalar fallback runs without SIMD calls."""
        self._require_builder_api()
        planets = self._planets(5)
        self._run_scalar(planets)
        self.reset_calls()
        self.reset_rebuilds()
        self.assertEqual(self.fesetround(0x800), 0)
        try:
            dispatched, actual = self._run_builder(0, planets)
            expected = self._run_scalar(planets)
            self.assertEqual(dispatched, 0)
            self.assertEqual(self.get_calls(), 0)
            self.assertEqual(actual, expected)
        finally:
            self.assertEqual(self.fesetround(0), 0)


if __name__ == "__main__":
    unittest.main()
