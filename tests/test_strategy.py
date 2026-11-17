from __future__ import annotations

import math
import struct
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

from gravity import GravityField, Point
import strategy
from strategy import AimContext, Planet, ShotPlan


class FastSimLoaderTests(unittest.TestCase):
    def test_load_fastsim_loads_original_cache_before_compiler_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            flags = ("-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-lm")
            digest = strategy.hashlib.sha256(
                (strategy._C_SOURCE + "\0" + "\0".join(flags)).encode("utf-8")
            ).hexdigest()[:16]
            cache_path = Path(temp_dir) / f"nwbot_fastsim_{digest}.so"
            cache_path.touch()
            loaded = object()

            with (
                patch.object(strategy.tempfile, "gettempdir", return_value=temp_dir),
                patch.object(strategy.ctypes, "CDLL", return_value=loaded) as cdll,
                patch.object(strategy.shutil, "which") as compiler_lookup,
            ):
                result = strategy._load_fastsim()

        self.assertIs(result, loaded)
        cdll.assert_called_once_with(str(cache_path))
        compiler_lookup.assert_not_called()

    def test_load_fastsim_cache_path_uses_source_and_original_flags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            flags = ("-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-lm")
            digest = strategy.hashlib.sha256(
                (strategy._C_SOURCE + "\0" + "\0".join(flags)).encode("utf-8")
            ).hexdigest()[:16]
            cache_path = Path(temp_dir) / f"nwbot_fastsim_{digest}.so"
            cache_path.touch()
            with (
                patch.object(strategy.tempfile, "gettempdir", return_value=temp_dir),
                patch.object(strategy.ctypes, "CDLL", return_value="loaded") as cdll,
            ):
                result = strategy._load_fastsim()

        self.assertEqual(result, "loaded")
        cdll.assert_called_once_with(str(cache_path))

    def test_load_fastsim_compiles_with_original_flags_and_cleans_pid_temps(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            flags = ("-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-lm")
            digest = strategy.hashlib.sha256(
                (strategy._C_SOURCE + "\0" + "\0".join(flags)).encode("utf-8")
            ).hexdigest()[:16]
            cache_path = Path(temp_dir) / f"nwbot_fastsim_{digest}.so"
            pid = strategy.os.getpid()
            c_path = Path(temp_dir) / f"nwbot_fastsim_{digest}_{pid}.c"
            tmp_so = Path(temp_dir) / f"nwbot_fastsim_{digest}_{pid}.so"
            calls: list[list[str]] = []

            def compile_source(command: list[str], **_kwargs: object) -> unittest.mock.Mock:
                calls.append(command)
                Path(command[command.index("-o") + 1]).touch()
                return unittest.mock.Mock(returncode=0)

            with (
                patch.object(strategy.tempfile, "gettempdir", return_value=temp_dir),
                patch.object(strategy.shutil, "which", side_effect=("/usr/bin/gcc", None)),
                patch.object(strategy.subprocess, "run", side_effect=compile_source),
                patch.object(strategy.ctypes, "CDLL", return_value="loaded") as cdll,
            ):
                result = strategy._load_fastsim()

            self.assertEqual(result, "loaded")
            self.assertEqual(len(calls), 1)
            self.assertEqual(
                calls[0],
                ["/usr/bin/gcc", *flags[:-1], str(c_path), "-o", str(tmp_so), flags[-1]],
            )
            self.assertTrue(cache_path.is_file())
            self.assertFalse(c_path.exists())
            self.assertFalse(tmp_so.exists())
            cdll.assert_called_once_with(str(cache_path))

    def test_load_fastsim_failed_compile_retries_and_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            calls: list[list[str]] = []

            def fail_compile(command: list[str], **_kwargs: object) -> unittest.mock.Mock:
                calls.append(command)
                return unittest.mock.Mock(returncode=1)

            with (
                patch.object(strategy.tempfile, "gettempdir", return_value=temp_dir),
                patch.object(strategy.shutil, "which", side_effect=("/usr/bin/gcc", None)),
                patch.object(strategy.subprocess, "run", side_effect=fail_compile),
                patch.object(strategy.ctypes, "CDLL") as cdll,
            ):
                result = strategy._load_fastsim()

        self.assertIsNone(result)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertNotIn("check", calls[0])
        cdll.assert_not_called()

    def test_load_fastsim_returns_none_without_compiler_or_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch.object(strategy.tempfile, "gettempdir", return_value=temp_dir),
                patch.object(strategy.shutil, "which", return_value=None),
                patch.object(strategy.os.path, "isfile", return_value=False),
                patch.object(strategy.glob, "glob", return_value=[]),
                patch.object(strategy.subprocess, "run") as run,
                patch.object(strategy.ctypes, "CDLL") as cdll,
            ):
                result = strategy._load_fastsim()

        self.assertIsNone(result)
        run.assert_not_called()
        cdll.assert_not_called()


class StrategyTests(unittest.TestCase):
    @staticmethod
    def _reuse_argtypes() -> list[type]:
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        return [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                strategy.ctypes.c_int, strategy.ctypes.c_int,
                strategy.ctypes.POINTER(strategy._CEvalResult)]

    @staticmethod
    def _result_fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
        return (struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots)

    def test_identical_dt004_angles_reuse_one_scalar_result_only_when_safe(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.reset_identical_angle_reuse_calls()
        self.assertTrue(hasattr(fastsim, "reset_fused_single_eval_calls"))
        fastsim.reset_fused_single_eval_calls()
        fastsim.get_fused_single_eval_calls.restype = strategy.ctypes.c_ulonglong

        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angles = (strategy.ctypes.c_double * 2)(0.0, 0.0)
        params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                  enemy_x, enemy_y, -1, 2, angles, 15.0, 0.04, 100.0, 0, 0)
        actual = (strategy._CEvalResult * 2)()
        expected = (strategy._CEvalResult * 2)()

        fastsim.eval_informed_batch(*params, actual)
        fastsim.eval_informed_scalar(*params, expected)

        def result_bits(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                    struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                    result.target_index, result.slingshots, result.max_slingshots)

        self.assertEqual(tuple(map(result_bits, actual)), tuple(map(result_bits, expected)))
        self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 1)
        self.assertEqual(fastsim.get_fused_single_eval_calls(), 1)

        bypasses = (
            params[:15] + (0.25,) + params[16:],
            params[:17] + (1,) + params[18:],
            params[:18] + (1,) + params[19:],
            params[:12] + (1,) + params[13:],
            params[:11] + (0,) + params[12:],
        )
        for bypass in bypasses:
            with self.subTest(base_dt=bypass[15], min_slingshots=bypass[17], use_grid=bypass[18], n_angles=bypass[12]):
                fastsim.reset_identical_angle_reuse_calls()
                bypass_actual = (strategy._CEvalResult * 2)()
                bypass_expected = (strategy._CEvalResult * 2)()
                fastsim.eval_informed_batch(*bypass, bypass_actual)
                fastsim.eval_informed_scalar(*bypass, bypass_expected)
                self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 0)
                self.assertEqual(tuple(map(result_bits, bypass_actual)), tuple(map(result_bits, bypass_expected)))

        different_angles = (strategy.ctypes.c_double * 2)(0.0, math.nextafter(0.0, 1.0))
        distinct_params = params[:13] + (different_angles,) + params[14:]
        fastsim.reset_identical_angle_reuse_calls()
        distinct_actual = (strategy._CEvalResult * 2)()
        distinct_expected = (strategy._CEvalResult * 2)()
        fastsim.eval_informed_batch(*distinct_params, distinct_actual)
        fastsim.eval_informed_scalar(*distinct_params, distinct_expected)
        self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 0)
        self.assertEqual(tuple(map(result_bits, distinct_actual)), tuple(map(result_bits, distinct_expected)))

    def test_identical_angle_reuse_rejects_unsupported_horizon(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angles = (strategy.ctypes.c_double * 2)(0.0, 0.0)
        params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                  enemy_x, enemy_y, -1, 2, angles, 15.0, 0.04, 1999.0, 0, 0)

        fastsim.reset_identical_angle_reuse_calls()
        actual = (strategy._CEvalResult * 2)()
        fastsim.eval_informed_batch(*params, actual)

        self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 0)

    def test_identical_angle_reuse_real_planets_hit_miss_horizon_parity(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        argtypes = self._reuse_argtypes()
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        planet_x = (strategy.ctypes.c_double * 1)(200.0)
        planet_y = (strategy.ctypes.c_double * 1)(500.0)
        radius = (strategy.ctypes.c_double * 1)(20.0)
        radius_sq = (strategy.ctypes.c_double * 1)(400.0)
        mass = (strategy.ctypes.c_double * 1)(2000.0)
        angles = (strategy.ctypes.c_double * 2)(0.0, 0.0)

        for horizon in (100.0, 400.0, 1998.0):
            for enemy_y_value in (100.0, 150.0):
                with self.subTest(horizon=horizon, enemy_y=enemy_y_value):
                    enemy_x = (strategy.ctypes.c_double * 1)(150.0)
                    enemy_y = (strategy.ctypes.c_double * 1)(enemy_y_value)
                    params = (100.0, 100.0, 1, planet_x, planet_y, radius, radius_sq, mass,
                              1, enemy_x, enemy_y, -1, 2, angles, 15.0, 0.04, horizon, 0, 0)
                    actual = (strategy._CEvalResult * 2)()
                    expected = (strategy._CEvalResult * 2)()
                    fastsim.reset_identical_angle_reuse_calls()

                    fastsim.eval_informed_batch(*params, actual)
                    fastsim.eval_informed_scalar(*params, expected)

                    self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 1)
                    self.assertEqual(tuple(map(self._result_fields, actual)),
                                     tuple(map(self._result_fields, expected)))
                    if enemy_y_value == 100.0:
                        self.assertLessEqual(actual[0].miss, 4.0)
                    else:
                        self.assertGreater(actual[0].miss, 4.0)

    def test_identical_angle_reuse_bypasses_exact_input_mismatches(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_batch.argtypes = self._reuse_argtypes()
        fastsim.eval_informed_scalar.argtypes = self._reuse_argtypes()
        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        identical = (strategy.ctypes.c_double * 2)(0.0, 0.0)
        three_angles = (strategy.ctypes.c_double * 3)(0.0, 0.0, 0.0)
        base = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                enemy_x, enemy_y, -1, 2, identical, 15.0, 0.04, 100.0, 0, 0)
        signed_zero = (strategy.ctypes.c_double * 2)(0.0, -0.0)
        nonduplicate = (strategy.ctypes.c_double * 2)(0.0, 1.0)
        nan_angle = (strategy.ctypes.c_double * 2)(math.nan, math.nan)
        inf_angle = (strategy.ctypes.c_double * 2)(math.inf, math.inf)
        planet_x = (strategy.ctypes.c_double * 1)(200.0)
        planet_y = (strategy.ctypes.c_double * 1)(200.0)
        radius = (strategy.ctypes.c_double * 1)(10.0)
        radius_sq = (strategy.ctypes.c_double * 1)(100.0)
        mass = (strategy.ctypes.c_double * 1)(2000.0)
        planet_base = (100.0, 100.0, 1, planet_x, planet_y, radius, radius_sq, mass,
                       1, enemy_x, enemy_y, -1, 2, identical, 15.0, 0.04, 100.0, 0, 0)
        many = (strategy.ctypes.c_double * 65)(*([200.0] * 65))
        many_radius = (strategy.ctypes.c_double * 65)(*([10.0] * 65))
        many_radius_sq = (strategy.ctypes.c_double * 65)(*([100.0] * 65))
        many_mass = (strategy.ctypes.c_double * 65)(*([2000.0] * 65))
        cases = (
            ("signed-zero", base[:13] + (signed_zero,) + base[14:]),
            ("nan-angle", base[:13] + (nan_angle,) + base[14:]),
            ("inf-angle", base[:13] + (inf_angle,) + base[14:]),
            ("nonduplicate-angle", base[:13] + (nonduplicate,) + base[14:]),
            ("focus", base[:11] + (0,) + base[12:]),
            ("min-slingshots", base[:17] + (1,) + base[18:]),
            ("use-grid", base[:18] + (1,) + base[19:]),
            ("dt", base[:15] + (0.25,) + base[16:]),
            ("n-angles", base[:12] + (3, three_angles) + base[14:]),
            ("origin", (math.nan,) + base[1:]),
            ("origin-bounds", (2400.0,) + base[1:]),
            ("speed-zero", base[:14] + (0.0,) + base[15:]),
            ("speed-over", base[:14] + (50.1,) + base[15:]),
            ("speed-inf", base[:14] + (math.inf,) + base[15:]),
            ("horizon-zero", base[:16] + (0.0,) + base[17:]),
            ("horizon-over", base[:16] + (1999.0,) + base[17:]),
            ("horizon-inf", base[:16] + (math.inf,) + base[17:]),
            ("enemy-nonfinite", base[:9] + ((strategy.ctypes.c_double * 1)(math.inf),) + base[10:]),
            ("enemy-bounds", base[:9] + ((strategy.ctypes.c_double * 1)(2400.0),) + base[10:]),
            ("enemy-y-nonfinite", base[:10] + ((strategy.ctypes.c_double * 1)(math.inf),) + base[11:]),
            ("enemy-y-bounds", base[:10] + ((strategy.ctypes.c_double * 1)(1600.0),) + base[11:]),
            ("planet-x-bounds", planet_base[:3] + ((strategy.ctypes.c_double * 1)(2400.0),) + planet_base[4:]),
            ("planet-y-bounds", planet_base[:4] + ((strategy.ctypes.c_double * 1)(1600.0),) + planet_base[5:]),
            ("planet-x-nonfinite", planet_base[:3] + ((strategy.ctypes.c_double * 1)(math.inf),) + planet_base[4:]),
            ("planet-y-nonfinite", planet_base[:4] + ((strategy.ctypes.c_double * 1)(math.nan),) + planet_base[5:]),
            ("radius-zero", planet_base[:5] + ((strategy.ctypes.c_double * 1)(0.0),) + planet_base[6:]),
            ("radius-over", planet_base[:5] + ((strategy.ctypes.c_double * 1)(501.0),) + planet_base[6:]),
            ("radius-nan", planet_base[:5] + ((strategy.ctypes.c_double * 1)(math.nan),) + planet_base[6:]),
            ("radius-squared-mismatch", planet_base[:6] + ((strategy.ctypes.c_double * 1)(101.0),) + planet_base[7:]),
            ("radius-squared-nonfinite", planet_base[:6] + ((strategy.ctypes.c_double * 1)(math.inf),) + planet_base[7:]),
            ("mass-zero", planet_base[:7] + ((strategy.ctypes.c_double * 1)(0.0),) + planet_base[8:]),
            ("mass-inf", planet_base[:7] + ((strategy.ctypes.c_double * 1)(math.inf),) + planet_base[8:]),
            ("mass-nan", planet_base[:7] + ((strategy.ctypes.c_double * 1)(math.nan),) + planet_base[8:]),
            ("planet-count", base[:2] + (65, many, many, many_radius, many_radius_sq,
                                             many_mass) + base[8:]),
            ("enemy-count", base[:8] + (65, many, many) + base[11:]),
        )
        for label, params in cases:
            with self.subTest(case=label):
                fastsim.reset_identical_angle_reuse_calls()
                if label in ("signed-zero", "nonduplicate-angle") and hasattr(fastsim, "reset_pair_eval_calls"):
                    fastsim.reset_pair_eval_calls()
                actual = (strategy._CEvalResult * 3)()
                expected = (strategy._CEvalResult * 3)()
                fastsim.eval_informed_batch(*params, actual)
                fastsim.eval_informed_scalar(*params, expected)
                self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 0)
                if label in ("signed-zero", "nonduplicate-angle") and hasattr(fastsim, "get_pair_eval_calls"):
                    self.assertGreater(fastsim.get_pair_eval_calls(), 0)
                self.assertEqual(tuple((r.target_index, r.slingshots, r.max_slingshots) for r in actual),
                                 tuple((r.target_index, r.slingshots, r.max_slingshots) for r in expected))
                self.assertEqual(tuple(map(self._result_fields, actual)),
                                 tuple(map(self._result_fields, expected)))

    def test_identical_angle_reuse_rejects_nonfinite_scene(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        enemy_x = (strategy.ctypes.c_double * 1)(math.inf)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        empty = (strategy.ctypes.c_double * 1)(0.0)
        angles = (strategy.ctypes.c_double * 2)(0.0, 0.0)
        params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                  enemy_x, enemy_y, -1, 2, angles, 15.0, 0.04, 100.0, 0, 0)

        invalid_scenes = (
            params,
            params[:13] + ((strategy.ctypes.c_double * 2)(math.nan, math.nan),) + params[14:],
            (math.nan,) + params[1:],
        )
        for invalid in invalid_scenes:
            with self.subTest(origin=invalid[0], max_frames=invalid[16]):
                fastsim.reset_identical_angle_reuse_calls()
                actual = (strategy._CEvalResult * 2)()
                expected = (strategy._CEvalResult * 2)()
                fastsim.eval_informed_batch(*invalid, actual)
                fastsim.eval_informed_scalar(*invalid, expected)
                self.assertEqual(fastsim.get_identical_angle_reuse_calls(), 0)
                self.assertEqual(
                    tuple((struct.pack("=d", r.miss), struct.pack("=d", r.signed_miss),
                           struct.pack("=d", r.confidence), struct.pack("=d", r.flight_frames),
                           r.target_index, r.slingshots, r.max_slingshots) for r in actual),
                    tuple((struct.pack("=d", r.miss), struct.pack("=d", r.signed_miss),
                           struct.pack("=d", r.confidence), struct.pack("=d", r.flight_frames),
                           r.target_index, r.slingshots, r.max_slingshots) for r in expected),
                )

    def test_octet_dt004_specialization_dispatch_and_generic_fallback(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        has_avx512 = fastsim.gravity_octet_uses_avx512() != 0

        zero = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angles = (strategy.ctypes.c_double * 5)(0.0, 45.0, 90.0, 135.0, 180.0)
        params_by_dt = tuple(
            (100.0, 100.0, 0, zero, zero, zero, zero, zero, 1, enemy_x, enemy_y,
             -1, 5, angles, 40.0, dt, 100.0, 0, 0)
            for dt in (0.04, 0.10, 0.199999, 0.25)
        )

        def bits(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        for params in params_by_dt:
            actual = (strategy._CEvalResult * 5)()
            expected = (strategy._CEvalResult * 5)()
            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)
            self.assertEqual(tuple(map(bits, actual)), tuple(map(bits, expected)))

        for dt, params in zip((0.04, 0.10, 0.199999, 0.25), params_by_dt, strict=True):
            fastsim.reset_octet_dt004_calls()
            fastsim.eval_informed_batch(*params, (strategy._CEvalResult * 5)())
            self.assertEqual(fastsim.get_octet_dt004_calls(), 1 if dt == 0.04 and has_avx512 else 0)

    def test_fused_single_dt004_dispatch_is_limited_to_supported_inputs(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_batch.argtypes = self._reuse_argtypes()
        self.assertTrue(
            hasattr(fastsim, "reset_fused_single_eval_calls"),
            "native library must expose the fused-single evaluator counter",
        )
        fastsim.reset_fused_single_eval_calls()
        fastsim.get_fused_single_eval_calls.restype = strategy.ctypes.c_ulonglong

        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 2)(300.0, 120.0)
        enemy_y = (strategy.ctypes.c_double * 2)(170.0, 100.0)
        angle = (strategy.ctypes.c_double * 1)(0.0)
        ordinary = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 2,
                    enemy_x, enemy_y, -1, 1, angle, 15.0, 0.04, 1.0, 0, 0)

        actual = (strategy._CEvalResult * 1)()
        fastsim.eval_informed_batch(*ordinary, actual)
        self.assertEqual(fastsim.get_fused_single_eval_calls(), 1)

        focused = ordinary[:11] + (0,) + ordinary[12:16] + (3.0,) + ordinary[17:]
        fastsim.reset_fused_single_eval_calls()
        focused_result = (strategy._CEvalResult * 1)()
        fastsim.eval_informed_batch(*focused, focused_result)
        self.assertEqual(fastsim.get_fused_single_eval_calls(), 1)
        self.assertEqual(focused_result[0].target_index, 1)
        self.assertLessEqual(focused_result[0].miss, 4.0)

        nonfinite_angle = (strategy.ctypes.c_double * 1)(math.nan)
        nonfinite_enemy_x = (strategy.ctypes.c_double * 2)(math.inf, 120.0)
        unsupported = (
            ("focus-out-of-range", ordinary[:11] + (2,) + ordinary[12:]),
            ("other-timestep", ordinary[:15] + (0.25,) + ordinary[16:]),
            ("grid-enabled", ordinary[:18] + (1,) + ordinary[19:]),
            ("slingshots-required", ordinary[:17] + (1,) + ordinary[18:]),
            ("nonfinite-angle", ordinary[:13] + (nonfinite_angle,) + ordinary[14:]),
            ("nonfinite-origin", (math.nan,) + ordinary[1:]),
            ("nonfinite-enemy", ordinary[:9] + (nonfinite_enemy_x,) + ordinary[10:]),
        )
        for label, params in unsupported:
            with self.subTest(case=label):
                fastsim.reset_fused_single_eval_calls()
                fastsim.eval_informed_batch(*params, (strategy._CEvalResult * 1)())
                self.assertEqual(fastsim.get_fused_single_eval_calls(), 0)

        libc = strategy.ctypes.CDLL(None)
        set_rounding = getattr(libc, "fesetround", None)
        get_rounding = getattr(libc, "fegetround", None)
        if set_rounding is not None and get_rounding is not None:
            set_rounding.argtypes = [strategy.ctypes.c_int]
            set_rounding.restype = strategy.ctypes.c_int
            get_rounding.argtypes = []
            get_rounding.restype = strategy.ctypes.c_int
            original_rounding = get_rounding()
            if set_rounding(0x400) == 0:
                try:
                    fastsim.reset_fused_single_eval_calls()
                    fastsim.eval_informed_batch(*ordinary, (strategy._CEvalResult * 1)())
                    self.assertEqual(fastsim.get_fused_single_eval_calls(), 0)
                finally:
                    self.assertEqual(set_rounding(original_rounding), 0)
                    self.assertEqual(get_rounding(), original_rounding)

    def test_fused_single_matches_generic_scalar_for_ordinary_scenes(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        argtypes = self._reuse_argtypes()
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.eval_informed_scalar.restype = None

        def make_planets(
            count: int, *, crash: bool = False, returning: bool = False
        ) -> tuple[tuple[float, float, float, float], ...]:
            if crash:
                return ((115.0, 100.0, 5.0, 2000.0),)
            if returning:
                return ((90.0, 100.0, 1.0, 10000.0),)
            return tuple(
                (300.0 + index % 8 * 250.0, 350.0 + index // 8 * 100.0,
                 12.0 + index % 5, 900.0 + index * 17.0)
                for index in range(count)
            )

        enemies_x = (strategy.ctypes.c_double * 2)(300.0, 150.0)
        enemies_y = (strategy.ctypes.c_double * 2)(170.0, 100.0)
        cases: list[tuple[str, tuple[tuple[float, float, float, float], ...], float, float, int]] = []
        for planet_count in (0, 1, 3, 24, 64):
            for horizon in ((100.0, 400.0, 1998.0) if planet_count == 1 else (100.0,)):
                cases.append((f"planets-{planet_count}-horizon-{horizon}",
                              make_planets(planet_count), 0.0, horizon, -1))
        cases.extend((
            ("signed-negative-zero", make_planets(0), -0.0, 100.0, -1),
            ("miss", make_planets(0), 90.0, 100.0, 0),
            ("focus-index-nonclosest", make_planets(0), 0.0, 100.0, 0),
            ("planet-crash", make_planets(1, crash=True), 0.0, 100.0, -1),
            ("source-return", make_planets(1, returning=True), 0.0, 100.0, -1),
            # One .04 s step from (100, 100) at angle 0 and speed 15 reaches
            # (100.6, 100); this planet center is exactly .25 away vertically.
            ("one-step-exact-positive-radius-edge",
             ((100.6, 100.25, 0.25, 1e-300),), 0.0, 0.04, -1),
            ("one-step-just-outside-positive-radius-edge",
             ((100.6, 100.25, math.nextafter(0.25, 0.0), 1e-300),), 0.0, 0.04, -1),
        ))

        for label, planet_data, shot_angle, horizon, focus_target in cases:
            with self.subTest(case=label):
                planet_count = len(planet_data)
                size = max(1, planet_count)
                array_type = strategy.ctypes.c_double * size
                px = array_type(*(item[0] for item in planet_data))
                py = array_type(*(item[1] for item in planet_data))
                pr = array_type(*(item[2] for item in planet_data))
                pr_sq = array_type(*(item[2] * item[2] for item in planet_data))
                pm = array_type(*(item[3] for item in planet_data))
                case_enemy_x = enemies_x
                case_enemy_y = enemies_y
                if label == "source-return":
                    case_enemy_x = (strategy.ctypes.c_double * 2)(1000.0, 1200.0)
                    case_enemy_y = (strategy.ctypes.c_double * 2)(1000.0, 1200.0)
                angles = (strategy.ctypes.c_double * 1)(shot_angle)
                params = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm,
                          2, case_enemy_x, case_enemy_y, focus_target, 1, angles,
                          15.0, 0.04, horizon, 0, 0)
                actual = (strategy._CEvalResult * 1)()
                expected = (strategy._CEvalResult * 1)()
                fastsim.reset_fused_single_eval_calls()
                fused_calls_before = fastsim.get_fused_single_eval_calls()
                with patch.object(
                    strategy.ctypes,
                    "CDLL",
                    side_effect=AssertionError("parity evaluation must not load another library"),
                ):
                    fastsim.eval_informed_batch(*params, actual)
                    fastsim.eval_informed_scalar(*params, expected)
                fused_calls_after = fastsim.get_fused_single_eval_calls()
                self.assertEqual(fused_calls_after - fused_calls_before, 1)
                self.assertEqual(self._result_fields(actual[0]),
                                 self._result_fields(expected[0]))
                if label == "planets-0-horizon-100.0":
                    self.assertLessEqual(actual[0].miss, 4.0)
                elif label == "miss":
                    self.assertGreater(actual[0].miss, 4.0)
                elif label == "focus-index-nonclosest":
                    self.assertEqual(actual[0].target_index, 1)
                    self.assertLessEqual(actual[0].miss, 4.0)
                elif label in ("planet-crash", "source-return"):
                    self.assertEqual(actual[0].miss, 1e30)
                elif label == "one-step-exact-positive-radius-edge":
                    self.assertEqual(actual[0].miss, 1e30)
                elif label == "one-step-just-outside-positive-radius-edge":
                    self.assertNotEqual(actual[0].miss, 1e30)

    def test_choose_informed_shot_uses_fused_single_evaluator(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.reset_fused_single_eval_calls()
        fastsim.get_fused_single_eval_calls.restype = strategy.ctypes.c_ulonglong
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.5),), 0)
        with (
            patch.object(strategy, "_focused_direct_angles", return_value=(0.0,)),
            patch.object(strategy, "_candidate_angles", return_value=(0.0,)),
        ):
            plan = strategy.choose_informed_shot(context, (), 100.0)

        self.assertIsNotNone(plan)
        self.assertGreater(fastsim.get_fused_single_eval_calls(), 0)

    def test_grid_trajectory_uses_native_coarse_evaluator(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.informed_grid_avx512_supported.argtypes = []
        fastsim.informed_grid_avx512_supported.restype = strategy.ctypes.c_int
        fastsim.get_grid_trajectory_eval_calls.restype = strategy.ctypes.c_ulonglong
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        zero = (strategy.ctypes.c_double * 1)(0.0)
        angles = (strategy.ctypes.c_double * 8)(*(i * 45.0 for i in range(8)))
        actual = (strategy._CEvalResult * 8)()
        expected = (strategy._CEvalResult * 8)()
        params = (100.0, 100.0, 0, zero, zero, zero, zero, zero, 1,
                  (strategy.ctypes.c_double * 1)(300.0), zero, -1, 8, angles,
                  20.0, 0.25, 30.0, 0, 1)
        fastsim.reset_grid_trajectory_eval_calls()
        fastsim.eval_informed_batch(*params, actual)
        fastsim.eval_informed_scalar(*params, expected)
        self.assertEqual(
            tuple((struct.pack("=d", r.miss), struct.pack("=d", r.signed_miss),
                   struct.pack("=d", r.confidence), struct.pack("=d", r.flight_frames),
                   r.target_index, r.slingshots, r.max_slingshots) for r in actual),
            tuple((struct.pack("=d", r.miss), struct.pack("=d", r.signed_miss),
                   struct.pack("=d", r.confidence), struct.pack("=d", r.flight_frames),
                   r.target_index, r.slingshots, r.max_slingshots) for r in expected),
        )
        self.assertEqual(fastsim.get_grid_trajectory_eval_calls(),
                         1 if fastsim.informed_grid_avx512_supported() else 0)

        ineligible_params = (
            params[:15] + (0.04,) + params[16:],
            params[:-1] + (0,),
            params[:17] + (1,) + params[18:],
        )
        for ineligible in ineligible_params:
            with self.subTest(dt=ineligible[15], min_slingshots=ineligible[17], grid=ineligible[18]):
                fastsim.reset_grid_trajectory_eval_calls()
                fastsim.eval_informed_batch(*ineligible, actual)
                self.assertEqual(fastsim.get_grid_trajectory_eval_calls(), 0)

    def test_grid_trajectory_batch_matches_scalar_across_grid_tails_and_horizons(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.informed_grid_avx512_supported.argtypes = []
        fastsim.informed_grid_avx512_supported.restype = strategy.ctypes.c_int
        fastsim.get_grid_trajectory_eval_calls.restype = strategy.ctypes.c_ulonglong

        positions = ((-500.0, -500.0), (-510.1, -510.1), (2380.0, 1550.0),
                     (2380.5, 1549.5), (629.2155519805566, 724.6491338948888),
                     (634.2155519805566, 724.6491338948888), (1000.0, 800.0),
                     (1200.0, 900.0), (1500.0, 1100.0), (1800.0, 1300.0),
                     (2000.0, 1400.0), (2200.0, 1500.0), (0.0, 0.0),
                     (500.0, 500.0), (900.0, 300.0), (1600.0, 700.0),
                     (2300.0, 1500.0))
        planet_data = ((629.2155519805566, 724.6491338948888, 20.669398960037807, 883.0464404412726),
                       (405.6506323311681, 279.5188437523763, 28.449733643070672, 2302.6854361161754),
                       (1604.6584060280939, 332.9382002933957, 32.731170483274, 3506.5869202329973))
        planets_count = len(planet_data)
        doubles = strategy.ctypes.c_double * planets_count
        px = doubles(*(p[0] for p in planet_data))
        py = doubles(*(p[1] for p in planet_data))
        radii = doubles(*(p[2] for p in planet_data))
        radii_sq = doubles(*(p[2] ** 2 for p in planet_data))
        masses = doubles(*(p[3] for p in planet_data))
        supported = fastsim.informed_grid_avx512_supported() != 0

        for dt in (0.25, 0.50):
            for lane_count in (8, 9, 17):
                for horizon in (100.0, 1998.0):
                    with self.subTest(dt=dt, lanes=lane_count, horizon=horizon):
                        selected = tuple(positions[i % len(positions)] for i in range(lane_count))
                        enemy_x = (strategy.ctypes.c_double * lane_count)(*(p[0] for p in selected))
                        enemy_y = (strategy.ctypes.c_double * lane_count)(*(p[1] for p in selected))
                        angles = (strategy.ctypes.c_double * lane_count)(*(i * 17.0 for i in range(lane_count)))
                        actual = (strategy._CEvalResult * lane_count)()
                        expected = (strategy._CEvalResult * lane_count)()
                        params = (100.0, 100.0, planets_count, px, py, radii, radii_sq, masses,
                                  lane_count, enemy_x, enemy_y, -1, lane_count, angles, 40.0, dt,
                                  horizon, 0, 1)
                        before = fastsim.get_grid_trajectory_eval_calls()
                        fastsim.eval_informed_batch(*params, actual)
                        after = fastsim.get_grid_trajectory_eval_calls()
                        fastsim.eval_informed_scalar(*params, expected)

                        def bits(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
                            return (struct.pack("=d", result.miss),
                                    struct.pack("=d", result.signed_miss),
                                    struct.pack("=d", result.confidence),
                                    struct.pack("=d", result.flight_frames),
                                    result.target_index, result.slingshots, result.max_slingshots)

                        self.assertEqual(tuple(map(bits, actual)), tuple(map(bits, expected)))
                        self.assertEqual(after - before, lane_count // 8 if supported else 0)

    def test_dt025_octet_event_fixtures_match_scalar_oracle(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        has_avx512 = fastsim.gravity_octet_uses_avx512() != 0

        def evaluate_case(
            planet_data: tuple[tuple[float, float, float, float], ...],
            enemy: tuple[float, float],
            angle: float,
            horizon: float,
        ) -> tuple[str, ...]:
            count = len(planet_data)
            doubles = strategy.ctypes.c_double * max(1, count)
            px = doubles(*(planet[0] for planet in planet_data))
            py = doubles(*(planet[1] for planet in planet_data))
            radii = doubles(*(planet[2] for planet in planet_data))
            radii_sq = doubles(*(planet[2] ** 2 for planet in planet_data))
            masses = doubles(*(planet[3] for planet in planet_data))
            enemy_x = (strategy.ctypes.c_double * 1)(enemy[0])
            enemy_y = (strategy.ctypes.c_double * 1)(enemy[1])
            angles = (strategy.ctypes.c_double * 5)(*(angle for _ in range(5)))
            actual = (strategy._CEvalResult * 5)()
            expected = (strategy._CEvalResult * 5)()
            params = (100.0, 100.0, count, px, py, radii, radii_sq, masses, 1,
                      enemy_x, enemy_y, -1, 5, angles, 40.0, 0.25, horizon, 0, 0)
            fastsim.reset_octet_eval_calls()
            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)

            def bits(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
                return (
                    struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                    struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                    result.target_index, result.slingshots, result.max_slingshots,
                )

            self.assertEqual(tuple(bits(result) for result in actual),
                             tuple(bits(result) for result in expected))
            self.assertEqual(fastsim.get_octet_eval_calls(), 1 if has_avx512 else 0)
            return (
                repr(expected[0].miss), repr(expected[0].signed_miss),
                repr(expected[0].flight_frames), repr(expected[0].target_index),
            )

        segment_hit = evaluate_case((), (105.0, 100.0), 0.0, 0.25)
        self.assertEqual(segment_hit[0], "0.0")
        self.assertGreater(math.hypot(100.0 - 105.0, 0.0), strategy.PLAYER_RADIUS)
        self.assertGreater(math.hypot(110.0 - 105.0, 0.0), strategy.PLAYER_RADIUS)

        planet_crossing = evaluate_case(((105.0, 100.0, 1.0, 0.0),), (300.0, 100.0), 0.0, 0.25)
        self.assertEqual(planet_crossing[0], "1e+30")
        self.assertGreater(math.hypot(100.0 - 105.0, 0.0), 1.0)
        self.assertGreater(math.hypot(110.0 - 105.0, 0.0), 1.0)

    def test_dt025_crash_near_miss_passed_dot_sign_outcomes(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        has_avx512 = fastsim.gravity_octet_uses_avx512() != 0

        def run(enemy_x_value: float) -> strategy._CEvalResult:
            doubles = strategy.ctypes.c_double * 1
            px, py, radius, radius_sq, mass = doubles(129.0), doubles(100.0), doubles(1.0), doubles(1.0), doubles(0.0)
            enemy_x, enemy_y = doubles(enemy_x_value), doubles(115.0)
            angle_count = 5
            angles = (strategy.ctypes.c_double * angle_count)(*(0.0 for _ in range(angle_count)))
            actual = (strategy._CEvalResult * angle_count)()
            expected = (strategy._CEvalResult * angle_count)()
            params = (100.0, 100.0, 1, px, py, radius, radius_sq, mass, 1,
                      enemy_x, enemy_y, -1, angle_count, angles, 40.0, 0.25, 5.0, 0, 0)
            fastsim.reset_octet_eval_calls()
            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)
            fields = ("miss", "signed_miss", "confidence", "flight_frames")
            self.assertEqual(
                tuple(tuple(struct.pack("=d", getattr(result, field)) for field in fields) +
                      (result.target_index, result.slingshots, result.max_slingshots)
                      for result in actual),
                tuple(tuple(struct.pack("=d", getattr(result, field)) for field in fields) +
                      (result.target_index, result.slingshots, result.max_slingshots)
                      for result in expected),
            )
            self.assertEqual(fastsim.get_octet_eval_calls(), 1 if has_avx512 else 0)
            self.assertGreater(expected[0].miss, strategy.PLAYER_RADIUS)
            self.assertLess(expected[0].flight_frames, 5.0)
            return expected[0]

        positive_pass = run(115.0)
        self.assertEqual(positive_pass.miss, 15.0)
        negative_pass = run(145.0)
        self.assertEqual(negative_pass.miss, 1e30)

    def test_dt025_ordinary_octets_match_scalar_with_collision_and_crash_cases(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        has_avx512 = fastsim.gravity_octet_uses_avx512() != 0
        planets = ((155.0, 100.0, 12.0, 9000.0), (450.0, 450.0, 27.0, 14000.0),
                   (-400.0, 400.0, 34.0, 18000.0))
        planet_count = len(planets)
        doubles = strategy.ctypes.c_double * planet_count
        px = doubles(*(item[0] for item in planets))
        py = doubles(*(item[1] for item in planets))
        pr = doubles(*(item[2] for item in planets))
        pr_sq = doubles(*(item[2] * item[2] for item in planets))
        pm = doubles(*(item[3] for item in planets))
        enemy_x = (strategy.ctypes.c_double * 2)(250.0, 310.0)
        enemy_y = (strategy.ctypes.c_double * 2)(100.0, 100.0)

        for horizon in (100.0, 400.0, 1998.0):
            for angle_count in (1, 5, 7, 8, 9, 15, 16, 17):
                angles = (strategy.ctypes.c_double * angle_count)(
                    *(index * 22.5 for index in range(angle_count)))
                actual = (strategy._CEvalResult * angle_count)()
                expected = (strategy._CEvalResult * angle_count)()
                params = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm, 2,
                          enemy_x, enemy_y, -1, angle_count, angles, 40.0, 0.25,
                          horizon, 0, 0)
                fastsim.reset_octet_eval_calls()
                fastsim.eval_informed_batch(*params, actual)
                fastsim.eval_informed_scalar(*params, expected)
                fields = ("miss", "signed_miss", "confidence", "flight_frames")
                self.assertEqual(
                    tuple(tuple(struct.pack("=d", getattr(result, field)) for field in fields) +
                          (result.target_index, result.slingshots, result.max_slingshots)
                          for result in actual),
                    tuple(tuple(struct.pack("=d", getattr(result, field)) for field in fields) +
                          (result.target_index, result.slingshots, result.max_slingshots)
                          for result in expected),
                    msg=f"horizon={horizon}, angle_count={angle_count}",
                )
                expected_calls = 1 if has_avx512 and angle_count >= 5 else 0
                self.assertEqual(fastsim.get_octet_eval_calls(), expected_calls)

        fastsim.reset_octet_eval_calls()
        nine_angles = (strategy.ctypes.c_double * 9)(*(index * 22.5 for index in range(9)))
        nine_actual = (strategy._CEvalResult * 9)()
        nine_expected = (strategy._CEvalResult * 9)()
        nine_params = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm, 2,
                       enemy_x, enemy_y, -1, 9, nine_angles, 40.0, 0.25, 400.0, 0, 0)
        fastsim.eval_informed_batch(*nine_params, nine_actual)
        fastsim.eval_informed_scalar(*nine_params, nine_expected)
        self.assertEqual(tuple((result.miss, result.signed_miss, result.confidence,
                                result.flight_frames, result.target_index, result.slingshots,
                                result.max_slingshots) for result in nine_actual),
                         tuple((result.miss, result.signed_miss, result.confidence,
                                result.flight_frames, result.target_index, result.slingshots,
                                result.max_slingshots) for result in nine_expected))
        self.assertEqual(fastsim.get_octet_eval_calls(), 1 if has_avx512 else 0)

    def test_dt025_required_slingshots_falls_back_from_ordinary_octet(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_octet_eval_calls()
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        fastsim.eval_informed_batch.argtypes = [
            strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
            pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
            pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
            strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
            strategy.ctypes.c_int, strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy._CEvalResult),
        ]
        fastsim.eval_informed_scalar.argtypes = fastsim.eval_informed_batch.argtypes
        planet = (strategy.ctypes.c_double * 1)(300.0)
        empty = (strategy.ctypes.c_double * 1)(0.0)
        angle = (strategy.ctypes.c_double * 1)(0.0)
        actual = (strategy._CEvalResult * 1)()
        expected = (strategy._CEvalResult * 1)()
        params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                  planet, empty, -1, 1, angle, 8.0, 0.25, 100.0, 1, 0)
        fastsim.eval_informed_batch(*params, actual)
        fastsim.eval_informed_scalar(*params, expected)
        self.assertEqual((actual[0].miss, actual[0].signed_miss, actual[0].confidence,
                          actual[0].flight_frames, actual[0].target_index,
                          actual[0].slingshots, actual[0].max_slingshots),
                         (expected[0].miss, expected[0].signed_miss, expected[0].confidence,
                          expected[0].flight_frames, expected[0].target_index,
                          expected[0].slingshots, expected[0].max_slingshots))
        self.assertEqual(fastsim.get_octet_eval_calls(), 0)

    def test_octet_short_batches_match_scalar_without_inactive_lane_writes(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_octet_eval_calls()
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes

        planets = ((155.0, 100.0, 12.0, 9000.0), (450.0, 450.0, 27.0, 14000.0),
                   (-400.0, 400.0, 34.0, 18000.0))
        planet_count = len(planets)
        doubles = strategy.ctypes.c_double * planet_count
        px = doubles(*(item[0] for item in planets))
        py = doubles(*(item[1] for item in planets))
        pr = doubles(*(item[2] for item in planets))
        pr_sq = doubles(*(item[2] * item[2] for item in planets))
        pm = doubles(*(item[3] for item in planets))
        enemy_x = (strategy.ctypes.c_double * 2)(100.0, 100.0)
        enemy_y = (strategy.ctypes.c_double * 2)(70.0, 400.0)
        for angle_count in (5, 6, 7):
            angles = (strategy.ctypes.c_double * angle_count)(
                *(index * 22.5 for index in range(angle_count)))
            actual = (strategy._CEvalResult * angle_count)()
            expected = (strategy._CEvalResult * angle_count)()
            params = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm, 2, enemy_x, enemy_y,
                      -1, angle_count, angles, 18.0, 0.04, 1998.0, 0, 0)

            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)

            def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
                return (
                    struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                    struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                    result.target_index, result.slingshots, result.max_slingshots,
                )

            self.assertEqual(tuple(fields(result) for result in actual),
                             tuple(fields(result) for result in expected), msg=f"angle_count={angle_count}")

        if fastsim.gravity_octet_uses_avx512():
            self.assertGreater(fastsim.get_octet_eval_calls(), 0)

    def test_avx512_octet_matches_scalar_across_tails_planets_and_horizons(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_octet_eval_calls()
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        enemies = ((106.0, 100.0), (100.0, 320.0))
        enemy_x = (strategy.ctypes.c_double * 2)(*(item[0] for item in enemies))
        enemy_y = (strategy.ctypes.c_double * 2)(*(item[1] for item in enemies))
        for planet_count in (0, 1, 24, 64):
            planets = tuple((75.0 + i * 27.0, 120.0 + (i % 8) * 83.0,
                             23.0 + i % 5, 900.0 + i * 17.0) for i in range(planet_count))
            array_type = strategy.ctypes.c_double * max(1, planet_count)
            px = array_type(*(item[0] for item in planets))
            py = array_type(*(item[1] for item in planets))
            pr = array_type(*(item[2] for item in planets))
            pr_sq = array_type(*(item[2] * item[2] for item in planets))
            pm = array_type(*(item[3] for item in planets))
            for horizon in (100.0, 400.0, 1998.0):
                for angle_count in range(1, 18):
                    angles = (strategy.ctypes.c_double * angle_count)(
                        *(math.nan if index == 0 and planet_count == 0 else index * 19.25
                          for index in range(angle_count)))
                    actual = (strategy._CEvalResult * angle_count)()
                    expected = (strategy._CEvalResult * angle_count)()
                    args = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm,
                            2, enemy_x, enemy_y, -1, angle_count, angles,
                            18.0, 0.04, horizon, 0, 0)
                    fastsim.eval_informed_batch(*args, actual)
                    fastsim.eval_informed_scalar(*args, expected)
                    self.assertEqual(
                        tuple(tuple(struct.pack("=d", getattr(result, field)) for field in
                                    ("miss", "signed_miss", "confidence", "flight_frames")) +
                              (result.target_index, result.slingshots, result.max_slingshots)
                              for result in actual),
                        tuple(tuple(struct.pack("=d", getattr(result, field)) for field in
                                    ("miss", "signed_miss", "confidence", "flight_frames")) +
                              (result.target_index, result.slingshots, result.max_slingshots)
                              for result in expected),
                        msg=f"planet_count={planet_count}, horizon={horizon}, angle_count={angle_count}",
                    )
        if fastsim.gravity_octet_uses_avx512():
            self.assertGreater(fastsim.get_octet_eval_calls(), 0)
        else:
            self.assertEqual(fastsim.get_octet_eval_calls(), 0)

    def test_short_octet_batches_match_scalar_with_real_planet_tails(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes

        planets = tuple((75.0 + i * 27.0, 120.0 + (i % 8) * 83.0,
                         23.0 + i % 5, 900.0 + i * 17.0) for i in range(24))
        array_type = strategy.ctypes.c_double * len(planets)
        px = array_type(*(item[0] for item in planets))
        py = array_type(*(item[1] for item in planets))
        pr = array_type(*(item[2] for item in planets))
        pr_sq = array_type(*(item[2] * item[2] for item in planets))
        pm = array_type(*(item[3] for item in planets))
        enemy_x = (strategy.ctypes.c_double * 2)(106.0, 100.0)
        enemy_y = (strategy.ctypes.c_double * 2)(100.0, 320.0)
        has_avx512 = fastsim.gravity_octet_uses_avx512() != 0

        for angle_count in (5, 6, 7):
            fastsim.reset_octet_eval_calls()
            angles = (strategy.ctypes.c_double * angle_count)(
                *(index * 22.5 for index in range(angle_count)))
            actual = (strategy._CEvalResult * angle_count)()
            expected = (strategy._CEvalResult * angle_count)()
            params = (100.0, 100.0, len(planets), px, py, pr, pr_sq, pm, 2,
                      enemy_x, enemy_y, -1, angle_count, angles, 18.0, 0.04, 400.0, 0, 0)

            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)

            def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
                return (
                    struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                    struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                    result.target_index, result.slingshots, result.max_slingshots,
                )

            self.assertEqual(tuple(fields(result) for result in actual),
                             tuple(fields(result) for result in expected),
                             msg=f"angle_count={angle_count}")
            if has_avx512:
                self.assertEqual(fastsim.get_octet_eval_calls(), 1,
                                 msg=f"angle_count={angle_count}")
            else:
                self.assertEqual(fastsim.get_octet_eval_calls(), 0,
                                 msg=f"angle_count={angle_count}")

    def test_avx512_octet_multi_planet_collision_lanes_match_scalar(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        if fastsim.gravity_octet_uses_avx512() == 0:
            self.skipTest("host CPU does not support AVX512")

        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        args_types = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                      pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                      pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                      strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                      strategy.ctypes.c_int, strategy.ctypes.c_int,
                      strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = args_types
        fastsim.eval_informed_scalar.argtypes = args_types

        planets = ((155.0, 100.0, 12.0, 9000.0), (450.0, 450.0, 27.0, 14000.0),
                   (-400.0, 400.0, 34.0, 18000.0))
        planet_count = len(planets)
        doubles = strategy.ctypes.c_double * planet_count
        px = doubles(*(item[0] for item in planets))
        py = doubles(*(item[1] for item in planets))
        pr = doubles(*(item[2] for item in planets))
        pr_sq = doubles(*(item[2] * item[2] for item in planets))
        pm = doubles(*(item[3] for item in planets))
        enemy_x = (strategy.ctypes.c_double * 2)(100.0, 100.0)
        enemy_y = (strategy.ctypes.c_double * 2)(70.0, 400.0)
        angle_count = 16
        angles = (strategy.ctypes.c_double * angle_count)(
            *(index * 22.5 for index in range(angle_count)))
        actual = (strategy._CEvalResult * angle_count)()
        expected = (strategy._CEvalResult * angle_count)()
        args = (100.0, 100.0, planet_count, px, py, pr, pr_sq, pm, 2, enemy_x, enemy_y,
                -1, angle_count, angles, 18.0, 0.04, 400.0, 0, 0)

        fastsim.eval_informed_batch(*args, actual)
        fastsim.eval_informed_scalar(*args, expected)

        def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        self.assertEqual(tuple(fields(result) for result in actual),
                         tuple(fields(result) for result in expected))
        self.assertTrue(any(result.miss == 1e30 for result in expected))
        self.assertTrue(any(result.miss < 1e30 for result in expected))

    def test_quad_refills_freed_lane_from_pending_angles(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_quad_uses_avx2.argtypes = []
        fastsim.gravity_quad_uses_avx2.restype = strategy.ctypes.c_int
        if fastsim.gravity_quad_uses_avx2() == 0:
            self.skipTest("host CPU does not support AVX2")

        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        reset_refills = getattr(fastsim, "reset_quad_refill_calls", None)
        get_refills = getattr(fastsim, "get_quad_refill_calls", None)
        if callable(reset_refills):
            reset_refills()

        origin_x, origin_y = 100.0, 100.0
        empty = (strategy.ctypes.c_double * 1)()
        enemy_x = (strategy.ctypes.c_double * 1)(106.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angles = (strategy.ctypes.c_double * 8)(0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0)
        actual = (strategy._CEvalResult * 8)()
        expected = (strategy._CEvalResult * 8)()
        params = (
            origin_x, origin_y, 0, empty, empty, empty, empty, empty, 1, enemy_x, enemy_y,
            -1, 8, angles, 18.0, 0.04, 1998.0, 0, 0,
        )
        fastsim.eval_informed_batch(*params, actual)
        fastsim.eval_informed_scalar(*params, expected)

        def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        self.assertEqual(tuple(fields(result) for result in actual), tuple(fields(result) for result in expected))
        self.assertLessEqual(expected[0].miss, strategy.PLAYER_RADIUS)
        self.assertTrue(any(result.miss > strategy.PLAYER_RADIUS for result in expected[1:]))
        self.assertTrue(callable(reset_refills), "quad refill counter reset is not exported")
        self.assertTrue(callable(get_refills), "quad refill counter getter is not exported")
        if callable(get_refills):
            get_refills.restype = strategy.ctypes.c_ulonglong
            fastsim.gravity_octet_uses_avx512.argtypes = []
            fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
            if fastsim.gravity_octet_uses_avx512():
                fastsim.get_octet_eval_calls.restype = strategy.ctypes.c_ulonglong
                self.assertGreater(fastsim.get_octet_eval_calls(), 0)
            else:
                self.assertGreater(get_refills(), 0)

    def test_octet_refills_freed_lane_from_pending_angles(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_octet_uses_avx512.argtypes = []
        fastsim.gravity_octet_uses_avx512.restype = strategy.ctypes.c_int
        if fastsim.gravity_octet_uses_avx512() == 0:
            self.skipTest("host CPU does not support AVX512")

        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        empty = (strategy.ctypes.c_double * 1)()
        enemy_x = (strategy.ctypes.c_double * 1)(106.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angle_count = 24
        angles = (strategy.ctypes.c_double * angle_count)(
            *(index * 15.0 for index in range(angle_count)))
        actual = (strategy._CEvalResult * angle_count)()
        expected = (strategy._CEvalResult * angle_count)()
        params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1, enemy_x, enemy_y,
                  -1, angle_count, angles, 18.0, 0.04, 1998.0, 0, 0)

        reset_refills = getattr(fastsim, "reset_octet_refill_calls", None)
        get_refills = getattr(fastsim, "get_octet_refill_calls", None)
        self.assertTrue(callable(reset_refills), "octet refill counter reset is not exported")
        self.assertTrue(callable(get_refills), "octet refill counter getter is not exported")
        reset_refills()
        fastsim.eval_informed_batch(*params, actual)
        fastsim.eval_informed_scalar(*params, expected)

        def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        self.assertEqual(tuple(fields(result) for result in actual), tuple(fields(result) for result in expected))
        get_refills.restype = strategy.ctypes.c_ulonglong
        self.assertGreater(get_refills(), 0)

    def test_paired_evaluator_matches_scalar_oracle_and_dispatches(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_quad_uses_avx2.argtypes = []
        fastsim.gravity_quad_uses_avx2.restype = strategy.ctypes.c_int
        has_sse2 = fastsim.gravity_pair_uses_sse2() != 0
        has_avx2 = fastsim.gravity_quad_uses_avx2() != 0
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        args = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                strategy.ctypes.c_int, strategy.ctypes.c_int,
                strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = args
        fastsim.eval_informed_scalar.argtypes = args
        fastsim.reset_pair_eval_calls()
        fastsim.reset_quad_eval_calls()

        def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        scenarios = (
            (),
            ((211.3, 229.7, 24.123 * 24.123, 9000.0, 24.123),),
            ((160.0, 100.0, 12.5 * 12.5, 5000.0, 12.5),),
            ((190.0, 110.0, 18.25 * 18.25, 4000.0, 18.25), (390.0, 270.0, 31.75 * 31.75, 14000.0, 31.75), (-80.0, 60.0, 20.5 * 20.5, 1000.0, 20.5)),
        )
        angle_values = (0.0, 359.999, 1.061, 1.2, 90.0, 180.0, 45.0)
        horizons = (0.0, 0.01, 0.10, 0.12, 12.0)
        for planets in scenarios:
            np = len(planets)
            d_np = strategy.ctypes.c_double * max(1, np)
            px = d_np(*(item[0] for item in planets))
            py = d_np(*(item[1] for item in planets))
            pr_sq = d_np(*(item[2] for item in planets))
            pm = d_np(*(item[3] for item in planets))
            pr = d_np(*(item[4] for item in planets))
            enemies = ((300.0, 100.0), (100.0, 320.0))
            enemy_x = (strategy.ctypes.c_double * 2)(*(item[0] for item in enemies))
            enemy_y = (strategy.ctypes.c_double * 2)(*(item[1] for item in enemies))
            for count in (1, 2, 3, 4, 5, 7):
                angles = (strategy.ctypes.c_double * count)(*angle_values[:count])
                for dt in (0.04, 0.10, 0.199999):
                    for horizon in horizons:
                        actual = (strategy._CEvalResult * count)()
                        expected = (strategy._CEvalResult * count)()
                        params = (100.0, 100.0, np, px, py, pr, pr_sq, pm, 2, enemy_x, enemy_y, -1, count, angles, 18.0, dt, horizon, 0, 0)
                        fastsim.eval_informed_batch(*params, actual)
                        fastsim.eval_informed_scalar(*params, expected)
                        self.assertEqual(
                            tuple(fields(result) for result in actual), tuple(fields(result) for result in expected),
                            msg=f"planets={planets}, count={count}, dt={dt}, horizon={horizon}",
                        )
        if has_sse2:
            self.assertGreater(fastsim.get_pair_eval_calls(), 0)
        else:
            self.assertEqual(fastsim.get_pair_eval_calls(), 0)
        if has_avx2:
            self.assertGreater(fastsim.get_quad_eval_calls(), 0)
        else:
            self.assertEqual(fastsim.get_quad_eval_calls(), 0)
        scene_planets = ((1.8, 0.0, 0.5, 0.0, 0.25),)
        scene_px = (strategy.ctypes.c_double * 1)(scene_planets[0][0])
        scene_py = (strategy.ctypes.c_double * 1)(scene_planets[0][1])
        scene_pr = (strategy.ctypes.c_double * 1)(scene_planets[0][2])
        scene_pr_sq = (strategy.ctypes.c_double * 1)(scene_planets[0][4])
        scene_pm = (strategy.ctypes.c_double * 1)(scene_planets[0][3])
        scene_ex = (strategy.ctypes.c_double * 2)(3.0, 100.0)
        scene_ey = (strategy.ctypes.c_double * 2)(0.0, 100.0)
        scene_angles = (strategy.ctypes.c_double * 4)(0.0, 90.0, 180.0, 270.0)
        scene_actual = (strategy._CEvalResult * 4)()
        scene_expected = (strategy._CEvalResult * 4)()
        scene_params = (0.0, 0.0, 1, scene_px, scene_py, scene_pr, scene_pr_sq, scene_pm, 2, scene_ex, scene_ey, -1, 4, scene_angles, 18.0, 0.04, 1.0, 0, 0)
        fastsim.eval_informed_batch(*scene_params, scene_actual)
        fastsim.eval_informed_scalar(*scene_params, scene_expected)
        self.assertEqual(tuple(fields(result) for result in scene_actual), tuple(fields(result) for result in scene_expected))
        self.assertLessEqual(scene_expected[0].miss, 4.0)
        self.assertLess(scene_expected[0].miss, 1e30)
        tie_ex = (strategy.ctypes.c_double * 2)(300.0, 300.0)
        tie_ey = (strategy.ctypes.c_double * 2)(100.0, 100.0)
        tie_angles = (strategy.ctypes.c_double * 4)(0.0, 90.0, 180.0, 270.0)
        tie_actual = (strategy._CEvalResult * 4)()
        tie_expected = (strategy._CEvalResult * 4)()
        tie_empty = (strategy.ctypes.c_double * 1)()
        tie_params = (100.0, 100.0, 0, tie_empty, tie_empty, tie_empty, tie_empty, tie_empty, 2, tie_ex, tie_ey, -1, 4, tie_angles, 18.0, 0.04, 12.0, 0, 0)
        fastsim.eval_informed_batch(*tie_params, tie_actual)
        fastsim.eval_informed_scalar(*tie_params, tie_expected)
        self.assertEqual(tuple(fields(result) for result in tie_actual), tuple(fields(result) for result in tie_expected))
        self.assertEqual(tie_expected[0].target_index, 0)
        self.assertLessEqual(tie_expected[0].miss, 4.0)
        prior_calls = fastsim.get_pair_eval_calls()
        count = 2
        angles = (strategy.ctypes.c_double * count)(0.0, 90.0)
        empty = (strategy.ctypes.c_double * 1)()
        for dt, required, grid in ((0.04, 1, 0), (0.2, 0, 0), (0.25, 0, 0), (0.5, 0, 0), (0.04, 0, 1)):
            actual = (strategy._CEvalResult * count)()
            expected = (strategy._CEvalResult * count)()
            params = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 2, enemy_x, enemy_y, -1, count, angles, 18.0, dt, 100.0, required, grid)
            fastsim.eval_informed_batch(*params, actual)
            fastsim.eval_informed_scalar(*params, expected)
            self.assertEqual(tuple(fields(result) for result in actual), tuple(fields(result) for result in expected))
        self.assertEqual(fastsim.get_pair_eval_calls(), prior_calls)

        planet_values = tuple(
            (75.0 + index * 27.0, 120.0 + (index % 8) * 83.0, 23.0 + index % 5, 900.0 + index * 17.0)
            for index in range(64)
        )
        count = len(planet_values)
        planet_array = strategy.ctypes.c_double * count
        px64 = planet_array(*(planet[0] for planet in planet_values))
        py64 = planet_array(*(planet[1] for planet in planet_values))
        pr64 = planet_array(*(planet[2] for planet in planet_values))
        pr_sq64 = planet_array(*(planet[2] * planet[2] for planet in planet_values))
        pm64 = planet_array(*(planet[3] for planet in planet_values))
        angles64 = (strategy.ctypes.c_double * 4)(0.0, 47.5, 181.0, 300.0)
        actual64 = (strategy._CEvalResult * 4)()
        expected64 = (strategy._CEvalResult * 4)()
        args64 = (100.0, 100.0, count, px64, py64, pr64, pr_sq64, pm64, 2,
                  enemy_x, enemy_y, -1, 4, angles64, 18.0, 0.04, 0.16, 0, 0)
        fastsim.eval_informed_batch(*args64, actual64)
        fastsim.eval_informed_scalar(*args64, expected64)
        self.assertEqual(tuple(fields(result) for result in actual64), tuple(fields(result) for result in expected64))

        nan_angles = (strategy.ctypes.c_double * 4)(math.nan, 0.0, 90.0, 180.0)
        nan_actual = (strategy._CEvalResult * 4)()
        nan_expected = (strategy._CEvalResult * 4)()
        nan_args = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 2,
                    enemy_x, enemy_y, -1, 4, nan_angles, 18.0, 0.04, 0.12, 0, 0)
        fastsim.eval_informed_batch(*nan_args, nan_actual)
        fastsim.eval_informed_scalar(*nan_args, nan_expected)
        self.assertEqual(tuple(fields(result) for result in nan_actual), tuple(fields(result) for result in nan_expected))

    def test_quad_long_replay_fixture_horizons_match_scalar_oracle(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        argtypes = [strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
                    pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
                    pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
                    strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
                    strategy.ctypes.c_int, strategy.ctypes.c_int,
                    strategy.ctypes.POINTER(strategy._CEvalResult)]
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes

        origin = (31.737995147705078, 285.6811218261719)
        planet_values = (
            (175.11329845587764, 995.1002174267436, 24.646469012203845, 1497.145902405881),
            (397.325445412913, 571.5303839782989, 33.46330731802774, 3747.1975172036073),
            (823.9321379373063, 474.210838204531, 23.58827762472829, 1312.467904491219),
            (798.5055812641092, 403.34955374563134, 30.882353508324528, 2945.31107210115),
            (1020.55335811287, 842.1989009702795, 28.41983540375709, 2295.43328589313),
            (1607.1141604300506, 269.8960604409892, 25.542725420344027, 1666.4861339537806),
            (99.35257457977013, 490.1393007908976, 37.245766351579576, 5166.9081772547315),
            (266.82159034205097, 681.735819556087, 24.76735037973493, 1519.2828808081226),
            (221.30542119623632, 248.5010552716527, 25.255670698944325, 1610.9301836049035),
            (651.3554306885286, 790.463182917668, 22.561269943863746, 1148.3932352657225),
            (485.33489306951867, 75.79220910163713, 38.23525625198859, 5589.745249145779),
            (1794.5721761432924, 918.6927007925551, 37.957005863057915, 5468.59600478149),
            (744.0208349872569, 466.59966218510175, 25.414587019670094, 1641.5313101858003),
            (1253.7856096288572, 325.83333816258784, 21.62822410540107, 1011.7252358019241),
            (999.7699836513382, 362.33591559019953, 26.4689422801458, 1854.4270803005468),
            (1431.6717005463393, 495.82644014104864, 35.653852790432914, 4532.307850676929),
            (87.57859246803005, 602.5299796337913, 28.64864893660352, 2351.3237832184013),
            (324.72277079019216, 941.6665503237368, 33.06869829682107, 3616.1904886075645),
            (234.00201474835885, 517.8461752310118, 28.19175999061752, 2240.6115388406593),
            (69.51455469423733, 767.5558420676357, 24.953603681620958, 1553.8168249542664),
            (901.535141906121, 188.45323559100237, 25.7168092791535, 1700.7921871862625),
            (716.5346435465826, 165.81843314117592, 35.18677925466875, 4356.508335842759),
            (1208.5917712763583, 553.769791466193, 33.07434724321325, 3618.044007827779),
            (1361.8410044894722, 217.4506172932885, 21.812147452408517, 1037.7560518103596),
        )
        enemy_values = (
            (486.69476318359375, 1000.6156005859375),
            (984.4461669921875, 131.1145782470703),
            (1690.9285888671875, 708.2437133789062),
            (764.011962890625, 772.6439208984375),
            (1318.2596435546875, 761.843994140625),
        )
        count = len(planet_values)
        double_array = strategy.ctypes.c_double * count
        px = double_array(*(item[0] for item in planet_values))
        py = double_array(*(item[1] for item in planet_values))
        pr = double_array(*(item[2] for item in planet_values))
        pr_sq = double_array(*(item[2] * item[2] for item in planet_values))
        pm = double_array(*(item[3] for item in planet_values))
        enemy_x = (strategy.ctypes.c_double * len(enemy_values))(*(item[0] for item in enemy_values))
        enemy_y = (strategy.ctypes.c_double * len(enemy_values))(*(item[1] for item in enemy_values))
        angles = (strategy.ctypes.c_double * 4)(344.3056, 0.0, 90.0, 180.0)

        def fields(result: strategy._CEvalResult) -> tuple[bytes, bytes, bytes, bytes, int, int, int]:
            return (
                struct.pack("=d", result.miss), struct.pack("=d", result.signed_miss),
                struct.pack("=d", result.confidence), struct.pack("=d", result.flight_frames),
                result.target_index, result.slingshots, result.max_slingshots,
            )

        for horizon in (100.0, 400.0, 1998.0):
            with self.subTest(horizon=horizon):
                actual = (strategy._CEvalResult * 4)()
                expected = (strategy._CEvalResult * 4)()
                args = (origin[0], origin[1], count, px, py, pr, pr_sq, pm,
                        len(enemy_values), enemy_x, enemy_y, -1, 4, angles,
                        12.0, 0.04, horizon, 0, 0)
                fastsim.eval_informed_batch(*args, actual)
                fastsim.eval_informed_scalar(*args, expected)
                self.assertEqual(tuple(fields(item) for item in actual), tuple(fields(item) for item in expected))
                if horizon == 1998.0:
                    self.assertTrue(any(item.miss <= strategy.PLAYER_RADIUS for item in expected))
                    self.assertTrue(any(item.miss > strategy.PLAYER_RADIUS for item in expected))
                    self.assertGreater(len({fields(item) for item in expected}), 1)

    def test_sse2_pair_gravity_matches_ordered_scalar_accumulation(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.gravity_pair_uses_sse2.argtypes = []
        fastsim.gravity_pair_uses_sse2.restype = strategy.ctypes.c_int
        if fastsim.gravity_pair_uses_sse2() == 0:
            self.skipTest("compiled C kernel has no SSE2 support")

        fastsim.gravity_pair_accel.argtypes = [
            strategy.ctypes.c_double, strategy.ctypes.c_double,
            strategy.ctypes.c_double, strategy.ctypes.c_double,
            strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.c_double,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
        ]
        fastsim.gravity_pair_accel.restype = None
        planets = (
            (2.0, -4.0, 9.0, 120.0),
            (14.0, 8.0, 25.0, 900.0),
            (-11.0, 3.0, 16.0, 320.0),
            (0.0, 0.0, 0.0, 0.0),
        )
        positions = ((0.0, 0.0, 7.0, -3.0), (2.0, -4.0, -8.0, 5.0), (20.0, 8.0, -11.0, 3.0))
        count = len(planets)
        doubles = strategy.ctypes.c_double * count
        px = doubles(*(planet[0] for planet in planets))
        py = doubles(*(planet[1] for planet in planets))
        radii_sq = doubles(*(planet[2] for planet in planets))
        masses = doubles(*(planet[3] for planet in planets))
        min_d2 = 1e-6

        for x0, y0, x1, y1 in positions:
            ax = (strategy.ctypes.c_double * 2)()
            ay = (strategy.ctypes.c_double * 2)()
            fastsim.gravity_pair_accel(x0, y0, x1, y1, count, px, py, radii_sq, masses, min_d2, ax, ay)
            expected = []
            for x, y in ((x0, y0), (x1, y1)):
                scalar_ax = scalar_ay = 0.0
                for cx, cy, radius_sq, mass in planets:
                    dx, dy = cx - x, cy - y
                    d2 = dx * dx + dy * dy
                    if d2 < radius_sq:
                        d2 = radius_sq
                    if d2 < min_d2:
                        d2 = min_d2
                    floor_d2 = d2 if d2 > 1e-6 else 1e-6
                    inv_d = 1.0 / math.sqrt(floor_d2)
                    factor = mass * inv_d
                    factor *= inv_d
                    factor *= inv_d
                    scalar_ax += dx * factor
                    scalar_ay += dy * factor
                expected.append((scalar_ax, scalar_ay))
            self.assertEqual(tuple(struct.pack("=d", value) for value in ax), tuple(struct.pack("=d", item[0]) for item in expected))
            self.assertEqual(tuple(struct.pack("=d", value) for value in ay), tuple(struct.pack("=d", item[1]) for item in expected))

    def test_informed_batch_matches_individual_angle_evaluations(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        origin = Point(100.0, 100.0)
        enemies = (Point(300.0, 100.0), Point(100.0, 320.0))
        angles = tuple(index * 22.5 for index in range(16))
        planets = (Planet(210.0, 230.0, 24.0, 9000.0), Planet(390.0, 270.0, 31.0, 14000.0))
        np, ne = len(planets), len(enemies)
        d_np = strategy.ctypes.c_double * np
        d_ne = strategy.ctypes.c_double * ne
        px = d_np(*(planet.x for planet in planets))
        py = d_np(*(planet.y for planet in planets))
        pr = d_np(*(planet.radius for planet in planets))
        pr_sq = d_np(*(planet.radius * planet.radius for planet in planets))
        pm = d_np(*(planet.mass for planet in planets))
        ex = d_ne(*(enemy.x for enemy in enemies))
        ey = d_ne(*(enemy.y for enemy in enemies))

        def evaluate(samples: tuple[float, ...], min_slingshots: int) -> tuple[tuple[float | int, ...], ...]:
            angle_array = (strategy.ctypes.c_double * len(samples))(*samples)
            results = (strategy._CEvalResult * len(samples))()
            fastsim.eval_informed_batch(
                strategy.ctypes.c_double(origin.x), strategy.ctypes.c_double(origin.y),
                strategy.ctypes.c_int(np), px, py, pr, pr_sq, pm, strategy.ctypes.c_int(ne), ex, ey,
                strategy.ctypes.c_int(-1), strategy.ctypes.c_int(len(samples)), angle_array,
                strategy.ctypes.c_double(18.0), strategy.ctypes.c_double(0.04),
                strategy.ctypes.c_double(160.0), strategy.ctypes.c_int(min_slingshots), strategy.ctypes.c_int(0), results,
            )
            return tuple(
                (result.miss, result.signed_miss, result.confidence, result.flight_frames,
                 result.target_index, result.slingshots, result.max_slingshots)
                for result in results
            )

        for min_slingshots in (0, 1):
            with self.subTest(min_slingshots=min_slingshots):
                batch_results = evaluate(angles, min_slingshots)
                single_results = tuple(evaluate((angle,), min_slingshots)[0] for angle in angles)
                self.assertEqual(batch_results, single_results)

    def _search_with_wire_results(
        self, wire_misses: tuple[float, float], disconnected_index: int | None = None,
        refined_angle: float = 0.0, invalid_midpoint: bool = False,
        disconnected_target: int | None = None,
    ) -> tuple[ShotPlan | None, list[tuple[int, int, float, int, tuple[float, ...], float]]]:
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0), Point(100.0, 300.0)), 0)
        calls: list[tuple[int, int, float, int, tuple[float, ...], float]] = []

        class BatchFastSim:
            def eval_informed_batch(self, *args: object) -> None:
                results = args[-1]
                count = int(args[12].value)
                angles = args[13]
                speed = args[14].value
                dt = args[15].value
                focus_target = args[11].value
                calls.append((count, focus_target, dt, int(args[18].value), tuple(angles[index] for index in range(count)), args[16].value))
                for index in range(count):
                    result = results[index]
                    angle = angles[index]
                    result.target_index = 0
                    result.slingshots = 0
                    result.max_slingshots = 0
                    result.flight_frames = 10.0
                    if dt == 0.25 and count > 1:
                        result.miss = abs((angle - refined_angle + 180.0) % 360.0 - 180.0)
                    elif dt == 0.04 and count == 5:
                        result.signed_miss = (angle - refined_angle + 180.0) % 360.0 - 180.0
                        result.miss = abs(result.signed_miss)
                    elif dt == 0.04 and count == 1:
                        result.signed_miss = (angle - refined_angle + 180.0) % 360.0 - 180.0
                        result.miss = abs(result.signed_miss)
                    elif dt == 0.04 and count == 16:
                        delta = (angle - refined_angle + 180.0) % 360.0 - 180.0
                        if index == disconnected_index:
                            result.miss = 1e30
                        elif index == disconnected_target:
                            result.target_index = 1
                            result.miss = 0.1
                        elif disconnected_index is not None:
                            delta = (angle - (refined_angle + 180.0 / 1000.0) + 180.0) % 360.0 - 180.0
                            result.miss = abs(delta)
                        else:
                            result.miss = abs(delta) if -0.12 - 1e-12 <= delta <= 0.20 + 1e-12 else 1e30
                    elif dt == 0.04 and count == 2:
                        result.miss = (1e30 if invalid_midpoint and index == 0 else wire_misses[index])
                    else:
                        result.miss = 0.1

        def keep_original_wire_candidate(request, _evaluator):
            return SimpleNamespace(plan=request.finalists[0], evaluation=None, evaluation_count=0)

        with patch.object(strategy, "_FASTSIM", BatchFastSim()), patch.object(
            strategy, "refine_wire_speed", side_effect=keep_original_wire_candidate
        ):
            plan = strategy._search_informed_speed_phase(
                context, (), (refined_angle,), (10.0,), True, 40.0, (), None
            )
        return plan, calls

    def test_wire_uses_all_targets_and_falls_back_to_valid_original_candidate(self) -> None:
        plan, calls = self._search_with_wire_results((1e30, 1.25))

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.angle, 0.0)
        self.assertEqual(plan.target, Point(300.0, 100.0))
        self.assertEqual(plan.speed, 10.0)
        self.assertEqual(plan.flight_frames, 10.0)
        self.assertEqual(plan.slingshots, 0)
        bracket = next(call for call in calls if call[0] == 16)
        self.assertEqual(bracket[:4], (16, -1, 0.04, 0))
        self.assertEqual(bracket[5], 20.0)
        center_angle = 0.0
        actual_offsets = tuple((angle - center_angle + 180.0) % 360.0 - 180.0 for angle in bracket[4])
        for actual, expected in zip(actual_offsets, strategy._WINDOW_BRACKET_OFFSETS, strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(calls[-1][:4], (2, -1, 0.04, 0))

    def test_rejects_when_both_wire_candidates_are_invalid(self) -> None:
        plan, calls = self._search_with_wire_results((1e30, 1e30))

        self.assertIsNone(plan)
        self.assertTrue(any(call[:4] == (9, -1, 0.25, 0) for call in calls))
        self.assertTrue(any(call[:4] == (16, -1, 0.04, 0) for call in calls))
        self.assertEqual(calls[-1][:4], (2, -1, 0.04, 0))

    def test_wire_angles_are_rounded_midpoint_then_refined_original(self) -> None:
        refined = 0.1234567
        plan, calls = self._search_with_wire_results((0.5, 0.5), refined_angle=refined)

        self.assertIsNotNone(plan)
        assert plan is not None
        bracket = next(call for call in calls if call[0] == 16)
        wire = calls[-1]
        self.assertEqual(wire[:4], (2, -1, 0.04, 0))
        self.assertNotEqual(refined, round(refined, 4))
        wire_center = wire[4][1]
        lo_off, hi_off = -0.12, 0.20
        expected_midpoint = round((wire_center + 0.5 * (lo_off + hi_off)) % 360.0, 4) % 360.0
        expected_refined = round(wire_center % 360.0, 4) % 360.0
        self.assertEqual(wire[4][0], expected_midpoint)
        self.assertEqual(wire[4][1], expected_refined)
        self.assertNotEqual(wire[4][0], wire[4][1])
        self.assertEqual(bracket[5], 20.0)

    def test_disconnected_bracket_hit_does_not_inflate_window_width(self) -> None:
        plan, calls = self._search_with_wire_results((0.5, 0.5), disconnected_index=6, refined_angle=359.82)

        self.assertIsNotNone(plan)
        assert plan is not None
        wire = calls[-1]
        center = wire[4][1]
        bracket = next(call for call in calls if call[0] == 16)
        offsets = tuple((angle - center + 180.0) % 360.0 - 180.0 for angle in bracket[4])
        ordered_offsets = sorted(offsets)
        center_index = min(range(len(ordered_offsets)), key=lambda index: abs(ordered_offsets[index]))
        left = right = center_index
        while left > 0 and abs(ordered_offsets[left - 1] + 0.18) <= strategy.PLAYER_RADIUS and offsets.index(ordered_offsets[left - 1]) != 6:
            left -= 1
        while right + 1 < len(ordered_offsets) and abs(ordered_offsets[right + 1] + 0.18) <= strategy.PLAYER_RADIUS and offsets.index(ordered_offsets[right + 1]) != 6:
            right += 1
        expected_midpoint = round((center + 0.5 * (ordered_offsets[left] + ordered_offsets[right])) % 360.0, 4) % 360.0
        unrestricted_midpoint = round((center + 0.5 * (ordered_offsets[0] + ordered_offsets[-1])) % 360.0, 4) % 360.0
        self.assertEqual(wire[4][0], 0.1625)
        self.assertEqual(wire[4][0], expected_midpoint)
        self.assertNotEqual(wire[4][0], unrestricted_midpoint)
        self.assertEqual(plan.angle, wire[4][0])
        self.assertTrue(any(call[:4] == (9, -1, 0.25, 0) for call in calls))
        self.assertTrue(any(call[:4] == (16, -1, 0.04, 0) for call in calls))
        self.assertEqual(calls[-1][:4], (2, -1, 0.04, 0))

    def test_bracket_hit_on_other_enemy_does_not_expand_wire_midpoint(self) -> None:
        plan, calls = self._search_with_wire_results((0.5, 0.5), disconnected_target=6)

        self.assertIsNotNone(plan)
        assert plan is not None
        bracket = next(call for call in calls if call[0] == 16)
        wire = calls[-1]
        self.assertEqual(bracket[0], 16)
        self.assertEqual(wire[4][0], 0.0925)
        self.assertEqual(plan.angle, wire[4][0])
        self.assertNotEqual(plan.angle, wire[4][1])

    def test_required_slingshots_reject_inadequate_fine_bracket_and_wire_samples(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0, 1)

        for failed_count in (5, 16, 2):
            with self.subTest(failed_count=failed_count):
                calls: list[tuple[int, float, int]] = []

                class BatchFastSim:
                    def eval_informed_batch(self, *args: object) -> None:
                        count = int(args[12].value)
                        dt = args[15].value
                        angles = args[13]
                        speed = args[14].value
                        required = int(args[17].value)
                        results = args[-1]
                        calls.append((count, dt, required))
                        for index in range(count):
                            result = results[index]
                            result.target_index = 0
                            result.slingshots = 0 if count == failed_count else 1
                            result.max_slingshots = 1
                            result.flight_frames = 10.0
                            result.signed_miss = angles[index]
                            result.miss = abs(angles[index])

                with patch.object(strategy, "_FASTSIM", BatchFastSim()):
                    plan = strategy._search_informed_speed_phase(
                        context, (), (0.0,), (15.0,), True, 40.0, (), None
                    )

                if failed_count == 5:
                    self.assertIsNone(plan)
                    self.assertIn((5, 0.04, 1), calls)
                    self.assertNotIn((16, 0.04, 1), calls)
                else:
                    self.assertIn((16, 0.04, 1), calls)
                    self.assertIn((5, 0.04, 1), calls)
                if failed_count == 2:
                    self.assertIsNone(plan)
                    self.assertIn((2, 0.04, 1), calls)
                elif failed_count == 16:
                    self.assertIsNone(plan)

    def test_fine_search_ignores_ineligible_low_miss_and_secant_samples(self) -> None:
        """Given one ineligible fine hit and secant result, When refining, Then the eligible angle wins."""
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0, 1)

        class BatchFastSim:
            def eval_informed_batch(self, *args: object) -> None:
                count = int(args[12].value)
                focus_target = int(args[11].value)
                dt = args[15].value
                angles = args[13]
                results = args[-1]
                for index in range(count):
                    result = results[index]
                    result.target_index = 0
                    result.slingshots = 1
                    result.max_slingshots = 1
                    result.flight_frames = 10.0
                    result.signed_miss = 1.0
                    result.miss = 1.0
                    if dt == 0.25:
                        result.miss = 0.1
                    elif count == 5:
                        result.signed_miss = 0.01 if index == 0 else 1.0
                        result.miss = 0.01 if index == 0 else 1.0
                        result.slingshots = 0 if index == 0 else 1
                    elif count == 1 and focus_target == 0:
                        result.signed_miss = -0.001
                        result.miss = 0.001
                        result.slingshots = 0
                    elif count == 16:
                        result.miss = 0.5 if abs(angles[index]) <= 0.12 else 1e30
                    elif count == 2:
                        result.miss = 0.5

        with patch.object(strategy, "_FASTSIM", BatchFastSim()):
            plan = strategy._search_informed_speed_phase(
                context, (), (0.0,), (15.0,), True, 40.0, (), None
            )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.angle, 359.498)
        self.assertEqual(plan.speed, 15.0)
        self.assertEqual(plan.target, context.enemies[0])
        self.assertFalse(plan.learned_field)
        self.assertEqual(plan.slingshots, 1)
        self.assertEqual(plan.flight_frames, 10.0)

    def test_choose_informed_shot_uses_later_wider_verified_speed(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0)
        speed_calls: list[float] = []

        class BatchFastSim:
            def eval_informed_batch(self, *args: object) -> None:
                results = args[-1]
                count = int(args[12].value)
                angles = args[13]
                dt = args[15].value
                speed = args[14].value
                focus_target = args[11].value
                speed_calls.append(speed)
                for index in range(count):
                    result = results[index]
                    angle = angles[index]
                    result.target_index = 0
                    result.slingshots = 0
                    result.max_slingshots = 0
                    result.flight_frames = 10.0
                    if dt == 0.25 and count > 1:
                        result.miss = 0.2 if angle < 0.5 else 0.1
                    elif dt == 0.25:
                        result.miss = 0.1
                    elif dt == 0.04 and count == 16:
                        distance_from_zero = abs((angle + 180.0) % 360.0 - 180.0)
                        radius = 0.001 if speed == 6.0 else (0.3 if speed == 8.0 else 0.0)
                        result.miss = 0.5 if distance_from_zero < radius else 1e30
                    elif dt == 0.04 and count == 2:
                        result.miss = 3.99 if speed != 8.0 else 0.5
                    else:
                        result.miss = 0.5

        with (
            patch.object(strategy, "_FASTSIM", BatchFastSim()),
            patch.object(strategy, "_focused_direct_angles", return_value=(-0.5, 0.0, 0.5, 1.0)),
            patch.object(strategy, "_candidate_angles", return_value=(-0.5, 0.0, 0.5, 1.0)),
            patch.object(strategy, "_available_speeds", return_value=(10.0, 20.0)),
        ):
            plan = strategy.choose_informed_shot(context, (), 40.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertLessEqual(plan.speed, 8.0)
        self.assertIn(6.0, speed_calls)
        self.assertIn(8.0, speed_calls)

    def test_arena_bounds_use_dynamic_dimensions_and_margin(self) -> None:
        source = strategy._C_SOURCE
        self.assertEqual(strategy.BATTLEFIELD_W, math.sqrt(2_000_000.0 * 16.0 / 9.0))
        self.assertEqual(strategy.BATTLEFIELD_H, math.sqrt(2_000_000.0 * 9.0 / 16.0))
        self.assertIn("sqrt(2000000.0 * 16.0 / 9.0) + 500.0", source)
        self.assertIn("sqrt(2000000.0 * 9.0 / 16.0) + 500.0", source)
        self.assertNotIn("2385.0", source)
        self.assertNotIn("1560.0", source)

    def test_informed_plans_are_live_simulation_hits_with_float32_origin(self) -> None:
        scenes = (
            (
                Point(100.125, 100.25),
                (Point(320.0, 100.25), Point(100.0, 390.0)),
                (Planet(230.0, 270.0, 24.0, 9000.0), Planet(390.0, 250.0, 30.0, 12000.0)),
            ),
            (
                Point(80.0, 120.0),
                (Point(300.0, 120.0), Point(80.0, 360.0)),
                (Planet(200.0, 280.0, 22.0, 8000.0), Planet(360.0, 260.0, 28.0, 11000.0)),
            ),
        )
        for shot_number, (origin, enemies, planets) in enumerate(scenes):
            with self.subTest(scene=shot_number):
                context = AimContext(origin, enemies, shot_number)
                plan = strategy.choose_informed_shot(context, planets, 40.0)
                self.assertIsNotNone(plan)
                assert plan is not None
                launch_angle = float(f"{plan.angle:.4f}")
                quantized_origin = struct.unpack("<ff", struct.pack("<ff", origin.x, origin.y))
                hit_index, miss, _ = strategy.simulate_live_shot(
                    quantized_origin[0], quantized_origin[1], launch_angle, plan.speed, planets, enemies
                )
                self.assertGreaterEqual(hit_index, 0)
                self.assertLessEqual(miss, strategy.PLAYER_RADIUS)

    def test_live_simulation_verifies_float32_origin_hit(self) -> None:
        origin = Point(100.125, 100.25)
        enemies = (Point(320.0, 100.25),)
        quantized = struct.unpack("<ff", struct.pack("<ff", origin.x, origin.y))

        hit_index, miss, _ = strategy.simulate_live_shot(
            quantized[0], quantized[1], 0.0, 40.0, (), enemies
        )

        self.assertEqual(hit_index, 0)
        self.assertLessEqual(miss, strategy.PLAYER_RADIUS)

    def test_close_clear_target_prefers_low_energy_speed(self) -> None:
        context = AimContext(Point(120.0, 120.0), (Point(220.0, 120.0),), 0)
        plan = strategy.choose_informed_shot(context, (), 40.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertLessEqual(plan.speed, 12.0)
        self.assertGreaterEqual(plan.speed, 0.01)
        hit_index, miss, _ = strategy.simulate_live_shot(
            context.origin.x, context.origin.y, plan.angle, plan.speed, (), context.enemies
        )
        self.assertEqual(hit_index, 0)
        self.assertLessEqual(miss, strategy.PLAYER_RADIUS)

    def test_required_slingshot_count_is_preserved_in_plan(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(100.0, 350.0),), 0, 1)
        planets = (Planet(190.0, 210.0, 20.0, 30_000.0),)

        plan = strategy.choose_informed_shot(context, planets, 40.0)

        if plan is not None:
            self.assertGreaterEqual(plan.slingshots, context.min_slingshots)

    def test_informed_planner_returns_none_below_minimum_energy(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(300.0, 100.0),), 0)

        self.assertIsNone(strategy.choose_informed_shot(context, (), 4.99))

    def test_informed_planner_returns_none_without_targets(self) -> None:
        context = AimContext(Point(100.0, 100.0), (), 0)

        self.assertIsNone(strategy.choose_informed_shot(context, (), 20.0))

    def test_early_hidden_exploration_prefers_low_speed_inward_angles(self) -> None:
        origin = Point(50.0, 50.0)
        context = AimContext(origin, (Point(12.0, 12.0), Point(400.0, 300.0)), 0)
        plan = strategy.choose_hidden_shot(context, GravityField(), 20.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertLessEqual(plan.speed, 12.0)
        rad = math.radians(plan.angle)
        self.assertGreater(math.cos(rad) + (-math.sin(rad)), 0.0)

    def test_hidden_plans_have_normalized_angles(self) -> None:
        context = AimContext(Point(100.0, 100.0), (Point(240.0, 160.0),), 0)
        plan = strategy.choose_hidden_shot(context, GravityField(), 20.0)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertGreaterEqual(plan.angle, 0.0)
        self.assertLess(plan.angle, 360.0)

    def test_hidden_planner_respects_engaged_target(self) -> None:
        origin = Point(100.0, 100.0)
        first, engaged = Point(130.0, 100.0), Point(100.0, 180.0)
        context = AimContext(origin, (first, engaged), 0)
        forced = ShotPlan(270.0, 10.0, False, engaged)
        with patch.object(strategy, "_exploration_shot", return_value=forced):
            plan = strategy.choose_hidden_shot(context, GravityField(), 20.0, engaged_target=engaged)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.target, engaged)

    def test_informed_grid_scalar_and_batch_match_bitwise_for_tails(self) -> None:
        """Given a populated informed grid, When sampling tails, Then scalar and batch agree exactly."""
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        int_pointer = strategy.ctypes.POINTER(strategy.ctypes.c_int)
        fastsim.eval_informed_scalar.argtypes = [
            strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_int,
            pointer, pointer, pointer, pointer, pointer, strategy.ctypes.c_int,
            pointer, pointer, strategy.ctypes.c_int, strategy.ctypes.c_int, pointer,
            strategy.ctypes.c_double, strategy.ctypes.c_double, strategy.ctypes.c_double,
            strategy.ctypes.c_int, strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy._CEvalResult),
        ]
        planets = (
            (629.2155519805566, 724.6491338948888, 20.669398960037807, 883.0464404412726),
            (405.6506323311681, 279.5188437523763, 28.449733643070672, 2302.6854361161754),
            (1604.6584060280939, 332.9382002933957, 32.731170483274, 3506.5869202329973),
            (693.7717405990619, 800.9293112347366, 20.498478701570296, 861.3207165333688),
            (275.13427493064756, 133.95063562054185, 26.357205261642676, 1831.041030514838),
            (183.46424235364614, 580.7886208567581, 35.21343144365281, 4366.415334088228),
            (1386.2989622807538, 1011.1624120082712, 31.29303778116267, 3064.3839102711213),
            (859.0405459212815, 549.2062071203114, 24.376995863568503, 1448.5735496558311),
            (1043.4766929894024, 758.3521708027315, 31.47683456143217, 3118.696798055968),
            (1481.899383449246, 613.6696203046724, 32.577478817001676, 3457.422175576754),
            (1547.4987156959126, 948.0101975355649, 25.49532876605882, 1657.2264259549943),
            (494.82570790489865, 157.0994826224225, 39.3080428518858, 6073.5730940099875),
            (1656.7455342411565, 1019.7192765741786, 24.31061186097125, 1436.7713803934907),
            (1697.540530323711, 378.89447146088446, 30.343724494028706, 2793.872993123457),
            (450.16233796754614, 514.4717146988, 25.65134412872202, 1687.8365261613949),
            (1843.3727445198767, 596.626604006397, 27.786249289189584, 2145.308646881461),
            (1045.4151640893926, 342.7951597109288, 38.80537346881133, 5843.53436657702),
            (1441.2982731810962, 789.6811491661952, 38.44057645576102, 5680.279099352536),
            (667.591257214399, 348.63910694648223, 28.81365690790753, 2392.187087419357),
            (1822.3606473639802, 139.96838851755248, 23.384582001429322, 1278.7593846013365),
            (494.5308742944951, 970.7099775992162, 35.05889838331328, 4309.1816010049415),
            (823.1030572236449, 120.12245064740932, 35.73140221449146, 4561.946406721829),
            (1761.6557509770362, 1024.1486522192522, 35.40275312746072, 4437.221513261218),
            (452.7123553579527, 256.3460195111691, 22.373958212497627, 1120.0269373787137),
        )
        count = len(planets)
        doubles = strategy.ctypes.c_double * count
        px = doubles(*(planet[0] for planet in planets))
        py = doubles(*(planet[1] for planet in planets))
        radii = doubles(*(planet[2] for planet in planets))
        radii_sq = doubles(*(planet[2] ** 2 for planet in planets))
        masses = doubles(*(planet[3] for planet in planets))
        enemy_x = (strategy.ctypes.c_double * 1)(984.4461669921875)
        enemy_y = (strategy.ctypes.c_double * 1)(131.1145782470703)
        angle = (strategy.ctypes.c_double * 1)(0.0)
        eval_result = (strategy._CEvalResult * 1)()
        fastsim.eval_informed_scalar(
            1057.199462890625, 101.07128143310547, count, px, py, radii,
            radii_sq, masses, 1, enemy_x, enemy_y, -1, 1, angle,
            12.0, 0.04, 10.0, 0, 1, eval_result,
        )

        points = (
            (629.2155519805566, 724.6491338948888),
            (634.2155519805566, 724.6491338948888),
            (-500.0, -500.0), (-509.9, -509.9), (-500.1, -500.1),
            (2380.0, 1550.0), (2390.0, 1550.0), (2380.0, 1560.0),
            (2380.0, 1570.0), (2380.0, 1569.9),
            (-510.1, -510.1), (2380.5, 1549.5),
        )
        fastsim.sample_informed_grid_scalar.argtypes = [
            strategy.ctypes.c_int, pointer, pointer, pointer, pointer, int_pointer,
        ]
        fastsim.sample_informed_grid_batch.argtypes = fastsim.sample_informed_grid_scalar.argtypes
        fastsim.sample_informed_grid_avx512.argtypes = fastsim.sample_informed_grid_scalar.argtypes
        fastsim.sample_informed_grid_avx512.restype = strategy.ctypes.c_int
        fastsim.informed_grid_avx512_supported.argtypes = []
        fastsim.informed_grid_avx512_supported.restype = strategy.ctypes.c_int
        fastsim.informed_grid_simd_chunk_count.argtypes = []
        fastsim.informed_grid_simd_chunk_count.restype = strategy.ctypes.c_ulonglong
        for size in range(1, 18):
            with self.subTest(count=size):
                selected = tuple(points[index % len(points)] for index in range(size))
                x = (strategy.ctypes.c_double * size)(*(point[0] for point in selected))
                y = (strategy.ctypes.c_double * size)(*(point[1] for point in selected))
                expected_ax = (strategy.ctypes.c_double * size)()
                expected_ay = (strategy.ctypes.c_double * size)()
                expected_eligible = (strategy.ctypes.c_int * size)()
                actual_ax = (strategy.ctypes.c_double * size)()
                actual_ay = (strategy.ctypes.c_double * size)()
                actual_eligible = (strategy.ctypes.c_int * size)()
                before = fastsim.informed_grid_simd_chunk_count()
                fastsim.sample_informed_grid_scalar(size, x, y, expected_ax, expected_ay, expected_eligible)
                self.assertEqual(fastsim.informed_grid_simd_chunk_count(), before)
                fastsim.sample_informed_grid_batch(size, x, y, actual_ax, actual_ay, actual_eligible)
                after = fastsim.informed_grid_simd_chunk_count()
                if fastsim.informed_grid_avx512_supported():
                    self.assertGreater(after, before)
                self.assertEqual(tuple(struct.pack("=d", value) for value in actual_ax),
                                 tuple(struct.pack("=d", value) for value in expected_ax))
                self.assertEqual(tuple(struct.pack("=d", value) for value in actual_ay),
                                 tuple(struct.pack("=d", value) for value in expected_ay))
                self.assertEqual(tuple(actual_eligible), tuple(expected_eligible))
                if size >= 14:
                    self.assertEqual(actual_eligible[0], 0)
                    self.assertEqual(actual_eligible[1], 0)
                for index, eligible in enumerate(actual_eligible):
                    if eligible == 0:
                        self.assertEqual(actual_ax[index], 0.0)
                        self.assertEqual(actual_ay[index], 0.0)
                if fastsim.informed_grid_avx512_supported() and size <= 8:
                    direct_ax = (strategy.ctypes.c_double * size)()
                    direct_ay = (strategy.ctypes.c_double * size)()
                    direct_eligible = (strategy.ctypes.c_int * size)()
                    self.assertEqual(fastsim.sample_informed_grid_avx512(
                        size, x, y, direct_ax, direct_ay, direct_eligible,
                    ), 1)
                    self.assertEqual(tuple(struct.pack("=d", value) for value in direct_ax),
                                     tuple(struct.pack("=d", value) for value in expected_ax))
                    self.assertEqual(tuple(struct.pack("=d", value) for value in direct_ay),
                                     tuple(struct.pack("=d", value) for value in expected_ay))
                    self.assertEqual(tuple(direct_eligible), tuple(expected_eligible))

    def test_single_angle_eval_batch_matches_generic_scalar(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        argtypes = self._reuse_argtypes()
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        planet_x = (strategy.ctypes.c_double * 1)(200.0)
        planet_y = (strategy.ctypes.c_double * 1)(500.0)
        radius = (strategy.ctypes.c_double * 1)(20.0)
        radius_sq = (strategy.ctypes.c_double * 1)(400.0)
        mass = (strategy.ctypes.c_double * 1)(2000.0)
        outcomes: set[bool] = set()

        for count in (0, 1, 24, 64):
            planet_xs = (strategy.ctypes.c_double * max(count, 1))(
                *(200.0 + index * 20.0 for index in range(count)),
            )
            planet_ys = (strategy.ctypes.c_double * max(count, 1))(
                *(500.0 + index * 10.0 for index in range(count)),
            )
            radii = (strategy.ctypes.c_double * max(count, 1))(*(20.0 for _ in range(count)))
            radii_sq = (strategy.ctypes.c_double * max(count, 1))(*(400.0 for _ in range(count)))
            masses = (strategy.ctypes.c_double * max(count, 1))(*(2000.0 for _ in range(count)))
            for horizon in (100.0, 400.0, 1998.0):
                for focus_target, enemy_y_value in ((-1, 100.0), (0, 100.0), (1, 150.0)):
                    with self.subTest(count=count, horizon=horizon, focus=focus_target,
                                      enemy_y=enemy_y_value):
                        enemy_x = (strategy.ctypes.c_double * 2)(300.0, 150.0)
                        enemy_y = (strategy.ctypes.c_double * 2)(100.0, enemy_y_value)
                        angles = (strategy.ctypes.c_double * 1)(0.0)
                        params = (100.0, 100.0, count, planet_xs if count else planet_x,
                                  planet_ys if count else planet_y, radii if count else radius,
                                  radii_sq if count else radius_sq, masses if count else mass,
                                  2, enemy_x, enemy_y, focus_target, 1, angles,
                                  15.0, 0.04, horizon, 0, 0)
                        actual = (strategy._CEvalResult * 1)()
                        expected = (strategy._CEvalResult * 1)()
                        fastsim.eval_informed_batch(*params, actual)
                        fastsim.eval_informed_scalar(*params, expected)
                        self.assertEqual(self._result_fields(actual[0]), self._result_fields(expected[0]))
                        outcomes.add(actual[0].miss <= 4.0)

        self.assertEqual(outcomes, {False, True})

    def test_single_angle_eval_batch_matches_scalar_for_unsupported_inputs(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        argtypes = self._reuse_argtypes()
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        angles = (strategy.ctypes.c_double * 1)(0.0)
        base = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                enemy_x, enemy_y, -1, 1, angles, 15.0, 0.04, 100.0, 0, 0)
        cases = (
            ("dt", base[:15] + (0.08,) + base[16:]),
            ("min-slingshots", base[:17] + (1,) + base[18:]),
            ("grid", base[:18] + (1,) + base[19:]),
            ("angle-count", base[:12] + (2, (strategy.ctypes.c_double * 2)(0.0, 1.0)) + base[14:]),
            ("nan-angle", base[:13] + ((strategy.ctypes.c_double * 1)(math.nan),) + base[14:]),
            ("inf-angle", base[:13] + ((strategy.ctypes.c_double * 1)(math.inf),) + base[14:]),
            ("nonfinite-scene", (math.nan,) + base[1:]),
        )
        for label, params in cases:
            with self.subTest(case=label):
                actual = (strategy._CEvalResult * max(params[12], 1))()
                expected = (strategy._CEvalResult * max(params[12], 1))()
                fastsim.eval_informed_batch(*params, actual)
                fastsim.eval_informed_scalar(*params, expected)
                self.assertEqual(tuple(map(self._result_fields, actual)),
                                 tuple(map(self._result_fields, expected)))

    def test_single_angle_eval_batch_matches_scalar_for_multicount_and_out_of_domain(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_batch.argtypes = self._reuse_argtypes()
        fastsim.eval_informed_scalar.argtypes = self._reuse_argtypes()
        empty = (strategy.ctypes.c_double * 1)(0.0)
        enemy_x = (strategy.ctypes.c_double * 1)(300.0)
        enemy_y = (strategy.ctypes.c_double * 1)(100.0)
        one_angle = (strategy.ctypes.c_double * 1)(0.0)
        two_angles = (strategy.ctypes.c_double * 2)(0.0, 1.0)
        base = (100.0, 100.0, 0, empty, empty, empty, empty, empty, 1,
                enemy_x, enemy_y, 1, 1, one_angle, 15.0, 0.04, 100.0, 0, 0)
        cases = (
            ("multicount", base[:12] + (2, two_angles) + base[14:]),
            ("out-of-domain-origin", (-501.0,) + base[1:]),
        )
        for label, params in cases:
            with self.subTest(case=label):
                actual = (strategy._CEvalResult * params[12])()
                expected = (strategy._CEvalResult * params[12])()
                fastsim.eval_informed_batch(*params, actual)
                fastsim.eval_informed_scalar(*params, expected)
                self.assertEqual(tuple(map(self._result_fields, actual)),
                                 tuple(map(self._result_fields, expected)))


    def test_informed_grid_rebuild_counter_tracks_physical_scene_only(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_scalar.argtypes = self._reuse_argtypes()
        fastsim.get_informed_grid_rebuild_calls.argtypes = []
        fastsim.get_informed_grid_rebuild_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_informed_grid_rebuild_calls.argtypes = []
        fastsim.reset_informed_grid_rebuild_calls.restype = None

        def evaluate_scene(shift: float, min_slingshots: int) -> None:
            count = 3
            doubles = strategy.ctypes.c_double * count
            px = doubles(300.0 + shift, 700.0, 1200.0)
            py = doubles(300.0, 700.0, 400.0)
            radii = doubles(24.0, 30.0, 18.0)
            radii_sq = doubles(576.0, 900.0, 324.0)
            masses = doubles(1800.0, 2400.0, 1400.0)
            enemy_x = (strategy.ctypes.c_double * 1)(1800.0)
            enemy_y = (strategy.ctypes.c_double * 1)(800.0)
            angle = (strategy.ctypes.c_double * 1)(0.25)
            output = (strategy._CEvalResult * 1)()
            fastsim.eval_informed_scalar(
                100.0, 100.0, count, px, py, radii, radii_sq, masses,
                1, enemy_x, enemy_y, -1, 1, angle, 15.0, 0.04, 100.0,
                min_slingshots, 1, output,
            )

        fastsim.reset_informed_grid_rebuild_calls()
        evaluate_scene(0.0, 0)
        after_a = fastsim.get_informed_grid_rebuild_calls()

        evaluate_scene(13.0, 0)
        after_b = fastsim.get_informed_grid_rebuild_calls()
        self.assertEqual(after_b - after_a, 1)
        for min_slingshots in (0, 1, 2, 0):
            evaluate_scene(13.0, min_slingshots)
        after_modes = fastsim.get_informed_grid_rebuild_calls()
        self.assertEqual(after_modes - after_b, 0)

        before_c = fastsim.get_informed_grid_rebuild_calls()
        evaluate_scene(26.0, 0)
        self.assertEqual(fastsim.get_informed_grid_rebuild_calls() - before_c, 1)

    def test_informed_grid_mass_change_invalidates_physical_scene_cache(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_scalar.argtypes = self._reuse_argtypes()
        fastsim.get_informed_grid_rebuild_calls.argtypes = []
        fastsim.get_informed_grid_rebuild_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_informed_grid_rebuild_calls.argtypes = []
        fastsim.reset_informed_grid_rebuild_calls.restype = None
        count = 1
        doubles = strategy.ctypes.c_double * count
        px, py, radii = doubles(300.0), doubles(300.0), doubles(24.0)
        masses = doubles(1800.0)
        enemy_x, enemy_y = doubles(1800.0), doubles(800.0)
        angle = doubles(0.25)

        def evaluate() -> None:
            output = (strategy._CEvalResult * 1)()
            fastsim.eval_informed_scalar(
                100.0, 100.0, count, px, py, radii, doubles(576.0), masses,
                1, enemy_x, enemy_y, -1, 1, angle, 15.0, 0.04, 100.0, 0, 1, output,
            )

        fastsim.reset_informed_grid_rebuild_calls()
        evaluate()
        after_first = fastsim.get_informed_grid_rebuild_calls()
        masses[0] = 3600.0
        evaluate()
        self.assertEqual(fastsim.get_informed_grid_rebuild_calls() - after_first, 1)

        fastsim.ensure_informed_grid_snapshot.argtypes = [
            strategy.ctypes.c_int, strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
        ]
        grid_count = 290 * 208
        ax = (strategy.ctypes.c_float * grid_count)()
        ay = (strategy.ctypes.c_float * grid_count)()
        close = (strategy.ctypes.c_ulonglong * grid_count)()
        flyby = (strategy.ctypes.c_ulonglong * grid_count)()
        before_snapshot_mass_change = fastsim.get_informed_grid_rebuild_calls()
        masses[0] = 5400.0
        fastsim.ensure_informed_grid_snapshot(
            0, count, px, py, radii, masses, ax, ay, close, flyby,
        )
        self.assertEqual(
            fastsim.get_informed_grid_rebuild_calls() - before_snapshot_mass_change, 1,
        )

    def test_informed_grid_geometry_alias_invalidates_weighted_signature(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.get_informed_grid_rebuild_calls.argtypes = []
        fastsim.get_informed_grid_rebuild_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_informed_grid_rebuild_calls.argtypes = []
        fastsim.reset_informed_grid_rebuild_calls.restype = None
        pointer = strategy.ctypes.POINTER(strategy.ctypes.c_double)
        floats = strategy.ctypes.POINTER(strategy.ctypes.c_float)
        masks = strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong)
        args = [strategy.ctypes.c_int, strategy.ctypes.c_int, pointer, pointer, pointer, pointer,
                floats, floats, masks, masks]
        fastsim.ensure_informed_grid_snapshot.argtypes = args
        fastsim.ensure_informed_grid_snapshot_avx512.argtypes = [
            strategy.ctypes.c_int, *args[1:],
        ]
        count = 290 * 208
        doubles = strategy.ctypes.c_double * 1
        float_grid = strategy.ctypes.c_float * count
        mask_grid = strategy.ctypes.c_ulonglong * count
        px, py, radii, masses = doubles(300.0), doubles(300.0), doubles(24.0), doubles(1800.0)
        ax_a, ay_a, close_a, flyby_a = float_grid(), float_grid(), mask_grid(), mask_grid()
        ax_b, ay_b, close_b, flyby_b = float_grid(), float_grid(), mask_grid(), mask_grid()

        # The previous weighted signature adds x + 1.4*y + 3.1*radius for one planet.
        # Moving x by +7 and y by -5 leaves it unchanged despite changing geometry.
        old_signature_a = 1337.0 + px[0] + py[0] * 1.4 + radii[0] * 3.1
        px_b, py_b = doubles(px[0] + 7.0), doubles(py[0] - 5.0)
        old_signature_b = 1337.0 + px_b[0] + py_b[0] * 1.4 + radii[0] * 3.1
        self.assertEqual(old_signature_a, old_signature_b)

        fastsim.reset_informed_grid_rebuild_calls()
        self.assertEqual(fastsim.ensure_informed_grid_snapshot(
            0, 1, px, py, radii, masses, ax_a, ay_a, close_a, flyby_a,
        ), 1)
        after_a = fastsim.get_informed_grid_rebuild_calls()
        self.assertEqual(fastsim.ensure_informed_grid_snapshot_avx512(
            0, 1, px, py, radii, masses, ax_b, ay_b, close_b, flyby_b,
        ), 0)
        self.assertEqual(fastsim.get_informed_grid_rebuild_calls(), after_a)

        dispatch_result = fastsim.ensure_informed_grid_snapshot_avx512(
            0, 1, px_b, py_b, radii, masses, ax_b, ay_b, close_b, flyby_b,
        )
        self.assertIn(dispatch_result, (0, 1))
        after_b = fastsim.get_informed_grid_rebuild_calls()
        self.assertEqual(after_b - after_a, 1)
        self.assertNotEqual(bytes(ax_a), bytes(ax_b))
        self.assertNotEqual(bytes(ay_a), bytes(ay_b))

        self.assertEqual(fastsim.ensure_informed_grid_snapshot(
            0, 1, px, py, radii, masses, ax_b, ay_b, close_b, flyby_b,
        ), 1)
        self.assertEqual(fastsim.get_informed_grid_rebuild_calls() - after_b, 1)
        self.assertEqual(bytes(ax_a), bytes(ax_b))
        self.assertEqual(bytes(ay_a), bytes(ay_b))

    def test_informed_grid_scalar_reference_snapshot_is_complete(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        doubles = strategy.ctypes.c_double * 3
        px = doubles(313.0, 700.0, 1200.0)
        py = doubles(300.0, 700.0, 400.0)
        radii = doubles(24.0, 30.0, 18.0)
        masses = doubles(1800.0, 2400.0, 1400.0)
        count = 290 * 208
        floats = strategy.ctypes.c_float * count
        masks = strategy.ctypes.c_ulonglong * count
        ref_ax, ref_ay = floats(), floats()
        ref_close, ref_flyby = masks(), masks()
        selected_ax, selected_ay = floats(), floats()
        selected_close, selected_flyby = masks(), masks()
        fastsim.ensure_informed_grid_scalar_reference.argtypes = [
            strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
        ]
        fastsim.ensure_informed_grid_snapshot.argtypes = [
            strategy.ctypes.c_int,
            strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
        ]
        fastsim.ensure_informed_grid_scalar_reference(
            3, px, py, radii, masses, ref_ax, ref_ay, ref_close, ref_flyby,
        )
        self.assertEqual(
            fastsim.ensure_informed_grid_snapshot(
                0, 3, px, py, radii, masses,
                selected_ax, selected_ay, selected_close, selected_flyby,
            ),
            1,
        )
        self.assertEqual(bytes(ref_ax), bytes(selected_ax))
        self.assertEqual(bytes(ref_ay), bytes(selected_ay))
        self.assertEqual(tuple(ref_close), tuple(selected_close))
        self.assertEqual(tuple(ref_flyby), tuple(selected_flyby))

    def test_informed_grid_cache_caps_planets_before_signature(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.get_informed_grid_rebuild_calls.argtypes = []
        fastsim.get_informed_grid_rebuild_calls.restype = strategy.ctypes.c_ulonglong
        fastsim.reset_informed_grid_rebuild_calls.argtypes = []
        fastsim.reset_informed_grid_rebuild_calls.restype = None
        fastsim.ensure_informed_grid_snapshot.argtypes = [
            strategy.ctypes.c_int,
            strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_float),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
            strategy.ctypes.POINTER(strategy.ctypes.c_ulonglong),
        ]
        count = 65
        doubles = strategy.ctypes.c_double * count
        px = doubles(*(100.0 + 17.0 * i for i in range(count)))
        py = doubles(*(200.0 + 11.0 * i for i in range(count)))
        radii = doubles(*(10.0 + i for i in range(count)))
        masses = doubles(*(1000.0 + i for i in range(count)))
        px[64], py[64], radii[64], masses[64] = 1e9, -1e9, 1e8, 1e12
        grid_count = 290 * 208
        floats = strategy.ctypes.c_float * grid_count
        masks = strategy.ctypes.c_ulonglong * grid_count
        ax, ay, close_mask, flyby_mask = floats(), floats(), masks(), masks()
        fastsim.reset_informed_grid_rebuild_calls()
        self.assertEqual(fastsim.ensure_informed_grid_snapshot(
            0, 64, px, py, radii, masses, ax, ay, close_mask, flyby_mask,
        ), 1)
        after_64 = fastsim.get_informed_grid_rebuild_calls()
        self.assertEqual(fastsim.ensure_informed_grid_snapshot(
            0, 65, px, py, radii, masses, ax, ay, close_mask, flyby_mask,
        ), 1)
        self.assertEqual(fastsim.get_informed_grid_rebuild_calls(), after_64)

    def test_informed_grid_required_mode_preserves_ordinary_envelope_samples(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        fastsim.eval_informed_scalar.argtypes = self._reuse_argtypes()
        fastsim.sample_informed_grid_scalar.argtypes = [
            strategy.ctypes.c_int,
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_double),
            strategy.ctypes.POINTER(strategy.ctypes.c_int),
        ]
        doubles = strategy.ctypes.c_double * 3
        px = doubles(313.0, 700.0, 1200.0)
        py = doubles(300.0, 700.0, 400.0)
        radii = doubles(24.0, 30.0, 18.0)
        radii_sq = doubles(576.0, 900.0, 324.0)
        masses = doubles(1800.0, 2400.0, 1400.0)
        enemy_x = (strategy.ctypes.c_double * 1)(1800.0)
        enemy_y = (strategy.ctypes.c_double * 1)(800.0)
        angle = (strategy.ctypes.c_double * 1)(0.25)
        output = (strategy._CEvalResult * 1)()

        def evaluate_mode(min_slingshots: int) -> None:
            fastsim.eval_informed_scalar(
                100.0, 100.0, 3, px, py, radii, radii_sq, masses,
                1, enemy_x, enemy_y, -1, 1, angle, 15.0, 0.04, 100.0,
                min_slingshots, 1, output,
            )

        evaluate_mode(0)
        sample_x = (strategy.ctypes.c_double * 1)(400.0)
        sample_y = (strategy.ctypes.c_double * 1)(300.0)
        ax_before = (strategy.ctypes.c_double * 1)()
        ay_before = (strategy.ctypes.c_double * 1)()
        eligible_before = (strategy.ctypes.c_int * 1)()
        fastsim.sample_informed_grid_scalar(1, sample_x, sample_y, ax_before, ay_before, eligible_before)
        self.assertEqual(eligible_before[0], 1)

        evaluate_mode(1)

        ax_after = (strategy.ctypes.c_double * 1)()
        ay_after = (strategy.ctypes.c_double * 1)()
        eligible_after = (strategy.ctypes.c_int * 1)()
        fastsim.sample_informed_grid_scalar(1, sample_x, sample_y, ax_after, ay_after, eligible_after)
        self.assertEqual(eligible_after[0], 1)
        self.assertEqual(struct.pack("=d", ax_before[0]), struct.pack("=d", ax_after[0]))
        self.assertEqual(struct.pack("=d", ay_before[0]), struct.pack("=d", ay_after[0]))

    def test_informed_grid_modes_preserve_all_field_batch_scalar_parity(self) -> None:
        fastsim = strategy._FASTSIM
        self.assertIsNotNone(fastsim)
        assert fastsim is not None
        argtypes = self._reuse_argtypes()
        fastsim.eval_informed_batch.argtypes = argtypes
        fastsim.eval_informed_scalar.argtypes = argtypes
        planets = ((300.0, 300.0, 24.0, 1800.0),
                   (700.0, 700.0, 30.0, 2400.0),
                   (1200.0, 400.0, 18.0, 1400.0))
        doubles = strategy.ctypes.c_double * len(planets)
        px = doubles(*(p[0] for p in planets))
        py = doubles(*(p[1] for p in planets))
        radii = doubles(*(p[2] for p in planets))
        radii_sq = doubles(*(p[2] ** 2 for p in planets))
        masses = doubles(*(p[3] for p in planets))
        enemy_x = (strategy.ctypes.c_double * 1)(1800.0)
        enemy_y = (strategy.ctypes.c_double * 1)(800.0)
        angle_values = (0.25, 0.50, 45.0, 90.0, 135.0, 180.0, 225.0, 315.0)
        angles = (strategy.ctypes.c_double * len(angle_values))(*angle_values)

        for dt, use_grid in ((0.25, 1), (0.50, 1), (0.04, 0)):
            for horizon in (100.0, 1998.0):
                for min_slingshots in (0, 1, 2, 0):
                    with self.subTest(dt=dt, grid=use_grid, horizon=horizon,
                                      min_slingshots=min_slingshots):
                        params = (100.0, 100.0, len(planets), px, py, radii, radii_sq, masses,
                                  1, enemy_x, enemy_y, -1, len(angle_values), angles, 15.0, dt, horizon,
                                  min_slingshots, use_grid)
                        actual = (strategy._CEvalResult * len(angle_values))()
                        expected = (strategy._CEvalResult * len(angle_values))()
                        fastsim.eval_informed_batch(*params, actual)
                        fastsim.eval_informed_scalar(*params, expected)
                        self.assertEqual(tuple(map(self._result_fields, actual)),
                                         tuple(map(self._result_fields, expected)))


if __name__ == "__main__":
    unittest.main()
