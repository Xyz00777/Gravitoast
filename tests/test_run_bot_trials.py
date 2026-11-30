from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_bot_trials as trials
from shot_models import RawShotEvents, ShotLaunch
from shot_normalization import normalize_shot_events
from shot_telemetry import ShotArtifactError
from trial_errors import TestServerAnchorError

ROOT = Path(__file__).resolve().parents[1]
SERVER_SOURCE = Path(os.environ.get("NW_SERVER_SOURCE", ROOT.parent / "NewtonWars"))


def lifecycle() -> str:
    return "\n".join((
        'BOTTEST_SHOT_LAUNCH 1 1 1 1 0 1 10 20 100 100 Alpha primary',
        'BOTTEST_SHOT_END 2 1 1 1 player 10',
        'BOTTEST_SHOT_HIT 3 1 1 1 1 2 0 4 400 300 1',
        'BOTTEST_SCORE 4 1 1 primary 1 0 1 2 1 Alpha Beta',
    ))


class ShotArtifactTests(unittest.TestCase):
    def test_zero_speed_round_trips_and_invalid_speeds_are_rejected(self) -> None:
        output = lifecycle().replace("1 1 0 1 10 20 100 100 Alpha primary", "1 1 0 1 10 0 100 100 Alpha primary")

        records, _summary = trials.parse_shot_events(output, trace_enabled=False)
        self.assertEqual(records[0].speed, 0.0)
        launch = ShotLaunch(1, 1, 0, 1, 1, 10.0, 0.0, 100.0, 100.0, "Alpha", "primary", 1)
        normalized, _summary = normalize_shot_events(
            RawShotEvents((launch,), (), (), (), (), (), ()), trace_enabled=False
        )
        self.assertEqual(normalized[0].speed, 0.0)

        for speed in ("-0.1", "nan", "50.1"):
            with self.subTest(speed=speed), self.assertRaises(ShotArtifactError):
                trials.parse_shot_events(
                    lifecycle().replace("1 1 0 1 10 20 100 100 Alpha primary", f"1 1 0 1 10 {speed} 100 100 Alpha primary"),
                    trace_enabled=False,
                )

    def test_normal_hit_normalizes_once_and_recomputes_metrics(self) -> None:
        records, summary = trials.parse_shot_events(lifecycle(), trace_enabled=False)
        validated = trials.validate_shot_artifacts(records, summary)
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0].shot_id, 1)
        self.assertEqual(validated[0].first_terminal, "player")
        self.assertTrue(validated[0].opponent_hit)
        self.assertEqual(summary.resolved_launches, 1)
        self.assertEqual(summary.opponent_hit_rate, 1.0)
        self.assertIsNone(validated[0].path)

    def test_score_row_with_player_terminal_but_no_hit_event_is_rejected(self) -> None:
        output = "\n".join((
            'BOTTEST_SHOT_LAUNCH 1 1 17 0 15 1 341.9327 10 322.782212 647.768401 TrialBot02 primary',
            'BOTTEST_SHOT_END 2 656 17 1 player 25',
            'BOTTEST_SCORE 3 656 1 primary 17 0 0 1 2 TrialBot02 TrialBot01',
        ))
        with self.assertRaisesRegex(ShotArtifactError, "player terminal is missing hit attribution"):
            records, summary = trials.parse_shot_events(output, trace_enabled=False)
            trials.validate_shot_artifacts(records, summary)

    def test_primary_score_award_must_match_actual_hit_identity(self) -> None:
        output = lifecycle().replace("primary 1 0 1 2 1", "primary 1 0 1 3 1")
        with self.assertRaisesRegex(ShotArtifactError, "score award has no matching opponent hit"):
            trials.parse_shot_events(output, trace_enabled=False)

    def test_debris_score_is_reconciled_separately_from_primary_shots(self) -> None:
        output = "\n".join((
            'BOTTEST_DEBRIS_LAUNCH 1 1 1 11 0 3',
            'BOTTEST_DEBRIS_HIT 2 10 1 11 0 1 0',
            'BOTTEST_SCORE 3 10 1 debris 0 11 0 1 1 Alpha Beta',
        ))
        records, summary = trials.parse_shot_events(output, trace_enabled=False)
        validated = trials.validate_shot_artifacts(records, summary)
        self.assertEqual(validated, ())
        self.assertEqual(summary.score_rows, 1)
        self.assertEqual(summary.primary_score_rows, 0)
        self.assertEqual(summary.debris_score_rows, 1)
        self.assertEqual(summary.reconciled_score_rows, 1)
        self.assertEqual(summary.debris_hit_events, 1)

    def test_same_tick_planet_terminal_then_hit_is_one_resolved_opponent_hit(self) -> None:
        output = lifecycle().replace("player 10", "planet 10")
        records, summary = trials.parse_shot_events(output, trace_enabled=False)
        validated = trials.validate_shot_artifacts(records, summary)
        self.assertEqual(validated[0].first_terminal, "planet")
        self.assertEqual(summary.opponent_hit_shots, 1)
        self.assertEqual(summary.terminal_counts.planet, 1)

    def test_self_hit_is_separate_from_opponent_hit_probability(self) -> None:
        output = "\n".join((
            'BOTTEST_SHOT_LAUNCH 1 1 1 0 0 1 10 20 100 100 Alpha primary',
            'BOTTEST_SHOT_END 2 1 1 1 player 2',
            'BOTTEST_SHOT_HIT 3 1 1 1 0 0 1 1 100 100 1',
        ))
        records, summary = trials.parse_shot_events(output, trace_enabled=False)
        validated = trials.validate_shot_artifacts(records, summary)
        self.assertFalse(validated[0].opponent_hit)
        self.assertTrue(validated[0].self_hit)
        self.assertEqual(summary.self_hit_shots, 1)
        self.assertEqual(summary.opponent_hit_shots, 0)

    def test_malformed_lifecycles_are_rejected(self) -> None:
        malformed = (
            lifecycle().replace("BOTTEST_SHOT_LAUNCH 1", "BOTTEST_SHOT_LAUNCH x"),
            lifecycle() + "\n" + lifecycle().splitlines()[0],
            lifecycle() + "\nBOTTEST_SHOT_END 5 1 1 1 player 10",
            lifecycle().replace("player 10", "bounds 10"),
            lifecycle().replace("player 10", "trace_cap 2000"),
        )
        for output in malformed:
            with self.subTest(output=output):
                with self.assertRaises(ShotArtifactError):
                    records, summary = trials.parse_shot_events(output, trace_enabled=False)
                    trials.validate_shot_artifacts(records, summary)

    def test_slot_reuse_round_reset_and_end_censoring(self) -> None:
        output = "\n".join((
            'BOTTEST_SHOT_LAUNCH 1 1 1 1 0 1 10 20 100 100 Alpha primary',
            'BOTTEST_SHOT_CENSOR 2 1 1 1 slot_reuse',
            'BOTTEST_SHOT_LAUNCH 3 1 2 1 0 1 10 20 100 100 Alpha primary',
            'BOTTEST_ROUND 4 2 2',
        ))
        records, summary = trials.parse_shot_events(output, trace_enabled=False)
        records = trials.validate_shot_artifacts(records, summary)
        self.assertEqual([record.status for record in records], ["slot_reuse", "round_reset"])
        self.assertEqual(summary.resolved_launches, 0)
        self.assertEqual(summary.censored_launches, 2)

    def test_cap_is_resolved_non_hit_and_preserves_full_trace_only_when_enabled(self) -> None:
        output = "\n".join((
            'BOTTEST_SHOT_LAUNCH 1 1 1 0 0 1 10 20 100 100 Alpha primary',
            'BOTTEST_SHOT_END 2 1 1 1 trace_cap 2000',
        ))
        records, summary = trials.parse_shot_events(output, trace_enabled=False)
        records = trials.validate_shot_artifacts(records, summary)
        self.assertEqual(records[0].status, "resolved")
        self.assertEqual(summary.terminal_counts.trace_cap, 1)
        self.assertEqual(summary.opponent_hit_shots, 0)
        self.assertIsNone(records[0].path)

    def test_constrained_trace_retains_exact_path_and_hit_prefix(self) -> None:
        output = "\n".join((
            'BOTTEST_SHOT_LAUNCH 1 1 1 0 0 1 10 20 100 100 Alpha primary',
            'BOTTEST_SHOT_END 2 1 1 1 player 3',
            'BOTTEST_SHOT_HIT 3 1 1 1 0 1 0 2 110 100 7',
            'BOTTEST_SCORE 4 1 1 primary 1 0 0 1 1 Alpha Beta',
            'BOTTEST_SHOT_DOT 5 1 1 1 100 100',
            'BOTTEST_SHOT_DOT 6 1 1 1 105 100',
            'BOTTEST_SHOT_DOT 7 1 1 1 110 100',
        ))
        records, summary = trials.parse_shot_events(output, trace_enabled=True)
        validated = trials.validate_shot_artifacts(records, summary)
        self.assertEqual(validated[0].path, ((100.0, 100.0), (105.0, 100.0), (110.0, 100.0)))
        self.assertEqual(validated[0].hit_prefix_length, 2)

    def test_exact_planet_layout_is_trace_only_and_keeps_physical_fields(self) -> None:
        output = "\n".join("BOTTEST_PLANET 1 510.25 210.5 32.0 4096.0" for _ in range(24))
        planets = trials.parse_planet_events(output, trace_enabled=True)
        self.assertEqual((planets[0].round_id, planets[0].x, planets[0].y, planets[0].radius, planets[0].mass),
                         (1, 510.25, 210.5, 32.0, 4096.0))
        with self.assertRaises(ShotArtifactError):
            trials.parse_planet_events(output, trace_enabled=False)

    def test_bad_event_sequence_duplicate_terminal_and_nonprimary_are_rejected(self) -> None:
        bad_rows = (
            lifecycle().replace("BOTTEST_SHOT_END 2", "BOTTEST_SHOT_END 1"),
            lifecycle().replace("BOTTEST_SHOT_HIT 3 1", "BOTTEST_SHOT_HIT 3 0"),
            lifecycle() + "\nBOTTEST_SHOT_END 5 1 1 1 player 10",
            lifecycle().replace("Alpha primary", "Alpha debris"),
            lifecycle().replace("BOTTEST_SHOT_HIT 3", "BOTTEST_SHOT_HIT 2"),
        )
        for output in bad_rows:
            with self.subTest(output=output):
                with self.assertRaises(ShotArtifactError):
                    trials.parse_shot_events(output, trace_enabled=False)

    def test_launch_ids_must_increase_globally(self) -> None:
        launch = 'BOTTEST_SHOT_LAUNCH 1 1 1 1 0 1 10 20 100 100 Alpha primary'
        next_launch = 'BOTTEST_SHOT_LAUNCH 2 2 2 1 0 1 10 20 100 100 Alpha primary'
        with self.assertRaises(ShotArtifactError):
            trials.parse_shot_events(f"{next_launch}\n{launch}", trace_enabled=False)

    def test_prepare_adds_telemetry_only_to_disposable_copy(self) -> None:
        source = SERVER_SOURCE
        original = (source / "simulation.c").read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "NewtonWars"
            trials.prepare_test_server(source, destination, 64)
            copied = (destination / "simulation.c").read_text(encoding="utf-8")
            header = (destination / "simulation.h").read_text(encoding="utf-8")
            self.assertIn("BOTTEST_SHOT_LAUNCH", copied)
            self.assertIn("BOTTEST_SHOT_HIT", copied)
            self.assertIn("BOTTEST_SHOT_DOT", copied)
            self.assertIn("bottest_terminal_tick", header)
            for reason in ("player", "planet", "bounds", "trace_cap"):
                self.assertEqual(copied.count(f'bottest_terminal_reason = "{reason}"; missileEnd(s);'), 1)
        self.assertEqual((source / "simulation.c").read_bytes(), original)

    def test_prepare_clears_primary_identity_when_respawn_reuses_slot_for_debris(self) -> None:
        source = SERVER_SOURCE
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "NewtonWars"
            trials.prepare_test_server(source, destination, 64)
            code = (destination / "simulation.c").read_text(encoding="utf-8")
        debris_start = code.index("static void spawnDebris")
        debris_end = code.index("static void playerHit", debris_start)
        debris_code = code[debris_start:debris_end]
        self.assertIn("s->bottest_id = 0", debris_code)
        self.assertIn("s->bottest_kind = 0", debris_code)

    def test_summary_denominator_mismatch_is_rejected(self) -> None:
        records, summary = trials.parse_shot_events(lifecycle(), trace_enabled=False)
        with self.assertRaises(ShotArtifactError):
            trials.validate_shot_artifacts(records, summary, expected_resolved_launches=0)

    def test_prepare_anchor_mismatch_fails_before_build_or_trial(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            destination = root / "copy"
            source.mkdir()
            (source / "simulation.c").write_text("unsupported source", encoding="utf-8")
            with patch.object(trials, "build_test_server") as build, patch.object(trials, "run_trial") as run:
                with self.assertRaises(TestServerAnchorError):
                    trials.prepare_test_server(source, destination, 64)
                build.assert_not_called()
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
