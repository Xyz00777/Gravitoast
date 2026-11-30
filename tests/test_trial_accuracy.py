from __future__ import annotations

import unittest

from shot_models import ShotHit, ShotId, ShotRecord
from trial_accuracy import accuracy_for_player, parse_launch_intents


def shot_record(
    shot_id: int,
    round_id: int,
    *,
    status: str = "resolved",
    hit_events: tuple[ShotHit, ...] = (),
    name: str = "TrialBot01",
) -> ShotRecord:
    return ShotRecord(
        ShotId(shot_id), 1, 0, round_id, 1, 10.0, 20.0, 0.0, 0.0, name,
        status, "player" if hit_events else "planet", 3, (), bool(hit_events), False,
        None, None, None, None, None, hit_events, 0,
    )


class TrialAccuracyTests(unittest.TestCase):
    def test_protocol_ack_scores_only_hit_on_the_selected_target(self) -> None:
        intended = ShotHit(ShotId(7), 8, 2, 1, 2, False, 3, 100.0, 100.0, 1, 4)
        other = ShotHit(ShotId(8), 8, 2, 1, 3, False, 3, 200.0, 200.0, 1, 5)
        records = (shot_record(7, 2, hit_events=(intended,)), shot_record(8, 2, hit_events=(other,)))
        output = (
            'NW_LAUNCH_ACK {"shot_id":7,"round_id":2,"target":[100.0,100.0]}\n'
            'NW_LAUNCH_ACK {"shot_id":8,"round_id":2,"target":[100.0,100.0]}\n'
        )

        metrics = accuracy_for_player(records, output, "TrialBot01")

        self.assertEqual((metrics.planned_shots, metrics.resolved_shots), (2, 2))
        self.assertEqual((metrics.intended_hits, metrics.other_opponent_hits), (1, 1))
        self.assertEqual(metrics.intended_hit_rate, 0.5)

    def test_legacy_launch_log_matches_float_position_with_tolerance(self) -> None:
        hit = ShotHit(ShotId(4), 8, 1, 1, 2, False, 3, 101.0, 100.0, 1, 4)
        record = shot_record(4, 1, hit_events=(hit,))
        output = (
            'NW_LAUNCH {"timestamp":4.0,"origin":[0.0,0.0],"target":[100.0,100.0],'
            '"speed":20.0,"angle":10.0,"trace_count":0}\n'
        )

        metrics = accuracy_for_player((record,), output, "TrialBot01")

        self.assertEqual((metrics.planned_shots, metrics.intended_hits), (1, 1))

    def test_censored_and_unplanned_shots_do_not_enter_intended_hit_denominator(self) -> None:
        records = (shot_record(9, 3, status="round_reset"), shot_record(10, 3, name="TrialBot02"))
        output = 'NW_LAUNCH_ACK {"shot_id":9,"round_id":3,"target":[100.0,100.0]}\n'

        metrics = accuracy_for_player(records, output, "TrialBot01")

        self.assertEqual((metrics.planned_shots, metrics.resolved_shots), (1, 0))
        self.assertIsNone(metrics.intended_hit_rate)

    def test_malformed_or_absent_launch_lines_are_ignored(self) -> None:
        self.assertEqual(parse_launch_intents("NW_LAUNCH_ACK malformed\nordinary log\n"), ())


if __name__ == "__main__":
    unittest.main()
