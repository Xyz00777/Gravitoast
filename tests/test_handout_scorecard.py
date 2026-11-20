from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import handout_scorecard as scorecard


def summary(rate: float | None = 0.5, accepted_shots: int = 2) -> scorecard.Summary:
    return {
        "duration": 300,
        "seed": 42,
        "variants": [{
            "bots": [{
                "points": 12, "kills": 1, "deaths": 2, "accepted_shots": accepted_shots,
                "feedback_corrections": 3, "failures": 0, "resets": 1,
                "mean_planning_ms": 4.0, "max_planning_ms": 8.0,
                "mean_total_aim_ms": 6.0, "max_total_aim_ms": 10.0,
            }],
            "opponent_hit_shots": 1, "self_hit_shots": 0, "resolved_launches": 2,
            "opponent_hit_rate": rate, "planet_layouts": 4,
        }],
    }


class HandoutScorecardTests(unittest.TestCase):
    def create_runs(self, root: Path) -> None:
        for name in sorted(scorecard.expected_runs()):
            directory = root / name
            directory.mkdir(parents=True)
            (directory / "summary.json").write_text(json.dumps(summary()), encoding="utf-8")

    def test_exactly_fifteen_valid_runs_write_csv_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "runs"
            output = Path(temporary) / "out"
            root.mkdir()
            self.create_runs(root)

            rows = scorecard.build(root, output)

            self.assertEqual(len(rows), 15)
            self.assertTrue((output / "comparison.csv").is_file())
            self.assertTrue((output / "comparison.md").is_file())

    def test_missing_run_fails_with_run_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_runs(root)
            missing = "current-visible"
            (root / missing / "summary.json").unlink()
            (root / missing).rmdir()

            with self.assertRaisesRegex(scorecard.ScorecardError, missing):
                scorecard.build(root, root / "out")

    def test_duplicate_run_key_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_runs(root)
            duplicate = root / "nested" / "current-visible"
            duplicate.mkdir(parents=True)
            (duplicate / "summary.json").write_text(json.dumps(summary()), encoding="utf-8")

            with self.assertRaisesRegex(scorecard.ScorecardError, "duplicate run key"):
                scorecard.discover_runs(root)

    def test_wrong_duration_or_seed_fails(self) -> None:
        for values in ({"duration": 299}, {"seed": 7}):
            with self.subTest(values=values), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                self.create_runs(root)
                first = root / "current-visible" / "summary.json"
                report = summary()
                if "duration" in values:
                    report["duration"] = values["duration"]
                if "seed" in values:
                    report["seed"] = values["seed"]
                first.write_text(json.dumps(report), encoding="utf-8")

                with self.assertRaisesRegex(scorecard.ScorecardError, "duration=300 and seed=42"):
                    scorecard.build(root, root / "out")

    def test_null_denominators_stay_empty_in_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.create_runs(root)
            report = summary(rate=None, accepted_shots=0)
            report["variants"][0]["resolved_launches"] = 0
            report["variants"][0]["opponent_hit_shots"] = 0
            (root / "current-visible" / "summary.json").write_text(json.dumps(report), encoding="utf-8")
            output = root / "out"

            scorecard.build(root, output)

            with (output / "comparison.csv").open(encoding="utf-8", newline="") as stream:
                first = next(row for row in csv.DictReader(stream) if row["config"] == "visible" and row["mode"] == "current")
            self.assertEqual(first["kills_per_shot"], "")
            self.assertEqual(first["opponent_hit_rate"], "")


if __name__ == "__main__":
    unittest.main()
