from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from trial_types import TrialConfig, Variant


def main() -> int:
    from run_bot_trials import build_test_server, prepare_test_server, run_trial

    parser = argparse.ArgumentParser(description="Run isolated NewtonWars bots against both planet-information variants.")
    parser.add_argument("server_source", type=Path, help="NewtonWars source checkout")
    parser.add_argument("--variant", choices=("both", "hidden", "informed"), default="both")
    parser.add_argument("--bots", type=int, default=8, choices=range(2, 13))
    parser.add_argument("--active-bots", type=int, help="number of bots that plan and fire; remaining peers are passive dummies")
    parser.add_argument("--duration", type=float, default=30.0, help="seconds to run each variant")
    parser.add_argument("--round-time", type=int, default=30, help="accelerated round length in game seconds")
    parser.add_argument("--rate", type=float, default=100.0, help="server CLI rate is 0.1..10.0; 100 uses the NewtonWars default")
    parser.add_argument("--limit", type=float, default=200.0, help="server max energy limit (NewtonWars default is 200)")
    parser.add_argument("--throttle-ms", type=int, default=5)
    parser.add_argument("--bonus-frames", type=int, default=64, help="test-only oldest-player bonus interval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-slingshots", "--slingshots", type=int, default=0, dest="min_slingshots",
                        help="minimum planet slingshots required before bots may hit another player")
    parser.add_argument("--output-dir", type=Path, help="new directory for raw logs and summary.json")
    parser.add_argument("--bot-script", type=Path, help="alternative bot entrypoint, e.g. round_audit_bot.py")
    args = parser.parse_args()
    if args.duration <= 0.0 or args.round_time <= 0 or args.throttle_ms < 0 or args.bonus_frames <= 0 or args.min_slingshots < 0:
        parser.error("duration and round/bonus frames must be positive; throttle-ms and min-slingshots cannot be negative")
    if args.active_bots is not None and not 1 <= args.active_bots <= args.bots:
        parser.error("active-bots must be between 1 and bots")
    if not (args.rate == 100.0 or 0.1 <= args.rate <= 10.0):
        parser.error("rate must be within the server CLI limit 0.1..10.0, or 100 for the NewtonWars default")
    if not 10.0 <= args.limit <= 10000.0:
        parser.error("limit must be within the server CLI range 10.0..10000.0")
    for executable in ("nix-shell", "Xvfb", "stdbuf"):
        if shutil.which(executable) is None:
            parser.error(f"required tool not found: {executable}")
    bot_script = (args.bot_script or Path(__file__).with_name("newtonwars_bot.py")).resolve()
    if not bot_script.is_file():
        parser.error(f"bot script does not exist: {bot_script}")
    output_directory = args.output_dir or Path("trial-results") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    output_directory.mkdir(parents=True, exist_ok=False)
    variants = tuple(Variant) if args.variant == "both" else (Variant(args.variant),)
    with tempfile.TemporaryDirectory(prefix="newtonwars-bot-trial-") as temporary_directory:
        test_server = Path(temporary_directory) / "NewtonWars"
        prepare_test_server(args.server_source.resolve(), test_server, args.bonus_frames)
        build_test_server(test_server)
        outcomes = tuple(
            run_trial(
                TrialConfig(
                    test_server, bot_script, variant, args.bots, args.duration, args.round_time,
                    args.throttle_ms, args.bonus_frames, args.seed, output_directory,
                    args.min_slingshots, args.rate, args.limit,
                    args.active_bots,
                ),
                test_server,
            )
            for variant in variants
        )
    failed = False
    for result in outcomes:
        print(f"{result.variant.value}: {len(result.bots)} isolated bots; observed {result.planet_layouts} layouts")
        print("  bot             points  kills deaths shots  intended/resolved rate  aims  errors resets")
        for bot in result.bots:
            intended_rate = "-" if bot.intended_hit_rate is None else f"{bot.intended_hit_rate:.1%}"
            print(
                f"  {bot.name:<15} {bot.points:>6} {bot.kills:>6} {bot.deaths:>6} {bot.planned_shots:>5} "
                f"{bot.intended_hits:>3}/{bot.resolved_target_shots:<3} {intended_rate:>8} {bot.aims:>5} "
                f"{bot.failures:>7} {bot.resets:>6}"
            )
        print(
            f"  telemetry launches={result.shots.server_launches} resolved={result.shots.resolved_launches} "
            f"opponent_hits={result.shots.opponent_hit_shots} self_hits={result.shots.self_hit_shots} "
            f"scores={result.shots.score_rows} primary_scores={result.shots.primary_score_rows} "
            f"debris_scores={result.shots.debris_score_rows} reconciled_scores={result.shots.reconciled_score_rows} "
            f"opponent_hit_rate={result.shots.opponent_hit_rate} terminals={result.shots.terminal_counts} "
            f"statuses={result.shots.status_counts}"
        )
        failed |= bool(result.early_exits) or not any(bot.accepted_shots > 0 for bot in result.bots) or any(bot.failures > 0 for bot in result.bots)
    variants = []
    for outcome in outcomes:
        variant_report = asdict(outcome)
        shot_report = variant_report.pop("shots")
        variant_report.update(shot_report)
        variants.append(variant_report)
    report = {"seed": args.seed, "duration": args.duration, "active_bots": args.active_bots,
              "round_time": args.round_time, "rate": args.rate,
              "energy_limit": args.limit, "throttle_ms": args.throttle_ms, "bonus_frames": args.bonus_frames,
              "bot_script": str(bot_script), "passed": not failed, "variants": variants}
    (output_directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved logs and report: {output_directory}")
    return int(failed)
