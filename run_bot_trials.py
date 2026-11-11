#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv, Nix, and Xvfb.
# 2. Run both variants with 30-second test rounds:
#      uv run run_bot_trials.py /path/to/NewtonWars
# 3. Choose one variant or adjust trial speed:
#      uv run run_bot_trials.py /path/to/NewtonWars --variant hidden --duration 45
# ──────────────────

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum, unique
from pathlib import Path
from typing import assert_never

from trial_process import LoggedProcess, launch, monitor


@unique
class Variant(StrEnum):
    HIDDEN = "hidden"
    INFORMED = "informed"


@dataclass(frozen=True, slots=True)
class TrialConfig:
    server_source: Path
    bot_script: Path
    variant: Variant
    bot_count: int
    duration: float
    round_time: int
    throttle_ms: int
    bonus_frames: int
    seed: int = 42
    output_directory: Path = Path("trial-results")
    min_slingshots: int = 0


@dataclass(frozen=True, slots=True)
class BotOutcome:
    name: str
    points: int
    kills: int
    deaths: int
    aims: int
    speed_min: float
    speed_max: float
    angle_min: float
    angle_max: float
    paths: int
    planet_regions: int
    failures: int
    resets: int
    accepted_shots: int
    feedback_corrections: int
    kills_per_shot: float | None
    kills_per_minute: float
    mean_planning_ms: float | None
    max_planning_ms: float | None


@dataclass(frozen=True, slots=True)
class TrialOutcome:
    variant: Variant
    bots: tuple[BotOutcome, ...]
    planet_layouts: int
    early_exits: tuple[str, ...]


def prepare_test_server(source: Path, destination: Path, bonus_frames: int) -> None:
    """Copy NewtonWars and add test-only score/planet telemetry and faster bonuses."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "nw", "*.o", ".codegraph", ".omo", "*.sock"))
    simulation = destination / "simulation.c"
    with simulation.open(encoding="utf-8") as source_file:
        code = source_file.read()
    score_line = "player[p].kills+=player[p2].extrapoints + 1;"
    score_probe = (
        "int awarded = player[p2].extrapoints + 1;\n"
        "      player[p].kills += awarded;\n"
        '      printf("BOTTEST_SCORE %s %d %d %s\\n", player[p].name, awarded, player[p].kills, player[p2].name);'
    )
    bonus_line = "p->extrapoints = p->framesalive/1024;"
    planet_line = 'printf("pmin: %.2lf pmax: %.2lf (%d tries)\\n", pmin, pmax, tries);'
    if code.count(score_line) != 1 or code.count(bonus_line) != 1 or code.count(planet_line) != 1:
        raise RuntimeError("upstream simulation.c did not match the expected test instrumentation points")
    code = code.replace(score_line, score_probe)
    code = code.replace(bonus_line, f"p->extrapoints = p->framesalive/{bonus_frames};")
    code = code.replace(
        planet_line,
        planet_line
        + '\n    for(int i = 0; i < conf.numPlanets; ++i) '
        'printf("BOTTEST_PLANET %.2lf %.2lf\\n", planet[i].position.x, planet[i].position.y);',
    )
    with simulation.open("w", encoding="utf-8") as source_file:
        source_file.write(code)
    main_source = destination / "main.c"
    code = main_source.read_text(encoding="utf-8")
    if code.count("srand(time(0));") != 1:
        raise RuntimeError("unsupported upstream random-seed initialization")
    main_source.write_text(code.replace("srand(time(0));", 'srand(atoi(getenv("BOTTEST_SEED")));'), encoding="utf-8")
    network_source = destination / "network.c"
    code = network_source.read_text(encoding="utf-8")
    if code.count('#define PORT "3490"') != 1:
        raise RuntimeError("unsupported upstream listening-port definition")
    network_source.write_text(code.replace('#define PORT "3490"', '#define PORT getenv("BOTTEST_PORT")'), encoding="utf-8")


def build_test_server(source: Path) -> None:
    build = "gcc -O2 -Wall -Wextra -o nw -DTARGET_GLUT color.c config.c display.c main.c network.c simulation.c vector.c -lGL -lGLU -lglut -lm"
    subprocess.run(["nix-shell", "-p", "gcc", "freeglut", "libGL", "libGLU", "--run", build], cwd=source, check=True)


def run_trial(config: TrialConfig, test_server: Path) -> TrialOutcome:
    log_directory = config.output_directory.resolve() / config.variant.value
    log_directory.mkdir(parents=True)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    environment = os.environ | {"BOTTEST_SEED": str(config.seed), "BOTTEST_PORT": str(port), "BOTTEST_CWD": str(test_server)}
    with ExitStack() as cleanup:
        display_path = log_directory / "display.txt"
        with display_path.open("w", encoding="utf-8") as display_file:
            display = subprocess.Popen(
                ["Xvfb", "-displayfd", str(display_file.fileno()), "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
                pass_fds=(display_file.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True,
            )
        display_child = LoggedProcess(display, display_path)
        cleanup.callback(display_child.stop)
        display_child.wait_ready("\n")
        environment["DISPLAY"] = f":{display_path.read_text().strip()}"
        match config.variant:
            case Variant.HIDDEN:
                send_planets = "0"
            case Variant.INFORMED:
                send_planets = "1"
            case unreachable:
                assert_never(unreachable)
        server_command = [
            "stdbuf", "-oL", str(test_server / "nw"), "players", str(config.bot_count),
            "roundtime", str(config.round_time), "rate", "10", "limit", "200",
            "sendplanets", send_planets, "fastmode", "0", "throttle", str(config.throttle_ms),
            "extrapoints", "oldest",
        ]
        server = launch(server_command, log_directory / "server.log", environment)
        cleanup.callback(server.stop)
        server.wait_ready("waiting for connections")
        bots = []
        print(f"{config.variant.value}: {config.bot_count} isolated bots, seed={config.seed}; logs={log_directory}", flush=True)
        for index in range(config.bot_count):
            name = f"TrialBot{index + 1:02}"
            bot_cmd = [sys.executable, str(config.bot_script), "127.0.0.1", "--port", str(port), "--name", name]
            if config.min_slingshots > 0:
                bot_cmd.extend(["--min-slingshots", str(config.min_slingshots)])
            child = launch(
                bot_cmd,
                log_directory / f"{name}.log", environment,
            )
            cleanup.callback(child.stop)
            bots.append((name, child))
        early_exits = monitor((server, *(child for _, child in bots)), config.duration)
    outputs = tuple((name, child.text()) for name, child in bots)
    server_output = server.text()
    points: dict[str, int] = {}
    kills: dict[str, int] = {}
    deaths: dict[str, int] = {}
    for match in re.finditer(r"BOTTEST_SCORE (\S+) (\d+) (\d+)(?: (\S+))?", server_output):
        name = match.group(1)
        award = int(match.group(2))
        victim = match.group(4)
        points[name] = points.get(name, 0) + award
        kills[name] = kills.get(name, 0) + 1
        if victim:
            deaths[victim] = deaths.get(victim, 0) + 1
    bot_outcomes: list[BotOutcome] = []
    for name, output in outputs:
        speed_angles = re.findall(r"aiming with .* at speed=([0-9.]+), angle=([-0-9.]+)", output)
        speeds = tuple(float(speed) for speed, _ in speed_angles)
        angles = tuple(float(angle) for _, angle in speed_angles)
        accepted_shots = output.count("shot accepted:")
        planning_ms = tuple(float(value) for value in re.findall(r"planning_ms=([0-9.]+)", output))
        progress = re.findall(r"learning progress: (\d+) paths, \d+ samples, \d+ cells, (\d+) regions", output)
        paths = int(progress[-1][0]) if progress else output.count("observed player")
        planet_regions = int(progress[-1][1]) if progress else output.count("possible planet region")
        bot_outcomes.append(
            BotOutcome(
                name,
                points.get(name, 0),
                kills.get(name, 0),
                deaths.get(name, 0),
                output.count("aiming with"),
                min(speeds, default=0.0),
                max(speeds, default=0.0),
                min(angles, default=0.0),
                max(angles, default=0.0),
                paths,
                planet_regions,
                output.count("Traceback"),
                output.count("reset learned"),
                accepted_shots,
                output.count("feedback correction:"),
                kills.get(name, 0) / accepted_shots if accepted_shots else None,
                kills.get(name, 0) * 60.0 / config.duration,
                sum(planning_ms) / len(planning_ms) if planning_ms else None,
                max(planning_ms) if planning_ms else None,
            )
        )
    outcomes = tuple(bot_outcomes)
    layout_count = server_output.count("BOTTEST_PLANET") // 24
    return TrialOutcome(config.variant, outcomes, layout_count, early_exits)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run isolated NewtonWars bots against both planet-information variants.")
    parser.add_argument("server_source", type=Path, help="NewtonWars source checkout")
    parser.add_argument("--variant", choices=("both", "hidden", "informed"), default="both")
    parser.add_argument("--bots", type=int, default=8, choices=range(2, 13))
    parser.add_argument("--duration", type=float, default=30.0, help="seconds to run each variant")
    parser.add_argument("--round-time", type=int, default=30, help="accelerated round length in game seconds")
    parser.add_argument("--throttle-ms", type=int, default=5)
    parser.add_argument("--bonus-frames", type=int, default=64, help="test-only oldest-player bonus interval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-slingshots",
        "--slingshots",
        type=int,
        default=0,
        dest="min_slingshots",
        help="minimum planet slingshots required before bots may hit another player",
    )
    parser.add_argument("--output-dir", type=Path, help="new directory for raw logs and summary.json")
    parser.add_argument("--bot-script", type=Path, help="alternative bot entrypoint, e.g. round_audit_bot.py")
    args = parser.parse_args()
    if args.duration <= 0.0 or args.round_time <= 0 or args.throttle_ms < 0 or args.bonus_frames <= 0 or args.min_slingshots < 0:
        parser.error("duration and round/bonus frames must be positive; throttle-ms and min-slingshots cannot be negative")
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
                    test_server,
                    bot_script,
                    variant,
                    args.bots,
                    args.duration,
                    args.round_time,
                    args.throttle_ms,
                    args.bonus_frames,
                    args.seed,
                    output_directory,
                    args.min_slingshots,
                ),
                test_server,
            )
            for variant in variants
        )
    failed = False
    for result in outcomes:
        print(f"{result.variant.value}: {len(result.bots)} isolated bots; observed {result.planet_layouts} layouts")
        print("  bot             points  kills deaths  aims  speed-range  angle-range  traces  regions  errors resets shots adjusts")
        for bot in result.bots:
            speed_range = f"{bot.speed_min:.0f}-{bot.speed_max:.0f}" if bot.aims else "-"
            angle_range = f"{bot.angle_min:.0f}-{bot.angle_max:.0f}" if bot.aims else "-"
            print(
                f"  {bot.name:<15} {bot.points:>6} {bot.kills:>6} {bot.deaths:>6} {bot.aims:>5} "
                f"{speed_range:>12} {angle_range:>12} {bot.paths:>7} "
                f"{bot.planet_regions:>8} {bot.failures:>7} {bot.resets:>6} {bot.accepted_shots:>5} {bot.feedback_corrections:>7}"
            )
        failed |= bool(result.early_exits) or any(bot.accepted_shots == 0 or bot.failures > 0 for bot in result.bots)
    report = {"seed": args.seed, "duration": args.duration, "round_time": args.round_time, "throttle_ms": args.throttle_ms, "bonus_frames": args.bonus_frames, "bot_script": str(bot_script), "passed": not failed, "variants": [asdict(result) for result in outcomes]}
    (output_directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved logs and report: {output_directory}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
