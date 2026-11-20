"""Aggregate the fixed handout comparison set into CSV and Markdown."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, TypedDict, assert_never

RUN_COUNT: Final = 15
DURATION: Final = 300
SEED: Final = 42
CONFIGS: Final = ("visible", "hidden", "slingshot-1", "slingshot-2", "slingshot-3")
COLUMNS: Final = (
    "mode", "config", "bots", "points", "kills", "kill_min", "kill_max", "deaths",
    "accepted_shots", "feedback_corrections", "kills_per_shot", "kills_per_minute",
    "opponent_hit_shots", "self_hit_shots", "opponent_hit_rate", "mean_planning_ms",
    "max_planning_ms", "mean_total_aim_ms", "max_total_aim_ms", "failures", "resets",
    "planet_layouts",
)


class Mode(StrEnum):
    CURRENT = "current"
    HANDOUT = "handout"
    COMBINED = "combined"


class Config(StrEnum):
    VISIBLE = "visible"
    HIDDEN = "hidden"
    SLINGSHOT_1 = "slingshot-1"
    SLINGSHOT_2 = "slingshot-2"
    SLINGSHOT_3 = "slingshot-3"


class Bot(TypedDict):
    name: str | None
    points: int
    kills: int
    deaths: int
    accepted_shots: int
    feedback_corrections: int
    failures: int
    resets: int
    mean_planning_ms: float | None
    max_planning_ms: float | None
    mean_total_aim_ms: float | None
    max_total_aim_ms: float | None


class Variant(TypedDict):
    bots: list[Bot]
    resolved_launches: int
    opponent_hit_shots: int
    self_hit_shots: int
    opponent_hit_rate: float | None
    planet_layouts: int


class Summary(TypedDict):
    duration: int
    seed: int
    variants: list[Variant]


@dataclass(frozen=True, slots=True)
class ScoreRow:
    mode: Mode
    config: Config
    bots: int
    points: int
    kills: int
    kill_min: int
    kill_max: int
    deaths: int
    accepted_shots: int
    feedback_corrections: int
    kills_per_shot: float | None
    kills_per_minute: float | None
    opponent_hit_shots: int
    self_hit_shots: int
    opponent_hit_rate: float | None
    mean_planning_ms: float | None
    max_planning_ms: float | None
    mean_total_aim_ms: float | None
    max_total_aim_ms: float | None
    failures: int
    resets: int
    planet_layouts: int


class ScorecardError(ValueError):
    """Invalid or incomplete scorecard inputs."""


def expected_runs() -> frozenset[str]:
    return frozenset(f"{mode.value}-{config.value}" for mode in Mode for config in Config)


def parse_key(name: str) -> tuple[Mode, Config]:
    parts = name.split("-", maxsplit=1)
    if len(parts) != 2:
        raise ScorecardError(f"unexpected run directory name: {name}")
    match parts[0]:
        case "current":
            mode = Mode.CURRENT
        case "handout":
            mode = Mode.HANDOUT
        case "combined":
            mode = Mode.COMBINED
        case unreachable:
            assert_never(unreachable)
    match parts[1]:
        case "visible":
            config = Config.VISIBLE
        case "hidden":
            config = Config.HIDDEN
        case "slingshot-1":
            config = Config.SLINGSHOT_1
        case "slingshot-2":
            config = Config.SLINGSHOT_2
        case "slingshot-3":
            config = Config.SLINGSHOT_3
        case unreachable:
            assert_never(unreachable)
    return mode, config


def load_summary(path: Path) -> Summary:
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ScorecardError(f"cannot read {path}: {error}") from error
    if not isinstance(decoded, dict) or not isinstance(decoded.get("variants"), list):
        raise ScorecardError(f"{path} must contain a variants list")
    if decoded.get("duration") != DURATION or decoded.get("seed") != SEED:
        raise ScorecardError(f"{path} must have duration={DURATION} and seed={SEED}")
    return decoded


def pooled_mean(bots: tuple[Bot, ...], field: str) -> float | None:
    values = tuple(bot[field] for bot in bots)
    present = tuple(value for value in values if value is not None)
    return sum(present) / len(present) if present else None


def make_row(directory: Path, mode: Mode, config: Config, real_bot: str | None = None) -> ScoreRow:
    summary = load_summary(directory / "summary.json")
    if not summary["variants"]:
        raise ScorecardError(f"{directory / 'summary.json'} has no variants")
    variants = tuple(summary["variants"])
    bots = tuple(
        bot
        for variant in variants
        for bot in variant["bots"]
        if real_bot is None or bot.get("name") == real_bot
    )
    if not bots:
        raise ScorecardError(f"{directory} has no bot outcomes")
    kills = sum(bot["kills"] for bot in bots)
    shots = sum(bot["accepted_shots"] for bot in bots)
    opponent_shots = sum(variant["opponent_hit_shots"] for variant in variants)
    self_shots = sum(variant["self_hit_shots"] for variant in variants)
    resolved_shots = sum(variant["resolved_launches"] for variant in variants)
    return ScoreRow(
        mode, config, len(bots), sum(bot["points"] for bot in bots), kills,
        min(bot["kills"] for bot in bots), max(bot["kills"] for bot in bots),
        sum(bot["deaths"] for bot in bots), shots,
        sum(bot["feedback_corrections"] for bot in bots), kills / shots if shots else None,
        kills / (len(bots) * (DURATION / 60)), opponent_shots, self_shots,
        opponent_shots / resolved_shots if resolved_shots else None,
        pooled_mean(bots, "mean_planning_ms"),
        max((bot["max_planning_ms"] for bot in bots if bot["max_planning_ms"] is not None), default=None),
        pooled_mean(bots, "mean_total_aim_ms"),
        max((bot["max_total_aim_ms"] for bot in bots if bot["max_total_aim_ms"] is not None), default=None),
        sum(bot["failures"] for bot in bots), sum(bot["resets"] for bot in bots),
        sum(variant["planet_layouts"] for variant in variants),
    )


def discover_runs(root: Path) -> tuple[tuple[Path, Mode, Config], ...]:
    names = expected_runs()
    found: dict[str, Path] = {}
    for directory in root.rglob("*"):
        if not directory.is_dir() or directory.name not in names:
            continue
        if directory.name in found:
            raise ScorecardError(f"duplicate run key {directory.name}: {found[directory.name]} and {directory}")
        found[directory.name] = directory
    missing = sorted(names - found.keys())
    if missing:
        raise ScorecardError(f"missing run directories: {', '.join(missing)}")
    result: list[tuple[Path, Mode, Config]] = []
    for name in sorted(names):
        mode, config = parse_key(name)
        result.append((found[name], mode, config))
    return tuple(result)


def csv_value(value: int | float | str | None) -> str | int | float:
    return "" if value is None or isinstance(value, float) and not math.isfinite(value) else value


def write_scorecard(rows: tuple[ScoreRow, ...], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: csv_value(getattr(row, column).value if column in {"mode", "config"} else getattr(row, column)) for column in COLUMNS})
    names = ", ".join(f"`{row.mode.value}-{row.config.value}`" for row in rows)
    definitions = (
        "Bots, points, kills, deaths, accepted shots, corrections, failures, resets, and layouts are summed across bots/variants. "
        "`kill_min`/`kill_max` are the minimum/maximum per-bot kills. `kills_per_shot` is summed kills / accepted shots; "
        "`kills_per_minute` is summed kills / (bot count × 5 minutes). `opponent_hit_rate` is summed opponent-hit shots / "
        "resolved launches (recovered from hit count / per-variant rate). Timing means average available per-bot means; "
        "timing maxima are the largest available per-bot maxima. Ratios with no denominator are blank in CSV and null here."
    )
    lines = ["# Handout scorecard", "", definitions, "", "## Run directories", "", names, "", "## Comparison", "",
             "| " + " | ".join(COLUMNS) + " |", "| " + " | ".join("---" for _column in COLUMNS) + " |"]
    for row in rows:
        values = tuple(csv_value(getattr(row, column).value if column in {"mode", "config"} else getattr(row, column)) for column in COLUMNS)
        lines.append("| " + " | ".join(str(value) for value in values) + " |")
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(root: Path, output: Path, real_bot: str | None = None) -> tuple[ScoreRow, ...]:
    runs = discover_runs(root)
    rows = tuple(make_row(directory, mode, config, real_bot) for directory, mode, config in runs)
    write_scorecard(rows, output)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-bot", help="only aggregate outcomes for this bot name")
    args = parser.parse_args()
    try:
        build(args.root, args.output, args.real_bot)
    except ScorecardError as error:
        print(f"scorecard error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
