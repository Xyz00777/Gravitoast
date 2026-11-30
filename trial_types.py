from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path

from shot_models import ShotSummary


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
    rate: float = 100.0
    energy_limit: float = 200.0
    active_bot_count: int | None = None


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
    planned_shots: int
    resolved_target_shots: int
    intended_hits: int
    other_opponent_hits: int
    intended_hit_rate: float | None
    kills_per_shot: float | None
    kills_per_minute: float
    mean_planning_ms: float | None
    max_planning_ms: float | None
    mean_total_aim_ms: float | None
    max_total_aim_ms: float | None


@dataclass(frozen=True, slots=True)
class TrialOutcome:
    variant: Variant
    bots: tuple[BotOutcome, ...]
    planet_layouts: int
    early_exits: tuple[str, ...]
    shots: ShotSummary
