from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum, unique
from typing import NewType

ShotId = NewType("ShotId", int)
DebrisId = NewType("DebrisId", int)


@unique
class ScoreKind(StrEnum):
    PRIMARY = "primary"
    DEBRIS = "debris"


class ShotArtifactError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ShotLaunch:
    shot_id: ShotId
    player: int
    slot: int
    round_id: int
    tick: int
    angle: float
    speed: float
    origin_x: float
    origin_y: float
    name: str
    kind: str
    sequence: int


@dataclass(frozen=True, slots=True)
class ShotTerminal:
    reason: str
    tick: int
    round_id: int
    path_points: int
    sequence: int


@dataclass(frozen=True, slots=True)
class ShotHit:
    shot_id: ShotId
    tick: int
    round_id: int
    shooter: int
    victim: int
    self_hit: bool
    hit_prefix_length: int
    victim_x: float
    victim_y: float
    substep: int
    sequence: int


@dataclass(frozen=True, slots=True)
class DebrisHit:
    debris_id: DebrisId
    tick: int
    round_id: int
    shooter: int
    victim: int
    self_hit: bool
    sequence: int


@dataclass(frozen=True, slots=True)
class ScoreAward:
    tick: int
    round_id: int
    kind: ScoreKind
    shot_id: ShotId | None
    debris_id: DebrisId | None
    shooter: int
    victim: int
    points: int
    shooter_name: str
    victim_name: str
    sequence: int


@dataclass(frozen=True, slots=True)
class ShotRecord:
    shot_id: ShotId
    player: int
    slot: int
    round_id: int
    tick: int
    angle: float
    speed: float
    origin_x: float
    origin_y: float
    name: str
    status: str
    first_terminal: str | None
    path_points: int
    actual_hit_target_ids: tuple[int, ...]
    opponent_hit: bool
    self_hit: bool
    hit_prefix_length: int | None
    victim_x: float | None
    victim_y: float | None
    hit_substep: int | None
    path: tuple[tuple[float, float], ...] | None
    hit_events: tuple[ShotHit, ...]
    score_awards: int


@dataclass(frozen=True, slots=True)
class PlanetRecord:
    round_id: int
    x: float
    y: float
    radius: float
    mass: float


@dataclass(frozen=True, slots=True)
class TerminalCounts:
    player: int
    planet: int
    bounds: int
    trace_cap: int


@dataclass(frozen=True, slots=True)
class StatusCounts:
    resolved: int
    round_reset: int
    slot_reuse: int
    unresolved: int


@dataclass(frozen=True, slots=True)
class ShotSummary:
    server_launches: int
    resolved_launches: int
    censored_launches: int
    opponent_hit_shots: int
    self_hit_shots: int
    opponent_hit_rate: float | None
    terminal_counts: TerminalCounts
    status_counts: StatusCounts
    score_rows: int
    primary_score_rows: int
    debris_score_rows: int
    reconciled_score_rows: int
    debris_hit_events: int


@dataclass(frozen=True, slots=True)
class RawShotEvents:
    launches: tuple[ShotLaunch, ...]
    terminals: tuple[tuple[ShotId, ShotTerminal], ...]
    hits: tuple[tuple[ShotId, tuple[ShotHit, ...]], ...]
    paths: tuple[tuple[ShotId, tuple[tuple[float, float], ...]], ...]
    censored: tuple[tuple[ShotId, str], ...]
    debris_hits: tuple[DebrisHit, ...]
    score_awards: tuple[ScoreAward, ...]
