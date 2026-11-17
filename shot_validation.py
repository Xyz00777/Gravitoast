from __future__ import annotations

from shot_models import (
    PlanetRecord,
    ShotArtifactError,
    ShotRecord,
    ShotSummary,
    StatusCounts,
    TerminalCounts,
)
from shot_telemetry import _finite, _integer


def parse_planet_events(output: str, trace_enabled: bool) -> tuple[PlanetRecord, ...]:
    planets: list[PlanetRecord] = []
    current_round = 0
    for line in output.splitlines():
        if not line.startswith("BOTTEST_PLANET"):
            continue
        if not trace_enabled:
            raise ShotArtifactError("ordinary trial contains ground-truth planet telemetry")
        fields = line.split()
        if len(fields) != 6:
            raise ShotArtifactError("malformed planet telemetry row")
        round_id = _integer(fields[1], "planet round")
        planet = PlanetRecord(round_id, _finite(fields[2], "planet x"), _finite(fields[3], "planet y"),
                              _finite(fields[4], "planet radius"), _finite(fields[5], "planet mass"))
        if round_id < current_round or round_id < 1 or planet.radius <= 0.0 or planet.mass <= 0.0:
            raise ShotArtifactError("invalid planet layout ordering or dimensions")
        current_round = round_id
        planets.append(planet)
    if trace_enabled:
        counts_by_round: dict[int, int] = {}
        for planet in planets:
            counts_by_round[planet.round_id] = counts_by_round.get(planet.round_id, 0) + 1
        if any(count != 24 for count in counts_by_round.values()):
            raise ShotArtifactError("planet layout does not contain 24 records")
    return tuple(planets)


def validate_shot_artifacts(
    records: tuple[ShotRecord, ...], summary: ShotSummary, expected_resolved_launches: int | None = None
) -> tuple[ShotRecord, ...]:
    if len({row.shot_id for row in records}) != len(records):
        raise ShotArtifactError("duplicate normalized shot IDs")
    if any(left.shot_id >= right.shot_id for left, right in zip(records, records[1:])):
        raise ShotArtifactError("normalized shot IDs are not strictly increasing")
    for row in records:
        if row.status not in {"resolved", "round_reset", "slot_reuse", "unresolved"}:
            raise ShotArtifactError("unknown normalized shot status")
        is_resolved = row.first_terminal in {"player", "planet", "bounds", "trace_cap"}
        if (row.status == "resolved") != is_resolved:
            raise ShotArtifactError("shot status contradicts first terminal")
        if row.first_terminal is not None and row.first_terminal not in {"player", "planet", "bounds", "trace_cap"}:
            raise ShotArtifactError("unknown first terminal reason")
        if row.status == "resolved" and not 2 <= row.path_points <= 2000:
            raise ShotArtifactError("resolved path point count outside bounds")
        if row.status != "resolved" and (row.opponent_hit or row.self_hit or row.actual_hit_target_ids):
            raise ShotArtifactError("censored shots cannot count hits")
        if row.opponent_hit != bool(row.actual_hit_target_ids) or row.path_points > 2000:
            raise ShotArtifactError("normalized hit or path-point fields are inconsistent")
        if row.first_terminal == "player" and not row.hit_events:
            raise ShotArtifactError("player terminal is missing hit attribution")
        if row.score_awards != sum(not hit.self_hit for hit in row.hit_events):
            raise ShotArtifactError("primary score awards do not reconcile with actual hit events")
    resolved = sum(row.status == "resolved" for row in records)
    opponent_hits = sum(row.opponent_hit for row in records if row.status == "resolved")
    terminal_counts = TerminalCounts(*(sum(row.first_terminal == reason for row in records)
                                       for reason in ("player", "planet", "bounds", "trace_cap")))
    status_counts = StatusCounts(*(sum(row.status == status for row in records)
                                   for status in ("resolved", "round_reset", "slot_reuse", "unresolved")))
    primary_score_awards = sum(row.score_awards for row in records)
    if (summary.server_launches != len(records) or summary.resolved_launches != resolved
            or summary.censored_launches != len(records) - resolved
            or summary.opponent_hit_shots != opponent_hits
            or summary.self_hit_shots != sum(row.self_hit for row in records)
            or summary.terminal_counts != terminal_counts
            or summary.status_counts != status_counts
            or summary.primary_score_rows != primary_score_awards
            or summary.score_rows != summary.primary_score_rows + summary.debris_score_rows
            or summary.reconciled_score_rows != summary.score_rows
            or summary.primary_score_rows != sum(not hit.self_hit for row in records for hit in row.hit_events)
            or summary.debris_hit_events != summary.debris_score_rows
            or summary.opponent_hit_rate != (opponent_hits / resolved if resolved else None)):
        raise ShotArtifactError("summary disagrees with normalized shot, score, or hit records")
    if expected_resolved_launches is not None and resolved != expected_resolved_launches:
        raise ShotArtifactError("resolved-launch denominator mismatch")
    return records
