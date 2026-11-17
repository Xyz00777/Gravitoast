from __future__ import annotations

from collections import Counter

from shot_models import (
    RawShotEvents,
    ScoreKind,
    ShotArtifactError,
    ShotId,
    ShotRecord,
    ShotSummary,
    ShotTerminal,
    StatusCounts,
    TerminalCounts,
)


def normalize_shot_events(raw: RawShotEvents, trace_enabled: bool) -> tuple[tuple[ShotRecord, ...], ShotSummary]:
    terminals: dict[ShotId, ShotTerminal] = dict(raw.terminals)
    hits = dict(raw.hits)
    paths = dict(raw.paths)
    censored = dict(raw.censored)
    if any(terminal.reason == "player" and not hits.get(shot_id)
           for shot_id, terminal in terminals.items()):
        raise ShotArtifactError("player terminal is missing hit attribution")
    primary_score_keys = Counter((score.shot_id, score.tick, score.round_id, score.shooter, score.victim)
                                 for score in raw.score_awards if score.kind is ScoreKind.PRIMARY)
    primary_hit_keys = Counter((hit.shot_id, hit.tick, hit.round_id, hit.shooter, hit.victim)
                               for rows in hits.values() for hit in rows if not hit.self_hit)
    if primary_score_keys != primary_hit_keys:
        raise ShotArtifactError("score award has no matching opponent hit")
    debris_score_keys = Counter((score.debris_id, score.tick, score.round_id, score.shooter, score.victim)
                                for score in raw.score_awards if score.kind is ScoreKind.DEBRIS)
    debris_hit_keys = Counter((hit.debris_id, hit.tick, hit.round_id, hit.shooter, hit.victim)
                              for hit in raw.debris_hits if not hit.self_hit)
    if debris_score_keys != debris_hit_keys:
        raise ShotArtifactError("debris score award has no matching debris hit")

    records: list[ShotRecord] = []
    for launch in raw.launches:
        shot_id = launch.shot_id
        terminal = terminals.get(shot_id)
        shot_hits = hits.get(shot_id, ())
        if shot_hits:
            if terminal is None or terminal.reason not in {"player", "planet"} or any(hit.tick != terminal.tick for hit in shot_hits):
                raise ShotArtifactError("hit must coincide with player/planet terminal")
            if any(hit.sequence < terminal.sequence for hit in shot_hits):
                raise ShotArtifactError("hit event precedes the first terminal")
            if any(hit.hit_prefix_length < 1 or hit.hit_prefix_length > terminal.path_points or not 0 <= hit.substep < 25 for hit in shot_hits):
                raise ShotArtifactError("hit prefix or substep outside bounds")
            if any(hit.shooter != launch.player for hit in shot_hits):
                raise ShotArtifactError("hit shooter differs from launch owner")
        if terminal is not None and terminal.reason == "player" and not shot_hits:
            raise ShotArtifactError("player terminal is missing hit attribution")
        if terminal is not None and shot_id in censored:
            raise ShotArtifactError("resolved shot cannot also be censored")
        shot_path = paths.get(shot_id, ())
        if trace_enabled and terminal is not None and len(shot_path) != terminal.path_points:
            raise ShotArtifactError("trace point count differs from terminal")
        if not trace_enabled and shot_path:
            raise ShotArtifactError("ordinary artifact unexpectedly contains trace")
        opponent_targets = tuple(sorted({hit.victim for hit in shot_hits if not hit.self_hit}))
        first_hit = shot_hits[0] if shot_hits else None
        score_count = sum(score.kind is ScoreKind.PRIMARY and score.shot_id == shot_id for score in raw.score_awards)
        records.append(ShotRecord(
            shot_id, launch.player, launch.slot, launch.round_id, launch.tick, launch.angle,
            launch.speed, launch.origin_x, launch.origin_y, launch.name,
            "resolved" if terminal else censored.get(shot_id, "unresolved"),
            terminal.reason if terminal else None,
            terminal.path_points if terminal else len(shot_path),
            opponent_targets, bool(opponent_targets), any(hit.self_hit for hit in shot_hits),
            first_hit.hit_prefix_length if first_hit else None,
            first_hit.victim_x if first_hit else None,
            first_hit.victim_y if first_hit else None,
            first_hit.substep if first_hit else None,
            tuple(shot_path) if trace_enabled and terminal else None,
            tuple(shot_hits), score_count,
        ))

    records_tuple = tuple(records)
    terminal_counts = TerminalCounts(*(sum(row.first_terminal == reason for row in records_tuple)
                                       for reason in ("player", "planet", "bounds", "trace_cap")))
    status_counts = StatusCounts(*(sum(row.status == status for row in records_tuple)
                                   for status in ("resolved", "round_reset", "slot_reuse", "unresolved")))
    resolved = status_counts.resolved
    opponent_hits = sum(row.opponent_hit for row in records_tuple if row.status == "resolved")
    primary_scores = sum(score.kind is ScoreKind.PRIMARY for score in raw.score_awards)
    debris_scores = sum(score.kind is ScoreKind.DEBRIS for score in raw.score_awards)
    summary = ShotSummary(
        len(records_tuple), resolved, len(records_tuple) - resolved, opponent_hits,
        sum(row.self_hit for row in records_tuple), opponent_hits / resolved if resolved else None,
        terminal_counts, status_counts, len(raw.score_awards), primary_scores, debris_scores,
        len(raw.score_awards), sum(not hit.self_hit for hit in raw.debris_hits),
    )
    return records_tuple, summary
