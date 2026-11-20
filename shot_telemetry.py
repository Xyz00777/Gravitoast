from __future__ import annotations

import math
from typing import Final, assert_never

from shot_models import (
    DebrisHit,
    DebrisId,
    RawShotEvents,
    ScoreAward,
    ScoreKind,
    ShotArtifactError,
    ShotHit,
    ShotId,
    ShotLaunch,
    ShotTerminal,
)
from shot_normalization import normalize_shot_events

_EVENT_PREFIX: Final = "BOTTEST_SHOT_"


def _integer(value: str, field: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ShotArtifactError(f"invalid integer {field}: {value}") from error


def _finite(value: str, field: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise ShotArtifactError(f"invalid number {field}: {value}") from error
    if not math.isfinite(result):
        raise ShotArtifactError(f"non-finite {field}")
    return result


def parse_shot_events(output: str, trace_enabled: bool) -> tuple[tuple[ShotRecord, ...], ShotSummary]:
    launches: dict[ShotId, ShotLaunch] = {}
    terminals: dict[ShotId, ShotTerminal] = {}
    hits: dict[ShotId, list[ShotHit]] = {}
    paths: dict[ShotId, list[tuple[float, float]]] = {}
    censored: dict[ShotId, str] = {}
    debris_launches: set[DebrisId] = set()
    debris_hits: list[DebrisHit] = []
    score_awards: list[ScoreAward] = []
    last_sequence = 0
    last_tick = 0
    round_id = 1
    last_launch_id = ShotId(0)
    events: list[tuple[int, int, str, list[str]]] = []
    for line in output.splitlines():
        if not (line.startswith(_EVENT_PREFIX) or line.startswith("BOTTEST_ROUND")
                or line.startswith("BOTTEST_SCORE") or line.startswith("BOTTEST_DEBRIS_")):
            continue
        fields = line.split()
        if len(fields) < 3:
            raise ShotArtifactError("malformed telemetry row")
        events.append((_integer(fields[1], "sequence"), _integer(fields[2], "tick"), fields[0], fields[3:]))
    for sequence, tick, event, fields in events:
        if sequence <= last_sequence or tick < last_tick or tick < 0:
            raise ShotArtifactError("event sequence or tick order regressed")
        last_sequence, last_tick = sequence, tick
        if event == "BOTTEST_ROUND":
            if len(fields) != 1:
                raise ShotArtifactError("malformed round event")
            next_round = _integer(fields[0], "round")
            if next_round <= round_id:
                raise ShotArtifactError("round id did not increase")
            if next_round != round_id + 1:
                raise ShotArtifactError("round id skipped a round")
            for shot_id in launches.keys() - terminals.keys() - censored.keys():
                censored[shot_id] = "round_reset"
            round_id = next_round
            continue
        if event == "BOTTEST_DEBRIS_LAUNCH":
            if len(fields) != 4:
                raise ShotArtifactError("malformed debris launch")
            debris_round = _integer(fields[0], "debris round")
            debris_id = DebrisId(_integer(fields[1], "debris_id"))
            if debris_id <= 0 or debris_id in debris_launches or debris_round != round_id:
                raise ShotArtifactError("invalid or duplicate debris ID")
            debris_launches.add(debris_id)
            continue
        if event == "BOTTEST_DEBRIS_HIT":
            if len(fields) != 5:
                raise ShotArtifactError("malformed debris hit")
            debris_round = _integer(fields[0], "debris round")
            debris_id = DebrisId(_integer(fields[1], "debris_id"))
            shooter = _integer(fields[2], "debris shooter")
            victim = _integer(fields[3], "debris victim")
            if (fields[4] not in {"0", "1"} or debris_id not in debris_launches or debris_round != round_id
                    or (shooter == victim) != (fields[4] == "1")):
                raise ShotArtifactError("debris hit lacks a valid debris launch")
            debris_hits.append(DebrisHit(debris_id, tick, debris_round, shooter, victim, fields[4] == "1", sequence))
            continue
        if event == "BOTTEST_SCORE":
            if len(fields) != 9:
                raise ShotArtifactError("malformed score award")
            score_round = _integer(fields[0], "score round")
            try:
                kind = ScoreKind(fields[1])
            except ValueError as error:
                raise ShotArtifactError(f"unknown score kind: {fields[1]}") from error
            raw_shot_id = _integer(fields[2], "score shot_id")
            raw_debris_id = _integer(fields[3], "score debris_id")
            shooter = _integer(fields[4], "score shooter")
            victim = _integer(fields[5], "score victim")
            points = _integer(fields[6], "score points")
            match kind:
                case ScoreKind.PRIMARY:
                    shot_id: ShotId | None = ShotId(raw_shot_id)
                    debris_id: DebrisId | None = None
                    launch = launches.get(shot_id)
                    if (shot_id <= 0 or raw_debris_id != 0 or launch is None or launch.player != shooter
                            or launch.round_id != score_round or shooter == victim):
                        raise ShotArtifactError("primary score award has invalid shot identity")
                case ScoreKind.DEBRIS:
                    shot_id = None
                    debris_id = DebrisId(raw_debris_id)
                    if raw_shot_id != 0 or debris_id not in debris_launches or shooter == victim:
                        raise ShotArtifactError("debris score award has invalid debris identity")
                case unreachable:
                    assert_never(unreachable)
            if score_round != round_id or points < 1:
                raise ShotArtifactError("score award has invalid round or points")
            score_awards.append(ScoreAward(tick, score_round, kind, shot_id, debris_id,
                                           shooter, victim, points, fields[7], fields[8], sequence))
            continue
        if event == "BOTTEST_SHOT_LAUNCH":
            if len(fields) != 10:
                raise ShotArtifactError("malformed shot launch")
            shot_id = ShotId(_integer(fields[0], "shot_id"))
            launch = ShotLaunch(shot_id, _integer(fields[1], "player"), _integer(fields[2], "slot"),
                                _integer(fields[3], "round"), tick, _finite(fields[4], "angle"),
                                _finite(fields[5], "speed"), _finite(fields[6], "origin_x"),
                                _finite(fields[7], "origin_y"), fields[8], fields[9], sequence)
            if shot_id <= last_launch_id or shot_id in launches or launch.round_id != round_id or launch.slot < 0:
                raise ShotArtifactError("invalid or duplicate shot launch")
            if launch.kind != "primary":
                raise ShotArtifactError("non-primary launch must not enter shot artifacts")
            if not 0.0 <= launch.speed <= 50.0 or not 0.0 <= launch.angle < 360.0:
                raise ShotArtifactError("launch angle or speed outside bounds")
            for prior in launches.values():
                if prior.player == launch.player and prior.slot == launch.slot and prior.shot_id not in terminals and prior.shot_id not in censored:
                    censored[prior.shot_id] = "slot_reuse"
            launches[shot_id] = launch
            last_launch_id = shot_id
            continue
        if event == "BOTTEST_SHOT_END":
            if len(fields) != 4:
                raise ShotArtifactError("malformed shot terminal")
            shot_id = ShotId(_integer(fields[0], "shot_id"))
            terminal = ShotTerminal(fields[2], tick, _integer(fields[1], "round"), _integer(fields[3], "path_points"), sequence)
            if shot_id not in launches or shot_id in terminals or shot_id in censored:
                raise ShotArtifactError("terminal before launch or duplicate terminal")
            if terminal.reason not in {"player", "planet", "bounds", "trace_cap"} or not 2 <= terminal.path_points <= 2000:
                raise ShotArtifactError("invalid terminal reason or path length")
            if terminal.round_id != round_id or terminal.round_id != launches[shot_id].round_id:
                raise ShotArtifactError("terminal round does not match launch")
            if terminal.reason == "trace_cap" and terminal.path_points != 2000:
                raise ShotArtifactError("trace cap must end at 2000 dots")
            terminals[shot_id] = terminal
            continue
        if event == "BOTTEST_SHOT_HIT":
            if len(fields) != 9:
                raise ShotArtifactError("malformed shot hit")
            shot_id = ShotId(_integer(fields[0], "shot_id"))
            hit = ShotHit(shot_id, tick, _integer(fields[1], "round"), _integer(fields[2], "shooter"),
                          _integer(fields[3], "victim"), fields[4] == "1",
                          _integer(fields[5], "hit_prefix_length"), _finite(fields[6], "victim_x"),
                          _finite(fields[7], "victim_y"), _integer(fields[8], "substep"), sequence)
            if fields[4] not in {"0", "1"} or shot_id not in launches or hit.round_id != round_id:
                raise ShotArtifactError("hit before launch or with invalid round/self flag")
            if (hit.shooter == hit.victim) != hit.self_hit:
                raise ShotArtifactError("self-hit flag differs from player identity")
            hits.setdefault(shot_id, []).append(hit)
            continue
        if event == "BOTTEST_SHOT_CENSOR":
            if len(fields) != 3:
                raise ShotArtifactError("malformed censor event")
            shot_id = ShotId(_integer(fields[0], "shot_id"))
            if shot_id not in launches or shot_id in terminals or shot_id in censored or _integer(fields[1], "round") != round_id or fields[2] != "slot_reuse":
                raise ShotArtifactError("invalid censor event")
            censored[shot_id] = fields[2]
            continue
        if event == "BOTTEST_SHOT_DOT":
            if len(fields) != 4:
                raise ShotArtifactError("malformed path dot")
            dot_round = _integer(fields[0], "round")
            shot_id = ShotId(_integer(fields[1], "shot_id"))
            if not trace_enabled or shot_id not in launches:
                raise ShotArtifactError("unexpected trace dot")
            if shot_id not in terminals:
                raise ShotArtifactError("trace dot precedes terminal")
            if dot_round != round_id or dot_round != launches[shot_id].round_id:
                raise ShotArtifactError("trace dot has an invalid round")
            paths.setdefault(shot_id, []).append((_finite(fields[2], "dot_x"), _finite(fields[3], "dot_y")))
            continue
        raise ShotArtifactError(f"unsupported telemetry event: {event}")

    raw = RawShotEvents(
        tuple(sorted(launches.values(), key=lambda launch: launch.shot_id)),
        tuple(terminals.items()),
        tuple((shot_id, tuple(rows)) for shot_id, rows in hits.items()),
        tuple((shot_id, tuple(points)) for shot_id, points in paths.items()),
        tuple(censored.items()),
        tuple(debris_hits),
        tuple(score_awards),
    )
    return normalize_shot_events(raw, trace_enabled)
