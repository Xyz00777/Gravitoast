from __future__ import annotations

import math
import re
from dataclasses import dataclass

from shot_models import ShotRecord

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_ACK = re.compile(
    rf'^NW_LAUNCH_ACK \{{"shot_id":(\d+),"round_id":(\d+),"target":\[({_NUMBER}),({_NUMBER})\]\}}$'
)
_LAUNCH = re.compile(
    rf'^NW_LAUNCH \{{"timestamp":[^,]+,"origin":\[({_NUMBER}),({_NUMBER})\],'
    rf'"target":\[({_NUMBER}),({_NUMBER})\],"speed":({_NUMBER}),"angle":({_NUMBER})'
)


@dataclass(frozen=True, slots=True)
class LaunchIntent:
    shot_id: int | None
    round_id: int | None
    origin: tuple[float, float] | None
    target: tuple[float, float]
    speed: float | None
    angle: float | None


@dataclass(frozen=True, slots=True)
class ShotAccuracy:
    planned_shots: int
    resolved_shots: int
    intended_hits: int
    other_opponent_hits: int

    @property
    def intended_hit_rate(self) -> float | None:
        if not self.resolved_shots:
            return None
        return self.intended_hits / self.resolved_shots


def parse_launch_intents(output: str) -> tuple[LaunchIntent, ...]:
    intents: list[LaunchIntent] = []
    for line in output.splitlines():
        if match := _ACK.fullmatch(line):
            shot_id, round_id, target_x, target_y = match.groups()
            intents.append(LaunchIntent(int(shot_id), int(round_id), None, (float(target_x), float(target_y)), None, None))
        elif match := _LAUNCH.match(line):
            origin_x, origin_y, target_x, target_y, speed, angle = match.groups()
            intents.append(LaunchIntent(
                None,
                None,
                (float(origin_x), float(origin_y)),
                (float(target_x), float(target_y)),
                float(speed),
                float(angle),
            ))
    return tuple(intents)


def _matches_record(record: ShotRecord, intent: LaunchIntent) -> bool:
    if intent.shot_id is not None:
        return intent.shot_id == record.shot_id and intent.round_id == record.round_id
    if intent.origin is None or intent.speed is None or intent.angle is None:
        return False
    return (
        math.hypot(record.origin_x - intent.origin[0], record.origin_y - intent.origin[1]) <= 0.02
        and abs(record.speed - intent.speed) <= 1e-4
        and abs((record.angle - intent.angle + 180.0) % 360.0 - 180.0) <= 1e-4
    )


def accuracy_for_player(
    records: tuple[ShotRecord, ...],
    output: str,
    player_name: str,
) -> ShotAccuracy:
    intents = list(parse_launch_intents(output))
    planned = resolved = intended = other = 0
    for record in records:
        if record.name != player_name:
            continue
        intent_index = next((
            index for index, intent in enumerate(intents)
            if _matches_record(record, intent)
        ), None)
        if intent_index is None:
            continue
        intent = intents.pop(intent_index)
        planned += 1
        if record.status != "resolved":
            continue
        resolved += 1
        intended_hit = any(
            not hit.self_hit
            and math.hypot(hit.victim_x - intent.target[0], hit.victim_y - intent.target[1]) <= 4.0
            for hit in record.hit_events
        )
        if intended_hit:
            intended += 1
        elif record.opponent_hit:
            other += 1
    return ShotAccuracy(planned, resolved, intended, other)
