#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
# How to run: uv run round_audit_bot.py HOST [normal bot options]
# Or: uv run run_bot_trials.py /path/to/NewtonWars --bot-script round_audit_bot.py

"""Audit actual bot-frame state at reset boundaries without changing the bot logic."""

from __future__ import annotations

import ast
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import CodeType, FrameType

import newtonwars_bot
from aim_feedback import AimFeedback
from gravity import GravityField


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    gravity_cells: int
    gravity_samples: int
    gravity_paths: int
    gravity_cache: int
    feedback_keys: int
    reported_regions: int
    stale_spawn_points: int
    shot_number: int
    active_shot: bool
    active_attempt: bool
    pending_context: bool
    started: bool
    energy_request_pending: bool
    waiting_for_energy: bool
    energy_retry_at: float

    @classmethod
    def capture(cls, frame: FrameType) -> StateSnapshot:
        values = frame.f_locals
        gravity = values["gravity"]
        feedback = values["feedback"]
        if not isinstance(gravity, GravityField) or not isinstance(feedback, AimFeedback):
            message = "unsupported bot state types at round-reset boundary"
            raise TypeError(message)
        return cls(
            gravity.coverage, gravity.samples, gravity.paths_seen,
            len(gravity.acceleration_cache), len(feedback.observations),
            len(values["reported_regions"]),
            len(values["spawn_points"].difference(values["position_changes"].values())),
            int(values["shot_number"]),
            values["active_shot"] is not None, values["active_attempt"] is not None,
            values["pending_context"] is not None, bool(values["started"]),
            bool(values["energy_request_pending"]), bool(values["waiting_for_energy"]),
            float(values["energy_retry_at"]),
        )

    def require_clean(self) -> None:
        if any(asdict(self).values()):
            message = f"round state leakage: {json.dumps(asdict(self), sort_keys=True)}"
            raise RuntimeError(message)


def reset_boundaries(source: str) -> dict[int, int]:
    boundaries: dict[int, int] = {}
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.If):
            continue
        clears = [
            statement for statement in node.body
            if isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and isinstance(statement.value.func.value, ast.Name)
            and statement.value.func.value.id == "gravity"
            and statement.value.func.attr == "clear"
        ]
        if clears:
            boundaries[clears[0].lineno] = node.body[-1].lineno
    if len(boundaries) != 2:
        message = "expected the bot's two structural reset paths; audit needs updating"
        raise RuntimeError(message)
    return boundaries


@dataclass(slots=True)
class RoundAudit:
    """Record pre-reset evidence and reject uncleared state at either reset path."""

    boundaries: dict[int, int]
    before: StateSnapshot | None = None
    reset_count: int = 0
    finish_lines: frozenset[int] = field(init=False)

    def __post_init__(self) -> None:
        self.finish_lines = frozenset(self.boundaries.values())

    def on_line(self, code: CodeType, line: int) -> None:
        if code is not newtonwars_bot.run.__code__:
            return
        if line in self.boundaries:
            self.before = StateSnapshot.capture(sys._getframe(1))
        if line in self.finish_lines:
            after = StateSnapshot.capture(sys._getframe(1))
            after.require_clean()
            self.reset_count += 1
            print(json.dumps({
                "event": "round_reset_audit", "reset": self.reset_count,
                "before": asdict(self.before) if self.before is not None else None,
                "after": asdict(after), "clean": True,
            }, sort_keys=True), flush=True)


def main() -> None:
    source = Path(newtonwars_bot.__file__).read_text(encoding="utf-8")
    audit = RoundAudit(reset_boundaries(source))
    tool_id = 5
    sys.monitoring.use_tool_id(tool_id, "newtonwars-round-isolation")
    sys.monitoring.register_callback(tool_id, sys.monitoring.events.LINE, audit.on_line)
    sys.monitoring.set_local_events(tool_id, newtonwars_bot.run.__code__, sys.monitoring.events.LINE)
    try:
        newtonwars_bot.main()
    finally:
        sys.monitoring.set_local_events(tool_id, newtonwars_bot.run.__code__, 0)
        sys.monitoring.register_callback(tool_id, sys.monitoring.events.LINE, None)
        sys.monitoring.free_tool_id(tool_id)


if __name__ == "__main__":
    main()
