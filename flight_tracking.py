from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from gravity import Point

_FLIGHT_TTL: Final = 180.0
_MAX_FLIGHTS: Final = 128


@dataclass(frozen=True, slots=True)
class ShotSignal:
    shooter: int
    angle: float
    speed: float
    shot_id: int | None
    round_id: int | None


@dataclass(frozen=True, slots=True)
class Flight:
    signal: ShotSignal
    origin: Point
    started: float

    def elapsed_frames(self, now: float, hz: float) -> float:
        """Estimate a lower bound with slack for packet timing and frame-rate jitter."""
        return max(0.0, now - self.started - 0.35) * hz * 0.8


@dataclass(frozen=True, slots=True)
class TargetLock:
    player_id: int
    expires: float


class FlightTracker:
    def __init__(self) -> None:
        self._flights: dict[Flight, TargetLock | None] = {}
        self._previous_positions: dict[int, tuple[Point, float]] = {}

    def launch(self, flight: Flight) -> None:
        self._flights[flight] = None
        if len(self._flights) > _MAX_FLIGHTS:
            del self._flights[next(iter(self._flights))]

    def finish(self, signal: ShotSignal) -> Flight | None:
        for flight in self._flights:
            launched = flight.signal
            if launched.shooter != signal.shooter:
                continue
            if signal.shot_id is not None:
                matched = launched.shot_id == signal.shot_id and launched.round_id == signal.round_id
            else:
                matched = (
                    launched.shot_id is None
                    and abs((launched.angle - signal.angle + 180) % 360 - 180) <= 0.01
                    and math.isclose(launched.speed, signal.speed, abs_tol=0.0001)
                )
            if matched:
                del self._flights[flight]
                return flight
        return None

    def active(self, now: float) -> tuple[Flight, ...]:
        self._flights = {
            flight: lock if lock is not None and lock.expires > now else None
            for flight, lock in self._flights.items() if now - flight.started < _FLIGHT_TTL
        }
        return tuple(self._flights)

    def lock(self, flight: Flight, target: TargetLock) -> None:
        current = self._flights[flight]
        if current is None or target.expires < current.expires:
            self._flights[flight] = target

    def locks(self, now: float) -> tuple[TargetLock, ...]:
        return tuple(lock for lock in self._flights.values() if lock is not None and lock.expires > now)

    def player_moved(self, player_id: int, previous: Point, now: float) -> None:
        self._previous_positions[player_id] = (previous, now + 0.5)
        for flight, lock in self._flights.items():
            if lock is not None and lock.player_id == player_id:
                self._flights[flight] = None

    def contact_positions(self, current: tuple[Point, ...], now: float) -> tuple[Point, ...]:
        return current + tuple(point for point, expires in self._previous_positions.values() if expires > now)

    def clear(self) -> None:
        self._flights.clear()
        self._previous_positions.clear()
