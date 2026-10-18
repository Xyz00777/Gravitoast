#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: uv run newtonwars_bot.py HOST [--port PORT] [--mode auto|informed|search]
# 3. Or make executable and run:
#      chmod +x newtonwars_bot.py && ./newtonwars_bot.py HOST
# ──────────────────

from __future__ import annotations

import argparse
import math
import select
import socket
import struct
import time
from dataclasses import dataclass
from typing import Final

from gravity import GravityField, Point
from strategy import AimContext, Planet, choose_hidden_shot, choose_informed_shot

HEADER: Final = struct.Struct("<II")
FLOATS: Final = struct.Struct("<ff")
PLANET: Final = struct.Struct("<dddd")
DOUBLE_HEADER: Final = struct.Struct("<ddI")


@dataclass(frozen=True, slots=True)
class Options:
    host: str
    port: int
    mode: str
    name: str


def read_exact(connection: socket.socket, size: int) -> bytes:
    """Read exactly one protocol field or fail when the server disconnects."""
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            raise ConnectionError("server closed the connection")
        data.extend(chunk)
    return bytes(data)


def read_welcome(connection: socket.socket) -> None:
    """Consume the human-readable prompt before switching to binary messages."""
    welcome = bytearray()
    while not welcome.endswith(b"> "):
        welcome.extend(read_exact(connection, 1))
        if len(welcome) > 4096:
            raise ConnectionError("server welcome exceeded 4096 bytes")


def run(options: Options) -> None:
    with socket.create_connection((options.host, options.port), timeout=15) as connection:
        connection.settimeout(None)
        read_welcome(connection)
        connection.sendall(f"n {options.name}\n".encode())
        read_welcome(connection)
        connection.sendall(b"b 9\n")

        own_id: int | None = None
        players: dict[int, Point] = {}
        planets: tuple[Planet, ...] = ()
        gravity = GravityField()
        informed = False
        started = False
        active_shot: tuple[float, float] | None = None
        joined = False
        position_reset_done = False
        shot_number = 0
        pending_context: AimContext | None = None
        energy_request_pending = False
        waiting_for_energy = False
        energy_retry_at = 0.0
        position_changes: dict[int, Point] = {}
        reported_regions: set[tuple[int, int]] = set()
        spawn_points: set[Point] = set()

        while True:
            if energy_request_pending or waiting_for_energy:
                timeout = max(0.0, energy_retry_at - time.monotonic())
                readable, _, _ = select.select([connection], [], [], timeout)
                if not readable:
                    connection.sendall(b"u\n")
                    energy_request_pending = True
                    waiting_for_energy = False
                    energy_retry_at = time.monotonic() + 1.0
                    continue
            message_type, player_id = HEADER.unpack(read_exact(connection, HEADER.size))
            if message_type != 3:
                position_changes.clear()
                position_reset_done = False
            match message_type:
                case 1:
                    own_id = player_id
                case 2:
                    players.pop(player_id, None)
                case 3:
                    x, y = FLOATS.unpack(read_exact(connection, FLOATS.size))
                    position = Point(x, y)
                    if player_id == own_id and player_id in players:
                        previous = players[player_id]
                        if math.hypot(previous.x - x, previous.y - y) > 1.0:
                            position_changes[player_id] = position
                    elif player_id in players and math.hypot(players[player_id].x - x, players[player_id].y - y) > 1.0:
                        position_changes[player_id] = position
                    if len(position_changes) >= 2 and not position_reset_done and not informed:
                        gravity.clear()
                        reported_regions.clear()
                        spawn_points.clear()
                        spawn_points.update(position_changes.values())
                        started = False
                        active_shot = None
                        shot_number = 0
                        pending_context = None
                        energy_request_pending = False
                        waiting_for_energy = False
                        energy_retry_at = 0.0
                        position_reset_done = True
                        print("multiple players repositioned; reset learned planet map for the new round", flush=True)
                        position_changes.clear()
                    players[player_id] = position
                    spawn_points.add(position)
                case 5:
                    angle, speed = struct.unpack("<dd", read_exact(connection, 16))
                    if player_id == own_id and speed >= 5.0:
                        print(f"shot accepted: speed={speed:.1f}, angle={angle:.2f}°", flush=True)
                case 6:
                    angle, speed, count = DOUBLE_HEADER.unpack(read_exact(connection, DOUBLE_HEADER.size))
                    raw_path = read_exact(connection, count * FLOATS.size)
                    path = tuple(Point(x, y) for x, y in FLOATS.iter_unpack(raw_path))
                    hidden_layout = not informed or options.mode == "search"
                    learned = gravity.observe_path(path) if hidden_layout else 0
                    if not hidden_layout:
                        print(f"observed player {player_id} shot: {count} path points (known planet layout)", flush=True)
                    if learned:
                        print(f"observed player {player_id} shot: +{learned} gravity samples, {gravity.coverage} regions", flush=True)
                        for region in gravity.planet_regions(tuple(spawn_points)) if gravity.paths_seen % 5 == 0 else ():
                            region_key = (round(region.x / 100), round(region.y / 100))
                            if region_key not in reported_regions:
                                reported_regions.add(region_key)
                                print(
                                    f"possible planet region near ({region.x:.0f}, {region.y:.0f}); "
                                    f"supported by {region.supporting_paths} independent paths"
                                    f"{' (near player spawn; low confidence)' if region.near_spawn else ''}",
                                    flush=True,
                                )
                    if player_id == own_id and active_shot is not None and math.isclose(angle, active_shot[0], abs_tol=1e-6) and math.isclose(speed, active_shot[1], abs_tol=1e-6):
                        started = False
                        active_shot = None
                        shot_number += 1
                case 7:
                    read_exact(connection, 4)
                case 8:
                    energy = struct.unpack("<d", read_exact(connection, 8))[0]
                    if player_id == own_id and energy_request_pending:
                        energy_request_pending = False
                        if pending_context is not None:
                            use_planets = informed and options.mode != "search"
                            if use_planets:
                                plan = choose_informed_shot(pending_context, planets, energy)
                                aiming_mode = "informed"
                            else:
                                plan = choose_hidden_shot(pending_context, gravity, energy)
                                aiming_mode = "learned-field" if plan is not None and plan.learned_field else "exploration"
                            if plan is None:
                                waiting_for_energy = True
                                energy_retry_at = time.monotonic() + 1.0
                            else:
                                connection.sendall(f"v {plan.speed:.8f}\n{plan.angle:.8f}\n".encode())
                                started = True
                                active_shot = (plan.angle, plan.speed)
                                pending_context = None
                                waiting_for_energy = False
                                print(
                                    f"aiming with {aiming_mode} at speed={plan.speed:.1f}, angle={plan.angle:.2f}° "
                                    f"(energy={energy:.1f})",
                                    flush=True,
                                )
                case 9:
                    count = player_id
                    record_size = struct.unpack("<I", read_exact(connection, 4))[0]
                    if record_size != PLANET.size:
                        raise ConnectionError(f"unsupported planet record size: {record_size}")
                    new_planets = tuple(Planet(*PLANET.unpack(read_exact(connection, record_size))) for _ in range(count))
                    if informed and planets != new_planets:
                        gravity.clear()
                        reported_regions.clear()
                        spawn_points.clear()
                        started = False
                        active_shot = None
                        shot_number = 0
                        pending_context = None
                        energy_request_pending = False
                        waiting_for_energy = False
                        energy_retry_at = 0.0
                        print("planet layout changed; reset learned data for the new round", flush=True)
                    planets = new_planets
                    informed = True
                case other:
                    raise ConnectionError(f"unknown server message type {other}")

            if own_id is None or own_id not in players or started:
                continue
            enemies = tuple(point for pid, point in players.items() if pid != own_id)
            if not enemies:
                pending_context = None
                energy_request_pending = False
                waiting_for_energy = False
                continue
            if not joined:
                print(
                    f"joined live game with at least {len(enemies)} reported opponents; "
                    "learning from active and future shot traces as they finish",
                    flush=True,
                )
                joined = True
            pending_context = AimContext(
                players[own_id],
                enemies,
                shot_number,
            )
            if not energy_request_pending and not waiting_for_energy:
                connection.sendall(b"u\n")
                energy_request_pending = True
                energy_retry_at = time.monotonic() + 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="NewtonWars bot: physics aiming or hidden-planet search.")
    parser.add_argument("host", help="NewtonWars server hostname or IP")
    parser.add_argument("--port", type=int, default=3490)
    parser.add_argument("--mode", choices=("auto", "informed", "search"), default="auto")
    parser.add_argument("--name", default="NewtonBot")
    args = parser.parse_args()
    try:
        run(Options(args.host, args.port, args.mode, args.name))
    except ConnectionError as error:
        print(f"server connection ended; discarding session data: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
