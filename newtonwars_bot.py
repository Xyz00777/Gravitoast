#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Run: uv run newtonwars_bot.py HOST [--port PORT] [--mode auto|informed|search] [--name-animation PRESET] [--debug]
# 3. Or make executable and run:
#      chmod +x newtonwars_bot.py && ./newtonwars_bot.py HOST
# ──────────────────

from __future__ import annotations

import argparse
import ipaddress
import itertools
import math
import os
import random
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Final

from aim_feedback import AimFeedback, ShotKey, evaluate_miss
from gravity import GravityField, Point
from strategy import (
    ENERGY_RESERVE,
    PLAYER_RADIUS,
    AimContext,
    Planet,
    ShotPlan,
    choose_hidden_shot,
    choose_informed_shot,
)
from visualizer import BotVisualizer

HEADER: Final = struct.Struct("<II")
FLOATS: Final = struct.Struct("<ff")
PLANET: Final = struct.Struct("<dddd")
DOUBLE_HEADER: Final = struct.Struct("<ddI")
NAME_MAX_LENGTH: Final = 15
NAME_ANIMATION_SPINNER: Final = ("|", "/", "-", "\\")
NAME_ANIMATION_PRESETS: Final = ("spinner", "marquee", "typewriter", "scanner", "bounce", "glitch")
NAME_ANIMATION_INTERVAL_LOCAL: Final = 0.2
NAME_ANIMATION_INTERVAL_REMOTE: Final = 1.0
NAME_MARQUEE_MAX_SOURCE: Final = 64
NAME_GLITCH_ALPHABET: Final = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    "!@#$%^&*()-_=+[]{};:,.<>/?|~"
)

_debug_log: str | None = None


def dbg(message: str) -> None:
    if _debug_log is None:
        return
    with open(_debug_log, "a", encoding="utf-8") as log:
        log.write(f"{time.strftime('%H:%M:%S')} {message}\n")


@dataclass(frozen=True, slots=True)
class Options:
    host: str
    port: int
    mode: str
    name: str
    debug: bool = False
    name_animation: str | None = None
    name_animation_frames: tuple[str, ...] | None = None
    name_animation_interval: float | None = None
    visualize: bool = False
    visualize_port: int = 8080
    export_viz: str | None = None
    min_slingshots: int = 0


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


def _printable_name(value: str) -> str:
    return "".join(character for character in value if character.isascii() and character.isprintable())


def _spinner_frames(name: str) -> tuple[str, ...]:
    prefix = _printable_name(name)[: NAME_MAX_LENGTH - 2]
    return tuple(f"{prefix} {spinner}" for spinner in NAME_ANIMATION_SPINNER)


def _marquee_frames(name: str) -> tuple[str, ...]:
    source = _printable_name(name)[:NAME_MARQUEE_MAX_SOURCE]
    if not source:
        return (" ",)
    text = f"*** {source} ***"
    padded = " " * NAME_MAX_LENGTH + text + " " * NAME_MAX_LENGTH
    return tuple(padded[offset : offset + NAME_MAX_LENGTH] for offset in range(1, NAME_MAX_LENGTH + len(text)))


def _typewriter_frames(name: str) -> tuple[str, ...]:
    label = _printable_name(name)[:NAME_MAX_LENGTH] or " "
    typing = tuple(label[:index] for index in range(1, len(label) + 1))
    erasing = tuple(label[:index] for index in range(len(label) - 1, 0, -1))
    return typing + (label, label) + erasing + (" ",)


def _scanner_frames(name: str) -> tuple[str, ...]:
    label = _printable_name(name)[:8].ljust(8)
    positions = tuple(range(4)) + tuple(range(2, 0, -1))
    return tuple(
        f"{label} [{' ' * position}={' ' * (3 - position)}]"
        for position in positions
    )


def _bounce_frames(name: str) -> tuple[str, ...]:
    label = _printable_name(name)[: NAME_MAX_LENGTH - 4]
    if not label:
        return (" ",)
    maximum = NAME_MAX_LENGTH - len(label)
    offsets = tuple(range(maximum + 1)) + tuple(range(maximum - 1, 0, -1))
    return tuple(" " * offset + label for offset in offsets)


def _glitch_frames(name: str) -> tuple[str, ...]:
    label = _printable_name(name)[:NAME_MAX_LENGTH]
    if not label:
        return (" ",)
    rng = random.Random(label)
    scrambled = tuple("".join(rng.choice(NAME_GLITCH_ALPHABET) for _ in label) for _ in range(3))
    resolving = tuple(
        label[:index] + "".join(rng.choice(NAME_GLITCH_ALPHABET) for _ in label[index:])
        for index in range(1, len(label))
    )
    return scrambled + resolving + (label, label)


def name_animation_frames(
    name: str,
    preset: str | None = None,
    custom_frames: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Build animation frames that fit the server's 15 printable-ASCII-character name field."""
    if custom_frames is not None:
        frames = tuple(_printable_name(frame)[:NAME_MAX_LENGTH] for frame in custom_frames)
        return frames or (" ",)
    match preset or "spinner":
        case "spinner":
            return _spinner_frames(name)
        case "marquee":
            return _marquee_frames(name)
        case "typewriter":
            return _typewriter_frames(name)
        case "scanner":
            return _scanner_frames(name)
        case "bounce":
            return _bounce_frames(name)
        case "glitch":
            return _glitch_frames(name)
        case other:
            raise ValueError(f"unknown name animation preset: {other}")


def name_animation_interval(host: str, port: int) -> float:
    """Animate quickly on loopback but respect the remote connection rate limit."""
    try:
        addresses = {
            entry[4][0].split("%", 1)[0]
            for entry in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        }
        if addresses and all(ipaddress.ip_address(address).is_loopback for address in addresses):
            return NAME_ANIMATION_INTERVAL_LOCAL
    except (OSError, ValueError):
        return NAME_ANIMATION_INTERVAL_REMOTE
    return NAME_ANIMATION_INTERVAL_REMOTE


def animate_name(
    connection: socket.socket,
    frames: tuple[str, ...],
    interval: float,
    send_lock: threading.Lock,
) -> None:
    """Update the server-side name until the connection closes or the process exits."""
    for frame in itertools.cycle(frames):
        time.sleep(interval)
        try:
            with send_lock:
                connection.sendall(f"n {frame}\n".encode())
        except OSError:
            return


def run(options: Options) -> None:
    global _debug_log
    if options.debug and _debug_log is None:
        slug = "".join(character if character.isalnum() else "-" for character in options.name)
        _debug_log = f"nwbot-debug-{slug}-{os.getpid()}.log"
        print(f"verbose bot log: {_debug_log}", flush=True)
        dbg(f"session start: host={options.host} port={options.port} mode={options.mode} name={options.name}")
    with socket.create_connection((options.host, options.port), timeout=15) as connection:
        connection.settimeout(None)
        send_lock = threading.Lock()

        def send(payload: bytes) -> None:
            with send_lock:
                connection.sendall(payload)

        read_welcome(connection); send(f"n {options.name}\n".encode())
        read_welcome(connection)
        send(b"b 9\n")
        while connection.recv(4, socket.MSG_PEEK) != b"\x01\x00\x00\x00": (time.sleep(0.001) if (pk := connection.recv(4, socket.MSG_PEEK)) and b"\x01\x00\x00\x00".startswith(pk) else connection.recv(1))
        if options.name_animation is not None or options.name_animation_frames is not None:
            interval = options.name_animation_interval or name_animation_interval(options.host, options.port)
            frames = name_animation_frames(options.name, options.name_animation, options.name_animation_frames)
            animation = "custom" if options.name_animation_frames is not None else (options.name_animation or "spinner")
            threading.Thread(
                target=animate_name,
                args=(connection, frames, interval, send_lock),
                name="name-animation",
                daemon=True,
            ).start()
            print(f"animating player name with {animation} every {interval:.2f}s", flush=True)

        own_id: int | None = None
        players: dict[int, Point] = {}
        planets: tuple[Planet, ...] = ()
        gravity = GravityField()
        feedback = AimFeedback()
        informed = False
        started = False
        active_shot: tuple[float, float] | None = None
        active_attempt: tuple[AimContext, ShotPlan, int | None, int] | None = None
        last_aimed_target: Point | None = None; in_flight_targets: dict[int, float] = {}
        joined = False
        position_reset_done = False
        shot_number = 0
        shot_started_at = 0.0
        pending_context: AimContext | None = None
        energy_request_pending = False
        waiting_for_energy = False
        energy_retry_at = 0.0
        position_changes: dict[int, Point] = {}
        move_generations: dict[int, int] = {}
        reported_regions: set[tuple[int, int]] = set()
        spawn_points: set[Point] = set()
        traces_seen = 0
        launches_seen = 0
        visualizer = (
            BotVisualizer(
                export_path=options.export_viz,
                live_server=options.visualize,
                port=options.visualize_port,
            )
            if (options.visualize or options.export_viz)
            else None
        )

        while True:
            now = time.monotonic()
            if started and shot_started_at > 0.0 and now - shot_started_at > 12.0:
                dbg(f"shot in flight timed out after {now - shot_started_at:.1f}s without server completion; unlocking")
                started = False
                active_shot = None
                active_attempt = None
                pending_context = None

            if energy_request_pending or waiting_for_energy:
                timeout = max(0.0, energy_retry_at - time.monotonic())
                readable, _, _ = select.select([connection], [], [], timeout)
                if not readable:
                    send(b"u\n")
                    energy_request_pending = True
                    waiting_for_energy = False
                    energy_retry_at = time.monotonic() + 0.25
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
                    if visualizer is not None:
                        visualizer.update_players(players, own_id)
                case 3:
                    x, y = FLOATS.unpack(read_exact(connection, FLOATS.size))
                    position = Point(x, y)
                    previous = players.get(player_id)
                    if previous is not None and math.hypot(previous.x - x, previous.y - y) > 1.0:
                        position_changes[player_id] = position
                        move_generations[player_id] = move_generations.get(player_id, 0) + 1
                        feedback.discard_position(previous); in_flight_targets.pop(player_id, None)
                        if player_id == own_id:
                            # We were killed and respawned: any shot previously in flight was terminated or
                            # overwritten by debris on the server. Unlock started immediately so we don't stall!
                            started = False; in_flight_targets.clear()
                            active_shot = None
                            active_attempt = None
                            pending_context = None
                            energy_request_pending = False
                            waiting_for_energy = False
                            dbg(f"own bot respawned at ({x:.1f}, {y:.1f}); cleared active shot state")
                        if visualizer is not None:
                            visualizer.record_death(player_id, previous, position)
                    if len(position_changes) >= max(2, len(players) // 2 + 1) and not position_reset_done and not informed:
                        gravity.clear()
                        feedback.clear()
                        reported_regions.clear()
                        spawn_points.clear()
                        move_generations.clear()
                        if visualizer is not None:
                            visualizer.clear()
                        spawn_points.update(position_changes.values())
                        started = False; in_flight_targets.clear()
                        active_shot = None
                        active_attempt = None
                        shot_number = 0
                        pending_context = None
                        energy_request_pending = False
                        waiting_for_energy = False
                        energy_retry_at = 0.0
                        traces_seen = 0
                        launches_seen = 0
                        position_reset_done = True
                        print("multiple players repositioned; reset learned planet map for the new round", flush=True)
                        dbg(f"layout reset trigger: {sorted((pid, (point.x, point.y)) for pid, point in position_changes.items())}")
                        position_changes.clear()
                    players[player_id] = position
                    spawn_points.add(position)
                    if visualizer is not None:
                        visualizer.update_players(players, own_id)
                case 5:
                    angle, speed = struct.unpack("<dd", read_exact(connection, 16))
                    launches_seen += 1
                    dbg(f"player {player_id} shot begin: speed={speed:.1f}, angle={angle:.2f}°")
                    if player_id == own_id and speed >= 5.0:
                        print(f"shot accepted: speed={speed:.1f}, angle={angle:.2f}°", flush=True); started = False if informed else started
                case 6:
                    angle, speed, count = DOUBLE_HEADER.unpack(read_exact(connection, DOUBLE_HEADER.size))
                    raw_path = read_exact(connection, count * FLOATS.size)
                    path = tuple(Point(x, y) for x, y in FLOATS.iter_unpack(raw_path))
                    hidden_layout = not informed or options.mode == "search"
                    learned = gravity.observe_path(path, tuple(players.values()))
                    traces_seen += 1
                    if visualizer is not None and traces_seen % 5 == 0:
                        visualizer.update_field(gravity, tuple(players.values()))
                    dbg(
                        f"observed player {player_id} shot: {count} points, +{learned} samples, "
                        f"{gravity.coverage} cells, {gravity.dropped} cumulative rejected, "
                        f"{gravity.paths_seen} paths seen"
                    )
                    if hidden_layout and learned and gravity.paths_seen % 5 == 0:
                        for region in gravity.planet_regions(tuple(spawn_points)):
                            region_key = (round(region.x / 100), round(region.y / 100))
                            if region_key not in reported_regions:
                                reported_regions.add(region_key)
                                dbg(
                                    f"possible planet region near ({region.x:.0f}, {region.y:.0f}); "
                                    f"supported by {region.supporting_paths} independent paths"
                                    f"{' (near player spawn; low confidence)' if region.near_spawn else ''}"
                                )
                    if traces_seen % 25 == 0:
                        print(
                            f"learning progress: {traces_seen} paths, {gravity.samples} samples, "
                            f"{gravity.coverage} cells, {len(reported_regions)} regions, {launches_seen} launches",
                            flush=True,
                        )
                    if player_id == own_id and active_shot is not None and math.isclose(angle, active_shot[0], abs_tol=1e-4) and math.isclose(speed, active_shot[1], abs_tol=1e-4):
                        is_hit = False
                        is_crashed = False
                        observed_dist = None
                        if active_attempt is not None and own_id is not None:
                            context, plan, target_pid, target_generation = active_attempt
                            current_target = players.get(target_pid) if target_pid is not None else None
                            current_origin = players.get(own_id)
                            if (
                                current_target is not None
                                and current_origin is not None
                                and math.hypot(current_target.x - plan.target.x, current_target.y - plan.target.y) <= PLAYER_RADIUS
                                and math.hypot(current_origin.x - context.origin.x, current_origin.y - context.origin.y) <= PLAYER_RADIUS
                                and move_generations.get(target_pid, 0) == target_generation
                            ):
                                observed = feedback.observe(
                                    (context, plan),
                                    path,
                                    planets if (informed and options.mode != "search") else gravity.planet_tuple(),
                                )
                                if observed is not None:
                                    observed_dist = observed.distance
                                    print(f"own-shot feedback: miss={observed.distance:.2f}, angle={observed.angle:.2f}°", flush=True)
                                    is_hit = observed.distance <= PLAYER_RADIUS
                                    if not is_hit and observed.distance <= (55.0 if context.min_slingshots > 0 else 24.0):
                                        last_aimed_target = plan.target
                                    else:
                                        last_aimed_target = None
                                elif _debug_log is not None:
                                    _, reason = evaluate_miss(ShotKey.for_plan(context, plan), path)
                                    dbg(f"own-shot feedback rejected: {reason}")
                                if current_origin is not None:
                                    opp_enemies = tuple(
                                        p for pid, p in players.items() if pid != own_id and pid != target_pid
                                    )
                                    feedback.observe_opportunistic(
                                        current_origin,
                                        plan.speed,
                                        plan.angle,
                                        opp_enemies,
                                        path,
                                        context.min_slingshots,
                                        planets if (informed and options.mode != "search") else gravity.planet_tuple(),
                                    )
                            elif _debug_log is not None:
                                if target_pid is None:
                                    reason = "shot was not aimed at a reported player position"
                                elif target_pid not in players:
                                    reason = "target report disappeared during flight"
                                elif math.hypot(players[target_pid].x - plan.target.x, players[target_pid].y - plan.target.y) > PLAYER_RADIUS:
                                    reason = "target moved away from planned point"
                                elif current_origin is None:
                                    reason = "own position report disappeared during flight"
                                elif math.hypot(current_origin.x - context.origin.x, current_origin.y - context.origin.y) > PLAYER_RADIUS:
                                    reason = "own origin moved during flight"
                                else:
                                    reason = f"target moved during flight (generation {move_generations.get(target_pid, 0)} vs launch {target_generation})"
                                dbg(f"own-shot feedback gate rejected: {reason}")

                            if len(path) >= 3 and len(path) < 1999:
                                end = path[-1]
                                if 0.0 <= end.x <= 1885.0 and 0.0 <= end.y <= 1060.0:
                                    if all(math.hypot(end.x - p.x, end.y - p.y) > 12.0 for p in players.values()):
                                        is_crashed = True
                                        if True:  # clear target bias on crash so bot targets open corridors
                                            last_aimed_target = None

                            if visualizer is not None:
                                visualizer.record_shot(
                                    shot_number,
                                    context,
                                    plan,
                                    path,
                                    miss=observed_dist,
                                    hit=is_hit,
                                    crashed=is_crashed,
                                )
                        started = False
                        active_shot = None
                        active_attempt = None
                        shot_number += 1
                    elif player_id != own_id and visualizer is not None:
                        visualizer.record_opponent_shot(player_id, speed, angle, path)
                case 7:
                    read_exact(connection, 4)
                case 8:
                    energy = struct.unpack("<d", read_exact(connection, 8))[0]
                    if player_id == own_id and energy_request_pending:
                        energy_request_pending = False
                        if pending_context is not None:
                            planning_started = time.monotonic()
                            use_planets = informed and options.mode != "search"
                            engaged = False
                            if use_planets:
                                plan = choose_informed_shot(pending_context, planets, energy)
                                aiming_mode = "informed"
                            else:
                                obstacles = gravity.obstacles(tuple(players.values()))
                                # Finish what we started: a real near-miss on a still-present enemy beats any
                                # model prediction, so refine that (target, speed) instead of re-planning.
                                plan, wait_for_engaged_speed = feedback.engagement_plan(
                                    pending_context, energy, ENERGY_RESERVE, gravity, obstacles
                                )
                                engaged = plan is not None
                                engaged_key = feedback.engaged_key(pending_context) if wait_for_engaged_speed else None
                                hold_for_engaged = (
                                    wait_for_engaged_speed
                                    and engaged_key is not None
                                    and (engaged_key.speed + ENERGY_RESERVE - energy) <= 7.0
                                )
                                if engaged:
                                    aiming_mode = "engaged"
                                elif hold_for_engaged and engaged_key is not None:
                                    aiming_mode = "engaged"
                                    dbg(
                                        f"holding fire briefly for engaged target ({engaged_key.target.x:.0f}, "
                                        f"{engaged_key.target.y:.0f}) at speed {engaged_key.speed:.1f}; energy={energy:.1f}"
                                    )
                                else:
                                    last_target_pt = None
                                    if engaged_key is not None:
                                        last_target_pt = engaged_key.target
                                    elif active_attempt is not None:
                                        last_target_pt = active_attempt[1].target
                                    elif last_aimed_target is not None:
                                        last_target_pt = last_aimed_target

                                    exhausted = {
                                        (k.target, k.speed)
                                        for k, b in feedback.best_outcome.items()
                                        if b.distance > 28.0 and k.origin == pending_context.origin
                                    }
                                    plan = choose_hidden_shot(
                                        pending_context,
                                        gravity,
                                        energy,
                                        obstacles,
                                        engaged_target=last_target_pt,
                                        exhausted_targets=exhausted,
                                        crashed_angles=feedback.crashed_for_origin(pending_context.origin),
                                    )
                                    aiming_mode = "learned-field" if plan is not None and plan.learned_field else "exploration"
                            planning_ms = (time.monotonic() - planning_started) * 1000.0
                            if plan is None:
                                waiting_for_energy = True
                                energy_retry_at = time.monotonic() + 0.25
                            else:
                                if use_planets:
                                    active_attempt = None; tpid = next((pid for pid, pt in players.items() if pid != own_id and math.hypot(pt.x - plan.target.x, pt.y - plan.target.y) <= PLAYER_RADIUS), None); (in_flight_targets.__setitem__(tpid, time.monotonic() + max(1.0, plan.flight_frames / 40.0)) if tpid is not None else None)
                                else:
                                    if not engaged:
                                        corrected = feedback.correct(pending_context, plan, obstacles, gravity)
                                        if corrected.angle != plan.angle:
                                            print(f"feedback correction: {plan.angle:.2f}° -> {corrected.angle:.2f}°", flush=True)
                                        plan = corrected
                                    target_pid: int | None = next(
                                        (
                                            pid
                                            for pid, point in players.items()
                                            if pid != own_id
                                            and math.hypot(point.x - plan.target.x, point.y - plan.target.y) <= PLAYER_RADIUS
                                        ),
                                        None,
                                    )
                                    active_attempt = (
                                        pending_context,
                                        plan,
                                        target_pid,
                                        move_generations.get(target_pid, 0),
                                    )
                                send(f"v {plan.speed:.8f}\n{plan.angle:.8f}\n".encode())
                                started = True
                                shot_started_at = time.monotonic()
                                active_shot = (plan.angle, plan.speed)
                                pending_context = None
                                waiting_for_energy = False
                                print(
                                    f"aiming with {aiming_mode} at speed={plan.speed:.1f}, angle={plan.angle:.2f}° "
                                    f"(energy={energy:.1f}, target={plan.target.x:.1f},{plan.target.y:.1f}, "
                                    f"slingshots={plan.slingshots}, planning_ms={planning_ms:.2f})",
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
                        feedback.clear()
                        reported_regions.clear()
                        spawn_points.clear()
                        move_generations.clear()
                        if visualizer is not None:
                            visualizer.clear()
                        started = False; in_flight_targets.clear()
                        active_shot = None
                        active_attempt = None
                        shot_number = 0
                        pending_context = None
                        energy_request_pending = False
                        waiting_for_energy = False
                        energy_retry_at = 0.0
                        traces_seen = 0
                        launches_seen = 0
                        print("planet layout changed; reset learned data for the new round", flush=True)
                        dbg(f"planet layout changed: {count} records, replacing {len(planets)}")
                    planets = new_planets
                    informed = True
                case other:
                    if other not in (168632382, 1701736294, 0x0A0D223E, 73790, 1634300500): raise ConnectionError(f"unknown server message type {other}")

            if own_id is None or own_id not in players or started:
                continue
            now_m = time.monotonic()
            in_flight_targets = {pid: t for pid, t in in_flight_targets.items() if t > now_m and pid in players}
            unengaged = tuple(point for pid, point in players.items() if pid != own_id and pid not in in_flight_targets)
            enemies = unengaged if unengaged else tuple(point for pid, point in players.items() if pid != own_id)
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
                options.min_slingshots,
            )
            if not energy_request_pending and not waiting_for_energy:
                send(b"u\n")
                energy_request_pending = True
                energy_retry_at = time.monotonic() + 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="NewtonWars bot: physics aiming or hidden-planet search.")
    parser.add_argument("host", help="NewtonWars server hostname or IP")
    parser.add_argument("--port", type=int, default=3490)
    parser.add_argument("--mode", choices=("auto", "informed", "search"), default="auto")
    parser.add_argument("--name", default="NewtonBot")
    parser.add_argument(
        "--min-slingshots",
        "--slingshots",
        type=int,
        default=0,
        dest="min_slingshots",
        metavar="X",
        help="minimum number of planets the bot must slingshot around before hitting another player (default: 0)",
    )
    parser.add_argument(
        "--animate-name",
        action="store_true",
        help="shorthand for --name-animation spinner",
    )
    parser.add_argument(
        "--name-animation",
        choices=NAME_ANIMATION_PRESETS,
        default=None,
        help="name animation preset",
    )
    parser.add_argument(
        "--name-animation-frames",
        default=None,
        metavar="FRAMES",
        help="custom '|'-separated frames, each up to 15 printable ASCII characters",
    )
    parser.add_argument(
        "--name-animation-interval",
        type=float,
        default=None,
        metavar="SECONDS",
        help="seconds between name animation frames (default: 0.2 on loopback, 1.0 for remote servers)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="write verbose per-shot diagnostics to nwbot-debug-NAME-PID.log",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="launch interactive real-time browser visualizer on --visualize-port (default: 8080)",
    )
    parser.add_argument(
        "--visualize-port",
        type=int,
        default=8080,
        help="HTTP port for interactive browser visualizer",
    )
    parser.add_argument(
        "--export-viz",
        default=None,
        metavar="PATH",
        help="export interactive HTML visualizer to standalone HTML file upon updates/exit",
    )
    args = parser.parse_args()
    if args.min_slingshots < 0:
        parser.error("--min-slingshots must be non-negative")
    if args.name_animation is not None and args.name_animation_frames is not None:
        parser.error("--name-animation and --name-animation-frames are mutually exclusive")
    if args.animate_name and args.name_animation_frames is not None:
        parser.error("--animate-name and --name-animation-frames are mutually exclusive")
    preset = args.name_animation or ("spinner" if args.animate_name else None)
    custom_frames = tuple(args.name_animation_frames.split("|")) if args.name_animation_frames is not None else None
    if args.name_animation_interval is not None:
        if preset is None and custom_frames is None:
            parser.error("--name-animation-interval requires an animation option")
        if args.name_animation_interval <= 0:
            parser.error("--name-animation-interval must be positive")
    try:
        run(
            Options(
                args.host,
                args.port,
                args.mode,
                args.name,
                args.debug,
                preset,
                custom_frames,
                args.name_animation_interval,
                args.visualize,
                args.visualize_port,
                args.export_viz,
                args.min_slingshots,
            )
        )
    except ConnectionError as error:
        print(f"server connection ended; discarding session data: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
