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
from collections import deque
import ipaddress
import itertools
import json
import math
import os
import random
import select
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Final, assert_never

from aim_feedback import AimFeedback, ShotKey, evaluate_miss
from bot_protocol import BOT_CONFIG_V10, PROTOCOL_VERSION, ROUND_V10, SHOT_BEGIN_V10, SHOT_FIN_V10, ServerConfig
from gravity import GravityField, Point
from handout_methods import (
    ExternalArc,
    HandoutMode,
    ReverseInput,
    drop_acceleration,
    empirical_plan,
    handout_active,
    handout_mode,
    reverse_trace_candidates,
)
from hidden_wire import (
    WireChoiceReason,
    WireValidationContext,
    constrained_hidden_shot_safe,
    retry_hidden_route,
    validate_hidden_wire_plan,
)
from strategy import (
    ENERGY_RESERVE,
    PLAYER_RADIUS,
    AimContext,
    Planet,
    ShotPlan,
    _exploration_shot,
    choose_hidden_shot,
    choose_informed_shot,
)
from visible_refinement import affordable_speed_tiers
try:
    from strategy import simulate_live_shot
except ImportError:
    simulate_live_shot = None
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
DUMMY_KEEPALIVE_INTERVAL: Final = 30.0

_debug_log: str | None = None
_replay_capture: Final = os.environ.get("NW_REPLAY_CAPTURE") == "1"


def dbg(message: str) -> None:
    if _debug_log is None:
        return
    with open(_debug_log, "a", encoding="utf-8") as log:
        log.write(f"{time.strftime('%H:%M:%S')} {message}\n")


def format_speed_value(speed: float) -> tuple[str, float]:
    text = f"{round(speed)}" if abs(speed - round(speed)) < 1e-6 else f"{speed:.2f}"
    return text, float(text)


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
    min_shot_interval: float | None = None
    remote_byte_rate: float | None = None
    dummy: bool = False
    hidden_planner: bool = False
    protocol_version: int = 9


@dataclass(slots=True)
class ShotRecord:
    angle: float
    speed: float
    origin: Point
    attempt: tuple[AimContext, ShotPlan, int | None, int]
    target_pid: int | None
    target_generation: int
    target_point: Point
    safety_expires_at: float
    target_moved: bool = False
    server_shot_id: int | None = None
    server_round_id: int | None = None


def _matching_shot_index(
    history: tuple[ShotRecord, ...] | list[ShotRecord],
    angle: float,
    speed: float,
    origin: Point,
) -> int | None:
    matches = tuple(
        idx for idx, record in enumerate(history)
        if angle == record.angle and speed == record.speed and origin == record.origin
    )
    if len(matches) == 1:
        return matches[0]
    if matches:
        first = history[matches[0]]
        if all(
            history[idx].origin == first.origin
            and history[idx].target_pid == first.target_pid
            and history[idx].target_point == first.target_point
            for idx in matches[1:]
        ):
            return matches[0]
    return None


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
    try_send: Callable[[bytes], bool] | None = None,
) -> None:
    """Update the server-side name until the connection closes or the process exits."""
    for frame in itertools.cycle(frames):
        time.sleep(interval)
        try:
            payload = f"n {frame}\n".encode()
            if try_send is None:
                with send_lock:
                    connection.sendall(payload)
            else:
                try_send(payload)
        except OSError:
            return


def run_dummy(connection: socket.socket, name: str, keepalive_interval: float = DUMMY_KEEPALIVE_INTERVAL) -> None:
    """Stay connected as a passive target: drain protocol traffic without planning or firing.

    The server only pushes events, so draining keeps its send buffer clear. A rare
    name update resets the server's idle timer; it is the least invasive valid
    input and does not create a shot, request energy, or change game state.
    """
    keepalive_at = time.monotonic() + keepalive_interval
    while True:
        readable, _, _ = select.select([connection], [], [], 1.0)
        if readable and not connection.recv(65536):
            return
        now = time.monotonic()
        if now >= keepalive_at:
            try:
                connection.sendall(f"n {name}\n".encode())
            except OSError:
                return
            keepalive_at = now + keepalive_interval


def run(options: Options) -> None:
    global _debug_log
    selected_handout_mode = handout_mode()
    match selected_handout_mode:
        case HandoutMode.OFF:
            handout_enabled = False
            handout_first = False
        case HandoutMode.HANDOUT:
            handout_enabled = True
            handout_first = True
        case HandoutMode.COMBINED:
            handout_enabled = True
            handout_first = False
        case unreachable:
            assert_never(unreachable)
    if options.debug and _debug_log is None:
        slug = "".join(character if character.isalnum() else "-" for character in options.name)
        _debug_log = f"nwbot-debug-{slug}-{os.getpid()}.log"
        print(f"verbose bot log: {_debug_log}", flush=True)
        dbg(f"session start: host={options.host} port={options.port} mode={options.mode} name={options.name}")
    loopback = name_animation_interval(options.host, options.port) == NAME_ANIMATION_INTERVAL_LOCAL
    base_byte_rate = options.remote_byte_rate if options.remote_byte_rate is not None else (0.0 if loopback else 13.5)
    effective_byte_rate = base_byte_rate
    with socket.create_connection((options.host, options.port), timeout=15) as connection:
        connection.settimeout(None)
        send_lock = threading.Lock()
        INITIAL_BYTE_BUDGET = 400.0
        MAX_BYTE_BUDGET = 440.0
        CRITICAL_RESERVE = 64.0
        ANIMATION_RESERVE = 340.0
        POLL_RESERVE = 96.0
        byte_budget = INITIAL_BYTE_BUDGET
        budget_updated_at = time.monotonic()
        cadence_samples: deque[float] = deque(maxlen=9)
        cadence_launches: dict[tuple[int, float, float], deque[float]] = {}

        def _refill_budget_locked(now: float) -> None:
            nonlocal byte_budget, budget_updated_at
            byte_budget = min(MAX_BYTE_BUDGET, byte_budget + max(0.0, now - budget_updated_at) * effective_byte_rate)
            budget_updated_at = now

        def send(payload: bytes, reserve: float = CRITICAL_RESERVE, drop_if_low: bool = False) -> bool:
            nonlocal byte_budget
            if effective_byte_rate <= 0.0:
                with send_lock:
                    connection.sendall(payload)
                return True
            while True:
                with send_lock:
                    _refill_budget_locked(time.monotonic())
                    if byte_budget >= len(payload) + reserve:
                        byte_budget -= len(payload)
                        connection.sendall(payload)
                        return True
                    if drop_if_low:
                        return False
                    wait_s = (len(payload) + reserve - byte_budget) / effective_byte_rate
                time.sleep(wait_s)

        def remaining_byte_budget() -> float:
            with send_lock:
                _refill_budget_locked(time.monotonic())
                return byte_budget

        def wait_time_for_bytes(nbytes: int, reserve: float = CRITICAL_RESERVE) -> float:
            if effective_byte_rate <= 0.0:
                return 0.0
            return max(0.0, (nbytes + reserve - remaining_byte_budget()) / effective_byte_rate)

        read_welcome(connection); send(f"n {options.name}\n".encode())
        read_welcome(connection)
        send(f"b {options.protocol_version}\n".encode())
        while connection.recv(4, socket.MSG_PEEK) != b"\x01\x00\x00\x00": (time.sleep(0.001) if (pk := connection.recv(4, socket.MSG_PEEK)) and b"\x01\x00\x00\x00".startswith(pk) else connection.recv(1))
        if options.dummy:
            print("passive dummy mode: connected, draining updates, not firing", flush=True)
            run_dummy(connection, options.name)
            return
        if options.name_animation is not None or options.name_animation_frames is not None:
            interval = options.name_animation_interval or name_animation_interval(options.host, options.port)
            frames = name_animation_frames(options.name, options.name_animation, options.name_animation_frames)
            animation = "custom" if options.name_animation_frames is not None else (options.name_animation or "spinner")
            animation_lock = threading.Lock()
            animation_tokens = 0.0
            animation_updated_at = time.monotonic()

            def send_animation(payload: bytes) -> bool:
                nonlocal animation_tokens, animation_updated_at
                with animation_lock:
                    now = time.monotonic()
                    animation_tokens = min(
                        float(NAME_MAX_LENGTH + 3),
                        animation_tokens + max(0.0, now - animation_updated_at) * effective_byte_rate * 0.25,
                    )
                    animation_updated_at = now
                    if animation_tokens < len(payload):
                        return False
                    if not send(payload, reserve=ANIMATION_RESERVE, drop_if_low=True):
                        return False
                    animation_tokens -= len(payload)
                    return True

            threading.Thread(
                target=animate_name,
                args=(connection, frames, interval, send_lock, send_animation if effective_byte_rate > 0.0 else send),
                name="name-animation",
                daemon=True,
            ).start()
            print(f"animating player name with {animation} every {interval:.2f}s", flush=True)

        own_id: int | None = None
        protocol_version = options.protocol_version
        server_config: ServerConfig | None = None
        server_round_id = 0
        round_boundary_pending = False
        hidden_pipeline = os.environ.get("NW_HIDDEN_PIPELINE") == "1"
        players: dict[int, Point] = {}
        planets: tuple[Planet, ...] = ()
        gravity = GravityField()
        feedback = AimFeedback()
        informed = False
        started = False
        active_shot: tuple[float, float] | None = None
        active_attempt: tuple[AimContext, ShotPlan, int | None, int] | None = None
        last_aimed_target: Point | None = None
        in_flight_targets: dict[int, tuple[int, float]] = {}
        shot_history: deque[ShotRecord] = deque()
        own_ring_slots: list[tuple[float, float, float] | None] = [None] * 16
        own_ring_cursor = 0
        last_known_energy = 20.0
        recent_external_launches: deque[tuple[int, Point, float, float, float]] = deque()
        last_shot_sent_at = 0.0
        loopback = name_animation_interval(options.host, options.port) == NAME_ANIMATION_INTERVAL_LOCAL
        min_shot_interval = options.min_shot_interval if options.min_shot_interval is not None else (0.0 if loopback else 0.5)
        last_sent_speed: float | None = None
        joined = False
        position_reset_done = False
        shot_number = 0
        launch_number = 0
        shot_started_at = 0.0
        pending_context: AimContext | None = None
        energy_request_pending = False
        waiting_for_energy = False
        energy_retry_at = 0.0
        position_changes: dict[int, Point] = {}
        external_shots: dict[int, deque[tuple[float, float, int | None, float]]] = {}
        move_generations: dict[int, int] = {}
        awaiting_respawn: dict[int, float] = {}
        player_alive_since: dict[int, float] = {}
        player_energy_est: dict[int, float] = {}
        live_own_shots = 0
        sim_hz_samples: deque[float] = deque(maxlen=9)
        sim_launches: dict[tuple[int, float, float], deque[float]] = {}
        last_shotfin_at = time.monotonic()
        intermission_suspected = False
        round_epoch = 0
        deferred_send: dict[str, object] | None = None
        awaiting_launch_ack = False
        pending_launch_acks: deque[tuple[float, float]] = deque()
        launch_times: dict[tuple[float, float, Point], float] = {}
        reported_regions: set[tuple[int, int]] = set()
        spawn_points: set[Point] = set()
        traces_seen = 0
        launches_seen = 0
        external_arcs: dict[tuple[int, float, float], ExternalArc] = {}
        pending_external_arcs: dict[tuple[int, float, float], tuple[Point, float]] = {}
        probed_origins: set[Point] = set()
        pending_drop_probe: tuple[Point, float] | None = None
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
            if handout_enabled:
                external_arcs = {key: arc for key, arc in external_arcs.items() if arc.expires_at > now}
                pending_external_arcs = {key: value for key, value in pending_external_arcs.items() if value[1] > now}
            if hidden_pipeline:
                expired_launches = tuple(
                    key for key, sent_at in launch_times.items() if now - sent_at > 12.0
                )
                for angle, speed, origin in expired_launches:
                    dbg(f"shot in flight timed out after {now - launch_times[(angle, speed, origin)]:.1f}s without server completion; unlocking")
                    launch_times.pop((angle, speed, origin), None)
                    pending_launch_acks.remove((angle, speed)) if (angle, speed) in pending_launch_acks else None
                    timed_out = next((record for record in shot_history if (record.angle, record.speed, record.origin) == (angle, speed, origin)), None)
                    if timed_out is not None:
                        shot_history.remove(timed_out)
                        if timed_out.target_pid is not None and not any(record.target_pid == timed_out.target_pid for record in shot_history):
                            in_flight_targets.pop(timed_out.target_pid, None)
            elif started and shot_started_at > 0.0 and now - shot_started_at > 12.0:
                dbg(f"shot in flight timed out after {now - shot_started_at:.1f}s without server completion; unlocking")
                started = False
                active_shot = None
                active_attempt = None
                pending_context = None
                awaiting_launch_ack = False

            if deferred_send is not None and not select.select((connection,), (), (), 0.0)[0]:
                ds = deferred_send
                deferred_send = None
                ds_epoch = ds["epoch"]
                ds_origin = ds["origin"]
                ds_target_pid = ds["target_pid"]
                ds_gen = ds["generation"]
                ds_use_planets = ds["use_planets"]
                now_d = time.monotonic()
                doomed_now = {
                    v for q in external_shots.values() for (_, _, v, exp) in q if v is not None and exp > now_d
                }
                still_valid = (
                    not intermission_suspected
                    and ds_epoch == round_epoch
                    and own_id in players
                    and players[own_id] == ds_origin
                    and (
                        ds_target_pid is None
                        or (
                            ds_target_pid in players
                            and move_generations.get(ds_target_pid, 0) == ds_gen
                            and ds_target_pid not in awaiting_respawn
                            and not (ds_use_planets and ds_target_pid in doomed_now)
                        )
                    )
                )
                if still_valid:
                    ds_ctx: AimContext = ds["context"]  # type: ignore[assignment]
                    ds_plan: ShotPlan = ds["plan"]  # type: ignore[assignment]
                    ds_angle: float = ds["wire_angle"]  # type: ignore[assignment]
                    ds_speed: float = ds["wire_speed"]  # type: ignore[assignment]
                    ds_payload: bytes = ds["payload"]  # type: ignore[assignment]
                    ds_aiming_mode: str = ds["aiming_mode"]  # type: ignore[assignment]
                    ds_planning_ms: float = ds["planning_ms"]  # type: ignore[assignment]
                    ds_total_aim_ms: float = ds["total_aim_ms"]  # type: ignore[assignment]
                    ds_energy: float = ds["energy"]  # type: ignore[assignment]
                    ds_obstacles: tuple[tuple[float, float, float], ...] = ds["obstacles"]  # type: ignore[assignment]
                    ds_choice_reason: str | None = ds["choice_reason"]  # type: ignore[assignment]
                    ds_wire_miss: float | None = ds["selected_wire_miss"]  # type: ignore[assignment]
                    # Rebuild payload in case last_sent_speed changed while draining
                    ds_speed_text, _ = format_speed_value(ds_speed)
                    ds_angle_text = "0.0000" if ds_angle == 0.0 else f"{ds_angle:.4f}"
                    ds_payload = (
                        (f"v {ds_speed_text}\n" if last_sent_speed is None or abs(ds_speed - last_sent_speed) > 1e-6 else "")
                        + f"{ds_angle_text}\n"
                    ).encode()
                    active_attempt = (ds_ctx, ds_plan, ds_target_pid, ds_gen)
                    lock_expiry = now_d + min(25.0, max(6.0, (ds_plan.flight_frames or 80.0) / 5.0 + 3.0))
                    history_expiry = now_d + min(120.0, max(30.0, (ds_plan.flight_frames or 80.0) / 2.5 + 15.0))
                    if ds_target_pid is not None:
                        in_flight_targets[ds_target_pid] = (ds_gen, lock_expiry)
                    if ds_use_planets and planets and simulate_live_shot is not None:
                        other_pids = [pid for pid in players if pid != own_id]
                        other_pts = [players[pid] for pid in other_pids]
                        if other_pts:
                            hit_idx, hit_miss, hit_ff = simulate_live_shot(
                                ds_ctx.origin.x, ds_ctx.origin.y,
                                ds_angle, ds_speed, planets, other_pts,
                            )
                            if hit_idx >= 0 and hit_miss <= PLAYER_RADIUS + 0.25:
                                actual_vpid = other_pids[hit_idx]
                                if actual_vpid != ds_target_pid:
                                    in_flight_targets[actual_vpid] = (
                                        move_generations.get(actual_vpid, 0),
                                        now_d + min(25.0, max(4.0, hit_ff / 5.0 + 2.5)),
                                    )
                    target_point = players[ds_target_pid] if ds_target_pid is not None else ds_plan.target
                    shot_history.append(ShotRecord(
                        ds_angle, ds_speed, ds_ctx.origin, active_attempt,
                        ds_target_pid, ds_gen, target_point, history_expiry,
                    ))
                    launch_times[(ds_angle, ds_speed, ds_ctx.origin)] = now_d
                    feedback.record_shot(ds_ctx.origin, ds_angle, ds_speed)
                    send(ds_payload)
                    if _replay_capture:
                        print(
                            "NW_LAUNCH " + json.dumps({
                                "timestamp": time.monotonic(),
                                "origin": [ds_ctx.origin.x, ds_ctx.origin.y],
                                "target": [ds_plan.target.x, ds_plan.target.y],
                                "speed": ds_speed,
                                "angle": ds_angle,
                                "gravity_planets": [
                                    [x, y, math.sqrt(radius_sq), mass]
                                    for x, y, radius_sq, mass in gravity.planet_tuple()
                                ],
                                "obstacles": [list(obstacle) for obstacle in ds_obstacles],
                                "trace_count": traces_seen,
                                "choice_reason": ds_choice_reason,
                                "selected_wire_miss": ds_wire_miss,
                            }, separators=(",", ":")),
                            flush=True,
                        )
                    last_sent_speed = ds_speed
                    last_shot_sent_at = time.monotonic()
                    launch_number += 1
                    started = True
                    awaiting_launch_ack = True
                    if hidden_pipeline:
                        pending_launch_acks.append((ds_angle, ds_speed))
                    shot_started_at = time.monotonic()
                    active_shot = (ds_plan.angle, ds_plan.speed)
                    pending_context = None
                    waiting_for_energy = False
                    print(
                        f"aiming with {ds_aiming_mode} at speed={ds_plan.speed:.1f}, angle={ds_plan.angle:.2f}° "
                        f"(energy={ds_energy:.1f}, target={ds_plan.target.x:.1f},{ds_plan.target.y:.1f}, "
                        f"slingshots={ds_plan.slingshots}, planning_ms={ds_planning_ms:.2f}, "
                        f"total_aim_ms={ds_total_aim_ms:.2f})",
                        flush=True,
                    )
                else:
                    pending_context = None
                    energy_request_pending = False
                    waiting_for_energy = True
                    energy_retry_at = time.monotonic()

            if (energy_request_pending or waiting_for_energy) and deferred_send is None and not intermission_suspected:
                timeout = max(0.0, energy_retry_at - time.monotonic())
                readable, _, _ = select.select([connection], [], [], timeout)
                if not readable:
                    if effective_byte_rate > 0.0 and remaining_byte_budget() < len(b"u\n") + POLL_RESERVE:
                        energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                        waiting_for_energy = True
                        continue
                    send(b"u\n")
                    energy_request_pending = True
                    waiting_for_energy = False
                    energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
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
                    player_alive_since.pop(player_id, None)
                    player_energy_est.pop(player_id, None)
                    if handout_enabled:
                        external_arcs = {key: arc for key, arc in external_arcs.items() if arc.shooter_pid != player_id}
                        pending_external_arcs = {key: value for key, value in pending_external_arcs.items() if key[0] != player_id}
                    if visualizer is not None:
                        visualizer.update_players(players, own_id)
                case 3:
                    x, y = FLOATS.unpack(read_exact(connection, FLOATS.size))
                    position = Point(x, y)
                    previous = players.get(player_id)
                    moved_or_respawned = (previous is not None and math.hypot(previous.x-x, previous.y-y) > 1.0) or (previous is None and len(players) >= 1)
                    if previous is None:
                        player_alive_since[player_id] = time.monotonic()
                        player_energy_est[player_id] = 20.0
                    if previous is not None and math.hypot(previous.x - x, previous.y - y) > 1.0:
                        player_alive_since[player_id] = time.monotonic()
                        player_energy_est[player_id] = 20.0
                        if handout_enabled:
                            external_arcs = {key: arc for key, arc in external_arcs.items() if arc.shooter_pid != player_id}
                            pending_external_arcs = {key: value for key, value in pending_external_arcs.items() if key[0] != player_id}
                            if player_id == own_id:
                                pending_drop_probe = None
                        position_changes[player_id] = position
                        move_generations[player_id] = move_generations.get(player_id, 0) + 1
                        new_generation = move_generations[player_id]
                        feedback.discard_position(previous)
                        for record in shot_history:
                            if record.target_pid == player_id and record.target_generation < new_generation:
                                if math.hypot(
                                    position.x - record.target_point.x,
                                    position.y - record.target_point.y,
                                ) > PLAYER_RADIUS:
                                    record.target_moved = True
                                else:
                                    context, plan, target_pid, _ = record.attempt
                                    record.target_generation = new_generation
                                    record.attempt = (context, plan, target_pid, new_generation)
                        lock = in_flight_targets.get(player_id)
                        if lock is not None and lock[0] < new_generation:
                            in_flight_targets.pop(player_id, None)
                        if pending_context is not None and player_id != own_id:
                            pending_context = None
                        for shooter_pid, shots in tuple(external_shots.items()):
                            external_shots[shooter_pid] = deque(
                                (angle, speed, None if victim_pid == player_id else victim_pid, expires_at)
                                for angle, speed, victim_pid, expires_at in shots
                            )
                        if player_id == own_id:
                            last_known_energy = 20.0
                            # Respawning does not terminate already-launched missiles or reset currentShot.
                            started = False
                            active_shot = None
                            active_attempt = None
                            pending_context = None
                            energy_request_pending = False
                            waiting_for_energy = False
                            energy_retry_at = 0.0
                            awaiting_launch_ack = False
                            intermission_suspected = False
                            deferred_send = None
                            live_own_shots = 0
                            dbg(f"own bot respawned at ({x:.1f}, {y:.1f}); cleared active shot state")
                        if handout_enabled:
                            external_arcs.clear()
                            pending_external_arcs.clear()
                            probed_origins.clear()
                            pending_drop_probe = None
                        if visualizer is not None:
                            visualizer.record_death(player_id, previous, position)
                    if (
                        protocol_version < 10
                        and len(position_changes) >= max(2, len(players) // 2 + 1)
                        and not position_reset_done
                        and not informed
                    ):
                        gravity.clear()
                        last_sent_speed = None
                        feedback.clear()
                        feedback.clear_recent_shots()
                        reported_regions.clear()
                        spawn_points.clear()
                        move_generations.clear()
                        if visualizer is not None:
                            visualizer.clear()
                        spawn_points.update(position_changes.values())
                        started = False; awaiting_launch_ack = False; in_flight_targets.clear(); shot_history.clear(); awaiting_respawn.clear()
                        pending_launch_acks.clear(); launch_times.clear()
                        external_shots.clear()
                        external_arcs.clear()
                        pending_external_arcs.clear()
                        probed_origins.clear()
                        pending_drop_probe = None
                        active_shot = None
                        active_attempt = None
                        shot_number = 0
                        launch_number = 0
                        live_own_shots = 0
                        round_epoch += 1
                        intermission_suspected = False
                        deferred_send = None
                        sim_launches.clear()
                        last_shotfin_at = time.monotonic()
                        now_rst = last_shotfin_at
                        player_alive_since = {pid: now_rst for pid in players}
                        player_energy_est = {pid: 20.0 for pid in players}
                        pending_context = None
                        energy_request_pending = False
                        waiting_for_energy = False
                        energy_retry_at = 0.0
                        traces_seen = 0
                        launches_seen = 0
                        position_reset_done = True
                        own_ring_slots = [None] * 16
                        own_ring_cursor = 0
                        recent_external_launches.clear()
                        last_known_energy = 20.0
                        print("multiple players repositioned; reset learned planet map for the new round", flush=True)
                        dbg(f"layout reset trigger: {sorted((pid, (point.x, point.y)) for pid, point in position_changes.items())}")
                        position_changes.clear()
                    players[player_id] = position
                    if (moved_or_respawned and player_id != own_id and informed and options.mode != "search"
                        and planets and simulate_live_shot is not None):
                        now_respawn = time.monotonic()
                        recent_external_launches = deque((item for item in recent_external_launches if item[4] > now_respawn), maxlen=128)
                        possible_shots = [(record.attempt[0].origin, record.attempt[1].angle, record.attempt[1].speed)
                                          for record in shot_history]
                        possible_shots.extend((origin, angle, speed) for _, origin, angle, speed, expiry in recent_external_launches if expiry > now_respawn)
                        for shot_origin, shot_angle, shot_speed in possible_shots:
                            _idx, hit_miss, hit_ff = simulate_live_shot(shot_origin.x, shot_origin.y, shot_angle, shot_speed, planets, (position,))
                            if _idx == 0 and hit_miss <= PLAYER_RADIUS + 0.25:
                                in_flight_targets[player_id] = (move_generations.get(player_id, 0), now_respawn + min(15.0, max(2.5, hit_ff / 8.0 + 1.5)))
                                break
                    awaiting_respawn.pop(player_id, None)
                    spawn_points.add(position)
                    if visualizer is not None:
                        visualizer.update_players(players, own_id)
                case 5:
                    if protocol_version >= 10:
                        angle, speed, server_shot_id, shot_round_id = SHOT_BEGIN_V10.unpack(
                            read_exact(connection, SHOT_BEGIN_V10.size)
                        )
                    else:
                        angle, speed = struct.unpack("<dd", read_exact(connection, 16))
                        server_shot_id = None
                        shot_round_id = None
                    now_b = time.monotonic()
                    if speed > 0.0:
                        sim_key = (player_id, round(angle, 2), round(speed, 4))
                        q_sim = sim_launches.setdefault(sim_key, deque(maxlen=4))
                        q_sim.append(now_b)
                        if len(sim_launches) > 128:
                            sim_launches.pop(next(iter(sim_launches)))
                    if player_id == own_id:
                        if server_shot_id is not None and server_shot_id > 0:
                            matched_record = next((
                                record for record in shot_history
                                if record.server_shot_id is None
                                and record.angle == angle
                                and record.speed == speed
                            ), None)
                            if matched_record is not None:
                                matched_record.server_shot_id = server_shot_id
                                matched_record.server_round_id = shot_round_id
                                if _replay_capture:
                                    print(
                                        "NW_LAUNCH_ACK " + json.dumps({
                                            "shot_id": server_shot_id,
                                            "round_id": shot_round_id,
                                            "target": [matched_record.attempt[1].target.x, matched_record.attempt[1].target.y],
                                        }, separators=(",", ":")),
                                        flush=True,
                                    )
                        own_ring_cursor = (own_ring_cursor + 1) % 16
                        sim_hz_est = (
                            max(12.0, sorted(sim_hz_samples)[len(sim_hz_samples) // 2])
                            if len(sim_hz_samples) >= 2
                            else 20.0
                        )
                        own_ring_slots[own_ring_cursor] = (
                            (angle, speed, now_b + 2000.0 / sim_hz_est + 5.0) if speed >= 5.0 else None
                        )
                    elif speed > 0.0 and player_id in players and server_shot_id != 0:
                        recent_external_launches.append((player_id, players[player_id], angle, speed, now_b + 8.0))
                        while len(recent_external_launches) > 128:
                            recent_external_launches.popleft()
                    if effective_byte_rate > 0.0 and speed >= 5.0:
                        cadence_key = (player_id, round(angle, 2), round(speed, 4))
                        cadence_launches.setdefault(cadence_key, deque()).append(now_b)
                    launches_seen += 1
                    dbg(f"player {player_id} shot begin: speed={speed:.1f}, angle={angle:.2f}°")
                    if player_id != own_id and speed >= 5.0 and player_id in player_energy_est:
                        player_energy_est[player_id] = max(0.0, player_energy_est[player_id] - speed)
                    if handout_enabled and player_id != own_id and player_id in players and server_shot_id != 0:
                        pending_external_arcs[(player_id, angle, speed)] = (players[player_id], now_b + 25.0)
                    if player_id == own_id and speed >= 5.0:
                        live_own_shots += 1
                        print(f"shot accepted: speed={speed:.1f}, angle={angle:.2f}°", flush=True)
                        if hidden_pipeline:
                            ack_index = next((index for index, pending in enumerate(pending_launch_acks) if pending == (angle, speed)), None)
                            if ack_index is not None:
                                del pending_launch_acks[ack_index]
                        elif awaiting_launch_ack:
                            started = False
                            awaiting_launch_ack = False
                    elif (
                        server_shot_id != 0
                        and
                        player_id != own_id and speed > 0.0 and informed and options.mode != "search"
                        and player_id in players and planets and simulate_live_shot is not None
                    ):
                        pids = list(players) if speed < 5.0 else [pid for pid in players if pid != player_id]
                        pts = [players[pid] for pid in pids]
                        target_index, miss_dist, flight_frames = simulate_live_shot(
                            players[player_id].x, players[player_id].y, angle, speed, planets, pts
                        )
                        victim_pid = None
                        if target_index >= 0 and miss_dist <= PLAYER_RADIUS + 0.35:
                            candidate_pid = pids[target_index]
                            if candidate_pid != own_id:
                                victim_pid = candidate_pid
                        if victim_pid is not None or speed >= 5.0:
                            external_shots.setdefault(player_id, deque()).append(
                                (angle, speed, victim_pid, now_b + min(15.0, max(2.5, flight_frames / 8.0 + 1.5)))
                            )
                case 6:
                    if protocol_version >= 10:
                        angle, speed, count, server_shot_id, shot_round_id = SHOT_FIN_V10.unpack(
                            read_exact(connection, SHOT_FIN_V10.size)
                        )
                    else:
                        angle, speed, count = DOUBLE_HEADER.unpack(read_exact(connection, DOUBLE_HEADER.size))
                        server_shot_id = None
                        shot_round_id = None
                    raw_path = read_exact(connection, count * FLOATS.size)
                    path = tuple(Point(x, y) for x, y in FLOATS.iter_unpack(raw_path))
                    is_debris = server_shot_id == 0
                    stale_round = (
                        shot_round_id is not None
                        and server_round_id > 0
                        and shot_round_id != server_round_id
                    )
                    now_f = time.monotonic()
                    if player_id == own_id:
                        for slot_index in ((own_ring_cursor + 1 + offset) % 16 for offset in range(16)):
                            slot = own_ring_slots[slot_index]
                            if slot is not None and abs(slot[0]-angle) <= 1e-2 and abs(slot[1]-speed) <= 1e-4:
                                own_ring_slots[slot_index] = None
                                break
                    last_shotfin_at = now_f
                    intermission_suspected = False
                    if player_id == own_id and speed >= 5.0 and live_own_shots > 0:
                        live_own_shots -= 1
                    if not is_debris and not stale_round and speed > 0.0 and len(path) >= 10:
                        sim_key = (player_id, round(angle, 2), round(speed, 4))
                        q_sim = sim_launches.get(sim_key)
                        if q_sim:
                            elapsed_sim = now_f - q_sim.popleft()
                            if not q_sim:
                                sim_launches.pop(sim_key, None)
                            if 0.05 <= elapsed_sim <= 40.0:
                                sim_hz_samples.append((len(path) - 1) / elapsed_sim)
                    if handout_enabled and not is_debris and not stale_round:
                        arc_now = time.monotonic()
                        external_arcs = {key: arc for key, arc in external_arcs.items() if arc.expires_at > arc_now}
                        pending_external_arcs = {key: value for key, value in pending_external_arcs.items() if value[1] > arc_now}
                        if player_id != own_id:
                            arc_key = (player_id, angle, speed)
                            pending_arc = pending_external_arcs.pop(arc_key, None)
                            if pending_arc is not None and path:
                                external_arcs[arc_key] = ExternalArc(player_id, pending_arc[0], angle, speed, path, pending_arc[1])
                        elif speed == 0.0 and pending_drop_probe is not None:
                            probe_origin, _probe_started = pending_drop_probe
                            acceleration = drop_acceleration(probe_origin, path)
                            if acceleration is not None:
                                gravity.observe_drop_acceleration(probe_origin, acceleration)
                            pending_drop_probe = None
                            continue
                    if _replay_capture and player_id == own_id:
                        print(
                            "NW_PATH " + json.dumps({
                            "timestamp": time.monotonic(),
                                "shot_id": server_shot_id,
                                "round_id": shot_round_id,
                                "angle": angle,
                                "speed": speed,
                                "trace_count": count,
                                "path": [[point.x, point.y] for point in path],
                            }, separators=(",", ":")),
                            flush=True,
                        )
                    if effective_byte_rate > 0.0 and speed >= 5.0 and len(path) >= 35:
                        cadence_key = (player_id, round(angle, 2), round(speed, 4))
                        launches = cadence_launches.get(cadence_key)
                        if launches:
                            elapsed = time.monotonic() - launches.popleft()
                            if not launches:
                                cadence_launches.pop(cadence_key, None)
                            if 0.4 <= elapsed <= 40.0:
                                cadence_samples.append((len(path) - 1) / elapsed)
                                if len(cadence_samples) >= 2:
                                    ordered_hz = sorted(cadence_samples)
                                    measured_hz = ordered_hz[(len(ordered_hz) - 1) // 2]
                                    adjusted_rate = min(base_byte_rate, max(4.0, measured_hz / 3.0 * 0.72))
                                    if adjusted_rate < effective_byte_rate:
                                        with send_lock:
                                            _refill_budget_locked(time.monotonic())
                                            effective_byte_rate = adjusted_rate
                    if path:
                        endpoint = path[-1]
                        for hit_pid, hit_position in players.items():
                            if (hit_pid != player_id or hit_pid == own_id) and math.hypot(endpoint.x - hit_position.x, endpoint.y - hit_position.y) <= PLAYER_RADIUS:
                                awaiting_respawn[hit_pid] = time.monotonic() + 0.5
                    hidden_layout = not informed or options.mode == "search"
                    if not is_debris and not stale_round and not (informed and options.mode != "search"):
                        # Keep trajectory learning even when target movement gates target-specific correction below.
                        learned = gravity.observe_path(path, tuple(players.values()), angle, speed)
                    else:
                        learned = 0
                    traces_seen += 1
                    if visualizer is not None and traces_seen % 5 == 0:
                        visualizer.update_field(gravity, tuple(players.values()))
                    dbg(
                        f"observed player {player_id} shot: speed={speed:.1f}, angle={angle:.2f}°, "
                        f"{count} points, +{learned} samples, "
                        f"{gravity.coverage} cells, {gravity.dropped} cumulative rejected, "
                        f"{gravity.paths_seen} paths seen"
                    )
                    if hidden_layout and learned and gravity.paths_seen % 5 == 0:
                        for region in gravity.planet_regions(tuple(players.values()), tuple(spawn_points)):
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
                    matched_attempt = None
                    matched_record: ShotRecord | None = None
                    if player_id == own_id and shot_history and path and not is_debris and not stale_round:
                        history_index = (
                            next((
                                index for index, record in enumerate(shot_history)
                                if record.server_shot_id == server_shot_id
                                and record.server_round_id == shot_round_id
                            ), None)
                            if server_shot_id is not None
                            else _matching_shot_index(shot_history, angle, speed, path[0])
                        )
                        if history_index is not None:
                            matched_record = shot_history[history_index]
                            matched_attempt = matched_record.attempt
                            del shot_history[history_index]
                            launch_times.pop((matched_record.angle, matched_record.speed, matched_record.origin), None)
                            target_pid = matched_record.target_pid
                            target_generation = matched_record.target_generation
                    elif not is_debris and player_id != own_id and speed > 0.0 and player_id in external_shots and external_shots[player_id]:
                        shots = external_shots[player_id]
                        match_index = next(
                            (idx for idx, (shot_angle, shot_speed, _, _) in enumerate(shots)
                             if math.isclose(speed, shot_speed, abs_tol=1e-4)
                             and math.isclose(angle, shot_angle, abs_tol=1e-2)),
                            None,
                        )
                        if match_index is not None:
                            del shots[match_index]
                        elif any(expires_at <= time.monotonic() for _, _, _, expires_at in shots):
                            shots.popleft()
                        if not shots:
                            external_shots.pop(player_id, None)
                    if player_id == own_id and matched_attempt is not None:
                        is_hit = False
                        is_crashed = False
                        observed_dist = None
                        if own_id is not None:
                            context, plan, target_pid, target_generation = matched_attempt
                            current_target = players.get(target_pid) if target_pid is not None else None
                            current_origin = players.get(own_id)
                            target_moved = matched_record.target_moved if matched_record is not None else False
                            generation_changed = target_pid is not None and move_generations.get(target_pid, 0) != target_generation
                            observed = None
                            if len(path) >= 12 and current_origin is not None and math.hypot(current_origin.x-context.origin.x, current_origin.y-context.origin.y) <= PLAYER_RADIUS:
                                opp_enemies = tuple(p for pid, p in players.items() if pid != own_id and (pid != target_pid or target_moved or generation_changed))
                                feedback.observe_opportunistic(current_origin, plan.speed, plan.angle, opp_enemies, path,
                                    context.min_slingshots, planets if (informed and options.mode != "search") else gravity.planet_tuple())
                            if (
                                current_target is not None
                                and current_origin is not None
                                and math.hypot(current_target.x - plan.target.x, current_target.y - plan.target.y) <= PLAYER_RADIUS
                                and math.hypot(current_origin.x - context.origin.x, current_origin.y - context.origin.y) <= PLAYER_RADIUS
                                and not target_moved
                                and not generation_changed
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
                            else:
                                if (
                                    current_origin is not None
                                    and math.hypot(current_origin.x - context.origin.x, current_origin.y - context.origin.y) <= PLAYER_RADIUS
                                    and 3 <= len(path) < 1999
                                ):
                                    end = path[-1]
                                    arena_max_x = math.sqrt(2e6 * 16 / 9)
                                    arena_max_y = math.sqrt(2e6 * 9 / 16)
                                    if 0.0 <= end.x <= arena_max_x and 0.0 <= end.y <= arena_max_y and all(
                                        math.hypot(end.x - p.x, end.y - p.y) > 12.0 for p in players.values()
                                    ):
                                        bucket = feedback.crashed_angles.setdefault(context.origin, [])
                                        bucket.append((plan.speed, plan.angle))
                                        del bucket[:-48]
                                if _debug_log is not None:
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

                            path_hit_target = (
                                not target_moved
                                and not generation_changed
                                and current_target is not None
                                and math.hypot(
                                    current_target.x - plan.target.x,
                                    current_target.y - plan.target.y,
                                ) <= PLAYER_RADIUS
                                and bool(path)
                                and min(
                                    math.hypot(pt.x - plan.target.x, pt.y - plan.target.y)
                                    for pt in path
                                ) <= PLAYER_RADIUS
                            )
                            newer_same_target = target_pid is not None and any(
                                record.target_pid == target_pid
                                and record.target_generation == move_generations.get(target_pid, 0)
                                for record in shot_history
                            )
                            if target_moved or generation_changed:
                                dbg("own-shot outcome: target moved before impact (hit by another player or respawned)")
                            elif (observed is not None and observed.distance <= PLAYER_RADIUS) or path_hit_target:
                                is_hit = True
                                dbg("own-shot outcome: hit")
                                if (
                                    target_pid is not None
                                    and not newer_same_target
                                    and in_flight_targets.get(target_pid, (-1, 0.0))[0] == target_generation
                                ):
                                    in_flight_targets.pop(target_pid, None)
                            else:
                                dbg("own-shot outcome: missed")
                                if target_pid is not None and not newer_same_target and in_flight_targets.get(target_pid, (-1, 0.0))[0] == target_generation:
                                    in_flight_targets.pop(target_pid, None)

                            if len(path) >= 3 and len(path) < 1999:
                                end = path[-1]
                                arena_max_x = math.sqrt(2e6 * 16 / 9)
                                arena_max_y = math.sqrt(2e6 * 9 / 16)
                                if 0.0 <= end.x <= arena_max_x and 0.0 <= end.y <= arena_max_y:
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
                        if not hidden_pipeline and not awaiting_launch_ack:
                            started = False
                        active_shot = None
                        if active_attempt == matched_attempt:
                            active_attempt = None
                        shot_number += 1
                    elif player_id != own_id and visualizer is not None:
                        visualizer.record_opponent_shot(player_id, speed, angle, path)
                case 7:
                    read_exact(connection, 4)
                case 8:
                    energy = struct.unpack("<d", read_exact(connection, 8))[0]
                    if player_id == own_id:
                        last_known_energy = energy
                    if player_id == own_id and energy_request_pending and deferred_send is None and not intermission_suspected:
                        energy_request_pending = False
                        now_m = time.monotonic()
                        in_flight_targets = {pid: lock for pid, lock in in_flight_targets.items() if lock[1] > now_m and pid in players}
                        awaiting_respawn = {pid: expiry for pid, expiry in awaiting_respawn.items() if expiry > now_m}
                        doomed_by_external = {victim for queue in external_shots.values() for _, _, victim, expiry in queue if victim is not None and expiry > now_m}
                        live_informed = informed and options.mode != "search"
                        current_enemies = tuple(
                            (pid, point) for pid, point in players.items()
                            if pid != own_id
                            and not (pid in in_flight_targets and in_flight_targets[pid][0] == move_generations.get(pid, 0))
                            and pid not in awaiting_respawn
                            and not (live_informed and pid in doomed_by_external)
                        )
                        current_enemy_pids = {pid for pid, _ in current_enemies}
                        blocked_enemy_pts = tuple(
                            point for pid, point in players.items()
                            if pid != own_id and pid not in current_enemy_pids
                        )
                        if own_id not in players or not current_enemies:
                            waiting_for_energy = False
                            pending_context = None
                        else:
                            enemy_weights = tuple(
                                min(5.0, max(0.0, now_m - player_alive_since.get(pid, now_m)) * 0.25)
                                + min(2.0, player_energy_est.get(pid, 20.0) * 0.02)
                                for pid, _ in current_enemies
                            )
                            pending_context = AimContext(
                                players[own_id],
                                tuple(point for _, point in current_enemies),
                                launch_number,
                                options.min_slingshots,
                                enemy_weights=enemy_weights,
                                blocked_enemies=blocked_enemy_pts,
                            )
                        if pending_context is not None:
                            planning_started = time.monotonic()
                            use_planets = informed and options.mode != "search" and not options.hidden_planner
                            handout_planning = handout_active(selected_handout_mode, use_planets)
                            engaged = False
                            obstacles: tuple[tuple[float, float, float], ...] = ()
                            plan: ShotPlan | None = None
                            reverse_data: ReverseInput | None = None
                            if handout_planning and handout_first:
                                obstacles = gravity.obstacles(tuple(players.values()), tuple(spawn_points))
                                reverse_data = ReverseInput(
                                    pending_context,
                                    tuple(external_arcs.values()),
                                    tuple(players.items()),
                                    own_id,
                                    energy,
                                    planets if informed and options.mode != "search" else gravity.planet_tuple(),
                                )
                                plan = empirical_plan(feedback, pending_context, energy, obstacles, gravity)
                                if plan is None:
                                    candidates = reverse_trace_candidates(reverse_data)
                                    plan = candidates[0] if candidates else None
                            if (
                                plan is None
                                and handout_planning
                                and handout_first
                                and gravity.paths_seen < 12
                                and pending_context.origin not in probed_origins
                            ):
                                send(b"v 0\n0\n")
                                last_sent_speed = 0.0
                                probed_origins.add(pending_context.origin)
                                pending_drop_probe = (pending_context.origin, time.monotonic())
                                last_shot_sent_at = time.monotonic()
                                awaiting_launch_ack = False
                                started = False
                                active_shot = None
                                active_attempt = None
                                pending_context = None
                                waiting_for_energy = False
                                continue
                            choice_reason: str | None = None
                            selected_wire_miss: float | None = None
                            alternate_plans: list[ShotPlan] | None = None
                            if handout_first and plan is not None:
                                aiming_mode = "handout"
                            elif use_planets:
                                plan = choose_informed_shot(pending_context, planets, energy)
                                aiming_mode = "informed"
                            else:
                                obstacles = gravity.obstacles(tuple(players.values()), tuple(spawn_points))
                                # Finish what we started: a real near-miss on a still-present enemy beats any
                                # model prediction, so refine that (target, speed) instead of re-planning.
                                plan, wait_for_engaged_speed = feedback.engagement_plan(
                                    pending_context, energy, ENERGY_RESERVE, gravity, obstacles
                                )
                                t_in_f = (plan is not None and any(math.hypot(pt.x - plan.target.x, pt.y - plan.target.y) <= PLAYER_RADIUS for pid, pt in players.items() if pid in in_flight_targets and in_flight_targets[pid][0] == move_generations.get(pid, 0))); plan = None if t_in_f else plan; engaged = plan is not None
                                engaged_key = None if t_in_f else (feedback.engaged_key(pending_context) if wait_for_engaged_speed else None)
                                hold_for_engaged = (
                                    wait_for_engaged_speed
                                    and engaged_key is not None
                                    and engaged_key.speed + ENERGY_RESERVE - energy <= (
                                        22.0 if (feedback.best_outcome.get(engaged_key) is not None
                                        and not feedback.best_outcome[engaged_key].shortfall
                                        and feedback.best_outcome[engaged_key].distance <= 12.0) else 11.0
                                    )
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
                                        if b.distance > (55.0 if pending_context.min_slingshots > 0 else 28.0) and k.origin == pending_context.origin
                                    }
                                    alternate_plans = [] if os.environ.get("NW_HIDDEN_ACCURACY", "1") != "0" else None
                                    plan = choose_hidden_shot(
                                        pending_context,
                                        gravity,
                                        energy,
                                        obstacles,
                                        engaged_target=last_target_pt,
                                        exhausted_targets=exhausted,
                                        crashed_angles=feedback.crashed_for_origin(pending_context.origin),
                                        recent_trajectories=feedback.recent_trajectories(),
                                        alternate_plans=alternate_plans,
                                    )
                                    aiming_mode = "learned-field" if plan is not None and plan.learned_field else "exploration"
                            if handout_planning and not handout_first and plan is None:
                                obstacles = gravity.obstacles(tuple(players.values()), tuple(spawn_points))
                                reverse_data = ReverseInput(
                                    pending_context,
                                    tuple(external_arcs.values()),
                                    tuple(players.items()),
                                    own_id,
                                    energy,
                                    planets if informed and options.mode != "search" else gravity.planet_tuple(),
                                )
                                fallback = empirical_plan(feedback, pending_context, energy, obstacles, gravity)
                                if fallback is None:
                                    candidates = reverse_trace_candidates(reverse_data)
                                    fallback = candidates[0] if candidates else None
                                plan = fallback
                                if plan is not None:
                                    aiming_mode = "handout"
                            planning_ms = (time.monotonic() - planning_started) * 1000.0
                            if (
                                plan is None
                                and handout_planning
                                and gravity.paths_seen < 12
                                and not handout_first
                                and pending_context.origin not in probed_origins
                            ):
                                probe_payload = b"v 0\n0\n"
                                if select.select((connection,), (), (), 0.0)[0]:
                                    pending_context = None
                                    waiting_for_energy = True
                                    energy_retry_at = time.monotonic()
                                    continue
                                send(probe_payload)
                                last_sent_speed = 0.0
                                probed_origins.add(pending_context.origin)
                                pending_drop_probe = (pending_context.origin, time.monotonic())
                                last_shot_sent_at = time.monotonic()
                                awaiting_launch_ack = False
                                started = False
                                active_shot = None
                                active_attempt = None
                                pending_context = None
                                waiting_for_energy = False
                                continue
                            if plan is None:
                                waiting_for_energy = True
                                energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                            else:
                                if use_planets:
                                    tpid = next((pid for pid, pt in players.items() if pid != own_id and math.hypot(pt.x - plan.target.x, pt.y - plan.target.y) <= PLAYER_RADIUS), None)
                                    target_pid = tpid
                                else:
                                    if not engaged:
                                        original_plan = plan
                                        if plan.exact_planets is None:
                                            corrected = feedback.correct(pending_context, plan, obstacles, gravity)
                                            if corrected.angle != plan.angle:
                                                print(f"feedback correction: {plan.angle:.2f}° -> {corrected.angle:.2f}°", flush=True)
                                            plan = corrected
                                    else:
                                        original_plan = plan
                                    wire_context = WireValidationContext(
                                        pending_context.origin,
                                        tuple((enemy.x, enemy.y) for enemy in pending_context.enemies),
                                        gravity,
                                        obstacles,
                                        pending_context.min_slingshots,
                                        observations=feedback.matching_observations(
                                            ShotKey.for_plan(pending_context, original_plan),
                                        ),
                                    )
                                    choice = validate_hidden_wire_plan(
                                        original_plan,
                                        plan,
                                        wire_context,
                                        alternate_plans=tuple(alternate_plans or ()),
                                    )
                                    if choice.reason is WireChoiceReason.BOTH_UNMEASURABLE:
                                        retry = retry_hidden_route(original_plan, wire_context)
                                        if retry is not None:
                                            choice = retry
                                    plan = choice.plan
                                    used_exploration_fallback = False
                                    if (
                                        plan.learned_field
                                        and not choice.verified_hit
                                        and pending_context.min_slingshots > 0
                                    ):
                                        exploration_speeds = affordable_speed_tiers(
                                            energy,
                                            min_slingshots=pending_context.min_slingshots,
                                        )
                                        if exploration_speeds:
                                            plan = _exploration_shot(
                                                pending_context,
                                                exploration_speeds,
                                                obstacles,
                                                gravity=gravity,
                                                crashed_angles=feedback.crashed_for_origin(pending_context.origin),
                                                recent_trajectories=feedback.recent_trajectories(),
                                            )
                                            aiming_mode = "exploration"
                                            used_exploration_fallback = True
                                    if pending_context.min_slingshots > 0 and not constrained_hidden_shot_safe(plan, wire_context):
                                        dbg("deferred constrained hidden shot with a predicted premature hit")
                                        pending_context = None
                                        energy_request_pending = False
                                        waiting_for_energy = True
                                        energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                                        continue
                                    if plan.learned_field and not choice.verified_hit:
                                        dbg(
                                            f"deferred unverified hidden plan: {choice.reason.value}; "
                                            f"target=({plan.target.x:.1f},{plan.target.y:.1f})"
                                        )
                                        pending_context = None
                                        energy_request_pending = False
                                        waiting_for_energy = True
                                        energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                                        continue
                                    choice_reason = (
                                        "constrained_exploration_after_unverified"
                                        if used_exploration_fallback
                                        else choice.reason.value
                                    )
                                    selected_wire_miss = next(
                                        (evaluation.miss for evaluation in choice.evaluations
                                         if math.isclose(evaluation.angle, plan.angle, abs_tol=1e-9)),
                                        None,
                                    )
                                    if choice.reason is not WireChoiceReason.CORRECTED_ELIGIBLE:
                                        dbg(f"hidden wire validation: {choice.reason}")
                                    if alternate_plans is not None:
                                        dbg(
                                            f"hidden accuracy shortlist: collected={len(alternate_plans)} "
                                            f"validated={min(len(alternate_plans), 4)} result={choice.reason.value}"
                                        )
                                    target_pid: int | None = next(
                                        (
                                            pid
                                            for pid, point in players.items()
                                            if pid != own_id
                                            and math.hypot(point.x - plan.target.x, point.y - plan.target.y) <= PLAYER_RADIUS
                                        ),
                                        None,
                                    )
                                    lock_expiry = time.monotonic() + min(
                                        25.0, max(6.0, (plan.flight_frames or 80.0) / 5.0 + 3.0)
                                    )
                                    history_expiry = time.monotonic() + min(
                                        120.0, max(30.0, (plan.flight_frames or 80.0) / 2.5 + 15.0)
                                    )
                                speed_text, wire_speed = format_speed_value(
                                    max(5.0, plan.speed) if plan.speed > 0.0 else plan.speed
                                )
                                angle_text = f"{plan.angle % 360.0:.4f}"
                                wire_angle = float(angle_text)
                                if wire_angle >= 360.0:
                                    wire_angle = 0.0
                                    angle_text = "0.0000"
                                plan = ShotPlan(
                                    wire_angle,
                                    wire_speed,
                                    plan.learned_field,
                                    plan.target,
                                    plan.slingshots,
                                    plan.flight_frames,
                                    plan.exact_planets,
                                    plan.exact_collision_radii,
                                )
                                if hidden_pipeline and target_pid is not None and (
                                    target_pid in in_flight_targets
                                    and in_flight_targets[target_pid][0] == move_generations.get(target_pid, 0)
                                ):
                                    dbg(f"deferring launch at locked target {target_pid}")
                                    pending_context = None
                                    waiting_for_energy = True
                                    energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                                    continue
                                if hidden_pipeline and any(
                                    record.angle == wire_angle
                                    and record.speed == wire_speed
                                    and record.origin == pending_context.origin
                                    and record.target_pid != target_pid
                                    for record in shot_history
                                ):
                                    dbg("deferring duplicate outstanding shot tuple aimed at a different target")
                                    pending_context = None
                                    waiting_for_energy = True
                                    energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                                    continue
                                total_aim_ms = (time.monotonic() - planning_started) * 1000.0
                                payload_text = (f"v {speed_text}\n" if last_sent_speed is None or abs(wire_speed - last_sent_speed) > 1e-6 else "") + f"{angle_text}\n"
                                payload = payload_text.encode()
                                remaining_interval = min_shot_interval - (time.monotonic() - last_shot_sent_at)
                                needed_wait = max(remaining_interval, wait_time_for_bytes(len(payload)))
                                if needed_wait > 0.0:
                                    readable, _, _ = select.select((connection,), (), (), needed_wait)
                                    if readable:
                                        pending_context = None
                                        energy_request_pending = False
                                        waiting_for_energy = True
                                        energy_retry_at = time.monotonic()
                                        continue
                                generation = move_generations.get(target_pid, 0)
                                if select.select((connection,), (), (), 0.0)[0]:
                                    deferred_send = {
                                        "epoch": round_epoch,
                                        "origin": pending_context.origin,
                                        "target_pid": target_pid,
                                        "generation": generation,
                                        "use_planets": use_planets,
                                        "context": pending_context,
                                        "plan": plan,
                                        "wire_angle": wire_angle,
                                        "wire_speed": wire_speed,
                                        "payload": payload,
                                        "aiming_mode": aiming_mode,
                                        "planning_ms": planning_ms,
                                        "total_aim_ms": total_aim_ms,
                                        "energy": energy,
                                        "obstacles": obstacles,
                                        "choice_reason": choice_reason,
                                        "selected_wire_miss": selected_wire_miss,
                                    }
                                    pending_context = None
                                    energy_request_pending = False
                                    waiting_for_energy = False
                                    continue
                                active_attempt = (pending_context, plan, target_pid, generation)
                                now_send = time.monotonic()
                                lock_expiry = now_send + min(25.0, max(6.0, (plan.flight_frames or 80.0) / 5.0 + 3.0))
                                history_expiry = now_send + min(120.0, max(30.0, (plan.flight_frames or 80.0) / 2.5 + 15.0))
                                if target_pid is not None:
                                    in_flight_targets[target_pid] = (generation, lock_expiry)
                                if use_planets and planets and simulate_live_shot is not None:
                                    other_pids = [pid for pid in players if pid != own_id]
                                    other_pts = [players[pid] for pid in other_pids]
                                    if other_pts:
                                        hit_idx, hit_miss, hit_ff = simulate_live_shot(
                                            pending_context.origin.x, pending_context.origin.y,
                                            wire_angle, wire_speed, planets, other_pts,
                                        )
                                        if hit_idx >= 0 and hit_miss <= PLAYER_RADIUS + 0.25:
                                            actual_vpid = other_pids[hit_idx]
                                            if actual_vpid != target_pid:
                                                in_flight_targets[actual_vpid] = (
                                                    move_generations.get(actual_vpid, 0),
                                                    now_send + min(25.0, max(4.0, hit_ff / 5.0 + 2.5)),
                                                )
                                target_point = players[target_pid] if target_pid is not None else plan.target
                                shot_history.append(ShotRecord(
                                    wire_angle, wire_speed, pending_context.origin, active_attempt,
                                    target_pid, generation, target_point, history_expiry,
                                ))
                                launch_times[(wire_angle, wire_speed, pending_context.origin)] = now_send
                                feedback.record_shot(pending_context.origin, wire_angle, wire_speed)
                                send(payload)
                                if _replay_capture:
                                    print(
                                        "NW_LAUNCH " + json.dumps({
                                            "timestamp": time.monotonic(),
                                            "origin": [pending_context.origin.x, pending_context.origin.y],
                                            "target": [plan.target.x, plan.target.y],
                                            "speed": wire_speed,
                                            "angle": wire_angle,
                                            "gravity_planets": [
                                                [x, y, math.sqrt(radius_sq), mass]
                                                for x, y, radius_sq, mass in gravity.planet_tuple()
                                            ],
                                            "obstacles": [list(obstacle) for obstacle in obstacles],
                                            "trace_count": traces_seen,
                                            "choice_reason": choice_reason,
                                            "selected_wire_miss": selected_wire_miss,
                                        }, separators=(",", ":")),
                                        flush=True,
                                    )
                                last_sent_speed = wire_speed
                                last_shot_sent_at = time.monotonic()
                                launch_number += 1
                                started = True
                                awaiting_launch_ack = True
                                if hidden_pipeline:
                                    pending_launch_acks.append((wire_angle, wire_speed))
                                shot_started_at = time.monotonic()
                                active_shot = (plan.angle, plan.speed)
                                pending_context = None
                                waiting_for_energy = False
                                print(
                                    f"aiming with {aiming_mode} at speed={plan.speed:.1f}, angle={plan.angle:.2f}° "
                                    f"(energy={energy:.1f}, target={plan.target.x:.1f},{plan.target.y:.1f}, "
                                    f"slingshots={plan.slingshots}, planning_ms={planning_ms:.2f}, "
                                    f"total_aim_ms={total_aim_ms:.2f})",
                                    flush=True,
                                )
                case 9:
                    count = player_id
                    record_size = struct.unpack("<I", read_exact(connection, 4))[0]
                    if record_size != PLANET.size:
                        raise ConnectionError(f"unsupported planet record size: {record_size}")
                    new_planets = tuple(Planet(*PLANET.unpack(read_exact(connection, record_size))) for _ in range(count))
                    if protocol_version >= 10 and informed and planets != new_planets:
                        round_boundary_pending = True
                    if informed and planets != new_planets and protocol_version < 10:
                        own_ring_slots = [None] * 16
                        own_ring_cursor = 0
                        recent_external_launches.clear()
                        last_known_energy = 20.0
                        gravity.clear()
                        last_sent_speed = None
                        feedback.clear()
                        feedback.clear_recent_shots()
                        reported_regions.clear()
                        spawn_points.clear()
                        move_generations.clear()
                        if visualizer is not None:
                            visualizer.clear()
                        started = False; awaiting_launch_ack = False; in_flight_targets.clear(); shot_history.clear(); awaiting_respawn.clear()
                        pending_launch_acks.clear(); launch_times.clear()
                        external_shots.clear()
                        active_shot = None
                        active_attempt = None
                        shot_number = 0
                        launch_number = 0
                        live_own_shots = 0
                        round_epoch += 1
                        intermission_suspected = False
                        deferred_send = None
                        sim_launches.clear()
                        last_shotfin_at = time.monotonic()
                        now_rst = last_shotfin_at
                        player_alive_since = {pid: now_rst for pid in players}
                        player_energy_est = {pid: 20.0 for pid in players}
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
                    if options.hidden_planner:
                        gravity.seed_known_planets(new_planets)
                case 12:
                    server_round_id = ROUND_V10.unpack(read_exact(connection, ROUND_V10.size))[0]
                    round_epoch += 1
                    round_boundary_pending = False
                    gravity.clear()
                    if options.hidden_planner and planets:
                        gravity.seed_known_planets(planets)
                    last_sent_speed = None
                    feedback.clear()
                    feedback.clear_recent_shots()
                    in_flight_targets.clear()
                    shot_history.clear()
                    awaiting_respawn.clear()
                    pending_launch_acks.clear()
                    launch_times.clear()
                    external_shots.clear()
                    external_arcs.clear()
                    pending_external_arcs.clear()
                    recent_external_launches.clear()
                    move_generations.clear()
                    reported_regions.clear()
                    spawn_points.clear()
                    spawn_points.update(players.values())
                    probed_origins.clear()
                    pending_drop_probe = None
                    active_shot = None
                    active_attempt = None
                    started = False
                    awaiting_launch_ack = False
                    live_own_shots = 0
                    shot_number = 0
                    launch_number = 0
                    sim_launches.clear()
                    last_shotfin_at = time.monotonic()
                    player_alive_since = {pid: last_shotfin_at for pid in players}
                    player_energy_est = {pid: 20.0 for pid in players}
                    pending_context = None
                    energy_request_pending = False
                    waiting_for_energy = False
                    energy_retry_at = 0.0
                    position_changes.clear()
                    position_reset_done = True
                    own_ring_slots = [None] * 16
                    own_ring_cursor = 0
                    last_known_energy = 20.0
                    intermission_suspected = False
                    deferred_send = None
                    if visualizer is not None:
                        visualizer.clear()
                    print(f"server announced round {server_round_id}; reset learned data", flush=True)
                case 13:
                    raw_config = read_exact(connection, BOT_CONFIG_V10.size)
                    server_config = ServerConfig(*BOT_CONFIG_V10.unpack(raw_config))
                    if not server_config.supports_exact_planning:
                        raise ConnectionError(
                            "unsupported server geometry for exact aiming: "
                            f"{server_config.battlefield_width:.3f}x{server_config.battlefield_height:.3f}, "
                            f"player_radius={server_config.player_radius}, margin={server_config.margin}, "
                            f"segment_steps={server_config.segment_steps}, max_segments={server_config.max_segments}, "
                            f"shot_slots={server_config.shot_slots}"
                        )
                case other:
                    if other not in (168632382, 1701736294, 0x0A0D223E, 73790, 1634300500): raise ConnectionError(f"unknown server message type {other}")

            if deferred_send is not None:
                continue
            if round_boundary_pending:
                continue
            now_m = time.monotonic()
            own_ring_slots = [slot if slot is None or slot[2] > now_m else None for slot in own_ring_slots]
            ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16] is not None
            history_guard = len(shot_history) >= 2
            if own_id is None or own_id not in players or live_own_shots >= 14 or ring_guard or (started if not hidden_pipeline else history_guard):
                continue
            now_m = time.monotonic()
            if not intermission_suspected and len(sim_hz_samples) >= 2 and shot_history:
                ordered_sim_hz = sorted(sim_hz_samples)
                measured_sim_hz = max(10.0, ordered_sim_hz[len(ordered_sim_hz) // 2])
                for rec in shot_history:
                    rec_launched = launch_times.get((rec.angle, rec.speed, rec.origin), 0.0)
                    if rec_launched <= 0.0:
                        continue
                    exp_s = max(15.0, rec.attempt[1].flight_frames or 80.0) / measured_sim_hz
                    if (
                        now_m - rec_launched > max(1.0, exp_s * 1.5 + 0.45)
                        and now_m - last_shotfin_at > max(1.0, exp_s * 1.35 + 0.35)
                    ):
                        intermission_suspected = True
                        energy_request_pending = False
                        waiting_for_energy = False
                        dbg(f"intermission detected (sim_hz={measured_sim_hz:.1f}, no shotfin for {now_m - last_shotfin_at:.1f}s); pausing fire")
                        break
            if intermission_suspected:
                continue
            in_flight_targets = {pid: lock for pid, lock in in_flight_targets.items() if lock[1] > now_m and pid in players}
            shot_history = deque(record for record in shot_history if record.safety_expires_at > now_m)
            awaiting_respawn = {pid: expiry for pid, expiry in awaiting_respawn.items() if expiry > now_m}
            external_shots = {
                pid: deque(shot for shot in shots if shot[3] > now_m)
                for pid, shots in external_shots.items()
                if any(shot[3] > now_m for shot in shots)
            }
            doomed_by_external = {v for q in external_shots.values() for (_, _, v, exp) in q if v is not None and exp > now_m}
            live_informed = informed and options.mode != "search"
            unengaged = tuple(point for pid, point in players.items() if pid != own_id and not (pid in in_flight_targets and in_flight_targets[pid][0] == move_generations.get(pid, 0)) and pid not in awaiting_respawn and (not live_informed or pid not in doomed_by_external))
            if not unengaged:
                pending_context = None
                energy_request_pending = False
                waiting_for_energy = False
                lock_expiries = tuple(
                    expiry for pid, (_, expiry) in in_flight_targets.items()
                    if pid in players and pid != own_id
                )
                if lock_expiries:
                    timeout = max(0.0, min(lock_expiries) - time.monotonic())
                    readable, _, _ = select.select((connection,), (), (), timeout)
                    if not readable:
                        now_m = time.monotonic()
                        in_flight_targets = {
                            pid: lock for pid, lock in in_flight_targets.items()
                            if lock[1] > now_m and pid in players
                        }
                        if own_id in players and any(pid != own_id for pid in players):
                            send(b"u\n")
                            energy_request_pending = True
                            energy_retry_at = now_m + (0.2 if loopback else 0.75)
                continue
            enemies = unengaged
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
            if not energy_request_pending and (not waiting_for_energy or time.monotonic() >= energy_retry_at):
                if effective_byte_rate > 0.0 and remaining_byte_budget() < len(b"u\n") + POLL_RESERVE:
                    energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)
                    waiting_for_energy = True
                    continue
                send(b"u\n")
                energy_request_pending = True
                waiting_for_energy = False
                energy_retry_at = time.monotonic() + (0.2 if loopback else 0.75)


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
        "--min-shot-interval",
        type=float,
        default=None,
        metavar="SECONDS",
        help="minimum time between shots (default: 0.0 on loopback, 0.5 for remote servers)",
    )
    parser.add_argument(
        "--remote-byte-rate",
        type=float,
        default=None,
        help="steady outgoing byte budget in B/s for remote links; 0 disables byte pacing",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="passive target for accuracy trials: connect and receive updates but skip planning, shots, learning, and feedback",
    )
    parser.add_argument(
        "--hidden-planner",
        action="store_true",
        help="comparison mode: run the hidden planner with authoritative planet records when the server provides them",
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
    if args.min_shot_interval is not None and args.min_shot_interval < 0.0:
        parser.error("--min-shot-interval must be non-negative")
    if args.remote_byte_rate is not None and args.remote_byte_rate < 0.0:
        parser.error("--remote-byte-rate must be non-negative")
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
                args.min_shot_interval,
                args.remote_byte_rate,
                args.dummy,
                args.hidden_planner,
                PROTOCOL_VERSION,
            )
        )
    except ConnectionError as error:
        print(f"server connection ended; discarding session data: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
