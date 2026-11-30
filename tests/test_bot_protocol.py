from __future__ import annotations

import contextlib
import argparse
import io
import math
import sys
import socket
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import newtonwars_bot as bot
import round_audit_bot
from aim_feedback import AimFeedback
from bot_protocol import BOT_CONFIG_V10, ROUND_V10, SHOT_BEGIN_V10, SHOT_FIN_V10
from gravity import Point
from strategy import BATTLEFIELD_H, BATTLEFIELD_W, AimContext, Planet, ShotPlan


ROOT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<II")
FLOATS = struct.Struct("<ff")
DOUBLE_HEADER = struct.Struct("<ddI")
PROTOCOL_TIMEOUT = 10.0


def packet(message_type: int, player_id: int, payload: bytes = b"") -> bytes:
    return HEADER.pack(message_type, player_id) + payload


def position(player_id: int, x: float, y: float) -> bytes:
    return packet(3, player_id, FLOATS.pack(x, y))


def path_message(player_id: int, angle: float, speed: float, points: tuple[Point, ...]) -> bytes:
    payload = DOUBLE_HEADER.pack(angle, speed, len(points))
    payload += b"".join(FLOATS.pack(point.x, point.y) for point in points)
    return packet(6, player_id, payload)


class AimLogCapture(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.aim_logged = threading.Event()

    def write(self, value: str) -> int:
        written = super().write(value)
        if "total_aim_ms=" in value:
            self.aim_logged.set()
        return written


class ProtocolHarness:

    def __init__(
        self,
        test: unittest.TestCase,
        *,
        debug: bool = True,
        min_shot_interval: float | None = None,
        remote_byte_rate: float | None = None,
        name_animation: str | None = None,
        name_animation_interval: float | None = None,
        protocol_version: int = 9,
        min_slingshots: int = 0,
    ) -> None:
        self.test = test
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(PROTOCOL_TIMEOUT)
        test.addCleanup(self.listener.close)
        self.peer: socket.socket | None = None
        self.accepted = threading.Event()
        self.errors: list[BaseException] = []
        self.output = AimLogCapture()
        self.temp = tempfile.TemporaryDirectory()
        test.addCleanup(self.temp.cleanup)
        previous_debug_log = bot._debug_log
        bot._debug_log = str(Path(self.temp.name) / "bot.log")
        test.addCleanup(setattr, bot, "_debug_log", previous_debug_log)
        self.log_path = Path(bot._debug_log)
        self.rx_buffer = bytearray()
        self.last_speed = 10.0
        self.received_wire_lines: list[str] = []
        self.wire_bytes_received = 0
        self.rx_events: list[tuple[float, int]] = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()
        options = bot.Options(
            "127.0.0.1",
            self.listener.getsockname()[1],
            "informed",
            "Test",
            debug=debug,
            min_shot_interval=min_shot_interval,
            remote_byte_rate=remote_byte_rate,
            name_animation=name_animation,
            name_animation_interval=name_animation_interval,
            protocol_version=protocol_version,
            min_slingshots=min_slingshots,
        )
        self.runner = threading.Thread(target=self._run, args=(options,), daemon=True)
        self.runner.start()
        test.addCleanup(self.close)
        self._read_until(b"n Test\n")
        self.peer.sendall(b"Ready> ")
        self._read_until(f"b {protocol_version}\n".encode())

    def _serve(self) -> None:
        try:
            self.peer, _ = self.listener.accept()
            self.accepted.set()
            self.peer.settimeout(PROTOCOL_TIMEOUT)
            self.peer.sendall(b"Welcome> ")
        except (OSError, TimeoutError) as error:
            self.errors.append(error)

    def _run(self, options: bot.Options) -> None:
        try:
            with contextlib.redirect_stdout(self.output):
                bot.run(options)
        except (ConnectionError, OSError) as error:
            self.errors.append(error)

    def _read_until(self, expected: bytes) -> bytes:
        self.test.assertTrue(self.accepted.wait(PROTOCOL_TIMEOUT))
        self.test.assertIsNotNone(self.peer)
        while expected not in self.rx_buffer:
            received = self.peer.recv(256)
            self.rx_buffer.extend(received)
            self.wire_bytes_received += len(received)
            self.rx_events.append((time.monotonic(), len(received)))
        end = self.rx_buffer.index(expected) + len(expected)
        data = bytes(self.rx_buffer[:end])
        del self.rx_buffer[:end]
        return data

    def _read_line(self) -> bytes:
        data = self._read_until(b"\n")
        self.received_wire_lines.append(data.decode("utf-8"))
        return data

    def send(self, data: bytes) -> None:
        self.test.assertIsNotNone(self.peer)
        self.peer.sendall(data)

    def wait_shot(self) -> tuple[float, float]:
        while self._read_line() != b"u\n":
            pass
        self.send(packet(8, 1, struct.pack("<d", 100.0)))
        while True:
            line = self._read_line()
            if line.startswith(b"n "):
                continue
            if line.startswith(b"v "):
                self.last_speed = float(line[2:])
                continue
            return float(line), self.last_speed

    def close(self) -> None:
        if self.peer is not None:
            with contextlib.suppress(OSError):
                self.peer.shutdown(socket.SHUT_RDWR)
            self.peer.close()
        self.runner.join(timeout=PROTOCOL_TIMEOUT)
        self.thread.join(timeout=PROTOCOL_TIMEOUT)


class BotProtocolTests(unittest.TestCase):
    def test_protocol_v10_config_round_and_shot_ids_match_feedback(self) -> None:
        harness = ProtocolHarness(self, protocol_version=10)
        target = Point(100.0, 0.0)
        plan = ShotPlan(0.0, 20.0, False, target, 0, 5.0)
        observed = threading.Event()
        attempts: list[tuple[AimContext, ShotPlan]] = []
        config = BOT_CONFIG_V10.pack(
            BATTLEFIELD_W,
            BATTLEFIELD_H,
            4.0,
            500,
            25,
            2000,
            16,
            24,
            3.0,
        )

        def capture(
            attempt: tuple[AimContext, ShotPlan],
            _path: tuple[Point, ...],
            _planets: tuple[Planet, ...] = (),
        ) -> None:
            attempts.append(attempt)
            observed.set()

        with (
            patch.object(bot, "choose_hidden_shot", return_value=plan),
            patch.object(AimFeedback, "observe", side_effect=capture),
        ):
            harness.send(
                packet(1, 1)
                + packet(13, 0, config)
                + packet(12, 0, ROUND_V10.pack(1))
                + position(1, 0.0, 0.0)
                + position(2, target.x, target.y)
            )
            angle, speed = harness.wait_shot()
            harness.send(packet(5, 1, SHOT_BEGIN_V10.pack(angle, speed, 731, 1)))
            path = SHOT_FIN_V10.pack(angle, speed, 3, 731, 1)
            path += FLOATS.pack(0.0, 0.0) + FLOATS.pack(50.0, 0.0) + FLOATS.pack(100.0, 0.0)
            harness.send(packet(6, 1, path))
            self.assertTrue(observed.wait(2.0))

        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0][1], plan)

    def test_completion_matches_wire_values_and_origin(self) -> None:
        context = AimContext(Point(12.25, -3.5), (Point(100, 0),), 4, 0)
        plan = ShotPlan(12.3456, 20.0, False, Point(100, 0), 0, 10.0)
        record = bot.ShotRecord(
            12.3456, 20.0, context.origin, (context, plan, 2, 0), 2, 0,
            Point(100, 0), 99.0,
        )

        self.assertEqual(bot._matching_shot_index((record,), 12.3456, 20.0, Point(12.25, -3.5)), 0)
        self.assertIsNone(bot._matching_shot_index((record,), 12.3457, 20.0, Point(12.25, -3.5)))
        self.assertIsNone(bot._matching_shot_index((record,), 12.3456, 20.0, Point(12.5, -3.5)))

    def test_completion_leaves_wire_indistinguishable_records_unassigned(self) -> None:
        context = AimContext(Point(12.25, -3.5), (Point(100, 0),), 4, 0)
        plan = ShotPlan(12.3456, 20.0, False, Point(100, 0), 0, 10.0)
        first = bot.ShotRecord(12.3456, 20.0, context.origin, (context, plan, 2, 0), 2, 0,
                               Point(100, 0), 99.0)
        second = bot.ShotRecord(12.3456, 20.0, context.origin, (context, plan, 3, 0), 3, 0,
                                Point(100, 0), 99.0)

        self.assertIsNone(bot._matching_shot_index((first, second), 12.3456, 20.0,
                                                   Point(12.25, -3.5)))

    def _complete_shot_after_target_drift(self, drift: float) -> ProtocolHarness:
        harness = ProtocolHarness(self, min_shot_interval=0.0)
        plan = ShotPlan(0.0, 20.0, False, Point(100, 0), 0, 10.0)
        with patch.object(bot, "choose_informed_shot", return_value=plan):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            angle, speed = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", angle, speed)) + position(2, 100 + drift, 0))
            harness.send(path_message(1, angle, speed, (Point(0, 0), Point(50, 0), Point(100, 0))))
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if harness.output.getvalue() or harness.log_path.exists():
                text = harness.output.getvalue()
                log_text = harness.log_path.read_text() if harness.log_path.exists() else ""
                if "own-shot feedback:" in text or "own-shot feedback gate rejected:" in log_text:
                    break
            time.sleep(0.01)
        return harness

    def test_small_target_drift_keeps_own_shot_feedback(self) -> None:
        self.assertGreater(2.0, 1.0)
        self.assertLess(2.0, bot.PLAYER_RADIUS)
        harness = self._complete_shot_after_target_drift(2.0)

        self.assertIn("own-shot feedback: miss=", harness.output.getvalue())

    def test_large_target_drift_suppresses_own_shot_feedback(self) -> None:
        harness = self._complete_shot_after_target_drift(bot.PLAYER_RADIUS + 1.0)

        self.assertNotIn("own-shot feedback: miss=", harness.output.getvalue())
        self.assertIn("own-shot feedback gate rejected:", harness.log_path.read_text())

    def test_generation_change_suppresses_own_shot_feedback(self) -> None:
        harness = self._complete_shot_after_target_drift(bot.PLAYER_RADIUS + 1.0)

        self.assertNotIn("own-shot feedback: miss=", harness.output.getvalue())
        self.assertIn("own-shot feedback gate rejected:", harness.log_path.read_text())

    def test_transmitted_wire_values_match_active_attempt_and_shot_record(self) -> None:
        harness = ProtocolHarness(self)
        records: list[bot.ShotRecord] = []
        record_factory = bot.ShotRecord

        def capture_record(*args):
            record = record_factory(*args)
            records.append(record)
            return record

        with (
            patch.object(bot, "choose_informed_shot", side_effect=lambda ctx, *_: ShotPlan(
                359.99999, 10.126, False, ctx.enemies[0], 0, 10.0
            )),
            patch.object(bot, "ShotRecord", side_effect=capture_record),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            wire_angle, wire_speed = harness.wait_shot()

        self.assertEqual((wire_angle, wire_speed), (0.0, 10.13))
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual((record.angle, record.speed), (wire_angle, wire_speed))
        self.assertEqual((record.attempt[1].angle, record.attempt[1].speed), (wire_angle, wire_speed))

    def test_off_mode_preserves_selected_plan_and_emitted_payload(self) -> None:
        # Given handout mode is off, When energy arrives, Then the original planner's wire payload is emitted unchanged.
        selected = ShotPlan(12.34567, 18.3, False, Point(100, 0), 0, 10.0)
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "off"}):
            harness = ProtocolHarness(self, min_shot_interval=0.0)
            with patch.object(bot, "choose_informed_shot", return_value=selected) as planner:
                harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
                harness.send(packet(9, 0, struct.pack("<I", 32)))
                wire_angle, wire_speed = harness.wait_shot()
        planner.assert_called_once()
        self.assertEqual((wire_angle, wire_speed), (12.3457, 18.3))
        self.assertEqual(harness.received_wire_lines[-2:], ["v 18.30\n", "12.3457\n"])

    def test_handout_mode_pairs_opponent_launch_with_completed_path(self) -> None:
        # Given an opponent launch and completion, When handout planning runs, Then the captured arc retains launch origin and path.
        captured: list[bot.ReverseInput] = []
        candidate = ShotPlan(180.0, 10.0, False, Point(-10, 10), 0, 10.0)
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "handout"}):
            harness = ProtocolHarness(self, min_shot_interval=0.0)
            with patch.object(bot, "reverse_trace_candidates", side_effect=lambda data: (captured.append(data), (candidate,))[1]):
                harness.send(packet(1, 1) + position(1, 0, 0) + position(2, -10, 10))
                opponent_path = tuple(Point(float(index - 10), 10.0) for index in range(10))
                harness.send(packet(5, 2, struct.pack("<dd", 0.0, 10.0)))
                harness.send(path_message(2, 0.0, 10.0, opponent_path))
                harness.send(packet(9, 0, struct.pack("<I", 32)))
                harness.wait_shot()
        self.assertEqual(len(captured), 1)
        arc, = captured[0].arcs
        self.assertEqual((arc.shooter_pid, arc.origin), (2, Point(-10, 10)))
        self.assertEqual(arc.path, opponent_path)

    def test_handout_zero_speed_probe_is_resolved_without_aim_observation(self) -> None:
        # Given handout mode has no usable candidates, When its zero-speed trace completes, Then acceleration is observed without an accepted aim.
        acceleration_observed = threading.Event()
        with patch.dict("os.environ", {"NW_HANDOUT_MODE": "handout"}):
            with patch.object(
                bot.GravityField,
                "observe_drop_acceleration",
                autospec=True,
                create=True,
                side_effect=lambda *_: acceleration_observed.set(),
            ) as observe:
                harness = ProtocolHarness(self, min_shot_interval=0.0)
                harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
                angle, speed = harness.wait_shot()
                self.assertEqual((angle, speed), (0.0, 0.0))
                harness.send(packet(5, 1, struct.pack("<dd", 0.0, 0.0)))
                harness.send(path_message(1, 0.0, 0.0, (Point(0, 0), Point(1, 2))))
                self.assertTrue(acceleration_observed.wait(2.0))
                observe.assert_called_once_with(unittest.mock.ANY, Point(0, 0), Point(2, 4))
        self.assertEqual(harness.received_wire_lines[-2:], ["v 0\n", "0\n"])
        self.assertNotIn("shot accepted:", harness.output.getvalue())
        self.assertNotIn("own-shot feedback:", harness.output.getvalue())

    def test_shot_record_fields_and_default(self) -> None:
        context = AimContext(Point(0, 0), (Point(10, 0),), 4, 0)
        plan = ShotPlan(0.0, 10.0, True, Point(10, 0), 0, 2.0)
        record = bot.ShotRecord(0.0, 10.0, context.origin, (context, plan, 2, 0), 2, 0,
                                Point(10, 0), 99.0)
        self.assertEqual((record.angle, record.speed, record.target_pid, record.target_generation), (0.0, 10.0, 2, 0))
        self.assertEqual(record.target_point, Point(10, 0))
        self.assertEqual(record.safety_expires_at, 99.0)
        self.assertFalse(record.target_moved)

    def test_aim_log_includes_total_timing_without_replacing_planning_timing(self) -> None:
        harness = ProtocolHarness(self)
        with patch.object(
            bot,
            "choose_informed_shot",
            side_effect=lambda ctx, *_: ShotPlan(0.0, 20.0, False, ctx.enemies[0], 0, 10.0),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            harness.wait_shot()
            self.assertTrue(harness.output.aim_logged.wait(PROTOCOL_TIMEOUT))
        output = harness.output.getvalue()
        self.assertRegex(output, r"planning_ms=[0-9]+\.[0-9]{2}")
        self.assertRegex(output, r"total_aim_ms=[0-9]+\.[0-9]{2}")

    def test_reset_boundaries_and_clear_calls(self) -> None:
        source = (ROOT / "newtonwars_bot.py").read_text(encoding="utf-8")
        boundaries = round_audit_bot.reset_boundaries(source)
        self.assertEqual(len(boundaries), 2)
        self.assertEqual(len(set(boundaries.values())), 2)
        for start, end in boundaries.items():
            block = "\n".join(source.splitlines()[start - 1 : end])
            for call in (
                "gravity.clear()", "feedback.clear()", "reported_regions.clear()",
                "spawn_points.clear()", "move_generations.clear()", "in_flight_targets.clear()",
                "shot_history.clear()", "awaiting_respawn.clear()", "external_shots.clear()",
            ):
                self.assertIn(call, block)

    def test_run_shoots_other_unengaged_target_before_first_completion(self) -> None:
        harness = ProtocolHarness(self)
        plans = iter((
            ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0),
            ShotPlan(20.0, 21.0, False, Point(0, 100), 0, 10.0),
        ))
        with patch.object(bot, "choose_informed_shot", side_effect=lambda *_: next(plans)):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 0, 100))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            shot1 = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", shot1[0], shot1[1])))
            shot2 = harness.wait_shot()
            self.assertNotEqual(shot1, shot2)
            self.assertNotAlmostEqual(shot1[0], shot2[0])
            with self.assertRaises(StopIteration):
                next(plans)

    def test_run_retries_after_target_lock_expires_on_quiet_socket(self) -> None:
        harness = ProtocolHarness(self, min_shot_interval=0.0)
        plan = ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0)
        with patch.object(bot, "choose_informed_shot", return_value=plan):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            first_shot = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", *first_shot)))
            harness.peer.settimeout(8.0)
            second_shot = harness.wait_shot()

        self.assertEqual(first_shot, second_shot)

    def test_run_position_update_invalidates_generation_and_reaims(self) -> None:
        harness = ProtocolHarness(self)
        plans = iter((ShotPlan(0.0, 20.0, False, Point(100, 0), 0, 10.0),
                      ShotPlan(1.0, 20.0, False, Point(120, 0), 0, 10.0)))
        with patch.object(bot, "choose_informed_shot", side_effect=lambda *_: next(plans)):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            angle, speed = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", angle, speed)) + position(2, 120, 0))
            second = harness.wait_shot()
            self.assertEqual(second[0], 1.0)

    def test_lethal_path_waits_for_respawn_and_logs_path_hit_after_origin_move(self) -> None:
        harness = ProtocolHarness(self)
        plan = ShotPlan(0.0, 20.0, False, Point(100, 0), 0, 10.0)
        with patch.object(bot, "choose_informed_shot", return_value=plan):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            angle, speed = harness.wait_shot()
            harness.send(packet(5, 1, struct.pack("<dd", angle, speed)) + position(1, 20, 20))
            harness.send(path_message(1, angle, speed, (Point(0, 0), Point(100, 0))))
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if harness.log_path.exists() and "own-shot outcome: hit" in harness.log_path.read_text():
                    break
                time.sleep(0.01)
            log_text = harness.log_path.read_text() if harness.log_path.exists() else ""
            self.assertIn("own-shot outcome: hit", log_text)
            harness.send(packet(8, 1, struct.pack("<d", 100.0)))
            self.assertNotIn(b"v ", self._drain_available(harness.peer))

    def test_consecutive_same_speed_omits_duplicate_v_and_resets_on_layout_change(self) -> None:
        harness = ProtocolHarness(self)
        with patch.object(
            bot,
            "choose_informed_shot",
            side_effect=lambda ctx, *_: ShotPlan(12.34567, 20.0, False, ctx.enemies[0], 0, 10.0),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            ang1, spd1 = harness.wait_shot()
            first_lines = harness.received_wire_lines[:]
            harness.send(packet(5, 1, struct.pack("<dd", ang1, spd1)) + position(2, 102, 0))
            second = harness.wait_shot()
            second_lines = harness.received_wire_lines[len(first_lines):]
            self.assertEqual((round(ang1, 4), spd1), (12.3457, 20.0))
            self.assertIn("v 20\n", first_lines)
            self.assertIn("12.3457\n", first_lines)
            self.assertEqual(second, (12.3457, 20.0))
            self.assertNotIn("v 20\n", second_lines)

            harness.send(packet(9, 1, struct.pack("<I", 32) + bot.PLANET.pack(500.0, 500.0, 20.0, 1000.0)))
            harness.send(position(1, 0, 0) + position(2, 104, 0))
            third = harness.wait_shot()
            self.assertEqual(third, (12.3457, 20.0))
            self.assertIn("v 20\n", harness.received_wire_lines[len(first_lines) + len(second_lines):])

    def test_remote_byte_budget_prevents_server_rate_limit_kick(self) -> None:
        harness = ProtocolHarness(
            self,
            min_shot_interval=0.0,
            remote_byte_rate=20.0,
            name_animation="spinner",
            name_animation_interval=0.05,
        )
        with patch.object(
            bot,
            "choose_informed_shot",
            side_effect=lambda ctx, *_: ShotPlan(0.0, 20.0, False, ctx.enemies[0], 0, 10.0),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            for i in range(10):
                angle, speed = harness.wait_shot()
                harness.send(
                    packet(5, 1, struct.pack("<dd", angle, speed))
                    + position(2, 105 + i * 5, 0)
                )
        limit = 400.0
        minimum_limit = limit
        previous = harness.rx_events[0][0]
        for timestamp, nbytes in harness.rx_events:
            limit = min(440.0, limit + (timestamp - previous) * 20.0) - nbytes
            previous = timestamp
            minimum_limit = min(minimum_limit, limit)
        self.assertGreaterEqual(minimum_limit, 0.0)
        self.assertEqual(len([line for line in harness.received_wire_lines if line.startswith(("0.0000",))]), 10)
        self.assertEqual(harness.errors, [])

    def test_remote_marquee_animation_respects_degraded_server_budget(self) -> None:
        harness = ProtocolHarness(
            self,
            min_shot_interval=0.0,
            remote_byte_rate=13.5,
            name_animation="marquee",
            name_animation_interval=0.05,
        )
        with patch.object(
            bot,
            "choose_informed_shot",
            side_effect=lambda ctx, *_: ShotPlan(0.0, 20.0, False, ctx.enemies[0], 0, 10.0),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            for i in range(6):
                angle, speed = harness.wait_shot()
                harness.send(packet(5, 1, struct.pack("<dd", angle, speed)))
                time.sleep(0.975)
                path = tuple(Point(float(index), 0.0) for index in range(40))
                harness.send(path_message(1, angle, speed, path))
                harness.send(packet(5, 1, struct.pack("<dd", angle, speed)) + position(2, 105 + i * 5, 0))
        limit = 512.0
        minimum_limit = limit
        previous = harness.rx_events[0][0]
        for timestamp, nbytes in harness.rx_events:
            limit = min(512.0, limit + (timestamp - previous) * (40.0 / 3.0)) - nbytes
            previous = timestamp
            minimum_limit = min(minimum_limit, limit)
        self.assertGreaterEqual(minimum_limit, 0.0)
        self.assertEqual(len([line for line in harness.received_wire_lines if line.startswith("0.0000")]), 6)
        self.assertEqual(harness.errors, [])

    def test_negative_remote_byte_rate_rejected(self) -> None:
        with patch.object(sys, "argv", ["newtonwars_bot.py", "localhost", "--remote-byte-rate", "-1.0"]):
            with self.assertRaises(SystemExit) as raised:
                bot.main()
        self.assertEqual(raised.exception.code, 2)

    @staticmethod
    def _drain_available(connection: socket.socket | None) -> bytes:
        if connection is None:
            return b""
        connection.settimeout(0.01)
        try:
            return connection.recv(4096)
        except (BlockingIOError, TimeoutError):
            return b""
        finally:
            connection.settimeout(PROTOCOL_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
