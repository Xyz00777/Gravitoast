from __future__ import annotations

import os
import struct
import unittest
from unittest.mock import patch

import newtonwars_bot as bot
from gravity import Point
from strategy import ShotPlan

from test_bot_protocol import ProtocolHarness, packet, position


class PipelineHarness(ProtocolHarness):
    def __init__(self, test: unittest.TestCase, *, pipeline_enabled: bool) -> None:
        self.pipeline_enabled = pipeline_enabled
        super().__init__(test, min_shot_interval=0.0)

    def _run(self, options: bot.Options) -> None:
        with patch.dict(os.environ, {"NW_HIDDEN_PIPELINE": "1" if self.pipeline_enabled else "0"}):
            super()._run(options)


class ShotPipelineTests(unittest.TestCase):
    def _start(self, enabled: bool = True) -> PipelineHarness:
        return PipelineHarness(self, pipeline_enabled=enabled)

    def test_second_distinct_target_launch_is_flag_gated(self) -> None:
        harness = self._start()
        plans = iter((
            ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0),
            ShotPlan(20.0, 21.0, False, Point(0, 100), 0, 10.0),
        ))
        with patch.object(bot, "choose_informed_shot", side_effect=lambda *_: next(plans)):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 0, 100))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            first = harness.wait_shot()
            self.assertEqual(harness._read_line(), b"u\n")
            harness.send(packet(8, 1, struct.pack("<d", 100.0)))
            second = self._read_shot_command(harness)
            harness.send(packet(5, 1, struct.pack("<dd", *first)))
            harness.peer.settimeout(0.15)
            with self.assertRaises(TimeoutError):
                harness.peer.recv(1)
        self.assertNotEqual(first, second)

    @staticmethod
    def _read_shot_command(harness: PipelineHarness) -> tuple[float, float]:
        while True:
            line = harness._read_line()
            if line.startswith(b"n ") or line.startswith(b"v "):
                if line.startswith(b"v "):
                    harness.last_speed = float(line[2:])
                continue
            return float(line), harness.last_speed

    def test_second_shot_is_deferred_when_pipeline_is_off(self) -> None:
        harness = self._start(False)
        plan = ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0)
        with patch.object(bot, "choose_informed_shot", return_value=plan):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 0, 100))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            harness.wait_shot()
            with self.assertRaises(TimeoutError):
                harness.peer.settimeout(0.15)
                harness.peer.recv(1)

    def test_second_shot_at_locked_target_is_deferred(self) -> None:
        harness = self._start()
        plans = iter((
            ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0),
            ShotPlan(20.0, 21.0, False, Point(100, 0), 0, 10.0),
        ))
        with patch.object(bot, "choose_informed_shot", side_effect=lambda *_: next(plans)):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 0, 100))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            harness.wait_shot()
            self.assertEqual(harness._read_line(), b"u\n")
            harness.send(packet(8, 1, struct.pack("<d", 100.0)))
            self.assertEqual(harness._read_line(), b"u\n")

    def test_duplicate_wire_tuple_for_different_target_is_deferred(self) -> None:
        harness = self._start()
        plans = iter((
            ShotPlan(10.0, 20.0, False, Point(100, 0), 0, 10.0),
            ShotPlan(10.0, 20.0, False, Point(0, 100), 0, 10.0),
        ))
        with patch.object(bot, "choose_informed_shot", side_effect=lambda *_: next(plans)):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0) + position(3, 0, 100))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            harness.wait_shot()
            self.assertEqual(harness._read_line(), b"u\n")
            harness.send(packet(8, 1, struct.pack("<d", 100.0)))
            self.assertEqual(harness._read_line(), b"u\n")


if __name__ == "__main__":
    unittest.main()
