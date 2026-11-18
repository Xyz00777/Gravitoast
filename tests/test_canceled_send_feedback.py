from __future__ import annotations

import struct
import unittest
from unittest.mock import patch

import newtonwars_bot as bot
from strategy import ShotPlan
from tests.test_bot_protocol import ProtocolHarness, packet, position


class CanceledSendFeedbackTests(unittest.TestCase):
    def test_canceled_send_is_not_recorded_as_a_recent_trajectory(self) -> None:
        harness = ProtocolHarness(self)
        feedback_instances: list[bot.AimFeedback] = []
        feedback_factory = bot.AimFeedback
        real_select = bot.select.select
        injected_update = False

        def capture_feedback() -> bot.AimFeedback:
            feedback = feedback_factory()
            feedback_instances.append(feedback)
            return feedback

        def cancel_before_send(readers, writers, exceptional, timeout=None):
            nonlocal injected_update
            if timeout == 0.0 and harness.peer is not None and not injected_update:
                injected_update = True
                harness.send(packet(8, 1, struct.pack("<d", 101.0)))
                return real_select(readers, writers, exceptional, timeout)
            return real_select(readers, writers, exceptional, timeout)

        with (
            patch.object(bot, "choose_informed_shot", side_effect=lambda ctx, *_: ShotPlan(
                0.0, 20.0, False, ctx.enemies[0], 0, 10.0
            )),
            patch.object(bot, "AimFeedback", side_effect=capture_feedback),
            patch.object(bot.select, "select", side_effect=cancel_before_send),
        ):
            harness.send(packet(1, 1) + position(1, 0, 0) + position(2, 100, 0))
            harness.send(packet(9, 0, struct.pack("<I", 32)))
            while True:
                line = harness._read_line()
                if line == b"u\n":
                    harness.send(packet(8, 1, struct.pack("<d", 100.0)))
                elif line.startswith((b"n ", b"v ")):
                    continue
                else:
                    float(line)
                    break

        self.assertTrue(injected_update)
        self.assertEqual(len(feedback_instances), 1)
        self.assertEqual(len(feedback_instances[0].recent_trajectories()), 1)
