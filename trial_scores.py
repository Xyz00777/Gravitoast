from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PlayerScore:
    name: str
    points: int
    kills: int
    deaths: int


@dataclass(frozen=True, slots=True)
class ScoreTotals:
    players: tuple[PlayerScore, ...]

    def for_player(self, name: str) -> PlayerScore:
        return next((player for player in self.players if player.name == name), PlayerScore(name, 0, 0, 0))


def parse_score_totals(server_output: str) -> ScoreTotals:
    totals: dict[str, list[int]] = {}
    pattern = re.compile(r"BOTTEST_SCORE \d+ \d+ \d+ \S+ \d+ \d+ \d+ \d+ (\d+) (\S+) (\S+)")
    for match in pattern.finditer(server_output):
        award, name, victim = int(match.group(1)), match.group(2), match.group(3)
        stats = totals.setdefault(name, [0, 0, 0])
        stats[0] += award
        stats[1] += 1
        victim_stats = totals.setdefault(victim, [0, 0, 0])
        victim_stats[2] += 1
    return ScoreTotals(tuple(PlayerScore(name, *stats) for name, stats in sorted(totals.items())))
