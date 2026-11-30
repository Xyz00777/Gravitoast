from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Final

SHOT_BEGIN_V10: Final = struct.Struct("<ddQI")
SHOT_FIN_V10: Final = struct.Struct("<ddIQI")
BOT_CONFIG_V10: Final = struct.Struct("<dddIIIIId")
ROUND_V10: Final = struct.Struct("<I")
PROTOCOL_VERSION: Final = 10

DEFAULT_BATTLEFIELD_WIDTH: Final = math.sqrt(2_000_000.0 * 16.0 / 9.0)
DEFAULT_BATTLEFIELD_HEIGHT: Final = math.sqrt(2_000_000.0 * 9.0 / 16.0)


@dataclass(frozen=True, slots=True)
class ServerConfig:
    battlefield_width: float
    battlefield_height: float
    player_radius: float
    margin: int
    segment_steps: int
    max_segments: int
    shot_slots: int
    planet_count: int
    debris_speed: float

    @property
    def supports_exact_planning(self) -> bool:
        return (
            math.isclose(self.battlefield_width, DEFAULT_BATTLEFIELD_WIDTH, abs_tol=1e-6)
            and math.isclose(self.battlefield_height, DEFAULT_BATTLEFIELD_HEIGHT, abs_tol=1e-6)
            and self.player_radius == 4.0
            and self.margin == 500
            and self.segment_steps == 25
            and self.max_segments == 2000
            and self.shot_slots == 16
            and 1 <= self.planet_count <= 64
            and math.isfinite(self.debris_speed)
            and self.debris_speed >= 0.0
        )
