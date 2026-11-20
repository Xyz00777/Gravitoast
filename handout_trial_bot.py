# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
# ─── How to run ───
# uv run handout_trial_bot.py HOST --port 3490 --name TrialBot02 --dummy
# ──────────────────

"""Trial entrypoint: one active handout bot and passive dummy opponents."""

from __future__ import annotations

import os
import sys
from typing import Final

import newtonwars_bot

REAL_BOT_NAME_ENV: Final = "NW_REAL_BOT"
DEFAULT_REAL_BOT: Final = "TrialBot01"


def main() -> None:
    """Forward to the main bot, making every non-real player passive."""
    arguments = list(sys.argv[1:])
    name_index = arguments.index("--name") + 1 if "--name" in arguments else None
    name = arguments[name_index] if name_index is not None and name_index < len(arguments) else None
    real_name = os.environ.get(REAL_BOT_NAME_ENV, DEFAULT_REAL_BOT)
    if name != real_name:
        arguments.append("--dummy")
    sys.argv = [sys.argv[0], *arguments]
    newtonwars_bot.main()


if __name__ == "__main__":
    main()
