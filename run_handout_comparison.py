# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
# ─── How to run ───
# uv run run_handout_comparison.py --server ../NewtonWars --root trial-results/handout-comparison
# ──────────────────

"""Run the 300-second handout comparison matrix sequentially."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import Final, assert_never


@unique
class AlgorithmMode(StrEnum):
    CURRENT = "current"
    HANDOUT = "handout"
    COMBINED = "combined"


@unique
class Configuration(StrEnum):
    VISIBLE = "visible"
    HIDDEN = "hidden"
    SLINGSHOT_1 = "slingshot-1"
    SLINGSHOT_2 = "slingshot-2"
    SLINGSHOT_3 = "slingshot-3"


@dataclass(frozen=True, slots=True)
class RunSpec:
    mode: AlgorithmMode
    config: Configuration
    variant: str
    min_slingshots: int


CONFIGS: Final = (
    RunSpec(AlgorithmMode.CURRENT, Configuration.VISIBLE, "informed", 0),
    RunSpec(AlgorithmMode.CURRENT, Configuration.HIDDEN, "hidden", 0),
    RunSpec(AlgorithmMode.CURRENT, Configuration.SLINGSHOT_1, "informed", 1),
    RunSpec(AlgorithmMode.CURRENT, Configuration.SLINGSHOT_2, "informed", 2),
    RunSpec(AlgorithmMode.CURRENT, Configuration.SLINGSHOT_3, "informed", 3),
    RunSpec(AlgorithmMode.HANDOUT, Configuration.VISIBLE, "informed", 0),
    RunSpec(AlgorithmMode.HANDOUT, Configuration.HIDDEN, "hidden", 0),
    RunSpec(AlgorithmMode.HANDOUT, Configuration.SLINGSHOT_1, "informed", 1),
    RunSpec(AlgorithmMode.HANDOUT, Configuration.SLINGSHOT_2, "informed", 2),
    RunSpec(AlgorithmMode.HANDOUT, Configuration.SLINGSHOT_3, "informed", 3),
    RunSpec(AlgorithmMode.COMBINED, Configuration.VISIBLE, "informed", 0),
    RunSpec(AlgorithmMode.COMBINED, Configuration.HIDDEN, "hidden", 0),
    RunSpec(AlgorithmMode.COMBINED, Configuration.SLINGSHOT_1, "informed", 1),
    RunSpec(AlgorithmMode.COMBINED, Configuration.SLINGSHOT_2, "informed", 2),
    RunSpec(AlgorithmMode.COMBINED, Configuration.SLINGSHOT_3, "informed", 3),
)


def bot_environment(mode: AlgorithmMode) -> dict[str, str]:
    match mode:
        case AlgorithmMode.CURRENT:
            return {"NW_HANDOUT_MODE": "off"}
        case AlgorithmMode.HANDOUT:
            return {"NW_HANDOUT_MODE": "handout", "NW_HANDOUT_SPAWN": "1"}
        case AlgorithmMode.COMBINED:
            return {"NW_HANDOUT_MODE": "combined", "NW_HANDOUT_SPAWN": "1"}
        case unreachable:
            assert_never(unreachable)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="unmodified NewtonWars source checkout")
    parser.add_argument("--root", type=Path, required=True, help="new output root for the 15 runs")
    args = parser.parse_args()
    server = args.server.resolve()
    root = args.root.resolve()
    if not server.is_dir():
        parser.error(f"server source directory does not exist: {server}")
    root.mkdir(parents=True, exist_ok=True)
    repository = Path(__file__).resolve().parent
    failures: list[str] = []
    for index, spec in enumerate(CONFIGS, start=1):
        output = root / f"{spec.mode.value}-{spec.config.value}"
        if output.exists():
            print(f"[{index:02d}/{len(CONFIGS):02d}] SKIP existing {spec.mode.value} {spec.config.value}", flush=True)
            continue
        command = [
            sys.executable,
            str(repository / "run_bot_trials.py"),
            str(server),
            "--variant",
            spec.variant,
            "--bot-script",
            str(repository / "handout_trial_bot.py"),
            "--bots",
            "8",
            "--duration",
            "300",
            "--round-time",
            "30",
            "--rate",
            "100",
            "--limit",
            "200",
            "--throttle-ms",
            "5",
            "--bonus-frames",
            "64",
            "--seed",
            "42",
            "--min-slingshots",
            str(spec.min_slingshots),
            "--output-dir",
            str(output),
        ]
        environment = os.environ | bot_environment(spec.mode)
        print(f"[{index:02d}/{len(CONFIGS):02d}] {spec.mode.value} {spec.config.value}", flush=True)
        result = subprocess.run(command, cwd=repository, env=environment, check=False)
        if result.returncode != 0:
            failures.append(f"{spec.mode.value}-{spec.config.value} (exit {result.returncode})")
            print(f"FAILED but continuing: {failures[-1]}", flush=True)
    print(f"processed all {len(CONFIGS)} runs: {root}", flush=True)
    if failures:
        print(f"failed runs: {', '.join(failures)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
