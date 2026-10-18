"""File-backed child-process supervision for long-running bot trials."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class LoggedProcess:
    process: subprocess.Popen[str]
    log_path: Path

    def text(self) -> str:
        return self.log_path.read_text(encoding="utf-8", errors="replace")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)

    def wait_ready(self, marker: str) -> None:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if marker in self.text():
                return
            if self.process.poll() is not None:
                raise RuntimeError(f"child exited before readiness; see {self.log_path}")
            time.sleep(0.05)
        raise TimeoutError(f"child readiness timed out; see {self.log_path}")


def launch(command: list[str], log_path: Path, environment: dict[str, str]) -> LoggedProcess:
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT,
            text=True, cwd=environment.get("BOTTEST_CWD"),
        )
    return LoggedProcess(process, log_path)


def monitor(children: tuple[LoggedProcess, ...], duration: float) -> tuple[str, ...]:
    deadline = time.monotonic() + duration
    next_progress = time.monotonic()
    while time.monotonic() < deadline:
        exited = tuple(child.log_path.stem for child in children if child.process.poll() is not None)
        if exited:
            print(f"trial failed: early exits {', '.join(exited)}", flush=True)
            return exited
        if time.monotonic() >= next_progress:
            remaining = max(0.0, deadline - time.monotonic())
            confirmed = sum(child.text().count("shot accepted:") for child in children)
            print(f"  running: {remaining:.0f}s remaining; {len(children)} processes alive; {confirmed} confirmed shots", flush=True)
            next_progress = time.monotonic() + 10.0
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
    return tuple(child.log_path.stem for child in children if child.process.poll() is not None)
