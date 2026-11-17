from __future__ import annotations

import subprocess
from pathlib import Path


def build_test_server(source: Path) -> None:
    build = "gcc -O2 -Wall -Wextra -o nw -DTARGET_GLUT color.c config.c display.c main.c network.c simulation.c vector.c -lGL -lGLU -lglut -lm"
    subprocess.run(["nix-shell", "-p", "gcc", "freeglut", "libGL", "libGLU", "--run", build], cwd=source, check=True)
