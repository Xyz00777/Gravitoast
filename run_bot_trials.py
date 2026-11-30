#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///

# ─── How to run ───
# 1. Install uv, Nix, and Xvfb.
# 2. Run both variants with 30-second test rounds:
#      uv run run_bot_trials.py /path/to/NewtonWars
# 3. Choose one variant or adjust trial speed:
#      uv run run_bot_trials.py /path/to/NewtonWars --variant hidden --duration 45
# ──────────────────

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import assert_never

from trial_process import LoggedProcess, launch, monitor
from shot_telemetry import parse_shot_events
from shot_validation import parse_planet_events, validate_shot_artifacts
from trial_errors import TestServerAnchorError
from trial_scores import parse_score_totals
from test_server_build import build_test_server
from trial_accuracy import accuracy_for_player
from trial_types import BotOutcome, TrialConfig, TrialOutcome, Variant


def prepare_test_server(source: Path, destination: Path, bonus_frames: int) -> None:
    """Copy NewtonWars and add test-only score/planet telemetry and faster bonuses."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".git", "nw", "*.o", ".codegraph", ".omo", "*.sock"))
    simulation = destination / "simulation.c"
    with simulation.open(encoding="utf-8") as source_file:
        code = source_file.read()
    score_line = "player[p].kills+=player[p2].extrapoints + 1;"
    score_probe = (
        "int awarded = player[p2].extrapoints + 1;\n"
        "      player[p].kills += awarded;\n"
        '      bottest_event(); printf("BOTTEST_SCORE %llu %llu %llu %s %llu %llu %d %d %d %s %s\\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, s->bottest_kind ? "primary" : "debris", (unsigned long long)s->bottest_id, (unsigned long long)s->bottest_debris_id, p, p2, awarded, player[p].name, player[p2].name);'
    )
    bonus_line = "p->extrapoints = p->framesalive/1024;"
    planet_line = 'printf("pmin: %.2lf pmax: %.2lf (%d tries)\\n", pmin, pmax, tries);'
    if code.count(score_line) != 1 or code.count(bonus_line) != 1 or code.count(planet_line) != 1:
        raise TestServerAnchorError("upstream simulation.c did not match the expected test instrumentation points")
    code = code.replace(score_line, score_probe)
    code = code.replace(bonus_line, f"p->extrapoints = p->framesalive/{bonus_frames};")
    code = code.replace(
        planet_line,
        planet_line
        + '\n    if(getenv("BOTTEST_TRACE") && atoi(getenv("BOTTEST_TRACE")) == 1) for(int i = 0; i < conf.numPlanets; ++i) '
        'printf("BOTTEST_PLANET %d %.2lf %.2lf %.2lf %.2lf\\n", bottest_round, planet[i].position.x, planet[i].position.y, planet[i].radius, planet[i].mass);',
    )
    instrumentation = r'''
static unsigned long long bottest_next_debris_id = 0, bottest_sequence = 0;
static unsigned long long bottest_tick = 0;
static int bottest_round = 1, bottest_substep = 0;
static const char* bottest_terminal_reason = "player";
static void bottest_event(void) { ++bottest_sequence; }
static void bottest_record_terminal(SimShot* s, const char* reason)
{
   if(s->bottest_id && !s->bottest_terminal)
   {
      s->bottest_terminal = 1; s->bottest_path_pending = 1; s->bottest_terminal_tick = bottest_tick;
      s->bottest_terminal_type = (strcmp(reason, "planet") == 0) ? 2 : ((strcmp(reason, "player") == 0) ? 1 : 3);
      bottest_event(); printf("BOTTEST_SHOT_END %llu %llu %llu %llu %s %d\n", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, (unsigned long long)bottest_round, reason, s->length + 1);
   }
}
'''
    code = code.replace("static void initPlanets(void)", instrumentation + "\nstatic void initPlanets(void)", 1)
    code = code.replace("static void playerHit(SimShot* s, int p, int p2)\n{", """static void playerHit(SimShot* s, int p, int p2)
{
   if(s->bottest_kind == 1 && s->bottest_id)
   {
      const unsigned long long hit_shot_id = s->bottest_id;
      const unsigned long long hit_round = (unsigned long long)bottest_round;
      const int hit_prefix = s->bottest_prefix;
      const double victim_x = player[p2].position.x, victim_y = player[p2].position.y;
      bottest_record_terminal(s, "player");
      bottest_event(); printf("BOTTEST_SHOT_HIT %llu %llu %llu %llu %d %d %d %d %.9g %.9g %d\\n", bottest_sequence, bottest_tick, hit_shot_id, hit_round, p, p2, p == p2, hit_prefix, victim_x, victim_y, bottest_substep);
   }
   else if(s->bottest_kind == 0 && s->bottest_debris_id)
   {
      bottest_event(); printf("BOTTEST_DEBRIS_HIT %llu %llu %llu %llu %d %d %d\\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, s->bottest_debris_id, p, p2, p == p2);
   }""", 1)
    code = code.replace("   m->position = p->position;", """   if(s->bottest_id && m->live && !s->bottest_terminal)
   {
      bottest_event(); printf("BOTTEST_SHOT_CENSOR %llu %llu %llu %llu slot_reuse\\n", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, (unsigned long long)bottest_round);
   }
      s->bottest_id = s->shotId; s->bottest_debris_id = 0; s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_kind = 1;
   s->bottest_prefix = 1;
   m->position = p->position;""", 1)
    code = code.replace("   s->velocity = p->velocity;", """   s->velocity = p->velocity;
    bottest_event(); printf("BOTTEST_SHOT_LAUNCH %llu %llu %llu %d %d %d %.9g %.9g %.9g %.9g %s primary\\n", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, pl, p->currentShot, bottest_round, s->angle, s->velocity, m->position.x, m->position.y, p->name);""", 1)
    if code.count("s->velocity = conf.debrisSpeed;") != 1:
        raise TestServerAnchorError("unsupported upstream debris velocity initialization")
    code = code.replace("s->velocity = conf.debrisSpeed;", """s->velocity = conf.debrisSpeed;
       s->bottest_id = 0; s->bottest_kind = 0; s->bottest_debris_id = ++bottest_next_debris_id;
       s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_terminal_tick = 0; s->bottest_terminal_type = 0; s->bottest_prefix = 0;
       bottest_event(); printf("BOTTEST_DEBRIS_LAUNCH %llu %llu %llu %llu %d %d\\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, s->bottest_debris_id, pl, p->currentShot);""", 1)
    code = code.replace("         s->missile.live = 0;\n         s->length = 0;", "         s->missile.live = 0;\n         s->bottest_id = 0; s->bottest_debris_id = 0; s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_kind = 0; s->bottest_prefix = 0; s->bottest_terminal_tick = 0; s->bottest_terminal_type = 0;\n         s->length = 0;", 1)
    code = code.replace("static void missileEnd(SimShot* s)\n{\n   s->missile.live = 0;", "static void missileEnd(SimShot* s)\n{\n   bottest_record_terminal(s, bottest_terminal_reason);\n   s->missile.live = 0;", 1)
    code = code.replace("      for(sh = 0; sh < conf.numShots; ++sh)\n      {\n         SimShot* s = &(p->shot[sh]);\n         SimMissile* m = &(s->missile);", """      for(sh = 0; sh < conf.numShots; ++sh)
      {
         SimShot* s = &(p->shot[sh]);
         SimMissile* m = &(s->missile);
         if(m->live && s->bottest_id) s->bottest_prefix = s->length;
""", 1)
    code = code.replace("            for(j = 0; j < conf.numPlanets; ++j)", "            bottest_substep = i;\n            for(j = 0; j < conf.numPlanets; ++j)", 1)
    if code.count("missileEnd(s);") != 4:
        raise TestServerAnchorError("unsupported upstream missile terminal call count")
    terminal_parts = code.split("missileEnd(s);")
    terminal_reasons = ("player", "planet", "bounds", "trace_cap")
    code = terminal_parts[0]
    for terminal_reason, trailing_source in zip(terminal_reasons, terminal_parts[1:]):
        code += f'bottest_terminal_reason = "{terminal_reason}"; missileEnd(s);' + trailing_source
    code = code.replace("   s->dot[s->length++] = d2f(s->missile.position);", """   s->dot[s->length++] = d2f(s->missile.position);
     if(s->bottest_path_pending)
     {
        if(s->bottest_id && getenv("BOTTEST_TRACE") && atoi(getenv("BOTTEST_TRACE")) == 1)
           for(int k = 0; k < s->length; ++k) { bottest_event(); printf("BOTTEST_SHOT_DOT %llu %llu %llu %llu %.9g %.9g\\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, (unsigned long long)s->bottest_id, s->dot[k].x, s->dot[k].y); }
        s->bottest_path_pending = 0;
     }""", 1)
    code = code.replace("void stepSimulation(void)\n{\n   int pl;", "void stepSimulation(void)\n{\n   ++bottest_tick;\n   int pl;")
    code = code.replace("         reinitialize();", "         bottest_round++; bottest_event(); printf(\"BOTTEST_ROUND %llu %llu %d\\n\", bottest_sequence, bottest_tick, bottest_round);\n         reinitialize();", 1)
    with simulation.open("w", encoding="utf-8") as source_file:
        source_file.write(code)
    simulation_header = destination / "simulation.h"
    header = simulation_header.read_text(encoding="utf-8")
    header = header.replace("   uint32_t roundId;\n} SimShot;", "   uint32_t roundId;\n   unsigned long long bottest_id;\n   unsigned long long bottest_debris_id;\n   unsigned long long bottest_terminal_tick;\n   int bottest_terminal;\n   int bottest_path_pending;\n   int bottest_terminal_type;\n   int bottest_kind;\n   int bottest_prefix;\n} SimShot;")
    telemetry_anchors = ("BOTTEST_SHOT_LAUNCH", "BOTTEST_SHOT_END", "BOTTEST_SHOT_HIT", "BOTTEST_SHOT_CENSOR", "BOTTEST_SHOT_DOT", "BOTTEST_DEBRIS_LAUNCH", "BOTTEST_DEBRIS_HIT", "BOTTEST_SCORE", "BOTTEST_ROUND")
    if any(code.count(anchor) != 1 for anchor in telemetry_anchors) or header.count("bottest_terminal_tick") != 1:
        raise TestServerAnchorError("upstream simulation lifecycle instrumentation anchors are unsupported")
    simulation_header.write_text(header, encoding="utf-8")
    main_source = destination / "main.c"
    code = main_source.read_text(encoding="utf-8")
    if code.count("srand(time(0));") != 1:
        raise TestServerAnchorError("unsupported upstream random-seed initialization")
    main_source.write_text(code.replace("srand(time(0));", 'srand(atoi(getenv("BOTTEST_SEED")));'), encoding="utf-8")
    network_source = destination / "network.c"
    code = network_source.read_text(encoding="utf-8")
    if code.count('#define PORT "3490"') != 1:
        raise TestServerAnchorError("unsupported upstream listening-port definition")
    network_source.write_text(code.replace('#define PORT "3490"', '#define PORT getenv("BOTTEST_PORT")'), encoding="utf-8")


def run_trial(config: TrialConfig, test_server: Path) -> TrialOutcome:
    log_directory = config.output_directory.resolve() / config.variant.value
    log_directory.mkdir(parents=True)
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    capture = config.min_slingshots > 0 or os.environ.get("NW_REPLAY_CAPTURE") == "1"
    environment = os.environ | {"BOTTEST_SEED": str(config.seed), "BOTTEST_PORT": str(port), "BOTTEST_CWD": str(test_server), "BOTTEST_TRACE": "1" if capture else "0"}
    with ExitStack() as cleanup:
        display_path = log_directory / "display.txt"
        with display_path.open("w", encoding="utf-8") as display_file:
            display = subprocess.Popen(
                ["Xvfb", "-displayfd", str(display_file.fileno()), "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
                pass_fds=(display_file.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True,
            )
        display_child = LoggedProcess(display, display_path)
        cleanup.callback(display_child.stop)
        display_child.wait_ready("\n")
        environment["DISPLAY"] = f":{display_path.read_text().strip()}"
        match config.variant:
            case Variant.HIDDEN:
                send_planets = "0"
            case Variant.INFORMED:
                send_planets = "1"
            case unreachable:
                assert_never(unreachable)
        server_command = [
            "stdbuf", "-oL", str(test_server / "nw"), "players", str(config.bot_count),
            "roundtime", str(config.round_time),
        ]
        if abs(config.rate - 100.0) >= 1e-9:
            server_command.extend(["rate", f"{config.rate:g}"])
        server_command.extend([
            "limit", f"{config.energy_limit:g}",
            "sendplanets", send_planets, "fastmode", "0", "throttle", str(config.throttle_ms),
            "extrapoints", "oldest",
        ])
        server = launch(server_command, log_directory / "server.log", environment)
        cleanup.callback(server.stop)
        server.wait_ready("waiting for connections")
        bots = []
        print(f"{config.variant.value}: {config.bot_count} isolated bots, seed={config.seed}; logs={log_directory}", flush=True)
        for index in range(config.bot_count):
            name = f"TrialBot{index + 1:02}"
            bot_cmd = [sys.executable, str(config.bot_script), "127.0.0.1", "--port", str(port), "--name", name]
            if config.active_bot_count is not None and index >= config.active_bot_count:
                bot_cmd.append("--dummy")
            if config.min_slingshots > 0:
                bot_cmd.extend(["--min-slingshots", str(config.min_slingshots)])
            child = launch(
                bot_cmd,
                log_directory / f"{name}.log", environment,
            )
            cleanup.callback(child.stop)
            bots.append((name, child))
        early_exits = monitor((server, *(child for _, child in bots)), config.duration)
    outputs = tuple((name, child.text()) for name, child in bots)
    server_output = server.text()
    shots, shot_summary = parse_shot_events(server_output, capture)
    validate_shot_artifacts(shots, shot_summary)
    planets = parse_planet_events(server_output, capture)
    if capture:
        with (log_directory / "planets.jsonl").open("w", encoding="utf-8") as planet_file:
            for planet in planets:
                planet_file.write(json.dumps(asdict(planet), separators=(",", ":")) + "\n")
    with (log_directory / "shots.jsonl").open("w", encoding="utf-8") as shot_file:
        for shot in shots:
            shot_file.write(json.dumps(asdict(shot), separators=(",", ":")) + "\n")
    score_totals = parse_score_totals(server_output)
    bot_outcomes: list[BotOutcome] = []
    for name, output in outputs:
        score = score_totals.for_player(name)
        accuracy = accuracy_for_player(shots, output, name)
        speed_angles = re.findall(r"aiming with .* at speed=([0-9.]+), angle=([-0-9.]+)", output)
        speeds = tuple(float(speed) for speed, _ in speed_angles)
        angles = tuple(float(angle) for _, angle in speed_angles)
        accepted_shots = output.count("shot accepted:")
        planning_ms = tuple(float(value) for value in re.findall(r"planning_ms=([0-9.]+)", output))
        total_aim_ms = tuple(float(value) for value in re.findall(r"total_aim_ms=([0-9.]+)", output))
        progress = re.findall(r"learning progress: (\d+) paths, \d+ samples, \d+ cells, (\d+) regions", output)
        paths = int(progress[-1][0]) if progress else output.count("observed player")
        planet_regions = int(progress[-1][1]) if progress else output.count("possible planet region")
        bot_outcomes.append(
            BotOutcome(
                name,
                score.points,
                score.kills,
                score.deaths,
                output.count("aiming with"),
                min(speeds, default=0.0),
                max(speeds, default=0.0),
                min(angles, default=0.0),
                max(angles, default=0.0),
                paths,
                planet_regions,
                output.count("Traceback"),
                output.count("reset learned"),
                accepted_shots,
                output.count("feedback correction:"),
                accuracy.planned_shots,
                accuracy.resolved_shots,
                accuracy.intended_hits,
                accuracy.other_opponent_hits,
                accuracy.intended_hit_rate,
                score.kills / accepted_shots if accepted_shots else None,
                score.kills * 60.0 / config.duration,
                sum(planning_ms) / len(planning_ms) if planning_ms else None,
                max(planning_ms) if planning_ms else None,
                sum(total_aim_ms) / len(total_aim_ms) if total_aim_ms else None,
                max(total_aim_ms) if total_aim_ms else None,
            )
        )
    outcomes = tuple(bot_outcomes)
    layout_count = (
        server_output.count("BOTTEST_PLANET") // 24
        if config.min_slingshots > 0
        else server_output.count("pmin:")
    )
    return TrialOutcome(config.variant, outcomes, layout_count, early_exits, shot_summary)


def main() -> int:
    from trial_cli import main as run_cli

    return run_cli()


if __name__ == "__main__":
    raise SystemExit(main())
