# NewtonWars Bot (Pure Rust Edition)

A high-performance, zero-dependency, multithreaded NewtonWars bot written in pure Rust (`std` only).

## Overview

The bot connects to a NewtonWars TCP server (Protocol v9 compatible, with optional v10 support), predicts and refines trajectories using persistent worker-thread ensembles, learns hidden planet gravity fields in real time from observed flight traces, and runs local closed-loop miss correction.

### Key Architecture & Parallelism

- **Zero External Crates (`std` only)**: Builds offline cleanly with no third-party dependencies (`Cargo.toml` defines only the library and binaries).
- **Persistent Worker Thread Pool (`src/thread_pool.rs`)**: Sizes itself from the CPU parallelism available to the process at startup. It leaves one logical CPU's worth of headroom on systems with fewer than eight available, or two otherwise, and always uses at least one worker. Override via `--threads N` or `NW_THREADS=N`. Simultaneous batches share available workers in round-robin chunks; nested pool calls run inline.
- **Parallel Physics Ensembles (`src/strategy.rs`)**:
  - Parallel precomputed 2D acceleration grids (`InformedGrid` `290×208` and `HiddenGrid` `145×104`) shared via `Arc`.
  - Multi-threaded full-circle angle sweeps, multi-stage trajectory brackets, limb-clearance probes, and `dt = 0.04` Verlet wire-precision verification across all worker threads.
- **Parallel Gravity Field Inference (`src/gravity.rs`, `src/trajectory_fit.rs`)**:
  - Parallel 2D matched-filter planet discovery (`24`-unit grid) combined with periapsis triangulation, impact clustering, Levenberg–Marquardt joint optimization, and multi-scale trajectory fitting.
- **Closed-Loop Miss Correction (`src/aim_feedback.rs`)**:
  - Parallelized local probe sweeps around failed or grazed angles, secant/regula-falsi bracketing, and calibrated local sensitivity steps.
- **Interactive Live Visualizer (`src/visualizer.rs`)**:
  - Built-in multi-threaded HTTP server (`--visualize`) and standalone HTML exporter (`--export-viz`).

## Building

```bash
cargo build --release
```

On NixOS (or if `cargo`/`rustc`/`gcc` are provided via Nix):

```bash
nix-shell -p cargo rustc gcc --run "cargo build --release"
```

All binaries are placed in `target/release/`:

- `newtonwars_bot` — main combat/learning bot
- `round_audit_bot` — round-reset invariant auditor wrapping the main bot
- `handout_trial_bot` — single-active-bot / dummy-opponent trial wrapper
- `run_bot_trials` — automated local Xvfb + instrumented NewtonWars trial harness
- `run_handout_comparison` — 15-run comparison matrix runner
- `handout_scorecard` — CSV/Markdown aggregator over comparison runs
- `server_check` — server connectivity and planet-broadcast probe

## Usage

### Running the Bot

```bash
./target/release/newtonwars_bot HOST [--port 3490] [OPTIONS]
```

Common options:

- `--mode auto|informed|search`: planning strategy (`auto` uses known planets when sent, otherwise falls back to learned hidden-field planning; `search` always uses hidden-field learning)
- `--name NAME`: player name (max 15 ASCII chars)
- `--threads N`: override worker thread pool size
- `--min-slingshots X` (`--slingshots X`): require at least `X` slingshot flybys around planets before hitting an opponent
- `--min-shot-interval SECONDS`: optional minimum seconds between shots (`0.0` default on both loopback and remote, letting the byte bucket pace bursts)
- `--action-byte-rate BYTES_PER_SEC`: optional outgoing byte-bucket refill rate (`0` disables throttling; `--remote-byte-rate` is an alias). Defaults to unlimited on server-exempt loopback (`127.0.0.1`, `::ffff:127.0.0.1`, `::1`) and `18.0` bytes/s remotely (90% of nominal 60 Hz `20.0` bytes/s), and automatically clamps `refill_rate` downward to `0.90 * (sim_hz / 3.0)` if measured server tick rate drops below nominal 60 Hz. Set a lower rate if the server operator requires it.
- `--animate-name`, `--name-animation PRESET`, `--name-animation-frames FRAMES`, `--name-animation-interval SECONDS`: animated player name presets (`spinner`, `marquee`, `typewriter`, `scanner`, `bounce`, `glitch`)
- `--dummy`: passive target mode (connects and drains packets without planning or firing)
- `--hidden-planner`: run the hidden planner even when authoritative planet records are provided
- `--debug-level off|info|debug|trace`: single verbosity option (env `NW_DEBUG_LEVEL`; legacy `--debug`, `--debug-fire`, `NW_DEBUG_FIRE=1`, `NW_DEBUG=1` still work and map onto it):
  - `info`: once-per-second `fire debug:` line with the most recent firing reason, reason age, energy, in-flight count, and byte budget.
  - `debug`: also writes per-shot diagnostics to `nwbot-debug-NAME-PID.log` and records every firing-gate reason (`planner_no_candidate`, `wire_unverified`, `speed_gate`, `insufficient_energy`, `round_pending`, `intermission`, `ring_guard`, `history_guard`, `peer_claim`, `concurrency_cap`, `await_ack`, `no_unengaged_opponent`, `poll_budget`, `shot_fired`).
  - `trace`: also prints `fire gate:` lines when a firing gate blocks and includes `hist`, `ring`, `unengaged`, and `locks` in the `fire debug:` line.
- `--visualize`, `--visualize-port PORT`, `--export-viz PATH`: interactive tactical browser visualizer
- `--audit-resets`: enforce clean state snapshots across round boundaries
- `--spawn-zones`: emit opt-in spawn-zone classification telemetry (`NW_SPAWN_ZONES`, `NW_SPAWN_ZONE`, `NW_SPAWN_ZONE_LIFE`) when planet geometry is known
- `--spawn-zone-self-kill`: opt-in spawn-zone reroll using a fast low-energy uphill self-kill (implies `--spawn-zones`; defaults to `after-shot` mode)
- `--spawn-zone-self-kill-mode off|immediate|after-shot`: select spawn-zone self-kill policy (`after-shot` fires a lethal combat shot first on `kill_self` spawns before rerolling; `immediate` rerolls pre-shot on the worst tail spawns)

In hidden mode, mid-game direct-angle search and subcell planet discovery run by default. The bot estimates energy locally between `OwnEnergy` reports (learning the server's regen rate, subtracting launched shot speeds, and capping at 200), and resyncs with `u` polls at most once every 2 seconds (0.75 seconds below 25 energy remotely, 0.2 seconds on loopback) when `POLL_RESERVE` budget allows. The `bot telemetry:` log reports in-game energy separately from outgoing network activity: bytes, writes, and command lines since the last sample, plus the remaining byte budget (`remaining_budget`) and live bucket refill rate (`refill_rate`, with `refill_cap` shown when clamped or explicitly configured). Set `NW_PERIODIC_TELEMETRY=0` to suppress this periodic line; it is enabled by default, and `fire debug:` remains controlled separately by `--debug-level`. The byte budget is a client-side token bucket (`400` B initial / `440` B cap with `64` B reserve), staying inside the stock server's `512` B token bucket (`+1` B per 3 ticks). See [`docs/rate-limit-findings.md`](docs/rate-limit-findings.md) for the full server comparison and tuning guide.

Volley size is automatic: available energy and targets determine how many shots to plan, with two slots of headroom in the server's 16-slot shot ring. Launches still go through the byte limiter and launch acknowledgment checks.

Hidden prefetch retains one shortlist per eligible live target instead of stopping at a fixed total. Only a few searches run concurrently; ready plans are ranked by target priority, flight time and energy cost, then checked against the live gravity model before use.

In hidden games with multiple opponents and no required slingshots, the bot looks for a short, cheaper shot before spending most of its energy on a cached plan. Once it has located at least 20 planets and has less than 35 energy, it can favor an 8–12 speed shot arriving within 42 frames even if another player recently fired elsewhere. A predicted race for that target still favors a fast opener. The direct search checks the final angle and its neighbors against all eligible opponents at the server’s simulation step.

The main CLI retries transient connection errors up to three times: after `1`, `2`, and `4` seconds on loopback (`127.0.0.1`, `::ffff:127.0.0.1`, `::1`), and on remote hosts waiting at least the server's `600`-tick per-IP `block_list` cooldown (`11` seconds initially, escalating to `22` and `44` seconds capped at `60` seconds across consecutive retries, or `(600 / sim_hz).ceil() + 1.5` seconds when the prior session observed `sim_hz`) from the previous connection attempt so `block_list` expires without resetting. Each retry starts a fresh session at the same configured rate. Stock servers do not report why they closed the connection, so the bot does not treat a disconnect as a confirmed rate-limit kick or tune the rate from reconnects. Round audits do not retry.

### Running Local Automated Trials

Requires `Xvfb`, `stdbuf`, and `nix-shell` (`gcc`, `freeglut`, `libGL`, `libGLU`) to compile an instrumented temporary copy of the NewtonWars server:

```bash
./target/release/run_bot_trials /path/to/NewtonWars --variant both --bots 4 --duration 30 --round-time 15 --seed 42
```

Multi-slingshot trials:

```bash
./target/release/run_bot_trials /path/to/NewtonWars --variant informed --bots 4 --min-slingshots 2 --duration 30 --round-time 30 --seed 42
```

Round-isolation audit trials:

```bash
./target/release/run_bot_trials /path/to/NewtonWars --variant both --bots 4 --duration 35 --round-time 10 --seed 42 --bot-script ./target/release/round_audit_bot
```

## Running Tests

```bash
cargo test --release
```
