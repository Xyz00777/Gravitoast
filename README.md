# NewtonWars bot

Run a bot against an existing server:

```bash
uv run newtonwars_bot.py HOST --port 3490 --name NewtonBot
```

To require the bot to slingshot around a minimum of `X` planets before it is allowed to hit another player, pass `--min-slingshots X` (or `--slingshots X`):

```bash
uv run newtonwars_bot.py HOST --port 3490 --name NewtonBot --min-slingshots 2
```

`--mode auto` uses the planet records if the server enables `sendplanets 1`.
`--mode search` deliberately ignores those records and learns a gravity field
from public shot-completion paths. Each bot owns its own in-memory observations;
there is no shared bot model or access to the test server's ground-truth logs.

Add `--debug` to mirror verbose per-shot diagnostics into a
`nwbot-debug-NAME-PID.log` file in the working directory: every completed path
(and shot begin) with sample counts, rejected high-acceleration samples, and
learning totals; every own-shot feedback gate decision with a skip reason,
including why an own-shot trace was unusable (too short, origin mismatch, or
closest approach too far off the target plane); and planet-region hypotheses.
Stdout then stays limited to shots accepted, aiming decisions, feedback
corrections and measurements, and reset events.

Servers enforce connection byte rate limits (`limit -= nbytes`), with remote
connections replenishing bytes slowly. `--min-shot-interval SECONDS` sets the
minimum delay between shot launches. When omitted, the bot does not add a delay
on loopback (`127.0.0.1` / `::1`); remote hosts default to 0.3 s to reduce
rate-limit disconnections (`server closed the connection` / `Connection reset by peer`).
Pass `--min-shot-interval 0` to disable the delay explicitly, or choose a larger
interval for especially constrained remote connections.

Add `--name-animation PRESET` to animate the player name on the game display.
Presets are `spinner`, `marquee`, `typewriter`, `scanner`, `bounce`, and
`glitch`; `--animate-name` is shorthand for `spinner`, and
`--name-animation-frames "one|two|three"` supplies a custom sequence. Every
frame is limited to 15 printable ASCII characters, matching the server's name
field. Frames default to 0.2 s apart on loopback and 1.0 s apart for remote
servers to stay within the server's connection rate limit; override with
`--name-animation-interval SECONDS`. Leave animation off for recorded trials
because `run_bot_trials.py` attributes scores by player name.

Both modes choose affordable speed/angle pairs. Informed aiming screens all reported
opponents with a full-circle 10-degree sweep plus each opponent's direct bearing
and nearby angles. Segment-distance screening avoids skipping players between
coarse samples. Up to three target-diverse candidates are refined against their
selected opponents using the upstream 1/25-frame integrator and default player
radius of four units. Refinement checks at most 33 trajectories and stops at the
first predicted hit, keeping planning cost bounded. Fine collision checks use
sampled positions, matching the server rather than treating coarse crossings as
confirmed hits. Every shot plan retains its selected target explicitly.
Hidden-mode prediction is approximate: it uses smoothed curvature observations,
inferred planet obstacles (from converging path-curvature rays and recorded shot impacts),
confidence penalties, multi-target screening across reported opponents, and
obstacle-avoiding exploratory shots that rotate across opponents with tight offsets.
Hidden mode also measures completed own-shot misses against the launch-time
target: completion matching accepts a trace when its launch target and origin
are within one player radius of the planned points instead of requiring exact
equality, and an attempt is skipped when the selected opponent relocated during
the flight. For the same source, target and speed, a damped secant can
compensate for local
model bias once two measurements disagree in a usable direction; the correction is
bounded to two degrees, requires the target to have stayed put during the flight,
does not transfer between different speeds or positions, and is cleared on round
changes. A deterministic replan of an aim that already fired without a hit is
never repeated: it is varied by a bounded probe ladder. Learned-field aiming only
commits once cells are supported by at least twelve observed paths and the planned
trajectory stays above a 0.65 confidence floor; otherwise the bot keeps
exploring. Shots that terminate far short of the target are not treated as lateral misses.
This is a local search, not a guarantee of improvement on sensitive orbital paths.
The coarse planning horizon remains tied to the nearest opponent to limit cost;
it can miss farther targets and useful long orbital trajectories. Default battlefield
bounds and player size are assumed; custom server geometry is not negotiated.

Planet-region reports are hypotheses, not exact recovered planets. Player spawn
locations exclude nearby candidate centers and reduce confidence around uncertain
regions. Local gravity cannot always identify individual planets uniquely.

The server's bot protocol pushes each shot's complete per-frame path once at
shot end, plus launch angle and speed at shot begin; nothing streams mid-flight.
Paths carry one dot per simulation frame, not per physics substep, and truncate
at the 2000-dot trace cap, so very long shots end their trace early; the path
ends contribute no curvature samples. Player positions arrive only on join,
death, and round re-initialization, so planning always uses the latest reported
position and never observes player drift between those events. The bot tracks
every player's completed shot paths in every mode and counts every launch,
exactly as pushed; nothing is polled.

## Repeatable trials

Requires Python 3.13+, Nix with nixpkgs, Xvfb, and `stdbuf`. Supply an unmodified
NewtonWars source checkout, not a prebuilt executable:

```bash
uv run run_bot_trials.py /path/to/NewtonWars --duration 60 --seed 42
```

This runs **eight isolated processes per variant**, first hidden planets and then
informed. It builds a disposable server copy, uses a private ephemeral TCP port
and an Xvfb-assigned display, accelerates energy and bonus-point accrual, and does
not edit the supplied source. `--round-time` defaults to 30 game seconds;
`--duration` is wall-clock seconds **per variant**, not total. Intermission still
uses the upstream 20 game seconds. The seed fixes random initialization, but
process scheduling, joins, and kills can change subsequent random-number use:
these are not fully deterministic or strictly paired gameplay comparisons.

```bash
uv run run_bot_trials.py /path/to/NewtonWars \
  --variant hidden --duration 120 --round-time 30 \
  --seed 42 --output-dir trial-results/hidden-long
```

Progress is printed every ten seconds, including server-confirmed shots.
Every 25 observed traces each bot also prints a compact learning-progress line
(path, sample, cell, region, and launch totals); per-trace detail goes to the
debug log.
The `adjusts` column counts feedback-driven angle changes; raw bot logs include
the measured miss and each correction. Final tables distinguish aim decisions
from confirmed shots. Points and kills are
summed across the trial; they are not just the last round's scoreboard. Test
points use the accelerated bonus rules, not normal production scoring.

Shot-decision logs include the selected target and `planning_ms` (strategy selection
time, excluding feedback correction and network latency). Each bot's JSON summary
also includes `kills_per_shot`, `kills_per_minute`, `mean_planning_ms`, and
`max_planning_ms`. Missing timing data from older bot entrypoints is `null`, not
zero; kills per shot is `null` when no shot was accepted. These are aggregate kill
rates, not measured projectile hit probabilities. Per-minute rates use the full
wall-clock trial duration, including intermissions.

Each run saves `summary.json`, server output, and a separate log for every bot in
an automatically timestamped directory under `trial-results/`. A specified output
directory must be new. The runner fails if a child exits early, a bot crashes, or
any bot has no server-confirmed shots. File-backed logs prevent verbose children
from blocking on unread output pipes. Liveness alone does not prove good tactics;
inspect shots, scores, resets and raw logs together.

### Targeting-update comparison

The pre-change working scripts were preserved as a baseline. Ordinary trials ran
eight bots for 45 seconds per variant, with round time 30, throttle 5 ms, bonus
interval 64, and seeds 42 and 7. Final informed-mode results were:

| Seed | Baseline kills / accepted shots | Updated kills / accepted shots |
| --- | ---: | ---: |
| 42 | 29 / 51 | 44 / 62 |
| 7 | 27 / 42 | 40 / 68 |
| Total | 56 / 93 | 84 / 130 |

This is 50% more kills in these two runs, not a guaranteed production improvement
or a statistically established win-rate advantage. Updated informed planning
averaged 1.56 and 1.65 seconds under eight-process load; maximums were 4.50 and
6.18 seconds. Baseline timing was not recorded. Self-play, process scheduling,
and accelerated scoring limit comparisons; these were not head-to-head matches.

An experimental broader hidden-mode search regressed on both seeds and was
removed. A later hidden-mode comparison of the feedback changes described above
ran against the pre-change baselines (`trial-results/fg-base-*` versus
`trial-results/fg-cand-*`, seeds 42 and 7, plus one 120-second run): informed
mode stayed equal as a control, while the hidden candidate recorded more
corrections but a worse mean miss distance and fewer kills than the baseline in
that 120-second run. The learned-field entry bar was then raised (twelve
observed paths, 0.65 confidence) and exploration now rotates across opponents;
a single 45-second seed-42 run (`trial-results/fg2-cand-42`) recorded 11 hidden
kills from 78 accepted shots, versus 9/77 for the previous candidate and 9/59
for the baseline. A repeat after the tracking changes
(`trial-results/fg3-cand-42`) recorded 7/60. These are single-seed runs under
varying machine load and are not conclusive; multi-seed trials are still
needed before claiming a hidden-mode gain.

### Performance and accuracy enhancements

To address planning latency, exploration stagnation, and hidden-planet obstacle avoidance:
1. **Refinement integration fix**: Fixed a missing `dt` factor on vertical velocity (`ny = y + vy * dt + 0.5 * ay * dt * dt`) during substepped refinement (`timestep = 0.5`), resolving trajectory distortion and allowing sub-radius hits to exit early.
2. **Selective cache invalidation**: Rather than wiping the smoothed acceleration cache on every observed shot path, `observe_path` selectively evicts only grid cells within the influence kernel of touched cells.
3. **Cell precomputation**: `AccelerationCell` caches running averages and consistency directly upon `add()`, eliminating property and math re-computation during candidate screening.
4. **Impact extrapolation & planet detection**: Terminating shots inside the arena extrapolate the planet center 20 units deeper along the incoming velocity vector with radius 40.0. Ray-intersection thresholds were tuned (`intersections >= 2 and len(paths) >= 2`, `|denominator| >= 0.05`), allowing planets to be detected after just two curving trajectories.
5. **Feedback & exploration rotation**: `ATTEMPT_MEMORY` expanded to 16 so probe sequences (`+2°, -2°, +4°, -4°, +7°, -7°, +10°, -10°`) do not discard the failed base angle prematurely, and exploration cyclically rotates offsets across targets to prevent repetitive probe cycles.
6. **Multi-planet slingshot constraint (`--min-slingshots X`)**: Both informed and hidden planners track per-planet orbital flybys. A planet is counted as slingshotted once the missile approaches inside its flyby envelope ($R < d \le R + 65$), accumulates at least $0.85\text{ rad}$ ($\approx 48.7^\circ$) of angular sweep around the planet center and $0.22\text{ rad}$ ($\approx 12.6^\circ$) of gravitational velocity deflection, and passes periapsis (or completes a deep orbital turn $\ge 1.50\text{ rad}$ sweep and $\ge 0.35\text{ rad}$ bend). Any trajectory that approaches within $4.8$ units of any opponent before completing `min_slingshots` planet slingshots is rejected as an illegal premature hit, and own-shot feedback (`AimFeedback`) verifies `count_path_slingshots(path, planets, target) >= min_slingshots` on completed server traces.
7. **High-resolution C-accelerated shot calculation**: `strategy.py` compiles a zero-dependency C batch trajectory engine via `ctypes` (falling back automatically to pure Python if no C compiler is present), combining a 0.4°–0.5° full-circle sweep with dense planet-limb grazing tangent fans (~830–1,150 angles per speed) and 3-stage refinement down to the server's exact `dt = 0.04` (`1/25` frame) Velocity Verlet step with secant root-finding. In hidden mode, `GravityField.observe_path` also triangulates non-colliding periapsis flybys from local curvature peaks.

Local evidence is in `trial-results/improve-baseline-{42,7}/` and
`trial-results/improve-final-{42,7}/`. The separate 60-second, seed-42 audit with
10-second rounds recorded 40 clean reset snapshots across both modes in
`trial-results/improve-final-audit-42/`. Trial artifacts are local and ignored by
Git. To repeat a comparison, retain all baseline Python modules together and run:

```bash
uv run run_bot_trials.py /path/to/NewtonWars --duration 45 --round-time 30 \
  --seed 42 --bot-script /path/to/baseline/newtonwars_bot.py \
  --output-dir trial-results/baseline-42
uv run run_bot_trials.py /path/to/NewtonWars --duration 45 --round-time 30 \
  --seed 42 --output-dir trial-results/candidate-42
# Repeat both commands with seed 7 and new output directories.
```

## Round boundaries

### Audit consecutive rounds

Use the audit entrypoint to check real in-memory round state rather than relying
only on reset-log counts. Keep each group of eight bots alive across several
layouts, then repeat with another seed:

```bash
uv run run_bot_trials.py /path/to/NewtonWars --bot-script round_audit_bot.py \
  --duration 90 --round-time 10 --seed 42 --output-dir trial-results/isolation-42
uv run run_bot_trials.py /path/to/NewtonWars --bot-script round_audit_bot.py \
  --duration 90 --round-time 10 --seed 7 --output-dir trial-results/isolation-7
```

`round_audit_bot.py` uses Python's monitoring API to inspect both structural reset
paths without modifying the bot's decisions or sharing state between processes.
Each `round_reset_audit` JSON event contains before/after snapshots. The audit
raises an error if gravity samples/cache, feedback, reported candidates, stale
spawn exclusions, active shots, shot counter, or pending energy/context state
survive a detected reset. Current connection identity and the player roster are
retained intentionally. Audit instrumentation adds overhead, so use ordinary
bot trials for performance comparisons. It proves clearing at detected boundaries,
not that the upstream protocol exposes every possible round boundary.

The upstream bot protocol has no round-ID, intermission, or game-over message.
Changed planet records are authoritative layout-change evidence. Without those
records, a strict majority of reported players relocating within one consecutive
batch of position updates is the heuristic: a single respawn never clears the
field, and a two-player batch only does in small games. Single-player deaths
preserve the learned field; inferred round changes clear observations,
candidates, and active-shot state. Hidden-mode resets cannot be guaranteed with one player or
ambiguous/interleaved relocation events. A disconnect exits with a nonzero status
and discards session memory; it is not classified as a definitive game-over event.
