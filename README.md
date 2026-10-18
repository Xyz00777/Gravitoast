# NewtonWars bot

Run a bot against an existing server:

```bash
uv run newtonwars_bot.py HOST --port 3490 --name NewtonBot
```

`--mode auto` uses the planet records if the server enables `sendplanets 1`.
`--mode search` deliberately ignores those records and learns a gravity field
from public shot-completion paths. Each bot owns its own in-memory observations;
there is no shared bot model or access to the test server's ground-truth logs.

Both modes choose affordable speed/angle pairs. Informed aiming refines the best
coarse candidates using the upstream 1/25-frame integrator and default player
radius of four units. Hidden-mode prediction is approximate: it uses smoothed
curvature observations, confidence penalties, and targeted exploratory shots.
The bounded planner can miss useful long orbital trajectories. Default battlefield
bounds and player size are assumed; custom server geometry is not negotiated.

Planet-region reports are hypotheses, not exact recovered planets. Player spawn
locations exclude nearby candidate centers and reduce confidence around uncertain
regions. Local gravity cannot always identify individual planets uniquely.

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

Progress is printed every ten seconds, including server-confirmed shots. Final
tables distinguish aim decisions from confirmed shots. Points and kills are
summed across the trial; they are not just the last round's scoreboard. Test
points use the accelerated bonus rules, not normal production scoring.

Each run saves `summary.json`, server output, and a separate log for every bot in
an automatically timestamped directory under `trial-results/`. A specified output
directory must be new. The runner fails if a child exits early, a bot crashes, or
any bot has no server-confirmed shots. File-backed logs prevent verbose children
from blocking on unread output pipes. Liveness alone does not prove good tactics;
inspect shots, scores, resets and raw logs together.

## Round boundaries

The upstream bot protocol has no round-ID, intermission, or game-over message.
Changed planet records are authoritative layout-change evidence. Without those
records, batches of changed player positions are a heuristic. Single-player deaths
preserve the learned field; inferred round changes clear observations, candidates,
and active-shot state. Hidden-mode resets cannot be guaranteed with one player or
ambiguous/interleaved relocation events. A disconnect exits with a nonzero status
and discards session memory; it is not classified as a definitive game-over event.
