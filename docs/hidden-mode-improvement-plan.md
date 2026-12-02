# Hidden Mode, Planning-Time, and Compile-Time Improvement Plan

> **Resumable Engineering Handoff Document** — Pinned to baseline commit **`0933744`** (`Improve hidden planet inference, add multishot and blind planet comparison`).
> Any agent picking up this task should read this file first, inspect the **Live Progress Ledger** at the bottom, and resume from the first `NOT STARTED` or `IN PROGRESS` item.

---

## 1. How Any Agent Resumes Here (Strict Operating Rules)

### Hard Invariants
1. **Hidden-Mode Scope**: Behavioral solver, discovery, and aiming changes MUST target **hidden mode only** (`!informed` / `!use_planets` / `!options.hidden_planner`). Build-system and structural module-split optimizations in Phase 0 apply repo-wide cleanly without altering visible behavior.
2. **Visible (`informed`) Non-Regression**: After every behavioral or structural change, visible mode (`min_slingshots = 0` in 4-bot and `min_slingshots = 1, 2, 3` in `1v3`, plus `1v7` multishot) MUST maintain **`1.0000` (100.0%)** opponent hit rate, `0` self-hits, `0` planet/bounds terminals, and `early_exits = []`.
3. **Pure `std`-Only Rust**: `Cargo.toml` and `Cargo.lock` MUST maintain **0 external crate dependencies** and **0 compiler warnings** (`cargo test` and release builds).
4. **Blind Comparison Integrity**: `--compare-real-planets` is telemetry-only (`comparison_truth_planets` must NEVER enter `planets`, `informed`, `GravityField` caches, or aiming/deconfliction).
5. **Server Repo Untouched**: `/home/xyz00777/git/NewtonWars` is **strictly read-only**. Its pre-existing dirty files (`build-linux.sh`, `config.c`, `network.{c,h}`, `simulation.{c,h}`, `.omo/`, `bots/__pycache__/`, `issue_findings.md`) belong to the user's baseline and must never be modified.
6. **Sequential Trial Runs**: Always run `./target/release/run_bot_trials` **one command at a time** (never launch parallel `run_bot_trials` processes) to avoid 8-bot thread-pool CPU oversubscription (`nproc = 8`).

### Subagent Delegation & Toolchain Environment
All Rust code modifications MUST be delegated to **OpenCode Luna 5 xhigh** subagents with Nix Rust/GCC prepended to `PATH` and `--pure` enabled:

```bash
export PATH="/nix/store/c2ii5nkzv440xj9igxsd49i8f5y2vr6f-cargo-1.99.1/bin:/nix/store/zhr33g0ywz0jw6f4gja3j3pqm8a0sf87-rustc-wrapper-1.99.1/bin:/nix/store/ii6p6kc1brz3vycqg88q4zb4xd2dmqwp-gcc-wrapper-16.2.0/bin:$PATH"
opencode run --pure --auto -m openai/gpt-5.6-luna --variant xhigh "$(cat /path/to/prompt.txt)"
```

- Always pass `--pure` and supply the prompt via `"$(cat /path/to/prompt.txt)"`.
- For read-only QA audits, use `opencode run --pure --auto -m openai/gpt-6.2-sol --variant xhigh "$(cat /path/to/qa_prompt.txt)"`, or perform the read-only audit directly if OpenCode quota is exhausted.
- If OpenCode returns a transient network error (`EAI_AGAIN`), inspect `opencode session list` and resume with `-s <session_id>`. If it returns `Error: The usage limit has been reached`, pause and check model availability/quota before continuing.
- **After every completed phase/sub-phase**:
  1. Run unit/integration tests (`cargo test`, 0 warnings, 0 failures) and the verification trials from **Section 5**.
  2. Update the **Live Progress Ledger** in **Section 6** with commit SHA, exact observed metric deltas, and the next concrete action.
  3. Commit cleanly (never stage `trial-results/`, `nwbot-debug-*.log`, or stray scratch files).

---

## 2. Verified Baseline Metrics & Forensic Root Causes (`0933744`)

### Build & Automated Tests
- `cargo test`: **96 passed, 0 failed**, **0 warnings** (`30` unit + `22` `tests/bot_tests.rs` + `14` `tests/hidden_adaptive_gravity.rs` + `3` `tests/hidden_gravity_eligibility.rs` + `10` `tests/hidden_gravity_oracle.rs` + `17` `tests/hidden_planet_geometry.rs`), debug incremental test pass `~21.5s`.
- `cargo build --release --bins` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `.cargo/config.toml` `-C target-cpu=native`): **`2m 23s`**, **0 warnings** (25,455 lines total across `src/*.rs` + `src/bin/*.rs`). No `lld`/`ld.lld`/`mold` installed in default `PATH`.

### Visible (`informed`) Non-Regression (`--bots 4 --duration 30 --seed 42`)
| Scenario | Launches | Resolved Hits | Hit Rate | Self / Planet / Bounds | Early Exits |
|---|---:|---:|---:|---:|---:|
| 4-bot `min_slingshots=0` (`1796254172T220212Z`) | 72 | 67 / 67 (`70` scores incl. 3 debris) | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=1` (`1796254210T337269Z`) | 14 | 13 / 13 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=2` (`1796254246T292235Z`) | 15 | 14 / 14 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=3` (`1796254282T25169Z`) | 12 | 11 / 11 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v7 `45s` live-paced `--multishot 1` (`1796254336T508423Z`) | 33 | 33 / 33 | **100.0%** | 0 / 0 / 0 | `[]` (`44.00` kpm / `220.0` 5-min) |
| 1v7 `45s` live-paced `--multishot 4` (`1796254388T70182Z`) | 67 | 64 / 64 | **100.0%** | 0 / 0 / 0 | `[]` (`85.33` kpm / `426.7` 5-min) |

### Hidden Mode 8-Bot & 1v7 Baselines (`--variant hidden --compare-real-planets`)
| Scenario | Launches | Resolved Hits | Early (`<=20`) | Late (`21+` / `36+` / `gp>=22`) | Matched Planets (FP) | Mean / Max Pos Err | Mass Err | `planning_ms` (mean / max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30s` default `seed=42` (`1796253899T132323Z`) | 57 | 27 / 52 (`51.9%`) | 6/20 (`30.0%`) | `65.6%` / `64.7%` / — | 24.00 / 24 (`0.00`) | `0.49` / `10.07` px | `3.5%` | `247.1` / `1034.7` ms |
| `45s` live-paced `seed=42` (`1796253936T820688Z`) | 123 | 41 / 93 (`44.1%`) | 3/20 (`15.0%`) | `52.1%` / `55.2%` / `26/42 (61.9%)` | 24.00 / 24 (`0.00`) | `0.16` / `1.63` px | `2.2%` | `320.5` / `1576.7` ms (`gp>=22`: `595.1`) |
| `60s` live-paced `seed=101` (`1796253994T823232Z`) | 165 | 68 / 126 (`54.0%`) | 4/20 (`20.0%`) | `60.4%` / `62.6%` / `58/92 (63.0%)` | 24.00 / 24 (`0.00`) | `0.17` / `0.83` px | `2.1%` | `398.3` / `1811.8` ms (`gp>=22`: `594.5`) |
| `1v7` `60s` `--multishot 4` `seed=42` (`1796254505T294514Z`) | 59 | 37 / 54 (`68.52%`) | — | `gp>=22: 26/30 (86.7%)` | 23.00 / 24 (`0.00`) | `0.97` / `18.73` px | `10.2%` | `152.2` / `858.5` ms (`37.00` kpm) |
| `1v7` `60s` `--multishot 1` `seed=42` (`1796254439T144157Z`) | 6 | 1 / 6 (`16.67%`) | — | stalled after 6 shots (`paths_seen=6`) | 5.00 / 24 (`0.00`) | `3.76` / `8.56` px | `8.2%` | `16.1` / `52.0` ms (`218` `u` reqs) |

### Time-to-Planet-Awareness (`TrialBot01` First `NW_LAUNCH` Reaching `>= M` Planets)
- **`60s` `seed=101`**: `8` @ `2.23s (8 traces)`, `12` @ `4.36s (14)`, `16` @ `7.19s (44)`, `20` @ `9.94s (73)`, `22` @ `14.11s (112)`, `24` @ `20.83s (197)`.
- **`45s` `seed=42`**: `8–12` @ `7.46s (38 traces)`, `16` @ `9.79s (51)`, `20` @ `19.10s (118)`, `22` @ `21.81s (152)`, `24` @ `29.71s (226)`.
- **Solo `1v7` `seed=42` (`--multishot 4`)**: `10` @ trace ~20, `19` by ~50 traces, `23` by end of 60s.

### Late-Game (`gp >= 22`) Forensic Miss Breakdown
Across `1796253994T823232Z` (`60s` 8-bot), `1796253936T820688Z` (`45s` 8-bot), and `1796254505T294514Z` (`1v7` hidden `ms=4`):
1. **Short shots are almost deterministic (`97.7%`)**:
   - Flight time **`< 35` frames**: **`85 / 87 (97.7%)`** combined (`48/50` in `60s`, `20/20` in `45s`, `17/17` in `1v7`).
   - Flight time **`< 70` frames**: **`108 / 123 (87.8%)`** combined (`58/67` in `60s`, `26/32` in `45s`, `24/24` in `1v7`).
   - Flight time **`>= 70` frames in 8-bot hidden**: **`0 / 35 (0.0%)`** (`0/25` in `60s`: `16` planet / `9` bounds; `0/10` in `45s`: `4` planet / `6` bounds; `2/6` in `1v7`).
2. **64% (`32 / 50`) of late 8-bot misses passed `<= 8px` (`1.4–7.5px`) through the aimed target coordinates** (`23/34` in `60s`, `9/16` in `45s`).
   - **Root cause**: The inferred planet map was already accurate (`0.16–0.17px` mean error), so the projectile flew straight to where the opponent used to be — **the victim was killed by another bot or respawned while the slow `70–120` frame shot + `~595ms` planning pass was underway**, because hidden mode does NOT feed opponent `ShotBegin` traces into `FlightTracker` (`external_shots` is gated on `live_informed_cfg && !planets.is_empty()` in `src/bot.rs`) and has no `doomed_by_external` or contender deconfliction!
3. **36% (`18 / 50`) of late 8-bot misses missed `> 8px`** (`11/34` in `60s`, `7/16` in `45s`).
   - **Root cause**: Almost all were slow `10–12` speed long arcs (`avg_pts = 100.7–104.2` for misses vs `24.9` for hits) magnifying residual errors / missing 1–2 final planets when `gp = 22..23`.

---

## 3. Ordered Execution Roadmap (Phases 0–4)

### Phase 0 — Compile-Time Reduction (Execute First to Speed Up Every Iteration 3–5×)

**Current Bottlenecks**:
- `Cargo.toml` sets `lto = "thin"` and **`codegen-units = 1`**, serializing compilation of all 25,455 lines on 1 CPU core (`2m 23s` for `--bins`).
- `cargo build --release --bins` compiles and links all 7 binaries (`newtonwars_bot`, `run_bot_trials`, `round_audit_bot`, `handout_trial_bot`, `run_handout_comparison`, `handout_scorecard`, `server_check`).
- `src/trials.rs` (`3,632` lines = `14.3%` of crate) is compiled inside the library and linked/LTO'd into `newtonwars_bot` even though the bot binary never uses it.
- Four huge files account for `72%` of total code (`src/strategy.rs` `5,882L`, `src/bot.rs` `5,319L`, `src/trials.rs` `3,632L`, `src/gravity.rs` `3,529L`), causing full re-typechecking/LLVM codegen of unrelated code after every small edit.

**Tasks**:
- **`0A` — Profile & Binary Build Tuning (`Cargo.toml`)**:
  - Add `[profile.release-fast]` (`inherits = "release"`, `lto = false`, `codegen-units = 16`, `incremental = true`) for rapid dev/trial loops.
  - Benchmark `[profile.release]` with `lto = "thin"` + `codegen-units = 16` (vs `1`): verify `1v7` & `8-bot` runtime `planning_ms` stays within `<= 3%` while cutting release build wall-clock time ~2.5–3×.
  - Standardize iteration build commands to `cargo build --release --bin newtonwars_bot --bin run_bot_trials` (saving link time for the 5 unused helper binaries).
- **`0B` — Decouple `src/trials.rs` from `newtonwars_bot` (`Cargo.toml`, `src/lib.rs`, `src/bin/run_bot_trials.rs`)**:
  - Gate `pub mod trials;` behind a Cargo feature (e.g. `features = ["trials"]` enabled on `run_bot_trials` or via `required-features` / keeping `tests/bot_tests.rs` working cleanly with `cargo test`) or move `trials.rs` cleanly so building `--bin newtonwars_bot` skips compiling/optimizing those `3,632` lines. Verify `cargo test` runs all tests seamlessly (`default` feature or test cfg).
- **`0C` — Mechanical Module Split (`src/strategy/`, `src/gravity/`, `src/bot/`)**:
  - Split without changing any behavior or public exports:
    - `src/strategy.rs` -> `src/strategy/{mod,grid,hidden,informed,slingshot,multishot}.rs`
    - `src/gravity.rs` -> `src/gravity/{mod,discovery,refit,readonly}.rs`
    - `src/bot.rs` -> `src/bot/{mod,cli,deconfliction,ring,session}.rs`
  - Verify `cargo test` (`96 passed, 0 failed, 0 warnings`).

**Target**: `cargo build --release --bin newtonwars_bot --bin run_bot_trials` `< 45s` (from `2m 23s`), incremental hidden-only rebuild `< 10s` (`release-fast`) / `< 20s` (`release`).

---

### Phase 1 — Hidden Planning Time Reduction (Target: 5×–10× Lower Latency)

**Current Bottlenecks**:
1. `choose_hidden_multishot` (`src/strategy.rs:5756-5805`) runs full `choose_hidden_shot` sequentially up to `cap + 1` times (`cap = 4`), with no `fast_multishot` mode and an `or_else` second full search when `remaining_energy >= 26.0` fails to return under `shot_energy = 25.0`.
2. When `regions.len() >= 23 && high_support_planets >= 20` (`src/strategy.rs:2737-2758`), `choose_hidden_shot` delegates to generic slow-first `choose_informed_shot`, thrashing global `informed_grid_cache` on every hidden planet refit and evaluating slower speeds before fast direct shots — inflating `gp >= 22` mean planning to `~595ms` (8-bot) / `188ms` (`1v7`).
3. `GravityField::observe_path` (`src/gravity.rs:2654-2657`) unconditionally executes `self.cached_planets = None; self.bump_planet_version();` every 4 paths (`self.paths_seen.is_multiple_of(4)`) even when `cluster_changed == false` and fitted planet deltas are tiny, invalidating `HiddenGrid` unnecessarily and rebuilding grids constantly.
4. Multi-bot trial oversubscription: 8 local `newtonwars_bot` processes each default to up to 8 Rayon/pool threads (`64` threads competing on `8` cores), adding 3–4× artificial `planning_ms` inflation in 8-bot trials (`152ms` solo `1v7` vs `398–595ms` 8-bot).

**Tasks**:
- **`1A` — Single-Sweep Multi-Target Extraction in `choose_hidden_multishot` (`src/strategy.rs`)**:
  - Add a `fast_multishot` flag / multi-target finalist collector so one coarse `eval_hidden_batch_par` sweep records the best candidate per distinct `target_index`, then runs fine wire refinement only for up to `cap` distinct targets — eliminating 3–4 redundant full coarse sweeps per volley and removing the duplicate `or_else` full search.
- **`1B` — Hidden-Tuned Fast Solver for `regions.len() >= 23 && high_support >= 20` (`src/strategy.rs`)**:
  - Replace the slow-first `choose_informed_shot` delegation at `L2737` with a hidden-specific fast entry point:
    - Search `[20.0, 25.0, 15.0, 30.0, 12.0, 10.0]` (fastest clean killshots first).
    - Do NOT overwrite/thrash the shared single-slot visible `informed_grid_cache` when planning hidden trajectories (use a dedicated hidden/epoch-keyed grid or reuse `HiddenGrid`).
    - Early-exit immediately on a clean wire-verified hit with `flight_frames <= 45.0` and `miss <= 1.2px`, and use a smaller finalist cap on follow-up multishot legs (`fast_multishot = !plans.is_empty()`).
- **`1C` — Materiality-Gated `bump_planet_version()` (`src/gravity.rs:2654-2657`)**:
  - Track the previous region snapshot before refits (`(x, y, radius, mass, hits)`): after `paths_seen > 16`, only call `bump_planet_version()` / invalidate `cached_planets` if `cluster_changed` actually moved any planet by `>= 0.05px`, changed radius by `>= 0.05px`, changed mass by `>= 0.2%`, or added/removed a planet. Keep local `touched_cells` invalidation for residual cells. This preserves exact fresh grids during active learning while cutting redundant `HiddenGrid` rebuilds ~3–4× in late game.
- **`1D` — Per-Bot Thread Budgeting Option in `run_bot_trials` (`src/trials.rs`)**:
  - Add `--bot-threads N` (or auto-budget `max(1, nproc / active_bots)` opt-in / documented flag in trials) so 8-bot local stress tests don't oversubscribe 64 worker threads onto 8 cores while `1v7` (`active_bots = 1`) still measures full multi-threaded speed. Keep explicit timing tables showing both `1v7` and `8-bot`.

**Target**: `1v7` hidden mean `planning_ms < 45ms` (from `152.2ms`), `8-bot` hidden mean `< 120ms` / max `< 450ms` (from `320–398ms` / `1577–1812ms`), with zero loss in hit rate or planet accuracy.

---

### Phase 2 — Faster Planet Discovery (Cut Time-to-20 / Time-to-24 ~2×)

**Current Bottlenecks**:
1. `src/gravity.rs:2502-2527` throttles `discover_matched_filter_planets` and `fit_planets_with_contacts` to once every 6 paths (`paths_seen` 25..48) and once every **15** paths (`> 48`), even when `impact_clusters.len() < 24`. On slower trace arrivals (`seed=42`), reaching `20/24` takes `19.1s (118 traces)` and `24/24` takes `29.7s (226 traces)`.
2. `retain_diverse_trajectory_observations` (`src/gravity.rs:95-127`, `MAX_OBSERVATIONS = 48`) ranks observations purely by global curvature and inter-focus distance, so long informative traces near under-constrained (`hits <= 1`) or undiscovered high-residual pockets can be evicted by redundant clusters elsewhere.
3. Early `choose_hidden_multishot` (`src/strategy.rs:5678-5742`) only runs 2-shot spread probes when `paths_seen < 4`, and `exploration_shot` (`src/strategy.rs:2378`) does not explicitly score information gain through unmapped (`0`-sample) spatial cells.
4. Quiet/solo lobby deadlock (`src/bot.rs:3567-3618`): once `paths_seen >= 6 && obstacles.len() >= 4`, unverified exploration is disabled unconditionally. In `1v7 --multishot 1` with 7 passive dummies, zero external traces arrive, so the bot stalls forever at 6 shots (`218` `"u"` requests for 46s, stuck at `9/24` planets).

**Tasks**:
- **`2A` — Adaptive Discovery & Fit Cadence (`src/gravity.rs`)**:
  - While `self.impact_clusters.len() < 24`, run `discover_matched_filter_planets` every `3` paths (`paths_seen <= 30`) and every `4` paths (`31..=96`), plus immediately on any path contributing significant residual anomaly in previously sparse regions (`residual >= MIN_SOURCE_ACCELERATION * 2.0`).
  - Run `fit_planets_with_contacts` immediately whenever `discover_matched_filter_planets` adds new clusters (keeping existing `filter_planet_geometry` + `holdout_accepts_planets` acceptance guards so `fp` stays `0.00`).
- **`2B` — Residual/Under-Constrained Coverage in `retain_diverse_trajectory_observations` (`src/gravity.rs:95-127`)**:
  - Add a coverage bonus in the retention priority score for observations whose trajectory passes within `150px` of `hits <= 1` clusters or top-magnitude uncovered residual cells, preventing eviction of high-leverage fitting constraints for still-converging planets.
- **`2C` — Information-Gain Early Probing (`src/strategy.rs`)**:
  - Extend early multi-shot spread (`regions.len() < 12 && paths_seen < 8`) to fire up to 3–4 angularly separated (`>= 30°`) shots at speed `10–12` when energy permits, scoring enemy targets + bearings by how many unmapped `100x100` `gravity.cells` the shot traverses (maintaining hit potential while rapidly illuminating dark quadrants in the first 3–6 seconds).
- **`2D` — Solo / Quiet-Lobby Exploration Escape (`src/bot.rs:3567-3618`)**:
  - When `!use_planets` and hidden mode defers unverified plans (`!choice.verified_hit`) repeatedly for `> 1.5s` while `regions.len() < 22` and no external `ShotFin` trace finished in the last `1.5s`, allow one bounded exploration probe (`speed >= 10.0`, biased toward unmapped cells and avoiding known obstacles) so solo `1v7 --multishot 1` or quiet lobbies continue discovering the map instead of deadlocking at `paths_seen = 6`. (Verify no unnecessary exploration in active 8-bot games.)

**Target**: `TrialBot01` reaches `20/24` in **`< 8s / <= 45 traces`** and `24/24` in **`< 14s / <= 110 traces`** across both `seed=42` and `seed=101`, keeping `fp = 0.00` and `pos_err <= 0.3px`, and eliminating the `1v7 --multishot 1` 6-shot stall.

---

### Phase 3 — Late-Game Hidden Hit Rate Boost (Target: `75–85%+` on `gp >= 22` / `21+`)

*(Strictly hidden-mode only — ZERO changes when `use_planets == true`.)*

**Tasks**:
- **`3A` — Blind Learned-Field `FlightTracker` & Peer Deconfliction (`src/bot.rs`)**:
  - Once the blind learned model is sufficiently mature (`!use_planets && hidden_layout && gravity.planet_regions_readonly(&[], &[]).len() >= 20` and `high_support >= 16`), feed opponent `ShotBegin` events into `external_shots` using ONLY `learned_planets = gravity.planet_tuple()` (zero ground truth, zero `planets` access).
  - Use `external_shots` locks/predictions ONLY in hidden mode to populate `doomed_by_external`, `incoming_to_own` (optional defensive hold when mature), and hidden contender deconfliction (`compute_contender_deconfliction`) so 8 blind bots stop piling onto enemies who are already doomed in `<= 25` frames! Directly targets the **64% (`32/50`) target-moved/died-in-flight misses**.
- **`3B` — Hidden Flight-Time Discipline & Fast-Shot Energy Hold (`src/strategy.rs`, `src/bot.rs`)**:
  - Increase flight-time weight in late hidden scoring (`gp >= 18`, `min_slingshots == 0`) from `0.07` toward `0.25–0.35`, and reject/heavily penalize unengaged direct hidden shots with `flight_frames > 68.0` (currently **`0/35 = 0.0%`** in 8-bot hidden) whenever `energy` allows faster shots or short wait.
  - Add a bounded **fast-shot recharge hold** (`<= 0.8s`, suppressed if `energy_stalled_below_10`, `low_energy` timeout, or if no direct `< 50f` candidate exists within speed tier `<= 25`): instead of firing a doomed `10`-speed `100`-frame wraparound shot as soon as `energy == 10.2`, wait `~0.5–0.8s` for `energy >= 15–20` to fire a `< 35`-frame (`97.7%` hit rate) direct killshot.
- **`3C` — Uncertainty-Aware Per-Planet Clearance & Perturbation Check (`src/strategy.rs`, `src/hidden_wire.rs`)**:
  - Replace the global `9.5 / 6.5 / 3.5` obstacle padding step with per-planet padding scaled by each planet's contact evidence (`hits >= 3` well-fitted planets tighten to `+1.2–1.8px`, opening fast direct lanes; `hits == 1–2` keep `+3.5–5.5px`; `hits == 0` keep `+7.5–9.5px`).
  - For late hidden wire finalists with `flight_frames > 35.0`, run a fast `±3%` mass perturbation check (`2` extra evaluations of the winning candidate only, `< 0.3ms`) and prefer a candidate that stays within `<= PLAYER_RADIUS` under slight mass uncertainty instead of a razor-thin chaotic slingshot grazer.

**Target**: 8-bot hidden `gp >= 22` / `21+` hit rate rises from `60–65%` to **`75–85%+`**, overall `45s` / `60s` hidden hit rate reaches **`65–72%+`**, `1v7` hidden `60s --multishot 4` reaches `>= 75%` / `45+ kills/min`, `0` self-hits, and `0` visible regressions.

---

### Phase 4 — Final Verification, QA Audit & Sign-Off
1. Run `cargo test` (all unit + integration tests pass, `0` warnings) and full release build timing check (`0` warnings).
2. Run full sequential benchmark matrix (Section 5 commands): visible (`4-bot ms=0`, `1v3 ms=1..3`, `1v7 ms=1,4`) + hidden (`30s`, `45s`, `60s`, `1v7 ms=1,4`).
3. Run read-only QA audit (check blind `--compare-real-planets` isolation, finiteness, speed discipline, protocol/ack/ring safety, zero external deps, `/home/xyz00777/git/NewtonWars` clean).
4. Update the Live Progress Ledger (Section 6) and commit.

---

## 4. Key Code & Test Locations

- **Protocol & Main Bot Loop**: [`src/bot.rs`](file:///home/xyz00777/git/newtonwars_bot/src/bot.rs) (`run`, `compute_contender_deconfliction`, `OwnRingSlot`, `clear_own_ring_slot`, `update_energy_stall_below_10`)
- **Hidden Strategy & Multishot**: [`src/strategy.rs`](file:///home/xyz00777/git/newtonwars_bot/src/strategy.rs) (`choose_hidden_shot`, `choose_hidden_multishot`, `exploration_shot`, `choose_informed_shot`, `choose_informed_multishot`)
- **Hidden Wire Verification**: [`src/hidden_wire.rs`](file:///home/xyz00777/git/newtonwars_bot/src/hidden_wire.rs) (`validate_hidden_wire_plan`, `dynamic_wire_margin`, `retry_hidden_route`)
- **Gravity Discovery & Caching**: [`src/gravity.rs`](file:///home/xyz00777/git/newtonwars_bot/src/gravity.rs) (`observe_path`, `discover_matched_filter_planets`, `merge_overlapping_clusters`, `retain_diverse_trajectory_observations`, `ReadonlyFieldEvaluator`, `bump_planet_version`)
- **Joint Planet Trajectory Optimizer**: [`src/trajectory_fit.rs`](file:///home/xyz00777/git/newtonwars_bot/src/trajectory_fit.rs) (`fit_planets_with_contacts`, `holdout_accepts_planets`)
- **Blind Planet Comparison**: [`src/planet_eval.rs`](file:///home/xyz00777/git/newtonwars_bot/src/planet_eval.rs) (`compare_planets`, `compare_field_acceleration_with_regions`)
- **Feedback / Engagement**: [`src/aim_feedback.rs`](file:///home/xyz00777/git/newtonwars_bot/src/aim_feedback.rs)
- **Flight Prediction & Tracking**: [`src/flight_tracking.rs`](file:///home/xyz00777/git/newtonwars_bot/src/flight_tracking.rs)
- **Trial Harness**: [`src/trials.rs`](file:///home/xyz00777/git/newtonwars_bot/src/trials.rs) (`parse_planet_snapshots`)
- **Visualizer**: [`src/visualizer.rs`](file:///home/xyz00777/git/newtonwars_bot/src/visualizer.rs), [`src/visualizer_template.html`](file:///home/xyz00777/git/newtonwars_bot/src/visualizer_template.html)
- **Tests**: [`tests/bot_tests.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/bot_tests.rs), [`tests/hidden_adaptive_gravity.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_adaptive_gravity.rs), [`tests/hidden_gravity_eligibility.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_gravity_eligibility.rs), [`tests/hidden_gravity_oracle.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_gravity_oracle.rs), [`tests/hidden_planet_geometry.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_planet_geometry.rs)

---

## 5. Standard Verification & Telemetry Commands

> **Reminder**: Run `run_bot_trials` commands strictly **sequentially** (never in parallel).

### Build, Test & Timing Check
```bash
export PATH="/nix/store/c2ii5nkzv440xj9igxsd49i8f5y2vr6f-cargo-1.99.1/bin:/nix/store/zhr33g0ywz0jw6f4gja3j3pqm8a0sf87-rustc-wrapper-1.99.1/bin:/nix/store/ii6p6kc1brz3vycqg88q4zb4xd2dmqwp-gcc-wrapper-16.2.0/bin:$PATH"
cargo test
/usr/bin/time -p cargo build --release --bin newtonwars_bot --bin run_bot_trials
```

### Visible Non-Regression Matrix
```bash
set -e
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant informed --bots 4 --duration 30 --seed 42 --min-slingshots 0
for ms in 1 2 3; do
  ./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant informed --bots 4 --active-bots 1 --duration 30 --seed 42 --min-slingshots $ms
done
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant informed --bots 8 --active-bots 1 --duration 45 --throttle-ms 16 --rate 10 --seed 42 --multishot 1
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant informed --bots 8 --active-bots 1 --duration 45 --throttle-ms 16 --rate 10 --seed 42 --multishot 4
```

### Hidden Benchmark Suite (8-Bot & 1v7)
```bash
set -e
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant hidden --compare-real-planets --bots 8 --duration 30 --seed 42
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant hidden --compare-real-planets --bots 8 --duration 45 --throttle-ms 16 --rate 10 --seed 42
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant hidden --compare-real-planets --bots 8 --duration 60 --throttle-ms 16 --rate 10 --seed 101
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant hidden --compare-real-planets --bots 8 --active-bots 1 --duration 60 --throttle-ms 16 --rate 10 --seed 42 --multishot 1
./target/release/run_bot_trials /home/xyz00777/git/NewtonWars --variant hidden --compare-real-planets --bots 8 --active-bots 1 --duration 60 --throttle-ms 16 --rate 10 --seed 42 --multishot 4
```

### Standard Python Forensic Parser (Apples-to-Apples Metrics)
Save or run against any `trial-results/<RUN_DIR>` generated by `--variant hidden --compare-real-planets`:

```bash
python3 -c '
import json, glob, sys

for d in sys.argv[1:]:
    s = json.load(open(f"{d}/summary.json"))
    v = s["variants"][0]
    shots = [json.loads(l) for l in open(f"{d}/hidden/shots.jsonl") if l.strip()]
    resolved = [x for x in shots if x.get("status") == "resolved"]
    def fmt(arr):
        h = sum(1 for x in arr if x.get("opponent_hit"))
        return f"{h}/{len(arr)} ({100*h/len(arr):.1f}%)" if arr else "0/0 (-)"

    launches, pms, milestones = {}, [], {}
    for lf in sorted(glob.glob(f"{d}/hidden/TrialBot*.log")):
        bn = lf.split("/")[-1].replace(".log", "")
        arr, cur = [], None
        for line in open(lf):
            if line.startswith("NW_LAUNCH "):
                cur = json.loads(line[10:])
                if bn == "TrialBot01":
                    ngp = len(cur.get("gravity_planets", []))
                    for m in (8, 12, 16, 20, 22, 24):
                        if ngp >= m and m not in milestones:
                            milestones[m] = (round(cur["timestamp"], 2), cur.get("trace_count", 0))
            elif line.startswith("aiming with ") and cur is not None:
                arr.append(cur)
                for tok in line.replace(",", " ").replace(")", " ").split():
                    if tok.startswith("planning_ms="):
                        try: pms.append(float(tok.split("=")[1]))
                        except: pass
                cur = None
        launches[bn] = arr

    idx = {bn: 0 for bn in launches}
    late, late_lt35, late_lt70, late_ge70 = [], [], [], []
    moved_miss, err_miss = 0, 0
    for sh in shots:
        bn = sh["name"]; i = idx.get(bn, 0); idx[bn] = i + 1
        jl = launches.get(bn, [])[i] if i < len(launches.get(bn, [])) else None
        if not jl or sh.get("status") != "resolved": continue
        if len(jl.get("gravity_planets", [])) >= 22:
            late.append(sh)
            pts = sh.get("path_points", 0)
            if pts < 35: late_lt35.append(sh)
            if pts < 70: late_lt70.append(sh)
            else: late_ge70.append(sh)
            if not sh.get("opponent_hit") and sh.get("path"):
                tx, ty = jl["target"]
                md = min(((px - tx)**2 + (py - ty)**2)**0.5 for px, py in sh["path"])
                if md <= 8.0: moved_miss += 1
                else: err_miss += 1

    print(f"=== {d} ===")
    print("  launches=", v["server_launches"], "resolved=", v["resolved_launches"],
          "hits=", v["opponent_hit_shots"], "rate=", round(v["opponent_hit_rate"], 4),
          "early_exits=", v["early_exits"])
    print("  seq splits: <=20:", fmt(resolved[:20]), "21+:", fmt(resolved[20:]), "36+:", fmt(resolved[35:]))
    print("  gp>=22:", fmt(late), "<35f:", fmt(late_lt35), "<70f:", fmt(late_lt70), ">=70f:", fmt(late_ge70),
          f"miss_split(moved<=8px/err>8px)={moved_miss}/{err_miss}")
    print("  TrialBot01 time-to-M-planets:", milestones)
    print("  planet_accuracy:", v.get("planet_accuracy"))
    if pms:
        print(f"  planning_ms mean={sum(pms)/len(pms):.2f} max={max(pms):.2f} n={len(pms)}")
' trial-results/<RUN_DIR>
```

---

## 6. Live Progress Ledger (Update After Every Completed Step)

### Environment / Blocker Notes
- On `2026-12-02T23:38Z`, OpenCode CLI returned `Error: The usage limit has been reached` on both `openai/gpt-6-luna` and `openai/gpt-6.2-sol`. Check `opencode models` / run a minimal smoke check with `openai/gpt-5.6-luna --variant xhigh` before starting Phase `0A`.
- `.cargo/config.toml` already enables `rustflags = ["-C", "target-cpu=native"]`; no `lld` / `ld.lld` / `mold` linker is installed in the default environment.

### Phase Status Table

| Phase / Item | Status | Commit SHA | OpenCode Session | Key Metrics Delta | Notes / Next Action |
|---|---|---|---|---|---|
| Baseline | `DONE` | `0933744` | `ses_dc792b51bffea8jhattA4PR27G` (`gpt-6-luna`) | `96/96` tests (`0` warn); `2m23s` LTO `--bins`; visible `100%`; hidden `60s` `54.0%` (`21+: 60.4%`), `45s` `44.1%` (`gp>=22: 61.9%`), `30s` `51.9%`, `24/24` planets (`0.00` FP), `1v7 ms4` `68.5%` | Resumable starting point; begin with `0A` |
| `0A` Release-fast profile & `codegen-units` tuning | `NOT STARTED` | — | — | Target: `--bin newtonwars_bot --bin run_bot_trials` `< 45s` | Edit `Cargo.toml` via `openai/gpt-5.6-luna --variant xhigh`; benchmark compile time & parity |
| `0B` Gate `src/trials.rs` out of `newtonwars_bot` bin | `NOT STARTED` | — | — | Target: skip 3,632L LTO in `newtonwars_bot` | Feature-gate `trials` while keeping `cargo test` green |
| `0C` Module split (`strategy/`, `gravity/`, `bot/`) | `NOT STARTED` | — | — | Target: `< 10s` incremental rebuild, `96/96` tests | Pure mechanical refactor; zero behavior change |
| `1A` Single-sweep `choose_hidden_multishot` | `NOT STARTED` | — | — | Target: remove sequential/or_else hidden passes | Add `fast_multishot` / single-sweep extraction |
| `1B` Hidden-tuned fast solver at `>=23` planets | `NOT STARTED` | — | — | Target: replace slow `choose_informed_shot` at `L2737` | No visible-cache thrashing; fast speeds first |
| `1C` Materiality-gated `bump_planet_version` | `NOT STARTED` | — | — | Target: 3–4× fewer `HiddenGrid` rebuilds | Only bump after `paths>16` on material diff |
| `1D` Per-bot `--bot-threads` budgeting in `run_bot_trials` | `NOT STARTED` | — | — | Target: remove 64-on-8 core trial oversubscription | Verify `1v7` < `45ms`, `8-bot` < `120ms` mean |
| `2A` Adaptive discovery & refit cadence | `NOT STARTED` | — | — | Target: faster `discover_matched_filter_planets` & refit | Guarded by `filter_planet_geometry` + holdout |
| `2B` Observation retention for under-constrained pockets | `NOT STARTED` | — | — | Target: reserve traces near `hits <= 1` clusters | Keep `MAX_OBSERVATIONS` diverse & informative |
| `2C` Information-gain early spread probes | `NOT STARTED` | — | — | Target: `20/24 < 8s`, `24/24 < 14s`, `0` FP | Sweep unmapped cells in first 3–6s |
| `2D` Solo / quiet-lobby exploration escape | `NOT STARTED` | — | — | Target: fix `1v7 --multishot 1` 6-shot stall | Bounded probe after `>1.5s` quiet deferral |
| `3A` Learned-field `FlightTracker` & deconfliction | `NOT STARTED` | — | — | Target: eliminate bulk of `64%` target-moved misses | Strictly blind (`gravity.planet_tuple()` only, `gp>=20`) |
| `3B` Hidden flight-time discipline & fast-shot hold | `NOT STARTED` | — | — | Target: shift `>=70f` (`0%`) to `<40f` (`97.7%`) | `ff_weight` boost + `<=0.8s` recharge hold |
| `3C` Uncertainty-aware clearance & `±3%` perturbation check | `NOT STARTED` | — | — | Target: unlock fast lanes, drop chaotic grazers | Tight padding on `hits>=3`, top-candidate guard |
| `4` Final full matrix + QA audit + sign-off | `NOT STARTED` | — | — | Target: `75–85%+` late hidden, `0` visible reg, `PASS` QA | Run full Section 5 suite & read-only QA |
