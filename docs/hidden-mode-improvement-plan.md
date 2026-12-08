# Hidden Mode, Planning-Time, and Compile-Time Improvement Plan

The `--multishot` examples below apply to the historical builds used for those comparisons. Current builds choose the volley size automatically.

> **Resumable Engineering Handoff Document** — Pinned to baseline code commit **`0933744`** (`Improve hidden planet inference, add multishot and blind planet comparison`), audited and upgraded against baseline trial telemetry and source forensics.
> Any agent picking up this task should read this file first, inspect the **Live Progress Ledger** in **Section 7**, and resume cleanly from the first `NOT STARTED` or `IN PROGRESS` item.

---

## 1. How Any Agent Resumes Here (Strict Operating Rules)

### 5-Step Cold-Start Checklist
1. Check repo state in `/home/xyz00777/git/newtonwars_bot`: run `git status` and `git log -n 5 --oneline` (confirm a clean working tree on `main` and see the latest committed milestone).
2. Inspect **Section 7 (Live Progress Ledger)** and locate the first `NOT STARTED` or `IN PROGRESS` subtask (`0A`..`0C`, `1A`..`1D`, `2A`..`2D`, `3A`..`3C`, `4`). Do NOT skip ahead past an incomplete prerequisite unless explicitly instructed.
3. Verify toolchain & OpenCode quota before spawning a worker: run a minimal availability check on `openai/gpt-5.6-luna --variant xhigh` with Nix Rust/GCC `PATH` prepended.
4. Delegate **only that single subtask** to **OpenCode Luna 5 xhigh** using the **Section 6** prompt template, giving exact file paths, design constraints, and quantitative exit criteria.
5. Verify, record, and commit: run `cargo test` (`0` warnings, `0` failures) + the required **Section 5** trials + the **Section 5 Python Forensic Parser**, update the **Live Progress Ledger** in **Section 7** with exact observed numbers and commit SHA, and commit cleanly before starting the next subtask.

### Hard Invariants
1. **Hidden-Mode Scope**: All behavioral solver, discovery, and aiming changes MUST target **hidden mode only** (`!use_planets` / `!informed` / `options.mode == "search"` / `options.hidden_planner`). Build-system and pure mechanical module splits in Phase 0 apply repo-wide cleanly without altering visible behavior.
2. **Visible (`informed`) Non-Regression**: After every behavioral or structural change, visible mode (`min_slingshots = 0` in 4-bot, `min_slingshots = 1, 2, 3` in `1v3`, and `1v7 --multishot 1` & `4`) MUST maintain **`1.0000` (100.0%)** opponent hit rate, `0` self-hits, `0` planet/bounds terminals, and `early_exits = []`.
3. **Pure `std`-Only Rust**: `Cargo.toml` and `Cargo.lock` MUST maintain **0 external crate dependencies** and **0 compiler warnings** (`cargo test` and release builds).
4. **Blind Comparison Integrity**: `--compare-real-planets` is strictly telemetry-only (`comparison_truth_planets` must NEVER enter `planets`, `informed`, `GravityField`, `FlightTracker`, or aiming/deconfliction).
5. **Server Repo Untouched**: `/home/xyz00777/git/NewtonWars` is **strictly read-only**. Its pre-existing dirty files (`build-linux.sh`, `config.c`, `network.{c,h}`, `simulation.{c,h}`, `.omo/`, `bots/__pycache__/`, `issue_findings.md`) belong to the user's baseline and must never be modified.
6. **Sequential Trial Runs**: Always run `./target/release/run_bot_trials` strictly **one command at a time** (never launch parallel `run_bot_trials` processes) to avoid CPU oversubscription (`nproc = 8`).

### Subagent Delegation & Toolchain Environment
All Rust code modifications MUST be delegated to **OpenCode Luna 5 xhigh** subagents with Nix Rust/GCC prepended to `PATH` and `--pure` enabled:

```bash
export PATH="/nix/store/c2ii5nkzv440xj9igxsd49i8f5y2vr6f-cargo-1.99.1/bin:/nix/store/zhr33g0ywz0jw6f4gja3j3pqm8a0sf87-rustc-wrapper-1.99.1/bin:/nix/store/ii6p6kc1brz3vycqg88q4zb4xd2dmqwp-gcc-wrapper-16.2.0/bin:$PATH"
opencode run --pure --auto -m openai/gpt-5.6-luna --variant xhigh "$(cat /path/to/prompt.txt)"
```

- Always pass `--pure` and supply the prompt via `"$(cat /path/to/prompt.txt)"`.
- For read-only QA audits, use `opencode run --pure --auto -m openai/gpt-6.2-sol --variant xhigh "$(cat /path/to/qa_prompt.txt)"`, or perform the read-only audit directly if OpenCode quota is exhausted.
- If OpenCode returns a transient network error (`EAI_AGAIN`), inspect `opencode session list` and resume with `-s <session_id>`. If it returns `Error: The usage limit has been reached`, pause and check model availability/quota before continuing.
- Never stage `trial-results/`, `nwbot-debug-*.log`, or stray scratch files in git commits.

---

## 2. Verified Baseline Metrics & Exact Forensic Root Causes (`0933744`)

### Build & Automated Tests
- `cargo test`: **96 passed, 0 failed**, **0 warnings** (25,455 lines total across `src/*.rs` + `src/bin/*.rs`).
- `cargo build --release --bins` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `.cargo/config.toml` `-C target-cpu=native`): **`2m 23s`**, **0 warnings**.
- Linkers: neither `lld` / `ld.lld` nor `mold` is installed in `$PATH` or `/nix/store/` binaries (only `.drv` receipts exist). Compile-time gains come from Cargo profiles, `codegen-units`, skipping unused binaries, decoupling `src/trials.rs`, and splitting monolithic modules.

### Visible (`informed`) Non-Regression (`--duration 30` unless noted)
| Scenario | Launches | Resolved Hits | Hit Rate | Self / Planet / Bounds | Early Exits |
|---|---:|---:|---:|---:|---:|
| 4-bot `min_slingshots=0` (`1796254172T220212Z`) | 72 | 67 / 67 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=1` (`1796254210T337269Z`) | 14 | 13 / 13 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=2` (`1796254246T292235Z`) | 15 | 14 / 14 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v3 `min_slingshots=3` (`1796254282T25169Z`) | 12 | 11 / 11 | **100.0%** | 0 / 0 / 0 | `[]` |
| 1v7 `45s` live-paced `--multishot 1` (`1796254336T508423Z`) | 33 | 33 / 33 | **100.0%** | 0 / 0 / 0 | `[]` (`44.00` kpm) |
| 1v7 `45s` live-paced `--multishot 4` (`1796254388T70182Z`) | 67 | 64 / 64 | **100.0%** | 0 / 0 / 0 | `[]` (`85.33` kpm) |

### Hidden Mode 8-Bot & 1v7 Baselines (`--variant hidden --compare-real-planets`)
| Scenario | Launches | Resolved Hits | Early (`<=20`) | Late (`21+` / `36+` / `gp>=22`) | Matched Planets (FP) | Mean / Max Pos Err | Mass Err | `planning_ms` (mean / max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30s` default `seed=42` (`1796253899T132323Z`) | 57 | 27 / 52 (`51.9%`) | 6/20 (`30.0%`) | `65.6%` / `64.7%` / `18/24 (75.0%)` | 24.00 / 24 (`0.00`) | `0.49` / `10.07` px | `3.5%` | `247.1` / `1034.7` ms |
| `45s` live-paced `seed=42` (`1796253936T820688Z`) | 123 | 41 / 93 (`44.1%`) | 3/20 (`15.0%`) | `52.1%` / `55.2%` / `26/42 (61.9%)` | 24.00 / 24 (`0.00`) | `0.16` / `1.63` px | `2.2%` | `320.5` / `1576.7` ms |
| `60s` live-paced `seed=101` (`1796253994T823232Z`) | 165 | 68 / 126 (`54.0%`) | 4/20 (`20.0%`) | `60.4%` / `62.6%` / `58/92 (63.0%)` | 24.00 / 24 (`0.00`) | `0.17` / `0.83` px | `2.1%` | `398.3` / `1811.8` ms |
| `1v7` `60s` `--multishot 4` `seed=42` (`1796254505T294514Z`) | 59 | 37 / 54 (`68.5%`) | 8/20 (`40.0%`) | `85.3%` / `78.9%` / `26/30 (86.7%)` | 23.00 / 24 (`0.00`) | `0.97` / `18.73` px | `10.2%` | `152.2` / `858.5` ms |
| `1v7` `60s` `--multishot 1` `seed=42` (`1796254439T144157Z`) | 6 | 1 / 6 (`16.7%`) | 1/6 (`16.7%`) | stalled at `paths_seen=6` | 5.00 / 24 (`0.00`) | `3.76` / `8.56` px | `8.2%` | `16.1` / `52.0` ms |

### Verified `planning_ms` Cliff by Learned-Planet Count (`gp`)
Measuring `TrialBot*.log` `planning_ms` split by `len(gravity_planets)` proves a **5.1×–12.7× latency cliff right at `gp >= 23`**:

| Scenario | `gp < 16` (mean / max / n) | `gp 16..21` (mean / max / n) | `gp == 22` (mean / max / n) | `gp >= 23` (mean / max / n) | Cliff vs `16..22` |
|---|---:|---:|---:|---:|---:|
| `60s_8bot_101` (`1796253994T823232Z`) | `27.9` / `97.3` (`n=34`) | `139.3` / `327.3` (`n=10`) | `100.5` / `244.6` (`n=4`) | **`538.3` / `1811.8` (`n=117`)** | **~5.4×** vs `gp=22` |
| `45s_8bot_42` (`1796253936T820688Z`) | `33.6` / `120.2` (`n=27`) | `160.0` / `371.8` (`n=33`) | `113.6` / `193.5` (`n=7`) | **`579.2` / `1576.7` (`n=56`)** | **~5.1×** vs `gp=22` |
| `30s_8bot_42` (`1796253899T132323Z`) | `10.8` / `35.5` (`n=18`) | `60.0` / `153.4` (`n=12`) | `39.7` / `39.7` (`n=1`) | **`505.0` / `1034.7` (`n=26`)** | **8.4×–12.7×** |
| `60s_1v7_ms4` (`1796254505T294514Z`) | `33.5` / `137.9` (`n=12`) | `108.6` / `422.1` (`n=13`) | `85.0` / `111.9` (`n=2`) | **`218.5` / `858.5` (`n=32`)** | **~2.6×** vs `gp=22` |

**Exact Root Cause**: At `regions.len() >= 23 && high_support_planets >= 20` (`src/strategy.rs:2737-2758`), `choose_hidden_shot` delegates to `choose_informed_shot(..., false)` (`fast_multishot = false`):
- `search_informed_speed_phase` (`src/strategy.rs:3969-4585`) calls `get_or_build_informed_grid` (`INF_GW=290 × INF_GH=208` = `60,320` cells) keyed by **exact** `(x, y, radius, mass)` floats (`L288`), so every refit thrashes the single-slot `INFORMED_GRID_CACHE` and rebuilds the entire dense grid even for tiny `1e-4` shifts.
- Unlike `gp <= 22` (`fast_order = [20, 15, 25, 12, 30, 10, 40, 50]` at `L2962`), `choose_informed_shot` evaluates slow-first `speed_order = [15, 20, 12, 25, 10, 30, 8, ...]` (`L4671`), up to `10` finalists per speed (`L4086`), 16-angle `WINDOW_BRACKET_OFFSETS` at `dt=0.04` (`L4279`), plus `refine_wire_speed` (`L4553`), and `choose_hidden_multishot` invokes it sequentially up to `cap + 1` times (`L5756-5805`)!

### Time-to-Planet-Awareness & Debris Inflation (`TrialBot01`)
- **`60s` `seed=101`**: `8` @ `2.23s (8 traces)`, `12` @ `4.36s (14)`, `16` @ `7.19s (44)`, `20` @ `9.94s (73)`, `22` @ `14.11s (112)`, `24` @ `20.83s (197)`.
- **`45s` `seed=42`**: `8–12` @ `7.46s (38 traces)`, `16` @ `9.79s (51)`, `20` @ `19.10s (118)`, `22` @ `21.81s (152)`, `24` @ `29.71s (226)`.
- **`30s` `seed=42`**: `8–16` @ `7.63s (50 traces)`, `20–24` @ `15.71s (151)`.
- **`1v7` `60s --multishot 4`**: `8` @ `3.42s (9)`, `12` @ `5.58s (12)`, `16` @ `14.81s (45)`, `20` @ `28.59s (79)`, `22` @ `29.19s (87)`, `23/24` by end of 60s.

**Verified Discovery Bottlenecks**:
1. **Debris `paths_seen` inflation (`3.0×–5.1×`)**: `src/bot.rs:2630` feeds every debris trace (`path.len() >= 5`) into `gravity.observe_path(...)`, incrementing `self.paths_seen += 1` (`src/gravity.rs:1996`). Measured `TrialBot01 max_trace_count / shots.jsonl primary_shots`: **`575 / 165 = 3.48×`** in `60s_8bot_101` (~410 debris), **`367 / 123 = 2.98×`** in `45s_8bot_42` (~244 debris), **`302 / 59 = 5.12×`** in `60s_1v7_ms4` (~243 debris). Early kills push `paths_seen` past `48` after just a handful of primary shots, throttling `discover_matched_filter_planets` and `fit_planets_with_contacts` (`L2506, L2526`) down to **once every 15 traces**, while triggering redundant synchronous refits on debris bursts!
2. **`CELL_SIZE = 100.0` dipole cancellation (`src/gravity.rs:16, 1700, 2921`)**: A `100×100px` cell is larger than an entire planet (`diameter 40–80px`). Traces passing opposite sides of a planet inside the same cell average `mean_ax/mean_ay` toward zero and drop `cached_consistency < 0.55`, hiding the cell from BOTH `discover_matched_filter_planets` (`L1700`) AND `compute_planets` ray-voting (`L2921`), even though `AccelerationCell::raw` (`L168, L196`) already retains up to `RAW_SAMPLES_PER_CELL = 96` un-averaged `(x, y, ax, ay)` points!
3. **Small-planet (`r = 20–26`, `m = 800–1800`) threshold & `18px` grid quantization (`src/gravity.rs:1724, 1744–1884, 2938`)**:
   - In `60s_8bot_101`, planet `#14 (103.1, 96.2, r=26.7)` was literally **impacted at `tick=12`** (`near145 = 15`, `near85 = 8`) yet waited until `trace_count = 112 (14.11s)`! Planet `#12 (1303.7, 512.7, r=21.8)` had `near145 = 11` yet waited until `trace_count = 112 (14.11s)`. In `45s_8bot_42`, `#4 (275.1, 133.9, r=26.4)` had `near85 = 15` (and was impacted at `t=236`) yet waited until `trace_count = 152 (21.81s)`, and `#23 (452.7, 256.4, r=22.4)` had `near145 = 8` yet waited until `trace_count = 118 (19.10s)`.
   - Cause: For `r = 21.8 (m = 1030)`, acceleration satisfies `amag >= 0.08` (`L1724`) only within `d <= 113px`, `inward >= 0.10` (`L1809`) within `101px`, ray-voting `0.16` (`L2938`) within `80px`, and `null_e >= 0.08` / `(null_e - fit_e) >= 0.08` (`L1821, L1879`) starves low-mass planets. Meanwhile the `18px` scan grid (`L1747, L1768`) sits up to `12.7px` off center, causing coarse `clear_sq < (r_est - 0.5)^2` (`L1846`) to false-reject real planets whenever free-space traces pass within `r + 12px`.
4. **Border/edge blind spots**: Real planets spawn up to `y = 1024.2` (`#22` in `45s_8bot_42`) and `x = 1843.4` (`#15`), near `BATTLEFIELD_W = 1885.62, BATTLEFIELD_H = 1060.66` (`src/protocol.rs:11-13`), whereas the matched-filter grid (`L1744–1769`) runs `30.0..=BATTLEFIELD_W - 30.0` at step `18.0` (last grid lines `x = 1848.0, y = 1020.0`), leaving corners under-sampled (`#15 (422.6, 1019.3)` in `60s`, `#6 (1386.3, 1011.2)`, `#12 (1656.8, 1019.7)`, `#22 (1761.7, 1024.2)` in `45s`).
5. **Hardcoded `24` planet count**: `ServerConfig.planet_count` (`src/protocol.rs:122, 135, 326`) is already parsed into `_server_config` (`src/bot.rs:1292, 4585`) on v10 servers, yet `src/gravity.rs:1692, 1920, 2308, 2503, 2903, 2914`, `src/trajectory_fit.rs:12`, and `src/strategy.rs:2737, 2991` hardcode `24`.

### Exact Point-to-Segment Late-Game (`gp >= 22`) Miss Forensics
*Note: Previous discrete-dot `<= 8.0px` attribution misclassified fast shots whose per-frame step (`speed = 20px`) straddled a `PLAYER_RADIUS = 4.0px` (`src/protocol.rs:15`) target midpoint. Below are exact continuous **point-to-segment (`seg_d <= 4.05px`) + server death-tick** measurements:*

1. **Flight-time survival curve (`0933744`)**:
   - `< 35` frames: **`85 / 87 (97.7%)`** combined (`48/50` in `60s`, `20/20` in `45s`, `17/17` in `1v7`).
   - `< 70` frames: **`108 / 123 (87.8%)`** (`58/67` in `60s`, `26/32` in `45s`, `24/24 = 100.0%` in solo `1v7`).
   - `>= 70` frames in 8-bot hidden: **`0 / 35 (0.0%)`** (`0/25` in `60s`, `0/10` in `45s`).
2. **Exact death-timing & miss split across `60s_8bot_101` + `45s_8bot_42` (`gp >= 22`, `84` hits / `50` misses = `62.7%`)**:
   - **`44 / 50 (88.0%)`** had the aimed victim **killed during our projectile's flight** (`31/34` in `60s`, `13/16` in `45s`; `0` died before `launch_tick`).
   - **`33 / 50 (66.0%)`** had the **killing rival shot ALREADY IN FLIGHT (`s_t0 <= launch_tick`)** at the instant our bot launched (`24/31` in `60s`, `9/13` in `45s`)!
   - **`29 / 50 (58.0%)`** literally passed **`seg_d <= 4.05px`** dead-center through the aimed target's ghost (`22/34` in `60s`, `7/16` in `45s`), while another `15 / 50` died slightly earlier before our shot even reached them.
   - **Only `6 / 50 (12.0%)`** missed an enemy that stayed alive through impact (`3/34` in `60s`, `3/16` in `45s`), mainly at `gp = 23` (final undiscovered planet) or slow `sp = 10..12` long arcs (`57–126f`).
   - In `60s_1v7_ms4` (no rival shooters), **`0` moved-target misses** occurred; all **`4 / 4`** late misses happened at **`gp = 23`** (before discovering `#23`) on `97–351` frame paths (`26/26 = 100%` on `gp == 24` or `< 70f`).
3. **Why this happens**: In `src/bot.rs`, hidden mode calls `external_shots.launch_with_acc(..., None)` (`L2177`) with NO gravity model, skips `simulate_live_shot_with_acc` lock prediction (`L2334` gated on `live_informed_cfg`), skips `doomed_by_external` filtering (`L3103, L3168, L4712`), and skips `compute_contender_deconfliction` (`L3115`). Even when all 24 planets are mapped to `0.16px`, 8 blind bots repeatedly fire into already-doomed targets.

---

## 3. Ordered Execution Roadmap (Phases 0–4)

### Phase 0 — Compile-Time Reduction (Execute First to Speed Up Every Iteration)

**Tasks**:
- **`0A` — Profile & Binary Build Tuning (`Cargo.toml`)**:
  - Add `[profile.release-fast]` (`inherits = "release"`, `lto = false`, `codegen-units = 16`, `incremental = true`) for fast edit-compile-trial loops.
  - Benchmark `[profile.release]` with `lto = "thin"` + `codegen-units = 16` vs `codegen-units = 1`: keep `16` ONLY if `1v7` hidden & visible `planning_ms` stay within `<= 3%` of baseline (record both `/usr/bin/time -p` build wall-clock and `planning_ms` before/after).
  - Standardize default trial builds to `cargo build --release --bin newtonwars_bot --bin run_bot_trials` (avoiding link time on the 5 unused helper binaries `round_audit_bot`, `handout_trial_bot`, `run_handout_comparison`, `handout_scorecard`, `server_check`).
- **`0B` — Decouple `src/trials.rs` from `newtonwars_bot` (`Cargo.toml`, `src/lib.rs`, `src/bin/*.rs`)**:
  - Audit note: `trials::*` is imported by **4 files**: `src/bin/run_bot_trials.rs`, `src/bin/run_handout_comparison.rs`, `src/bin/handout_scorecard.rs`, and `tests/bot_tests.rs`.
  - Add in `Cargo.toml`:
    ```toml
    [features]
    default = ["trials"]
    trials = []
    ```
    and set `required-features = ["trials"]` on all 3 trial binaries (`run_bot_trials`, `run_handout_comparison`, `handout_scorecard`), plus `#[cfg(feature = "trials")] pub mod trials;` in `src/lib.rs`.
  - Result: plain `cargo test` compiles and runs all 96 unit/integration tests unchanged; fast bot iteration compiles `cargo build --profile release-fast --no-default-features --bin newtonwars_bot` skipping all `3,632` lines of `src/trials.rs` cleanly while reusing the already-built `./target/release/run_bot_trials`! *(Ensure `newtonwars_bot` has zero `trials::` imports before committing.)*
- **`0C` — Pure Mechanical Module Split (`src/strategy/`, `src/gravity/`, `src/bot/`)**:
  - Split the 3 largest monoliths (`5,882L`, `3,529L`, `5,319L` = `58%` of repo) cleanly into cohesive submodules preserving all `pub` / `pub(crate)` exports and `#[cfg(test)]` tests:
    - `src/strategy.rs` -> `src/strategy/{mod,grid,hidden,informed,slingshot,multishot}.rs`
    - `src/gravity.rs` -> `src/gravity/{mod,discovery,refit,readonly}.rs`
    - `src/bot.rs` -> `src/bot/{mod,cli,deconfliction,ring,session}.rs`
  - **Exit Criteria**: `cargo test` passes (`96/96`, `0` warnings); `/usr/bin/time -p cargo build --release --bin newtonwars_bot --bin run_bot_trials` `< 55s` (from `2m 23s`), incremental hidden-only bot rebuild (`cargo build --profile release-fast --no-default-features --bin newtonwars_bot`) `< 12s`; `planning_ms` regression `<= 3%`.
  - **Rollback Trigger**: Any test failure, compiler warning, or `> 3%` `planning_ms` regression reverts `codegen-units` / fixes visibility immediately before proceeding.

---

### Phase 1 — Hidden Planning Time Reduction (Eliminate the `gp >= 23` Cliff)

**Tasks**:
- **`1A` — Hidden-Specific Fast Mature Solver for `regions.len() >= expected_planets.saturating_sub(1) && high_support >= (expected_planets * 5 / 6)` (`src/strategy.rs:2737-2868`)**:
  - Replace the slow-first generic `choose_informed_shot(..., false)` call at `L2751` with a dedicated hidden-mature fast path (still calling hidden-only helpers, never altering `choose_informed_shot` for visible mode!):
    1. Search **fastest clean speeds first**: `[20.0, 25.0, 15.0, 30.0, 12.0, 10.0, 40.0, 50.0]` (never wasting coarse/fine sweeps on `8, 7, 6, 5` which `L2852` rejects anyway!).
    2. Use a dedicated `HIDDEN_MATURE_GRID_CACHE` (separate from visible `INFORMED_GRID_CACHE` at `L258`) with planet key matching quantized/within `<= 0.05px` pos/rad so tiny `1e-4` LM refit deltas do not rebuild all `60,320` grid points.
    3. Use tighter finalist caps (`4` for primary shot, `2` for `fast_multishot` follow-up legs instead of `10`), skip the 16-offset `WINDOW_BRACKET_OFFSETS` + `refine_wire_speed` pass once a clean direct hit with `flight_frames <= 45.0`, `miss <= 1.2px`, and `±0.03°` neighbor margin is found!
- **`1B` — Single-Sweep `choose_hidden_multishot` & Smart `collect_alternates` Gating (`src/strategy.rs:5650-5821`, `L3140-3360`, `src/bot.rs:3368`)**:
  - Thread `fast_multishot: bool` into `choose_hidden_shot` (`false` on leg 0, `true` on follow-up legs `>= 1`) so follow-up legs skip `alternate_plans`, cap `finalists` at `<= 2`, and stop on the first robust hit (`miss <= 1.5px`, `flight_frames <= 65.0`).
  - Extract up to `cap` per-target coarse winners from leg 0's `eval_hidden_batch_par` sweep where possible, and eliminate the redundant `or_else` second full search (`L5788-5804`) by evaluating `remaining_energy` directly when `rem_enemies.len() >= 2` or reusing stage-1 winners.
  - Once `regions.len() >= expected_planets * 2 / 3`, stop forcing extra speed sweeps (`checked_speeds_with_hit >= 2` at `L3145`) and extra Stage-3 candidates (`refined_alternates.len() >= 2` at `L3353`) solely for `alternate_plans` whenever the primary candidate already achieves a neighbor-robust hit (`miss <= 1.5px`, `flight_frames <= 45.0`).
- **`1C` — Materiality-Gated Invalidation & Debris Throttling (`src/gravity.rs:2654-2657`, `src/strategy.rs:382-404`)**:
  - **CRITICAL GUARDRAIL**: NEVER skip `self.cached_planets = None` while `self.impact_clusters.len() < self.expected_planets`, because `compute_planets()` (`src/gravity.rs:2918-3065`) performs ray-voting discovery inside `planet_regions()`!
  - Once `self.impact_clusters.len() >= self.expected_planets` (or all clusters already saturated), only clear `cached_planets` and call `bump_planet_version()` when cluster count changed or any cluster shifted `>= 0.05px` in center/radius or `>= 0.2%` in mass. Keep `touched_cells` local residual invalidation (`L2658-2665`).
  - In `sync_hidden_grid_with_mode` (`L395-400`), when the planet map is mature (`planets.len() >= expected_planets.saturating_sub(1)` and `!adaptive_enabled`), reuse the cached `HiddenGrid` if `planet_version` & `cells_len` match and `samples.saturating_sub(grid.total_samples) < 64` (preserving exact `samples` equality during early learning and whenever `adaptive_enabled` is true so `cached_hidden_grid_metadata` tests remain exact).
- **`1D` — Per-Bot Thread Budgeting in `run_bot_trials` (`src/trials.rs`, `src/thread_pool.rs:67`)**:
  - Plumb `--bot-threads N` in `run_bot_trials` via each spawned bot's existing `--threads N` flag / `NW_THREADS` env var (`src/thread_pool.rs:67`).
  - Benchmark BOTH default threads and `--bot-threads 1` on 8-bot trials plus full-thread `1v7` so algorithmic latency gains (`1A–1C`) are measured cleanly separately from 64-on-8 CPU oversubscription.
- **Phase 1 Exit Criteria**: `1v7` hidden `gp >= 23` mean `planning_ms < 45ms` (from `218.5ms`), overall `1v7` mean `< 40ms` (from `152.2ms`); 8-bot hidden `gp >= 23` mean `< 120ms` / max `< 450ms` (from `505–579ms` / `1035–1812ms`) with zero hit-rate or planet-accuracy regression.

---

### Phase 2 — Faster Planet Discovery (Cut Time-to-20 / Time-to-24 ~2× with `0.00` FP)

**Tasks**:
- **`2A` — Parameterize `expected_planets` & Separate `primary_paths_seen` from Debris Inflation (`src/bot.rs`, `src/gravity.rs`, `src/strategy.rs`)**:
  - Plumb `expected_planets` from `ServerConfig.planet_count` (`src/protocol.rs:122`, `src/bot.rs:4585`, default `24` on v9) into `GravityField` and `choose_hidden_shot` (replacing hardcoded `24`, `>= 23`, `>= 20`, `< 24`). Also raise `MAX_FITTED_PLANETS` / bounds cleanly if `expected_planets > 24` (up to `64`).
  - Pass `is_debris: bool` into `GravityField::observe_path` (or add `observe_path_with_kind`) and track `primary_paths_seen` separately from total `paths_seen`: debris traces still feed `cells` and `free_space` (never starving acceleration samples), while **periodic discovery, LM fitting, and `rr_idx` refit cadences drive off `primary_paths_seen`** instead of debris-inflated `paths_seen`!
  - Run `discover_matched_filter_planets` every `2` primary paths (`primary <= 30`) and every `4` primary paths (`31..=100`) while `impact_clusters.len() < expected_planets`, plus immediately on any primary trace injecting high unexplained residual (`residual >= 2.0 * MIN_SOURCE_ACCELERATION`) in sparse cells. Trigger `fit_planets_with_contacts` whenever discovery adds new clusters (guarded by `filter_planet_geometry` + `holdout_accepts_planets`).
- **`2B` — Eliminate `100×100` Dipole Cancellation & Fix Small-Planet / Edge Blind Spots (`src/gravity.rs:1691-1973, 2918-3065`)**:
  - In `discover_matched_filter_planets` (`L1698-1727`) and `compute_planets` ray-voting (`L2918-2948`), aggregate residuals over **`50×50` sub-cell bins** derived from `AccelerationCell::raw` (`L168`, up to 96 points/cell) rather than only `100×100` `mean_ax/mean_ay`: traces passing opposite sides of a planet inside one `100×100` cell remain separated instead of averaging to zero and getting rejected by `cached_consistency < 0.55`! Keep single-sample sub-cells eligible when corroborated by `>= 2` paths or `>= 3` neighboring sub-cells.
  - Extend the matched-filter scan bounds (`L1744-1769`) from `30..BATTLEFIELD-30` (`18px` step) to **`22.0..=BATTLEFIELD_W - 22.0` / `22.0..=BATTLEFIELD_H - 22.0` at step `14.0`** (reaching edge planets at `y = 1024`, `x = 1843`), and relax coarse-grid `clear_sq` pre-rejection (`L1846`) from `(r_est - 0.5)^2` to `(r_est - 9.0).max(12.0)^2` so an off-center `14px` grid node isn't falsely culled before post-refit exact geometry checks (`cluster_fit_valid` at `L1940` + `max_clear_radius`).
  - Tune small-planet (`r = 20..26`, `m = 800..1800`) sensitivity: lower `res_samples` threshold (`0.06` vs `0.08`), inward vote magnitude (`0.075` vs `0.10`), `null_e` / `(null_e - fit_e)` (`0.035` vs `0.08`), and ray-voting `magnitude >= 0.11` (`L2938`), **while keeping** `inward >= 3 && inward > outward * 2`, `reduction >= 0.55`, `fit_loss < null_loss * 0.65`, `max_clear_radius`, and `cluster_fit_valid` to guarantee `0.00` false positives.
- **`2C` — Coverage-Aware Observation Retention & Debris Cap (`src/gravity.rs:95-127`)**:
  - In `retain_diverse_trajectory_observations` (`MAX_OBSERVATIONS = 48`), add a strong priority bonus for trajectories passing within `150px` of `hits <= 1` clusters or top-magnitude uncovered residual pockets, and prevent short/low-speed debris traces from evicting long cross-arena primary paths (e.g., cap non-primary/short traces or give primary traces higher retention floor).
- **`2D` — Peer-Gated Early Info-Gain Probes & Quiet-Lobby Deadlock Escape (`src/strategy.rs:5678-5742, 2378`, `src/bot.rs:3653-3704`)**:
  - Bias `exploration_shot` and opening `choose_hidden_multishot` spreads (`regions.len() < expected_planets / 2`) by how many unmapped (`0`-sample) `100×100` `gravity.cells` along enemy/limb corridors the arc sweeps; only expand opening spreads from 2 to 3–4 shots when peer activity is low (`active_peers <= 2` or external traces in last 2s `< 4`), avoiding extra energy drain in active 8-bot games.
  - Quiet-lobby deadlock fix (`src/bot.rs:3653-3704`): when `!use_planets` defers `!choice.verified_hit` repeatedly for `> 1.5s` while `regions.len() < expected_planets.saturating_sub(2)` and no external `ShotFin` arrived in the last `1.5s`, allow one bounded exploration probe (`speed >= 10.0`, biased toward unmapped cells and avoiding known obstacles) so solo `1v7 --multishot 1` never stalls at `paths_seen = 6`.
- **Phase 2 Exit Criteria**: `TrialBot01` reaches `20/24` in **`< 8s`** and `24/24` in **`< 14s`** across both `seed=42` (`45s`) and `seed=101` (`60s`), `matched = 24.00/24`, **`fp = 0.00`**, `mean_pos_err <= 0.30px`; `1v7 --multishot 1` breaks past 6 shots (`>= 20` launches, `>= 18/24` planets, `0.00` FP). Add targeted unit/oracle tests in [`tests/hidden_planet_geometry.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_planet_geometry.rs) for opposite-side dipole cancellation, `r = 21` small planets, and border `y = 1024` planets.

---

### Phase 3 — Late-Game Hidden Hit Rate Boost (Target: `75–85%+` on `gp >= 22`)

*(Strictly hidden-mode only — ZERO behavioral changes when `use_planets == true`.)*

**Tasks**:
- **`3A` — Confidence-Gated Blind Learned-Field `FlightTracker` & Soft Contender Deconfliction (`src/bot.rs:2172, 2333-2396, 2419, 3086-3131, 3167, 4712`)**:
  - Directly targets the verified **`88%` victim-died-in-flight (`66%` rival killer ALREADY IN FLIGHT at launch)** late-game misses.
  - Once `!use_planets && hidden_layout` has a mature learned map (`learned_regions.len() >= expected_planets.saturating_sub(4)` and `high_support >= (expected_planets * 2 / 3)`), construct `learned_planets` strictly from `gravity.planet_tuple()` (NEVER `planets` or `comparison_truth_planets`).
  - Feed `launch_acc` / `end_acc` (`L2172, L2419`) and run `simulate_live_shot_with_acc` on `!is_debris` opponent `ShotBegin` events (`L2334`) with **strict confidence gating** so imperfect maps never falsely lock live enemies: lock `cand` ONLY when `target_index >= 0 && miss_dist <= 3.2 && flight_frames <= 75.0`, with short expiry `now_b + flight_frames / hz.max(15.0) + 0.6` (immediately invalidated on `ShotFin` or `player_moved`).
  - Enable `doomed_by_external` filtering in mature hidden mode (`L3103, L3168, L4712`) WITH a fallback (if every live enemy is locked, allow best candidate so the bot never freezes on uncertain locks), and apply soft target weights from `compute_contender_deconfliction` (without visible mode's hard `retain` stall at `L3241`) to stop 8 blind bots piling onto the same enemy.
- **`3B` — Hidden Flight-Time Discipline & Energy-Rate-Aware Fast-Shot Hold (`src/strategy.rs:3108, 3305, 3550`, `src/bot.rs`)**:
  - Increase `ff_weight` in mature hidden scoring (`regions.len() >= expected_planets * 3 / 4`, `min_slingshots == 0`) from `0.07` to `0.25–0.35`, and heavily penalize/reject unengaged direct hidden shots with `flight_frames > 68.0` (`0 / 35 = 0.0%` baseline hit rate in 8-bot hidden) whenever faster options or short holds exist.
  - Add an **energy-rate-aware bounded fast-shot recharge hold**: estimate `energy_rate_est` from `OwnEnergy` deltas (`src/bot.rs:3014`, clamped `[0.5, 25.0]` e/s). If `min_slingshots == 0`, `!engaged`, `!stalled_below_10`, and the best available direct shot at current energy has `flight_frames > 65.0` (e.g., `energy == 10..14` settling for a `10`-speed `100f` arc), test `projected_energy = (energy + 0.8 * energy_rate_est).min(25.0)`: ONLY if `projected_energy >= energy + 4.0` AND `projected_energy` unlocks a direct `< 55f` shot, hold fire up to `<= 0.8s` (bounded per target/origin so low-rate servers `rate = 3..5` never stall!).
- **`3C` — Unified Per-Planet Clearance Padding & `±3%` Mass Perturbation Guard (`src/strategy.rs:2741-2749, 2884-2904`, `src/hidden_wire.rs:123-139`)**:
  - Extend per-planet contact-evidence padding (already used at `gp >= 23`: `+4.5 / +2.8 / +1.8`) to the `gp < 23` hidden path (`L2884-2904`) and `dynamic_wire_margin` (`src/hidden_wire.rs:123-139`): `hits >= 3 -> +1.5..2.0`, `hits == 2 -> +3.0..3.5`, `hits == 1 -> +5.0`, `hits == 0 -> +8.0..9.5`, opening fast direct lanes around converged planets early without relaxing guardrails on low-support planets.
  - For late hidden wire finalists with `flight_frames > 35.0`, run a fast `±3%` mass perturbation check (`2` extra `dt=0.04` evaluations on top 2–3 finalists, `< 0.5ms`) preferring candidates remaining `<= PLAYER_RADIUS` over razor-thin slingshot grazers.
- **Phase 3 Exit Criteria**: 8-bot hidden `gp >= 22` hit rate rises from `61.9–63.0%` to **`75–85%+`**, overall `45s` / `60s` hidden hit rate reaches **`65–72%+`**, `1v7` hidden `60s --multishot 4` reaches **`>= 75%`** / `45+ kills/min`, `0` self-hits, `0` visible regressions.

---

### Phase 4 — Final Verification, QA Audit & Sign-Off
1. Run `cargo test` (`0` warnings, all unit + integration tests passing) and timed release build check (`0` warnings).
2. Run the full sequential benchmark matrix (**Section 5**): visible (`4-bot ms=0`, `1v3 ms=1..3`, `1v7 ms=1,4`) + hidden (`30s`, `45s`, `60s`, `1v7 ms=1,4` + `--bot-threads 1` comparison).
3. Run read-only QA audit (`openai/gpt-6.2-sol --variant xhigh` or direct read-only audit): blind `--compare-real-planets` isolation, finiteness, speed discipline, protocol/ack/ring safety, `0` external deps, `/home/xyz00777/git/NewtonWars` clean.
4. Update the Live Progress Ledger (**Section 7**) and commit cleanly.

---

## 4. Key Code & Test Locations

- **Protocol & Config**: [`src/protocol.rs`](file:///home/xyz00777/git/newtonwars_bot/src/protocol.rs#L114-L135) (`PLAYER_RADIUS = 4.0`, `ServerConfig.planet_count`, `BATTLEFIELD_W/H`)
- **Main Bot Loop & Deconfliction**: [`src/bot.rs`](file:///home/xyz00777/git/newtonwars_bot/src/bot.rs#L985) (`run`, `compute_contender_deconfliction`, `OwnRingSlot`, `clear_own_ring_slot`, `update_energy_stall_below_10`, `_server_config`, `external_shots`, `ShotBegin`/`ShotFin`/`OwnEnergy`)
- **Hidden Strategy & Multishot**: [`src/strategy.rs`](file:///home/xyz00777/git/newtonwars_bot/src/strategy.rs#L2701-L3550) (`choose_hidden_shot`, `choose_hidden_multishot`, `exploration_shot`, `sync_hidden_grid_with_mode`, `choose_informed_shot_impl`, `get_or_build_informed_grid`, `hidden_physics_risk`)
- **Hidden Wire Verification**: [`src/hidden_wire.rs`](file:///home/xyz00777/git/newtonwars_bot/src/hidden_wire.rs#L123-L330) (`validate_hidden_wire_plan`, `dynamic_wire_margin`, `retry_hidden_route`)
- **Gravity Discovery & Caching**: [`src/gravity.rs`](file:///home/xyz00777/git/newtonwars_bot/src/gravity.rs#L1691-L3065) (`observe_path`, `discover_matched_filter_planets`, `compute_planets`, `merge_overlapping_clusters`, `filter_planet_geometry`, `retain_diverse_trajectory_observations`, `AccelerationCell::raw`, `ReadonlyFieldEvaluator`, `bump_planet_version`)
- **Joint Planet Trajectory Optimizer**: [`src/trajectory_fit.rs`](file:///home/xyz00777/git/newtonwars_bot/src/trajectory_fit.rs#L1-L250) (`fit_planets_with_contacts`, `holdout_accepts_planets`)
- **Blind Planet Comparison**: [`src/planet_eval.rs`](file:///home/xyz00777/git/newtonwars_bot/src/planet_eval.rs#L131-L250) (`compare_planets`, `compare_field_acceleration_with_regions`)
- **Thread Pool**: [`src/thread_pool.rs`](file:///home/xyz00777/git/newtonwars_bot/src/thread_pool.rs#L62-L80) (`NW_THREADS`)
- **Trial Harness & CLI Binaries**: [`src/trials.rs`](file:///home/xyz00777/git/newtonwars_bot/src/trials.rs), [`src/bin/run_bot_trials.rs`](file:///home/xyz00777/git/newtonwars_bot/src/bin/run_bot_trials.rs), [`src/bin/run_handout_comparison.rs`](file:///home/xyz00777/git/newtonwars_bot/src/bin/run_handout_comparison.rs), [`src/bin/handout_scorecard.rs`](file:///home/xyz00777/git/newtonwars_bot/src/bin/handout_scorecard.rs)
- **Tests**: [`tests/bot_tests.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/bot_tests.rs), [`tests/hidden_adaptive_gravity.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_adaptive_gravity.rs), [`tests/hidden_gravity_eligibility.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_gravity_eligibility.rs), [`tests/hidden_gravity_oracle.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_gravity_oracle.rs), [`tests/hidden_planet_geometry.rs`](file:///home/xyz00777/git/newtonwars_bot/tests/hidden_planet_geometry.rs)

---

## 5. Standard Verification & Upgraded Forensic Telemetry Commands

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

### Upgraded Python Forensic Parser (Exact Point-to-Segment + Death Timing + `gp` Cliff)
Run against one or more `trial-results/<RUN_DIR>` directories produced by `--variant hidden --compare-real-planets`:

```bash
python3 - <<'PY' trial-results/<RUN_DIR>
import glob, json, math, os, sys

def pt_seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

def min_seg_dist(px, py, pts):
    if not pts:
        return 1e9, -1
    best = math.hypot(px - pts[0][0], py - pts[0][1])
    best_i = 0
    for i in range(len(pts) - 1):
        d = pt_seg_dist(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        if d < best:
            best, best_i = d, i
    return best, best_i

def fmt(arr):
    h = sum(1 for x in arr if x.get("opponent_hit"))
    return f"{h}/{len(arr)} ({100.0 * h / len(arr):.1f}%)" if arr else "0/0 (-)"

for d in sys.argv[1:]:
    with open(os.path.join(d, "summary.json")) as f:
        v = json.load(f)["variants"][0]
    with open(os.path.join(d, "hidden", "shots.jsonl")) as f:
        shots = [json.loads(line) for line in f if line.strip()]
    resolved = [x for x in shots if x.get("status") == "resolved"]

    deaths = []
    for sh in shots:
        if sh.get("opponent_hit") or sh.get("self_hit"):
            vx, vy, hpl = sh.get("victim_x"), sh.get("victim_y"), sh.get("hit_prefix_length")
            if vx is not None and vy is not None and hpl is not None:
                t0 = sh.get("tick", 0)
                deaths.append((t0 + hpl, vx, vy, t0))

    launches, pms_all, milestones, max_tc = {}, [], {}, 0
    for lf in sorted(glob.glob(os.path.join(d, "hidden", "TrialBot*.log"))):
        bn = os.path.basename(lf).replace(".log", "")
        arr, cur = [], None
        with open(lf) as f:
            for line in f:
                if line.startswith("NW_LAUNCH "):
                    cur = json.loads(line[10:])
                    if bn == "TrialBot01":
                        tc = cur.get("trace_count", 0)
                        max_tc = max(max_tc, tc)
                        ngp = len(cur.get("gravity_planets", []))
                        for m in (8, 12, 16, 20, 22, 24):
                            if ngp >= m and m not in milestones:
                                milestones[m] = (round(cur["timestamp"], 2), tc)
                elif line.startswith("aiming with ") and cur is not None:
                    pms = None
                    for tok in line.replace(",", " ").replace(")", " ").split():
                        if tok.startswith("planning_ms="):
                            try:
                                pms = float(tok.split("=")[1])
                                pms_all.append(pms)
                            except Exception:
                                pass
                    cur["_pms"] = pms
                    arr.append(cur)
                    cur = None
        launches[bn] = arr

    idx = {bn: 0 for bn in launches}
    buckets = {"<16": [], "16..21": [], "22": [], ">=23": []}
    late, late_lt35, late_lt70, late_ge70 = [], [], [], []
    seg_le4, died_flight, killer_in_flight, alive_miss = 0, 0, 0, 0

    for sh in shots:
        bn = sh["name"]
        i = idx.get(bn, 0)
        idx[bn] = i + 1
        jl = launches.get(bn, [])[i] if i < len(launches.get(bn, [])) else None
        if not jl:
            continue
        ngp = len(jl.get("gravity_planets", []))
        bk = "<16" if ngp < 16 else ("16..21" if ngp <= 21 else ("22" if ngp == 22 else ">=23"))
        buckets[bk].append((sh, jl))
        if sh.get("status") != "resolved" or ngp < 22:
            continue
        late.append(sh)
        pts_len = sh.get("path_points", 0)
        if pts_len < 35:
            late_lt35.append(sh)
        if pts_len < 70:
            late_lt70.append(sh)
        else:
            late_ge70.append(sh)
        if not sh.get("opponent_hit"):
            tx, ty = jl["target"]
            path = sh.get("path", [])
            sd, best_i = min_seg_dist(tx, ty, path)
            t0 = sh.get("tick", 0)
            t_closest = t0 + (best_i if best_i >= 0 else len(path))
            if sd <= 4.05:
                seg_le4 += 1
            matches = [
                (dt, s_t0) for dt, vx, vy, s_t0 in deaths
                if math.hypot(vx - tx, vy - ty) <= 6.0 and (t0 - 120) <= dt <= (t_closest + 5)
            ]
            if matches:
                dt, s_t0 = max(matches, key=lambda x: x[0])
                if dt > t0:
                    died_flight += 1
                if s_t0 <= t0:
                    killer_in_flight += 1
            else:
                alive_miss += 1

    late_misses = sum(1 for x in late if not x.get("opponent_hit"))
    ratio = max_tc / len(shots) if shots else 0.0
    print(f"=== {d} ===")
    print("  launches=", v["server_launches"], "resolved=", v["resolved_launches"],
          "hits=", v["opponent_hit_shots"], "rate=", round(v["opponent_hit_rate"], 4),
          "early_exits=", v["early_exits"])
    print("  seq splits: <=20:", fmt(resolved[:20]), "21+:", fmt(resolved[20:]), "36+:", fmt(resolved[35:]))
    print("  gp>=22:", fmt(late), "<35f:", fmt(late_lt35), "<70f:", fmt(late_lt70), ">=70f:", fmt(late_ge70))
    print(f"  gp>=22 miss split (n={late_misses}): seg<=4.05={seg_le4}, died_in_flight={died_flight}, killer_already_in_flight={killer_in_flight}, alive_miss={alive_miss}")
    for bk in ("<16", "16..21", "22", ">=23"):
        pvs = [jl["_pms"] for _, jl in buckets[bk] if jl.get("_pms") is not None]
        pm_s = f"{sum(pvs)/len(pvs):.1f}/{max(pvs):.1f}ms (n={len(pvs)})" if pvs else "n/a"
        print(f"  gp {bk:6s}: planning mean/max={pm_s}")
    if pms_all:
        print(f"  planning_ms overall: mean={sum(pms_all)/len(pms_all):.1f} max={max(pms_all):.1f} n={len(pms_all)}")
    print(f"  TrialBot01 milestones: {milestones} | trace/shot_ratio={ratio:.2f}x ({max_tc}/{len(shots)})")
    print("  planet_accuracy:", v.get("planet_accuracy"))
PY
```

---

## 6. OpenCode Luna 5 xhigh Subagent Prompt Template

Write each subtask prompt to a scratch file and execute via `opencode run --pure --auto -m openai/gpt-5.6-luna --variant xhigh "$(cat /tmp/subtask_prompt.txt)"`:

```text
Work in /home/xyz00777/git/newtonwars_bot.
You are implementing Subtask <SUBTASK_ID> from docs/hidden-mode-improvement-plan.md.

Environment:
export PATH="/nix/store/c2ii5nkzv440xj9igxsd49i8f5y2vr6f-cargo-1.99.1/bin:/nix/store/zhr33g0ywz0jw6f4gja3j3pqm8a0sf87-rustc-wrapper-1.99.1/bin:/nix/store/ii6p6kc1brz3vycqg88q4zb4xd2dmqwp-gcc-wrapper-16.2.0/bin:$PATH"

Hard Invariants:
1. Hidden-mode only for all behavioral changes (visible informed mode must remain 100.0% non-regressed).
2. Pure std-only Rust: Cargo.toml / Cargo.lock must have 0 external crate dependencies.
3. 0 compiler warnings on `cargo test` and release builds.
4. `--compare-real-planets` (`comparison_truth_planets`) is telemetry-only; never leak it into planets, GravityField, FlightTracker, or aiming.
5. NEVER read/modify /home/xyz00777/git/NewtonWars or leave temporary files/logs in git.

Scope — Modify ONLY:
<TARGET_FILES>

Task Details:
<EXACT_CHANGES>

Verification Required Before Replying:
1. Run `cargo test` and verify 0 failures and 0 compiler warnings.
2. Add/update focused unit or integration tests covering <EXACT_BEHAVIOR>.
3. Leave the tree cleanly formatted with no unintended edits.
```

---

## 7. Live Progress Ledger (Update After Every Completed Step)

### Environment / Blocker Notes
- **Default-enabled validation:** 100 tests passed serially; one microbenchmark was ignored. A 30 s four-bot hidden smoke trial completed with 46 launches, 10 opponent hits and no self-hits. The live fit gate requires a newly accepted primary shot at a scheduled milestone; unclassified callers of `observe_path` keep their existing cadence. Smoke logs: `/tmp/opencode/nw-default-final-smoke`.
- **SIMD and debris-cadence follow-up:** SSE2 fixed hidden-grid gravity precompute now auto-dispatches by runtime feature detection whenever inputs are finite; the scalar path remains for unsupported architectures, Miri, and non-finite inputs. No `NW_SIMD_GRAVITY` override remains. Direct SSE2 bit-for-bit row parity is covered; the release kernel microbenchmark measured 2.45–3.36× speedup. Miri was unavailable in the earlier validation. Primary-shot trajectory fitting now always uses the primary-trace cadence (every 3 through 24, every 6 through 48, then every 15); debris remains learning evidence without advancing it. No `NW_GRAVITY_FIT_CADENCE` override remains. Server planet-count plumbing remains open. Full serial suite: 99 passed, one ignored microbenchmark (historical validation).
- **Follow-up live trials:** 45 s, eight active bots, seed 42, two threads/bot. Previous binary (different build profile): 57/102 hits and 212.89 ms mean planning; same new binary with both changes off: 29/58 and 155.39 ms; SIMD only: 30/59 and 229.69 ms; SIMD plus cadence: 53/94 and 249.38 ms. SIMD plus cadence matched 23.38/24 planets with zero false positives. The kernel gain did not translate into a planning-time gain in these runs; planning means cover different shot and map-maturity mixes. The 30 s informed check resolved 52/52 as opponent hits with no self, planet, or bounds terminals. Logs: `/tmp/opencode/nw-simd-pass-*`.
- **Measured implementation pass (2026-12-03, base `863dd69`, i7-1185G7):** Added the opt-in `release-fast` profile and default-on `trials` feature (0A/0B); kept production release codegen unchanged because the ThinLTO 16-unit comparison exceeded the 3% hidden planning regression threshold (147.74 vs 130.77 ms). Clean baseline bot + harness build took 231.18 s; a final incremental native bot-only rebuild took 67.56 s, above the 12 s target. Neither measures the same build scope. The module split (0C) was not done.
- **Planner work (partial 1A/1B):** Added a mature learned-field fast path and reduced redundant follow-up search. Full serial suite: 96 passed. Seed 42, 60 s, 1v7, multishot 4, four bot threads: baseline 6/23 hidden hits, 18/24 matched planets and 1 false positive; final native 14/30, 22/24 and 0; final portable x86-64 21/39, 23/24 and 0. Hidden mean planning time was 130.77 / 121.40 / 166.43 ms respectively. Informed opponent hit rate was 100% in all three runs with no self, planet, or bounds terminals. This sample did not validate the mature-map latency target. A previous run reversed the native/portable latency ordering, so no new x86-specific instructions or defaults were added.
- **Black-box duels:** Two 30 s hidden games per opponent at seed 42, swapping seats. Final native candidate tied the baseline 1–1 (4–4 total points), beat NewtonBot 2–0 (8–0), and lost to Einsteinbot 0–2 (0–8). Third-party scores came from raw `BOTTEST_SCORE` events because the artifact exporter rejects legal negative launch angles. Final artifacts are in `/tmp/opencode/final-nw-*`, `/tmp/opencode/final-rival-*`, and `/tmp/opencode/nw-confirm-einstein-*`. Opponent strategies were not inspected. 1C–4 and the full benchmark matrix remain open.
- Check `opencode models` / run a minimal smoke check on `openai/gpt-5.6-luna --variant xhigh` before starting Phase `0A` (on `2026-12-02T23:38Z`, `openai/gpt-6-luna` and `openai/gpt-6.2-sol` hit usage limits).
- `.cargo/config.toml` already enables `rustflags = ["-C", "target-cpu=native"]`; no `lld` / `ld.lld` / `mold` linker binary is present.

### Phase Status Table

| Phase / Item | Status | Commit SHA | OpenCode Session | Key Metrics Delta | Notes / Next Action |
|---|---|---|---|---|---|
| Baseline Code | `DONE` | `0933744` | `ses_dc792b51bffea8jhattA4PR27G` (`gpt-6-luna`) | `96/96` tests (`0` warn); `2m23s` LTO `--bins`; visible `100%`; hidden `60s` `54.0%`, `45s` `44.1%`, `30s` `51.9%`, `1v7 ms4` `68.5%`; `gp>=23` cliff `505–579ms` | Verified code baseline |
| Plan Audit & Upgrade | `DONE` | `863dd69` | — | Fixed `seg<=4.05px` + death forensics (`88%` victim died in flight, `66%` rival already in flight), added `gp>=23` cliff, debris `3–5.1×` inflation, `cell.raw` dipole cancellation, 3-bin `trials` scope | Current comparison artifacts use the frozen bot and harness at `/tmp/opencode/nw-baseline/release/` |
| `0A` Profile & `--bin` build tuning | `IN PROGRESS` | `bce3e0e` | — | `release-fast` added; 16-unit ThinLTO did not meet the hidden runtime threshold in the measured run | Production profile unchanged; `<55s` release target not demonstrated |
| `0B` Feature-gate `src/trials.rs` | `DONE` | `bce3e0e` | — | Bot built with `--no-default-features`; all 96 default-feature tests passed serially in the initial pass | All three trial binaries require `trials` |
| `0C` Module split (`strategy/`, `gravity/`, `bot/`) | `NOT STARTED` | — | — | Target: `< 12s` incremental rebuild, `96/96` tests (`0` warn) | Pure mechanical refactor; zero behavior change |
| `1A` Hidden-mature fast solver (`>=N-1` planets) | `IN PROGRESS` | `581912e` | — | Implemented fast-first mature path and tolerance-based cache; mature latency target unverified | Validate with trials that reach `gp>=23` |
| `1B` Single-sweep multishot & `collect_alternates` gate | `IN PROGRESS` | `581912e` | — | Reduced redundant follow-up search | Single-sweep target not verified |
| `1C` Safe materiality invalidation & debris throttling | `NOT STARTED` | — | — | Target: `3–4×` fewer `HiddenGrid` rebuilds | Only gate `cached_planets` after `clusters >= expected_planets`; reuse `HiddenGrid` `<64` delta when mature |
| `1D` `--bot-threads N` budgeting in `run_bot_trials` | `NOT STARTED` | — | — | Target: `1v7` `<45ms` / `<40ms` overall; `8-bot` `<120ms` mean | Wire through `--threads`/`NW_THREADS`; log both default & `--bot-threads 1` |
| `2A` `ServerConfig.planet_count` + `primary_paths_seen` | `IN PROGRESS` | `45d5a22` | — | Primary-trace cadence implemented; debris remains evidence | Parameterize `24` -> `expected_planets` and validate discovery timing across seeds |
| `2B` `cell.raw` `50×50` sub-cells, small-planet & border discovery | `NOT STARTED` | — | — | Target: end dipole cancellation & `r=20–26` / border lag | Sub-cell matched filter + relaxed pre-clear + `22..W-22` `14px` scan (`0.00` FP) |
| `2C` Coverage-aware observation retention & debris cap | `NOT STARTED` | — | — | Target: preserve constraints near `hits<=1` & sparse pockets | Prevent debris eviction of long primary paths |
| `2D` Peer-gated early spread & quiet-lobby escape | `NOT STARTED` | — | — | Target: `20/24 <8s`, `24/24 <14s`; fix `1v7 ms1` 6-shot stall | Info-gain sweep; `>1.5s` deferral escape when lobby quiet |
| `3A` Confidence-gated blind `FlightTracker` & deconfliction | `NOT STARTED` | — | — | Target: eliminate bulk of `66%` already-in-flight duplicate misses | Strictly blind `gravity.planet_tuple()`, `miss<=3.2 && ff<=75`, short lock, soft deconfliction |
| `3B` Flight-time discipline & rate-aware fast-shot hold | `NOT STARTED` | — | — | Target: shift `>=70f` (`0%`) to `<45f` (`97.7%`) | `ff_weight` `0.25–0.35`, reject unengaged `>68f`, `energy_rate_est`-gated `<=0.8s` hold |
| `3C` Unified per-planet clearance & `±3%` mass guard | `NOT STARTED` | — | — | Target: unlock fast direct lanes early, drop chaotic grazers | Extend `hits`-scaled padding to `gp<23` & `hidden_wire` + top-candidate perturbation check |
| `4` Final verification matrix, QA audit & sign-off | `NOT STARTED` | — | — | Target: `75–85%+` `gp>=22` hidden, `0` visible reg, `PASS` QA | Run Section 5 suite & read-only QA |
