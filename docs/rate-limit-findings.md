# NewtonWars Rate-Limit & Kick Threshold Findings Report

## Executive Summary

Neither `13.5 B/s` nor `~600`-per-time-window is the server-side in-connection rate-limit kick threshold in `../NewtonWars`:

1. **In-connection rate-limit kicks (`connection[k].limit`)** are governed by a **per-connection byte token bucket** initialized and capped at **`512` bytes** (`../NewtonWars/network.c:52, 193-195, 591`), refilling by **`+1` byte every `3` `stepNetwork()` ticks** (`update_limits()` at `../NewtonWars/network.c:180-199`, invoked at `539`), and **kicking immediately when `connection[pi].limit < 0`** after `recv()` (`../NewtonWars/network.c:626-648`). At nominal **60 Hz VSync** (`../NewtonWars/README.md:10`, `../NewtonWars/network.c:576`, `../NewtonWars/simulation.c:426, 451`), the sustained server refill rate is **`60 / 3 = 20.0 B/s`** (or `sim_hz / 3.0` B/s on non-60 Hz servers).
2. **The `600` constant (`block_list[16]`)** is a **per-IP reconnect cooldown measured in `stepNetwork()` ticks (`600` ticks = `10.0 s` at 60 Hz)** (`../NewtonWars/network.c:58-62, 69, 122-145, 163-178, 571-577`), NOT an active-connection kick limit. It refuses new TCP connections from non-local IPs that reconnect before `600` ticks expire — and **resets `block_list[i].time = 600`** on every premature retry (`../NewtonWars/network.c:133`).
3. **`13.5 B/s`** existed only as `newtonwars_bot`'s previous hard-coded client-side remote default (corresponding to `40.5 Hz`, `32.5%` below nominal 60 Hz `20.0 B/s`, yet unsafe below `40.5 Hz`).

Following this investigation, `newtonwars_bot` was updated to fix remote reconnect `block_list` poisoning (including `sim_hz`-informed cooldowns and retry escalation on degraded `< 55 Hz` servers), decouple short planner retry timers from `u\n` network polling, guard the unengaged energy poll with `POLL_RESERVE`, raise the nominal 60 Hz remote default to `18.0 B/s` (`90%` of `20.0 B/s`) paired with adaptive downward clamping from `rate_hz_samples` (including short `>= 4`-point `ShotFin` traces and exact recovery to `base_byte_rate`), and align loopback detection and wire-name/animation sanitization with `../NewtonWars`.

---

## 1. `../NewtonWars` Server Rate-Limiting, Cooldowns, and Kick Mechanics

All network traffic in `../NewtonWars` uses TCP `SOCK_STREAM` on port `3490` (`../NewtonWars/network.c:40-41, 240-241`). No UDP, WebSocket, or authentication layer exists.

### 1.1 Main Loop & Tick-Rate Coupling (`main.c`, `config.c`, `simulation.c`, `README.md`)

- **Frame-driven network ticking**: `main()` (`../NewtonWars/main.c:24-54`) runs an infinite loop calling `stepNetwork()` (`37`), `stepSimulation()` (`38`), `stepDisplay()` (`45`), and `millisleep(conf.throttle)` if `conf.throttle > 0` (`47-50`).
- **Non-blocking `select()`**: `stepNetwork()` sets `tv.tv_sec = 0; tv.tv_usec = 1;` (`1 µs` timeout, `../NewtonWars/network.c:542-545`), so `stepNetwork()` runs once per main-loop iteration rather than on wall-clock timers.
- **60 Hz VSync assumption**: `../NewtonWars/README.md:10` states `"NewtonWars assumes vsync is enabled"`; `network.c:576` divides `blocked` ticks by `60.0f` to log seconds; `simulation.c:426, 451, 476` computes `conf.roundTime * 60`, `conf.rate / 60.0`, and `20 * 60`.
- **`fastmode` / `throttle` sensitivity**: When `conf.fastmode != 0` (`../NewtonWars/main.c:39-44`, currently defaulted to `1` in uncommitted `../NewtonWars/config.c:75`, vs `0` in upstream `HEAD` / `config.c:40`), `stepDisplay()` and `millisleep(conf.throttle)` are skipped on 99 of every 100 loop iterations, driving `stepNetwork()` far above 60 Hz. Conversely, software rendering, `--throttle`, or a `< 60 Hz` display slows `stepNetwork()` below 60 Hz, scaling all tick-based limits (`update_limits`, `update_block_list`, `update_timeouts`) linearly with actual loop frequency `sim_hz`.

### 1.2 Per-Connection Byte Token Bucket (`connection[k].limit`)

- **Initialization & Cap**: On `accept()`, `connection[k].limit = 512` (`../NewtonWars/network.c:591`).
- **Refill**: `stepNetwork()` calls `update_limits()` once per tick (`../NewtonWars/network.c:539`). Using a shared `static int counter`, every 3rd call (`counter % 3 == 0`) adds `+1` byte to every active `connection[k]` and clamps at `512` (`../NewtonWars/network.c:180-199`).
  - Effective refill rate: **`1/3` byte per `stepNetwork()` tick** = `sim_hz / 3.0` B/s (`20.0 B/s` at 60 Hz, `13.33 B/s` at 40 Hz, `10.0 B/s` at 30 Hz).
- **Deduction & Immediate Kick**: On readable socket `i`, `stepNetwork()` calls `nbytes = recv(i, buf, sizeof buf, 0)` with `static char buf[128]` (`../NewtonWars/network.c:66, 626`), then executes:
  ```c
  connection[pi].limit -= connection[pi].local ? 0 : nbytes;
  if ((nbytes <= 0) || (connection[pi].limit < 0))
  ```
  (`../NewtonWars/network.c:627-630`).
  - Raw TCP bytes are charged before line parsing — including spaces, digits, `\r`, `\n`, non-printable bytes, and truncated characters.
  - `limit == 0` is permitted; **`limit <= -1` (`< 0`) triggers an immediate kick** (`printf("socket %d exceeded rate limit\n", i); disconnectPlayer(pi); allSendPlayerLeave(pi); close(i); FD_CLR(i, &master);`) **without** processing `buf` (`../NewtonWars/network.c:632-648`).
  - There is no warning packet, no per-command cost difference, and no bot-mode vs text-mode exemption (`limit` runs before `msgbuf` parsing).

### 1.3 Per-IP Reconnect Cooldown (`block_list[16]`) & Single-Socket Limit (`is_connected`)

- **Fixed-size IP table**: `static block_entry_t block_list[16]` stores `{ ip, time }` (`../NewtonWars/network.c:58-62, 69`).
- **On `accept()`**: For non-local clients (`local == 0`), `stepNetwork()` calls `is_blocked(remoteIP)` (`../NewtonWars/network.c:571`) and `is_connected(remoteIP)` (`572`):
  - If `remoteIP` is not in `block_list`, `is_blocked()` inserts it into the lowest-`time` slot with **`time = 600`** and returns `0`, allowing the connection (`../NewtonWars/network.c:122-145`).
  - If `remoteIP` is already in `block_list` (i.e., `time > 0` ticks remain from an earlier connection or blocked retry within the last 600 ticks), `is_blocked()` returns the remaining `time`, **resets `block_list[i].time = 600` (`../NewtonWars/network.c:133`)**, and `stepNetwork()` closes `newfd` logging `"refused: blocked for %lfs"` (`blocked / 60.0f`, `../NewtonWars/network.c:573-577`).
  - `update_block_list()` (`../NewtonWars/network.c:163-178`, called at `538`) decrements `block_list[i].time` by `1` per `stepNetwork()` tick and clears `ip[0] = '\0'` at `0`. At 60 Hz, `600` ticks = **`10.0` seconds**.
  - `is_connected(remoteIP)` (`../NewtonWars/network.c:147-161, 578-582`) rejects concurrent connections from the same non-local IP (`"refused: already connected"`).

### 1.4 Localhost Exemptions, Idle Timeout, and Silent Drops

- **Localhost exemption (`local == 1`)**: Defined strictly by string match at `../NewtonWars/network.c:567-570`:
  ```c
  local =   (  (strcmp(remoteIP,"127.0.0.1") == 0)
            || (strcmp(remoteIP,"::ffff:127.0.0.1") == 0)
            || (strcmp(remoteIP,"::1") == 0)
            );
  ```
  Localhost clients bypass `connection[pi].limit` deduction (`- 0`), `is_blocked`, and `is_connected`, and gain access to privileged local commands (`t`, `a`, `p`, `z`, `T`, `D`, `F`, `d`, `f`, `i`, `x` at `../NewtonWars/network.c:689-813`). Other `127.0.0.0/8` addresses (e.g. `127.0.0.2`) have `local == 0`.
- **Idle timeout (`connection[k].timeout`)**: Applies to **all** clients (including `local == 1`). Initialized to `5 * 60 * 60 = 18,000` ticks (`300 s` at 60 Hz, `../NewtonWars/network.c:592`), reset to `18,000` on any non-kicked `recv()` (`651`), decremented once per tick during `MODE_PLAYING` (`update_timeouts()` at `201-215`, called at `540`), and disconnects when `timeout == 0` (`867-874`).
- **Line buffer & silent drops**: `connection_t.msgbuf[128]` only buffers printable characters (`isprint(c)`) up to `128 - 2 = 126` bytes per line (`../NewtonWars/network.c:47, 654-660`); excess characters and empty lines (`msgbufindex == 0`, `664-667`) are silently dropped after already consuming `limit`. Player names are further truncated to `15` bytes (`strncpy(player[p].name, n, 15); player[p].name[15] = 0;` in `updateName()` at `../NewtonWars/simulation.c:636-640`).
- **Max connections**: `conf.maxPlayers` defaults to `12` (`../NewtonWars/config.c:51`); excess connections are closed (`../NewtonWars/network.c:607-611`).

### 1.5 Summary Reference Table (`../NewtonWars`)

| Mechanism | Symbol / Source | Exact Value / Formula | Units | 60 Hz Wall-Clock | Scope | Trigger Behavior |
|---|---|---|---|---|---|---|
| Byte burst bucket | `connection[k].limit` (`network.c:52, 591`) | Init/cap `512` | bytes | `512 B` burst | Non-local TCP | N/A |
| Byte refill rate | `update_limits()` (`network.c:180-199, 539`) | `+1` per `3` `stepNetwork()` ticks | bytes/tick | `20.0 B/s` | Active slots | N/A |
| Byte kick check | `stepNetwork()` (`network.c:626-648`) | `limit -= nbytes; limit < 0` (`buf[128]`) | bytes | Immediate | Non-local TCP | Disconnect + close socket |
| Reconnect cooldown | `block_list[16]`, `is_blocked()` (`network.c:122-145, 163-178, 571-577`) | `600` ticks; `-1`/tick; resets to `600` on retry | ticks | `10.0 s` | Non-local `accept()` | Refuse (`close(newfd)`) |
| Single IP limit | `is_connected()` (`network.c:147-161, 578-582`) | `1` active socket per IP | sockets | N/A | Non-local `accept()` | Refuse (`close(newfd)`) |
| Idle timeout | `connection[k].timeout` (`network.c:201-215, 592, 651, 867-874`) | `18,000` ticks (`5 * 60 * 60`), `MODE_PLAYING` | ticks | `300.0 s` | **All** TCP clients | Disconnect |
| Line truncation | `connection[pi].msgbuf` (`network.c:47, 657`) | `126` printable chars (`128 - 2`) | bytes/line | N/A | All TCP clients | Excess chars dropped |
| Local exemption | `local` (`network.c:567-570`) | `127.0.0.1`, `::ffff:127.0.0.1`, `::1` | IP string | N/A | `accept()` | Exempt from `limit`/`block_list`/`is_connected` |

---

## 2. Comparison Against `newtonwars_bot` (Before vs. After Updates)

### 2.1 Byte Accounting & Burst Bounds (Aligned)

- **Exact wire-byte accounting**: Every main-bot TCP write flows through `RateLimiter::send` (`src/bot.rs:955-982`), which checks and deducts `payload.len() as f64` (`967-969`) on ASCII `\n`-terminated commands (`n ...\n`, `b ...\n`, `v ...\n`, `<angle>\n`, `u\n`), matching `NewtonWars`'s `recv()` `nbytes` accounting (`../NewtonWars/network.c:626-627`) byte-for-byte.
- **Burst safety margin**: `INITIAL_BYTE_BUDGET = 400.0` (`src/bot.rs:743`), `MAX_BYTE_BUDGET = 440.0` (`744`), and `CRITICAL_RESERVE = 64.0` (`745`) bound the maximum client burst to `400 - 64 = 336 B` initially and `440 - 64 = 376 B` steady-state, leaving `>= 136 B` headroom inside `NewtonWars`'s `512 B` bucket (`../NewtonWars/network.c:591`).
- **Name animation reserve**: Background animation (`src/bot.rs:1588-1627`) runs a secondary bucket at `0.25 * eff` B/s (`1606`) and calls `anim_limiter.send(..., ANIMATION_RESERVE, true)` (`1611`) with `ANIMATION_RESERVE = 340.0` (`746`), dropping cosmetic frames whenever `byte_budget < payload.len() + 340.0`.
- **Telemetry**: `SendWindow` (`src/bot/telemetry.rs:4-28`) counts `bytes`, `writes`, and `command_lines` (`b'\n'`), reported every 1s in `bot telemetry:` (`src/bot.rs:1762-1793`) with `remaining_budget` (`limiter.remaining_byte_budget()`) and `refill_rate` (`limiter.effective_rate()`), plus `refill_cap` (`base_byte_rate`) when explicitly configured or adaptively clamped.

### 2.2 Discrepancies Identified & Fixed in `newtonwars_bot`

| Area | Prior Behavior (Before) | Problem vs. `../NewtonWars` | Updated Behavior (After) |
|---|---|---|---|
| **Remote reconnect backoff** | `cli_main` always slept `[1, 2, 4]` s (`7s` total across 3 retries). | On non-loopback hosts, retrying within `600` ticks (`10.0 s` @ 60 Hz, or longer on `< 55 Hz` servers) hit `is_blocked()` (`network.c:133`), **resetting `block_list[i].time = 600`** on every retry so all 3 attempts failed. | `cli_main` (`src/bot.rs:5772-5817`) passes a shared `AtomicU64` (`observed_sim_hz`) into `run_with_telemetry` (`1509`), tracks `attempt_started_at` and retry `attempt`, and uses `remote_reconnect_cooldown` (`844-863`) + `reconnect_delay_with_cooldown` (`865-876`): `11 s` (`741`) escalating (`11s`, `22s`, `44s`, capped at `60s` `742`) and `>= (600.0 / sim_hz).ceil() + 1.5` s when `sim_hz` was observed, while keeping `[1, 2, 4]` s on loopback. |
| **Energy poll (`u\n`) burst & `POLL_RESERVE`** | Short `energy_retry_at` planner timers (`0.0s–0.25s`, e.g., `0.04s` at `src/bot.rs:4748`, `0.08s` at `src/bot.rs:3509`) fell into `wait_readable_or_timeout` and transmitted `b"u\n"` at up to ~25 Hz; the unengaged wait poll (now `src/bot.rs:5433`) omitted the `POLL_RESERVE` check. | Rapid `u\n` retries burned up to ~`300 B` of burst budget down to `POLL_RESERVE = 96.0 B` (`747`) and could bypass `POLL_RESERVE` on the unengaged wait path. | Added `last_energy_poll_at` (`src/bot.rs:1673`), `energy_poll_cooldown_elapsed` (`766-772`), `next_energy_poll_at` (`774-783`), and `poll_budget_allows` (`762-764`). All 3 `b"u\n"` sites (`2220-2240`, `5425-5442`, `5469-5485`) enforce both `2.0 + POLL_RESERVE` (`98.0 B`) and the `energy_poll_delay` (`0.2s` loopback, `0.75s` `<25` energy, `2.0s` `>=25` energy) network cooldown. |
| **Remote default rate, shot pacing & tick-rate coupling** | Static `13.5 B/s` remote default (`lower_rate_if_needed` had been removed in `a1d154e`) plus a fixed `0.5 s` remote `min_shot_interval`. | Wasted `32.5%` (`6.5 B/s`) of nominal 60 Hz `20.0 B/s` capacity, throttled remote bursts even when the `512 B` bucket had headroom, yet exceeded `sim_hz / 3.0` on degraded `< 40.5 Hz` servers. | Defaulted `min_shot_interval` to `0.0` everywhere (`src/bot.rs:1662`, keeping `--min-shot-interval` optional) so the client byte bucket (`400 B` init / `440 B` cap) paces bursts directly. Raised `DEFAULT_REMOTE_BYTE_RATE = 18.0` (`src/bot.rs:734`, `90%` of 60 Hz `20.0 B/s`) and added `record_shot_fin_hz_samples` (`785-809`), `adaptive_byte_rate_cap_internal` (`811-837`), `BudgetState::update_adaptive_rate` (`910-924`), and `RateLimiter::update_adaptive_rate` (`949-953`), wired into `ShotFin` (`2963-2998`). Trajectory/ring-expiry `sim_hz_samples` stays `path.len() >= 10`, while `rate_hz_samples` (`1682`) also accepts short non-debris traces (`path.len() >= 4`, `elapsed_sim >= 0.08 s` `738`) and clamps downward to `base_byte_rate.min((median_hz / 3.0) * 0.90)` (`739`) once `>= 4` samples exist (`735`) or `>= 2` samples (`736`) when `median_hz < 45.0` (`737`), with `0.5 B/s` hysteresis (`740`) and exact recovery to `base_byte_rate` (`918`). |
| **Loopback exemption & `--name` hygiene** | Used `addr.ip().is_loopback()` (`127.0.0.0/8` but not `::ffff:127.0.0.1`) and sent raw `options.name` in `n <name>\n`. | `127.0.0.2` was treated as local by the bot (`0.0 B/s`) while treated as remote (`limit`/`block_list`) by `NewtonWars` (`network.c:567-570`); empty/non-ASCII `--name` or animation frames could emit `n \n` or silently exit; oversized/control-char `--name` could stall `RateLimiter::send`. | `is_server_loopback_ip` / `is_loopback_host` (`src/bot.rs:624-647`) match `127.0.0.1`, `::ffff:127.0.0.1`, and `::1`; `sanitize_wire_name` (`src/bot.rs:458-468`) applies `printable_name` + `NAME_MAX_LENGTH` (`15`, `48`) before sending `n <name>\n` in `run_with_telemetry` (`1546, 1553`) and `run_dummy` (`1012, 1025`); `name_animation_frames` (`597-622`) filters empty custom frames and falls back to `sanitize_wire_name(name)`; `--name ""` (`5563-5574`) prints an error and exits `2`. |

---

## 3. Tuning & Operational Guidance for `newtonwars_bot`

1. **Nominal 60 Hz remote servers**: Leave `--action-byte-rate` and `--min-shot-interval` unset (`0.0 s` shot interval at `src/bot.rs:1662`; `400 B` init / `440 B` cap byte bucket refilling at `18.0 B/s`, `90%` of `20.0 B/s`). Bursts fire immediately while `remaining_budget` has room, and `last_sent_speed` caching (`src/bot.rs:2065, 4693`) omits `v <speed>\n` when speed is unchanged so steady angle-only shots (`~9 B`) sustain ~`1.8` shots/s even with `u\n` polling (`1.0–2.67 B/s`).
2. **Degraded or throttled servers (`--throttle > 0` or `< 60 Hz`)**: Once `>= 2` degraded (`< 45 Hz`) or `>= 4` normal non-debris shots (`ShotFin`, `path.len() >= 4`, `elapsed_sim >= 0.08 s`) complete, `refill_rate` automatically clamps to `0.90 * (sim_hz / 3.0)` (e.g., `9.0 B/s` at `30 Hz`, `7.2 B/s` at `24 Hz`) even when shots crash in `< 10` ticks. If joining a known ultra-low-FPS server (`< 30 Hz`) with heavy traffic before 2 shots finish, pass `--action-byte-rate` explicitly (e.g. `--action-byte-rate 8.0`).
3. **Custom server operators**: If an operator patches `NewtonWars` below `20.0 B/s`, pass `--action-byte-rate <BYTES_PER_SEC>`. `adaptive_byte_rate_cap_internal` never raises `refill_rate` above `refill_cap` (`base_byte_rate`, `src/bot.rs:836, 917-918`).
4. **Loopback testing (`127.0.0.1` / `::1`)**: Unlimited (`0.0 B/s`) and `[1, 2, 4]` s reconnect delays remain active on `127.0.0.1`, `::ffff:127.0.0.1`, and `::1`. Use `127.0.0.2` (as in `tests/rate_limit.rs`) when testing non-local rate-limit and `block_list` behavior locally.
5. **Reconnects & `block_list`**: Do not lower the remote `11 s` cooldown below `10.0 s`; any retry while `block_list[i].time > 0` resets the server's `600`-tick timer back to `600` (`../NewtonWars/network.c:133`). On `< 55 Hz` servers, `remote_reconnect_cooldown` automatically scales via `(600.0 / sim_hz).ceil() + 1.5` s when `sim_hz` was observed and escalates (`11 s -> 22 s -> 44 s`, capped at `60 s`) across consecutive remote retry attempts when a session drops before `ShotFin` measurement.
6. **Keepalive & Idle Timeout**: Stock `NewtonWars` disconnects idle clients after `18,000` ticks (`300 s` at 60 Hz) during `MODE_PLAYING` (`../NewtonWars/network.c:201-215, 592, 651, 867-874`). Active bots send `u\n` polls (`0.75–2.0 s`), and `--dummy` bots send `n <name>\n` every `DUMMY_KEEPALIVE_INTERVAL = 30.0 s` (`src/bot.rs:63, 1006-1032`), keeping `timeout` continuously refreshed.

---

## 4. Verification Summary

- **Unit tests (`src/bot.rs:5819-6483`)**: Verified `RateLimiter` burst + 30 Hz simulated `512 B` / `+1 B per 3 ticks` bucket, `adaptive_byte_rate_cap` across sample counts and tick rates (`30 Hz`, `60 Hz`, `600 Hz`), `record_shot_fin_hz_samples` keeping `< 10`-point `24 Hz` traces in `rate_hz_samples` without polluting `sim_hz_samples`, exact `BudgetState::update_adaptive_rate` recovery to `base_byte_rate`, `u\n` poll cooldown + `POLL_RESERVE`, `remote_reconnect_cooldown` escalation (`11 s -> 22 s -> 44 s -> 60 s`) + `sim_hz`-aware scaling vs. loopback `[1, 2, 4]` s delays, `sanitize_wire_name` + `name_animation_frames` empty/non-ASCII filtering + `--name ""` rejection, and `is_server_loopback_ip`.
- **Integration tests (`tests/reconnect.rs:34-65`, `tests/rate_limit.rs:214-561`)**: Verified `--action-byte-rate 13.5` telemetry preservation (`refill_rate=13.5 B/s refill_cap=13.5 B/s`), zero kicks on `127.0.0.2` under active firing (with `0.0 s` default shot interval) + aggressive name animation at 60 Hz (`remaining_budget=... refill_rate=18.0 B/s`, `>= 1.8 s` poll gap), automatic downward clamping on simulated 30 Hz (`16`-point `ShotFin`, `refill_rate < 12.0 B/s`, `refill_cap=18.0 B/s`) and 24 Hz (`5`-point `ShotFin`, `refill_rate < 9.0 B/s`) servers, remote reconnect waiting `>= 11 s` on 60 Hz with `0` premature `block_list` resets and recovering via `22 s` escalation on a 30 Hz (`20 s` `block_list`) server after an early `1 s` drop, and `--name ""` exiting `2` with a clear stderr error.
