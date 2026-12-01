# NewtonWars bot architecture

This document describes the current Rust bot runtime and its worker pool. The protocol/session path is driven by the main thread. Only explicitly submitted computational work runs through the parallel pool.

## Runtime lifecycle and data flow

```mermaid
flowchart TD
    entry["Binary entry point"] --> cli["cli_main: parse CLI arguments"]
    cli --> options["Options, including optional thread count"]
    options --> run["run(options)"]
    run --> connect["Connect TCP socket to game server"]
    connect --> handshake["Protocol handshake: name, version, own player ID"]
    handshake --> mode{"Dummy mode?"}
    mode -- Yes --> drain["Drain server updates and send periodic keepalive"]
    drain --> close["Connection ends; run returns"]
    mode -- No --> setup["Initialize session state and optional visualizer"]
    setup --> loop["Main thread: protocol/session loop"]
    server["External NewtonWars game server"] -->|"TCP protocol updates"| loop
    loop --> update["Parse events and update player, planet, shot, gravity, and feedback state"]
    update --> decide["When action is due, choose planning path"]
    decide --> known{"Known-planet / informed planning?"}
    known -- Yes --> informed["Informed shot selection"]
    known -- No --> hidden["Hidden-field / search planning"]
    informed --> refine["Refine and verify candidate shot at wire precision"]
    hidden --> refine
    refine --> pool["Optional parallel work via global worker pool"]
    pool --> refine
    refine --> action["Prepare outgoing protocol action"]
    action --> send["Rate-limited TCP write"]
    send -->|"shot/action command"| server
    send --> loop
    loop -->|"socket error or server disconnect"| close
```

The main executable calls `cli_main(false)`, which parses arguments and calls `run`. `run` establishes a TCP connection and protocol handshake, then processes session events in its loop. It is not an always-on server. A separate name-animation thread is started only when name animation is configured; it is not the worker pool. In dummy mode, the bot drains updates and sends keepalives without planning or firing.

The diagram groups event parsing and state updates to keep the runtime path readable. Planning branches depend on mode and server data. Informed shot selection and wire-speed refinement are explicit strategy stages; internal parallel tasks do not make the protocol loop itself parallel.

**Sources:** `src/main.rs` (`main`), `src/bot.rs` (`cli_main`, `parse_cli_args`, `run`, `run_dummy`, `RateLimiter::send`), `src/strategy.rs` (`choose_informed_shot` and shot refinement).

## Parallel worker-pool execution

```mermaid
flowchart TD
    caller["Main/session thread reaches a par_map call"] --> access["global_pool(): initialize process-wide pool on first use"]
    access --> config["Thread count: --threads N or NW_THREADS; otherwise available parallelism clamped to 2..8, fallback 4"]
    config --> create["ThreadPool creates N-1 persistent nw-worker-* threads"]
    create --> check{"Can this workload run in parallel?"}
    check -->|"Zero items"| empty["Return empty result"]
    check -->|"No spawned workers, total <= chunk_size, or already in pool worker"| serial["Run items serially on calling thread"]
    check -->|"Otherwise"| publish["Publish job with ceil(total / chunk_size) chunks"]
    publish --> wake["Wake persistent workers"]
    publish --> help["Calling thread claims and processes chunks too"]
    wake --> claim["Each worker atomically claims next chunk"]
    help --> claim
    claim --> execute["Evaluate items in claimed chunk"]
    execute --> slots["Store each chunk's results in its indexed result slot"]
    slots --> complete["Caller waits for workers to finish"]
    complete --> collect["Collect slots in chunk order into Vec<R>"]
```

The pool is created lazily and then reused process-wide. The configured thread count includes the caller: `ThreadPool::new(N)` starts `N - 1` persistent workers named `nw-worker-0`, `nw-worker-1`, and so on. With no override, `default_thread_count()` uses `available_parallelism()` clamped to 2 through 8, or 4 if detection fails. `set_global_thread_count` clamps configured values to at least 1.

For eligible jobs, workers and the caller contend on one atomic chunk counter. Results are written to per-chunk slots and assembled in chunk order after all workers report completion. The serial path is used when there are no spawned workers, the workload fits in one chunk, or `par_map` is called from a pool worker, which prevents nested pool execution. Zero items return immediately.

Pool calls occur in selected computation paths, including strategy searches, gravity-field inference, and trajectory fitting. For example, `fit_planets_to_trajectories` evaluates candidate planet variants with `par_map`; this does not run separate bot sessions or parallelize server message handling.

**Sources:** `src/thread_pool.rs` (`default_thread_count`, `set_global_thread_count`, `global_pool`, `ThreadPool::new`, `worker_loop`, `par_map`), `src/strategy.rs`, `src/gravity.rs`, `src/trajectory_fit.rs` (`fit_planets_to_trajectories`).
