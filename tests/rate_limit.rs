use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn pack_msg(msg_type: u32, player_id: u32, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + payload.len());
    buf.extend_from_slice(&msg_type.to_le_bytes());
    buf.extend_from_slice(&player_id.to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

fn pack_pos(player_id: u32, x: f32, y: f32) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8);
    payload.extend_from_slice(&x.to_le_bytes());
    payload.extend_from_slice(&y.to_le_bytes());
    pack_msg(3, player_id, &payload)
}

fn pack_shot_begin_v9(player_id: u32, angle: f64, speed: f64) -> Vec<u8> {
    let mut payload = Vec::with_capacity(16);
    payload.extend_from_slice(&angle.to_le_bytes());
    payload.extend_from_slice(&speed.to_le_bytes());
    pack_msg(5, player_id, &payload)
}

fn pack_shot_fin_v9(player_id: u32, angle: f64, speed: f64, len: usize) -> Vec<u8> {
    let mut payload = Vec::with_capacity(20 + len * 8);
    payload.extend_from_slice(&angle.to_le_bytes());
    payload.extend_from_slice(&speed.to_le_bytes());
    payload.extend_from_slice(&(len as u32).to_le_bytes());
    for i in 0..len {
        let x = 400.0 + i as f32 * 5.0;
        let y = 800.0 + i as f32 * 2.0;
        payload.extend_from_slice(&x.to_le_bytes());
        payload.extend_from_slice(&y.to_le_bytes());
    }
    pack_msg(6, player_id, &payload)
}

fn handshake(stream: &mut TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    stream.write_all(b"> ")?;
    stream.flush()?;
    reader.read_line(&mut line)?;
    assert!(line.starts_with("n "), "expected name cmd, got {line:?}");
    line.clear();
    stream.write_all(b"> ")?;
    stream.flush()?;
    reader.read_line(&mut line)?;
    assert!(line.starts_with("b "), "expected bot cmd, got {line:?}");
    stream.write_all(&pack_msg(1, 1, &[]))?;
    stream.write_all(&pack_msg(9, 0, &32u32.to_le_bytes()))?;
    stream.write_all(&pack_pos(1, 100.0, 200.0))?;
    stream.write_all(&pack_pos(2, 400.0, 200.0))?;
    stream.flush()
}

struct ServerRunStats {
    kicked: bool,
    min_limit: i32,
    shots_received: usize,
    shot_times: Vec<Instant>,
    poll_times: Vec<Instant>,
    poll_energies: Vec<f64>,
}

fn drive_newtonwars_bucket_server(
    stream: TcpStream,
    sim_hz: f64,
    run_duration: Duration,
    emit_degraded_traces: bool,
) -> io::Result<ServerRunStats> {
    drive_newtonwars_bucket_server_with_trace_len(
        stream,
        sim_hz,
        run_duration,
        emit_degraded_traces,
        16,
        false,
    )
}

fn drive_newtonwars_bucket_server_with_trace_len(
    mut stream: TcpStream,
    sim_hz: f64,
    run_duration: Duration,
    emit_degraded_traces: bool,
    trace_len: usize,
    move_target_diagonally: bool,
) -> io::Result<ServerRunStats> {
    handshake(&mut stream)?;
    stream.set_nonblocking(true)?;

    let mut limit: i32 = 512;
    let mut min_limit = limit;
    let mut kicked = false;
    let mut tick_counter: u64 = 0;
    let mut shots_received: usize = 0;
    let mut shot_times: Vec<Instant> = Vec::new();
    let mut poll_times: Vec<Instant> = Vec::new();
    let mut poll_energies: Vec<f64> = Vec::new();
    let mut line_buf: Vec<u8> = Vec::new();
    let mut recv_buf = [0u8; 128];
    let mut current_speed: f64 = 10.0;
    let mut current_energy: f64 = 20.0;
    let mut pending_own_shot_fin: Option<(Instant, f64, f64)> = None;
    let mut next_trace_at = Instant::now() + Duration::from_millis(100);
    let mut active_trace: Option<(Instant, f64)> = None;
    let mut trace_idx = 0usize;
    let mut player2_x: f32 = 400.0;
    let mut player2_y: f32 = 200.0;

    let tick_period = Duration::from_secs_f64(1.0 / sim_hz);
    let started_at = Instant::now();
    let mut next_tick_at = started_at;

    while started_at.elapsed() < run_duration {
        let now = Instant::now();
        if now >= next_tick_at {
            next_tick_at += tick_period;
            tick_counter += 1;
            if tick_counter % 3 == 0 {
                limit = (limit + 1).min(512);
            }

            if emit_degraded_traces && trace_idx < 6 {
                if active_trace.is_none() && now >= next_trace_at {
                    let ang = 270.0 + trace_idx as f64;
                    stream.write_all(&pack_shot_begin_v9(2, ang, 15.0))?;
                    stream.flush()?;
                    active_trace = Some((
                        now + Duration::from_secs_f64(trace_len.saturating_sub(1) as f64 / sim_hz),
                        ang,
                    ));
                    trace_idx += 1;
                } else if let Some((fin_at, ang)) = active_trace {
                    if now >= fin_at {
                        stream.write_all(&pack_shot_fin_v9(2, ang, 15.0, trace_len))?;
                        stream.flush()?;
                        active_trace = None;
                        next_trace_at = now + Duration::from_millis(50);
                    }
                }
            }

            if let Some((fin_at, ang, spd)) = pending_own_shot_fin {
                if now >= fin_at {
                    let _ = stream.write_all(&pack_shot_fin_v9(1, ang, spd, trace_len));
                    player2_x += 12.0;
                    if move_target_diagonally {
                        player2_y += 12.0;
                    }
                    let _ = stream.write_all(&pack_pos(2, player2_x, player2_y));
                    let _ = stream.flush();
                    pending_own_shot_fin = None;
                }
            }
        }

        match stream.read(&mut recv_buf) {
            Ok(0) => break,
            Ok(nbytes) => {
                limit -= nbytes as i32;
                min_limit = min_limit.min(limit);
                if limit < 0 {
                    kicked = true;
                    break;
                }
                for &b in &recv_buf[..nbytes] {
                    if b == b'\n' {
                        let line = String::from_utf8_lossy(&line_buf).trim().to_string();
                        line_buf.clear();
                        if line == "u" {
                            poll_times.push(Instant::now());
                            poll_energies.push(current_energy);
                            current_energy = 60.0;
                            let _ = stream.write_all(&pack_msg(8, 1, &60.0f64.to_le_bytes()));
                            let _ = stream.flush();
                        } else if let Some(spd_str) = line.strip_prefix("v ") {
                            if let Ok(spd) = spd_str.trim().parse::<f64>() {
                                current_speed = spd;
                            }
                        } else if !line.is_empty()
                            && !line.starts_with("n ")
                            && !line.starts_with("b ")
                        {
                            if let Ok(ang) = line.parse::<f64>() {
                                shots_received += 1;
                                shot_times.push(Instant::now());
                                current_energy = (current_energy - current_speed).max(0.0);
                                let _ =
                                    stream.write_all(&pack_shot_begin_v9(1, ang, current_speed));
                                let _ = stream.flush();
                                pending_own_shot_fin = Some((
                                    Instant::now()
                                        + Duration::from_secs_f64(
                                            trace_len.saturating_sub(1) as f64 / sim_hz,
                                        ),
                                    ang,
                                    current_speed,
                                ));
                            }
                        }
                    } else if b != b'\r' {
                        line_buf.push(b);
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(2));
            }
            Err(err) => return Err(err),
        }
    }

    Ok(ServerRunStats {
        kicked,
        min_limit,
        shots_received,
        shot_times,
        poll_times,
        poll_energies,
    })
}

#[test]
fn remote_bot_respects_server_token_bucket_with_active_firing_and_name_animation() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args([
            "127.0.0.2",
            "--port",
            &port,
            "--name",
            "RemoteBurstTest",
            "--name-animation",
            "spinner",
            "--name-animation-interval",
            "0.25",
            "--threads",
            "2",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        drive_newtonwars_bucket_server(stream, 60.0, Duration::from_millis(3400), false)
    });

    let stats = srv.join().unwrap().unwrap();
    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        !stats.kicked,
        "server kicked bot (min_limit={})",
        stats.min_limit
    );
    assert!(stats.min_limit >= 0, "min_limit={}", stats.min_limit);
    assert!(
        stats.shots_received >= 1,
        "expected bot to fire at least once"
    );
    assert!(
        stdout.contains("remaining_budget=") && stdout.contains("refill_rate=18.0 B/s"),
        "expected remaining_budget and default 18.0 B/s refill_rate in telemetry:\n{stdout}"
    );
    assert!(
        !stdout.contains("refill_cap="),
        "expected default 60 Hz telemetry to omit redundant refill_cap:\n{stdout}"
    );
    for (index, pair) in stats.poll_times.windows(2).enumerate() {
        let gap = pair[1].saturating_duration_since(pair[0]);
        if stats.poll_energies[index + 1] >= 25.0 {
            assert!(
                gap >= Duration::from_millis(1800),
                "remote u\\n poll interval was too fast ({gap:?} at energy {:.1})",
                stats.poll_energies[index + 1]
            );
        }
    }
}

#[test]
fn remote_bot_uses_synced_energy_for_fast_followup_without_early_polls() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args(["127.0.0.2", "--port", &port, "--threads", "2"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        drive_newtonwars_bucket_server_with_trace_len(
            stream,
            60.0,
            Duration::from_millis(3400),
            false,
            16,
            true,
        )
    });

    let stats = srv.join().unwrap().unwrap();
    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        !stats.kicked,
        "server kicked bot (min_limit={})",
        stats.min_limit
    );
    assert!(stats.min_limit >= 0, "min_limit={}", stats.min_limit);
    assert!(
        stats.shots_received >= 2,
        "expected a remote follow-up shot; got {} shot(s):\n{stdout}",
        stats.shots_received
    );
    let followup_gap = stats.shot_times[1].saturating_duration_since(stats.shot_times[0]);
    assert!(
        followup_gap < Duration::from_millis(500),
        "remote follow-up shot waited {followup_gap:?}:\n{stdout}"
    );
    for (index, pair) in stats.poll_times.windows(2).enumerate() {
        let gap = pair[1].saturating_duration_since(pair[0]);
        let minimum_gap = if stats.poll_energies[index + 1] >= 25.0 {
            Duration::from_millis(1800)
        } else {
            Duration::from_millis(750)
        };
        assert!(
            gap >= minimum_gap,
            "remote u\\n poll interval was too fast ({gap:?} at energy {:.1}; expected {minimum_gap:?})",
            stats.poll_energies[index + 1]
        );
    }
}

#[test]
fn remote_bot_adapts_downward_on_degraded_server_and_avoids_kick() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args([
            "127.0.0.2",
            "--port",
            &port,
            "--name",
            "Adaptive30Hz",
            "--threads",
            "2",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        drive_newtonwars_bucket_server(stream, 30.0, Duration::from_millis(4500), true)
    });

    let stats = srv.join().unwrap().unwrap();
    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        !stats.kicked,
        "30 Hz server kicked bot (min_limit={})",
        stats.min_limit
    );
    assert!(
        stdout.contains("refill_cap=18.0 B/s"),
        "expected refill_cap=18.0 B/s when clamped on 30 Hz server:\n{stdout}"
    );
    let clamped_seen = stdout.lines().any(|line| {
        if let Some(rest) = line.split("refill_rate=").nth(1) {
            if let Some(val_str) = rest.split_whitespace().next() {
                if let Ok(val) = val_str.parse::<f64>() {
                    return val < 12.0;
                }
            }
        }
        false
    });
    assert!(
        clamped_seen,
        "expected refill_rate to clamp downward on 30 Hz server:\n{stdout}"
    );
}

#[test]
fn remote_reconnect_waits_for_block_list_cooldown_without_resetting_server_timer() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args([
            "127.0.0.2",
            "--port",
            &port,
            "--name",
            "RemoteRetry",
            "--threads",
            "2",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || -> io::Result<(usize, usize)> {
        let mut block_ticks: i32 = 0;
        let mut accepted = 0usize;
        let mut early_rejected = 0usize;
        let tick_period = Duration::from_secs_f64(1.0 / 60.0);
        let mut next_tick = Instant::now();
        let deadline = Instant::now() + Duration::from_secs(16);

        while Instant::now() < deadline {
            let now = Instant::now();
            if now >= next_tick {
                next_tick += tick_period;
                if block_ticks > 0 {
                    block_ticks -= 1;
                }
            }

            match listener.accept() {
                Ok((mut stream, _)) => {
                    if block_ticks > 0 {
                        early_rejected += 1;
                        block_ticks = 600; // NewtonWars network.c:133 resets to 600 on early retry
                        drop(stream);
                        continue;
                    }
                    accepted += 1;
                    block_ticks = 600; // NewtonWars network.c:143 sets 600 on initial accept
                    handshake(&mut stream)?;
                    if accepted == 1 {
                        // Drop immediately to force reconnect while block_ticks is ~600.
                        drop(stream);
                    } else {
                        // Stay connected cleanly on second attempt, then end with invalid data
                        // so cli_main exits rather than retrying forever.
                        thread::sleep(Duration::from_millis(1200));
                        let _ = stream.write_all(&[255; 8]);
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(err),
            }
        }
        Ok((accepted, early_rejected))
    });

    let res = srv.join().unwrap();
    if res.is_err() {
        let _ = child.kill();
    }
    let output = child.wait_with_output().unwrap();
    let (accepted, early_rejected) = res.unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_eq!(
        early_rejected, 0,
        "bot retried while server block_list was active:\n{stdout}"
    );
    assert_eq!(
        accepted, 2,
        "bot should reconnect cleanly once block_list expires:\n{stdout}"
    );
    assert!(
        stdout.contains("reconnecting in 1"),
        "expected >=10s remote reconnect delay log:\n{stdout}"
    );
}

#[test]
fn remote_bot_adapts_downward_on_24hz_server_with_short_shotfin_paths() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args([
            "127.0.0.2",
            "--port",
            &port,
            "--name",
            "ShortTrace24Hz",
            "--name-animation",
            "spinner",
            "--name-animation-interval",
            "0.1",
            "--threads",
            "2",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        drive_newtonwars_bucket_server_with_trace_len(
            stream,
            24.0,
            Duration::from_secs(10),
            true,
            5,
            false,
        )
    });

    let stats = srv.join().unwrap().unwrap();
    let _ = child.kill();
    let output = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        !stats.kicked,
        "24 Hz server with 5-point ShotFin kicked bot (min_limit={})",
        stats.min_limit
    );
    assert!(stats.min_limit >= 0, "min_limit={}", stats.min_limit);
    let clamped_seen = stdout.lines().any(|line| {
        if let Some(rest) = line.split("refill_rate=").nth(1) {
            if let Some(val_str) = rest.split_whitespace().next() {
                if let Ok(val) = val_str.parse::<f64>() {
                    return val < 9.0;
                }
            }
        }
        false
    });
    assert!(
        clamped_seen,
        "expected refill_rate < 9.0 on 24 Hz server with 5-point ShotFin:\n{stdout}"
    );
}

#[test]
fn remote_reconnect_recovers_on_30hz_server_with_600_tick_block_list() {
    let listener = TcpListener::bind("127.0.0.2:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args([
            "127.0.0.2",
            "--port",
            &port,
            "--name",
            "Remote30HzRetry",
            "--threads",
            "2",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let srv = thread::spawn(move || -> io::Result<(usize, usize)> {
        let mut block_ticks: i32 = 0;
        let mut accepted = 0usize;
        let mut early_rejected = 0usize;
        let tick_period = Duration::from_secs_f64(1.0 / 30.0);
        let mut next_tick = Instant::now();
        let deadline = Instant::now() + Duration::from_secs(45);

        while Instant::now() < deadline {
            let now = Instant::now();
            if now >= next_tick {
                next_tick += tick_period;
                if block_ticks > 0 {
                    block_ticks -= 1;
                }
            }

            match listener.accept() {
                Ok((mut stream, _)) => {
                    if block_ticks > 0 {
                        early_rejected += 1;
                        block_ticks = 600; // NewtonWars network.c:133 resets to 600 on early retry
                        drop(stream);
                        continue;
                    }
                    accepted += 1;
                    block_ticks = 600; // 20.0s @ 30 Hz
                    handshake(&mut stream)?;
                    if accepted == 1 {
                        // Drop after 1.0s before any ShotFin so sim_hz is unknown and cooldown must escalate.
                        thread::sleep(Duration::from_millis(1000));
                        block_ticks = block_ticks.saturating_sub(30);
                        next_tick = Instant::now();
                        drop(stream);
                    } else {
                        thread::sleep(Duration::from_millis(1200));
                        let _ = stream.write_all(&[255; 8]);
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(err),
            }
        }
        Ok((accepted, early_rejected))
    });

    let res = srv.join().unwrap();
    if res.is_err() {
        let _ = child.kill();
    }
    let output = child.wait_with_output().unwrap();
    let (accepted, early_rejected) = res.unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert_eq!(
        accepted, 2,
        "bot should escalate remote cooldown past 20s 30Hz block_list and reconnect (early_rejected={early_rejected}):\n{stdout}"
    );
    assert!(
        early_rejected <= 1,
        "expected at most 1 early reject before 22s escalation cleared 20s block_list (got {early_rejected}):\n{stdout}"
    );
    assert!(
        stdout.contains("reconnecting in 22") || stdout.contains("reconnecting in 21.9"),
        "expected escalated ~22s remote reconnect delay log:\n{stdout}"
    );
}

#[test]
fn empty_name_cli_prints_clear_error_and_exits_2() {
    let output = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args(["127.0.0.2", "--name", ""])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("error: --name must not be empty"),
        "expected clear stderr error for empty --name, got: {stderr:?}"
    );
}
