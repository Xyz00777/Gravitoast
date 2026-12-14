use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use newtonwars_bot::aim_feedback::{
    evaluate_miss, miss_geometry, AimFeedback, ShotKey, ShotOutcome, ENGAGE_RADIUS, FEEDBACK_MATCH_RADIUS,
};
use newtonwars_bot::bot::{
    fire_debug::DebugLevel, matching_shot_index, name_animation_frames, name_animation_interval,
    run, Options, ShotRecord,
};
use newtonwars_bot::flight_tracking::{Flight, FlightTracker, ShotSignal, TargetLock};
use newtonwars_bot::gravity::{spawn_band_ok, spawn_potential, GravityField, ImpactCluster};
use newtonwars_bot::handout::{
    drop_acceleration, handout_active, reverse_trace_candidates, ExternalArc, HandoutMode,
    ReverseInput,
};
use newtonwars_bot::hidden_wire::{
    constrained_hidden_shot_safe, engaged_wire_plan_plausible, validate_hidden_wire_plan, WireChoiceReason,
    WireValidationContext,
};
use newtonwars_bot::json::JsonValue;
use newtonwars_bot::protocol::{
    angle_delta_deg, canon_f64_bits, format_speed_value, read_server_message, wire_angle_4dp, Planet, Point,
    ServerConfig, ServerMessage, BATTLEFIELD_H, BATTLEFIELD_W, PLAYER_RADIUS, PROTOCOL_VERSION,
};
use newtonwars_bot::strategy::{
    choose_hidden_shot, choose_informed_multishot, choose_informed_shot, count_path_slingshots,
    eval_hidden_batch_par, eval_hidden_single, eval_informed_batch_par, eval_informed_single,
    known_trajectory_score, simulate_live_shot, sync_hidden_grid, AimContext, ShotPlan,
    ShotTrajectory,
};
use newtonwars_bot::thread_pool::{global_pool, ThreadPool};
use newtonwars_bot::trajectory_fit::{fit_planets_to_trajectories, PlanetFit, TrajectoryObservation};
use newtonwars_bot::trials::{
    accuracy_for_player, parse_planet_events, parse_score_totals, parse_shot_events,
    prepare_test_server, validate_shot_artifacts,
};
use newtonwars_bot::visible_refinement::{
    affordable_speed_tiers, constrained_horizon_frames, refine_wire_speed, EvaluationInput,
    EvaluationResult, RefinementRequest,
};
use newtonwars_bot::visualizer::BotVisualizer;

static PIPELINE_ENV_LOCK: Mutex<()> = Mutex::new(());

fn simulate_server_trace(
    origin: Point,
    angle: f64,
    speed: f64,
    planets: &[Planet],
    steps: usize,
) -> Vec<Point> {
    let acc_at = |x: f64, y: f64| -> (f64, f64) {
        let mut ax = 0.0;
        let mut ay = 0.0;
        for p in planets {
            let dx = p.x - x;
            let dy = p.y - y;
            let d2 = dx * dx + dy * dy;
            let d = d2.sqrt().max(1e-6);
            let f = p.mass / (d * d * d);
            ax += dx * f;
            ay += dy * f;
        }
        (ax, ay)
    };
    let rad = angle.to_radians();
    let mut x = origin.x;
    let mut y = origin.y;
    let mut vx = speed * rad.cos();
    let mut vy = -speed * rad.sin();
    let (mut ax, mut ay) = acc_at(x, y);
    let mut path = vec![Point::new(x, y)];
    let dt = 0.04;
    let half_dt = 0.02;
    let half_dt2 = 0.5 * dt * dt;

    'outer: for _ in 0..steps {
        for _ in 0..25 {
            let nx = x + vx * dt + ax * half_dt2;
            let ny = y + vy * dt + ay * half_dt2;
            let (nax, nay) = acc_at(nx, ny);
            vx += (ax + nax) * half_dt;
            vy += (ay + nay) * half_dt;
            x = nx;
            y = ny;
            ax = nax;
            ay = nay;
            if planets
                .iter()
                .any(|p| (x - p.x).hypot(y - p.y) <= p.radius)
            {
                path.push(Point::new(x, y));
                break 'outer;
            }
        }
        path.push(Point::new(x, y));
    }
    path
}

#[test]
fn mature_24_planet_exact_eval_ignores_noisy_cell_residuals() {
    let planets: Vec<Planet> = (0..3)
        .flat_map(|row| {
            (0..8).map(move |col| {
                Planet::new(180.0 + col as f64 * 220.0, 340.0 + row as f64 * 240.0, 28.0, 2195.2)
            })
        })
        .collect();
    let mut gravity = GravityField::new();
    let noisy_path: Vec<Point> = (0..=32)
        .map(|i| {
            let t = i as f64 / 32.0;
            Point::new(100.0 + 320.0 * t, 100.0 + 40.0 * t + 45.0 * (t * std::f64::consts::TAU).sin())
        })
        .collect();
    gravity.observe_path(&noisy_path, &[], Some(355.0), Some(15.0), false);
    assert!(!gravity.cells.is_empty());
    gravity.seed_known_planets(&planets);

    let (planets_tuple, grid) = sync_hidden_grid(&mut gravity);
    let obstacles: Vec<(f64, f64, f64, f64)> = planets
        .iter()
        .map(|p| (p.x, p.y, p.radius, p.radius * p.radius))
        .collect();
    let px: Vec<f64> = planets.iter().map(|p| p.x).collect();
    let py: Vec<f64> = planets.iter().map(|p| p.y).collect();
    let pr: Vec<f64> = planets.iter().map(|p| p.radius).collect();
    let pr_sq: Vec<f64> = pr.iter().map(|r| r * r).collect();
    let pm: Vec<f64> = planets.iter().map(|p| p.mass).collect();
    let enemies = [(500.0, 160.0)];
    let max_enemy_frames = [80.0];
    let hid = eval_hidden_single(
        100.0, 100.0, &planets_tuple, &grid, &obstacles, &enemies, &max_enemy_frames,
        358.0, 15.0, 0.04, 2000, 0, true,
    );
    let inf = eval_informed_single(
        100.0, 100.0, &px, &py, &pr, &pr_sq, &pm, &[500.0], &[160.0],
        358.0, 15.0, 0.04, 80.0, 0, None, None,
    );
    assert!(
        inf.miss < 100.0
            && hid.miss < 100.0
            && (hid.miss - inf.miss).abs() < 1e-3
            && (hid.signed_miss - inf.signed_miss).abs() < 1e-3,
        "hidden ({}, {}) differs from informed ({}, {})",
        hid.miss,
        hid.signed_miss,
        inf.miss,
        inf.signed_miss
    );
}

fn pack_msg(msg_type: u32, player_id: u32, payload: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + payload.len());
    buf.extend_from_slice(&msg_type.to_le_bytes());
    buf.extend_from_slice(&player_id.to_le_bytes());
    buf.extend_from_slice(payload);
    buf
}

fn pack_pos(player_id: u32, x: f32, y: f32) -> Vec<u8> {
    let mut p = [0u8; 8];
    p[0..4].copy_from_slice(&x.to_le_bytes());
    p[4..8].copy_from_slice(&y.to_le_bytes());
    pack_msg(3, player_id, &p)
}

fn pack_shot_begin_v9(player_id: u32, angle: f64, speed: f64) -> Vec<u8> {
    let mut p = [0u8; 16];
    p[0..8].copy_from_slice(&angle.to_le_bytes());
    p[8..16].copy_from_slice(&speed.to_le_bytes());
    pack_msg(5, player_id, &p)
}

fn pack_shot_fin_v9(player_id: u32, angle: f64, speed: f64, pts: &[Point]) -> Vec<u8> {
    let mut p = Vec::with_capacity(20 + pts.len() * 8);
    p.extend_from_slice(&angle.to_le_bytes());
    p.extend_from_slice(&speed.to_le_bytes());
    p.extend_from_slice(&(pts.len() as u32).to_le_bytes());
    for pt in pts {
        p.extend_from_slice(&(pt.x as f32).to_le_bytes());
        p.extend_from_slice(&(pt.y as f32).to_le_bytes());
    }
    pack_msg(6, player_id, &p)
}

fn read_energy_poll(reader: &mut impl BufRead) {
    let mut line = String::new();
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        if line == "u\n" {
            return;
        }
    }
}

fn read_wire_launch(reader: &mut impl BufRead) -> (f64, f64) {
    read_wire_launch_with_speed(reader, 10.0)
}

fn read_wire_launch_with_speed(reader: &mut impl BufRead, mut speed: f64) -> (f64, f64) {
    let mut line = String::new();
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        if let Some(value) = line.strip_prefix("v ") {
            speed = value.trim().parse().unwrap();
        } else if let Ok(angle) = line.trim().parse::<f64>() {
            return (angle, speed);
        }
    }
}

fn read_launch_or_timeout(
    peer: &mut TcpStream,
    reader: &mut BufReader<TcpStream>,
    timeout: Duration,
) -> Option<(f64, f64)> {
    let started = Instant::now();
    let mut speed = 10.0;
    let mut line = String::new();
    while started.elapsed() < timeout {
        peer.set_read_timeout(Some(
            timeout
                .saturating_sub(started.elapsed())
                .min(Duration::from_millis(100)),
        ))
        .unwrap();
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => return None,
            Ok(_) if line == "u\n" => {
                peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes()))
                    .unwrap();
                peer.flush().unwrap();
            }
            Ok(_) => {
                if let Some(value) = line.strip_prefix("v ") {
                    speed = value.trim().parse().unwrap();
                } else if let Ok(angle) = line.trim().parse::<f64>() {
                    return Some((angle, speed));
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(error) => panic!("reading client launch: {error}"),
        }
    }
    None
}

fn pack_shot_begin_v10(player_id: u32, angle: f64, speed: f64, shot_id: u64) -> Vec<u8> {
    let mut payload = Vec::with_capacity(28);
    payload.extend_from_slice(&angle.to_le_bytes());
    payload.extend_from_slice(&speed.to_le_bytes());
    payload.extend_from_slice(&shot_id.to_le_bytes());
    payload.extend_from_slice(&1u32.to_le_bytes());
    pack_msg(5, player_id, &payload)
}

fn pack_shot_fin_v10(player_id: u32, angle: f64, speed: f64, shot_id: u64) -> Vec<u8> {
    let points = [Point::new(100.0, 200.0), Point::new(200.0, 250.0)];
    let mut payload = Vec::with_capacity(48);
    payload.extend_from_slice(&angle.to_le_bytes());
    payload.extend_from_slice(&speed.to_le_bytes());
    payload.extend_from_slice(&(points.len() as u32).to_le_bytes());
    payload.extend_from_slice(&shot_id.to_le_bytes());
    payload.extend_from_slice(&1u32.to_le_bytes());
    for point in points {
        payload.extend_from_slice(&(point.x as f32).to_le_bytes());
        payload.extend_from_slice(&(point.y as f32).to_le_bytes());
    }
    pack_msg(6, player_id, &payload)
}

fn pack_planets_v10(planets: &[Planet]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(4 + planets.len() * 32);
    payload.extend_from_slice(&32u32.to_le_bytes());
    for planet in planets {
        payload.extend_from_slice(&planet.x.to_le_bytes());
        payload.extend_from_slice(&planet.y.to_le_bytes());
        payload.extend_from_slice(&planet.radius.to_le_bytes());
        payload.extend_from_slice(&planet.mass.to_le_bytes());
    }
    pack_msg(9, planets.len() as u32, &payload)
}

fn temp_test_dir(prefix: &str) -> PathBuf {
    let mut dir = std::env::temp_dir();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    dir.push(format!("{prefix}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn thread_pool_maps_and_handles_nesting() {
    let pool = ThreadPool::new(4);
    let ctx = Arc::new(7usize);
    let results = pool.par_map(129, 8, Arc::clone(&ctx), |c, idx| idx * *c);
    assert_eq!(results.len(), 129);
    for (i, &val) in results.iter().enumerate() {
        assert_eq!(val, i * 7);
    }

    // Nested par_map inside a worker must not deadlock.
    let nested = pool.par_map(10, 2, ctx, |inner_c, outer_i| {
        let sub = global_pool().par_map(5, 1, Arc::new(*inner_c), move |c2, inner_j| {
            outer_i * 10 + inner_j + *c2
        });
        sub.into_iter().sum::<usize>()
    });
    assert_eq!(nested.len(), 10);
    assert_eq!(nested[0], 7 + 8 + 9 + 10 + 11);
}

#[test]
fn protocol_defaults_and_binary_parsing() {
    assert_eq!(PROTOCOL_VERSION, 9);
    assert!((angle_delta_deg(359.0, 1.0) + 2.0).abs() < 1e-9);
    assert_eq!(wire_angle_4dp(359.99999), 0.0);
    assert_eq!(format_speed_value(15.0).0, "15");
    assert_eq!(format_speed_value(15.25).0, "15.25");

    let cfg = ServerConfig {
        battlefield_width: BATTLEFIELD_W,
        battlefield_height: BATTLEFIELD_H,
        player_radius: PLAYER_RADIUS,
        margin: 500,
        segment_steps: 25,
        max_segments: 2000,
        shot_slots: 16,
        planet_count: 24,
        debris_speed: 3.0,
    };
    assert!(cfg.supports_exact_planning());

    let pts = vec![Point::new(10.0, 20.0), Point::new(25.0, 20.0)];
    let mut wire = Vec::new();
    wire.extend_from_slice(&pack_msg(1, 3, &[]));
    wire.extend_from_slice(&pack_pos(3, 10.0, 20.0));
    wire.extend_from_slice(&pack_shot_begin_v9(3, 12.5, 15.0));
    wire.extend_from_slice(&pack_shot_fin_v9(3, 12.5, 15.0, &pts));
    let mut cursor = std::io::Cursor::new(wire);

    assert_eq!(read_server_message(&mut cursor, 9).unwrap(), ServerMessage::OwnId(3));
    assert_eq!(
        read_server_message(&mut cursor, 9).unwrap(),
        ServerMessage::PlayerPos {
            player_id: 3,
            pos: Point::new(10.0, 20.0),
        }
    );
    assert_eq!(
        read_server_message(&mut cursor, 9).unwrap(),
        ServerMessage::ShotBegin {
            player_id: 3,
            angle: 12.5,
            speed: 15.0,
            shot_id: None,
            round_id: None,
        }
    );
    assert_eq!(
        read_server_message(&mut cursor, 9).unwrap(),
        ServerMessage::ShotFin {
            player_id: 3,
            angle: 12.5,
            speed: 15.0,
            shot_id: None,
            round_id: None,
            path: pts,
        }
    );
}

#[test]
fn json_round_trip_and_sorting() {
    let val = JsonValue::parse(r#"{"z":[1,true,null,"hi\n"],"a":2.5}"#).unwrap();
    assert_eq!(
        val.to_compact_sorted(),
        r#"{"a":2.5,"z":[1,true,null,"hi\n"]}"#
    );
    let reparsed = JsonValue::parse(&val.to_pretty_string()).unwrap();
    assert_eq!(reparsed.to_compact_sorted(), val.to_compact_sorted());
}

#[test]
fn flight_tracker_v9_and_respawn_clearing() {
    let mut tracker = FlightTracker::new();
    let f = Flight::new(
        ShotSignal {
            shooter: 2,
            angle: 45.0,
            speed: 15.0,
            shot_id: None,
            round_id: None,
        },
        Point::new(100.0, 200.0),
        1.0,
    );
    tracker.launch(f);
    tracker.lock(
        f,
        TargetLock {
            player_id: 4,
            expires: 10.0,
        },
    );
    assert_eq!(tracker.locks(2.0).len(), 1);
    tracker.player_moved(4, Point::new(500.0, 500.0), 2.1);
    assert_eq!(tracker.locks(2.2).len(), 0);
    assert_eq!(tracker.contact_positions(&[Point::new(10.0, 10.0)], 2.2).len(), 2);

    let done = tracker.finish(ShotSignal {
        shooter: 2,
        angle: 45.005,
        speed: 15.0,
        shot_id: None,
        round_id: None,
    });
    assert!(done.is_some());
    assert!(tracker.active(2.5).is_empty());
}

#[test]
fn gravity_learning_and_trajectory_fit_converge() {
    let planet = Planet::new(500.0, 400.0, 28.0, 2195.2);
    let planets = [planet];
    let mut field = GravityField::new();

    // 2-point path must increment dropped without adding acceleration cell samples.
    let short_added = field.observe_path(
        &[Point::new(200.0, 200.0), Point::new(210.0, 200.0)],
        &[],
        Some(0.0),
        Some(10.0),
        false,
    );
    assert_eq!(short_added, 0);
    assert_eq!(field.dropped, 1);
    assert_eq!(field.samples, 0);

    // Observe several realistic arcs bending past the planet.
    let mut observations = Vec::new();
    for (ox, oy, ang, spd) in [
        (320.0, 320.0, 355.0, 14.0),
        (320.0, 480.0, 12.0, 15.0),
        (680.0, 320.0, 190.0, 15.0),
        (460.0, 260.0, 265.0, 12.0),
        (430.0, 400.0, 0.0, 10.0),
    ] {
        let trace = simulate_server_trace(Point::new(ox, oy), ang, spd, &planets, 45);
        field.observe_path(&trace, &[], Some(ang), Some(spd), false);
        if trace.len() >= 3 && trace.len() < 1999 {
            observations.push(TrajectoryObservation {
                path: trace,
                angle: ang,
                speed: spd,
                terminal_sample: true,
            });
        }
    }
    assert!(field.samples > 10);
    let regions = field.planet_regions(&[], &[]);
    assert!(!regions.is_empty());
    assert!(regions
        .iter()
        .any(|r| (r.x - planet.x).hypot(r.y - planet.y) < 35.0));

    let initial = [PlanetFit {
        x: planet.x + 8.0,
        y: planet.y - 6.0,
        radius: 26.0,
        mass: 1800.0,
    }];
    let fit = fit_planets_to_trajectories(&observations, &initial);
    assert!(!fit.planets.is_empty());
    assert!(fit.final_loss <= fit.initial_loss);

    let p_tuples = [(planet.x, planet.y, planet.radius, planet.mass)];
    assert!(spawn_potential(&p_tuples, Point::new(500.0, 400.0)) == 0.0);
    assert!(spawn_band_ok(&p_tuples, &[Point::new(200.0, 200.0)], 0.0));

    field.clear();
    assert_eq!(field.samples, 0);
    assert_eq!(field.coverage(), 0);
    assert!(field.impact_clusters.is_empty());
}

#[test]
fn hidden_planet_estimate_when_reused_filtered_seeded_and_cleared() {
    // Given a field seeded with one known planet, repeated reads reuse its estimate.
    let first = Planet::new(500.0, 400.0, 28.0, 2195.2);
    let second = Planet::new(900.0, 500.0, 24.0, 1382.4);
    let mut field = GravityField::new();
    field.seed_known_planets(&[first]);
    let initial = field.planet_tuple();
    assert_eq!(field.planet_tuple(), initial);

    // When a caller filters by its dynamic player position, cached geometry remains reusable.
    assert!(field
        .planet_regions(&[Point::new(first.x, first.y)], &[])
        .is_empty());
    assert_eq!(field.planet_tuple(), initial);

    // When new authoritative evidence replaces the seed, then the field is reset.
    field.seed_known_planets(&[second]);
    let updated = field.planet_tuple();
    assert_ne!(updated, initial);
    field.clear();

    // Then reset inference is observed by the next planning read.
    assert!(field.planet_tuple().is_empty());
}

#[test]
fn cold_filtered_planet_read_when_followed_by_unfiltered_read_preserves_planet() {
    // Given a cold field with a confirmed planet contact.
    let mut field = GravityField::new();
    field.impact_clusters.push(ImpactCluster {
        center_x: 500.0,
        center_y: 400.0,
        radius: 28.0,
        mass: 2195.2,
        contacts: vec![Point::new(500.0, 372.0)],
        pre_points: vec![Point::new(500.0, 360.0)],
        normals: vec![(0.0, -1.0)],
        hits: 1,
    });

    // When the first estimate request is filtered by a player at the planet center.
    assert!(field
        .planet_regions(&[Point::new(500.0, 400.0)], &[])
        .is_empty());

    // Then nearby metadata reflects the current query, while unfiltered reads retain the planet.
    let nearby = field.planet_regions(&[Point::new(500.0, 450.0)], &[]);
    assert_eq!(nearby.len(), 1);
    assert!(nearby[0].near_spawn);
    let unfiltered = field.planet_regions(&[], &[]);
    assert_eq!(unfiltered.len(), 1);
    assert!(!unfiltered[0].near_spawn);
}

#[test]
fn parallel_strategy_informed_hidden_and_slingshot() {
    let planets = [Planet::new(400.0, 300.0, 30.0, 2700.0)];
    let origin = Point::new(200.0, 300.0);
    let enemy = Point::new(600.0, 300.0);
    let mut ctx = AimContext::new(origin, vec![enemy], 0, 0);

    // Informed parallel batch matches known_trajectory_score.
    let angles = [20.0, 35.0, 325.0];
    let batch = eval_informed_batch_par(
        origin.x,
        origin.y,
        &planets,
        None,
        &[enemy],
        &angles,
        20.0,
        0.04,
        120.0,
        0,
        false,
    );
    let mut traj = ShotTrajectory::new(ctx.clone(), 20.0);
    traj.timestep = 0.04;
    traj.max_frames = Some(120.0);
    for (i, &ang) in angles.iter().enumerate() {
        let (miss, _, _) = known_trajectory_score(&traj, ang, &planets);
        if miss.is_finite() {
            assert!((batch[i].miss - miss).abs() < 1e-6);
        }
    }

    let plan = choose_informed_shot(&ctx, &planets, 40.0, None, &[], None).expect("curved shot around planet");
    let (sim_idx, sim_miss, _) = simulate_live_shot(
        origin.x,
        origin.y,
        plan.angle,
        plan.speed,
        &planets,
        &[enemy],
        None,
        None,
    );
    assert_eq!(sim_idx, 0);
    assert!(sim_miss <= PLAYER_RADIUS);

    // Blocked enemy avoidance when a safe alternative exists.
    let clear_enemy = Point::new(200.0, 500.0);
    ctx.enemies = vec![clear_enemy];
    ctx.blocked_enemies = vec![enemy];
    let p2 = choose_informed_shot(&ctx, &planets, 40.0, None, &[], None).expect("clear enemy");
    assert_eq!(p2.target, clear_enemy);

    // Slingshot counter distinguishes a flyby bend from a straight segment.
    let straight: Vec<Point> = (0..10).map(|i| Point::new(200.0 + i as f64 * 10.0, 100.0)).collect();
    assert_eq!(count_path_slingshots(&straight, &planets, None), 0);

    // Verify full 180+ degree slingshot arc around the planet increments slingshots.
    let arc: Vec<Point> = (0..40)
        .map(|i| {
            let th = std::f64::consts::PI * (i as f64 / 39.0);
            Point::new(400.0 - 55.0 * th.cos(), 300.0 - 55.0 * th.sin())
        })
        .collect();
    assert!(count_path_slingshots(&arc, &planets, None) >= 1);

    // Hidden grid parallel batch evaluation.
    let mut g = GravityField::new();
    g.seed_known_planets(&planets);
    let (ptups, grid) = sync_hidden_grid(&mut g);
    let hidden_batch = eval_hidden_batch_par(
        origin.x,
        origin.y,
        &ptups,
        grid,
        &[],
        &[(clear_enemy.x, clear_enemy.y)],
        &[400.0],
        &[270.0],
        20.0,
        0.04,
        1000,
        0,
        true,
    );
    assert!(hidden_batch[0].miss <= PLAYER_RADIUS);

    let hidden_ctx = AimContext::new(origin, vec![clear_enemy], 0, 0);
    let hidden_plan = choose_hidden_shot(
        &hidden_ctx,
        &mut g,
        40.0,
        &[],
        None,
        &HashSet::new(),
        &[],
        &[],
        None,
    );
    assert!(hidden_plan.is_some());
}

#[test]
fn visible_refinement_respects_budget_and_tiers() {
    let tiers = affordable_speed_tiers(20.0, 2);
    assert_eq!(tiers, vec![15.0, 20.0, 10.0, 5.0, 6.0, 7.0, 8.0, 12.0]);
    let deep_tiers = affordable_speed_tiers(20.0, 4);
    assert_eq!(deep_tiers, vec![15.0, 10.0, 20.0, 5.0, 6.0, 7.0, 8.0, 12.0]);
    assert_eq!(constrained_horizon_frames(600.0, 15.0, 2), 740);

    let finalists = vec![EvaluationInput {
        angle: 45.0,
        speed: 15.0,
        target: (400.0, 200.0),
        min_slingshots: 0,
        horizon_frames: 200,
    }];
    let req = RefinementRequest {
        finalists,
        energy: 30.0,
        min_slingshots: 0,
        crashed_angles: vec![],
        max_enemy_distance: Some(250.0),
    };
    let result = refine_wire_speed(&req, |inputs| {
        inputs
            .iter()
            .map(|inp| {
                let d_ang = angle_delta_deg(inp.angle, 45.0).abs();
                let miss = if (inp.speed - 14.0).abs() <= 0.1 {
                    0.5 + d_ang * 10.0
                } else {
                    2.5 + d_ang * 10.0
                };
                EvaluationResult {
                    signed_miss: miss,
                    miss,
                    confidence: 1.0,
                    flight_frames: 40.0,
                    target: inp.target,
                    slingshots: 0,
                }
            })
            .collect()
    });
    assert!(result.evaluation_count <= 110);
    let best = result.plan.unwrap();
    assert!((best.speed - 14.0).abs() < 0.2);
}

#[test]
fn rejected_engagement_yields_to_fresh_target_search() {
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let ctx = AimContext::new(origin, vec![target], 0, 0);
    let plan = ShotPlan::new(0.0, 50.0, true, target);
    let path = [origin, Point::new(200.0, 96.0), Point::new(320.0, 89.0)];
    let mut feedback = AimFeedback::new();
    assert!(feedback.observe(&ctx, &plan, &path, &[]).is_some());
    for _ in 0..newtonwars_bot::aim_feedback::ENGAGE_MAX_STALL {
        let (candidate, _) = feedback.engagement_plan(&ctx, 70.0, 0.0, 0.0, None, &[]);
        assert_eq!(candidate.expect("eligible engagement").target, target);
        feedback.reject_engagement(&ctx);
    }
    assert_eq!(feedback.engagement_plan(&ctx, 70.0, 0.0, 0.0, None, &[]), (None, false));
}

#[test]
fn engaged_wire_plausibility_accepts_clear_path_and_rejects_planet_collision() {
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let mut gravity = GravityField::new();
    let plan = ShotPlan::new(0.0, 10.0, true, target);
    let key = ShotKey::for_plan(&AimContext::new(origin, vec![target], 0, 0), &plan);
    let best = newtonwars_bot::aim_feedback::ShotOutcome {
        key,
        angle: 0.0,
        signed_miss: 0.0,
        distance: 5.0,
        axial_miss: 0.0,
        shortfall: false,
        learned_field: true,
    };
    let mut clear_context = WireValidationContext {
        origin,
        enemies: vec![(target.x, target.y)],
        gravity: &mut gravity,
        obstacles: vec![],
        min_slingshots: 0,
        min_speed: 0.0,
        observations: vec![],
    };
    assert!(engaged_wire_plan_plausible(&plan, Some(&best), &mut clear_context));
    let near_miss = ShotPlan::new(1.8, 10.0, true, target);
    assert!(!engaged_wire_plan_plausible(&near_miss, Some(&best), &mut clear_context));
    drop(clear_context);

    let mut blocked_context = WireValidationContext {
        origin,
        enemies: vec![(target.x, target.y)],
        gravity: &mut gravity,
        obstacles: vec![(200.0, 100.0, 25.0)],
        min_slingshots: 0,
        min_speed: 0.0,
        observations: vec![],
    };
    assert!(!engaged_wire_plan_plausible(&plan, Some(&best), &mut blocked_context));
}

#[test]
fn observed_miss_does_not_override_a_modeled_hit_with_a_modeled_miss() {
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let other = Point::new(200.0, 91.0);
    let enemies = vec![(target.x, target.y)];
    let mut gravity = GravityField::new();
    let ctx = AimContext::new(origin, vec![target, other], 0, 0);
    let mut original = ShotPlan::new(0.0, 20.0, true, target);
    original.flight_frames = 10.0;
    let mut corrected = ShotPlan::new(1.8, 20.0, true, target);
    corrected.flight_frames = 10.0;
    let obs = ShotOutcome {
        key: ShotKey::for_plan(&ctx, &original),
        angle: 0.0,
        signed_miss: 6.28,
        distance: 8.0,
        axial_miss: 0.0,
        shortfall: false,
        learned_field: true,
    };
    let mut wctx = WireValidationContext {
        origin,
        enemies: enemies.clone(),
        gravity: &mut gravity,
        obstacles: vec![],
        min_slingshots: 0,
        min_speed: 0.0,
        observations: vec![obs],
    };
    let choice = validate_hidden_wire_plan(&original, &corrected, &mut wctx, &[]);
    assert_eq!(choice.reason, WireChoiceReason::OriginalHitPreserved);
    assert!(choice.verified_hit);
    assert_eq!(choice.plan.angle, wire_angle_4dp(original.angle));

    wctx.enemies = vec![(target.x, target.y), (other.x, other.y)];
    let mut orig_miss = ShotPlan::new(0.0, 20.0, true, target);
    orig_miss.flight_frames = 10.0;
    let mut off_target_corr = ShotPlan::new(2.5, 20.0, true, target);
    off_target_corr.flight_frames = 10.0;
    let obs_off = ShotOutcome {
        key: ShotKey::for_plan(&ctx, &orig_miss),
        angle: 0.0,
        distance: 12.0,
        signed_miss: 12.0,
        axial_miss: 0.0,
        shortfall: false,
        learned_field: true,
    };
    wctx.observations = vec![obs_off];
    let choice = validate_hidden_wire_plan(&orig_miss, &off_target_corr, &mut wctx, &[]);
    assert_eq!(choice.reason, WireChoiceReason::OriginalHitPreserved);

    let far_target = Point::new(1100.0, 100.0);
    let far_ctx = AimContext::new(origin, vec![far_target], 0, 0);
    let mut large_miss_orig = ShotPlan::new(0.0, 20.0, true, far_target);
    large_miss_orig.flight_frames = 10.0;
    let mut large_miss_corr = ShotPlan::new(2.5, 20.0, true, far_target);
    large_miss_corr.flight_frames = 10.0;
    wctx.enemies = vec![(far_target.x, far_target.y)];
    wctx.observations = vec![ShotOutcome {
        key: ShotKey::for_plan(&far_ctx, &large_miss_orig),
        angle: 0.0,
        signed_miss: 43.6,
        distance: 40.0,
        axial_miss: 0.0,
        shortfall: false,
        learned_field: true,
    }];
    let choice = validate_hidden_wire_plan(&large_miss_orig, &large_miss_corr, &mut wctx, &[]);
    assert_eq!(choice.reason, WireChoiceReason::OriginalHitPreserved);
}

#[test]
fn corrected_hidden_wire_hit_is_recentered() {
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(900.0, 100.0);
    let mut gravity = GravityField::new();
    let mut original = ShotPlan::new(2.0, 20.0, true, target);
    original.flight_frames = 10.0;
    let mut corrected = ShotPlan::new(0.22, 20.0, true, target);
    corrected.flight_frames = 10.0;
    let mut context = WireValidationContext {
        origin,
        enemies: vec![(target.x, target.y)],
        gravity: &mut gravity,
        obstacles: vec![],
        min_slingshots: 0,
        min_speed: 0.0,
        observations: vec![],
    };
    let choice = validate_hidden_wire_plan(&original, &corrected, &mut context, &[]);
    assert_eq!(choice.reason, WireChoiceReason::CorrectedEligible);
    assert!(choice.verified_hit);
    let wire_angle = wire_angle_4dp(choice.plan.angle);
    let polished_eval = choice.evaluations.iter().find(|evaluation| evaluation.angle == wire_angle).unwrap();
    assert!(polished_eval.miss < 0.65, "{polished_eval:?}");
}

#[test]
fn mature_hidden_planner_clears_exact_planets_skips_exhausted_and_rejects_slow_low_energy_orbit() {
    let planets: Vec<Planet> = (0..3)
        .flat_map(|row| (0..8).map(move |col| Planet::new(180.0 + col as f64 * 220.0, [320.0, 560.0, 820.0][row], 18.0, 150.0)))
        .collect();
    let mut gravity = GravityField::new();
    gravity.seed_known_planets(&planets);
    gravity.paths_seen = 30;
    gravity.samples = 2000;
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let ctx = AimContext::new(origin, vec![target], 0, 0);
    let plan = choose_hidden_shot(&ctx, &mut gravity, 100.0, &[], None, &HashSet::new(), &[], &[], None)
        .expect("clean direct shot");
    assert!(plan.exact_planets.is_none());

    let exhausted = HashSet::from([(target, canon_f64_bits(plan.speed))]);
    if let Some(next_plan) = choose_hidden_shot(&ctx, &mut gravity, 100.0, &[], None, &exhausted, &[], &[], None) {
        assert_ne!(canon_f64_bits(next_plan.speed), canon_f64_bits(plan.speed));
    }

    let far_target = Point::new(1250.0, 100.0);
    let far_ctx = AimContext::new(origin, vec![far_target], 0, 0);
    assert!(choose_hidden_shot(&far_ctx, &mut gravity, 14.0, &[], None, &HashSet::new(), &[], &[], None).is_none());
}

#[test]
fn aim_feedback_hidden_wire_and_handout() {
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let ctx = AimContext::new(origin, vec![target], 0, 0);
    let plan = ShotPlan::new(0.0, 20.0, false, target);
    let key = ShotKey::for_plan(&ctx, &plan);
    let miss_path = vec![
        Point::new(100.0, 100.0),
        Point::new(200.0, 96.0),
        Point::new(300.0, 90.0),
        Point::new(320.0, 89.0),
    ];
    let (measured, err) = evaluate_miss(&key, &miss_path);
    assert!(err.is_empty(), "{err}");
    let (signed_miss, dist) = measured.unwrap();
    assert!(dist < 11.0 && signed_miss.abs() > 8.0);
    assert!(!miss_geometry(&key, &miss_path).1);

    let mut fb = AimFeedback::new();
    let outcome = fb.observe(&ctx, &plan, &miss_path, &[]).unwrap();
    assert!((outcome.distance - dist).abs() < 1e-6);
    assert_eq!(fb.engaged_key(&ctx), Some(key));
    let (eng_plan, wait) = fb.engagement_plan(&ctx, 30.0, 0.0, 0.0, None, &[]);
    assert!(!wait);
    let corrected = eng_plan.unwrap();
    assert!(corrected.angle != plan.angle);

    // Parallel probe + wire validation with exact_planets model
    let mut g = GravityField::new();
    let probe_corr = fb.correct(&ctx, &plan, &[], Some(&mut g));
    assert!(probe_corr.angle.is_finite());

    let obs_list = vec![outcome];
    let mut wctx = WireValidationContext {
        origin,
        enemies: vec![(target.x, target.y)],
        gravity: &mut g,
        obstacles: vec![],
        min_slingshots: 0,
        min_speed: 0.0,
        observations: obs_list,
    };
    let mut orig_exact = ShotPlan::new(0.0, 20.0, false, target);
    orig_exact.exact_planets = Some(vec![]);
    orig_exact.flight_frames = 15.0;
    let mut bad_corr = ShotPlan::new(20.0, 20.0, false, target);
    bad_corr.exact_planets = Some(vec![]);
    bad_corr.flight_frames = 15.0;
    let choice = validate_hidden_wire_plan(&orig_exact, &bad_corr, &mut wctx, &[]);
    assert_eq!(choice.reason, WireChoiceReason::OriginalHitPreserved);
    assert!(FEEDBACK_MATCH_RADIUS > 0.0 && ENGAGE_RADIUS > 10.0);

    // Constrained hidden shot safety
    let mut cwctx = WireValidationContext {
        origin,
        enemies: vec![(target.x, target.y)],
        gravity: &mut g,
        obstacles: vec![],
        min_slingshots: 1,
        min_speed: 0.0,
        observations: vec![],
    };
    assert!(!constrained_hidden_shot_safe(&ShotPlan::new(0.0, 20.0, true, target), &mut cwctx));

    // Handout helpers
    assert!(handout_active(HandoutMode::Handout, true));
    assert!(!handout_active(HandoutMode::Combined, true));
    assert!(drop_acceleration(origin, &[origin, Point::new(100.0, 100.5)]).is_some());

    let rev_path = vec![
        Point::new(300.0, 100.0),
        Point::new(250.0, 100.0),
        Point::new(200.0, 100.0),
        Point::new(150.0, 100.0),
        Point::new(100.0, 100.0),
        Point::new(80.0, 100.0),
    ];
    let rev = reverse_trace_candidates(&ReverseInput {
        context: ctx,
        arcs: vec![ExternalArc {
            shooter_pid: 2,
            origin: target,
            angle: 180.0,
            speed: 20.0,
            path: rev_path,
            expires_at: 100.0,
        }],
        players: vec![(1, origin), (2, target)],
        own_id: Some(1),
        energy: 40.0,
        planets: vec![],
    });
    assert_eq!(rev.len(), 1);
    assert!((rev[0].angle - 0.0).abs() < 1e-6);
}

#[test]
fn bot_matching_shot_and_animations() {
    let origin = Point::new(12.25, -3.5);
    let target = Point::new(100.0, 0.0);
    let ctx = AimContext::new(origin, vec![target], 4, 0);
    let plan = ShotPlan::new(12.3456, 20.0, false, target);
    let rec = ShotRecord {
        seq: 1,
        angle: 12.3456,
        speed: 20.0,
        origin,
        context: ctx.clone(),
        plan: plan.clone(),
        target_pid: Some(2),
        target_generation: 0,
        target_point: target,
        safety_expires_at: 99.0,
        target_moved: false,
        server_shot_id: None,
        server_round_id: None,
    };
    assert_eq!(matching_shot_index(&[rec.clone()], 12.3456, 20.0, origin), Some(0));
    assert_eq!(matching_shot_index(&[rec.clone()], 12.3457, 20.0, origin), None);

    let mut rec2 = rec.clone();
    rec2.target_pid = Some(3);
    assert_eq!(matching_shot_index(&[rec, rec2], 12.3456, 20.0, origin), None);

    for preset in ["spinner", "marquee", "typewriter", "scanner", "bounce", "glitch"] {
        let frames = name_animation_frames("TestBotNameLongerThan15", Some(preset), None).unwrap();
        assert!(!frames.is_empty());
        assert!(frames.iter().all(|f| f.len() <= 15 && f.is_ascii()));
    }
    assert!((name_animation_interval("127.0.0.1", 3490) - 0.2).abs() < 1e-9);
}

#[test]
fn live_tcp_v9_protocol_roundtrip_and_reset_audit() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let tmp = temp_test_dir("nw-v9-proto");
    let log_path = tmp.join("bot.log");

    let srv = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();

        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "n TestV9\n");

        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 9\n");

        // Send OwnId, player 1, player 2, and a debris trace (speed 3.0) that must be ignored cleanly.
        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        peer.write_all(&pack_pos(2, 400.0, 200.0)).unwrap();
        peer.write_all(&pack_shot_begin_v9(2, 180.0, 3.0)).unwrap();
        peer.write_all(&pack_shot_fin_v9(
            2,
            180.0,
            3.0,
            &[Point::new(400.0, 200.0), Point::new(397.0, 200.0), Point::new(394.0, 200.0)],
        ))
        .unwrap();
        peer.flush().unwrap();

        // Wait for energy poll 'u\n' and send 50.0 energy, then receive fired shot.
        line.clear();
        while reader.read_line(&mut line).unwrap() > 0 {
            if line == "u\n" {
                peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes()))
                    .unwrap();
                peer.flush().unwrap();
                break;
            }
            line.clear();
        }
        let mut fired_speed = 10.0f64;
        let fired_angle = loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            if let Some(spd) = line.strip_prefix("v ") {
                fired_speed = spd.trim().parse().unwrap();
                continue;
            }
            if let Ok(ang) = line.trim().parse::<f64>() {
                break ang;
            }
        };
        peer.write_all(&pack_shot_begin_v9(1, fired_angle, fired_speed))
            .unwrap();
        peer.write_all(&pack_shot_fin_v9(
            1,
            fired_angle,
            fired_speed,
            &[
                Point::new(100.0, 200.0),
                Point::new(250.0, 200.0),
                Point::new(400.0, 200.0),
            ],
        ))
        .unwrap();

        // Trigger v9 hidden round reset by moving both players (> half of 2 players).
        peer.write_all(&pack_pos(1, 150.0, 300.0)).unwrap();
        peer.write_all(&pack_pos(2, 550.0, 350.0)).unwrap();
        peer.flush().unwrap();
        thread::sleep(Duration::from_millis(80));
        drop(reader);
        drop(peer);
    });

    let mut opts = Options::new("127.0.0.1", port, "search", "TestV9");
    opts.debug_level = DebugLevel::Debug;
    opts.audit_resets = true;
    opts.debug_log_path = Some(log_path);
    opts.threads = Some(2);
    // Expected EOF/UnexpectedEof when server closes socket after verifying reset.
    let _ = run(opts);
    srv.join().unwrap();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn visualizer_exports_html_and_serves_http() {
    let tmp = temp_test_dir("nw-viz-test");
    let export_path = tmp.join("viz.html");
    let viz = BotVisualizer::new(Some(export_path.clone()), true, 0);
    let port = viz.active_port.expect("bound ephemeral HTTP port");

    let origin = Point::new(100.0, 100.0);
    let target = Point::new(300.0, 100.0);
    let ctx = AimContext::new(origin, vec![target], 0, 0);
    let plan = ShotPlan::new(0.0, 20.0, false, target);
    viz.record_shot(
        0,
        &ctx,
        &plan,
        &[origin, Point::new(200.0, 100.0), target],
        Some(0.5),
        true,
        false,
        None,
    );
    viz.flush(true);

    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .write_all(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    assert!(resp.contains("200 OK"));
    assert!(resp.contains("\"round_id\":1"));

    viz.stop();
    let html = fs::read_to_string(&export_path).unwrap();
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(!html.contains("__STATE_JSON__"));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn trial_telemetry_accuracy_and_prepare_server_work() {
    let raw = [
        "BOTTEST_SHOT_LAUNCH 1 1 1 1 0 1 10 20 100 100 Alpha primary",
        "BOTTEST_SHOT_END 2 1 1 1 player 10",
        "BOTTEST_SHOT_HIT 3 1 1 1 1 2 0 4 400 300 1",
        "BOTTEST_SCORE 4 1 1 primary 1 0 1 2 1 Alpha Beta",
    ]
    .join("\n");
    let (records, summary) = parse_shot_events(&raw, false).unwrap();
    validate_shot_artifacts(&records, &summary, None).unwrap();
    assert_eq!(summary.resolved_launches, 1);
    assert_eq!(summary.opponent_hit_rate, Some(1.0));

    let scores = parse_score_totals(&raw);
    assert_eq!(scores.for_player("Alpha").kills, 1);
    assert_eq!(scores.for_player("Beta").deaths, 1);

    let bot_out = "NW_LAUNCH {\"timestamp\":1.0,\"origin\":[100.0,100.0],\"target\":[400.0,300.0],\"speed\":20.0,\"angle\":10.0}\n";
    let acc = accuracy_for_player(&records, bot_out, "Alpha");
    assert_eq!(acc.planned_shots, 1);
    assert_eq!(acc.intended_hits, 1);
    assert_eq!(acc.intended_hit_rate(), Some(1.0));

    let planets_out = (0..24)
        .map(|i| format!("BOTTEST_PLANET 1 {:.2} 200.00 25.00 1562.50", 100.0 + i as f64 * 40.0))
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(parse_planet_events(&planets_out, true).unwrap().len(), 24);

    // Verify instrumentation prepares cleanly against reverted ../NewtonWars checkout.
    let upstream = PathBuf::from("/home/xyz00777/git/NewtonWars");
    if upstream.join("simulation.c").is_file() {
        let tmp = temp_test_dir("nw-prep-server");
        prepare_test_server(&upstream, &tmp, 64).unwrap();
        let sim_c = fs::read_to_string(tmp.join("simulation.c")).unwrap();
        assert!(sim_c.contains("BOTTEST_SHOT_LAUNCH"));
        assert!(sim_c.contains("++bottest_next_id"));
        let _ = fs::remove_dir_all(&tmp);
    }
}

#[test]
fn live_tcp_v10_protocol_config_and_round_reset() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let tmp = temp_test_dir("nw-v10-proto");
    let log_path = tmp.join("bot_v10.log");

    let srv = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();

        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "n TestV10\n");

        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 10\n");

        let mut cfg = Vec::with_capacity(52);
        cfg.extend_from_slice(&BATTLEFIELD_W.to_le_bytes());
        cfg.extend_from_slice(&BATTLEFIELD_H.to_le_bytes());
        cfg.extend_from_slice(&PLAYER_RADIUS.to_le_bytes());
        cfg.extend_from_slice(&500u32.to_le_bytes());
        cfg.extend_from_slice(&25u32.to_le_bytes());
        cfg.extend_from_slice(&2000u32.to_le_bytes());
        cfg.extend_from_slice(&16u32.to_le_bytes());
        cfg.extend_from_slice(&24u32.to_le_bytes());
        cfg.extend_from_slice(&3.0f64.to_le_bytes());

        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_msg(13, 0, &cfg)).unwrap();
        peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes())).unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        peer.write_all(&pack_pos(2, 350.0, 200.0)).unwrap();
        peer.flush().unwrap();

        line.clear();
        while reader.read_line(&mut line).unwrap() > 0 {
            if line == "u\n" {
                peer.write_all(&pack_msg(8, 1, &40.0f64.to_le_bytes()))
                    .unwrap();
                peer.flush().unwrap();
                break;
            }
            line.clear();
        }
        let mut fired_speed = 10.0f64;
        let fired_angle = loop {
            line.clear();
            reader.read_line(&mut line).unwrap();
            if let Some(spd) = line.strip_prefix("v ") {
                fired_speed = spd.trim().parse().unwrap();
                continue;
            }
            if let Ok(ang) = line.trim().parse::<f64>() {
                break ang;
            }
        };

        let mut sb = Vec::with_capacity(28);
        sb.extend_from_slice(&fired_angle.to_le_bytes());
        sb.extend_from_slice(&fired_speed.to_le_bytes());
        sb.extend_from_slice(&731u64.to_le_bytes());
        sb.extend_from_slice(&1u32.to_le_bytes());
        peer.write_all(&pack_msg(5, 1, &sb)).unwrap();

        let pts = [
            Point::new(100.0, 200.0),
            Point::new(225.0, 200.0),
            Point::new(350.0, 200.0),
        ];
        let mut sf = Vec::with_capacity(32 + pts.len() * 8);
        sf.extend_from_slice(&fired_angle.to_le_bytes());
        sf.extend_from_slice(&fired_speed.to_le_bytes());
        sf.extend_from_slice(&(pts.len() as u32).to_le_bytes());
        sf.extend_from_slice(&731u64.to_le_bytes());
        sf.extend_from_slice(&1u32.to_le_bytes());
        for pt in pts {
            sf.extend_from_slice(&(pt.x as f32).to_le_bytes());
            sf.extend_from_slice(&(pt.y as f32).to_le_bytes());
        }
        peer.write_all(&pack_msg(6, 1, &sf)).unwrap();

        // Announce Round 2 and close.
        peer.write_all(&pack_msg(12, 0, &2u32.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        thread::sleep(Duration::from_millis(60));
        drop(reader);
        drop(peer);
    });

    let mut opts = Options::new("127.0.0.1", port, "search", "TestV10");
    opts.protocol_version = 10;
    opts.debug_level = DebugLevel::Debug;
    opts.debug_log_path = Some(log_path);
    opts.threads = Some(2);
    let _ = run(opts);
    srv.join().unwrap();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn live_tcp_v10_acknowledged_overlap_reserves_target_life() {
    let _env_guard = PIPELINE_ENV_LOCK.lock().unwrap();
    let previous_pipeline = std::env::var_os("NW_HIDDEN_PIPELINE");
    std::env::remove_var("NW_HIDDEN_PIPELINE");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();

        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "n OverlapV10\n");
        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 10\n");

        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_planets_v10(&[Planet::new(1200.0, 800.0, 20.0, 0.0)]))
            .unwrap();
        peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes())).unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        peer.write_all(&pack_pos(2, 100.0, 500.0)).unwrap();
        peer.write_all(&pack_pos(3, 350.0, 200.0)).unwrap();
        peer.flush().unwrap();

        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle_a, speed_a) = read_wire_launch(&mut reader);
        assert!(angle_delta_deg(angle_a, 0.0).abs() < 8.0, "A launch angle={angle_a}");
        peer.write_all(&pack_shot_begin_v10(1, angle_a, speed_a, 731)).unwrap();
        peer.flush().unwrap();

        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle_b, speed_b) = read_wire_launch(&mut reader);
        assert!(angle_delta_deg(angle_a, angle_b).abs() > 15.0, "A={angle_a}, B={angle_b}");
        peer.write_all(&pack_shot_begin_v10(1, angle_b, speed_b, 732)).unwrap();
        peer.flush().unwrap();

        peer.write_all(&pack_shot_fin_v10(1, angle_b, speed_b, 732)).unwrap();
        peer.write_all(&pack_msg(2, 2, &[])).unwrap();
        peer.write_all(&pack_pos(3, 800.0, 600.0)).unwrap();
        peer.flush().unwrap();
        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle_new_a, speed_new_a) = read_wire_launch(&mut reader);
        assert!(
            angle_delta_deg(angle_new_a, 330.0).abs() < 8.0,
            "new-life A bearing should match its updated diagonal position, got {angle_new_a}"
        );
        peer.write_all(&pack_shot_begin_v10(1, angle_new_a, speed_new_a, 733))
            .unwrap();
        peer.write_all(&pack_shot_fin_v10(1, angle_a, speed_a, 731))
            .unwrap();
        peer.flush().unwrap();
        peer.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
        line.clear();
        let result = reader.read_line(&mut line);
        assert!(
            matches!(result, Err(ref error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)),
            "late A completion released the new-life reservation: {line:?}, result={result:?}"
        );

    });

    let mut opts = Options::new("127.0.0.1", port, "auto", "OverlapV10");
    opts.protocol_version = 10;
    opts.threads = Some(2);
    let _ = run(opts);
    srv.join().unwrap();
    match previous_pipeline {
        Some(value) => std::env::set_var("NW_HIDDEN_PIPELINE", value),
        None => std::env::remove_var("NW_HIDDEN_PIPELINE"),
    }
}

#[test]
fn live_tcp_planet_comparison_keeps_planner_blind() {
    fn first_launch_with_truth_planets(
        planets: Vec<Planet>,
        disable_periodic_telemetry: bool,
    ) -> (f64, String) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let server = thread::spawn(move || {
            let (mut peer, _) = listener.accept().unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(8))).unwrap();
            peer.write_all(b"Welcome> ").unwrap();
            peer.flush().unwrap();
            let mut reader = BufReader::new(peer.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "n BlindCompare\n");
            peer.write_all(b"Ready> ").unwrap();
            peer.flush().unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "b 10\n");

            peer.write_all(&pack_msg(1, 1, &[])).unwrap();
            peer.write_all(&pack_planets_v10(&planets)).unwrap();
            // Planets deliberately precede the initial RoundId, matching the v10 server.
            peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes())).unwrap();
            peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
            peer.write_all(&pack_pos(2, 400.0, 200.0)).unwrap();
            peer.flush().unwrap();

            read_energy_poll(&mut reader);
            peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
            peer.flush().unwrap();
            let (angle, speed) = read_wire_launch(&mut reader);
            peer.write_all(&pack_shot_begin_v10(1, angle, speed, 765))
                .unwrap();
            peer.write_all(&pack_shot_fin_v10(1, angle, speed, 765))
                .unwrap();
            peer.flush().unwrap();
            read_energy_poll(&mut reader);
            peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes()))
                .unwrap();
            peer.flush().unwrap();
            let _ = read_wire_launch(&mut reader);
            if release_rx
                .recv_timeout(Duration::from_secs(2))
                .is_err()
            {
                peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes()))
                    .unwrap();
                peer.flush().unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            }
            drop(reader);
            drop(peer);
            angle
        });

        let mut command = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"));
        command
            .args([
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--name",
                "BlindCompare",
                "--mode",
                "search",
                "--compare-real-planets",
                "--protocol-version",
                "10",
                "--threads",
                "2",
            ])
            .env("NW_REPLAY_CAPTURE", "1")
            .env("NW_DEBUG_LEVEL", "info")
            .env_remove("NW_PERIODIC_TELEMETRY");
        if disable_periodic_telemetry {
            command.env("NW_PERIODIC_TELEMETRY", "0");
        }
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let (report_tx, report_rx) = std::sync::mpsc::channel();
        let output_reader = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut output = String::new();
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if line.starts_with("fire debug:") {
                            let _ = report_tx.send(());
                        }
                        output.push_str(&line);
                    }
                }
            }
            output
        });
        let report_tick = report_rx.recv_timeout(Duration::from_secs(8));
        release_tx.send(()).unwrap();
        let _ = child.wait().unwrap();
        let angle = server.join().unwrap();
        let output = output_reader.join().unwrap();
        assert!(
            report_tick.is_ok(),
            "bot reaches a periodic fire-report tick; captured output: {output}"
        );
        (angle, output)
    }

    let (secret_angle, secret_output) =
        first_launch_with_truth_planets(vec![Planet::new(220.0, 200.0, 35.0, 4287.5)], false);
    let (empty_angle, empty_output) = first_launch_with_truth_planets(Vec::new(), true);

    assert!(secret_output.contains("blind planet comparison active"));
    assert!(secret_output.contains("bot telemetry:"));
    assert!(!empty_output.contains("bot telemetry:"));
    assert!(!secret_output.contains("aiming with informed"));
    assert!(!empty_output.contains("aiming with informed"));
    assert!(secret_output.matches("NW_LAUNCH ").count() >= 2);
    assert!(empty_output.matches("NW_LAUNCH ").count() >= 2);
    let launch = secret_output
        .lines()
        .find_map(|line| line.strip_prefix("NW_LAUNCH "))
        .and_then(|line| JsonValue::parse(line).ok())
        .expect("launch telemetry from the comparison run");
    assert_eq!(
        launch
            .get("gravity_planets")
            .and_then(JsonValue::as_array)
            .map(|planets| planets.is_empty()),
        Some(true)
    );
    assert!(angle_delta_deg(secret_angle, 0.0).abs() < 2.0);
    assert!(angle_delta_deg(secret_angle, empty_angle).abs() < 1e-4);
}

#[test]
fn live_tcp_v10_pipeline_opt_out_waits_for_shot_finish() {
    let _env_guard = PIPELINE_ENV_LOCK.lock().unwrap();
    let previous = std::env::var_os("NW_HIDDEN_PIPELINE");
    std::env::set_var("NW_HIDDEN_PIPELINE", "0");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();
        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 10\n");
        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes())).unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        peer.write_all(&pack_pos(2, 350.0, 200.0)).unwrap();
        peer.flush().unwrap();
        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle, speed) = read_wire_launch(&mut reader);
        peer.write_all(&pack_shot_begin_v10(1, angle, speed, 741)).unwrap();
        peer.flush().unwrap();

        peer.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
        line.clear();
        let result = reader.read_line(&mut line);
        assert!(
            matches!(result, Err(ref error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)),
            "opt-out emitted a command before ShotFin: {line:?}, result={result:?}"
        );

        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(&pack_shot_fin_v10(1, angle, speed, 741)).unwrap();
        peer.flush().unwrap();
    });

    let mut opts = Options::new("127.0.0.1", port, "search", "SequentialV10");
    opts.protocol_version = 10;
    opts.threads = Some(2);
    let _ = run(opts);
    srv.join().unwrap();
    match previous {
        Some(value) => std::env::set_var("NW_HIDDEN_PIPELINE", value),
        None => std::env::remove_var("NW_HIDDEN_PIPELINE"),
    }
}

#[test]
fn live_tcp_v9_acknowledged_overlap_precedes_first_finish() {
    let _env_guard = PIPELINE_ENV_LOCK.lock().unwrap();
    let previous_pipeline = std::env::var_os("NW_HIDDEN_PIPELINE");
    std::env::remove_var("NW_HIDDEN_PIPELINE");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();
        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 9\n");
        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        peer.write_all(&pack_pos(2, 800.0, 600.0)).unwrap();
        peer.write_all(&pack_pos(3, 350.0, 200.0)).unwrap();
        peer.flush().unwrap();

        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle_a, speed_a) = read_wire_launch(&mut reader);
        peer.write_all(&pack_shot_begin_v9(1, angle_a, speed_a)).unwrap();
        peer.flush().unwrap();

        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes())).unwrap();
        peer.flush().unwrap();
        let (angle_b, speed_b) = read_wire_launch(&mut reader);
        assert!(angle_delta_deg(angle_a, angle_b).abs() > 15.0);
        peer.write_all(&pack_shot_begin_v9(1, angle_b, speed_b)).unwrap();
        peer.flush().unwrap();
    });

    let mut opts = Options::new("127.0.0.1", port, "search", "OverlapV9");
    opts.threads = Some(2);
    let _ = run(opts);
    srv.join().unwrap();
    match previous_pipeline {
        Some(value) => std::env::set_var("NW_HIDDEN_PIPELINE", value),
        None => std::env::remove_var("NW_HIDDEN_PIPELINE"),
    }
}

#[test]
fn live_tcp_v10_idle_peer_assignments_do_not_block_two_own_launches() {
    let _env_guard = PIPELINE_ENV_LOCK.lock().unwrap();
    let previous = std::env::var_os("NW_HIDDEN_PIPELINE");
    std::env::set_var("NW_HIDDEN_PIPELINE", "1");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = thread::spawn(move || {
        let (mut peer, _) = listener.accept().unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        peer.write_all(b"Welcome> ").unwrap();
        peer.flush().unwrap();

        let mut reader = BufReader::new(peer.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        peer.write_all(b"Ready> ").unwrap();
        peer.flush().unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "b 10\n");

        peer.write_all(&pack_msg(1, 1, &[])).unwrap();
        peer.write_all(&pack_planets_v10(&[])).unwrap();
        peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes()))
            .unwrap();
        peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
        for (player_id, x, y) in [
            (2, 1400.0, 450.0),
            (3, 1420.0, 460.0),
            (4, 1440.0, 470.0),
            (5, 1460.0, 480.0),
            (6, 1480.0, 490.0),
            (7, 1500.0, 500.0),
        ] {
            peer.write_all(&pack_pos(player_id, x, y)).unwrap();
        }
        peer.flush().unwrap();

        read_energy_poll(&mut reader);
        peer.write_all(&pack_msg(8, 1, &50.0f64.to_le_bytes()))
            .unwrap();
        peer.flush().unwrap();
        // The first informed shot now completes its full-quality speed sweep.
        let first = read_launch_or_timeout(&mut peer, &mut reader, Duration::from_secs(8));
        if let Some((angle, speed)) = first {
            peer.write_all(&pack_shot_begin_v10(1, angle, speed, 811))
                .unwrap();
            peer.flush().unwrap();
        }
        let second = read_launch_or_timeout(&mut peer, &mut reader, Duration::from_secs(8));
        (first, second)
    });

    let mut options = Options::new("127.0.0.1", port, "auto", "IdlePeersV10");
    options.protocol_version = 10;
    options.threads = Some(2);
    let _ = run(options);
    let (first, second) = server.join().unwrap();
    match previous {
        Some(value) => std::env::set_var("NW_HIDDEN_PIPELINE", value),
        None => std::env::remove_var("NW_HIDDEN_PIPELINE"),
    }

    assert!(
        first.is_some(),
        "idle peer assignments vetoed the first launch"
    );
    assert!(
        second.is_some(),
        "idle peer assignments vetoed the next launch"
    );
}

#[test]
fn multishot_informed_plans_distinct_targets_within_energy() {
    let origin = Point::new(100.0, 200.0);
    let enemies = vec![
        Point::new(470.0, 200.0),
        Point::new(100.0, 610.0),
        Point::new(430.0, 500.0),
        Point::new(360.0, 80.0),
    ];
    let context = AimContext::new(origin, enemies, 0, 0);
    let plans = choose_informed_multishot(&context, &[], 80.0, 4, None, &[], None);
    assert!((3..=4).contains(&plans.len()), "planned {} shots", plans.len());
    assert!(plans.iter().map(|plan| plan.speed).sum::<f64>() <= 80.0);
    let mut targets = Vec::new();
    for plan in &plans {
        let (hit_index, miss, _) = simulate_live_shot(
            origin.x,
            origin.y,
            wire_angle_4dp(plan.angle),
            plan.speed,
            &[],
            &context.enemies,
            None,
            None,
        );
        assert!(hit_index >= 0 && miss <= PLAYER_RADIUS + 0.1);
        let target = context.enemies[hit_index as usize];
        assert!(
            targets
                .iter()
                .all(|prior: &Point| (prior.x - target.x).hypot(prior.y - target.y) > PLAYER_RADIUS),
            "duplicate target {:?}",
            target
        );
        targets.push(target);
    }

    let slingshot_context = AimContext::new(origin, context.enemies.clone(), 0, 1);
    let slingshot_plans =
        choose_informed_multishot(&slingshot_context, &[], 80.0, 4, None, &[], None);
    assert!(slingshot_plans.len() <= 1);
}

#[test]
fn live_tcp_v10_multishot_fires_three_distinct_targets_before_first_finish() {
    let _env_guard = PIPELINE_ENV_LOCK.lock().unwrap();
    let previous = std::env::var_os("NW_HIDDEN_PIPELINE");
    std::env::set_var("NW_HIDDEN_PIPELINE", "1");

    fn run_volley(move_second_enemy: bool) -> Vec<(f64, f64)> {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut peer, _) = listener.accept().unwrap();
            peer.set_read_timeout(Some(Duration::from_secs(12))).unwrap();
            peer.write_all(b"Welcome> ").unwrap();
            peer.flush().unwrap();
            let mut reader = BufReader::new(peer.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "n MultiVolley\n");
            peer.write_all(b"Ready> ").unwrap();
            peer.flush().unwrap();
            line.clear();
            reader.read_line(&mut line).unwrap();
            assert_eq!(line, "b 10\n");

            peer.write_all(&pack_msg(1, 1, &[])).unwrap();
            peer.write_all(&pack_planets_v10(&[])).unwrap();
            peer.write_all(&pack_msg(12, 0, &1u32.to_le_bytes())).unwrap();
            peer.write_all(&pack_pos(1, 100.0, 200.0)).unwrap();
            peer.write_all(&pack_pos(2, 470.0, 200.0)).unwrap();
            peer.write_all(&pack_pos(3, 100.0, 610.0)).unwrap();
            peer.write_all(&pack_pos(4, 430.0, 500.0)).unwrap();
            peer.write_all(&pack_pos(5, 360.0, 80.0)).unwrap();
            peer.flush().unwrap();

            let limit = if move_second_enemy { 2 } else { 3 };
            let mut launches = Vec::with_capacity(limit);
            let mut server_energy: f64 = 80.0;
            let mut last_wire_speed = 10.0;
            let mut acknowledged = 0u64;
            for index in 0..limit {
                read_energy_poll(&mut reader);
                peer.write_all(&pack_msg(8, 1, &server_energy.to_le_bytes()))
                    .unwrap();
                peer.flush().unwrap();
                let (angle, speed) =
                    read_wire_launch_with_speed(&mut reader, last_wire_speed);
                launches.push((angle, speed));
                last_wire_speed = speed;
                server_energy -= speed;
                acknowledged += 1;
                peer.write_all(&pack_shot_begin_v10(1, angle, speed, 900 + acknowledged))
                    .unwrap();
                peer.flush().unwrap();

                if move_second_enemy && index == 0 {
                    // Move player #3 after ShotBegin #1 and before the next u\n response.
                    peer.write_all(&pack_pos(3, 1450.0, 850.0)).unwrap();
                    peer.flush().unwrap();
                }
            }
            // Deliberately send no ShotFin before all asserted launches are received.
            (launches, acknowledged)
        });

        let mut options = Options::new("127.0.0.1", port, "auto", "MultiVolley");
        options.protocol_version = 10;
        options.threads = Some(2);
        let _ = run(options);
        let (launches, acknowledgements) = server.join().unwrap();
        assert_eq!(acknowledgements, launches.len() as u64);
        launches
    }

    let volleys = run_volley(false);
    assert_eq!(volleys.len(), 3, "only {} launches before finish", volleys.len());
    assert!(volleys.windows(2).all(|pair| {
        angle_delta_deg(pair[0].0, pair[1].0).abs() > 1.0
    }));

    let moved_enemy_volley = run_volley(true);
    assert_eq!(moved_enemy_volley.len(), 2);
    let old_enemy_three_angle = (200.0_f64 - 610.0)
        .atan2(100.0_f64 - 100.0)
        .to_degrees()
        .rem_euclid(360.0);
    assert!(
        angle_delta_deg(moved_enemy_volley[1].0, old_enemy_three_angle).abs() > 5.0,
        "stale queued shot fired at enemy #3's old coordinate: {:?}",
        moved_enemy_volley[1]
    );
    let current_bearings = [
        (470.0_f64 - 100.0, 200.0_f64 - 200.0),
        (1450.0_f64 - 100.0, 850.0_f64 - 200.0),
        (430.0_f64 - 100.0, 500.0_f64 - 200.0),
        (360.0_f64 - 100.0, 80.0_f64 - 200.0),
    ];
    assert!(current_bearings.iter().any(|&(dx, dy)| {
        let bearing = (-dy).atan2(dx).to_degrees().rem_euclid(360.0);
        angle_delta_deg(moved_enemy_volley[1].0, bearing).abs() <= 5.0
    }));

    match previous {
        Some(value) => std::env::set_var("NW_HIDDEN_PIPELINE", value),
        None => std::env::remove_var("NW_HIDDEN_PIPELINE"),
    }
}
