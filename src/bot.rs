//! Core TCP protocol client, rate limiter, name animator, shot scheduler,
//! round-isolation auditor, and real-time event loop.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::aim_feedback::{evaluate_miss, AimFeedback, ShotKey};
use crate::flight_tracking::{Flight, FlightTracker, ShotSignal, TargetLock};
use crate::gravity::GravityField;
use crate::handout::{
    drop_acceleration, empirical_plan, handout_active, handout_mode, reverse_trace_candidates,
    ExternalArc, HandoutMode, ReverseInput,
};
use crate::hidden_wire::{
    constrained_hidden_shot_safe, retry_hidden_route, validate_hidden_wire_plan, WireChoiceReason,
    WireValidationContext,
};
use crate::json::JsonValue;
use crate::protocol::{
    format_speed_value, read_exact_bytes, read_server_message, wire_angle_4dp, Planet, Point,
    ServerConfig, ServerMessage, BATTLEFIELD_H, BATTLEFIELD_W, ENERGY_RESERVE, PLAYER_RADIUS,
    PROTOCOL_VERSION,
};
use crate::strategy::{
    choose_hidden_shot, choose_informed_shot, exploration_shot, gravity_acc_at, simulate_live_shot,
    simulate_live_shot_with_acc, AimContext, ShotPlan,
};
use crate::thread_pool::set_global_thread_count;
use crate::visible_refinement::affordable_speed_tiers;
use crate::visualizer::BotVisualizer;

pub const NAME_MAX_LENGTH: usize = 15;
pub const NAME_ANIMATION_SPINNER: &[&str] = &["|", "/", "-", "\\"];
pub const NAME_ANIMATION_PRESETS: &[&str] = &[
    "spinner",
    "marquee",
    "typewriter",
    "scanner",
    "bounce",
    "glitch",
];
pub const NAME_ANIMATION_INTERVAL_LOCAL: f64 = 0.2;
pub const NAME_ANIMATION_INTERVAL_REMOTE: f64 = 1.0;
pub const NAME_MARQUEE_MAX_SOURCE: usize = 64;
const NAME_GLITCH_ALPHABET: &[u8] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*()-_=+[]{};:,.<>/?|~";
pub const DUMMY_KEEPALIVE_INTERVAL: f64 = 30.0;

#[derive(Debug, Clone)]
pub struct Options {
    pub host: String,
    pub port: u16,
    pub mode: String,
    pub name: String,
    pub debug: bool,
    pub name_animation: Option<String>,
    pub name_animation_frames: Option<Vec<String>>,
    pub name_animation_interval: Option<f64>,
    pub visualize: bool,
    pub visualize_port: u16,
    pub export_viz: Option<PathBuf>,
    pub min_slingshots: usize,
    pub min_shot_interval: Option<f64>,
    pub remote_byte_rate: Option<f64>,
    pub dummy: bool,
    pub hidden_planner: bool,
    pub protocol_version: u32,
    pub threads: Option<usize>,
    pub audit_resets: bool,
    pub debug_log_path: Option<PathBuf>,
}

impl Options {
    pub fn new(host: impl Into<String>, port: u16, mode: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            host: host.into(),
            port,
            mode: mode.into(),
            name: name.into(),
            debug: false,
            name_animation: None,
            name_animation_frames: None,
            name_animation_interval: None,
            visualize: false,
            visualize_port: 8080,
            export_viz: None,
            min_slingshots: 0,
            min_shot_interval: None,
            remote_byte_rate: None,
            dummy: false,
            hidden_planner: false,
            protocol_version: PROTOCOL_VERSION,
            threads: None,
            audit_resets: false,
            debug_log_path: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShotRecord {
    pub angle: f64,
    pub speed: f64,
    pub origin: Point,
    pub context: AimContext,
    pub plan: ShotPlan,
    pub target_pid: Option<u32>,
    pub target_generation: usize,
    pub target_point: Point,
    pub safety_expires_at: f64,
    pub target_moved: bool,
    pub server_shot_id: Option<u64>,
    pub server_round_id: Option<u32>,
}

pub fn matching_shot_index(
    history: &[ShotRecord],
    angle: f64,
    speed: f64,
    origin: Point,
) -> Option<usize> {
    let matches: Vec<usize> = history
        .iter()
        .enumerate()
        .filter_map(|(idx, rec)| {
            if angle == rec.angle && speed == rec.speed && origin == rec.origin {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    if matches.len() == 1 {
        return Some(matches[0]);
    }
    if !matches.is_empty() {
        let first = &history[matches[0]];
        if matches[1..].iter().all(|&idx| {
            history[idx].origin == first.origin
                && history[idx].target_pid == first.target_pid
                && history[idx].target_point == first.target_point
        }) {
            return Some(matches[0]);
        }
    }
    None
}

#[derive(Debug, Clone)]
struct DeferredSend {
    epoch: usize,
    origin: Point,
    target_pid: Option<u32>,
    generation: usize,
    use_planets: bool,
    context: AimContext,
    plan: ShotPlan,
    wire_angle: f64,
    wire_speed: f64,
    aiming_mode: &'static str,
    planning_ms: f64,
    total_aim_ms: f64,
    energy: f64,
    obstacles: Vec<(f64, f64, f64)>,
    choice_reason: Option<String>,
    selected_wire_miss: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct AuditSnapshot {
    pub gravity_cells: usize,
    pub gravity_samples: usize,
    pub gravity_paths: usize,
    pub gravity_cache: usize,
    pub feedback_keys: usize,
    pub reported_regions: usize,
    pub stale_spawn_points: usize,
    pub shot_number: usize,
    pub active_shot: bool,
    pub active_attempt: bool,
    pub pending_context: bool,
    pub started: bool,
    pub energy_request_pending: bool,
    pub waiting_for_energy: bool,
    pub energy_retry_at: f64,
}

impl AuditSnapshot {
    pub fn is_clean(&self) -> bool {
        self.gravity_cells == 0
            && self.gravity_samples == 0
            && self.gravity_paths == 0
            && self.gravity_cache == 0
            && self.feedback_keys == 0
            && self.reported_regions == 0
            && self.stale_spawn_points == 0
            && self.shot_number == 0
            && !self.active_shot
            && !self.active_attempt
            && !self.pending_context
            && !self.started
            && !self.energy_request_pending
            && !self.waiting_for_energy
            && self.energy_retry_at == 0.0
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("gravity_cells".to_string(), JsonValue::Int(self.gravity_cells as i64)),
            ("gravity_samples".to_string(), JsonValue::Int(self.gravity_samples as i64)),
            ("gravity_paths".to_string(), JsonValue::Int(self.gravity_paths as i64)),
            ("gravity_cache".to_string(), JsonValue::Int(self.gravity_cache as i64)),
            ("feedback_keys".to_string(), JsonValue::Int(self.feedback_keys as i64)),
            ("reported_regions".to_string(), JsonValue::Int(self.reported_regions as i64)),
            ("stale_spawn_points".to_string(), JsonValue::Int(self.stale_spawn_points as i64)),
            ("shot_number".to_string(), JsonValue::Int(self.shot_number as i64)),
            ("active_shot".to_string(), JsonValue::Bool(self.active_shot)),
            ("active_attempt".to_string(), JsonValue::Bool(self.active_attempt)),
            ("pending_context".to_string(), JsonValue::Bool(self.pending_context)),
            ("started".to_string(), JsonValue::Bool(self.started)),
            ("energy_request_pending".to_string(), JsonValue::Bool(self.energy_request_pending)),
            ("waiting_for_energy".to_string(), JsonValue::Bool(self.waiting_for_energy)),
            ("energy_retry_at".to_string(), JsonValue::Float(self.energy_retry_at)),
        ])
    }
}

struct DebugLogger {
    path: Option<PathBuf>,
}

impl DebugLogger {
    fn new(options: &Options) -> Self {
        if let Some(ref custom) = options.debug_log_path {
            if let Some(parent) = custom.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            println!("verbose bot log: {}", custom.display());
            return Self {
                path: Some(custom.clone()),
            };
        }
        if options.debug {
            let slug: String = options
                .name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                .collect();
            let path = PathBuf::from(format!("nwbot-debug-{slug}-{}.log", std::process::id()));
            println!("verbose bot log: {}", path.display());
            return Self { path: Some(path) };
        }
        Self { path: None }
    }

    fn enabled(&self) -> bool {
        self.path.is_some()
    }

    fn log(&self, message: &str) {
        let Some(ref path) = self.path else {
            return;
        };
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs() % 86400)
                .unwrap_or(0);
            let h = secs / 3600;
            let m = (secs % 3600) / 60;
            let s = secs % 60;
            let _ = writeln!(file, "{h:02}:{m:02}:{s:02} {message}");
        }
    }
}

pub fn printable_name(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii() && !c.is_ascii_control())
        .collect()
}

fn spinner_frames(name: &str) -> Vec<String> {
    let prefix: String = printable_name(name)
        .chars()
        .take(NAME_MAX_LENGTH - 2)
        .collect();
    NAME_ANIMATION_SPINNER
        .iter()
        .map(|s| format!("{prefix} {s}"))
        .collect()
}

fn marquee_frames(name: &str) -> Vec<String> {
    let source: String = printable_name(name)
        .chars()
        .take(NAME_MARQUEE_MAX_SOURCE)
        .collect();
    if source.is_empty() {
        return vec![" ".to_string()];
    }
    let text = format!("*** {source} ***");
    let pad = " ".repeat(NAME_MAX_LENGTH);
    let padded = format!("{pad}{text}{pad}");
    let total_chars = NAME_MAX_LENGTH + text.len();
    (1..total_chars)
        .map(|offset| padded[offset..offset + NAME_MAX_LENGTH].to_string())
        .collect()
}

fn typewriter_frames(name: &str) -> Vec<String> {
    let raw: String = printable_name(name)
        .chars()
        .take(NAME_MAX_LENGTH)
        .collect();
    let label = if raw.is_empty() {
        " ".to_string()
    } else {
        raw
    };
    let mut frames = Vec::new();
    for i in 1..=label.len() {
        frames.push(label[..i].to_string());
    }
    frames.push(label.clone());
    frames.push(label.clone());
    for i in (1..label.len()).rev() {
        frames.push(label[..i].to_string());
    }
    frames.push(" ".to_string());
    frames
}

fn scanner_frames(name: &str) -> Vec<String> {
    let raw: String = printable_name(name).chars().take(8).collect();
    let label = format!("{raw:<8}");
    let positions = [0usize, 1, 2, 3, 2, 1];
    positions
        .iter()
        .map(|&pos| {
            format!(
                "{label} [{}={}]",
                " ".repeat(pos),
                " ".repeat(3 - pos)
            )
        })
        .collect()
}

fn bounce_frames(name: &str) -> Vec<String> {
    let label: String = printable_name(name)
        .chars()
        .take(NAME_MAX_LENGTH - 4)
        .collect();
    if label.is_empty() {
        return vec![" ".to_string()];
    }
    let maximum = NAME_MAX_LENGTH - label.len();
    let mut frames = Vec::new();
    for offset in 0..=maximum {
        frames.push(format!("{}{}", " ".repeat(offset), label));
    }
    for offset in (1..maximum).rev() {
        frames.push(format!("{}{}", " ".repeat(offset), label));
    }
    frames
}

fn glitch_frames(name: &str) -> Vec<String> {
    let raw: String = printable_name(name)
        .chars()
        .take(NAME_MAX_LENGTH)
        .collect();
    let label = if raw.is_empty() {
        " ".to_string()
    } else {
        raw
    };
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for b in label.as_bytes() {
        seed = seed.rotate_left(7) ^ (*b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    if seed == 0 {
        seed = 1;
    }
    let mut next_char = || -> char {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let idx = (seed as usize) % NAME_GLITCH_ALPHABET.len();
        NAME_GLITCH_ALPHABET[idx] as char
    };
    let mut frames = Vec::new();
    for _ in 0..3 {
        let s: String = (0..label.len()).map(|_| next_char()).collect();
        frames.push(s);
    }
    for idx in 1..label.len() {
        let mut s = label[..idx].to_string();
        for _ in idx..label.len() {
            s.push(next_char());
        }
        frames.push(s);
    }
    frames.push(label.clone());
    frames.push(label);
    frames
}

pub fn name_animation_frames(
    name: &str,
    preset: Option<&str>,
    custom_frames: Option<&[String]>,
) -> Result<Vec<String>, String> {
    if let Some(custom) = custom_frames {
        let frames: Vec<String> = custom
            .iter()
            .map(|f| printable_name(f).chars().take(NAME_MAX_LENGTH).collect())
            .collect();
        if frames.is_empty() {
            return Ok(vec![" ".to_string()]);
        }
        return Ok(frames);
    }
    match preset.unwrap_or("spinner") {
        "spinner" => Ok(spinner_frames(name)),
        "marquee" => Ok(marquee_frames(name)),
        "typewriter" => Ok(typewriter_frames(name)),
        "scanner" => Ok(scanner_frames(name)),
        "bounce" => Ok(bounce_frames(name)),
        "glitch" => Ok(glitch_frames(name)),
        other => Err(format!("unknown name animation preset: {other}")),
    }
}

pub fn name_animation_interval(host: &str, port: u16) -> f64 {
    match (host, port).to_socket_addrs() {
        Ok(addrs) => {
            let mut count = 0usize;
            for addr in addrs {
                count += 1;
                if !addr.ip().is_loopback() {
                    return NAME_ANIMATION_INTERVAL_REMOTE;
                }
            }
            if count > 0 {
                NAME_ANIMATION_INTERVAL_LOCAL
            } else {
                NAME_ANIMATION_INTERVAL_REMOTE
            }
        }
        Err(_) => NAME_ANIMATION_INTERVAL_REMOTE,
    }
}

fn read_welcome(stream: &mut TcpStream) -> io::Result<()> {
    let mut welcome = Vec::with_capacity(256);
    while !welcome.ends_with(b"> ") {
        let chunk = read_exact_bytes(stream, 1)?;
        welcome.extend_from_slice(&chunk);
        if welcome.len() > 4096 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "server welcome exceeded 4096 bytes",
            ));
        }
    }
    Ok(())
}

fn wait_for_own_id_header(stream: &mut TcpStream) -> io::Result<()> {
    let mut peek_buf = [0u8; 4];
    loop {
        let n = stream.peek(&mut peek_buf)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "server closed the connection during handshake",
            ));
        }
        if n == 4 && peek_buf == [1, 0, 0, 0] {
            return Ok(());
        }
        if [1u8, 0, 0, 0].starts_with(&peek_buf[..n]) {
            thread::sleep(Duration::from_millis(1));
        } else {
            let _ = read_exact_bytes(stream, 1)?;
        }
    }
}

fn has_pending_data(stream: &TcpStream) -> io::Result<bool> {
    let mut buf = [0u8; 1];
    stream.set_nonblocking(true)?;
    let res = stream.peek(&mut buf);
    let _ = stream.set_nonblocking(false);
    match res {
        Ok(_) => Ok(true),
        Err(e)
            if e.kind() == io::ErrorKind::WouldBlock
                || e.kind() == io::ErrorKind::TimedOut =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn wait_readable_or_timeout(stream: &TcpStream, timeout: Duration) -> io::Result<bool> {
    if timeout.is_zero() {
        return has_pending_data(stream);
    }
    if has_pending_data(stream)? {
        return Ok(true);
    }
    let dur = timeout.max(Duration::from_micros(200));
    stream.set_read_timeout(Some(dur))?;
    let mut buf = [0u8; 1];
    let res = stream.peek(&mut buf);
    let _ = stream.set_read_timeout(None);
    match res {
        Ok(_) => Ok(true),
        Err(e)
            if e.kind() == io::ErrorKind::WouldBlock
                || e.kind() == io::ErrorKind::TimedOut =>
        {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

const INITIAL_BYTE_BUDGET: f64 = 400.0;
const MAX_BYTE_BUDGET: f64 = 440.0;
const CRITICAL_RESERVE: f64 = 64.0;
const ANIMATION_RESERVE: f64 = 340.0;
const POLL_RESERVE: f64 = 96.0;

struct BudgetState {
    writer: TcpStream,
    effective_byte_rate: f64,
    byte_budget: f64,
    budget_updated_at: Instant,
}

impl BudgetState {
    fn refill(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.budget_updated_at)
            .as_secs_f64();
        self.byte_budget = MAX_BYTE_BUDGET.min(self.byte_budget + elapsed * self.effective_byte_rate);
        self.budget_updated_at = now;
    }
}

struct RateLimiter {
    state: Mutex<BudgetState>,
}

impl RateLimiter {
    fn new(writer: TcpStream, base_byte_rate: f64) -> Self {
        Self {
            state: Mutex::new(BudgetState {
                writer,
                effective_byte_rate: base_byte_rate,
                byte_budget: INITIAL_BYTE_BUDGET,
                budget_updated_at: Instant::now(),
            }),
        }
    }

    fn effective_rate(&self) -> f64 {
        self.state.lock().unwrap().effective_byte_rate
    }

    fn lower_rate_if_needed(&self, adjusted_rate: f64) {
        let mut guard = self.state.lock().unwrap();
        if adjusted_rate < guard.effective_byte_rate {
            let now = Instant::now();
            guard.refill(now);
            guard.effective_byte_rate = adjusted_rate;
        }
    }

    fn send(&self, payload: &[u8], reserve: f64, drop_if_low: bool) -> io::Result<bool> {
        loop {
            let wait_s = {
                let mut guard = self.state.lock().unwrap();
                if guard.effective_byte_rate <= 0.0 {
                    guard.writer.write_all(payload)?;
                    guard.writer.flush()?;
                    return Ok(true);
                }
                let now = Instant::now();
                guard.refill(now);
                let needed = payload.len() as f64 + reserve;
                if guard.byte_budget >= needed {
                    guard.byte_budget -= payload.len() as f64;
                    guard.writer.write_all(payload)?;
                    guard.writer.flush()?;
                    return Ok(true);
                }
                if drop_if_low {
                    return Ok(false);
                }
                (needed - guard.byte_budget) / guard.effective_byte_rate
            };
            thread::sleep(Duration::from_secs_f64(wait_s.max(0.0)));
        }
    }

    fn remaining_byte_budget(&self) -> f64 {
        let mut guard = self.state.lock().unwrap();
        let now = Instant::now();
        guard.refill(now);
        guard.byte_budget
    }

    fn wait_time_for_bytes(&self, nbytes: usize, reserve: f64) -> f64 {
        let mut guard = self.state.lock().unwrap();
        if guard.effective_byte_rate <= 0.0 {
            return 0.0;
        }
        let now = Instant::now();
        guard.refill(now);
        ((nbytes as f64 + reserve - guard.byte_budget) / guard.effective_byte_rate).max(0.0)
    }
}

fn run_dummy(
    stream: &mut TcpStream,
    writer: &RateLimiter,
    name: &str,
    keepalive_interval: f64,
) -> io::Result<()> {
    let mut keepalive_at = Instant::now() + Duration::from_secs_f64(keepalive_interval);
    let mut buf = [0u8; 65536];
    loop {
        if wait_readable_or_timeout(stream, Duration::from_secs(1))? {
            use std::io::Read;
            let n = stream.read(&mut buf)?;
            if n == 0 {
                return Ok(());
            }
        }
        let now = Instant::now();
        if now >= keepalive_at {
            let cmd = format!("n {name}\n");
            if writer.send(cmd.as_bytes(), CRITICAL_RESERVE, false).is_err() {
                return Ok(());
            }
            keepalive_at = now + Duration::from_secs_f64(keepalive_interval);
        }
    }
}

fn replay_capture_enabled() -> bool {
    env::var("NW_REPLAY_CAPTURE").ok().as_deref() == Some("1")
}

fn hidden_pipeline_enabled() -> bool {
    env::var("NW_HIDDEN_PIPELINE").ok().as_deref() == Some("1")
}

fn hidden_accuracy_enabled() -> bool {
    env::var("NW_HIDDEN_ACCURACY").ok().as_deref() != Some("0")
}

fn connect_with_timeout(host: &str, port: u16, timeout: Duration) -> io::Result<TcpStream> {
    let addrs: Vec<_> = (host, port).to_socket_addrs()?.collect();
    if addrs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::AddrNotAvailable,
            format!("no addresses resolved for {host}:{port}"),
        ));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(err) => last_err = Some(err),
        }
    }
    Err(last_err.unwrap_or_else(|| io::Error::other("connection failed")))
}

fn print_launch_telemetry(
    replay_capture: bool,
    session_start: Instant,
    origin: Point,
    target: Point,
    speed: f64,
    angle: f64,
    gravity: &mut GravityField,
    obstacles: &[(f64, f64, f64)],
    traces_seen: usize,
    choice_reason: Option<&str>,
    selected_wire_miss: Option<f64>,
) {
    if !replay_capture {
        return;
    }
    let gp: Vec<JsonValue> = gravity
        .planet_tuple()
        .into_iter()
        .map(|(x, y, r_sq, m)| {
            JsonValue::Array(vec![
                JsonValue::Float(x),
                JsonValue::Float(y),
                JsonValue::Float(r_sq.sqrt()),
                JsonValue::Float(m),
            ])
        })
        .collect();
    let obs: Vec<JsonValue> = obstacles
        .iter()
        .map(|&(x, y, r)| {
            JsonValue::Array(vec![
                JsonValue::Float(x),
                JsonValue::Float(y),
                JsonValue::Float(r),
            ])
        })
        .collect();
    let obj = JsonValue::Object(vec![
        (
            "timestamp".to_string(),
            JsonValue::Float(session_start.elapsed().as_secs_f64()),
        ),
        (
            "origin".to_string(),
            JsonValue::Array(vec![JsonValue::Float(origin.x), JsonValue::Float(origin.y)]),
        ),
        (
            "target".to_string(),
            JsonValue::Array(vec![JsonValue::Float(target.x), JsonValue::Float(target.y)]),
        ),
        ("speed".to_string(), JsonValue::Float(speed)),
        ("angle".to_string(), JsonValue::Float(angle)),
        ("gravity_planets".to_string(), JsonValue::Array(gp)),
        ("obstacles".to_string(), JsonValue::Array(obs)),
        ("trace_count".to_string(), JsonValue::Int(traces_seen as i64)),
        (
            "choice_reason".to_string(),
            match choice_reason {
                Some(r) => JsonValue::Str(r.to_string()),
                None => JsonValue::Null,
            },
        ),
        (
            "selected_wire_miss".to_string(),
            match selected_wire_miss {
                Some(m) => JsonValue::Float(m),
                None => JsonValue::Null,
            },
        ),
    ]);
    println!("NW_LAUNCH {}", obj.to_compact_string());
    let _ = io::stdout().flush();
}

/// Return true if a tracked incoming shot is predicted to hit `own_id` within ~0.42s.
fn own_death_imminent(
    now_s: f64,
    incoming: &[(ShotSignal, f64, f64)],
    samples: &VecDeque<f64>,
) -> bool {
    if incoming.is_empty() {
        return false;
    }
    let hz = if samples.len() >= 2 {
        let mut sorted: Vec<f64> = samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sorted[sorted.len() / 2].clamp(15.0, 60.0)
    } else {
        25.0
    };
    let conservative_hz = (hz * 0.55).clamp(10.0, 22.0);
    incoming.iter().any(|(_, started_s, hit_frames)| {
        let elapsed_s = (now_s - *started_s).max(0.0);
        let est_total_s = *hit_frames / hz;
        let max_expiry_s = *hit_frames / conservative_hz + 1.2;
        elapsed_s <= max_expiry_s && (est_total_s - elapsed_s) <= 0.42
    })
}

/// Return true if a planned shot faces an imminent enemy respawn that could intercept the trajectory.
fn enemy_respawn_imminent(
    now_s: f64,
    incoming: &[(ShotSignal, u32, f64, f64)],
    samples: &VecDeque<f64>,
    min_slingshots: usize,
    planned_ff: f64,
) -> bool {
    if incoming.is_empty()
        || min_slingshots == 2
        || (min_slingshots == 0 && planned_ff < 62.0)
        || (min_slingshots == 1 && planned_ff < 68.0)
    {
        return false;
    }
    let hz = if samples.len() >= 2 {
        let mut sorted: Vec<f64> = samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sorted[sorted.len() / 2].clamp(15.0, 60.0)
    } else {
        25.0
    };
    let mut first_pid: Option<u32> = None;
    for &(_, pid, started_s, hit_frames) in incoming {
        let elapsed_s = (now_s - started_s).max(0.0);
        let est_total_s = hit_frames / hz;
        let rem_s = est_total_s - elapsed_s;
        if min_slingshots == 1 && (-0.08..=0.25).contains(&rem_s) {
            return true;
        }
        if min_slingshots != 1 && (-0.12..=0.75).contains(&rem_s) {
            if let Some(p0) = first_pid {
                if p0 != pid {
                    return true;
                }
            } else {
                first_pid = Some(pid);
            }
        }
    }
    false
}

/// Re-verify in informed mode that the planned wire shot still hits `target_pid` first on current positions.
fn live_shot_still_hits_target(
    origin: Point,
    wire_angle: f64,
    wire_speed: f64,
    target_pid: Option<u32>,
    own_id: Option<u32>,
    planets: &[Planet],
    players: &HashMap<u32, Point>,
) -> bool {
    if planets.is_empty() {
        return true;
    }
    let other_pids: Vec<u32> = players
        .keys()
        .copied()
        .filter(|&pid| Some(pid) != own_id)
        .collect();
    if other_pids.is_empty() {
        return false;
    }
    let other_pts: Vec<Point> = other_pids.iter().map(|pid| players[pid]).collect();
    let (hit_idx, hit_miss, _) = simulate_live_shot(
        origin.x,
        origin.y,
        wire_angle,
        wire_speed,
        planets,
        &other_pts,
        None,
        None,
    );
    hit_idx >= 0
        && hit_miss <= PLAYER_RADIUS + 0.35
        && target_pid.is_none_or(|tpid| other_pids[hit_idx as usize] == tpid)
}

/// Rank idle contender bots deterministically and pair multiple contenders with distinct targets.
fn compute_contender_deconfliction(
    own_id: u32,
    players: &HashMap<u32, Point>,
    awaiting_respawn: &HashMap<u32, f64>,
    enemies: &[(u32, Point)],
    active_flights: &[Flight],
    min_slingshots: usize,
) -> (usize, Option<u32>, HashSet<u32>) {
    if enemies.is_empty() {
        return (0, None, HashSet::new());
    }
    let busy_shooters: HashSet<u32> = active_flights
        .iter()
        .filter(|f| f.signal.speed >= 5.0)
        .map(|f| f.signal.shooter)
        .collect();
    let mut idle_shooters: Vec<u32> = players
        .keys()
        .copied()
        .filter(|&pid| {
            pid == own_id
                || (!awaiting_respawn.contains_key(&pid) && !busy_shooters.contains(&pid))
        })
        .collect();
    idle_shooters.sort_unstable();

    if enemies.len() == 1 {
        let (t_pid, t_pt) = enemies[0];
        let mut contenders: Vec<u32> = idle_shooters
            .into_iter()
            .filter(|&s_pid| s_pid != t_pid)
            .collect();
        contenders.sort_by_key(|&s_pid| {
            let sp = players[&s_pid];
            let dist_q = ((sp.x - t_pt.x).hypot(sp.y - t_pt.y) * 100.0).round() as i64;
            (dist_q, (s_pid + t_pid) % 16, s_pid)
        });
        let rank = contenders.iter().position(|&pid| pid == own_id).unwrap_or(0);
        if rank == 0 {
            return (rank, Some(t_pid), HashSet::new());
        }
        return (rank, None, HashSet::from([t_pid]));
    }

    let mut rem_shooters = idle_shooters;
    let mut rem_targets: Vec<(u32, Point)> = enemies.to_vec();
    let mut order: Vec<u32> = Vec::new();
    let mut own_assigned: Option<u32> = None;
    let mut peer_assigned: HashSet<u32> = HashSet::new();

    while !rem_shooters.is_empty() && !rem_targets.is_empty() {
        let mut best: Option<((i64, u32, u32, u32), usize, usize)> = None;
        for (si, &s_pid) in rem_shooters.iter().enumerate() {
            let sp = players[&s_pid];
            for (ti, &(t_pid, t_pt)) in rem_targets.iter().enumerate() {
                if s_pid == t_pid {
                    continue;
                }
                let raw_dist = (sp.x - t_pt.x).hypot(sp.y - t_pt.y);
                let eff_dist = if min_slingshots >= 2 {
                    (raw_dist - 380.0 * min_slingshots as f64).abs()
                } else {
                    raw_dist
                };
                let dist_q = (eff_dist * 100.0).round() as i64;
                let key = (dist_q, (s_pid + t_pid) % 16, s_pid, t_pid);
                if best.is_none_or(|(bk, _, _)| key < bk) {
                    best = Some((key, si, ti));
                }
            }
        }
        let Some((_, best_si, best_ti)) = best else {
            break;
        };
        let s_pid = rem_shooters.remove(best_si);
        let (t_pid, _) = rem_targets.remove(best_ti);
        order.push(s_pid);
        if s_pid == own_id {
            own_assigned = Some(t_pid);
        } else {
            peer_assigned.insert(t_pid);
        }
    }

    let rank = order.iter().position(|&pid| pid == own_id).unwrap_or_else(|| {
        rem_shooters.sort_unstable();
        order.len()
            + rem_shooters
                .iter()
                .position(|&pid| pid == own_id)
                .unwrap_or(0)
    });
    (rank, own_assigned, peer_assigned)
}

pub fn run(options: Options) -> io::Result<()> {
    if let Some(threads) = options.threads {
        set_global_thread_count(threads);
    }
    let session_start = Instant::now();
    let mono_secs = |inst: Instant| inst.saturating_duration_since(session_start).as_secs_f64();

    let selected_handout_mode = handout_mode();
    let (handout_enabled, handout_first) = match selected_handout_mode {
        HandoutMode::Off => (false, false),
        HandoutMode::Handout => (true, true),
        HandoutMode::Combined => (true, false),
    };
    let logger = DebugLogger::new(&options);
    logger.log(&format!(
        "session start: host={} port={} mode={} name={}",
        options.host, options.port, options.mode, options.name
    ));
    let replay_capture = replay_capture_enabled();
    let hidden_pipeline = hidden_pipeline_enabled();
    let hidden_acc = hidden_accuracy_enabled();

    let loopback = name_animation_interval(&options.host, options.port) == NAME_ANIMATION_INTERVAL_LOCAL;
    let base_byte_rate = options
        .remote_byte_rate
        .unwrap_or(if loopback { 0.0 } else { 13.5 });

    let mut connection = connect_with_timeout(&options.host, options.port, Duration::from_secs(15))?;
    let writer_stream = connection.try_clone()?;
    let limiter = Arc::new(RateLimiter::new(writer_stream, base_byte_rate));

    read_welcome(&mut connection)?;
    limiter.send(format!("n {}\n", options.name).as_bytes(), CRITICAL_RESERVE, false)?;
    read_welcome(&mut connection)?;
    limiter.send(
        format!("b {}\n", options.protocol_version).as_bytes(),
        CRITICAL_RESERVE,
        false,
    )?;
    wait_for_own_id_header(&mut connection)?;

    if options.dummy {
        println!("passive dummy mode: connected, draining updates, not firing");
        let _ = io::stdout().flush();
        return run_dummy(&mut connection, &limiter, &options.name, DUMMY_KEEPALIVE_INTERVAL);
    }

    let anim_stop = Arc::new(AtomicBool::new(false));
    let mut anim_handle: Option<JoinHandle<()>> = None;
    if options.name_animation.is_some() || options.name_animation_frames.is_some() {
        let interval = options
            .name_animation_interval
            .unwrap_or_else(|| name_animation_interval(&options.host, options.port));
        let frames = name_animation_frames(
            &options.name,
            options.name_animation.as_deref(),
            options.name_animation_frames.as_deref(),
        )
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        let animation = if options.name_animation_frames.is_some() {
            "custom"
        } else {
            options.name_animation.as_deref().unwrap_or("spinner")
        };
        println!("animating player name with {animation} every {interval:.2}s");
        let _ = io::stdout().flush();

        let anim_limiter = Arc::clone(&limiter);
        let anim_stop_flag = Arc::clone(&anim_stop);
        let handle = thread::Builder::new()
            .name("name-animation".to_string())
            .spawn(move || {
                let mut tokens = 0.0f64;
                let mut updated_at = Instant::now();
                let max_tokens = (NAME_MAX_LENGTH + 3) as f64;
                for frame in frames.iter().cycle() {
                    thread::sleep(Duration::from_secs_f64(interval));
                    if anim_stop_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    let payload = format!("n {frame}\n");
                    let eff = anim_limiter.effective_rate();
                    if eff > 0.0 {
                        let now = Instant::now();
                        let elapsed = now.saturating_duration_since(updated_at).as_secs_f64();
                        tokens = max_tokens.min(tokens + elapsed * eff * 0.25);
                        updated_at = now;
                        if tokens < payload.len() as f64 {
                            continue;
                        }
                        match anim_limiter.send(payload.as_bytes(), ANIMATION_RESERVE, true) {
                            Ok(true) => {
                                tokens -= payload.len() as f64;
                            }
                            Ok(false) => continue,
                            Err(_) => break,
                        }
                    } else if anim_limiter
                        .send(payload.as_bytes(), CRITICAL_RESERVE, false)
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok();
        anim_handle = handle;
    }

    let mut cadence_samples: VecDeque<f64> = VecDeque::with_capacity(9);
    let mut cadence_launches: HashMap<(u32, i64, i64), VecDeque<Instant>> = HashMap::new();

    let mut own_id: Option<u32> = None;
    let protocol_version = options.protocol_version;
    let mut _server_config: Option<ServerConfig> = None;
    let mut server_round_id: u32 = 0;
    let mut round_boundary_pending = false;

    let mut players: HashMap<u32, Point> = HashMap::new();
    let mut planets: Vec<Planet> = Vec::new();
    let mut gravity = GravityField::new();
    let mut feedback = AimFeedback::new();
    let mut informed = false;
    let mut started = false;
    let mut active_shot: Option<(f64, f64)> = None;
    let mut active_attempt: Option<(AimContext, ShotPlan, Option<u32>, usize)> = None;
    let mut last_aimed_target: Option<Point> = None;
    let mut in_flight_targets: HashMap<u32, (usize, f64)> = HashMap::new();
    let mut shot_history: VecDeque<ShotRecord> = VecDeque::new();
    let mut own_ring_slots: Vec<Option<(f64, f64, f64)>> = vec![None; 16];
    let mut own_ring_cursor: usize = 0;
    let mut _last_known_energy: f64 = 20.0;
    let mut last_shot_sent_at: Option<Instant> = None;
    let min_shot_interval = options
        .min_shot_interval
        .unwrap_or(if loopback { 0.0 } else { 0.5 });
    let mut last_sent_speed: Option<f64> = None;
    let mut joined = false;
    let mut position_reset_done = false;
    let mut shot_number: usize = 0;
    let mut launch_number: usize = 0;
    let mut shot_started_at: Option<Instant> = None;
    let mut pending_context: Option<AimContext> = None;
    let mut energy_request_pending = false;
    let mut waiting_for_energy = false;
    let mut energy_retry_at: Option<Instant> = None;
    let mut position_changes: HashMap<u32, Point> = HashMap::new();
    let mut external_shots = FlightTracker::new();
    let mut move_generations: HashMap<u32, usize> = HashMap::new();
    let mut awaiting_respawn: HashMap<u32, f64> = HashMap::new();
    let mut player_alive_since: HashMap<u32, f64> = HashMap::new();
    let mut player_energy_est: HashMap<u32, f64> = HashMap::new();
    let mut live_own_shots: usize = 0;
    let mut sim_hz_samples: VecDeque<f64> = VecDeque::with_capacity(9);
    let mut sim_launches: HashMap<(u32, i64, i64), VecDeque<Instant>> = HashMap::new();
    let mut sim_launch_order: VecDeque<(u32, i64, i64)> = VecDeque::new();
    let mut last_shotfin_at = Instant::now();
    let mut intermission_suspected = false;
    let mut round_epoch: usize = 0;
    let mut deferred_send: Option<DeferredSend> = None;
    let mut awaiting_launch_ack = false;
    let mut pending_launch_acks: VecDeque<(f64, f64)> = VecDeque::new();
    let mut launch_times: HashMap<(u64, u64, Point), Instant> = HashMap::new();
    let mut reported_regions: HashSet<(i32, i32)> = HashSet::new();
    let mut spawn_points: HashSet<Point> = HashSet::new();
    let mut traces_seen: usize = 0;
    let mut launches_seen: usize = 0;
    let mut external_arcs: Vec<(Flight, ExternalArc)> = Vec::new();
    let mut probed_origins: HashSet<Point> = HashSet::new();
    let mut pending_drop_probe: Option<(Point, Instant)> = None;
    let mut reset_audit_count: usize = 0;
    let mut was_idle_or_unengaged = true;
    let mut incoming_to_own: Vec<(ShotSignal, f64, f64)> = Vec::new();
    let mut incoming_to_enemies: Vec<(ShotSignal, u32, f64, f64)> = Vec::new();

    let visualizer = if options.visualize || options.export_viz.is_some() {
        Some(BotVisualizer::new(
            options.export_viz.clone(),
            options.visualize,
            options.visualize_port,
        ))
    } else {
        None
    };

    let capture_audit_snapshot = |gravity: &GravityField,
                                  feedback: &AimFeedback,
                                  reported_regions: &HashSet<(i32, i32)>,
                                  spawn_points: &HashSet<Point>,
                                  position_changes: &HashMap<u32, Point>,
                                  shot_number: usize,
                                  active_shot: &Option<(f64, f64)>,
                                  active_attempt: &Option<(AimContext, ShotPlan, Option<u32>, usize)>,
                                  pending_context: &Option<AimContext>,
                                  started: bool,
                                  energy_request_pending: bool,
                                  waiting_for_energy: bool,
                                  energy_retry_at: Option<Instant>|
     -> AuditSnapshot {
        let change_pts: HashSet<Point> = position_changes.values().copied().collect();
        let stale_spawn_points = spawn_points.difference(&change_pts).count();
        AuditSnapshot {
            gravity_cells: gravity.coverage(),
            gravity_samples: gravity.samples,
            gravity_paths: gravity.paths_seen,
            gravity_cache: gravity.acceleration_cache.len(),
            feedback_keys: feedback.observations_len(),
            reported_regions: reported_regions.len(),
            stale_spawn_points,
            shot_number,
            active_shot: active_shot.is_some(),
            active_attempt: active_attempt.is_some(),
            pending_context: pending_context.is_some(),
            started,
            energy_request_pending,
            waiting_for_energy,
            energy_retry_at: energy_retry_at.map_or(0.0, |t| mono_secs(t).max(1e-6)),
        }
    };

    let round_key = |pid: u32, angle: f64, speed: f64| -> (u32, i64, i64) {
        (pid, (angle * 100.0).round() as i64, (speed * 10000.0).round() as i64)
    };
    let launch_key = |a: f64, s: f64, o: Point| -> (u64, u64, Point) { (a.to_bits(), s.to_bits(), o) };

    let result: io::Result<()> = (|| -> io::Result<()> { loop {
        let now_inst = Instant::now();
        let now_s = mono_secs(now_inst);
        if handout_enabled {
            external_arcs.retain(|(_, arc)| arc.expires_at > now_s);
        }

        if hidden_pipeline {
            let expired: Vec<(u64, u64, Point)> = launch_times
                .iter()
                .filter_map(|(&k, &sent_at)| {
                    if now_inst.saturating_duration_since(sent_at).as_secs_f64() > 12.0 {
                        Some(k)
                    } else {
                        None
                    }
                })
                .collect();
            for key in expired {
                if let Some(sent_at) = launch_times.remove(&key) {
                    let ang = f64::from_bits(key.0);
                    let spd = f64::from_bits(key.1);
                    let orig = key.2;
                    logger.log(&format!(
                        "shot in flight timed out after {:.1}s without server completion; unlocking",
                        now_inst.saturating_duration_since(sent_at).as_secs_f64()
                    ));
                    if let Some(pos) = pending_launch_acks.iter().position(|&x| x == (ang, spd)) {
                        pending_launch_acks.remove(pos);
                    }
                    if let Some(pos) = shot_history
                        .iter()
                        .position(|r| r.angle == ang && r.speed == spd && r.origin == orig)
                    {
                        let timed_out = shot_history.remove(pos).unwrap();
                        live_own_shots = live_own_shots.saturating_sub(1);
                        awaiting_launch_ack = false;
                        started = false;
                        if let Some(tpid) = timed_out.target_pid {
                            if !shot_history.iter().any(|r| r.target_pid == Some(tpid)) {
                                in_flight_targets.remove(&tpid);
                            }
                        }
                    }
                }
            }
        } else if started {
            if let Some(st) = shot_started_at {
                let elapsed = now_inst.saturating_duration_since(st).as_secs_f64();
                if elapsed > 12.0 {
                    logger.log(&format!(
                        "shot in flight timed out after {elapsed:.1}s without server completion; unlocking"
                    ));
                    started = false;
                    active_shot = None;
                    active_attempt = None;
                    pending_context = None;
                    awaiting_launch_ack = false;
                }
            }
        }

        if deferred_send.is_some() && !has_pending_data(&connection)? {
            let ds = deferred_send.take().unwrap();
            let now_d_inst = Instant::now();
            let now_d = mono_secs(now_d_inst);
            let doomed_now: HashSet<u32> = external_shots
                .locks(now_d)
                .into_iter()
                .map(|l| l.player_id)
                .collect();
            let stolen_by_peer = if ds.use_planets {
                if let Some(oid) = own_id {
                    let mut uneng_pairs: Vec<(u32, Point)> = players
                        .iter()
                        .filter(|&(&pid, _)| {
                            pid != oid
                                && !in_flight_targets.get(&pid).is_some_and(|l| {
                                    l.0 == move_generations.get(&pid).copied().unwrap_or(0)
                                })
                                && !awaiting_respawn.contains_key(&pid)
                                && !doomed_now.contains(&pid)
                        })
                        .map(|(&pid, &pt)| (pid, pt))
                        .collect();
                    uneng_pairs.sort_by_key(|(pid, _)| *pid);
                    let active_d = external_shots.active(now_d);
                    let (_, oa_d, pa_d) = compute_contender_deconfliction(
                        oid,
                        &players,
                        &awaiting_respawn,
                        &uneng_pairs,
                        &active_d,
                        options.min_slingshots,
                    );
                    oa_d.is_none()
                        || ds.target_pid.is_some_and(|tpid| {
                            pa_d.contains(&tpid) && oa_d != Some(tpid)
                        })
                } else {
                    false
                }
            } else {
                false
            };
            let own_imminent_now =
                ds.use_planets && own_death_imminent(now_d, &incoming_to_own, &sim_hz_samples);
            let enemy_respawn_now = ds.use_planets
                && enemy_respawn_imminent(
                    now_d,
                    &incoming_to_enemies,
                    &sim_hz_samples,
                    options.min_slingshots,
                    ds.plan.flight_frames,
                );
            let live_path_valid = !ds.use_planets
                || live_shot_still_hits_target(
                    ds.context.origin,
                    ds.wire_angle,
                    ds.wire_speed,
                    ds.target_pid,
                    own_id,
                    &planets,
                    &players,
                );
            let still_valid = !intermission_suspected
                && !stolen_by_peer
                && !own_imminent_now
                && !enemy_respawn_now
                && live_path_valid
                && ds.epoch == round_epoch
                && own_id.is_some_and(|oid| players.get(&oid) == Some(&ds.origin))
                && ds.target_pid.is_none_or(|tpid| {
                    players.contains_key(&tpid)
                        && move_generations.get(&tpid).copied().unwrap_or(0) == ds.generation
                        && !awaiting_respawn.contains_key(&tpid)
                        && !in_flight_targets.contains_key(&tpid)
                        && !(ds.use_planets && doomed_now.contains(&tpid))
                });
            if still_valid {
                let (ds_speed_text, _) = format_speed_value(ds.wire_speed);
                let ds_angle_text = if ds.wire_angle == 0.0 {
                    "0.0000".to_string()
                } else {
                    format!("{:.4}", ds.wire_angle)
                };
                let need_speed =
                    last_sent_speed.is_none_or(|prev| (ds.wire_speed - prev).abs() > 1e-6);
                let ds_payload = if need_speed {
                    format!("v {ds_speed_text}\n{ds_angle_text}\n")
                } else {
                    format!("{ds_angle_text}\n")
                };
                active_attempt = Some((
                    ds.context.clone(),
                    ds.plan.clone(),
                    ds.target_pid,
                    ds.generation,
                ));
                let ff = if ds.plan.flight_frames > 0.0 {
                    ds.plan.flight_frames
                } else {
                    80.0
                };
                let lock_expiry = now_d + (ff / 5.0 + 3.0).clamp(6.0, 25.0);
                let history_expiry = now_d + (ff / 2.5 + 15.0).clamp(30.0, 120.0);
                if let Some(tpid) = ds.target_pid {
                    in_flight_targets.insert(tpid, (ds.generation, lock_expiry));
                }
                if ds.target_pid.is_none() && ds.use_planets && !planets.is_empty() {
                    let other_pids: Vec<u32> = players
                        .keys()
                        .copied()
                        .filter(|&pid| Some(pid) != own_id)
                        .collect();
                    let other_pts: Vec<Point> = other_pids.iter().map(|pid| players[pid]).collect();
                    if !other_pts.is_empty() {
                        let (hit_idx, hit_miss, hit_ff) = simulate_live_shot(
                            ds.context.origin.x,
                            ds.context.origin.y,
                            ds.wire_angle,
                            ds.wire_speed,
                            &planets,
                            &other_pts,
                            None,
                            None,
                        );
                        if hit_idx >= 0 && hit_miss <= PLAYER_RADIUS + 0.25 {
                            let actual_vpid = other_pids[hit_idx as usize];
                            if Some(actual_vpid) != ds.target_pid {
                                in_flight_targets.insert(
                                    actual_vpid,
                                    (
                                        move_generations.get(&actual_vpid).copied().unwrap_or(0),
                                        now_d + (hit_ff / 5.0 + 2.5).clamp(4.0, 25.0),
                                    ),
                                );
                            }
                        }
                    }
                }
                let target_point = ds
                    .target_pid
                    .and_then(|pid| players.get(&pid).copied())
                    .unwrap_or(ds.plan.target);
                shot_history.push_back(ShotRecord {
                    angle: ds.wire_angle,
                    speed: ds.wire_speed,
                    origin: ds.context.origin,
                    context: ds.context.clone(),
                    plan: ds.plan.clone(),
                    target_pid: ds.target_pid,
                    target_generation: ds.generation,
                    target_point,
                    safety_expires_at: history_expiry,
                    target_moved: false,
                    server_shot_id: None,
                    server_round_id: None,
                });
                launch_times.insert(launch_key(ds.wire_angle, ds.wire_speed, ds.context.origin), now_d_inst);
                feedback.record_shot(ds.context.origin, ds.wire_angle, ds.wire_speed);
                limiter.send(ds_payload.as_bytes(), CRITICAL_RESERVE, false)?;
                print_launch_telemetry(
                    replay_capture,
                    session_start,
                    ds.context.origin,
                    ds.plan.target,
                    ds.wire_speed,
                    ds.wire_angle,
                    &mut gravity,
                    &ds.obstacles,
                    traces_seen,
                    ds.choice_reason.as_deref(),
                    ds.selected_wire_miss,
                );
                last_sent_speed = Some(ds.wire_speed);
                last_shot_sent_at = Some(Instant::now());
                launch_number += 1;
                started = true;
                awaiting_launch_ack = true;
                if hidden_pipeline {
                    pending_launch_acks.push_back((ds.wire_angle, ds.wire_speed));
                }
                shot_started_at = Some(Instant::now());
                active_shot = Some((ds.plan.angle, ds.plan.speed));
                pending_context = None;
                waiting_for_energy = false;
                energy_retry_at = None;
                was_idle_or_unengaged = false;
                println!(
                    "aiming with {} at speed={:.1}, angle={:.2}° (energy={:.1}, target={:.1},{:.1}, slingshots={}, planning_ms={:.2}, total_aim_ms={:.2})",
                    ds.aiming_mode,
                    ds.plan.speed,
                    ds.plan.angle,
                    ds.energy,
                    ds.plan.target.x,
                    ds.plan.target.y,
                    ds.plan.slingshots,
                    ds.planning_ms,
                    ds.total_aim_ms
                );
                let _ = io::stdout().flush();
            } else {
                pending_context = None;
                energy_request_pending = false;
                waiting_for_energy = true;
                was_idle_or_unengaged = true;
                energy_retry_at = Some(
                    Instant::now()
                        + if own_imminent_now || enemy_respawn_now {
                            Duration::from_secs_f64(0.10)
                        } else {
                            Duration::ZERO
                        },
                );
            }
        }

        if (energy_request_pending || waiting_for_energy)
            && deferred_send.is_none()
            && !intermission_suspected
        {
            let timeout = energy_retry_at
                .map(|t| t.saturating_duration_since(Instant::now()))
                .unwrap_or(Duration::ZERO);
            let readable = wait_readable_or_timeout(&connection, timeout)?;
            if !readable {
                let retry_delay = Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 });
                if limiter.effective_rate() > 0.0
                    && limiter.remaining_byte_budget() < 2.0 + POLL_RESERVE
                {
                    energy_retry_at = Some(Instant::now() + retry_delay);
                    waiting_for_energy = true;
                    continue;
                }
                limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                energy_request_pending = true;
                waiting_for_energy = false;
                energy_retry_at = Some(Instant::now() + retry_delay);
                continue;
            }
        }

        let msg = read_server_message(&mut connection, protocol_version)?;
        let is_player_pos = matches!(msg, ServerMessage::PlayerPos { .. });
        if !is_player_pos {
            position_changes.clear();
            position_reset_done = false;
        }

        match msg {
            ServerMessage::OwnId(pid) => {
                own_id = Some(pid);
            }
            ServerMessage::PlayerLeave(pid) => {
                if let Some(departed) = players.remove(&pid) {
                    external_shots.player_moved(pid, departed, mono_secs(Instant::now()));
                }
                player_alive_since.remove(&pid);
                player_energy_est.remove(&pid);
                incoming_to_enemies.retain(|(_, epid, _, _)| *epid != pid);
                if handout_enabled {
                    external_arcs.retain(|(_, arc)| arc.shooter_pid != pid);
                }
                if let Some(ref viz) = visualizer {
                    viz.update_players(&players, own_id, None);
                }
            }
            ServerMessage::PlayerPos {
                player_id,
                pos: position,
            } => {
                let previous = players.get(&player_id).copied();
                let moved_or_respawned = previous
                    .is_some_and(|prev| (prev.x - position.x).hypot(prev.y - position.y) > 1.0)
                    || (previous.is_none() && !players.is_empty());
                let now_p = mono_secs(Instant::now());
                if previous.is_none() {
                    player_alive_since.insert(player_id, now_p);
                    player_energy_est.insert(player_id, 20.0);
                }
                if let Some(prev) = previous {
                    if (prev.x - position.x).hypot(prev.y - position.y) > 1.0 {
                        player_alive_since.insert(player_id, now_p);
                        player_energy_est.insert(player_id, 20.0);
                        if handout_enabled {
                            external_arcs.retain(|(_, arc)| arc.shooter_pid != player_id);
                            if Some(player_id) == own_id {
                                pending_drop_probe = None;
                            }
                        }
                        position_changes.insert(player_id, position);
                        let new_gen = move_generations.get(&player_id).copied().unwrap_or(0) + 1;
                        move_generations.insert(player_id, new_gen);
                        feedback.discard_position(prev);
                        for record in &mut shot_history {
                            if record.target_pid == Some(player_id)
                                && record.target_generation < new_gen
                            {
                                if (position.x - record.target_point.x)
                                    .hypot(position.y - record.target_point.y)
                                    > PLAYER_RADIUS
                                {
                                    record.target_moved = true;
                                } else {
                                    record.target_generation = new_gen;
                                }
                            }
                        }
                        if let Some(&(lock_gen, _)) = in_flight_targets.get(&player_id) {
                            if lock_gen < new_gen {
                                in_flight_targets.remove(&player_id);
                            }
                        }
                        if pending_context.is_some() && Some(player_id) != own_id {
                            pending_context = None;
                        }
                        external_shots.player_moved(player_id, prev, now_p);
                        incoming_to_enemies.retain(|(_, epid, _, _)| *epid != player_id);
                        if Some(player_id) == own_id {
                            _last_known_energy = 20.0;
                            started = false;
                            active_shot = None;
                            active_attempt = None;
                            pending_context = None;
                            energy_request_pending = false;
                            waiting_for_energy = false;
                            energy_retry_at = None;
                            awaiting_launch_ack = false;
                            intermission_suspected = false;
                            deferred_send = None;
                            live_own_shots = 0;
                            was_idle_or_unengaged = true;
                            incoming_to_own.clear();
                            logger.log(&format!(
                                "own bot respawned at ({:.1}, {:.1}); cleared active shot state",
                                position.x, position.y
                            ));
                        }
                        if handout_enabled {
                            external_arcs.clear();
                            probed_origins.clear();
                            pending_drop_probe = None;
                        }
                        if let Some(ref viz) = visualizer {
                            viz.record_death(player_id, prev, position);
                        }
                    }
                }
                if protocol_version < 10
                    && position_changes.len() >= 2usize.max(players.len() / 2 + 1)
                    && !position_reset_done
                    && !informed
                {
                    let before_snap = if options.audit_resets {
                        Some(capture_audit_snapshot(
                            &gravity,
                            &feedback,
                            &reported_regions,
                            &spawn_points,
                            &position_changes,
                            shot_number,
                            &active_shot,
                            &active_attempt,
                            &pending_context,
                            started,
                            energy_request_pending,
                            waiting_for_energy,
                            energy_retry_at,
                        ))
                    } else {
                        None
                    };
                    gravity.clear();
                    last_sent_speed = None;
                    feedback.clear();
                    feedback.clear_recent_shots();
                    reported_regions.clear();
                    spawn_points.clear();
                    move_generations.clear();
                    if let Some(ref viz) = visualizer {
                        viz.clear();
                    }
                    spawn_points.extend(position_changes.values().copied());
                    started = false;
                    awaiting_launch_ack = false;
                    in_flight_targets.clear();
                    shot_history.clear();
                    awaiting_respawn.clear();
                    pending_launch_acks.clear();
                    launch_times.clear();
                    external_shots.clear();
                    external_arcs.clear();
                    probed_origins.clear();
                    pending_drop_probe = None;
                    active_shot = None;
                    active_attempt = None;
                    last_aimed_target = None;
                    shot_number = 0;
                    launch_number = 0;
                    live_own_shots = 0;
                    round_epoch += 1;
                    intermission_suspected = false;
                    deferred_send = None;
                    sim_launches.clear();
                    sim_launch_order.clear();
                    last_shotfin_at = Instant::now();
                    let now_rst = mono_secs(last_shotfin_at);
                    player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                    player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                    pending_context = None;
                    energy_request_pending = false;
                    waiting_for_energy = false;
                    energy_retry_at = None;
                    was_idle_or_unengaged = true;
                    incoming_to_own.clear();
                    incoming_to_enemies.clear();
                    traces_seen = 0;
                    launches_seen = 0;
                    position_reset_done = true;
                    own_ring_slots = vec![None; 16];
                    own_ring_cursor = 0;
                    _last_known_energy = 20.0;
                    if let Some(before) = before_snap {
                        let after = capture_audit_snapshot(
                            &gravity,
                            &feedback,
                            &reported_regions,
                            &spawn_points,
                            &position_changes,
                            shot_number,
                            &active_shot,
                            &active_attempt,
                            &pending_context,
                            started,
                            energy_request_pending,
                            waiting_for_energy,
                            energy_retry_at,
                        );
                        if !after.is_clean() {
                            return Err(io::Error::other(format!(
                                "round state leakage: {}",
                                after.to_json().to_compact_sorted()
                            )));
                        }
                        reset_audit_count += 1;
                        let audit = JsonValue::Object(vec![
                            ("event".to_string(), JsonValue::Str("round_reset_audit".to_string())),
                            ("reset".to_string(), JsonValue::Int(reset_audit_count as i64)),
                            ("before".to_string(), before.to_json()),
                            ("after".to_string(), after.to_json()),
                            ("clean".to_string(), JsonValue::Bool(true)),
                        ]);
                        println!("{}", audit.to_compact_sorted());
                        let _ = io::stdout().flush();
                    }
                    println!("multiple players repositioned; reset learned planet map for the new round");
                    let _ = io::stdout().flush();
                    if logger.enabled() {
                        let mut sorted_changes: Vec<_> = position_changes
                            .iter()
                            .map(|(&pid, &pt)| format!("({pid}, ({:.1}, {:.1}))", pt.x, pt.y))
                            .collect();
                        sorted_changes.sort();
                        logger.log(&format!("layout reset trigger: [{}]", sorted_changes.join(", ")));
                    }
                    position_changes.clear();
                }

                players.insert(player_id, position);
                if moved_or_respawned
                    && informed
                    && options.mode != "search"
                    && !planets.is_empty()
                {
                    let now_respawn_inst = Instant::now();
                    let now_respawn = mono_secs(now_respawn_inst);
                    let hz = if sim_hz_samples.len() >= 2 {
                        let mut sorted: Vec<f64> = sim_hz_samples.iter().copied().collect();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        sorted[sorted.len() / 2]
                    } else {
                        20.0
                    };
                    let active_flights = external_shots.active(now_respawn);
                    let start_idx = active_flights.len().saturating_sub(64);
                    for flight in active_flights[start_idx..].iter().rev() {
                        if flight.signal.speed >= 4.5 && flight.signal.shooter == player_id {
                            continue;
                        }
                        let is_debris_flight = flight.signal.speed < 4.5;
                        let elapsed = flight.elapsed_frames(now_respawn, hz);
                        if elapsed >= 1999.0 {
                            continue;
                        }
                        let check_after = (elapsed - 6.0).max(0.0);
                        let victims: Vec<u32> = players
                            .keys()
                            .copied()
                            .filter(|&pid| is_debris_flight || pid != flight.signal.shooter)
                            .collect();
                        let victim_pts: Vec<Point> = victims.iter().map(|pid| players[pid]).collect();
                        let (hit_index, _, hit_frame) = simulate_live_shot_with_acc(
                            flight.origin.x,
                            flight.origin.y,
                            flight.signal.angle,
                            flight.signal.speed,
                            &planets,
                            &victim_pts,
                            None,
                            Some(check_after),
                            flight.initial_acc,
                        );
                        if hit_index >= 0 {
                            let vpid = victims[hit_index as usize];
                            if Some(vpid) == own_id {
                                if !options.hidden_planner
                                    && (!is_debris_flight || hit_frame <= 160.0)
                                    && !incoming_to_own.iter().any(|(s, _, _)| *s == flight.signal)
                                {
                                    incoming_to_own.push((
                                        flight.signal,
                                        flight.started,
                                        hit_frame,
                                    ));
                                }
                            } else {
                                let eff_hz = if is_debris_flight {
                                    hz.max(20.0)
                                } else {
                                    (hz * 0.55).clamp(10.0, 22.0)
                                };
                                let elapsed_now = ((now_respawn - flight.started) * hz).max(0.0);
                                let rem_frames = (hit_frame - elapsed_now).max(0.0);
                                let delay = rem_frames / eff_hz;
                                let pad = if is_debris_flight { 0.6 } else { 1.8 };
                                if !options.hidden_planner
                                    && !is_debris_flight
                                    && !incoming_to_enemies
                                        .iter()
                                        .any(|(s, pid, _, _)| *s == flight.signal && *pid == vpid)
                                {
                                    incoming_to_enemies.push((
                                        flight.signal,
                                        vpid,
                                        flight.started,
                                        hit_frame,
                                    ));
                                }
                                external_shots.lock(
                                    *flight,
                                    TargetLock {
                                        player_id: vpid,
                                        expires: now_respawn + delay + pad,
                                    },
                                );
                            }
                        }
                    }
                }
                awaiting_respawn.remove(&player_id);
                spawn_points.insert(position);
                if let Some(ref viz) = visualizer {
                    viz.update_players(&players, own_id, None);
                }
            }
            ServerMessage::ShotBegin {
                player_id,
                angle,
                speed,
                shot_id,
                round_id,
            } => {
                // Reverted v9 servers send no shot_id and emit debris at speed ~3.0 with uninitialized accel.
                let is_debris = shot_id == Some(0)
                    || (shot_id.is_none() && speed > 0.0 && speed < 4.5);
                let now_b_inst = Instant::now();
                let now_b = mono_secs(now_b_inst);
                let mut flight: Option<Flight> = None;
                let live_informed_cfg = informed && options.mode != "search";
                if speed > 0.0 && (!is_debris || live_informed_cfg) {
                    if let Some(&orig) = players.get(&player_id) {
                        let launch_acc = if !is_debris && !planets.is_empty() {
                            Some(gravity_acc_at(orig, &planets))
                        } else {
                            None
                        };
                        let f = external_shots.launch_with_acc(
                            Flight::new(
                                ShotSignal {
                                    shooter: player_id,
                                    angle,
                                    speed,
                                    shot_id,
                                    round_id,
                                },
                                orig,
                                now_b,
                            ),
                            launch_acc,
                        );
                        flight = Some(f);
                    }
                }
                if !is_debris && speed > 0.0 {
                    let s_key = round_key(player_id, angle, speed);
                    let is_new = !sim_launches.contains_key(&s_key);
                    let q_sim = sim_launches.entry(s_key).or_insert_with(|| VecDeque::with_capacity(4));
                    if q_sim.len() == 4 {
                        q_sim.pop_front();
                    }
                    q_sim.push_back(now_b_inst);
                    if is_new {
                        sim_launch_order.push_back(s_key);
                        while sim_launches.len() > 128 {
                            if let Some(oldest) = sim_launch_order.pop_front() {
                                if sim_launches.remove(&oldest).is_some() {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                }
                if Some(player_id) == own_id {
                    if let Some(sid) = shot_id.filter(|&s| s > 0) {
                        if let Some(rec) = shot_history.iter_mut().find(|r| {
                            r.server_shot_id.is_none() && r.angle == angle && r.speed == speed
                        }) {
                            rec.server_shot_id = Some(sid);
                            rec.server_round_id = round_id;
                            if replay_capture {
                                let ack = JsonValue::Object(vec![
                                    ("shot_id".to_string(), JsonValue::Int(sid as i64)),
                                    (
                                        "round_id".to_string(),
                                        match round_id {
                                            Some(r) => JsonValue::Int(r as i64),
                                            None => JsonValue::Null,
                                        },
                                    ),
                                    (
                                        "target".to_string(),
                                        JsonValue::Array(vec![
                                            JsonValue::Float(rec.plan.target.x),
                                            JsonValue::Float(rec.plan.target.y),
                                        ]),
                                    ),
                                ]);
                                println!("NW_LAUNCH_ACK {}", ack.to_compact_string());
                                let _ = io::stdout().flush();
                            }
                        }
                    }
                    own_ring_cursor = (own_ring_cursor + 1) % 16;
                    if let Some((ev_ang, ev_spd, _)) = own_ring_slots[own_ring_cursor].take() {
                        if let Some(ev_idx) = shot_history.iter().position(|r| {
                            (r.angle - ev_ang).abs() <= 1e-2 && (r.speed - ev_spd).abs() <= 1e-4
                        }) {
                            let evicted = shot_history.remove(ev_idx).unwrap();
                            launch_times
                                .remove(&launch_key(evicted.angle, evicted.speed, evicted.origin));
                            if let Some(pos) = pending_launch_acks.iter().position(|&p| {
                                (p.0 - evicted.angle).abs() <= 1e-2
                                    && (p.1 - evicted.speed).abs() <= 1e-4
                            }) {
                                pending_launch_acks.remove(pos);
                            }
                            if let Some(tpid) = evicted.target_pid {
                                if !shot_history.iter().any(|r| r.target_pid == Some(tpid)) {
                                    in_flight_targets.remove(&tpid);
                                }
                            }
                            live_own_shots = live_own_shots.saturating_sub(1);
                        }
                    }
                    let sim_hz_est = if sim_hz_samples.len() >= 2 {
                        let mut sorted: Vec<f64> = sim_hz_samples.iter().copied().collect();
                        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        sorted[sorted.len() / 2].max(12.0)
                    } else {
                        20.0
                    };
                    own_ring_slots[own_ring_cursor] = if speed >= 5.0 {
                        Some((angle, speed, now_b + 2000.0 / sim_hz_est + 5.0))
                    } else {
                        None
                    };
                }
                if limiter.effective_rate() > 0.0 && speed >= 5.0 {
                    let c_key = round_key(player_id, angle, speed);
                    cadence_launches.entry(c_key).or_default().push_back(now_b_inst);
                }
                launches_seen += 1;
                logger.log(&format!(
                    "player {player_id} shot begin: speed={speed:.1}, angle={angle:.2}°"
                ));
                if Some(player_id) != own_id && speed >= 5.0 {
                    if let Some(est) = player_energy_est.get_mut(&player_id) {
                        *est = (*est - speed).max(0.0);
                    }
                }
                if Some(player_id) == own_id && speed >= 5.0 {
                    live_own_shots += 1;
                    println!("shot accepted: speed={speed:.1}, angle={angle:.2}°");
                    let _ = io::stdout().flush();
                    if hidden_pipeline {
                        if let Some(pos) =
                            pending_launch_acks.iter().position(|&p| p == (angle, speed))
                        {
                            pending_launch_acks.remove(pos);
                        }
                    } else if awaiting_launch_ack {
                        started = false;
                        awaiting_launch_ack = false;
                    }
                }
                if let Some(ref f) = flight {
                    if (Some(player_id) != own_id || is_debris)
                        && live_informed_cfg
                        && !planets.is_empty()
                    {
                        let pids: Vec<u32> = players
                            .keys()
                            .copied()
                            .filter(|&pid| pid != player_id)
                            .collect();
                        let pts: Vec<Point> = pids.iter().map(|pid| players[pid]).collect();
                        let (target_index, miss_dist, flight_frames) = simulate_live_shot_with_acc(
                            f.origin.x,
                            f.origin.y,
                            angle,
                            speed,
                            &planets,
                            &pts,
                            None,
                            None,
                            f.initial_acc,
                        );
                        let max_lock_miss = if is_debris {
                            if f.initial_acc.is_some() {
                                PLAYER_RADIUS + 0.65
                            } else {
                                PLAYER_RADIUS + 1.5
                            }
                        } else {
                            PLAYER_RADIUS + 0.45
                        };
                        if target_index >= 0 && miss_dist <= max_lock_miss {
                            let cand = pids[target_index as usize];
                            if Some(cand) == own_id {
                                if !options.hidden_planner && (!is_debris || flight_frames <= 160.0) {
                                    incoming_to_own.push((f.signal, now_b, flight_frames));
                                }
                            } else {
                                let hz = if sim_hz_samples.len() >= 2 {
                                    let mut sorted: Vec<f64> = sim_hz_samples.iter().copied().collect();
                                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                                    sorted[sorted.len() / 2]
                                } else {
                                    20.0
                                };
                                let expires = if is_debris {
                                    now_b + flight_frames / hz.max(20.0) + 0.6
                                } else {
                                    let conservative_hz = (hz * 0.55).clamp(10.0, 22.0);
                                    now_b + flight_frames / conservative_hz + 2.5
                                };
                                if !options.hidden_planner && !is_debris {
                                    incoming_to_enemies.push((f.signal, cand, now_b, flight_frames));
                                }
                                external_shots.lock(
                                    *f,
                                    TargetLock {
                                        player_id: cand,
                                        expires,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            ServerMessage::ShotFin {
                player_id,
                angle,
                speed,
                shot_id,
                round_id,
                path,
            } => {
                let count = path.len();
                let is_debris = shot_id == Some(0)
                    || (shot_id.is_none() && speed > 0.0 && speed < 4.5);
                let stale_round = round_id
                    .is_some_and(|sr| server_round_id > 0 && sr != server_round_id);
                let now_f_inst = Instant::now();
                let now_f = mono_secs(now_f_inst);
                let player_snapshot: Vec<Point> = players.values().copied().collect();
                let live_informed_cfg = informed && options.mode != "search";
                let finished_flight = if !stale_round && (!is_debris || live_informed_cfg) {
                    let end_acc = if !planets.is_empty() {
                        path.last().map(|&pt| gravity_acc_at(pt, &planets))
                    } else {
                        None
                    };
                    external_shots.finish_with_acc(
                        ShotSignal {
                            shooter: player_id,
                            angle,
                            speed,
                            shot_id,
                            round_id,
                        },
                        end_acc,
                    )
                } else {
                    None
                };
                if !stale_round && !incoming_to_own.is_empty() {
                    if let Some(ref ff) = finished_flight {
                        if let Some(idx) =
                            incoming_to_own.iter().position(|(sig, _, _)| *sig == ff.signal)
                        {
                            incoming_to_own.remove(idx);
                        }
                    } else if let Some(idx) = incoming_to_own.iter().position(|(sig, _, _)| {
                        sig.shooter == player_id
                            && ((!is_debris
                                && shot_id.is_some()
                                && sig.shot_id == shot_id
                                && sig.round_id == round_id)
                                || ((sig.angle - angle).abs() <= 1e-2
                                    && (sig.speed - speed).abs() <= 1e-4))
                    }) {
                        incoming_to_own.remove(idx);
                    }
                }
                if !stale_round && !incoming_to_enemies.is_empty() {
                    if let Some(ref ff) = finished_flight {
                        incoming_to_enemies.retain(|(sig, _, _, _)| *sig != ff.signal);
                    } else {
                        incoming_to_enemies.retain(|(sig, _, _, _)| {
                            !(sig.shooter == player_id
                                && ((!is_debris
                                    && shot_id.is_some()
                                    && sig.shot_id == shot_id
                                    && sig.round_id == round_id)
                                    || ((sig.angle - angle).abs() <= 1e-2
                                        && (sig.speed - speed).abs() <= 1e-4)))
                        });
                    }
                }
                if Some(player_id) == own_id {
                    for offset in 0..16 {
                        let slot_idx = (own_ring_cursor + 1 + offset) % 16;
                        if let Some((sa, ss, _)) = own_ring_slots[slot_idx] {
                            if (sa - angle).abs() <= 1e-2 && (ss - speed).abs() <= 1e-4 {
                                own_ring_slots[slot_idx] = None;
                                break;
                            }
                        }
                    }
                }
                last_shotfin_at = now_f_inst;
                intermission_suspected = false;
                if Some(player_id) == own_id && speed >= 5.0 {
                    if !is_debris && !stale_round {
                        was_idle_or_unengaged = true;
                    }
                    if live_own_shots > 0 {
                        let matches_current = !(live_informed_cfg && !options.hidden_planner)
                            || if shot_id.is_some() {
                                shot_history.iter().any(|r| {
                                    r.server_shot_id == shot_id && r.server_round_id == round_id
                                })
                            } else {
                                !path.is_empty()
                                    && matching_shot_index(
                                        shot_history.make_contiguous(),
                                        angle,
                                        speed,
                                        path[0],
                                    )
                                    .is_some()
                            };
                        if matches_current {
                            live_own_shots -= 1;
                        }
                    }
                }
                if !is_debris && !stale_round && speed > 0.0 && path.len() >= 10 {
                    let s_key = round_key(player_id, angle, speed);
                    if let Some(q_sim) = sim_launches.get_mut(&s_key) {
                        if let Some(t0) = q_sim.pop_front() {
                            let empty = q_sim.is_empty();
                            if empty {
                                sim_launches.remove(&s_key);
                            }
                            let elapsed_sim = now_f_inst.saturating_duration_since(t0).as_secs_f64();
                            if (0.05..=40.0).contains(&elapsed_sim) {
                                if sim_hz_samples.len() == 9 {
                                    sim_hz_samples.pop_front();
                                }
                                sim_hz_samples.push_back((path.len() - 1) as f64 / elapsed_sim);
                            }
                        }
                    }
                }
                if handout_enabled && !is_debris && !stale_round {
                    let arc_now = mono_secs(Instant::now());
                    external_arcs.retain(|(_, arc)| arc.expires_at > arc_now);
                    if Some(player_id) != own_id {
                        if let Some(ff) = finished_flight {
                            if !path.is_empty()
                                && arc_now < ff.started + 25.0
                                && players.contains_key(&player_id)
                            {
                                let arc = ExternalArc {
                                    shooter_pid: player_id,
                                    origin: ff.origin,
                                    angle,
                                    speed,
                                    path: path.clone(),
                                    expires_at: ff.started + 25.0,
                                };
                                if let Some(existing) =
                                    external_arcs.iter_mut().find(|(k, _)| k == &ff)
                                {
                                    existing.1 = arc;
                                } else {
                                    external_arcs.push((ff, arc));
                                }
                            }
                        }
                    } else if speed == 0.0 {
                        if let Some((probe_origin, _)) = pending_drop_probe.take() {
                            if let Some(acc) = drop_acceleration(probe_origin, &path) {
                                gravity.observe_drop_acceleration(probe_origin, acc);
                            }
                            continue;
                        }
                    }
                }
                if replay_capture && Some(player_id) == own_id {
                    let jpath: Vec<JsonValue> = path
                        .iter()
                        .map(|p| JsonValue::Array(vec![JsonValue::Float(p.x), JsonValue::Float(p.y)]))
                        .collect();
                    let obj = JsonValue::Object(vec![
                        ("timestamp".to_string(), JsonValue::Float(mono_secs(Instant::now()))),
                        (
                            "shot_id".to_string(),
                            match shot_id {
                                Some(s) => JsonValue::Int(s as i64),
                                None => JsonValue::Null,
                            },
                        ),
                        (
                            "round_id".to_string(),
                            match round_id {
                                Some(r) => JsonValue::Int(r as i64),
                                None => JsonValue::Null,
                            },
                        ),
                        ("angle".to_string(), JsonValue::Float(angle)),
                        ("speed".to_string(), JsonValue::Float(speed)),
                        ("trace_count".to_string(), JsonValue::Int(count as i64)),
                        ("path".to_string(), JsonValue::Array(jpath)),
                    ]);
                    println!("NW_PATH {}", obj.to_compact_string());
                    let _ = io::stdout().flush();
                }
                if limiter.effective_rate() > 0.0 && speed >= 5.0 && path.len() >= 35 {
                    let c_key = round_key(player_id, angle, speed);
                    if let Some(launches) = cadence_launches.get_mut(&c_key) {
                        if let Some(t0) = launches.pop_front() {
                            let empty = launches.is_empty();
                            if empty {
                                cadence_launches.remove(&c_key);
                            }
                            let elapsed = Instant::now().saturating_duration_since(t0).as_secs_f64();
                            if (0.4..=40.0).contains(&elapsed) {
                                if cadence_samples.len() == 9 {
                                    cadence_samples.pop_front();
                                }
                                cadence_samples.push_back((path.len() - 1) as f64 / elapsed);
                                if cadence_samples.len() >= 2 {
                                    let mut ordered: Vec<f64> = cadence_samples.iter().copied().collect();
                                    ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                                    let measured_hz = ordered[(ordered.len() - 1) / 2];
                                    let adjusted_rate = base_byte_rate.min((measured_hz / 3.0 * 0.72).max(4.0));
                                    limiter.lower_rate_if_needed(adjusted_rate);
                                }
                            }
                        }
                    }
                }
                if let Some(&endpoint) = path.last() {
                    let now_ep = mono_secs(Instant::now());
                    for (&hit_pid, &hit_pos) in &players {
                        if (hit_pid != player_id || Some(hit_pid) == own_id)
                            && (endpoint.x - hit_pos.x).hypot(endpoint.y - hit_pos.y) <= PLAYER_RADIUS
                        {
                            awaiting_respawn.insert(hit_pid, now_ep + 0.5);
                        }
                    }
                }
                let hidden_layout = !informed || options.mode == "search";
                let learned = if !is_debris && !stale_round && !(informed && options.mode != "search") {
                    let contact_positions = external_shots.contact_positions(&player_snapshot, now_f);
                    let possible_hit = path.last().is_some_and(|end| {
                        contact_positions
                            .iter()
                            .any(|p| (end.x - p.x).hypot(end.y - p.y) <= 8.0)
                    });
                    gravity.observe_path(
                        &path,
                        &player_snapshot,
                        Some(angle),
                        Some(speed),
                        possible_hit,
                    )
                } else {
                    0
                };
                traces_seen += 1;
                if let Some(ref viz) = visualizer {
                    if traces_seen.is_multiple_of(5) {
                        viz.update_field(&mut gravity, &player_snapshot);
                    }
                }
                logger.log(&format!(
                    "observed player {player_id} shot: speed={speed:.1}, angle={angle:.2}°, {count} points, +{learned} samples, {} cells, {} cumulative rejected, {} paths seen",
                    gravity.coverage(),
                    gravity.dropped,
                    gravity.paths_seen
                ));
                if hidden_layout && learned > 0 && gravity.paths_seen.is_multiple_of(5) {
                    let spawn_vec: Vec<Point> = spawn_points.iter().copied().collect();
                    let p_snap: Vec<Point> = players.values().copied().collect();
                    for region in gravity.planet_regions(&p_snap, &spawn_vec) {
                        let region_key = (
                            (region.x / 100.0).round() as i32,
                            (region.y / 100.0).round() as i32,
                        );
                        if reported_regions.insert(region_key) {
                            logger.log(&format!(
                                "possible planet region near ({:.0}, {:.0}); supported by {} independent paths{}",
                                region.x,
                                region.y,
                                region.supporting_paths,
                                if region.near_spawn {
                                    " (near player spawn; low confidence)"
                                } else {
                                    ""
                                }
                            ));
                        }
                    }
                }
                if traces_seen.is_multiple_of(25) {
                    println!(
                        "learning progress: {traces_seen} paths, {} samples, {} cells, {} regions, {launches_seen} launches",
                        gravity.samples,
                        gravity.coverage(),
                        reported_regions.len()
                    );
                    let _ = io::stdout().flush();
                }

                let mut matched_attempt: Option<(AimContext, ShotPlan, Option<u32>, usize)> = None;
                let mut matched_target_moved = false;
                if Some(player_id) == own_id
                    && !shot_history.is_empty()
                    && !path.is_empty()
                    && !is_debris
                    && !stale_round
                {
                    let history_index = if shot_id.is_some() {
                        shot_history.iter().position(|r| {
                            r.server_shot_id == shot_id && r.server_round_id == round_id
                        })
                    } else {
                        matching_shot_index(shot_history.make_contiguous(), angle, speed, path[0])
                    };
                    if let Some(idx) = history_index {
                        let rec = shot_history.remove(idx).unwrap();
                        launch_times.remove(&launch_key(rec.angle, rec.speed, rec.origin));
                        matched_target_moved = rec.target_moved;
                        matched_attempt = Some((
                            rec.context,
                            rec.plan,
                            rec.target_pid,
                            rec.target_generation,
                        ));
                    }
                }
                if Some(player_id) == own_id {
                    if let Some((ref context, ref plan, target_pid, target_generation)) =
                        matched_attempt
                    {
                        let mut is_hit = false;
                        let mut is_crashed = false;
                        let mut observed_dist: Option<f64> = None;
                        if let Some(oid) = own_id {
                            let current_target = target_pid.and_then(|pid| players.get(&pid).copied());
                            let current_origin = players.get(&oid).copied();
                            let generation_changed = target_pid.is_some_and(|pid| {
                                move_generations.get(&pid).copied().unwrap_or(0) != target_generation
                            });
                            let mut observed = None;
                            let p_tuples: Vec<Planet> = if informed && options.mode != "search" {
                                planets.clone()
                            } else {
                                gravity
                                    .planet_tuple()
                                    .into_iter()
                                    .map(|(x, y, r_sq, m)| Planet::new(x, y, r_sq.sqrt(), m))
                                    .collect()
                            };
                            if path.len() >= 12 {
                                if let Some(co) = current_origin {
                                    if (co.x - context.origin.x).hypot(co.y - context.origin.y)
                                        <= PLAYER_RADIUS
                                    {
                                        let opp_enemies: Vec<Point> = players
                                            .iter()
                                            .filter(|&(&pid, _)| {
                                                pid != oid
                                                    && (Some(pid) != target_pid
                                                        || matched_target_moved
                                                        || generation_changed)
                                            })
                                            .map(|(_, &pt)| pt)
                                            .collect();
                                        feedback.observe_opportunistic(
                                            co,
                                            plan.speed,
                                            plan.angle,
                                            &opp_enemies,
                                            &path,
                                            context.min_slingshots,
                                            &p_tuples,
                                        );
                                    }
                                }
                            }
                            if let (Some(ct), Some(co)) = (current_target, current_origin) {
                                if (ct.x - plan.target.x).hypot(ct.y - plan.target.y) <= PLAYER_RADIUS
                                    && (co.x - context.origin.x).hypot(co.y - context.origin.y)
                                        <= PLAYER_RADIUS
                                    && !matched_target_moved
                                    && !generation_changed
                                {
                                    observed = feedback.observe(context, plan, &path, &p_tuples);
                                    if let Some(ref obs) = observed {
                                        observed_dist = Some(obs.distance);
                                        println!(
                                            "own-shot feedback: miss={:.2}, angle={:.2}°",
                                            obs.distance, obs.angle
                                        );
                                        let _ = io::stdout().flush();
                                        is_hit = obs.distance <= PLAYER_RADIUS;
                                        let keep_limit = if context.min_slingshots > 0 {
                                            55.0
                                        } else {
                                            24.0
                                        };
                                        if !is_hit && obs.distance <= keep_limit {
                                            last_aimed_target = Some(plan.target);
                                        } else {
                                            last_aimed_target = None;
                                        }
                                    } else if logger.enabled() {
                                        let (_, reason) =
                                            evaluate_miss(&ShotKey::for_plan(context, plan), &path);
                                        logger.log(&format!("own-shot feedback rejected: {reason}"));
                                    }
                                } else {
                                    // Path still might crash into a planet before target moved
                                    if (co.x - context.origin.x).hypot(co.y - context.origin.y)
                                        <= PLAYER_RADIUS
                                        && (3..1999).contains(&path.len())
                                    {
                                        let end = *path.last().unwrap();
                                        if (0.0..=BATTLEFIELD_W).contains(&end.x)
                                            && (0.0..=BATTLEFIELD_H).contains(&end.y)
                                            && players.values().all(|p| {
                                                (end.x - p.x).hypot(end.y - p.y) > 12.0
                                            })
                                        {
                                            feedback.record_crashed_shot(
                                                context.origin,
                                                plan.speed,
                                                plan.angle,
                                            );
                                        }
                                    }
                                    if logger.enabled() {
                                        let reason = if (ct.x - plan.target.x).hypot(ct.y - plan.target.y) > PLAYER_RADIUS {
                                            "target moved away from planned point".to_string()
                                        } else if (co.x - context.origin.x).hypot(co.y - context.origin.y) > PLAYER_RADIUS {
                                            "own origin moved during flight".to_string()
                                        } else {
                                            format!(
                                                "target moved during flight (generation {} vs launch {target_generation})",
                                                target_pid
                                                    .and_then(|pid| move_generations.get(&pid).copied())
                                                    .unwrap_or(0)
                                            )
                                        };
                                        logger.log(&format!("own-shot feedback gate rejected: {reason}"));
                                    }
                                }
                            } else {
                                if let Some(co) = current_origin {
                                    if (co.x - context.origin.x).hypot(co.y - context.origin.y)
                                        <= PLAYER_RADIUS
                                        && (3..1999).contains(&path.len())
                                    {
                                        let end = *path.last().unwrap();
                                        if (0.0..=BATTLEFIELD_W).contains(&end.x)
                                            && (0.0..=BATTLEFIELD_H).contains(&end.y)
                                            && players.values().all(|p| {
                                                (end.x - p.x).hypot(end.y - p.y) > 12.0
                                            })
                                        {
                                            feedback.record_crashed_shot(
                                                context.origin,
                                                plan.speed,
                                                plan.angle,
                                            );
                                        }
                                    }
                                }
                                if logger.enabled() {
                                    let reason = if target_pid.is_none() {
                                        "shot was not aimed at a reported player position"
                                    } else if target_pid.is_some_and(|pid| !players.contains_key(&pid))
                                    {
                                        "target report disappeared during flight"
                                    } else {
                                        "own position report disappeared during flight"
                                    };
                                    logger.log(&format!("own-shot feedback gate rejected: {reason}"));
                                }
                            }

                            let path_hit_target = !matched_target_moved
                                && !generation_changed
                                && current_target.is_some_and(|ct| {
                                    (ct.x - plan.target.x).hypot(ct.y - plan.target.y)
                                        <= PLAYER_RADIUS
                                })
                                && path.iter().any(|pt| {
                                    (pt.x - plan.target.x).hypot(pt.y - plan.target.y)
                                        <= PLAYER_RADIUS
                                });
                            let newer_same_target = target_pid.is_some_and(|tpid| {
                                let cur_gen = move_generations.get(&tpid).copied().unwrap_or(0);
                                shot_history.iter().any(|r| {
                                    r.target_pid == Some(tpid) && r.target_generation == cur_gen
                                })
                            });
                            if matched_target_moved || generation_changed {
                                logger.log("own-shot outcome: target moved before impact (hit by another player or respawned)");
                            } else if observed.as_ref().is_some_and(|o| o.distance <= PLAYER_RADIUS)
                                || path_hit_target
                            {
                                is_hit = true;
                                logger.log("own-shot outcome: hit");
                                if let Some(tpid) = target_pid {
                                    if !newer_same_target
                                        && in_flight_targets
                                            .get(&tpid)
                                            .is_some_and(|l| l.0 == target_generation)
                                    {
                                        in_flight_targets.remove(&tpid);
                                    }
                                }
                            } else {
                                logger.log("own-shot outcome: missed");
                                if let Some(tpid) = target_pid {
                                    if !newer_same_target
                                        && in_flight_targets
                                            .get(&tpid)
                                            .is_some_and(|l| l.0 == target_generation)
                                    {
                                        in_flight_targets.remove(&tpid);
                                    }
                                }
                            }

                            if (3..1999).contains(&path.len()) {
                                let end = *path.last().unwrap();
                                if (0.0..=BATTLEFIELD_W).contains(&end.x)
                                    && (0.0..=BATTLEFIELD_H).contains(&end.y)
                                    && players
                                        .values()
                                        .all(|p| (end.x - p.x).hypot(end.y - p.y) > 12.0)
                                {
                                    is_crashed = true;
                                    last_aimed_target = None;
                                }
                            }

                            if let Some(ref viz) = visualizer {
                                viz.record_shot(
                                    shot_number,
                                    context,
                                    plan,
                                    &path,
                                    observed_dist,
                                    is_hit,
                                    is_crashed,
                                    None,
                                );
                            }
                        }
                        if !hidden_pipeline && !awaiting_launch_ack {
                            started = false;
                        }
                        active_shot = None;
                        if active_attempt.as_ref().is_some_and(|a| {
                            a.1 == *plan && a.2 == target_pid && a.3 == target_generation
                        }) {
                            active_attempt = None;
                        }
                        shot_number += 1;
                    } else if let Some(ref viz) = visualizer {
                        if Some(player_id) != own_id {
                            viz.record_opponent_shot(player_id, speed, angle, &path);
                        }
                    }
                } else if let Some(ref viz) = visualizer {
                    if Some(player_id) != own_id {
                        viz.record_opponent_shot(player_id, speed, angle, &path);
                    }
                }
            }
            ServerMessage::GameMode(_) => {}
            ServerMessage::OwnEnergy { player_id, energy } => {
                if Some(player_id) == own_id {
                    _last_known_energy = energy;
                }
                if Some(player_id) == own_id
                    && energy_request_pending
                    && deferred_send.is_none()
                    && !intermission_suspected
                {
                    energy_request_pending = false;
                    let now_m = mono_secs(Instant::now());
                    let live_informed_cfg =
                        informed && options.mode != "search" && !options.hidden_planner;
                    if live_informed_cfg
                        && (!shot_history.is_empty() || live_own_shots > 0 || awaiting_launch_ack)
                    {
                        waiting_for_energy = false;
                        pending_context = None;
                        continue;
                    }
                    if live_informed_cfg
                        && own_death_imminent(now_m, &incoming_to_own, &sim_hz_samples)
                    {
                        waiting_for_energy = true;
                        pending_context = None;
                        energy_retry_at =
                            Some(Instant::now() + Duration::from_secs_f64(0.10));
                        continue;
                    }
                    if live_informed_cfg
                        && options.min_slingshots >= 3
                        && enemy_respawn_imminent(
                            now_m,
                            &incoming_to_enemies,
                            &sim_hz_samples,
                            options.min_slingshots,
                            0.0,
                        )
                    {
                        waiting_for_energy = true;
                        pending_context = None;
                        energy_retry_at =
                            Some(Instant::now() + Duration::from_secs_f64(0.08));
                        continue;
                    }
                    in_flight_targets.retain(|pid, lock| lock.1 > now_m && players.contains_key(pid));
                    awaiting_respawn.retain(|_, exp| *exp > now_m);
                    let doomed_by_external: HashSet<u32> = external_shots
                        .locks(now_m)
                        .into_iter()
                        .map(|l| l.player_id)
                        .collect();
                    let live_informed = informed && options.mode != "search";
                    let mut current_enemies: Vec<(u32, Point)> = players
                        .iter()
                        .filter(|&(&pid, _)| {
                            Some(pid) != own_id
                                && !in_flight_targets.get(&pid).is_some_and(|l| {
                                    l.0 == move_generations.get(&pid).copied().unwrap_or(0)
                                })
                                && !awaiting_respawn.contains_key(&pid)
                                && !(live_informed && doomed_by_external.contains(&pid))
                        })
                        .map(|(&pid, &pt)| (pid, pt))
                        .collect();
                    current_enemies.sort_by_key(|(pid, _)| *pid);
                    let current_enemy_pids: HashSet<u32> =
                        current_enemies.iter().map(|(pid, _)| *pid).collect();
                    let blocked_enemy_pts: Vec<Point> = players
                        .iter()
                        .filter(|&(&pid, _)| Some(pid) != own_id && !current_enemy_pids.contains(&pid))
                        .map(|(_, &pt)| pt)
                        .collect();

                    if own_id.is_none_or(|oid| !players.contains_key(&oid)) || current_enemies.is_empty() {
                        waiting_for_energy = false;
                        pending_context = None;
                    } else {
                        let own_pt = players[&own_id.unwrap()];
                        let (own_assigned, peer_assigned) = if live_informed_cfg {
                            let active_now = external_shots.active(now_m);
                            let (_, oa, pa) = compute_contender_deconfliction(
                                own_id.unwrap(),
                                &players,
                                &awaiting_respawn,
                                &current_enemies,
                                &active_now,
                                options.min_slingshots,
                            );
                            (oa, pa)
                        } else {
                            (None, HashSet::new())
                        };
                        if live_informed_cfg && own_assigned.is_none() {
                            waiting_for_energy = true;
                            pending_context = None;
                            energy_retry_at =
                                Some(Instant::now() + Duration::from_secs_f64(0.08));
                            continue;
                        }
                        let enemy_weights: Vec<f64> = current_enemies
                            .iter()
                            .map(|(pid, _)| {
                                let alive_s =
                                    (now_m - player_alive_since.get(pid).copied().unwrap_or(now_m)).max(0.0);
                                let est_e = player_energy_est.get(pid).copied().unwrap_or(20.0);
                                let peer_adj = if own_assigned == Some(*pid) {
                                    60.0
                                } else if peer_assigned.contains(pid) {
                                    -60.0
                                } else {
                                    0.0
                                };
                                (alive_s * 0.25).min(5.0) + (est_e * 0.02).min(2.0) + peer_adj
                            })
                            .collect();
                        let mut ctx = AimContext::new(
                            own_pt,
                            current_enemies.iter().map(|&(_, p)| p).collect(),
                            launch_number,
                            options.min_slingshots,
                        );
                        ctx.enemy_weights = enemy_weights;
                        ctx.blocked_enemies = blocked_enemy_pts;
                        pending_context = Some(ctx);
                    }

                    if let Some(ctx) = pending_context.clone() {
                        let planning_started = Instant::now();
                        let use_planets = informed
                            && options.mode != "search"
                            && !options.hidden_planner;
                        let handout_planning = handout_active(selected_handout_mode, use_planets);
                        let mut engaged = false;
                        let mut obstacles: Vec<(f64, f64, f64)> = Vec::new();
                        let mut plan: Option<ShotPlan> = None;

                        if handout_planning && handout_first {
                            let p_vals: Vec<Point> = players.values().copied().collect();
                            let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                            obstacles = gravity.obstacles(&p_vals, &s_vals);
                            let p_tuples: Vec<Planet> = if informed && options.mode != "search" {
                                planets.clone()
                            } else {
                                gravity
                                    .planet_tuple()
                                    .into_iter()
                                    .map(|(x, y, r_sq, m)| Planet::new(x, y, r_sq.sqrt(), m))
                                    .collect()
                            };
                            let arcs: Vec<ExternalArc> =
                                external_arcs.iter().map(|(_, a)| a.clone()).collect();
                            let player_list: Vec<(u32, Point)> =
                                players.iter().map(|(&k, &v)| (k, v)).collect();
                            let reverse_data = ReverseInput {
                                context: ctx.clone(),
                                arcs,
                                players: player_list,
                                own_id,
                                energy,
                                planets: p_tuples,
                            };
                            plan = empirical_plan(&mut feedback, &ctx, energy, &obstacles, &mut gravity);
                            if plan.is_none() {
                                plan = reverse_trace_candidates(&reverse_data).into_iter().next();
                            }
                        }

                        if plan.is_none()
                            && handout_planning
                            && handout_first
                            && gravity.paths_seen < 12
                            && !probed_origins.contains(&ctx.origin)
                        {
                            limiter.send(b"v 0\n0\n", CRITICAL_RESERVE, false)?;
                            last_sent_speed = Some(0.0);
                            probed_origins.insert(ctx.origin);
                            pending_drop_probe = Some((ctx.origin, Instant::now()));
                            last_shot_sent_at = Some(Instant::now());
                            awaiting_launch_ack = false;
                            started = false;
                            active_shot = None;
                            active_attempt = None;
                            pending_context = None;
                            waiting_for_energy = false;
                            continue;
                        }

                        let mut choice_reason: Option<String> = None;
                        let mut selected_wire_miss: Option<f64> = None;
                        let mut alternate_plans: Vec<ShotPlan> = Vec::new();
                        let collect_alternates = hidden_acc;
                        let mut aiming_mode: &'static str;

                        if handout_first && plan.is_some() {
                            aiming_mode = "handout";
                        } else if use_planets {
                            plan = choose_informed_shot(&ctx, &planets, energy, None, &[], None);
                            aiming_mode = "informed";
                        } else {
                            let p_vals: Vec<Point> = players.values().copied().collect();
                            let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                            obstacles = gravity.obstacles(&p_vals, &s_vals);
                            let (mut eng_plan, wait_for_engaged_speed) = feedback.engagement_plan(
                                &ctx,
                                energy,
                                ENERGY_RESERVE,
                                Some(&mut gravity),
                                &obstacles,
                            );
                            let t_in_f = eng_plan.as_ref().is_some_and(|ep| {
                                players.iter().any(|(&pid, &pt)| {
                                    (pt.x - ep.target.x).hypot(pt.y - ep.target.y) <= PLAYER_RADIUS
                                        && in_flight_targets.get(&pid).is_some_and(|l| {
                                            l.0 == move_generations.get(&pid).copied().unwrap_or(0)
                                        })
                                })
                            });
                            if t_in_f {
                                eng_plan = None;
                            }
                            engaged = eng_plan.is_some();
                            let engaged_key = if t_in_f || !wait_for_engaged_speed {
                                None
                            } else {
                                feedback.engaged_key(&ctx)
                            };
                            let hold_for_engaged = wait_for_engaged_speed
                                && engaged_key.is_some_and(|ek| {
                                    let best_opt = feedback.best_outcomes().get(&ek);
                                    let cap = if best_opt.is_some_and(|b| !b.shortfall && b.distance <= 12.0) {
                                        22.0
                                    } else {
                                        11.0
                                    };
                                    ek.speed + ENERGY_RESERVE - energy <= cap
                                });
                            if engaged {
                                plan = eng_plan;
                                aiming_mode = "engaged";
                            } else if let Some(ek) = engaged_key.filter(|_| hold_for_engaged) {
                                aiming_mode = "engaged";
                                logger.log(&format!(
                                    "holding fire briefly for engaged target ({:.0}, {:.0}) at speed {:.1}; energy={energy:.1}",
                                    ek.target.x, ek.target.y, ek.speed
                                ));
                            } else {
                                let last_target_pt = engaged_key
                                    .map(|ek| ek.target)
                                    .or_else(|| active_attempt.as_ref().map(|a| a.1.target))
                                    .or(last_aimed_target);
                                let exh_limit = if ctx.min_slingshots > 0 { 55.0 } else { 28.0 };
                                let exhausted: HashSet<(Point, u64)> = feedback
                                    .best_outcomes()
                                    .iter()
                                    .filter(|(k, b)| {
                                        b.distance > exh_limit && k.origin == ctx.origin
                                    })
                                    .map(|(k, _)| (k.target, k.speed.to_bits()))
                                    .collect();
                                let crashed_angles = feedback.crashed_for_origin(ctx.origin);
                                let recent_trajs = feedback.recent_trajectories();
                                plan = choose_hidden_shot(
                                    &ctx,
                                    &mut gravity,
                                    energy,
                                    &obstacles,
                                    last_target_pt,
                                    &exhausted,
                                    &crashed_angles,
                                    &recent_trajs,
                                    if collect_alternates {
                                        Some(&mut alternate_plans)
                                    } else {
                                        None
                                    },
                                );
                                aiming_mode = if plan.as_ref().is_some_and(|p| p.learned_field) {
                                    "learned-field"
                                } else {
                                    "exploration"
                                };
                            }
                        }

                        if handout_planning && !handout_first && plan.is_none() {
                            let p_vals: Vec<Point> = players.values().copied().collect();
                            let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                            obstacles = gravity.obstacles(&p_vals, &s_vals);
                            let p_tuples: Vec<Planet> = if informed && options.mode != "search" {
                                planets.clone()
                            } else {
                                gravity
                                    .planet_tuple()
                                    .into_iter()
                                    .map(|(x, y, r_sq, m)| Planet::new(x, y, r_sq.sqrt(), m))
                                    .collect()
                            };
                            let arcs: Vec<ExternalArc> =
                                external_arcs.iter().map(|(_, a)| a.clone()).collect();
                            let player_list: Vec<(u32, Point)> =
                                players.iter().map(|(&k, &v)| (k, v)).collect();
                            let reverse_data = ReverseInput {
                                context: ctx.clone(),
                                arcs,
                                players: player_list,
                                own_id,
                                energy,
                                planets: p_tuples,
                            };
                            let mut fallback =
                                empirical_plan(&mut feedback, &ctx, energy, &obstacles, &mut gravity);
                            if fallback.is_none() {
                                fallback = reverse_trace_candidates(&reverse_data).into_iter().next();
                            }
                            if fallback.is_some() {
                                plan = fallback;
                                aiming_mode = "handout";
                            }
                        }

                        let planning_ms = planning_started.elapsed().as_secs_f64() * 1000.0;
                        if plan.is_none()
                            && handout_planning
                            && gravity.paths_seen < 12
                            && !handout_first
                            && !probed_origins.contains(&ctx.origin)
                        {
                            if has_pending_data(&connection)? {
                                pending_context = None;
                                waiting_for_energy = true;
                                energy_retry_at = Some(Instant::now());
                                continue;
                            }
                            limiter.send(b"v 0\n0\n", CRITICAL_RESERVE, false)?;
                            last_sent_speed = Some(0.0);
                            probed_origins.insert(ctx.origin);
                            pending_drop_probe = Some((ctx.origin, Instant::now()));
                            last_shot_sent_at = Some(Instant::now());
                            awaiting_launch_ack = false;
                            started = false;
                            active_shot = None;
                            active_attempt = None;
                            pending_context = None;
                            waiting_for_energy = false;
                            continue;
                        }

                        let Some(mut chosen_plan) = plan else {
                            waiting_for_energy = true;
                            energy_retry_at = Some(
                                Instant::now() + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                            );
                            continue;
                        };

                        let target_pid: Option<u32>;
                        if use_planets {
                            target_pid = players
                                .iter()
                                .find(|&(&pid, &pt)| {
                                    Some(pid) != own_id
                                        && (pt.x - chosen_plan.target.x).hypot(pt.y - chosen_plan.target.y)
                                            <= PLAYER_RADIUS
                                })
                                .map(|(&pid, _)| pid);
                        } else {
                            let original_plan = chosen_plan.clone();
                            if !engaged && chosen_plan.exact_planets.is_none() {
                                let corrected = feedback.correct(
                                    &ctx,
                                    &chosen_plan,
                                    &obstacles,
                                    Some(&mut gravity),
                                );
                                if corrected.angle != chosen_plan.angle {
                                    println!(
                                        "feedback correction: {:.2}° -> {:.2}°",
                                        chosen_plan.angle, corrected.angle
                                    );
                                    let _ = io::stdout().flush();
                                }
                                chosen_plan = corrected;
                            }
                            let wire_obs = feedback.matching_observations(
                                &ShotKey::for_plan(&ctx, &original_plan),
                                0.6,
                            );
                            let mut wire_context = WireValidationContext {
                                origin: ctx.origin,
                                enemies: ctx.enemies.iter().map(|e| (e.x, e.y)).collect(),
                                gravity: &mut gravity,
                                obstacles: obstacles.clone(),
                                min_slingshots: ctx.min_slingshots,
                                observations: wire_obs,
                            };
                            let mut choice = validate_hidden_wire_plan(
                                &original_plan,
                                &chosen_plan,
                                &mut wire_context,
                                &alternate_plans,
                            );
                            if choice.reason == WireChoiceReason::BothUnmeasurable {
                                if let Some(retry) = retry_hidden_route(&original_plan, &mut wire_context)
                                {
                                    choice = retry;
                                }
                            }
                            chosen_plan = choice.plan.clone();
                            let mut used_exploration_fallback = false;
                            if chosen_plan.learned_field && !choice.verified_hit {
                                let exp_speeds =
                                    affordable_speed_tiers(energy, ctx.min_slingshots);
                                if !exp_speeds.is_empty() {
                                    let crashed = feedback.crashed_for_origin(ctx.origin);
                                    let recent = feedback.recent_trajectories();
                                    chosen_plan = exploration_shot(
                                        &ctx,
                                        &exp_speeds,
                                        &obstacles,
                                        &HashSet::new(),
                                        Some(wire_context.gravity),
                                        &crashed,
                                        &recent,
                                        false,
                                    );
                                    aiming_mode = "exploration";
                                    used_exploration_fallback = true;
                                }
                            }
                            if ctx.min_slingshots > 0
                                && !constrained_hidden_shot_safe(&chosen_plan, &mut wire_context)
                            {
                                logger.log("deferred constrained hidden shot with a predicted premature hit");
                                pending_context = None;
                                energy_request_pending = false;
                                waiting_for_energy = true;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                                );
                                continue;
                            }
                            if chosen_plan.learned_field && !choice.verified_hit {
                                logger.log(&format!(
                                    "deferred unverified hidden plan: {}; target=({:.1},{:.1})",
                                    choice.reason.as_str(),
                                    chosen_plan.target.x,
                                    chosen_plan.target.y
                                ));
                                pending_context = None;
                                energy_request_pending = false;
                                waiting_for_energy = true;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                                );
                                continue;
                            }
                            choice_reason = Some(
                                if used_exploration_fallback {
                                    "exploration_after_unverified"
                                } else {
                                    choice.reason.as_str()
                                }
                                .to_string(),
                            );
                            selected_wire_miss = choice
                                .evaluations
                                .iter()
                                .find(|ev| (ev.angle - chosen_plan.angle).abs() <= 1e-9)
                                .map(|ev| ev.miss);
                            if choice.reason != WireChoiceReason::CorrectedEligible {
                                logger.log(&format!("hidden wire validation: {}", choice.reason.as_str()));
                            }
                            if collect_alternates {
                                logger.log(&format!(
                                    "hidden accuracy shortlist: collected={} validated={} result={}",
                                    alternate_plans.len(),
                                    alternate_plans.len().min(4),
                                    choice.reason.as_str()
                                ));
                            }
                            target_pid = players
                                .iter()
                                .find(|&(&pid, &pt)| {
                                    Some(pid) != own_id
                                        && (pt.x - chosen_plan.target.x).hypot(pt.y - chosen_plan.target.y)
                                            <= PLAYER_RADIUS
                                })
                                .map(|(&pid, _)| pid);
                        }

                        let raw_spd = if chosen_plan.speed > 0.0 {
                            chosen_plan.speed.max(5.0)
                        } else {
                            chosen_plan.speed
                        };
                        let (speed_text, wire_spd) = format_speed_value(raw_spd);
                        let wire_ang = wire_angle_4dp(chosen_plan.angle);
                        let angle_text = format!("{wire_ang:.4}");
                        let mut final_plan = ShotPlan::new(
                            wire_ang,
                            wire_spd,
                            chosen_plan.learned_field,
                            chosen_plan.target,
                        );
                        final_plan.slingshots = chosen_plan.slingshots;
                        final_plan.flight_frames = chosen_plan.flight_frames;
                        final_plan.exact_planets = chosen_plan.exact_planets;
                        final_plan.exact_collision_radii = chosen_plan.exact_collision_radii;

                        let mut target_pid = target_pid;
                        if use_planets && !planets.is_empty() {
                            let other_pids: Vec<u32> = players
                                .keys()
                                .copied()
                                .filter(|&pid| Some(pid) != own_id)
                                .collect();
                            let other_pts: Vec<Point> =
                                other_pids.iter().map(|pid| players[pid]).collect();
                            let (hit_idx, hit_miss, hit_ff) = simulate_live_shot(
                                ctx.origin.x,
                                ctx.origin.y,
                                wire_ang,
                                wire_spd,
                                &planets,
                                &other_pts,
                                None,
                                None,
                            );
                            let hit_pid = if hit_idx >= 0 && hit_miss <= PLAYER_RADIUS {
                                Some(other_pids[hit_idx as usize])
                            } else {
                                None
                            };
                            if !hit_pid.is_some_and(|pid| current_enemy_pids.contains(&pid)) {
                                logger.log("deferring informed shot whose wire trajectory misses or hits a locked enemy");
                                pending_context = None;
                                waiting_for_energy = true;
                                energy_retry_at =
                                    Some(Instant::now() + Duration::from_secs_f64(0.15));
                                continue;
                            }
                            let max_ff_low_e = if ctx.min_slingshots == 0 {
                                95.0
                            } else {
                                120.0 + 30.0 * ctx.min_slingshots as f64
                            };
                            if energy < 14.5 && hit_ff > max_ff_low_e {
                                logger.log(&format!(
                                    "deferring slow informed shot (ff={hit_ff:.1}, energy={energy:.1}) to wait for faster energy"
                                ));
                                pending_context = None;
                                waiting_for_energy = true;
                                energy_retry_at =
                                    Some(Instant::now() + Duration::from_secs_f64(0.25));
                                continue;
                            }
                            target_pid = hit_pid;
                            final_plan.flight_frames = hit_ff;
                            if let Some(pid) = hit_pid {
                                final_plan.target = players[&pid];
                            }
                        }

                        if hidden_pipeline {
                            if let Some(tpid) = target_pid {
                                if in_flight_targets.get(&tpid).is_some_and(|l| {
                                    l.0 == move_generations.get(&tpid).copied().unwrap_or(0)
                                }) {
                                    logger.log(&format!("deferring launch at locked target {tpid}"));
                                    pending_context = None;
                                    waiting_for_energy = true;
                                    energy_retry_at = Some(
                                        Instant::now()
                                            + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                                    );
                                    continue;
                                }
                            }
                            if shot_history.iter().any(|r| {
                                r.angle == wire_ang
                                    && r.speed == wire_spd
                                    && r.origin == ctx.origin
                                    && r.target_pid != target_pid
                            }) {
                                logger.log("deferring duplicate outstanding shot tuple aimed at a different target");
                                pending_context = None;
                                waiting_for_energy = true;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                                );
                                continue;
                            }
                        }

                        let total_aim_ms = planning_started.elapsed().as_secs_f64() * 1000.0;
                        let need_speed =
                            last_sent_speed.is_none_or(|prev| (wire_spd - prev).abs() > 1e-6);
                        let payload_text = if need_speed {
                            format!("v {speed_text}\n{angle_text}\n")
                        } else {
                            format!("{angle_text}\n")
                        };
                        let payload = payload_text.as_bytes();
                        let remaining_interval = last_shot_sent_at
                            .map(|prev| {
                                min_shot_interval - prev.elapsed().as_secs_f64()
                            })
                            .unwrap_or(0.0);
                        let mut needed_wait =
                            remaining_interval.max(limiter.wait_time_for_bytes(payload.len(), CRITICAL_RESERVE));
                        if use_planets {
                            let now_chk = mono_secs(Instant::now());
                            let active_chk = external_shots.active(now_chk);
                            let (rank_chk, oa_chk, pa_chk) = compute_contender_deconfliction(
                                own_id.unwrap(),
                                &players,
                                &awaiting_respawn,
                                &current_enemies,
                                &active_chk,
                                options.min_slingshots,
                            );
                            if target_pid
                                .is_some_and(|tpid| pa_chk.contains(&tpid) && oa_chk != Some(tpid))
                                || oa_chk.is_none()
                            {
                                needed_wait =
                                    needed_wait.max(0.065 + rank_chk as f64 * 0.065);
                            } else if rank_chk > 0 {
                                needed_wait = needed_wait.max(rank_chk as f64 * 0.020);
                            }
                        }
                        if needed_wait > 0.0 {
                            let became_readable =
                                wait_readable_or_timeout(&connection, Duration::from_secs_f64(needed_wait))?;
                            if became_readable && !use_planets {
                                pending_context = None;
                                energy_request_pending = false;
                                waiting_for_energy = true;
                                energy_retry_at = Some(Instant::now());
                                continue;
                            }
                        }
                        let generation = target_pid
                            .and_then(|pid| move_generations.get(&pid).copied())
                            .unwrap_or(0);
                        if has_pending_data(&connection)? {
                            deferred_send = Some(DeferredSend {
                                epoch: round_epoch,
                                origin: ctx.origin,
                                target_pid,
                                generation,
                                use_planets,
                                context: ctx,
                                plan: final_plan,
                                wire_angle: wire_ang,
                                wire_speed: wire_spd,
                                aiming_mode,
                                planning_ms,
                                total_aim_ms,
                                energy,
                                obstacles,
                                choice_reason,
                                selected_wire_miss,
                            });
                            pending_context = None;
                            energy_request_pending = false;
                            waiting_for_energy = false;
                            continue;
                        }
                        if use_planets
                            && own_death_imminent(
                                mono_secs(Instant::now()),
                                &incoming_to_own,
                                &sim_hz_samples,
                            )
                        {
                            waiting_for_energy = true;
                            pending_context = None;
                            energy_request_pending = false;
                            energy_retry_at =
                                Some(Instant::now() + Duration::from_secs_f64(0.10));
                            continue;
                        }
                        if use_planets
                            && enemy_respawn_imminent(
                                mono_secs(Instant::now()),
                                &incoming_to_enemies,
                                &sim_hz_samples,
                                options.min_slingshots,
                                final_plan.flight_frames,
                            )
                        {
                            waiting_for_energy = true;
                            pending_context = None;
                            energy_request_pending = false;
                            energy_retry_at =
                                Some(Instant::now() + Duration::from_secs_f64(0.08));
                            continue;
                        }
                        if use_planets
                            && !live_shot_still_hits_target(
                                ctx.origin,
                                wire_ang,
                                wire_spd,
                                target_pid,
                                own_id,
                                &planets,
                                &players,
                            )
                        {
                            waiting_for_energy = true;
                            pending_context = None;
                            energy_request_pending = false;
                            was_idle_or_unengaged = true;
                            energy_retry_at =
                                Some(Instant::now() + Duration::from_secs_f64(0.04));
                            continue;
                        }

                        active_attempt =
                            Some((ctx.clone(), final_plan.clone(), target_pid, generation));
                        let now_send_inst = Instant::now();
                        let now_send = mono_secs(now_send_inst);
                        let ff = if final_plan.flight_frames > 0.0 {
                            final_plan.flight_frames
                        } else {
                            80.0
                        };
                        let lock_expiry = now_send + (ff / 5.0 + 3.0).clamp(6.0, 25.0);
                        let history_expiry = now_send + (ff / 2.5 + 15.0).clamp(30.0, 120.0);
                        if let Some(tpid) = target_pid {
                            in_flight_targets.insert(tpid, (generation, lock_expiry));
                        }
                        if target_pid.is_none() && use_planets && !planets.is_empty() {
                            let other_pids: Vec<u32> = players
                                .keys()
                                .copied()
                                .filter(|&pid| Some(pid) != own_id)
                                .collect();
                            let other_pts: Vec<Point> =
                                other_pids.iter().map(|pid| players[pid]).collect();
                            if !other_pts.is_empty() {
                                let (hit_idx, hit_miss, hit_ff) = simulate_live_shot(
                                    ctx.origin.x,
                                    ctx.origin.y,
                                    wire_ang,
                                    wire_spd,
                                    &planets,
                                    &other_pts,
                                    None,
                                    None,
                                );
                                if hit_idx >= 0 && hit_miss <= PLAYER_RADIUS + 0.25 {
                                    let actual_vpid = other_pids[hit_idx as usize];
                                    if Some(actual_vpid) != target_pid {
                                        in_flight_targets.insert(
                                            actual_vpid,
                                            (
                                                move_generations
                                                    .get(&actual_vpid)
                                                    .copied()
                                                    .unwrap_or(0),
                                                now_send + (hit_ff / 5.0 + 2.5).clamp(4.0, 25.0),
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                        let target_point = target_pid
                            .and_then(|pid| players.get(&pid).copied())
                            .unwrap_or(final_plan.target);
                        shot_history.push_back(ShotRecord {
                            angle: wire_ang,
                            speed: wire_spd,
                            origin: ctx.origin,
                            context: ctx.clone(),
                            plan: final_plan.clone(),
                            target_pid,
                            target_generation: generation,
                            target_point,
                            safety_expires_at: history_expiry,
                            target_moved: false,
                            server_shot_id: None,
                            server_round_id: None,
                        });
                        launch_times.insert(launch_key(wire_ang, wire_spd, ctx.origin), now_send_inst);
                        feedback.record_shot(ctx.origin, wire_ang, wire_spd);
                        limiter.send(payload, CRITICAL_RESERVE, false)?;
                        print_launch_telemetry(
                            replay_capture,
                            session_start,
                            ctx.origin,
                            final_plan.target,
                            wire_spd,
                            wire_ang,
                            &mut gravity,
                            &obstacles,
                            traces_seen,
                            choice_reason.as_deref(),
                            selected_wire_miss,
                        );
                        last_sent_speed = Some(wire_spd);
                        last_shot_sent_at = Some(Instant::now());
                        launch_number += 1;
                        started = true;
                        awaiting_launch_ack = true;
                        if hidden_pipeline {
                            pending_launch_acks.push_back((wire_ang, wire_spd));
                        }
                        shot_started_at = Some(Instant::now());
                        active_shot = Some((final_plan.angle, final_plan.speed));
                        pending_context = None;
                        waiting_for_energy = false;
                        was_idle_or_unengaged = false;
                        println!(
                            "aiming with {} at speed={:.1}, angle={:.2}° (energy={:.1}, target={:.1},{:.1}, slingshots={}, planning_ms={:.2}, total_aim_ms={:.2})",
                            aiming_mode,
                            final_plan.speed,
                            final_plan.angle,
                            energy,
                            final_plan.target.x,
                            final_plan.target.y,
                            final_plan.slingshots,
                            planning_ms,
                            total_aim_ms
                        );
                        let _ = io::stdout().flush();
                    }
                }
            }
            ServerMessage::Planets(new_planets) => {
                let count = new_planets.len();
                if protocol_version >= 10 && informed && planets != new_planets {
                    round_boundary_pending = true;
                }
                if informed && planets != new_planets && protocol_version < 10 {
                    let before_snap = if options.audit_resets {
                        Some(capture_audit_snapshot(
                            &gravity,
                            &feedback,
                            &reported_regions,
                            &spawn_points,
                            &position_changes,
                            shot_number,
                            &active_shot,
                            &active_attempt,
                            &pending_context,
                            started,
                            energy_request_pending,
                            waiting_for_energy,
                            energy_retry_at,
                        ))
                    } else {
                        None
                    };
                    own_ring_slots = vec![None; 16];
                    own_ring_cursor = 0;
                    _last_known_energy = 20.0;
                    gravity.clear();
                    last_sent_speed = None;
                    feedback.clear();
                    feedback.clear_recent_shots();
                    reported_regions.clear();
                    spawn_points.clear();
                    move_generations.clear();
                    if let Some(ref viz) = visualizer {
                        viz.clear();
                    }
                    started = false;
                    awaiting_launch_ack = false;
                    in_flight_targets.clear();
                    shot_history.clear();
                    awaiting_respawn.clear();
                    pending_launch_acks.clear();
                    launch_times.clear();
                    external_shots.clear();
                    external_arcs.clear();
                    probed_origins.clear();
                    pending_drop_probe = None;
                    active_shot = None;
                    active_attempt = None;
                    last_aimed_target = None;
                    shot_number = 0;
                    launch_number = 0;
                    live_own_shots = 0;
                    round_epoch += 1;
                    intermission_suspected = false;
                    deferred_send = None;
                    sim_launches.clear();
                    sim_launch_order.clear();
                    last_shotfin_at = Instant::now();
                    let now_rst = mono_secs(last_shotfin_at);
                    player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                    player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                    pending_context = None;
                    energy_request_pending = false;
                    waiting_for_energy = false;
                    energy_retry_at = None;
                    was_idle_or_unengaged = true;
                    incoming_to_own.clear();
                    incoming_to_enemies.clear();
                    position_changes.clear();
                    traces_seen = 0;
                    launches_seen = 0;
                    if let Some(before) = before_snap {
                        let after = capture_audit_snapshot(
                            &gravity,
                            &feedback,
                            &reported_regions,
                            &spawn_points,
                            &position_changes,
                            shot_number,
                            &active_shot,
                            &active_attempt,
                            &pending_context,
                            started,
                            energy_request_pending,
                            waiting_for_energy,
                            energy_retry_at,
                        );
                        if !after.is_clean() {
                            return Err(io::Error::other(format!(
                                "round state leakage: {}",
                                after.to_json().to_compact_sorted()
                            )));
                        }
                        reset_audit_count += 1;
                        let audit = JsonValue::Object(vec![
                            ("event".to_string(), JsonValue::Str("round_reset_audit".to_string())),
                            ("reset".to_string(), JsonValue::Int(reset_audit_count as i64)),
                            ("before".to_string(), before.to_json()),
                            ("after".to_string(), after.to_json()),
                            ("clean".to_string(), JsonValue::Bool(true)),
                        ]);
                        println!("{}", audit.to_compact_sorted());
                        let _ = io::stdout().flush();
                    }
                    println!("planet layout changed; reset learned data for the new round");
                    let _ = io::stdout().flush();
                    logger.log(&format!(
                        "planet layout changed: {count} records, replacing {}",
                        planets.len()
                    ));
                }
                planets = new_planets;
                informed = true;
                if options.hidden_planner {
                    gravity.seed_known_planets(&planets);
                }
            }
            ServerMessage::RoundId(rid) => {
                server_round_id = rid;
                round_epoch += 1;
                round_boundary_pending = false;
                gravity.clear();
                if options.hidden_planner && !planets.is_empty() {
                    gravity.seed_known_planets(&planets);
                }
                last_sent_speed = None;
                feedback.clear();
                feedback.clear_recent_shots();
                in_flight_targets.clear();
                shot_history.clear();
                awaiting_respawn.clear();
                pending_launch_acks.clear();
                launch_times.clear();
                external_shots.clear();
                external_arcs.clear();
                move_generations.clear();
                reported_regions.clear();
                spawn_points.clear();
                spawn_points.extend(players.values().copied());
                probed_origins.clear();
                pending_drop_probe = None;
                active_shot = None;
                active_attempt = None;
                last_aimed_target = None;
                started = false;
                awaiting_launch_ack = false;
                live_own_shots = 0;
                shot_number = 0;
                launch_number = 0;
                sim_launches.clear();
                sim_launch_order.clear();
                last_shotfin_at = Instant::now();
                let now_rst = mono_secs(last_shotfin_at);
                player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                pending_context = None;
                energy_request_pending = false;
                waiting_for_energy = false;
                energy_retry_at = None;
                was_idle_or_unengaged = true;
                incoming_to_own.clear();
                incoming_to_enemies.clear();
                position_changes.clear();
                position_reset_done = true;
                own_ring_slots = vec![None; 16];
                own_ring_cursor = 0;
                _last_known_energy = 20.0;
                intermission_suspected = false;
                deferred_send = None;
                if let Some(ref viz) = visualizer {
                    viz.clear();
                }
                println!("server announced round {server_round_id}; reset learned data");
                let _ = io::stdout().flush();
            }
            ServerMessage::BotConfig(cfg) => {
                if !cfg.supports_exact_planning() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "unsupported server geometry for exact aiming: {:.3}x{:.3}, player_radius={}, margin={}, segment_steps={}, max_segments={}, shot_slots={}",
                            cfg.battlefield_width,
                            cfg.battlefield_height,
                            cfg.player_radius,
                            cfg.margin,
                            cfg.segment_steps,
                            cfg.max_segments,
                            cfg.shot_slots
                        ),
                    ));
                }
                _server_config = Some(cfg);
            }
            ServerMessage::Ignored => continue,
        }

        let live_informed_mode = informed && options.mode != "search" && !options.hidden_planner;
        if deferred_send.is_some()
            || round_boundary_pending
            || (live_informed_mode && has_pending_data(&connection)?)
        {
            continue;
        }
        let now_m_inst = Instant::now();
        let now_m = mono_secs(now_m_inst);
        for slot in &mut own_ring_slots {
            if let Some((_, _, exp)) = *slot {
                if exp <= now_m {
                    *slot = None;
                }
            }
        }
        let ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16].is_some();
        let history_guard = shot_history.len() >= 2;
        let live_informed_guard =
            live_informed_mode && (!shot_history.is_empty() || live_own_shots > 0 || awaiting_launch_ack);
        if own_id.is_none_or(|oid| !players.contains_key(&oid))
            || live_own_shots >= 14
            || ring_guard
            || live_informed_guard
            || if hidden_pipeline { history_guard } else { started }
        {
            continue;
        }

        if !intermission_suspected && sim_hz_samples.len() >= 2 && !shot_history.is_empty() {
            let mut ordered: Vec<f64> = sim_hz_samples.iter().copied().collect();
            ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let measured_sim_hz = ordered[ordered.len() / 2].max(10.0);
            for rec in &shot_history {
                let Some(launched_at) = launch_times.get(&launch_key(rec.angle, rec.speed, rec.origin))
                else {
                    continue;
                };
                let ff = if rec.plan.flight_frames > 0.0 {
                    rec.plan.flight_frames
                } else {
                    80.0
                };
                let exp_s = ff.max(15.0) / measured_sim_hz;
                let since_launch = now_m_inst.saturating_duration_since(*launched_at).as_secs_f64();
                let since_fin = now_m_inst.saturating_duration_since(last_shotfin_at).as_secs_f64();
                if since_launch > (exp_s * 1.5 + 0.45).max(1.0)
                    && since_fin > (exp_s * 1.35 + 0.35).max(1.0)
                {
                    intermission_suspected = true;
                    energy_request_pending = false;
                    waiting_for_energy = false;
                    logger.log(&format!(
                        "intermission detected (sim_hz={measured_sim_hz:.1}, no shotfin for {since_fin:.1}s); pausing fire"
                    ));
                    break;
                }
            }
        }
        if intermission_suspected {
            continue;
        }

        in_flight_targets.retain(|pid, lock| lock.1 > now_m && players.contains_key(pid));
        let before_hist_len = shot_history.len();
        shot_history.retain(|r| r.safety_expires_at > now_m);
        if shot_history.len() < before_hist_len {
            let dropped = before_hist_len - shot_history.len();
            live_own_shots = live_own_shots.saturating_sub(dropped);
        }
        awaiting_respawn.retain(|_, exp| *exp > now_m);
        let flight_locks = external_shots.locks(now_m);
        let doomed_by_external: HashSet<u32> = flight_locks.iter().map(|l| l.player_id).collect();
        let live_informed = informed && options.mode != "search";
        let mut unengaged_pairs: Vec<(u32, Point)> = players
            .iter()
            .filter(|&(&pid, _)| {
                Some(pid) != own_id
                    && !in_flight_targets
                        .get(&pid)
                        .is_some_and(|l| l.0 == move_generations.get(&pid).copied().unwrap_or(0))
                    && !awaiting_respawn.contains_key(&pid)
                    && !(live_informed && doomed_by_external.contains(&pid))
            })
            .map(|(&pid, &pt)| (pid, pt))
            .collect();
        unengaged_pairs.sort_by_key(|(pid, _)| *pid);
        let unengaged: Vec<Point> = unengaged_pairs.iter().map(|&(_, pt)| pt).collect();

        if unengaged.is_empty() {
            was_idle_or_unengaged = true;
            pending_context = None;
            energy_request_pending = false;
            waiting_for_energy = false;
            let mut min_expiry: Option<f64> = None;
            for (&pid, &(_, exp)) in &in_flight_targets {
                if players.contains_key(&pid) && Some(pid) != own_id {
                    min_expiry = Some(min_expiry.map_or(exp, |m| m.min(exp)));
                }
            }
            for lock in &flight_locks {
                if live_informed && players.contains_key(&lock.player_id) {
                    min_expiry = Some(min_expiry.map_or(lock.expires, |m| m.min(lock.expires)));
                }
            }
            if let Some(exp) = min_expiry {
                let now_wait = mono_secs(Instant::now());
                let timeout = Duration::from_secs_f64((exp - now_wait).max(0.0));
                if !wait_readable_or_timeout(&connection, timeout)? {
                    let now_after = mono_secs(Instant::now());
                    in_flight_targets
                        .retain(|pid, lock| lock.1 > now_after && players.contains_key(pid));
                    if !live_informed_mode
                        && own_id.is_some_and(|oid| players.contains_key(&oid))
                        && players.keys().any(|&pid| Some(pid) != own_id)
                    {
                        limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                        energy_request_pending = true;
                        energy_retry_at = Some(
                            Instant::now()
                                + Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 }),
                        );
                    }
                }
            }
            continue;
        }

        if !joined {
            println!(
                "joined live game with at least {} reported opponents; learning from active and future shot traces as they finish",
                unengaged.len()
            );
            let _ = io::stdout().flush();
            joined = true;
        }
        let own_pt = players[&own_id.unwrap()];
        pending_context = Some(AimContext::new(
            own_pt,
            unengaged,
            shot_number,
            options.min_slingshots,
        ));
        if live_informed_mode && was_idle_or_unengaged {
            was_idle_or_unengaged = false;
            let active_chk = external_shots.active(now_m);
            let (rank, _, _) = compute_contender_deconfliction(
                own_id.unwrap(),
                &players,
                &awaiting_respawn,
                &unengaged_pairs,
                &active_chk,
                options.min_slingshots,
            );
            if rank > 0 {
                let slot_s = if options.min_slingshots > 0 { 0.055 } else { 0.045 };
                waiting_for_energy = true;
                energy_retry_at =
                    Some(Instant::now() + Duration::from_secs_f64(rank as f64 * slot_s));
                continue;
            }
        }
        let ready_to_poll = !energy_request_pending
            && (!waiting_for_energy
                || energy_retry_at.is_none_or(|t| Instant::now() >= t));
        if ready_to_poll {
            let delay = Duration::from_secs_f64(if loopback { 0.2 } else { 0.75 });
            if limiter.effective_rate() > 0.0
                && limiter.remaining_byte_budget() < 2.0 + POLL_RESERVE
            {
                energy_retry_at = Some(Instant::now() + delay);
                waiting_for_energy = true;
                continue;
            }
            limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
            energy_request_pending = true;
            waiting_for_energy = false;
            energy_retry_at = Some(Instant::now() + delay);
        }
    } })();

    anim_stop.store(true, Ordering::Relaxed);
    if let Some(h) = anim_handle {
        drop(limiter);
        let _ = h.join();
    }
    if let Some(viz) = visualizer {
        viz.stop();
    }
    result
}

pub fn parse_cli_args(args: &[String], audit_default: bool) -> Result<Options, i32> {
    let program = args
        .first()
        .map(String::as_str)
        .unwrap_or("newtonwars_bot");
    let mut host: Option<String> = None;
    let mut port: u16 = 3490;
    let mut mode = "auto".to_string();
    let mut name = "NewtonBot".to_string();
    let mut min_slingshots: usize = 0;
    let mut min_shot_interval: Option<f64> = None;
    let mut remote_byte_rate: Option<f64> = None;
    let mut dummy = false;
    let mut hidden_planner = false;
    let mut animate_name = false;
    let mut name_animation: Option<String> = None;
    let mut name_animation_frames: Option<Vec<String>> = None;
    let mut name_animation_interval: Option<f64> = None;
    let mut debug = false;
    let mut visualize = false;
    let mut visualize_port: u16 = 8080;
    let mut export_viz: Option<PathBuf> = None;
    let mut threads: Option<usize> = None;
    let mut audit_resets = audit_default;
    let mut protocol_version = PROTOCOL_VERSION;

    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: {program} HOST [--port PORT] [--mode auto|informed|search] [--name NAME]\n\
                     [--min-slingshots X] [--min-shot-interval S] [--remote-byte-rate B]\n\
                     [--dummy] [--hidden-planner] [--animate-name] [--name-animation PRESET]\n\
                     [--name-animation-frames F1|F2] [--name-animation-interval S]\n\
                     [--debug] [--visualize] [--visualize-port PORT] [--export-viz PATH]\n\
                     [--threads N] [--audit-resets] [--protocol-version N]"
                );
                return Err(0);
            }
            "--port" => {
                i += 1;
                port = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| {
                        eprintln!("error: --port requires a valid integer");
                        3490
                    });
            }
            "--mode" => {
                i += 1;
                let val = args.get(i).map(String::as_str).unwrap_or("");
                if !matches!(val, "auto" | "informed" | "search") {
                    eprintln!("error: --mode must be one of: auto, informed, search");
                    return Err(2);
                }
                mode = val.to_string();
            }
            "--name" => {
                i += 1;
                name = args.get(i).cloned().unwrap_or_else(|| {
                    eprintln!("error: --name requires a value");
                    String::new()
                });
                if name.is_empty() {
                    return Err(2);
                }
            }
            "--min-slingshots" | "--slingshots" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<isize>() else {
                    eprintln!("error: --min-slingshots requires an integer");
                    return Err(2);
                };
                if v < 0 {
                    eprintln!("error: --min-slingshots must be non-negative");
                    return Err(2);
                }
                min_slingshots = v as usize;
            }
            "--min-shot-interval" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --min-shot-interval requires a number");
                    return Err(2);
                };
                if !v.is_finite() || v < 0.0 {
                    eprintln!("error: --min-shot-interval must be non-negative");
                    return Err(2);
                }
                min_shot_interval = Some(v);
            }
            "--remote-byte-rate" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --remote-byte-rate requires a number");
                    return Err(2);
                };
                if !v.is_finite() || v < 0.0 {
                    eprintln!("error: --remote-byte-rate must be non-negative");
                    return Err(2);
                }
                remote_byte_rate = Some(v);
            }
            "--dummy" => dummy = true,
            "--hidden-planner" => hidden_planner = true,
            "--animate-name" => animate_name = true,
            "--name-animation" => {
                i += 1;
                let val = args.get(i).map(String::as_str).unwrap_or("");
                if !NAME_ANIMATION_PRESETS.contains(&val) {
                    eprintln!(
                        "error: --name-animation must be one of: {}",
                        NAME_ANIMATION_PRESETS.join(", ")
                    );
                    return Err(2);
                }
                name_animation = Some(val.to_string());
            }
            "--name-animation-frames" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --name-animation-frames requires a value");
                    return Err(2);
                };
                name_animation_frames = Some(val.split('|').map(ToString::to_string).collect());
            }
            "--name-animation-interval" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --name-animation-interval requires a number");
                    return Err(2);
                };
                if !v.is_finite() || v <= 0.0 {
                    eprintln!("error: --name-animation-interval must be positive");
                    return Err(2);
                }
                name_animation_interval = Some(v);
            }
            "--debug" => debug = true,
            "--visualize" => visualize = true,
            "--visualize-port" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<u16>() else {
                    eprintln!("error: --visualize-port requires a valid port");
                    return Err(2);
                };
                visualize_port = v;
            }
            "--export-viz" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --export-viz requires a path");
                    return Err(2);
                };
                export_viz = Some(PathBuf::from(val));
            }
            "--threads" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<usize>() else {
                    eprintln!("error: --threads requires a positive integer");
                    return Err(2);
                };
                if v == 0 {
                    eprintln!("error: --threads must be positive");
                    return Err(2);
                }
                threads = Some(v);
            }
            "--audit-resets" => audit_resets = true,
            "--protocol-version" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<u32>() else {
                    eprintln!("error: --protocol-version requires an integer");
                    return Err(2);
                };
                protocol_version = v;
            }
            other if other.starts_with('-') => {
                eprintln!("error: unrecognized argument: {other}");
                return Err(2);
            }
            positional => {
                if host.is_some() {
                    eprintln!("error: unexpected positional argument: {positional}");
                    return Err(2);
                }
                host = Some(positional.to_string());
            }
        }
        i += 1;
    }

    let Some(host) = host else {
        eprintln!("error: the following arguments are required: host");
        return Err(2);
    };
    if name_animation.is_some() && name_animation_frames.is_some() {
        eprintln!("error: --name-animation and --name-animation-frames are mutually exclusive");
        return Err(2);
    }
    if animate_name && name_animation_frames.is_some() {
        eprintln!("error: --animate-name and --name-animation-frames are mutually exclusive");
        return Err(2);
    }
    let preset = name_animation.or_else(|| {
        if animate_name {
            Some("spinner".to_string())
        } else {
            None
        }
    });
    if name_animation_interval.is_some() && preset.is_none() && name_animation_frames.is_none() {
        eprintln!("error: --name-animation-interval requires an animation option");
        return Err(2);
    }

    let mut opts = Options::new(host, port, mode, name);
    opts.debug = debug;
    opts.name_animation = preset;
    opts.name_animation_frames = name_animation_frames;
    opts.name_animation_interval = name_animation_interval;
    opts.visualize = visualize;
    opts.visualize_port = visualize_port;
    opts.export_viz = export_viz;
    opts.min_slingshots = min_slingshots;
    opts.min_shot_interval = min_shot_interval;
    opts.remote_byte_rate = remote_byte_rate;
    opts.dummy = dummy;
    opts.hidden_planner = hidden_planner;
    opts.protocol_version = protocol_version;
    opts.threads = threads;
    opts.audit_resets = audit_resets;
    Ok(opts)
}

pub fn cli_main(audit_default: bool) -> i32 {
    let args: Vec<String> = env::args().collect();
    let opts = match parse_cli_args(&args, audit_default) {
        Ok(o) => o,
        Err(code) => return code,
    };
    match run(opts) {
        Ok(()) => 0,
        Err(err) => {
            println!("server connection ended; discarding session data: {err}");
            1
        }
    }
}
