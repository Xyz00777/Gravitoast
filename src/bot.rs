//! Core TCP protocol client, rate limiter, name animator, shot scheduler,
//! round-isolation auditor, and real-time event loop.

use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::fd::AsRawFd;

#[cfg(unix)]
#[repr(C)]
struct PollFd {
    fd: std::os::raw::c_int,
    events: std::os::raw::c_short,
    revents: std::os::raw::c_short,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

#[cfg(unix)]
const POLLIN: std::os::raw::c_short = 0x001;
#[cfg(unix)]
const POLLERR: std::os::raw::c_short = 0x008;
#[cfg(unix)]
const POLLHUP: std::os::raw::c_short = 0x010;
#[cfg(unix)]
const POLLNVAL: std::os::raw::c_short = 0x020;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn ppoll(
        fds: *mut PollFd,
        nfds: usize,
        timeout: *const Timespec,
        sigmask: *const std::ffi::c_void,
    ) -> std::os::raw::c_int;
}

#[cfg(unix)]
unsafe extern "C" {
    #[cfg(target_os = "linux")]
    fn poll(fds: *mut PollFd, nfds: usize, timeout: std::os::raw::c_int) -> std::os::raw::c_int;

    #[cfg(not(target_os = "linux"))]
    fn poll(
        fds: *mut PollFd,
        nfds: std::os::raw::c_uint,
        timeout: std::os::raw::c_int,
    ) -> std::os::raw::c_int;
}

use crate::aim_feedback::{evaluate_miss, AimFeedback, ShotKey};
use crate::flight_tracking::{Flight, FlightTracker, ShotSignal, TargetLock};
use crate::gravity::{
    gravity_snapshot_enabled, GravityCacheTelemetry, GravityEvalContext, GravityField,
    GravitySnapshot, SnapshotGravityEval, WorkerGravityCache,
};
use crate::handout::{
    drop_acceleration, empirical_plan, handout_active, reverse_trace_candidates, ExternalArc,
    HandoutMode, ReverseInput,
};
use crate::hidden_wire::{
    constrained_hidden_shot_safe, engaged_wire_plan_plausible, retry_hidden_route,
    validate_hidden_wire_plan, WireChoiceReason, WirePlanChoice, WireValidationContext,
};
use crate::json::JsonValue;
use crate::planet_eval::{compare_field_acceleration_with_regions, compare_planets};
use crate::protocol::{
    angle_delta_deg, format_speed_value, read_exact_bytes, read_server_message, wire_angle_4dp,
    Planet, Point, ServerConfig, ServerMessage, BATTLEFIELD_H, BATTLEFIELD_W, ENERGY_RESERVE,
    PLAYER_RADIUS, PROTOCOL_VERSION,
};
use crate::runtime_config::{RuntimeConfig, StartupHandoutMode};
use crate::strategy::{
    choose_hidden_fast_followup_eval, choose_hidden_multishot,
    choose_hidden_multishot_eval, choose_hidden_quick_opener, choose_informed_multishot,
    exploration_shot, gravity_acc_at, hidden_flight_penalty, hidden_speed_allowed,
    hidden_speed_order, should_keep_fast_opener, simulate_live_shot, simulate_live_shot_with_acc,
    speed_cost_weight,
    AimContext, ShotPlan, HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT, HIDDEN_CHEAP_VERIFIED_MIN_SPEED,
};
use crate::thread_pool::set_global_thread_count;
use crate::visible_refinement::affordable_speed_tiers;
use crate::visualizer::{classify_visual_planet_contact, BotVisualizer, VisualPlanetGeometry};

mod cached_volley;
pub mod energy;
pub mod fire_debug;
mod incoming;
mod name_animation_stop;
mod perf_metrics;
mod sim_launches;
mod spawn_zone_experiment;
mod telemetry;

pub use spawn_zone_experiment::SelfKillMode;

use name_animation_stop::NameAnimationStop;
use sim_launches::{SimLaunchKey, SimLaunches};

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
const MAX_ACTIVE_SHOTS: usize = 14;

#[derive(Debug, Clone)]
pub struct Options {
    pub host: String,
    pub port: u16,
    pub mode: String,
    pub name: String,
    pub debug_level: fire_debug::DebugLevel,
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
    pub compare_real_planets: bool,
    pub spawn_zones: bool,
    pub spawn_zone_self_kill: bool,
    pub spawn_zone_self_kill_mode: SelfKillMode,
    pub protocol_version: u32,
    pub threads: Option<usize>,
    pub audit_resets: bool,
    pub debug_log_path: Option<PathBuf>,
    pub runtime_config: Option<RuntimeConfig>,
}

impl Options {
    pub fn new(
        host: impl Into<String>,
        port: u16,
        mode: impl Into<String>,
        name: impl Into<String>,
    ) -> Self {
        Self {
            host: host.into(),
            port,
            mode: mode.into(),
            name: name.into(),
            debug_level: fire_debug::DebugLevel::Off,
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
            compare_real_planets: false,
            spawn_zones: false,
            spawn_zone_self_kill: false,
            spawn_zone_self_kill_mode: SelfKillMode::Off,
            protocol_version: PROTOCOL_VERSION,
            threads: None,
            audit_resets: false,
            debug_log_path: None,
            runtime_config: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ShotRecord {
    pub seq: u64,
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

#[derive(Debug, Clone, Copy)]
struct OwnRingSlot {
    angle: f64,
    speed: f64,
    expiry: f64,
    shot_id: Option<u64>,
    round_id: Option<u32>,
}

pub fn matching_shot_index(
    history: &[ShotRecord],
    angle: f64,
    speed: f64,
    origin: Point,
) -> Option<usize> {
    if ack_history_single_pass_enabled() {
        return matching_shot_index_single_pass(history, angle, speed, origin);
    }

    matching_shot_index_legacy(history, angle, speed, origin)
}

fn ack_history_single_pass_enabled() -> bool {
    ack_history_single_pass_enabled_from(std::env::var("NW_PERF_ACK_HISTORY").ok().as_deref())
}

fn ack_history_single_pass_enabled_from(value: Option<&str>) -> bool {
    value != Some("0")
}

fn matching_shot_index_legacy(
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

fn matching_shot_index_single_pass(
    history: &[ShotRecord],
    angle: f64,
    speed: f64,
    origin: Point,
) -> Option<usize> {
    let mut first_match: Option<usize> = None;
    let mut duplicates_agree = true;

    for (idx, record) in history.iter().enumerate() {
        if angle != record.angle || speed != record.speed || origin != record.origin {
            continue;
        }

        match first_match {
            None => first_match = Some(idx),
            Some(first_idx) => {
                let first = &history[first_idx];
                duplicates_agree &= record.origin == first.origin
                    && record.target_pid == first.target_pid
                    && record.target_point == first.target_point;
            }
        }
    }

    first_match.filter(|_| duplicates_agree)
}

fn shot_history_blocks_firing(history_len: usize, live_shots: usize, cap: usize) -> bool {
    history_len >= cap || live_shots >= cap
}

fn take_finished_shot_record(
    history: &mut VecDeque<ShotRecord>,
    shot_id: Option<u64>,
    round_id: Option<u32>,
    angle: f64,
    speed: f64,
) -> Option<ShotRecord> {
    let index = shot_id
        .and_then(|id| {
            history.iter().position(|record| {
                record.server_shot_id == Some(id) && record.server_round_id == round_id
            })
        })
        .or_else(|| {
            history.iter().position(|record| {
                (record.angle - angle).abs() <= 1e-2 && (record.speed - speed).abs() <= 1e-4
            })
        })?;
    history.remove(index)
}

fn invalidate_player_target(
    player_id: u32,
    move_generations: &mut HashMap<u32, usize>,
    in_flight_targets: &mut HashMap<u32, (usize, f64)>,
) {
    *move_generations.entry(player_id).or_default() += 1;
    in_flight_targets.remove(&player_id);
}

#[derive(Debug, Clone)]
struct DeferredSend {
    epoch: usize,
    gravity_version: usize,
    local_seq: u64,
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
    energy_estimated: bool,
    obstacles: Vec<(f64, f64, f64)>,
    choice_reason: Option<String>,
    selected_wire_miss: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct HiddenSearchStamp {
    epoch: usize,
    gravity_version: usize,
    origin: Point,
}

#[derive(Clone)]
struct HiddenSearchResult {
    stamp: HiddenSearchStamp,
    target: Point,
    target_id: u32,
    target_generation: usize,
    speed_tier: f64,
    plans: Vec<ShotPlan>,
    alternate_plans: Vec<ShotPlan>,
}

type HiddenTargetKey = (u32, Point, usize);
type HiddenSearchJob = (HiddenTargetKey, JoinHandle<HiddenSearchResult>);

fn hidden_search_cooldown_applies(
    recent: &HashMap<HiddenTargetKey, (Instant, f64)>,
    target: HiddenTargetKey,
    now: Instant,
    speed_tier: f64,
) -> bool {
    recent
        .get(&target)
        .is_some_and(|&(until, tier)| until > now && tier >= speed_tier)
}

fn report_hidden_search_join<T>(logger: &DebugLogger, joined: thread::Result<T>) -> Option<T> {
    match joined {
        Ok(result) => Some(result),
        Err(_) => {
            logger.log("hidden search completed: outcome=worker_panicked");
            None
        }
    }
}

enum HiddenSearchGravity {
    Snapshot(Arc<GravitySnapshot>),
    Cloned(Box<GravityField>),
}

struct HiddenSearchJobRequest {
    stamp: HiddenSearchStamp,
    target: Point,
    target_id: u32,
    target_generation: usize,
    speed_tier: f64,
    context: AimContext,
    gravity: HiddenSearchGravity,
    energy: f64,
    max_shots: usize,
    obstacles: Vec<(f64, f64, f64)>,
    engaged_target: Option<Point>,
    exhausted: HashSet<(Point, u64)>,
    crashed_angles: Vec<(f64, f64)>,
    recent_trajectories: Vec<(f64, f64, f64, f64)>,
    collect_alternates: bool,
}

fn collect_hidden_search_plans<G: GravityEvalContext>(
    request: &HiddenSearchJobRequest,
    gravity: &mut G,
    alternate_plans: &mut Vec<ShotPlan>,
) -> Vec<ShotPlan> {
    let mut plans = choose_hidden_multishot_eval(
        &request.context,
        gravity,
        request.energy,
        request.max_shots,
        &request.obstacles,
        request.engaged_target,
        &request.exhausted,
        &request.crashed_angles,
        &request.recent_trajectories,
        request.collect_alternates.then_some(alternate_plans),
    );
    if request.energy < 60.0 {
        if let Some(primary) = plans.first().cloned() {
            if primary.speed >= 15.0 {
                let max_followup_speed = (primary.speed - 2.0).min(12.0);
                if let Some(followup) = choose_hidden_fast_followup_eval(
                    &request.context,
                    gravity,
                    request.energy,
                    max_followup_speed,
                    &request.obstacles,
                    request.engaged_target,
                    &request.exhausted,
                    &request.crashed_angles,
                    &request.recent_trajectories,
                ) {
                    if followup.speed < primary.speed
                        && followup.speed <= max_followup_speed
                        && followup.flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
                    {
                        plans.push(followup);
                    }
                }
            }
        }
    }
    plans
}

fn execute_hidden_search_job(
    mut request: HiddenSearchJobRequest,
) -> (HiddenSearchResult, Option<GravityCacheTelemetry>) {
    let mut alternate_plans = Vec::new();
    let gravity = std::mem::replace(
        &mut request.gravity,
        HiddenSearchGravity::Cloned(Box::new(GravityField::new())),
    );
    let (plans, telemetry) = match gravity {
        HiddenSearchGravity::Snapshot(snapshot) => {
            let mut worker_cache = WorkerGravityCache::new();
            let mut eval = SnapshotGravityEval::new(&snapshot, &mut worker_cache);
            let plans = collect_hidden_search_plans(&request, &mut eval, &mut alternate_plans);
            (plans, Some(worker_cache.telemetry()))
        }
        HiddenSearchGravity::Cloned(mut search_gravity) => {
            let plans = collect_hidden_search_plans(
                &request,
                search_gravity.as_mut(),
                &mut alternate_plans,
            );
            (plans, None)
        }
    };
    (
        HiddenSearchResult {
            stamp: request.stamp,
            target: request.target,
            target_id: request.target_id,
            target_generation: request.target_generation,
            speed_tier: request.speed_tier,
            plans,
            alternate_plans,
        },
        telemetry,
    )
}

fn hidden_search_result_is_current(
    result: &HiddenSearchResult,
    stamp: HiddenSearchStamp,
    enemies: &[(u32, Point, usize)],
) -> bool {
    result.stamp == stamp
        && enemies.contains(&(result.target_id, result.target, result.target_generation))
}

fn hidden_search_result_can_revalidate(
    result: &HiddenSearchResult,
    stamp: HiddenSearchStamp,
    enemies: &[(u32, Point, usize)],
) -> bool {
    hidden_search_result_is_current(result, stamp, enemies)
        || (result.stamp.epoch == stamp.epoch
            && result.stamp.origin == stamp.origin
            && enemies.contains(&(result.target_id, result.target, result.target_generation))
            && result
                .plans
                .iter()
                .chain(&result.alternate_plans)
                .all(|plan| plan.learned_field && plan.exact_planets.is_none()))
}

#[derive(Debug, Default)]
struct WireUnverifiedCache {
    stamp: Option<HiddenSearchStamp>,
    suppressed: HashMap<(u32, Point, usize), f64>,
}

impl WireUnverifiedCache {
    fn sync(&mut self, stamp: HiddenSearchStamp) {
        if self.stamp != Some(stamp) {
            self.stamp = Some(stamp);
            self.suppressed.clear();
        }
    }

    fn record(
        &mut self,
        stamp: HiddenSearchStamp,
        target: (u32, Point, usize),
        max_speed_tier: f64,
    ) {
        self.sync(stamp);
        self.suppressed
            .entry(target)
            .and_modify(|prev| *prev = prev.max(max_speed_tier))
            .or_insert(max_speed_tier);
    }

    fn is_suppressed(&self, target: (u32, Point, usize), max_speed_tier: f64) -> bool {
        self.suppressed
            .get(&target)
            .is_some_and(|&recorded_tier| max_speed_tier <= recorded_tier + 1e-6)
    }
}

fn max_affordable_speed_tier(energy: f64, ctx: &AimContext) -> f64 {
    let tiers = if ctx.min_slingshots > 0 {
        affordable_speed_tiers(energy, ctx.min_slingshots)
    } else {
        hidden_speed_order(ctx, energy, false)
    };
    tiers.into_iter().fold(0.0_f64, f64::max)
}

fn matching_target_key(
    target: Point,
    targets: &[(u32, Point, usize)],
) -> Option<(u32, Point, usize)> {
    targets
        .iter()
        .copied()
        .find(|&(_, pt, _)| (pt.x - target.x).hypot(pt.y - target.y) <= PLAYER_RADIUS)
}

fn filter_aim_context_enemies(
    ctx: &AimContext,
    targets: &[(u32, Point, usize)],
    cache: &WireUnverifiedCache,
    max_speed_tier: f64,
) -> AimContext {
    let mut filtered = ctx.clone();
    filtered.enemies.clear();
    filtered.enemy_weights.clear();
    filtered.enemy_incoming.clear();
    for (idx, &target_key) in targets.iter().enumerate() {
        if cache.is_suppressed(target_key, max_speed_tier) {
            continue;
        }
        if let Some(&pt) = ctx.enemies.get(idx) {
            filtered.enemies.push(pt);
            if let Some(&w) = ctx.enemy_weights.get(idx) {
                filtered.enemy_weights.push(w);
            }
            if let Some(&race_hint) = ctx.enemy_incoming.get(idx) {
                filtered.enemy_incoming.push(race_hint);
            }
        }
    }
    filtered
}

const WIRE_UNVERIFIED_PROBE_COOLDOWN: Duration = Duration::from_secs(3);
const WIRE_UNVERIFIED_PROBE_MIN_ENERGY: f64 = 20.0;

fn should_probe_after_wire_unverified_stall(
    all_targets_unverified: bool,
    live_own_shots: usize,
    shot_history_len: usize,
    energy: f64,
    last_probe_at: Option<Instant>,
    now: Instant,
) -> bool {
    all_targets_unverified
        && live_own_shots == 0
        && shot_history_len == 0
        && energy >= WIRE_UNVERIFIED_PROBE_MIN_ENERGY
        && last_probe_at
            .is_none_or(|at| now.saturating_duration_since(at) >= WIRE_UNVERIFIED_PROBE_COOLDOWN)
}

fn hidden_wire_min_speed(plan: &ShotPlan, enforce_speed_10: bool) -> f64 {
    if !enforce_speed_10 {
        return 0.0;
    }
    if plan.learned_field
        && plan.speed >= HIDDEN_CHEAP_VERIFIED_MIN_SPEED
        && plan.speed < 10.0
        && plan.flight_frames.is_finite()
        && plan.flight_frames > 0.0
        && plan.flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
    {
        HIDDEN_CHEAP_VERIFIED_MIN_SPEED
    } else {
        10.0
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_hidden_candidate(
    ctx: &AimContext,
    original_plan: &ShotPlan,
    engaged: bool,
    use_planets: bool,
    enforce_speed_10: bool,
    feedback: &mut AimFeedback,
    gravity: &mut GravityField,
    obstacles: &[(f64, f64, f64)],
    alternate_plans: &[ShotPlan],
) -> WirePlanChoice {
    let mut candidate = original_plan.clone();
    if !engaged && candidate.exact_planets.is_none() {
        let corrected = feedback.correct(ctx, &candidate, obstacles, Some(gravity));
        if corrected.angle != candidate.angle {
            println!(
                "feedback correction: {:.2}° -> {:.2}°",
                candidate.angle, corrected.angle
            );
            let _ = io::stdout().flush();
        }
        candidate = corrected;
    }
    let wire_obs = feedback.matching_observations(&ShotKey::for_plan(ctx, original_plan), 0.6);
    let mut wire_context = WireValidationContext {
        origin: ctx.origin,
        enemies: ctx.enemies.iter().map(|e| (e.x, e.y)).collect(),
        gravity,
        obstacles: obstacles.to_vec(),
        min_slingshots: ctx.min_slingshots,
        min_speed: hidden_wire_min_speed(&candidate, enforce_speed_10),
        observations: wire_obs,
    };
    let mut choice = validate_hidden_wire_plan(
        original_plan,
        &candidate,
        &mut wire_context,
        alternate_plans,
    );
    if engaged && !use_planets && ctx.min_slingshots == 0 && !choice.verified_hit {
        let eng_best = feedback
            .engaged_key(ctx)
            .and_then(|key| feedback.best_outcome_for(&key))
            .cloned();
        if engaged_wire_plan_plausible(&choice.plan, eng_best.as_ref(), &mut wire_context) {
            choice.verified_hit = true;
            choice.reason = WireChoiceReason::EngagedWireHit;
        }
    }
    if choice.reason == WireChoiceReason::BothUnmeasurable {
        if let Some(retry) = retry_hidden_route(original_plan, &mut wire_context) {
            choice = retry;
        }
    }
    if !use_planets
        && !hidden_speed_allowed(
            choice.plan.speed,
            choice.plan.learned_field,
            choice.verified_hit,
            choice.plan.flight_frames,
            enforce_speed_10,
        )
    {
        choice.verified_hit = false;
    }
    choice
}

#[cfg(test)]
mod hidden_search_tests {
    use std::collections::HashSet;
    use std::fs;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::{
        filter_aim_context_enemies, hidden_search_result_can_revalidate,
        hidden_search_result_is_current, max_affordable_speed_tier, report_hidden_search_join,
        should_probe_after_wire_unverified_stall, AimContext, DebugLogger, GravityField,
        HiddenSearchResult, HiddenSearchStamp, ShotPlan, WireUnverifiedCache,
        WIRE_UNVERIFIED_PROBE_COOLDOWN,
    };
    use crate::protocol::{Planet, Point};

    fn test_logger(name: &str) -> (DebugLogger, std::path::PathBuf) {
        let path =
            std::env::temp_dir().join(format!("newtonwars-{name}-{}.log", std::process::id()));
        let _ = fs::remove_file(&path);
        (
            DebugLogger {
                path: Some(path.clone()),
            },
            path,
        )
    }

    #[test]
    fn failed_hidden_search_join_logs_once_without_panic_payload() {
        let (logger, path) = test_logger("failed-join");
        let job = std::thread::spawn(|| panic!("sensitive panic payload"));

        let result = report_hidden_search_join(&logger, job.join());

        assert!(result.is_none());
        let log = fs::read_to_string(&path).expect("join failure is logged");
        assert_eq!(
            log.matches("hidden search completed: outcome=worker_panicked")
                .count(),
            1
        );
        assert!(!log.contains("sensitive panic payload"));
        fs::remove_file(path).expect("test log is removed");
    }

    #[test]
    fn successful_hidden_search_join_preserves_result_without_failure_log() {
        let (logger, path) = test_logger("successful-join");
        let job = std::thread::spawn(|| 42);

        let result = report_hidden_search_join(&logger, job.join());

        assert_eq!(result, Some(42));
        assert!(!path.exists());
    }

    #[test]
    fn hidden_search_results_reject_stale_snapshot_or_path() {
        // Given a result tagged with the search snapshot, When validating a newer
        // gravity version or moved target, Then it cannot be consumed.
        let origin = Point::new(10.0, 20.0);
        let target = Point::new(80.0, 90.0);
        let stamp = HiddenSearchStamp {
            epoch: 3,
            gravity_version: 7,
            origin,
        };
        let result = HiddenSearchResult {
            stamp,
            target,
            target_id: 2,
            target_generation: 5,
            speed_tier: 15.0,
            plans: Vec::new(),
            alternate_plans: Vec::new(),
        };

        assert!(hidden_search_result_is_current(
            &result,
            stamp,
            &[(2, target, 5)]
        ));
        assert!(!hidden_search_result_is_current(
            &result,
            HiddenSearchStamp {
                gravity_version: 8,
                ..stamp
            },
            &[(2, target, 5)]
        ));
        assert!(!hidden_search_result_is_current(
            &result,
            stamp,
            &[(2, Point::new(81.0, 90.0), 5)]
        ));
        assert!(!hidden_search_result_is_current(
            &result,
            stamp,
            &[(2, target, 6)]
        ));
        assert!(!hidden_search_result_is_current(
            &result,
            stamp,
            &[(3, target, 5)]
        ));
    }

    #[test]
    fn gravity_update_preserves_only_candidates_that_use_live_wire_physics() {
        let origin = Point::new(10.0, 20.0);
        let target = Point::new(80.0, 90.0);
        let stamp = HiddenSearchStamp {
            epoch: 3,
            gravity_version: 7,
            origin,
        };
        let updated = HiddenSearchStamp {
            gravity_version: 8,
            ..stamp
        };
        let mut result = HiddenSearchResult {
            stamp,
            target,
            target_id: 2,
            target_generation: 5,
            speed_tier: 15.0,
            plans: vec![ShotPlan::new(25.0, 15.0, true, target)],
            alternate_plans: Vec::new(),
        };
        assert!(hidden_search_result_can_revalidate(
            &result,
            updated,
            &[(2, target, 5)]
        ));
        assert!(!hidden_search_result_can_revalidate(
            &result,
            updated,
            &[(2, target, 6)]
        ));
        result.plans[0].exact_planets = Some(Vec::new());
        assert!(!hidden_search_result_can_revalidate(
            &result,
            updated,
            &[(2, target, 5)]
        ));
    }

    #[test]
    fn wire_unverified_cache_suppresses_until_stamp_target_or_speed_tier_changes() {
        let origin = Point::new(10.0, 20.0);
        let target = Point::new(80.0, 90.0);
        let stamp = HiddenSearchStamp {
            epoch: 3,
            gravity_version: 7,
            origin,
        };
        let key = (2, target, 5);
        let mut cache = WireUnverifiedCache::default();

        let ctx = AimContext::new(origin, vec![target], 0, 0);
        assert_eq!(max_affordable_speed_tier(7.9, &ctx), 0.0);
        assert_eq!(max_affordable_speed_tier(8.0, &ctx), 8.0);
        cache.record(stamp, key, max_affordable_speed_tier(10.0, &ctx));
        assert!(!cache.is_suppressed(
            key,
            max_affordable_speed_tier(12.0, &ctx)
        ));
        let mut constrained = ctx.clone();
        constrained.min_slingshots = 2;
        assert_eq!(max_affordable_speed_tier(6.0, &constrained), 6.0);

        let tier_15 = max_affordable_speed_tier(18.0, &ctx);
        assert_eq!(tier_15, 15.0);
        cache.record(stamp, key, tier_15);
        assert!(cache.is_suppressed(key, 10.0));
        assert!(cache.is_suppressed(key, 15.0));
        assert!(!cache.is_suppressed(key, 20.0));

        let tier_50 = max_affordable_speed_tier(120.0, &ctx);
        assert_eq!(tier_50, 50.0);
        cache.record(stamp, key, tier_50);
        assert!(cache.is_suppressed(key, 50.0));
        assert!(!cache.is_suppressed((2, target, 6), 50.0));
        assert!(!cache.is_suppressed((2, Point::new(81.0, 90.0), 5), 50.0));

        cache.sync(HiddenSearchStamp {
            gravity_version: 8,
            ..stamp
        });
        assert!(!cache.is_suppressed(key, 50.0));
    }

    #[test]
    fn filter_aim_context_enemies_excludes_suppressed_targets_preserving_weights() {
        let origin = Point::new(10.0, 20.0);
        let t1 = Point::new(100.0, 200.0);
        let t2 = Point::new(300.0, 400.0);
        let t3 = Point::new(500.0, 600.0);
        let stamp = HiddenSearchStamp {
            epoch: 1,
            gravity_version: 4,
            origin,
        };
        let targets = vec![(1, t1, 0), (2, t2, 1), (3, t3, 2)];
        let mut ctx = AimContext::new(origin, vec![t1, t2, t3], 1, 0);
        ctx.enemy_weights = vec![1.0, 2.0, 3.0];

        let mut cache = WireUnverifiedCache::default();
        cache.record(stamp, targets[0], 50.0);
        cache.record(stamp, targets[2], 50.0);

        let filtered = filter_aim_context_enemies(&ctx, &targets, &cache, 50.0);
        assert_eq!(filtered.enemies, vec![t2]);
        assert_eq!(filtered.enemy_weights, vec![2.0]);
    }

    #[test]
    fn wire_unverified_probe_escape_hatch_respects_all_guards() {
        let now = Instant::now();
        assert!(should_probe_after_wire_unverified_stall(
            true, 0, 0, 25.0, None, now
        ));
        assert!(!should_probe_after_wire_unverified_stall(
            false, 0, 0, 25.0, None, now
        ));
        assert!(!should_probe_after_wire_unverified_stall(
            true, 1, 0, 25.0, None, now
        ));
        assert!(!should_probe_after_wire_unverified_stall(
            true, 0, 1, 25.0, None, now
        ));
        assert!(!should_probe_after_wire_unverified_stall(
            true, 0, 0, 19.9, None, now
        ));
        let recent = Some(now);
        assert!(!should_probe_after_wire_unverified_stall(
            true,
            0,
            0,
            40.0,
            recent,
            now + Duration::from_secs(2)
        ));
        assert!(should_probe_after_wire_unverified_stall(
            true,
            0,
            0,
            40.0,
            recent,
            now + WIRE_UNVERIFIED_PROBE_COOLDOWN
        ));
    }

    #[test]
    fn background_hidden_search_snapshot_matches_cloned_gravity_and_records_cache_hits() {
        let mut gravity = GravityField::new();
        let planets = [
            Planet::new(480.0, 380.0, 26.0, 1757.6),
            Planet::new(820.0, 620.0, 30.0, 2700.0),
        ];
        gravity.seed_known_planets(&planets);
        gravity.paths_seen = 6;
        let path = [
            Point::new(150.0, 420.0),
            Point::new(170.0, 419.5),
            Point::new(190.0, 418.2),
            Point::new(210.0, 416.0),
        ];
        gravity.observe_path(&path, &[], Some(0.0), Some(20.0), false);

        let origin = Point::new(150.0, 420.0);
        let target = Point::new(720.0, 420.0);
        let mut ctx = AimContext::new(origin, vec![target], 7, 0);
        ctx.enemy_weights = vec![10.0];
        let obstacles = gravity.obstacles(&[origin, target], &[]);
        let stamp = HiddenSearchStamp {
            epoch: 2,
            gravity_version: gravity.planet_version,
            origin,
        };

        let snapshot = gravity.snapshot();
        let snapshot_again = gravity.snapshot();
        assert!(Arc::ptr_eq(&snapshot, &snapshot_again));
        assert!(gravity.snapshot_telemetry().snapshot_hits >= 1);

        let cloned_req = super::HiddenSearchJobRequest {
            stamp,
            target,
            target_id: 2,
            target_generation: 1,
            speed_tier: 20.0,
            context: ctx.clone(),
            gravity: super::HiddenSearchGravity::Cloned(Box::new(gravity.clone())),
            energy: 25.0,
            max_shots: 1,
            obstacles: obstacles.clone(),
            engaged_target: None,
            exhausted: HashSet::new(),
            crashed_angles: Vec::new(),
            recent_trajectories: Vec::new(),
            collect_alternates: true,
        };
        let snap_req = super::HiddenSearchJobRequest {
            stamp,
            target,
            target_id: 2,
            target_generation: 1,
            speed_tier: 20.0,
            context: ctx,
            gravity: super::HiddenSearchGravity::Snapshot(Arc::clone(&snapshot)),
            energy: 25.0,
            max_shots: 1,
            obstacles,
            engaged_target: None,
            exhausted: HashSet::new(),
            crashed_angles: Vec::new(),
            recent_trajectories: Vec::new(),
            collect_alternates: true,
        };

        let (cloned_res, cloned_tel) = super::execute_hidden_search_job(cloned_req);
        let (snap_res, snap_tel) = super::execute_hidden_search_job(snap_req);

        assert!(cloned_tel.is_none());
        let tel = snap_tel.expect("snapshot job should report worker cache telemetry");
        assert!(tel.cache_hits > 0, "expected worker cache hits: {tel:?}");
        assert_eq!(tel.checksum_rejections, 0);
        assert_eq!(snap_res.stamp, cloned_res.stamp);
        assert_eq!(snap_res.plans.len(), cloned_res.plans.len());
        assert_eq!(
            snap_res.alternate_plans.len(),
            cloned_res.alternate_plans.len()
        );
        for (snap_plan, cloned_plan) in snap_res.plans.iter().zip(&cloned_res.plans) {
            assert_eq!(snap_plan.angle.to_bits(), cloned_plan.angle.to_bits());
            assert_eq!(snap_plan.speed.to_bits(), cloned_plan.speed.to_bits());
            assert_eq!(snap_plan.target, cloned_plan.target);
        }
    }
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
            (
                "gravity_cells".to_string(),
                JsonValue::Int(self.gravity_cells as i64),
            ),
            (
                "gravity_samples".to_string(),
                JsonValue::Int(self.gravity_samples as i64),
            ),
            (
                "gravity_paths".to_string(),
                JsonValue::Int(self.gravity_paths as i64),
            ),
            (
                "gravity_cache".to_string(),
                JsonValue::Int(self.gravity_cache as i64),
            ),
            (
                "feedback_keys".to_string(),
                JsonValue::Int(self.feedback_keys as i64),
            ),
            (
                "reported_regions".to_string(),
                JsonValue::Int(self.reported_regions as i64),
            ),
            (
                "stale_spawn_points".to_string(),
                JsonValue::Int(self.stale_spawn_points as i64),
            ),
            (
                "shot_number".to_string(),
                JsonValue::Int(self.shot_number as i64),
            ),
            ("active_shot".to_string(), JsonValue::Bool(self.active_shot)),
            (
                "active_attempt".to_string(),
                JsonValue::Bool(self.active_attempt),
            ),
            (
                "pending_context".to_string(),
                JsonValue::Bool(self.pending_context),
            ),
            ("started".to_string(), JsonValue::Bool(self.started)),
            (
                "energy_request_pending".to_string(),
                JsonValue::Bool(self.energy_request_pending),
            ),
            (
                "waiting_for_energy".to_string(),
                JsonValue::Bool(self.waiting_for_energy),
            ),
            (
                "energy_retry_at".to_string(),
                JsonValue::Float(self.energy_retry_at),
            ),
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
        if options.debug_level.verbose_log() {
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

pub fn sanitize_wire_name(name: &str) -> String {
    let clean: String = printable_name(name).chars().take(NAME_MAX_LENGTH).collect();
    if clean.is_empty() {
        "NewtonBot".to_string()
    } else {
        clean
    }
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
    let raw: String = printable_name(name).chars().take(NAME_MAX_LENGTH).collect();
    let label = if raw.is_empty() { " ".to_string() } else { raw };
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
        .map(|&pos| format!("{label} [{}={}]", " ".repeat(pos), " ".repeat(3 - pos)))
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
    let raw: String = printable_name(name).chars().take(NAME_MAX_LENGTH).collect();
    let label = if raw.is_empty() { " ".to_string() } else { raw };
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
            .map(|f| {
                printable_name(f)
                    .chars()
                    .take(NAME_MAX_LENGTH)
                    .collect::<String>()
            })
            .filter(|f| !f.is_empty())
            .collect();
        if frames.is_empty() {
            return Ok(vec![sanitize_wire_name(name)]);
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

pub fn is_server_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4 == Ipv4Addr::LOCALHOST,
        IpAddr::V6(v6) => {
            v6 == Ipv6Addr::LOCALHOST || v6.to_ipv4_mapped() == Some(Ipv4Addr::LOCALHOST)
        }
    }
}

pub fn is_loopback_host(host: &str, port: u16) -> bool {
    match (host, port).to_socket_addrs() {
        Ok(addrs) => {
            let mut count = 0usize;
            for addr in addrs {
                count += 1;
                if !is_server_loopback_ip(addr.ip()) {
                    return false;
                }
            }
            count > 0
        }
        Err(_) => false,
    }
}

pub fn name_animation_interval(host: &str, port: u16) -> f64 {
    if is_loopback_host(host, port) {
        NAME_ANIMATION_INTERVAL_LOCAL
    } else {
        NAME_ANIMATION_INTERVAL_REMOTE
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
    #[cfg(unix)]
    {
        let mut fd = PollFd {
            fd: stream.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: `fd` points to one initialized pollfd for the lifetime of the call.
            let result = unsafe { poll(&mut fd, 1, 0) };
            if result < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            if result == 0 {
                return Ok(false);
            }
            if fd.revents & POLLNVAL != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid socket fd in poll",
                ));
            }
            return Ok(fd.revents & (POLLIN | POLLERR | POLLHUP) != 0);
        }
    }
    #[cfg(not(unix))]
    {
        peek_with_read_timeout(stream, Duration::from_nanos(1))
    }
}

#[cfg(not(unix))]
fn peek_with_read_timeout(stream: &TcpStream, timeout: Duration) -> io::Result<bool> {
    let previous_timeout = stream.read_timeout()?;
    stream.set_read_timeout(Some(timeout.max(Duration::from_nanos(1))))?;
    let mut buf = [0u8; 1];
    let result = stream.peek(&mut buf);
    stream.set_read_timeout(previous_timeout)?;
    match result {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

fn wait_readable_or_timeout(stream: &TcpStream, timeout: Duration) -> io::Result<bool> {
    if timeout.is_zero() {
        return has_pending_data(stream);
    }
    let effective = timeout.max(Duration::from_micros(200));
    let deadline = Instant::now() + effective;
    #[cfg(target_os = "linux")]
    {
        let mut fd = PollFd {
            fd: stream.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining == Duration::ZERO {
                return Ok(false);
            }
            let seconds = i64::try_from(remaining.as_secs()).unwrap_or(i64::MAX);
            let timespec = Timespec {
                tv_sec: seconds,
                tv_nsec: i64::from(remaining.subsec_nanos()),
            };
            // SAFETY: `fd` and `timespec` point to initialized values for this call;
            // a null signal mask requests that ppoll leave the process mask unchanged.
            let result = unsafe { ppoll(&mut fd, 1, &timespec, std::ptr::null()) };
            if result < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            if result == 0 {
                return Ok(false);
            }
            if fd.revents & POLLNVAL != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid socket fd in poll",
                ));
            }
            return Ok(fd.revents & (POLLIN | POLLERR | POLLHUP) != 0);
        }
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let mut fd = PollFd {
            fd: stream.as_raw_fd(),
            events: POLLIN,
            revents: 0,
        };
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining == Duration::ZERO {
                return Ok(false);
            }
            let millis = remaining
                .as_millis()
                .saturating_add(u128::from(remaining.subsec_nanos() % 1_000_000 != 0));
            let millis = millis.max(1).min(std::os::raw::c_int::MAX as u128) as std::os::raw::c_int;
            // SAFETY: `fd` points to one initialized pollfd for the lifetime of the call.
            let result = unsafe { poll(&mut fd, 1, millis) };
            if result < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            if result == 0 {
                return Ok(false);
            }
            if fd.revents & POLLNVAL != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid socket fd in poll",
                ));
            }
            return Ok(fd.revents & (POLLIN | POLLERR | POLLHUP) != 0);
        }
    }
    #[cfg(not(unix))]
    {
        if timeout.is_zero() {
            return has_pending_data(stream);
        }
        if has_pending_data(stream)? {
            return Ok(true);
        }
        peek_with_read_timeout(stream, timeout.max(Duration::from_micros(200)))
    }
}

const DEFAULT_REMOTE_BYTE_RATE: f64 = 18.0;
const SIM_HZ_RATE_MIN_SAMPLES: usize = 4;
const SIM_HZ_RATE_FAST_MIN_SAMPLES: usize = 2;
const SIM_HZ_RATE_FAST_THRESHOLD_HZ: f64 = 45.0;
const SIM_HZ_RATE_MIN_ELAPSED_SECS: f64 = 0.08;
const SIM_HZ_RATE_SAFETY_FACTOR: f64 = 0.90;
const SIM_HZ_RATE_HYSTERESIS: f64 = 0.5;
const REMOTE_RECONNECT_COOLDOWN: Duration = Duration::from_secs(11);
const REMOTE_RECONNECT_MAX_COOLDOWN: Duration = Duration::from_secs(60);
const INITIAL_BYTE_BUDGET: f64 = 400.0;
const MAX_BYTE_BUDGET: f64 = 440.0;
const CRITICAL_RESERVE: f64 = 64.0;
const ANIMATION_RESERVE: f64 = 340.0;
const POLL_RESERVE: f64 = 96.0;
const ENERGY_POLL_INTERVAL: f64 = 2.0;

#[derive(Default)]
struct CachedMedian {
    value: Option<(usize, f64)>,
    #[cfg(test)]
    recomputations: usize,
}

impl CachedMedian {
    fn update(&mut self, samples: &VecDeque<f64>) {
        let mut valid: Vec<f64> = samples
            .iter()
            .copied()
            .filter(|hz| hz.is_finite() && *hz > 0.0)
            .collect();
        valid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        self.value = (valid.len() >= SIM_HZ_RATE_FAST_MIN_SAMPLES)
            .then(|| (valid.len(), valid[valid.len() / 2]));
        #[cfg(test)]
        {
            self.recomputations += 1;
        }
    }

    fn get(&self) -> Option<(usize, f64)> {
        self.value
    }

    #[cfg(test)]
    fn recomputations(&self) -> usize {
        self.recomputations
    }
}
const ENERGY_POLL_INTERVAL_LOW: f64 = 0.75;
const ENERGY_LOW_THRESHOLD: f64 = 25.0;

fn energy_poll_delay(loopback: bool, estimated_energy: f64) -> Duration {
    if loopback {
        Duration::from_secs_f64(0.2)
    } else if estimated_energy < ENERGY_LOW_THRESHOLD {
        Duration::from_secs_f64(ENERGY_POLL_INTERVAL_LOW)
    } else {
        Duration::from_secs_f64(ENERGY_POLL_INTERVAL)
    }
}

fn poll_budget_allows(effective_rate: f64, remaining_budget: f64) -> bool {
    effective_rate <= 0.0 || remaining_budget >= 2.0 + POLL_RESERVE
}

fn energy_poll_cooldown_elapsed(
    last_energy_poll_at: Option<Instant>,
    now: Instant,
    poll_delay: Duration,
) -> bool {
    last_energy_poll_at.is_none_or(|last| now.saturating_duration_since(last) >= poll_delay)
}

fn next_energy_poll_at(
    last_energy_poll_at: Option<Instant>,
    now: Instant,
    poll_delay: Duration,
) -> Instant {
    match last_energy_poll_at {
        Some(last) => (last + poll_delay).max(now),
        None => now,
    }
}

fn record_shot_fin_hz_samples(
    path_len: usize,
    elapsed_sim: f64,
    sim_hz_samples: &mut VecDeque<f64>,
    rate_hz_samples: &mut VecDeque<f64>,
    rate_hz_median: &mut CachedMedian,
) -> bool {
    if !(0.05..=40.0).contains(&elapsed_sim) || path_len < 4 {
        return false;
    }
    let hz = (path_len - 1) as f64 / elapsed_sim;
    if path_len >= 10 {
        if sim_hz_samples.len() == 9 {
            sim_hz_samples.pop_front();
        }
        sim_hz_samples.push_back(hz);
    }
    if elapsed_sim >= SIM_HZ_RATE_MIN_ELAPSED_SECS {
        if rate_hz_samples.len() == 9 {
            rate_hz_samples.pop_front();
        }
        rate_hz_samples.push_back(hz);
        rate_hz_median.update(rate_hz_samples);
        return true;
    }
    false
}

fn adaptive_byte_rate_cap_internal(
    base_byte_rate: f64,
    median: Option<(usize, f64)>,
    allow_fast_degraded_clamp: bool,
) -> f64 {
    if base_byte_rate <= 0.0 {
        return base_byte_rate;
    }
    let Some((valid_len, median_hz)) = median else {
        return base_byte_rate;
    };
    let enough_samples = valid_len >= SIM_HZ_RATE_MIN_SAMPLES
        || (allow_fast_degraded_clamp && median_hz < SIM_HZ_RATE_FAST_THRESHOLD_HZ);
    if !enough_samples {
        return base_byte_rate;
    }
    let safe_cap = (median_hz / 3.0) * SIM_HZ_RATE_SAFETY_FACTOR;
    let floor = 0.5_f64.min(base_byte_rate);
    base_byte_rate.min(safe_cap.max(floor))
}

#[cfg(test)]
fn adaptive_byte_rate_cap(base_byte_rate: f64, sim_hz_samples: &VecDeque<f64>) -> f64 {
    let mut median = CachedMedian::default();
    median.update(sim_hz_samples);
    adaptive_byte_rate_cap_internal(base_byte_rate, median.value, false)
}

fn remote_reconnect_cooldown(attempt: usize, observed_sim_hz: Option<f64>) -> Duration {
    let shift = attempt.min(4) as u32;
    let escalated = Duration::from_secs(
        REMOTE_RECONNECT_COOLDOWN
            .as_secs()
            .saturating_mul(1u64 << shift),
    )
    .min(REMOTE_RECONNECT_MAX_COOLDOWN);
    let sim_hz_cooldown = observed_sim_hz
        .filter(|hz| hz.is_finite() && *hz > 0.0)
        .map(|hz| {
            let secs = ((600.0 / hz).ceil() + 1.5).clamp(
                REMOTE_RECONNECT_COOLDOWN.as_secs_f64(),
                REMOTE_RECONNECT_MAX_COOLDOWN.as_secs_f64(),
            );
            Duration::from_secs_f64(secs)
        })
        .unwrap_or(REMOTE_RECONNECT_COOLDOWN);
    escalated.max(sim_hz_cooldown)
}

fn reconnect_delay_with_cooldown(
    base_delay_secs: u64,
    loopback: bool,
    elapsed_since_attempt: Duration,
    remote_cooldown: Duration,
) -> Duration {
    let base = Duration::from_secs(base_delay_secs);
    if loopback {
        base
    } else {
        base.max(remote_cooldown.saturating_sub(elapsed_since_attempt))
    }
}

#[cfg(test)]
fn reconnect_delay(
    base_delay_secs: u64,
    loopback: bool,
    elapsed_since_attempt: Duration,
) -> Duration {
    reconnect_delay_with_cooldown(
        base_delay_secs,
        loopback,
        elapsed_since_attempt,
        REMOTE_RECONNECT_COOLDOWN,
    )
}

struct BudgetState {
    writer: TcpStream,
    base_byte_rate: f64,
    effective_byte_rate: f64,
    byte_budget: f64,
    budget_updated_at: Instant,
}

impl BudgetState {
    fn refill(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.budget_updated_at)
            .as_secs_f64();
        self.byte_budget =
            MAX_BYTE_BUDGET.min(self.byte_budget + elapsed * self.effective_byte_rate);
        self.budget_updated_at = now;
    }

    fn update_adaptive_rate(&mut self, rate_hz_median: &CachedMedian, now: Instant) {
        if self.base_byte_rate <= 0.0 {
            return;
        }
        let target =
            adaptive_byte_rate_cap_internal(self.base_byte_rate, rate_hz_median.value, true);
        if target < self.effective_byte_rate - SIM_HZ_RATE_HYSTERESIS
            || (target > self.effective_byte_rate + SIM_HZ_RATE_HYSTERESIS
                && target <= self.base_byte_rate)
            || (target == self.base_byte_rate && self.effective_byte_rate < self.base_byte_rate)
        {
            self.refill(now);
            self.effective_byte_rate = target;
        }
    }
}

struct RateLimiter {
    state: Mutex<BudgetState>,
    sent: Arc<telemetry::SendWindow>,
}

impl RateLimiter {
    fn new(writer: TcpStream, base_byte_rate: f64) -> Self {
        Self {
            sent: Arc::new(telemetry::SendWindow::default()),
            state: Mutex::new(BudgetState {
                writer,
                base_byte_rate,
                effective_byte_rate: base_byte_rate,
                byte_budget: INITIAL_BYTE_BUDGET,
                budget_updated_at: Instant::now(),
            }),
        }
    }

    fn effective_rate(&self) -> f64 {
        self.state.lock().unwrap().effective_byte_rate
    }

    fn update_adaptive_rate(&self, sim_hz_median: &CachedMedian) {
        let mut guard = self.state.lock().unwrap();
        let now = Instant::now();
        guard.update_adaptive_rate(sim_hz_median, now);
    }

    fn send(&self, payload: &[u8], reserve: f64, drop_if_low: bool) -> io::Result<bool> {
        loop {
            let wait_s = {
                let mut guard = self.state.lock().unwrap();
                if guard.effective_byte_rate <= 0.0 {
                    guard.writer.write_all(payload)?;
                    guard.writer.flush()?;
                    self.sent.record(payload);
                    return Ok(true);
                }
                let now = Instant::now();
                guard.refill(now);
                let needed = payload.len() as f64 + reserve;
                if guard.byte_budget >= needed {
                    guard.byte_budget -= payload.len() as f64;
                    guard.writer.write_all(payload)?;
                    guard.writer.flush()?;
                    self.sent.record(payload);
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

    fn take_sent_window(&self) -> (u64, u64, u64) {
        self.sent.take()
    }
}

fn run_dummy(
    stream: &mut TcpStream,
    writer: &RateLimiter,
    name: &str,
    keepalive_interval: f64,
) -> io::Result<()> {
    let wire_name = sanitize_wire_name(name);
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
            let cmd = format!("n {wire_name}\n");
            if writer
                .send(cmd.as_bytes(), CRITICAL_RESERVE, false)
                .is_err()
            {
                return Ok(());
            }
            keepalive_at = now + Duration::from_secs_f64(keepalive_interval);
        }
    }
}

fn update_energy_stall_below_10(
    state: Option<(f64, f64)>,
    now: f64,
    energy: f64,
) -> Option<(f64, f64)> {
    if !energy.is_finite() || energy >= 10.0 {
        return None;
    }
    match state {
        Some((since, anchor_e)) if energy <= anchor_e + 0.15 => Some((since, anchor_e.min(energy))),
        Some(_) | None => Some((now, energy)),
    }
}

fn prune_own_ring_slots(slots: &mut [Option<OwnRingSlot>], now: f64) {
    for slot in slots {
        if slot.is_some_and(|entry| entry.expiry <= now) {
            *slot = None;
        }
    }
}

fn clear_own_ring_slot(
    slots: &mut [Option<OwnRingSlot>],
    cursor: usize,
    shot_id: Option<u64>,
    round_id: Option<u32>,
    angle: f64,
    speed: f64,
) -> bool {
    if slots.is_empty() {
        return false;
    }
    let matches_tuple = |slot: &OwnRingSlot| {
        (slot.angle - angle).abs() <= 1e-2 && (slot.speed - speed).abs() <= 1e-4
    };
    let slot_index = if let Some(shot_id) = shot_id {
        let identified = (0..slots.len()).find_map(|offset| {
            let index = (cursor + 1 + offset) % slots.len();
            slots[index]
                .filter(|slot| slot.shot_id == Some(shot_id) && slot.round_id == round_id)?;
            Some(index)
        });
        identified.or_else(|| {
            (0..slots.len()).find_map(|offset| {
                let index = (cursor + 1 + offset) % slots.len();
                slots[index].filter(|slot| slot.shot_id.is_none() && matches_tuple(slot))?;
                Some(index)
            })
        })
    } else {
        (0..slots.len()).find_map(|offset| {
            let index = (cursor + 1 + offset) % slots.len();
            slots[index].filter(matches_tuple)?;
            Some(index)
        })
    };
    if let Some(index) = slot_index {
        slots[index] = None;
        true
    } else {
        false
    }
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
    server_round_id: Option<u32>,
    round_epoch: usize,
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
        (
            "round_id".to_string(),
            server_round_id.map_or(JsonValue::Null, |round| JsonValue::Int(round as i64)),
        ),
        (
            "round_epoch".to_string(),
            JsonValue::Int(round_epoch as i64),
        ),
        ("gravity_planets".to_string(), JsonValue::Array(gp)),
        ("obstacles".to_string(), JsonValue::Array(obs)),
        (
            "trace_count".to_string(),
            JsonValue::Int(traces_seen as i64),
        ),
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
        origin.x, origin.y, wire_angle, wire_speed, planets, &other_pts, None, None,
    );
    hit_idx >= 0
        && hit_miss <= PLAYER_RADIUS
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
    max_multishot: usize,
) -> (HashSet<u32>, HashSet<u32>) {
    if enemies.is_empty() {
        return (HashSet::new(), HashSet::new());
    }
    let flight_counts: HashMap<u32, usize> = active_flights
        .iter()
        .filter(|f| f.signal.speed >= 5.0)
        .fold(HashMap::new(), |mut counts, f| {
            *counts.entry(f.signal.shooter).or_default() += 1;
            counts
        });
    let per_shooter_cap = max_multishot.max(1);
    let mut idle_shooters: Vec<u32> = players
        .keys()
        .copied()
        .filter(|&pid| {
            flight_counts.get(&pid).copied().unwrap_or(0) == 0
                && (pid == own_id || !awaiting_respawn.contains_key(&pid))
        })
        .collect();
    idle_shooters.sort_unstable();

    if enemies.len() == 1 {
        let (t_pid, t_pt) = enemies[0];
        let mut contenders: Vec<u32> = idle_shooters
            .iter()
            .copied()
            .filter(|&s_pid| s_pid != t_pid)
            .collect();
        if contenders.is_empty() {
            contenders = players
                .keys()
                .copied()
                .filter(|&s_pid| {
                    s_pid != t_pid
                        && (s_pid == own_id || !awaiting_respawn.contains_key(&s_pid))
                        && flight_counts.get(&s_pid).copied().unwrap_or(0) < per_shooter_cap
                })
                .collect();
        }
        contenders.sort_by_key(|&s_pid| {
            let sp = players[&s_pid];
            let dist_q = ((sp.x - t_pt.x).hypot(sp.y - t_pt.y) * 100.0).round() as i64;
            (dist_q, (s_pid + t_pid) % 16, s_pid)
        });
        match contenders.first().copied() {
            Some(shooter) if shooter == own_id => {
                return (HashSet::from([t_pid]), HashSet::new());
            }
            Some(_) => return (HashSet::new(), HashSet::from([t_pid])),
            None => return (HashSet::new(), HashSet::new()),
        }
    }

    let mut rem_shooters = idle_shooters.clone();
    let mut rem_targets: Vec<(u32, Point)> = enemies.to_vec();
    let mut own_assigned: HashSet<u32> = HashSet::new();
    let mut peer_assigned: HashSet<u32> = HashSet::new();
    let mut shooter_counts = flight_counts.clone();

    while !rem_shooters.is_empty() && !rem_targets.is_empty() {
        let mut best: Option<((i64, u32, u32, u32), usize, usize)> = None;
        for (si, &s_pid) in rem_shooters.iter().enumerate() {
            if shooter_counts.get(&s_pid).copied().unwrap_or(0) >= per_shooter_cap {
                continue;
            }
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
        *shooter_counts.entry(s_pid).or_default() += 1;
        if s_pid == own_id {
            own_assigned.insert(t_pid);
        } else {
            peer_assigned.insert(t_pid);
        }
    }

    if max_multishot > 1 && min_slingshots == 0 && !rem_targets.is_empty() {
        let mut available_shooters: Vec<u32> = players
            .keys()
            .copied()
            .filter(|pid| {
                idle_shooters_contains(
                    pid,
                    own_id,
                    &flight_counts,
                    per_shooter_cap,
                    awaiting_respawn,
                )
            })
            .collect();
        available_shooters.sort_unstable();
        while !rem_targets.is_empty() {
            let mut best: Option<((usize, i64, u32, u32, u32), u32, usize)> = None;
            for &shooter in &available_shooters {
                let flight_count = shooter_counts.get(&shooter).copied().unwrap_or(0);
                if flight_count >= per_shooter_cap {
                    continue;
                }
                let Some(source) = players.get(&shooter).copied() else {
                    continue;
                };
                for (target_idx, &(target_pid, target_point)) in rem_targets.iter().enumerate() {
                    if shooter == target_pid {
                        continue;
                    }
                    let raw_dist = (source.x - target_point.x).hypot(source.y - target_point.y);
                    let eff_dist = if min_slingshots >= 2 {
                        (raw_dist - 380.0 * min_slingshots as f64).abs()
                    } else {
                        raw_dist
                    };
                    let dist_q = (eff_dist * 100.0).round() as i64;
                    let key = (
                        flight_count,
                        dist_q,
                        (shooter + target_pid) % 16,
                        shooter,
                        target_pid,
                    );
                    if best.is_none_or(|(best_key, _, _)| key < best_key) {
                        best = Some((key, shooter, target_idx));
                    }
                }
            }
            let Some((_, shooter, target_idx)) = best else {
                break;
            };
            let (target_pid, _) = rem_targets.remove(target_idx);
            *shooter_counts.entry(shooter).or_default() += 1;
            if shooter == own_id {
                own_assigned.insert(target_pid);
            } else {
                peer_assigned.insert(target_pid);
            }
        }
    }

    (own_assigned, peer_assigned)
}

fn idle_shooters_contains(
    pid: &u32,
    own_id: u32,
    flight_counts: &HashMap<u32, usize>,
    per_shooter_cap: usize,
    awaiting_respawn: &HashMap<u32, f64>,
) -> bool {
    (*pid == own_id && flight_counts.get(pid).copied().unwrap_or(0) < per_shooter_cap)
        || (*pid != own_id
            && !awaiting_respawn.contains_key(pid)
            && flight_counts.get(pid).copied().unwrap_or(0) < per_shooter_cap)
}

pub fn run(options: Options) -> io::Result<()> {
    run_with_telemetry(options, None)
}

fn run_with_telemetry(options: Options, observed_sim_hz: Option<&AtomicU64>) -> io::Result<()> {
    if options.compare_real_planets && options.hidden_planner {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--compare-real-planets cannot be combined with --hidden-planner",
        ));
    }
    let runtime_config = options
        .runtime_config
        .unwrap_or_else(RuntimeConfig::from_env);
    if let Some(threads) = options.threads.or(runtime_config.threads) {
        set_global_thread_count(threads);
    }
    let session_start = Instant::now();
    let mono_secs = |inst: Instant| inst.saturating_duration_since(session_start).as_secs_f64();

    let selected_handout_mode = match runtime_config.handout_mode {
        StartupHandoutMode::Off => HandoutMode::Off,
        StartupHandoutMode::Handout => HandoutMode::Handout,
        StartupHandoutMode::Combined => HandoutMode::Combined,
    };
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
    let replay_capture = runtime_config.replay_capture;
    let hidden_pipeline = runtime_config.hidden_pipeline;
    let effective_max_shots = MAX_ACTIVE_SHOTS;
    let hidden_acc = runtime_config.hidden_accuracy;
    let periodic_telemetry =
        telemetry::periodic_telemetry_enabled(env::var("NW_PERIODIC_TELEMETRY").ok().as_deref());

    let loopback = is_loopback_host(&options.host, options.port);
    let base_byte_rate = options.remote_byte_rate.unwrap_or(if loopback {
        0.0
    } else {
        DEFAULT_REMOTE_BYTE_RATE
    });
    let wire_name = sanitize_wire_name(&options.name);

    let mut connection =
        connect_with_timeout(&options.host, options.port, Duration::from_secs(15))?;
    let writer_stream = connection.try_clone()?;
    let limiter = Arc::new(RateLimiter::new(writer_stream, base_byte_rate));

    read_welcome(&mut connection)?;
    limiter.send(
        format!("n {wire_name}\n").as_bytes(),
        CRITICAL_RESERVE,
        false,
    )?;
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
        return run_dummy(
            &mut connection,
            &limiter,
            &wire_name,
            DUMMY_KEEPALIVE_INTERVAL,
        );
    }

    let anim_stop = Arc::new(NameAnimationStop::default());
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
                    if anim_stop_flag.wait(Duration::from_secs_f64(interval)) {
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

    let mut own_id: Option<u32> = None;
    let protocol_version = options.protocol_version;
    let mut _server_config: Option<ServerConfig> = None;
    let mut server_round_id: u32 = 0;
    let mut round_boundary_pending = false;

    let mut players: HashMap<u32, Point> = HashMap::new();
    let mut planets: Vec<Planet> = Vec::new();
    let effective_self_kill_mode = if options.spawn_zone_self_kill_mode.is_enabled() {
        options.spawn_zone_self_kill_mode
    } else if options.spawn_zone_self_kill {
        SelfKillMode::AfterShot
    } else {
        SelfKillMode::Off
    };
    let mut spawn_zone_experiment = spawn_zone_experiment::SpawnZoneExperiment::new(
        options.spawn_zones,
        effective_self_kill_mode,
    );
    let mut comparison_truth_planets: Vec<Planet> = Vec::new();
    let mut comparison_truth_fresh = false;
    let mut gravity = GravityField::new();
    gravity.set_runtime_config(runtime_config);
    let mut perf_metrics = perf_metrics::PerfMetrics::from_env();
    gravity.set_cache_metrics_enabled(perf_metrics.gravity_enabled());
    let mut feedback = AimFeedback::new();
    let mut informed = false;
    let mut compare_announced = false;
    let mut started = false;
    let mut active_shot: Option<(f64, f64)> = None;
    let mut active_attempt: Option<(AimContext, ShotPlan, Option<u32>, usize)> = None;
    let mut last_aimed_target: Option<Point> = None;
    let mut in_flight_targets: HashMap<u32, (usize, f64)> = HashMap::new();
    let mut shot_history: VecDeque<ShotRecord> = VecDeque::new();
    let mut expired_shot_history: VecDeque<ShotRecord> = VecDeque::new();
    let mut own_ring_slots: Vec<Option<OwnRingSlot>> = vec![None; 16];
    let mut own_ring_cursor: usize = 0;
    let mut _last_known_energy: f64 = 20.0;
    let mut energy_estimator = energy::EnergyEstimator::new(20.0, 10.0, Instant::now());
    let mut telemetry_energy: Option<f64> = None;
    let mut next_telemetry_at = Instant::now() + Duration::from_secs(1);
    let mut telemetry_window_at = Instant::now();
    let mut fire_debug = fire_debug::FireDebug::new(options.debug_level);
    let mut fire_debug_line_at = Instant::now();
    let mut energy_stalled_below_10: Option<(f64, f64)> = None;
    let mut last_shot_sent_at: Option<Instant> = None;
    let min_shot_interval = options.min_shot_interval.unwrap_or(0.0);
    let mut last_sent_speed: Option<f64> = None;
    let mut joined = false;
    let mut position_reset_done = false;
    let mut shot_number: usize = 0;
    let mut launch_number: usize = 0;
    let mut shot_started_at: Option<Instant> = None;
    let mut pending_context: Option<AimContext> = None;
    let mut energy_request_pending = false;
    let mut energy_synced = false;
    let mut waiting_for_energy = false;
    let mut energy_retry_at: Option<Instant> = None;
    let mut local_plan_retry_at: Option<Instant> = None;
    let mut pending_plan_energy: Option<(f64, bool)> = None;
    let mut last_energy_poll_at: Option<Instant> = None;
    let mut position_changes: HashMap<u32, Point> = HashMap::new();
    let mut external_shots = FlightTracker::new();
    let mut move_generations: HashMap<u32, usize> = HashMap::new();
    let mut awaiting_respawn: HashMap<u32, f64> = HashMap::new();
    let mut player_alive_since: HashMap<u32, f64> = HashMap::new();
    let mut player_energy_est: HashMap<u32, f64> = HashMap::new();
    let mut live_own_shots: usize = 0;
    let mut sim_hz_samples: VecDeque<f64> = VecDeque::with_capacity(9);
    let mut rate_hz_samples: VecDeque<f64> = VecDeque::with_capacity(9);
    let mut rate_hz_median = CachedMedian::default();
    let mut sim_launches = SimLaunches::default();
    let mut last_shotfin_at = Instant::now();
    let mut intermission_suspected = false;
    let mut round_epoch: usize = 0;
    let mut deferred_send: Option<DeferredSend> = None;
    let mut pending_volley: VecDeque<DeferredSend> = VecDeque::new();
    let mut hidden_search_jobs: Vec<HiddenSearchJob> = Vec::with_capacity(2);
    let mut hidden_search_ready: Vec<HiddenSearchResult> = Vec::with_capacity(4);
    let mut hidden_search_recent: HashMap<HiddenTargetKey, (Instant, f64)> = HashMap::new();
    let mut hidden_search_epoch = round_epoch;
    let mut wire_unverified_cache = WireUnverifiedCache::default();
    let use_gravity_snapshot = gravity_snapshot_enabled();
    let mut last_unverified_probe_at: Option<Instant> = None;
    let mut peer_last_primary_shot: HashMap<u32, f64> = HashMap::new();
    let mut awaiting_launch_ack = false;
    let mut pending_launch_acks: VecDeque<(f64, f64, Instant, bool)> = VecDeque::new();
    let mut launch_times: HashMap<u64, Instant> = HashMap::new();
    let mut next_local_shot_seq: u64 = 1;
    let mut reported_regions: HashSet<(i32, i32)> = HashSet::new();
    let mut spawn_points: HashSet<Point> = HashSet::new();
    let mut traces_seen: usize = 0;
    let mut launches_seen: usize = 0;
    let mut external_arcs: Vec<(Flight, ExternalArc)> = Vec::new();
    let mut probed_origins: HashSet<Point> = HashSet::new();
    let mut pending_drop_probe: Option<(Point, Instant)> = None;
    let mut reset_audit_count: usize = 0;
    let mut incoming_to_own: Vec<(ShotSignal, f64, f64)> = Vec::new();
    let mut incoming_to_enemies: Vec<(ShotSignal, u32, f64, f64)> = Vec::new();
    let mut hidden_incoming_threats: Vec<incoming::HiddenIncomingThreat> = Vec::new();

    let visualizer = if options.visualize || options.export_viz.is_some() {
        Some(BotVisualizer::new(
            options.export_viz.clone(),
            options.visualize,
            options.visualize_port,
        ))
    } else {
        None
    };

    let capture_audit_snapshot =
        |gravity: &GravityField,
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

    let result: io::Result<()> = (|| -> io::Result<()> {
        loop {
            let now_inst = Instant::now();
            let now_s = mono_secs(now_inst);
            _last_known_energy = energy_estimator.estimate(now_inst);
            if now_inst >= next_telemetry_at {
                let elapsed = now_inst
                    .saturating_duration_since(telemetry_window_at)
                    .as_secs_f64();
                let (sent_bytes, sent_writes, command_lines) = limiter.take_sent_window();
                let effective_rate = limiter.effective_rate();
                let remaining_budget = if effective_rate > 0.0 {
                    format!("{:.1} B", limiter.remaining_byte_budget())
                } else {
                    "unlimited".to_string()
                };
                let refill_rate = if effective_rate > 0.0 {
                    format!("{effective_rate:.1} B/s")
                } else {
                    "unlimited".to_string()
                };
                let max_refill_suffix = if options.remote_byte_rate.is_some()
                    || (effective_rate > 0.0 && (effective_rate - base_byte_rate).abs() > 1e-6)
                {
                    let max_refill = if base_byte_rate > 0.0 {
                        format!("{base_byte_rate:.1} B/s")
                    } else {
                        "unlimited".to_string()
                    };
                    format!(" refill_cap={max_refill}")
                } else {
                    String::new()
                };
                let telemetry_line = periodic_telemetry.then(|| {
                    format!(
                        "bot telemetry: t={now_s:.1}s window={elapsed:.2}s energy={} sent_bytes={sent_bytes} sent_writes={sent_writes} command_lines={command_lines} remaining_budget={remaining_budget} refill_rate={refill_rate}{max_refill_suffix}",
                        telemetry_energy
                            .map_or_else(|| "unknown".to_string(), |energy| format!("{energy:.2}")),
                    )
                });
                let gravity_counts = if perf_metrics.gravity_enabled() {
                    gravity.take_cache_metrics()
                } else {
                    (0, 0)
                };
                let campaign_report = perf_metrics.report(
                    gravity_counts,
                    (gravity.acceleration_cache.len(), gravity.residual_cache.len()),
                );
                let telemetry_line = match (telemetry_line, campaign_report) {
                    (Some(telemetry), Some(campaign)) => Some(format!("{telemetry}\n{campaign}")),
                    (Some(telemetry), None) => Some(telemetry),
                    (None, Some(campaign)) => Some(campaign),
                    (None, None) => None,
                };
                let fire_report = if options.debug_level.fire_report() && fire_debug_line_at <= now_inst {
                    let report = fire_debug.report(&fire_debug::FireReport {
                            now_s,
                            energy: _last_known_energy,
                            live_shots: live_own_shots,
                            cap: effective_max_shots,
                            waiting: waiting_for_energy,
                            ack: awaiting_launch_ack,
                            round_pending: round_boundary_pending,
                            intermission: intermission_suspected,
                            deferred: deferred_send.is_some(),
                            budget: &remaining_budget,
                            energy_reply_pending: energy_request_pending,
                            retry_in: energy_retry_at
                                .and_then(|at| at.checked_duration_since(now_inst)),
                            search_jobs: hidden_search_jobs.len(),
                            search_ready: hidden_search_ready.len(),
                        });
                        fire_debug_line_at = now_inst + Duration::from_secs(1);
                        Some(report)
                    } else {
                        None
                    };
                match telemetry::write_periodic(
                    &mut io::stdout().lock(),
                    telemetry_line.as_deref(),
                    fire_report.as_deref(),
                )? {
                    telemetry::FlushOutcome::NotNeeded | telemetry::FlushOutcome::Flushed => {}
                    telemetry::FlushOutcome::Failed(error_kind) => {
                        eprintln!("periodic telemetry flush failed: {error_kind:?}");
                    }
                }
                telemetry_window_at = now_inst;
                next_telemetry_at = now_inst + Duration::from_secs(1);
            }
            if handout_enabled {
                external_arcs.retain(|(_, arc)| arc.expires_at > now_s);
            }

            let stale_estimated_acks: Vec<(f64, f64)> = pending_launch_acks
                .iter()
                .filter_map(|(angle, speed, sent_at, estimated)| {
                    (*estimated
                        && now_inst.saturating_duration_since(*sent_at)
                            > Duration::from_millis(800))
                    .then_some((*angle, *speed))
                })
                .collect();
            for (angle, speed) in stale_estimated_acks {
                if let Some(ack_pos) = pending_launch_acks.iter().position(|ack| {
                    ack.3 && (ack.0 - angle).abs() <= 1e-6 && (ack.1 - speed).abs() <= 1e-6
                }) {
                    pending_launch_acks.remove(ack_pos);
                }
                if let Some(history_pos) = shot_history.iter().position(|record| {
                    record.server_shot_id.is_none()
                        && (record.angle - angle).abs() <= 1e-6
                        && (record.speed - speed).abs() <= 1e-6
                }) {
                    let stale = shot_history.remove(history_pos).unwrap();
                    launch_times.remove(&stale.seq);
                    if let Some(target_pid) = stale.target_pid {
                        if !shot_history
                            .iter()
                            .any(|record| record.target_pid == Some(target_pid))
                        {
                            in_flight_targets.remove(&target_pid);
                        }
                    }
                }
                energy_synced = false;
                started = false;
                waiting_for_energy = true;
                energy_retry_at = Some(now_inst);
                logger.log("estimated-energy shot was not acknowledged within 0.8s; requesting an energy resync");
            }
            pending_launch_acks.retain(|(_, _, sent_at, estimated)| {
                now_inst.saturating_duration_since(*sent_at)
                    <= if *estimated {
                        Duration::from_millis(800)
                    } else {
                        Duration::from_secs(12)
                    }
            });
            awaiting_launch_ack = !pending_launch_acks.is_empty();
            let expired_launches: Vec<u64> = launch_times
                .iter()
                .filter_map(|(&seq, &sent_at)| {
                    (now_inst.saturating_duration_since(sent_at).as_secs_f64() > 12.0)
                        .then_some(seq)
                })
                .collect();
            for seq in expired_launches {
                if let Some(sent_at) = launch_times.remove(&seq) {
                    logger.log(&format!(
                    "shot in flight timed out after {:.1}s without server completion; unlocking",
                    now_inst.saturating_duration_since(sent_at).as_secs_f64()
                ));
                    if let Some(pos) = shot_history.iter().position(|record| record.seq == seq) {
                        let timed_out = shot_history.remove(pos).unwrap();
                        if !(informed && options.mode != "search" && !options.hidden_planner)
                            || timed_out.plan.learned_field
                        {
                            feedback.record_crashed_shot(
                                timed_out.origin,
                                timed_out.speed,
                                timed_out.angle,
                            );
                        }
                        if let Some(ack_pos) = pending_launch_acks.iter().position(|ack| {
                            (ack.0 - timed_out.angle).abs() <= 1e-6
                                && (ack.1 - timed_out.speed).abs() <= 1e-6
                        }) {
                            pending_launch_acks.remove(ack_pos);
                        }
                        clear_own_ring_slot(
                            &mut own_ring_slots,
                            own_ring_cursor,
                            timed_out.server_shot_id,
                            timed_out.server_round_id,
                            timed_out.angle,
                            timed_out.speed,
                        );
                        live_own_shots = live_own_shots.saturating_sub(1);
                        if let Some(tpid) = timed_out.target_pid {
                            if !shot_history.iter().any(|r| r.target_pid == Some(tpid)) {
                                in_flight_targets.remove(&tpid);
                            }
                        }
                        if expired_shot_history.len() >= 16 {
                            expired_shot_history.pop_front();
                        }
                        expired_shot_history.push_back(timed_out);
                    }
                }
            }
            awaiting_launch_ack = !pending_launch_acks.is_empty();
            if hidden_pipeline {
                started = awaiting_launch_ack;
            }
            if !hidden_pipeline && started {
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
                        awaiting_launch_ack = !pending_launch_acks.is_empty();
                    }
                }
            }

            if deferred_send.is_some() && !has_pending_data(&connection)? {
                let mut ds = deferred_send.take().unwrap();
                let now_d_inst = Instant::now();
                let now_d = mono_secs(now_d_inst);
                prune_own_ring_slots(&mut own_ring_slots, now_d);
                let deferred_ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16].is_some();
                let doomed_now: HashSet<u32> = external_shots
                    .locks(now_d)
                    .into_iter()
                    .map(|l| l.player_id)
                    .collect();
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
                let stalled_below_10_now =
                    energy_stalled_below_10.is_some_and(|(since, _)| now_d - since >= 2.5);
                let mut stale_hidden_plan = !ds.use_planets
                    && ds.plan.learned_field
                    && gravity.planet_version != ds.gravity_version;
                if stale_hidden_plan {
                    let p_vals: Vec<Point> = players.values().copied().collect();
                    let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                    let live_obstacles = gravity.obstacles(&p_vals, &s_vals);
                    let live_enemies: Vec<(f64, f64)> = players
                        .iter()
                        .filter_map(|(&pid, &point)| {
                            (Some(pid) != own_id).then_some((point.x, point.y))
                        })
                        .collect();
                    let enforce_deferred_speed_10 = ds.context.min_slingshots == 0
                        && gravity.paths_seen >= 4
                        && !stalled_below_10_now;
                    let mut wire_candidate = ds.plan.clone();
                    wire_candidate.angle = ds.wire_angle;
                    wire_candidate.speed = ds.wire_speed;
                    wire_candidate.learned_field = true;
                    let min_speed =
                        hidden_wire_min_speed(&wire_candidate, enforce_deferred_speed_10);
                    let mut wire_context = WireValidationContext {
                        origin: ds.origin,
                        enemies: live_enemies,
                        gravity: &mut gravity,
                        obstacles: live_obstacles.clone(),
                        min_slingshots: ds.context.min_slingshots,
                        min_speed,
                        observations: Vec::new(),
                    };
                    let choice = validate_hidden_wire_plan(
                        &wire_candidate,
                        &wire_candidate,
                        &mut wire_context,
                        &[],
                    );
                    let exact_wire_hit = choice.verified_hit
                        && wire_angle_4dp(choice.plan.angle) == ds.wire_angle
                        && (choice.plan.speed - ds.wire_speed).abs() <= 1e-6
                        && choice.evaluations.iter().any(|evaluation| {
                            wire_angle_4dp(evaluation.angle) == ds.wire_angle && evaluation.hit()
                        });
                    let engaged_retry = !ds.use_planets
                        && ds.aiming_mode == "engaged"
                        && ds.context.min_slingshots == 0
                        && engaged_wire_plan_plausible(
                            &wire_candidate,
                            feedback.best_outcome_for(&ShotKey::for_plan(&ds.context, &ds.plan)),
                            &mut wire_context,
                        );
                    let live_target_matches = ds.target_pid.is_none_or(|target_pid| {
                        players.get(&target_pid).is_some_and(|target| {
                            (target.x - choice.plan.target.x).hypot(target.y - choice.plan.target.y)
                                <= PLAYER_RADIUS
                        })
                    });
                    stale_hidden_plan = !(exact_wire_hit || engaged_retry) || !live_target_matches;
                    if !stale_hidden_plan {
                        ds.obstacles = live_obstacles;
                        ds.gravity_version = gravity.planet_version;
                    }
                }
                let slow_hidden_plan = !ds.use_planets
                    && ds.context.min_slingshots == 0
                    && gravity.paths_seen >= 4
                    && !stalled_below_10_now;
                let slow_hidden_plan = slow_hidden_plan
                    && !hidden_speed_allowed(
                        ds.wire_speed,
                        ds.plan.learned_field,
                        true,
                        ds.plan.flight_frames,
                        true,
                    );
                let peer_claim_invalid = if ds.use_planets && ds.target_pid.is_some() {
                    let active_peer_exists = peer_last_primary_shot
                        .values()
                        .any(|&shot_at| now_d - shot_at <= 20.0);
                    if active_peer_exists && (live_own_shots > 0 || !shot_history.is_empty()) {
                        let enemies: Vec<(u32, Point)> = players
                            .iter()
                            .filter(|(pid, _)| {
                                Some(**pid) != own_id && !awaiting_respawn.contains_key(pid)
                            })
                            .map(|(&pid, &point)| (pid, point))
                            .collect();
                        let active_flights = external_shots.active(now_d);
                        let (own_assigned_now, peer_assigned_now) = own_id.map_or_else(
                            || (HashSet::new(), HashSet::new()),
                            |oid| {
                                compute_contender_deconfliction(
                                    oid,
                                    &players,
                                    &awaiting_respawn,
                                    &enemies,
                                    &active_flights,
                                    options.min_slingshots,
                                    effective_max_shots,
                                )
                            },
                        );
                        ds.target_pid.is_some_and(|target| {
                            peer_assigned_now.contains(&target)
                                && !own_assigned_now.contains(&target)
                        })
                    } else {
                        false
                    }
                } else {
                    false
                };
                let still_valid = !intermission_suspected
                    && !round_boundary_pending
                    && !own_imminent_now
                    && !enemy_respawn_now
                    && (if !loopback {
                        energy_estimator.conservative_estimate(now_d_inst)
                    } else {
                        _last_known_energy
                    }) >= ds.wire_speed
                    && !deferred_ring_guard
                    && !stale_hidden_plan
                    && !slow_hidden_plan
                    && !peer_claim_invalid
                    && if hidden_pipeline {
                        shot_history.len() < effective_max_shots
                            && live_own_shots < effective_max_shots
                            && live_own_shots < 14
                    } else {
                        shot_history.is_empty() && live_own_shots == 0
                    }
                    && !awaiting_launch_ack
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
                    let remaining_interval = last_shot_sent_at
                        .map(|sent_at| min_shot_interval - sent_at.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    let needed_wait = remaining_interval
                        .max(limiter.wait_time_for_bytes(ds_payload.len(), CRITICAL_RESERVE));
                    if needed_wait > 0.0 {
                        deferred_send = Some(ds);
                        let _ = wait_readable_or_timeout(
                            &connection,
                            Duration::from_secs_f64(needed_wait),
                        )?;
                        continue;
                    }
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
                        let other_pts: Vec<Point> =
                            other_pids.iter().map(|pid| players[pid]).collect();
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
                                            move_generations
                                                .get(&actual_vpid)
                                                .copied()
                                                .unwrap_or(0),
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
                        seq: ds.local_seq,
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
                    launch_times.insert(ds.local_seq, now_d_inst);
                    feedback.record_shot(ds.context.origin, ds.wire_angle, ds.wire_speed);
                    limiter.send(ds_payload.as_bytes(), CRITICAL_RESERVE, false)?;
                    spawn_zone_experiment.note_shot_sent();
                    energy_estimator.record_spend(ds.wire_speed, Instant::now());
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
                        (server_round_id > 0).then_some(server_round_id),
                        round_epoch,
                    );
                    last_sent_speed = Some(ds.wire_speed);
                    last_shot_sent_at = Some(Instant::now());
                    launch_number += 1;
                    started = true;
                    pending_launch_acks.push_back((
                        ds.wire_angle,
                        ds.wire_speed,
                        now_d_inst,
                        ds.energy_estimated,
                    ));
                    awaiting_launch_ack = true;
                    shot_started_at = Some(Instant::now());
                    active_shot = Some((ds.plan.angle, ds.plan.speed));
                    pending_context = None;
                    waiting_for_energy = false;
                    energy_retry_at = None;
                    local_plan_retry_at = None;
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

            let estimated_ack_timeout = pending_launch_acks
                .iter()
                .filter(|ack| ack.3)
                .map(|ack| {
                    (ack.2 + Duration::from_millis(800)).saturating_duration_since(Instant::now())
                })
                .min();
            if (energy_request_pending || waiting_for_energy || estimated_ack_timeout.is_some())
                && deferred_send.is_none()
                && !intermission_suspected
            {
                let now_wait = Instant::now();
                let mut timeout = energy_retry_at
                    .map(|t| t.saturating_duration_since(now_wait))
                    .into_iter()
                    .chain(estimated_ack_timeout)
                    .min()
                    .unwrap_or(Duration::ZERO);
                if !loopback && energy_synced && !energy_request_pending {
                    let local_timeout = local_plan_retry_at
                        .map(|t| t.saturating_duration_since(now_wait))
                        .unwrap_or(Duration::ZERO);
                    timeout = timeout.min(local_timeout);
                }
                let readable = wait_readable_or_timeout(&connection, timeout)?;
                if !readable {
                    let now_poll = Instant::now();
                    let retry_delay =
                        energy_poll_delay(loopback, energy_estimator.estimate(now_poll));
                    let budget_allows = poll_budget_allows(
                        limiter.effective_rate(),
                        limiter.remaining_byte_budget(),
                    );
                    let cooldown_elapsed =
                        energy_poll_cooldown_elapsed(last_energy_poll_at, now_poll, retry_delay);
                    if loopback {
                        if !budget_allows {
                            fire_debug.note("poll_budget");
                            energy_retry_at = Some(now_poll + retry_delay);
                            waiting_for_energy = true;
                            continue;
                        }
                        if !cooldown_elapsed {
                            energy_retry_at = Some(next_energy_poll_at(
                                last_energy_poll_at,
                                now_poll,
                                retry_delay,
                            ));
                            waiting_for_energy = true;
                            continue;
                        }
                        limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                        last_energy_poll_at = Some(now_poll);
                        energy_request_pending = true;
                        waiting_for_energy = false;
                        energy_retry_at = Some(now_poll + retry_delay);
                        continue;
                    }

                    if cooldown_elapsed && budget_allows {
                        limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                        last_energy_poll_at = Some(now_poll);
                        energy_request_pending = true;
                        waiting_for_energy = false;
                        energy_retry_at = Some(now_poll + retry_delay);
                        continue;
                    }

                    let now_s = mono_secs(now_poll);
                    let ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16].is_some();
                    let at_concurrency_cap = shot_history.len() >= effective_max_shots
                        || live_own_shots >= effective_max_shots;
                    let locally_unengaged = players.iter().any(|(&pid, _)| {
                        Some(pid) != own_id
                            && !awaiting_respawn.contains_key(&pid)
                            && !in_flight_targets.get(&pid).is_some_and(|lock| {
                                lock.0 == move_generations.get(&pid).copied().unwrap_or(0)
                            })
                            && !(informed
                                && options.mode != "search"
                                && external_shots
                                    .locks(now_s)
                                    .iter()
                                    .any(|lock| lock.player_id == pid))
                    });
                    let local_guards_pass = (locally_unengaged
                        || spawn_zone_experiment.wants_self_kill_now())
                        && !energy_request_pending
                        && deferred_send.is_none()
                        && !intermission_suspected
                        && !round_boundary_pending
                        && !at_concurrency_cap
                        && !awaiting_launch_ack
                        && !ring_guard;
                    if local_guards_pass
                        && energy_synced
                        && local_plan_retry_at.is_none_or(|retry_at| now_poll >= retry_at)
                    {
                        pending_plan_energy =
                            Some((energy_estimator.conservative_estimate(now_poll), true));
                        waiting_for_energy = false;
                        energy_retry_at = None;
                        continue;
                    }
                    if !budget_allows {
                        fire_debug.note("poll_budget");
                    }
                    energy_retry_at = Some(if !cooldown_elapsed {
                        next_energy_poll_at(last_energy_poll_at, now_poll, retry_delay)
                    } else {
                        now_poll + retry_delay
                    });
                    waiting_for_energy = true;
                    continue;
                }
            }

            let mut planning_energy_source = None;
            let msg = if let Some(source) = pending_plan_energy.take() {
                if let Some(player_id) = own_id {
                    planning_energy_source = Some(source);
                    ServerMessage::OwnEnergy {
                        player_id,
                        energy: source.0,
                    }
                } else {
                    read_server_message(&mut connection, protocol_version)?
                }
            } else {
                read_server_message(&mut connection, protocol_version)?
            };
            let is_player_pos = matches!(msg, ServerMessage::PlayerPos { .. });
            let is_compare_planets =
                options.compare_real_planets && matches!(&msg, ServerMessage::Planets(_));
            if !is_player_pos && !is_compare_planets {
                position_changes.clear();
                position_reset_done = false;
            }

            match msg {
                ServerMessage::OwnId(pid) => {
                    own_id = Some(pid);
                }
                ServerMessage::PlayerLeave(pid) => {
                    invalidate_player_target(pid, &mut move_generations, &mut in_flight_targets);
                    pending_volley.retain(|v| v.target_pid != Some(pid));
                    peer_last_primary_shot.remove(&pid);
                    if let Some(departed) = players.remove(&pid) {
                        external_shots.player_moved(pid, departed, mono_secs(Instant::now()));
                    }
                    player_alive_since.remove(&pid);
                    player_energy_est.remove(&pid);
                    incoming_to_enemies.retain(|(_, epid, _, _)| *epid != pid);
                    hidden_incoming_threats.retain(|threat| threat.target_pid != pid);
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
                    if Some(player_id) == own_id {
                        local_plan_retry_at = None;
                    }
                    let previous = players.get(&player_id).copied();
                    let moved_or_respawned = previous
                        .is_some_and(|prev| (prev.x - position.x).hypot(prev.y - position.y) > 1.0)
                        || (previous.is_none() && !players.is_empty());
                    if moved_or_respawned {
                        hidden_incoming_threats.retain(|threat| threat.target_pid != player_id);
                    }
                    let now_p = mono_secs(Instant::now());
                    let own_spawned_here = Some(player_id) == own_id
                        && match previous {
                            None => true,
                            Some(prev) => (prev.x - position.x).hypot(prev.y - position.y) > 1.0,
                        };
                    if own_spawned_here {
                        spawn_zone_experiment.on_spawn(
                            round_epoch,
                            server_round_id,
                            position,
                            now_p,
                        );
                    }
                    if previous.is_none() {
                        player_alive_since.insert(player_id, now_p);
                        player_energy_est.insert(player_id, 20.0);
                    }
                    if let Some(prev) = previous {
                        if (prev.x - position.x).hypot(prev.y - position.y) > 1.0 {
                            if Some(player_id) != own_id {
                                pending_volley.retain(|v| v.target_pid != Some(player_id));
                            }
                            player_alive_since.insert(player_id, now_p);
                            player_energy_est.insert(player_id, 20.0);
                            if handout_enabled {
                                external_arcs.retain(|(_, arc)| arc.shooter_pid != player_id);
                                if Some(player_id) == own_id {
                                    pending_drop_probe = None;
                                }
                            }
                            position_changes.insert(player_id, position);
                            let new_gen =
                                move_generations.get(&player_id).copied().unwrap_or(0) + 1;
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
                                energy_estimator.reset(20.0, Instant::now());
                                energy_synced = true;
                                local_plan_retry_at = None;
                                pending_plan_energy = None;
                                if loopback {
                                    last_energy_poll_at = None;
                                }
                                energy_stalled_below_10 = None;
                                started = false;
                                active_shot = None;
                                active_attempt = None;
                                pending_context = None;
                                energy_request_pending = false;
                                waiting_for_energy = false;
                                energy_retry_at = None;
                                awaiting_launch_ack = false;
                                pending_launch_acks.clear();
                                intermission_suspected = false;
                                deferred_send = None;
                                pending_volley.clear();
                                peer_last_primary_shot.clear();
                                live_own_shots = 0;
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
                        hidden_incoming_threats.clear();
                        comparison_truth_planets.clear();
                        comparison_truth_fresh = false;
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
                        expired_shot_history.clear();
                        awaiting_respawn.clear();
                        pending_launch_acks.clear();
                        awaiting_launch_ack = false;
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
                        pending_volley.clear();
                        peer_last_primary_shot.clear();
                        sim_launches.clear();
                        last_shotfin_at = Instant::now();
                        let now_rst = mono_secs(last_shotfin_at);
                        player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                        player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                        pending_context = None;
                        energy_request_pending = false;
                        waiting_for_energy = false;
                        energy_retry_at = None;
                        incoming_to_own.clear();
                        incoming_to_enemies.clear();
                        traces_seen = 0;
                        launches_seen = 0;
                        position_reset_done = true;
                        own_ring_slots = vec![None; 16];
                        own_ring_cursor = 0;
                        _last_known_energy = 20.0;
                        energy_estimator.reset(20.0, Instant::now());
                        energy_synced = true;
                        local_plan_retry_at = None;
                        pending_plan_energy = None;
                        energy_stalled_below_10 = None;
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
                                (
                                    "event".to_string(),
                                    JsonValue::Str("round_reset_audit".to_string()),
                                ),
                                (
                                    "reset".to_string(),
                                    JsonValue::Int(reset_audit_count as i64),
                                ),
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
                            logger.log(&format!(
                                "layout reset trigger: [{}]",
                                sorted_changes.join(", ")
                            ));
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
                            sorted.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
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
                            let victim_pts: Vec<Point> =
                                victims.iter().map(|pid| players[pid]).collect();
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
                                        && !incoming_to_own
                                            .iter()
                                            .any(|(s, _, _)| *s == flight.signal)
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
                                    let elapsed_now =
                                        ((now_respawn - flight.started) * hz).max(0.0);
                                    let rem_frames = (hit_frame - elapsed_now).max(0.0);
                                    let delay = rem_frames / eff_hz;
                                    let pad = if is_debris_flight { 0.6 } else { 1.8 };
                                    if !options.hidden_planner
                                        && !is_debris_flight
                                        && !incoming_to_enemies.iter().any(|(s, pid, _, _)| {
                                            *s == flight.signal && *pid == vpid
                                        })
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
                    let is_own_self_kill = Some(player_id) == own_id
                        && spawn_zone_experiment.is_active_self_kill(angle, speed);
                    let is_debris = shot_id == Some(0)
                        || (shot_id.is_none() && speed > 0.0 && speed < 4.5 && !is_own_self_kill);
                    if round_id.is_some_and(|rid| server_round_id > 0 && rid != server_round_id) {
                        continue;
                    }
                    let now_b_inst = Instant::now();
                    let now_b = mono_secs(now_b_inst);
                    if !is_debris && speed >= 5.0 && Some(player_id) != own_id {
                        peer_last_primary_shot.insert(player_id, now_b);
                    }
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
                    if (!live_informed_cfg || options.hidden_planner)
                        && Some(player_id) != own_id
                        && !is_debris
                        && speed >= 4.5
                        && gravity.paths_seen >= 4
                    {
                        if let Some(f) = flight {
                            let player_positions: Vec<Point> = players.values().copied().collect();
                            let spawn_positions: Vec<Point> =
                                spawn_points.iter().copied().collect();
                            let blind_obstacles =
                                gravity.obstacles(&player_positions, &spawn_positions);
                            let candidates: Vec<(u32, Point)> = players
                                .iter()
                                .filter(|&(&pid, _)| Some(pid) != own_id && pid != player_id)
                                .map(|(&pid, &point)| (pid, point))
                                .collect();
                            if let Some(threat) = incoming::predict_hidden_incoming_threat(
                                f.origin,
                                f.signal,
                                f.started,
                                &mut gravity,
                                &blind_obstacles,
                                &candidates,
                            ) {
                                if !hidden_incoming_threats.iter().any(|existing| {
                                    existing.signal == threat.signal
                                        && existing.target_pid == threat.target_pid
                                }) {
                                    hidden_incoming_threats.push(threat);
                                }
                            }
                        }
                    }
                    if !is_debris && speed > 0.0 {
                        let s_key = SimLaunchKey::new(
                            round_epoch,
                            player_id,
                            (angle * 100.0).round() as i64,
                            (speed * 10000.0).round() as i64,
                        );
                        sim_launches.record_launch(s_key, now_b_inst);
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
                        if let Some(evicted_slot) = own_ring_slots[own_ring_cursor].take() {
                            let ev_idx = if let Some(evicted_id) = evicted_slot.shot_id {
                                shot_history.iter().position(|record| {
                                    record.server_shot_id == Some(evicted_id)
                                        && record.server_round_id == evicted_slot.round_id
                                })
                            } else {
                                shot_history.iter().position(|record| {
                                    (record.angle - evicted_slot.angle).abs() <= 1e-2
                                        && (record.speed - evicted_slot.speed).abs() <= 1e-4
                                })
                            };
                            if let Some(ev_idx) = ev_idx {
                                let evicted = shot_history.remove(ev_idx).unwrap();
                                launch_times.remove(&evicted.seq);
                                if let Some(pos) = pending_launch_acks.iter().position(|p| {
                                    (p.0 - evicted.angle).abs() <= 1e-6
                                        && (p.1 - evicted.speed).abs() <= 1e-6
                                }) {
                                    pending_launch_acks.remove(pos);
                                }
                                awaiting_launch_ack = !pending_launch_acks.is_empty();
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
                            sorted.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            sorted[sorted.len() / 2].max(12.0)
                        } else {
                            20.0
                        };
                        let ring_shot_id = shot_id.filter(|&id| id > 0);
                        own_ring_slots[own_ring_cursor] = if is_own_self_kill
                            || (is_debris && effective_self_kill_mode.is_enabled())
                        {
                            // Debris and self-kill shots advance the server ring cursor (handled above),
                            // but overwriting them later does not censor a primary combat shot.
                            None
                        } else if is_debris {
                            Some(OwnRingSlot {
                                angle,
                                speed,
                                expiry: now_b + 120.0 / sim_hz_est + 2.0,
                                shot_id: ring_shot_id,
                                round_id,
                            })
                        } else if speed >= 5.0 {
                            Some(OwnRingSlot {
                                angle,
                                speed,
                                expiry: now_b + 2000.0 / sim_hz_est + 5.0,
                                shot_id: ring_shot_id,
                                round_id,
                            })
                        } else {
                            None
                        };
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
                    if Some(player_id) == own_id && (speed >= 5.0 || is_own_self_kill) {
                        local_plan_retry_at = None;
                        if loopback {
                            last_energy_poll_at = None;
                        }
                        if !is_own_self_kill {
                            live_own_shots += 1;
                        }
                        fire_debug.note("shot_fired");
                        println!("shot accepted: speed={speed:.1}, angle={angle:.2}°");
                        let _ = io::stdout().flush();
                        if let Some(pos) = pending_launch_acks.iter().position(|ack| {
                            (ack.0 - angle).abs() <= 1e-4 && (ack.1 - speed).abs() <= 1e-4
                        }) {
                            pending_launch_acks.remove(pos);
                            started = false;
                            awaiting_launch_ack = !pending_launch_acks.is_empty();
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
                            let (target_index, miss_dist, flight_frames) =
                                simulate_live_shot_with_acc(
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
                                    if !options.hidden_planner
                                        && (!is_debris || flight_frames <= 160.0)
                                    {
                                        incoming_to_own.push((f.signal, now_b, flight_frames));
                                    }
                                } else {
                                    let hz = if sim_hz_samples.len() >= 2 {
                                        let mut sorted: Vec<f64> =
                                            sim_hz_samples.iter().copied().collect();
                                        sorted.sort_by(|a, b| {
                                            a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                                        });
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
                                        incoming_to_enemies.push((
                                            f.signal,
                                            cand,
                                            now_b,
                                            flight_frames,
                                        ));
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
                    let is_own_self_kill = Some(player_id) == own_id
                        && spawn_zone_experiment.is_active_self_kill(angle, speed);
                    let is_debris = shot_id == Some(0)
                        || (shot_id.is_none() && speed > 0.0 && speed < 4.5 && !is_own_self_kill);
                    let stale_round =
                        round_id.is_some_and(|sr| server_round_id > 0 && sr != server_round_id);
                    if stale_round {
                        continue;
                    }
                    let now_f_inst = Instant::now();
                    let now_f = mono_secs(now_f_inst);
                    if Some(player_id) == own_id {
                        local_plan_retry_at = None;
                    }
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
                            if let Some(idx) = incoming_to_own
                                .iter()
                                .position(|(sig, _, _)| *sig == ff.signal)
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
                    if !stale_round && !hidden_incoming_threats.is_empty() {
                        let finished_signal = finished_flight.map(|flight| flight.signal);
                        hidden_incoming_threats.retain(|threat| {
                            if let Some(signal) = finished_signal {
                                threat.signal != signal
                            } else {
                                !(threat.signal.shooter == player_id
                                    && ((!is_debris
                                        && shot_id.is_some()
                                        && threat.signal.shot_id == shot_id
                                        && threat.signal.round_id == round_id)
                                        || ((threat.signal.angle - angle).abs() <= 1e-2
                                            && (threat.signal.speed - speed).abs() <= 1e-4)))
                            }
                        });
                    }
                    if !stale_round && Some(player_id) == own_id {
                        clear_own_ring_slot(
                            &mut own_ring_slots,
                            own_ring_cursor,
                            shot_id.filter(|&id| id > 0),
                            round_id,
                            angle,
                            speed,
                        );
                    }
                    last_shotfin_at = now_f_inst;
                    intermission_suspected = false;
                    if !stale_round
                        && Some(player_id) == own_id
                        && speed >= 5.0
                        && !is_own_self_kill
                        && live_own_shots > 0
                    {
                        let history_matches = if shot_id.is_some() {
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
                        let expired_matches = if shot_id.is_some() {
                            expired_shot_history.iter().any(|r| {
                                r.server_shot_id == shot_id && r.server_round_id == round_id
                            })
                        } else {
                            !path.is_empty()
                                && matching_shot_index(
                                    expired_shot_history.make_contiguous(),
                                    angle,
                                    speed,
                                    path[0],
                                )
                                .is_some()
                        };
                        let matches_current = if live_informed_cfg && !options.hidden_planner {
                            history_matches
                        } else {
                            history_matches || !expired_matches
                        };
                        if matches_current {
                            live_own_shots -= 1;
                            if path.is_empty() {
                                if let Some(finished) = take_finished_shot_record(
                                    &mut shot_history,
                                    shot_id.filter(|&id| id > 0),
                                    round_id,
                                    angle,
                                    speed,
                                ) {
                                    launch_times.remove(&finished.seq);
                                }
                            }
                        }
                    }
                    if !is_debris && !stale_round && speed > 0.0 {
                        let s_key = SimLaunchKey::new(
                            round_epoch,
                            player_id,
                            (angle * 100.0).round() as i64,
                            (speed * 10000.0).round() as i64,
                        );
                        if let Some(elapsed) = sim_launches.record_finish(s_key, now_f_inst) {
                            let elapsed_sim = elapsed.as_secs_f64();
                            if record_shot_fin_hz_samples(
                                path.len(),
                                elapsed_sim,
                                &mut sim_hz_samples,
                                &mut rate_hz_samples,
                                &mut rate_hz_median,
                            ) {
                                limiter.update_adaptive_rate(&rate_hz_median);
                                if let Some(hz_out) = observed_sim_hz {
                                    if let Some((_, median_hz)) = rate_hz_median.get() {
                                        hz_out.store(median_hz.to_bits(), Ordering::Relaxed);
                                    }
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
                            .map(|p| {
                                JsonValue::Array(vec![JsonValue::Float(p.x), JsonValue::Float(p.y)])
                            })
                            .collect();
                        let obj = JsonValue::Object(vec![
                            (
                                "timestamp".to_string(),
                                JsonValue::Float(mono_secs(Instant::now())),
                            ),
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
                    if let Some(&endpoint) = path.last() {
                        let now_ep = mono_secs(Instant::now());
                        for (&hit_pid, &hit_pos) in &players {
                            if (hit_pid != player_id || Some(hit_pid) == own_id)
                                && (endpoint.x - hit_pos.x).hypot(endpoint.y - hit_pos.y)
                                    <= PLAYER_RADIUS
                            {
                                awaiting_respawn.insert(hit_pid, now_ep + 0.5);
                            }
                        }
                    }
                    let hidden_layout = !informed || options.mode == "search";
                    let learned =
                        if hidden_layout && !stale_round && (!is_debris || path.len() >= 5) {
                            let contact_positions =
                                external_shots.contact_positions(&player_snapshot, now_f);
                            let possible_hit = path.last().is_some_and(|end| {
                                contact_positions
                                    .iter()
                                    .any(|p| (end.x - p.x).hypot(end.y - p.y) <= 8.0)
                            });
                            if is_debris {
                                gravity.observe_path_with_primary(
                                    &path[1..],
                                    &player_snapshot,
                                    None,
                                    None,
                                    possible_hit,
                                    false,
                                )
                            } else {
                                gravity.observe_path_with_primary(
                                    &path,
                                    &player_snapshot,
                                    Some(angle),
                                    Some(speed),
                                    possible_hit,
                                    true,
                                )
                            }
                        } else {
                            0
                        };
                    traces_seen += 1;
                    if options.compare_real_planets
                        && !comparison_truth_planets.is_empty()
                        && hidden_layout
                        && (traces_seen.is_multiple_of(10) || traces_seen == 1)
                    {
                        let regions = gravity.planet_regions_readonly(&[], &[]);
                        let mut report = compare_planets(&regions, &comparison_truth_planets, 35.0);
                        report.mean_acc_rel_err = Some(compare_field_acceleration_with_regions(
                            &gravity,
                            &regions,
                            &comparison_truth_planets,
                        ));
                        println!("{}", report.summary_line());
                        if replay_capture {
                            let mut report_json = report.to_json();
                            if let JsonValue::Object(ref mut fields) = report_json {
                                fields.push((
                                    "round_id".to_string(),
                                    (server_round_id > 0)
                                        .then_some(server_round_id)
                                        .map_or(JsonValue::Null, |round| {
                                            JsonValue::Int(round as i64)
                                        }),
                                ));
                                fields.push((
                                    "round_epoch".to_string(),
                                    JsonValue::Int(round_epoch as i64),
                                ));
                            }
                            println!("NW_PLANET_COMPARE {}", report_json.to_compact_string());
                        }
                        if let Some(ref viz) = visualizer {
                            viz.update_planet_comparison(&report, &regions);
                        }
                    }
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

                    let mut matched_attempt: Option<(AimContext, ShotPlan, Option<u32>, usize)> =
                        None;
                    let mut matched_target_moved = false;
                    let mut from_expired = false;
                    if Some(player_id) == own_id
                        && (!shot_history.is_empty() || !expired_shot_history.is_empty())
                        && !path.is_empty()
                        && !is_debris
                        && !stale_round
                    {
                        let history_index = if shot_id.is_some() {
                            shot_history.iter().position(|r| {
                                r.server_shot_id == shot_id && r.server_round_id == round_id
                            })
                        } else {
                            matching_shot_index(
                                shot_history.make_contiguous(),
                                angle,
                                speed,
                                path[0],
                            )
                        };
                        if let Some(idx) = history_index {
                            let rec = shot_history.remove(idx).unwrap();
                            launch_times.remove(&rec.seq);
                            matched_target_moved = rec.target_moved;
                            matched_attempt = Some((
                                rec.context,
                                rec.plan,
                                rec.target_pid,
                                rec.target_generation,
                            ));
                        } else if !path.is_empty() {
                            let expired_index = if shot_id.is_some() {
                                expired_shot_history.iter().position(|r| {
                                    r.server_shot_id == shot_id && r.server_round_id == round_id
                                })
                            } else {
                                matching_shot_index(
                                    expired_shot_history.make_contiguous(),
                                    angle,
                                    speed,
                                    path[0],
                                )
                            };
                            if let Some(idx) = expired_index {
                                let rec = expired_shot_history.remove(idx).unwrap();
                                matched_target_moved = rec.target_moved;
                                matched_attempt = Some((
                                    rec.context,
                                    rec.plan,
                                    rec.target_pid,
                                    rec.target_generation,
                                ));
                                from_expired = true;
                            }
                        }
                    }
                    if Some(player_id) == own_id {
                        if let Some((ref context, ref plan, target_pid, target_generation)) =
                            matched_attempt
                        {
                            let mut is_hit = false;
                            let mut crash_evidence = None;
                            let mut observed_dist: Option<f64> = None;
                            if let Some(oid) = own_id {
                                let current_target =
                                    target_pid.and_then(|pid| players.get(&pid).copied());
                                let current_origin = players.get(&oid).copied();
                                let generation_changed = target_pid.is_some_and(|pid| {
                                    move_generations.get(&pid).copied().unwrap_or(0)
                                        != target_generation
                                });
                                let mut observed = None;
                                let p_tuples: Vec<Planet> = if informed && options.mode != "search"
                                {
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
                                    if (ct.x - plan.target.x).hypot(ct.y - plan.target.y)
                                        <= PLAYER_RADIUS
                                        && (co.x - context.origin.x).hypot(co.y - context.origin.y)
                                            <= PLAYER_RADIUS
                                        && !matched_target_moved
                                        && !generation_changed
                                    {
                                        observed =
                                            feedback.observe(context, plan, &path, &p_tuples);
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
                                            let (_, reason) = evaluate_miss(
                                                &ShotKey::for_plan(context, plan),
                                                &path,
                                            );
                                            logger.log(&format!(
                                                "own-shot feedback rejected: {reason}"
                                            ));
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
                                            let reason = if (ct.x - plan.target.x)
                                                .hypot(ct.y - plan.target.y)
                                                > PLAYER_RADIUS
                                            {
                                                "target moved away from planned point".to_string()
                                            } else if (co.x - context.origin.x)
                                                .hypot(co.y - context.origin.y)
                                                > PLAYER_RADIUS
                                            {
                                                "own origin moved during flight".to_string()
                                            } else {
                                                format!(
                                                "target moved during flight (generation {} vs launch {target_generation})",
                                                target_pid
                                                    .and_then(|pid| move_generations.get(&pid).copied())
                                                    .unwrap_or(0)
                                            )
                                            };
                                            logger.log(&format!(
                                                "own-shot feedback gate rejected: {reason}"
                                            ));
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
                                        } else if target_pid
                                            .is_some_and(|pid| !players.contains_key(&pid))
                                        {
                                            "target report disappeared during flight"
                                        } else {
                                            "own position report disappeared during flight"
                                        };
                                        logger.log(&format!(
                                            "own-shot feedback gate rejected: {reason}"
                                        ));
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
                                } else if observed
                                    .as_ref()
                                    .is_some_and(|o| o.distance <= PLAYER_RADIUS)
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
                                            if !from_expired {
                                                in_flight_targets.remove(&tpid);
                                            }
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
                                            if !from_expired {
                                                in_flight_targets.remove(&tpid);
                                            }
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
                                        last_aimed_target = None;
                                        crash_evidence = if informed && options.mode != "search" {
                                            classify_visual_planet_contact(
                                                end,
                                                VisualPlanetGeometry::Visible(&planets),
                                            )
                                        } else {
                                            let regions = gravity.planet_regions(&[], &[]);
                                            classify_visual_planet_contact(
                                                end,
                                                VisualPlanetGeometry::Hidden(&regions),
                                            )
                                        };
                                    }
                                }

                                if let Some(ref viz) = visualizer {
                                    viz.record_shot_with_evidence(
                                        shot_number,
                                        context,
                                        plan,
                                        &path,
                                        observed_dist,
                                        is_hit,
                                        crash_evidence,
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
                    let energy = planning_energy_source
                        .filter(|(_, from_estimate)| *from_estimate)
                        .map_or(energy, |(estimated_energy, _)| estimated_energy);
                    let from_estimate = planning_energy_source.is_some_and(|(_, source)| source);
                    if Some(player_id) == own_id {
                        _last_known_energy = energy;
                        if from_estimate {
                            local_plan_retry_at = Some(Instant::now() + Duration::from_millis(80));
                        } else {
                            energy_synced = true;
                            local_plan_retry_at = None;
                            energy_estimator.observe(energy, Instant::now());
                            telemetry_energy = Some(energy);
                            energy_stalled_below_10 = update_energy_stall_below_10(
                                energy_stalled_below_10,
                                mono_secs(Instant::now()),
                                energy,
                            );
                        }
                    }
                    if Some(player_id) == own_id
                        && (energy_request_pending || planning_energy_source.is_some())
                        && deferred_send.is_none()
                        && !intermission_suspected
                    {
                        energy_request_pending = false;
                        if !from_estimate {
                            energy_synced = true;
                        }
                        local_plan_retry_at = Some(Instant::now() + Duration::from_millis(80));
                        let now_m = mono_secs(Instant::now());
                        prune_own_ring_slots(&mut own_ring_slots, now_m);
                        if round_boundary_pending
                            || intermission_suspected
                            || own_ring_slots[(own_ring_cursor + 1) % 16].is_some()
                        {
                            fire_debug.note("energy_gate_busy");
                            waiting_for_energy = true;
                            energy_retry_at = Some(Instant::now() + Duration::from_secs_f64(0.08));
                            continue;
                        }
                        let stalled_below_10 =
                            energy_stalled_below_10.is_some_and(|(since, _)| now_m - since >= 2.5);
                        let enforce_speed_10 = options.min_slingshots == 0
                            && gravity.paths_seen >= 4
                            && !stalled_below_10;
                        let active_peer_exists =
                            peer_last_primary_shot.values().any(|&t| now_m - t <= 20.0);
                        let live_informed_cfg =
                            informed && options.mode != "search" && !options.hidden_planner;
                        let at_concurrency_cap = shot_history.len() >= effective_max_shots
                            || live_own_shots >= effective_max_shots;
                        if at_concurrency_cap
                            || awaiting_launch_ack
                            || (!hidden_pipeline
                                && (!shot_history.is_empty() || live_own_shots > 0 || started))
                        {
                            fire_debug.note(if at_concurrency_cap {
                                "concurrency_cap"
                            } else {
                                "await_ack"
                            });
                            waiting_for_energy = false;
                            pending_context = None;
                            continue;
                        }
                        if live_informed_cfg
                            && own_death_imminent(now_m, &incoming_to_own, &sim_hz_samples)
                        {
                            waiting_for_energy = true;
                            pending_context = None;
                            energy_retry_at = Some(Instant::now() + Duration::from_secs_f64(0.10));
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
                            energy_retry_at = Some(Instant::now() + Duration::from_secs_f64(0.08));
                            continue;
                        }
                        in_flight_targets
                            .retain(|pid, lock| lock.1 > now_m && players.contains_key(pid));
                        awaiting_respawn.retain(|_, exp| *exp > now_m);
                        let doomed_by_external: HashSet<u32> = external_shots
                            .locks(now_m)
                            .into_iter()
                            .map(|l| l.player_id)
                            .collect();
                        let live_informed = informed && options.mode != "search";
                        let use_planets =
                            informed && options.mode != "search" && !options.hidden_planner;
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
                        let mut current_enemy_pids: HashSet<u32> =
                            current_enemies.iter().map(|(pid, _)| *pid).collect();
                        let mut blocked_enemy_pts: Vec<Point> = players
                            .iter()
                            .filter(|&(&pid, _)| {
                                Some(pid) != own_id && !current_enemy_pids.contains(&pid)
                            })
                            .map(|(_, &pt)| pt)
                            .collect();
                        let (own_assigned, peer_assigned) =
                            if live_informed_cfg && own_id.is_some() && !current_enemies.is_empty()
                            {
                                let active_now = external_shots.active(now_m);
                                compute_contender_deconfliction(
                                    own_id.unwrap(),
                                    &players,
                                    &awaiting_respawn,
                                    &current_enemies,
                                    &active_now,
                                    options.min_slingshots,
                                    effective_max_shots,
                                )
                            } else {
                                (HashSet::new(), HashSet::new())
                            };

                        let planning_started = Instant::now();
                        let mut dispatched_queued_shot = false;
                        if use_planets || !handout_first {
                            while let Some(mut volley_shot) = pending_volley.pop_front() {
                                let Some(target_pid) = volley_shot.target_pid else {
                                    continue;
                                };
                                if use_planets
                                    && !own_assigned.contains(&target_pid)
                                    && peer_assigned.contains(&target_pid)
                                    && (active_peer_exists
                                        || current_enemies
                                            .iter()
                                            .any(|(pid, _)| !peer_assigned.contains(pid)))
                                {
                                    continue;
                                }
                                let generation =
                                    move_generations.get(&target_pid).copied().unwrap_or(0);
                                let valid = volley_shot.epoch == round_epoch
                                    && volley_shot.use_planets == use_planets
                                    && own_id.is_some_and(|oid| {
                                        players.get(&oid) == Some(&volley_shot.origin)
                                    })
                                    && volley_shot.wire_speed <= _last_known_energy
                                    && current_enemy_pids.contains(&target_pid)
                                    && players.contains_key(&target_pid)
                                    && generation == volley_shot.generation
                                    && !awaiting_respawn.contains_key(&target_pid)
                                    && !in_flight_targets
                                        .get(&target_pid)
                                        .is_some_and(|lock| lock.0 == generation)
                                    && !(volley_shot.use_planets
                                        && doomed_by_external.contains(&target_pid))
                                    && !shot_history.iter().any(|record| {
                                        record.angle == volley_shot.wire_angle
                                            && record.speed == volley_shot.wire_speed
                                            && record.origin == volley_shot.context.origin
                                    })
                                    && !pending_volley.iter().any(|queued| {
                                        queued.wire_angle == volley_shot.wire_angle
                                            && queued.wire_speed == volley_shot.wire_speed
                                            && queued.origin == volley_shot.context.origin
                                    });
                                if !valid {
                                    continue;
                                }
                                if volley_shot.use_planets
                                    && !live_shot_still_hits_target(
                                        volley_shot.context.origin,
                                        volley_shot.wire_angle,
                                        volley_shot.wire_speed,
                                        volley_shot.target_pid,
                                        own_id,
                                        &planets,
                                        &players,
                                    )
                                {
                                    continue;
                                }
                                volley_shot.energy = energy;
                                volley_shot.planning_ms = 0.0;
                                volley_shot.total_aim_ms =
                                    planning_started.elapsed().as_secs_f64() * 1000.0;
                                let (speed_text, _) = format_speed_value(volley_shot.wire_speed);
                                let angle_text = format!("{:.4}", volley_shot.wire_angle);
                                let payload_len = if last_sent_speed
                                    .is_none_or(|prev| (volley_shot.wire_speed - prev).abs() > 1e-6)
                                {
                                    speed_text.len() + angle_text.len() + 4
                                } else {
                                    angle_text.len() + 1
                                };
                                let remaining_interval = last_shot_sent_at
                                    .map(|prev| min_shot_interval - prev.elapsed().as_secs_f64())
                                    .unwrap_or(0.0);
                                let needed_wait = remaining_interval.max(
                                    limiter.wait_time_for_bytes(payload_len, CRITICAL_RESERVE),
                                );
                                if needed_wait > 0.0 {
                                    let became_readable = wait_readable_or_timeout(
                                        &connection,
                                        Duration::from_secs_f64(needed_wait),
                                    )?;
                                    deferred_send = Some(volley_shot);
                                    waiting_for_energy = false;
                                    energy_retry_at = None;
                                    if became_readable {
                                        continue;
                                    }
                                    dispatched_queued_shot = true;
                                    break;
                                }
                                deferred_send = Some(volley_shot);
                                waiting_for_energy = false;
                                energy_retry_at = None;
                                dispatched_queued_shot = true;
                                break;
                            }
                        }
                        if dispatched_queued_shot {
                            continue;
                        }

                        if let Some(origin) = own_id.and_then(|oid| players.get(&oid).copied()) {
                            let nearest_enemy_dist = players
                                .iter()
                                .filter(|(&pid, _)| Some(pid) != own_id)
                                .map(|(_, &pt)| origin.dist(pt))
                                .fold(f64::INFINITY, f64::min);
                            // Self-kill consumes slot (cursor + 1) and dying spawns 10 debris into
                            // slots (cursor + 2)..=(cursor + 11). Refuse if any live primary shot
                            // occupies those 11 slots so self-kill never censors our own lethal shot.
                            let debris_would_evict_primary = (1..=11).any(|offset| {
                                own_ring_slots[(own_ring_cursor + offset) % 16].is_some()
                            });
                            // On rate-limited remote connections, only spend extra bytes on a
                            // self-kill when the outgoing token bucket has ample combat headroom.
                            let byte_budget_allows_self_kill = limiter.effective_rate() <= 0.0
                                || limiter.remaining_byte_budget() >= CRITICAL_RESERVE + 140.0;
                            if byte_budget_allows_self_kill
                                && spawn_zone_experiment.self_kill_eligible(
                                    nearest_enemy_dist,
                                    debris_would_evict_primary,
                                )
                            {
                                if planets.is_empty() {
                                    spawn_zone_experiment
                                        .mark_self_kill_no_plan(now_m, "no_planets");
                                } else {
                                    let others: Vec<Point> = players
                                        .iter()
                                        .filter(|(&pid, _)| Some(pid) != own_id)
                                        .map(|(_, &pt)| pt)
                                        .collect();
                                    match spawn_zone_experiment.get_or_compute_self_kill_plan(
                                        || {
                                            crate::self_kill::find_self_kill_plan(
                                                origin, &planets, &others, 20.0,
                                            )
                                        },
                                    ) {
                                        Some(plan) if plan.speed <= energy + 1e-9 => {
                                            let wire_ang = wire_angle_4dp(plan.angle);
                                            let (speed_text, wire_spd) =
                                                format_speed_value(plan.speed);
                                            let angle_text = format!("{:.4}", wire_ang);
                                            let payload = if last_sent_speed
                                                .is_none_or(|prev| (wire_spd - prev).abs() > 1e-6)
                                            {
                                                format!("v {speed_text}\n{angle_text}\n")
                                            } else {
                                                format!("{angle_text}\n")
                                            };
                                            let remaining_interval = last_shot_sent_at
                                                .map(|sent_at| {
                                                    min_shot_interval
                                                        - sent_at.elapsed().as_secs_f64()
                                                })
                                                .unwrap_or(0.0);
                                            let needed_wait = remaining_interval.max(
                                                limiter.wait_time_for_bytes(
                                                    payload.len(),
                                                    CRITICAL_RESERVE,
                                                ),
                                            );
                                            let should_defer = needed_wait > 0.0
                                                || (has_pending_data(&connection)?
                                                    && spawn_zone_experiment.try_defer_self_kill());
                                            if should_defer {
                                                if needed_wait > 0.0 {
                                                    let _ = wait_readable_or_timeout(
                                                        &connection,
                                                        Duration::from_secs_f64(needed_wait),
                                                    )?;
                                                }
                                                waiting_for_energy = true;
                                                energy_retry_at = Some(
                                                    Instant::now() + Duration::from_millis(20),
                                                );
                                                continue;
                                            }
                                            let now_send_inst = Instant::now();
                                            let now_send = mono_secs(now_send_inst);
                                            let ff = if plan.flight_frames > 0.0 {
                                                plan.flight_frames
                                            } else {
                                                20.0
                                            };
                                            limiter.send(
                                                payload.as_bytes(),
                                                CRITICAL_RESERVE,
                                                false,
                                            )?;
                                            energy_estimator.record_spend(wire_spd, Instant::now());
                                            last_sent_speed = Some(wire_spd);
                                            last_shot_sent_at = Some(Instant::now());
                                            launch_number += 1;
                                            started = true;
                                            awaiting_launch_ack = true;
                                            pending_launch_acks.push_back((
                                                wire_ang,
                                                wire_spd,
                                                now_send_inst,
                                                from_estimate,
                                            ));
                                            shot_started_at = Some(Instant::now());
                                            active_shot = Some((wire_ang, wire_spd));
                                            pending_context = None;
                                            waiting_for_energy = false;
                                            energy_retry_at = None;
                                            local_plan_retry_at = None;
                                            pending_plan_energy = None;
                                            spawn_zone_experiment.mark_self_kill_launched(
                                                now_send, wire_ang, wire_spd, ff,
                                            );
                                            println!(
                                                "spawn-zone self-kill: launching angle {wire_ang:.4} speed {wire_spd:.2} (flight {ff:.1} frames)"
                                            );
                                            let _ = io::stdout().flush();
                                            continue;
                                        }
                                        Some(_) => {
                                            // Cached plan exists but current energy is temporarily below its
                                            // low speed (e.g., right after firing a high-speed combat shot).
                                            // Retry shortly when no enemies are free, otherwise fall through.
                                            if current_enemies.is_empty() {
                                                waiting_for_energy = true;
                                                energy_retry_at = Some(
                                                    Instant::now() + Duration::from_millis(80),
                                                );
                                                continue;
                                            }
                                        }
                                        None => {
                                            spawn_zone_experiment
                                                .mark_self_kill_no_plan(now_m, "no_trajectory");
                                        }
                                    }
                                }
                            }
                        }

                        if use_planets
                            && active_peer_exists
                            && (live_own_shots > 0 || !shot_history.is_empty())
                        {
                            let excluded: Vec<(u32, Point)> = current_enemies
                                .iter()
                                .copied()
                                .filter(|(pid, _)| {
                                    peer_assigned.contains(pid) && !own_assigned.contains(pid)
                                })
                                .collect();
                            for (pid, point) in excluded {
                                current_enemy_pids.remove(&pid);
                                blocked_enemy_pts.push(point);
                            }
                            current_enemies.retain(|(pid, _)| {
                                !peer_assigned.contains(pid) || own_assigned.contains(pid)
                            });
                            if current_enemies.is_empty() {
                                fire_debug.note("no_unclaimed_enemies");
                                waiting_for_energy = true;
                                pending_context = None;
                                energy_retry_at =
                                    Some(Instant::now() + Duration::from_secs_f64(0.08));
                                continue;
                            }
                        }

                        if own_id.is_none_or(|oid| !players.contains_key(&oid))
                            || current_enemies.is_empty()
                        {
                            waiting_for_energy = false;
                            pending_context = None;
                        } else {
                            let own_pt = players[&own_id.unwrap()];
                            let race_hints = if use_planets {
                                vec![None; current_enemies.len()]
                            } else {
                                let mut samples: Vec<f64> =
                                    sim_hz_samples.iter().copied().collect();
                                samples.sort_by(f64::total_cmp);
                                let median_hz = match samples.len() {
                                    0 => 45.0,
                                    count if count % 2 == 1 => samples[count / 2],
                                    count => (samples[count / 2 - 1] + samples[count / 2]) * 0.5,
                                };
                                let sim_hz = median_hz.clamp(15.0, 60.0);
                                incoming::prune_hidden_threats(
                                    &mut hidden_incoming_threats,
                                    now_m,
                                    sim_hz,
                                );
                                let high_support_planets = gravity
                                    .planet_regions(&[], &[])
                                    .iter()
                                    .filter(|region| region.hits >= 2)
                                    .count();
                                current_enemies
                                    .iter()
                                    .map(|(pid, _)| {
                                        incoming::best_target_race_hint(
                                            &hidden_incoming_threats,
                                            *pid,
                                            now_m,
                                            sim_hz,
                                            high_support_planets,
                                        )
                                    })
                                    .collect()
                            };
                            let enemy_weights: Vec<f64> = current_enemies
                                .iter()
                                .enumerate()
                                .map(|(index, (pid, point))| {
                                    let alive_s = (now_m
                                        - player_alive_since.get(pid).copied().unwrap_or(now_m))
                                    .max(0.0);
                                    let est_e = player_energy_est.get(pid).copied().unwrap_or(20.0);
                                    let peer_adj = if own_assigned.contains(pid) {
                                        60.0
                                    } else if peer_assigned.contains(pid) {
                                        -60.0
                                    } else {
                                        0.0
                                    };
                                    let incoming_soft_penalty = if use_planets {
                                        0.0
                                    } else {
                                        let min_own_ff =
                                            own_pt.dist(*point) / energy.clamp(10.0, 25.0);
                                        0.5 * incoming::incoming_race_penalty(
                                            race_hints[index],
                                            min_own_ff,
                                        )
                                    };
                                    (alive_s * 0.25).min(5.0) + (est_e * 0.02).min(2.0) + peer_adj
                                        - incoming_soft_penalty
                                })
                                .collect();
                            let mut ctx = AimContext::new(
                                own_pt,
                                current_enemies.iter().map(|&(_, p)| p).collect(),
                                launch_number,
                                options.min_slingshots,
                            );
                            ctx.enemy_weights = enemy_weights;
                            ctx.enemy_incoming = race_hints;
                            ctx.competitive_pressure = !use_planets && active_peer_exists;
                            ctx.blocked_enemies = blocked_enemy_pts;
                            pending_context = Some(ctx);
                        }

                        if let Some(ctx) = pending_context.clone() {
                            let handout_planning =
                                handout_active(selected_handout_mode, use_planets);
                            let mut engaged = false;
                            let mut obstacles: Vec<(f64, f64, f64)> = Vec::new();
                            let mut plan: Option<ShotPlan> = None;
                            let mut extra_plans: Vec<ShotPlan> = Vec::new();

                            if handout_planning && handout_first {
                                let p_vals: Vec<Point> = players.values().copied().collect();
                                let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                                obstacles = gravity.obstacles(&p_vals, &s_vals);
                                let p_tuples: Vec<Planet> = if informed && options.mode != "search"
                                {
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
                                plan = empirical_plan(
                                    &mut feedback,
                                    &ctx,
                                    energy,
                                    if enforce_speed_10 { 10.0 } else { 0.0 },
                                    &obstacles,
                                    &mut gravity,
                                );
                                if plan.is_none() {
                                    plan =
                                        reverse_trace_candidates(&reverse_data).into_iter().next();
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
                            let mut prevalidated_choice: Option<WirePlanChoice> = None;
                            let mut all_targets_wire_unverified = false;
                            let mut used_stall_probe = false;
                            let collect_alternates = hidden_acc;
                            let mut aiming_mode: &'static str;
                            let volley_budget = effective_max_shots
                                .saturating_sub(live_own_shots.max(shot_history.len()));

                            if handout_first && plan.is_some() {
                                aiming_mode = "handout";
                            } else if use_planets {
                                let mut volley = choose_informed_multishot(
                                    &ctx,
                                    &planets,
                                    energy,
                                    volley_budget,
                                    None,
                                    &[],
                                    None,
                                );
                                if !volley.is_empty() {
                                    plan = Some(volley.remove(0));
                                    extra_plans = volley;
                                }
                                aiming_mode = "informed";
                            } else {
                                let p_vals: Vec<Point> = players.values().copied().collect();
                                let s_vals: Vec<Point> = spawn_points.iter().copied().collect();
                                obstacles = gravity.obstacles(&p_vals, &s_vals);
                                let (mut eng_plan, wait_for_engaged_speed) = feedback
                                    .engagement_plan(
                                        &ctx,
                                        energy,
                                        ENERGY_RESERVE,
                                        if enforce_speed_10 { 10.0 } else { 0.0 },
                                        Some(&mut gravity),
                                        &obstacles,
                                    );
                                let t_in_f = eng_plan.as_ref().is_some_and(|ep| {
                                    players.iter().any(|(&pid, &pt)| {
                                        (pt.x - ep.target.x).hypot(pt.y - ep.target.y)
                                            <= PLAYER_RADIUS
                                            && in_flight_targets.get(&pid).is_some_and(|l| {
                                                l.0 == move_generations
                                                    .get(&pid)
                                                    .copied()
                                                    .unwrap_or(0)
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
                                        if enforce_speed_10 && ek.speed < 10.0 {
                                            return false;
                                        }
                                        let best_opt = feedback.best_outcomes().get(&ek);
                                        let cap = if best_opt
                                            .is_some_and(|b| !b.shortfall && b.distance <= 12.0)
                                        {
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
                                    let exh_limit =
                                        if ctx.min_slingshots > 0 { 55.0 } else { 28.0 };
                                    let exhausted: HashSet<(Point, u64)> = feedback
                                        .best_outcomes()
                                        .iter()
                                        .filter(|(k, b)| {
                                            k.origin == ctx.origin
                                                && (b.distance > exh_limit
                                                    || feedback.is_engagement_stalled(
                                                        k,
                                                        ctx.min_slingshots,
                                                    ))
                                        })
                                        .map(|(k, _)| {
                                            (k.target, crate::protocol::canon_f64_bits(k.speed))
                                        })
                                        .collect();
                                    let crashed_angles = feedback.crashed_for_origin(ctx.origin);
                                    let recent_trajs = feedback.recent_trajectories();
                                    let mut volley = if gravity.paths_seen < 4
                                        || handout_enabled
                                        || !hidden_pipeline
                                        || ctx.min_slingshots > 0
                                    {
                                        choose_hidden_multishot(
                                            &ctx,
                                            &mut gravity,
                                            energy,
                                            volley_budget,
                                            &obstacles,
                                            last_target_pt,
                                            &exhausted,
                                            &crashed_angles,
                                            &recent_trajs,
                                            collect_alternates.then_some(&mut alternate_plans),
                                        )
                                    } else if energy < HIDDEN_CHEAP_VERIFIED_MIN_SPEED {
                                        // No learned shot is affordable. Avoid spawning empty
                                        // searches and cooling down targets before we recharge.
                                        Vec::new()
                                    } else {
                                        let stamp = HiddenSearchStamp {
                                            epoch: round_epoch,
                                            gravity_version: gravity.planet_version,
                                            origin: ctx.origin,
                                        };
                                        let current_speed_tier =
                                            max_affordable_speed_tier(energy, &ctx);
                                        wire_unverified_cache.sync(stamp);
                                        let now = Instant::now();
                                        if hidden_search_epoch != round_epoch {
                                            hidden_search_epoch = round_epoch;
                                            hidden_search_recent.clear();
                                            last_unverified_probe_at = None;
                                        }
                                        hidden_search_recent.retain(|_, (until, tier)| {
                                            *until > now && *tier >= current_speed_tier
                                        });
                                        let targets: Vec<_> = current_enemies
                                            .iter()
                                            .map(|&(id, position)| {
                                                (
                                                    id,
                                                    position,
                                                    move_generations.get(&id).copied().unwrap_or(0),
                                                )
                                            })
                                            .collect();
                                        hidden_search_ready.retain(|result| {
                                            hidden_search_result_can_revalidate(
                                                result, stamp, &targets,
                                            ) && !wire_unverified_cache.is_suppressed(
                                                (
                                                    result.target_id,
                                                    result.target,
                                                    result.target_generation,
                                                ),
                                                current_speed_tier,
                                            )
                                        });
                                        while let Some(index) = hidden_search_jobs
                                            .iter()
                                            .position(|(_, job)| job.is_finished())
                                        {
                                            let (_queued_key, job) =
                                                hidden_search_jobs.swap_remove(index);
                                            if let Some(result) =
                                                report_hidden_search_join(&logger, job.join())
                                            {
                                                let target_key = (
                                                    result.target_id,
                                                    result.target,
                                                    result.target_generation,
                                                );
                                                if !hidden_search_result_can_revalidate(
                                                    &result, stamp, &targets,
                                                ) {
                                                    logger.log("hidden search completed: outcome=stale_candidate");
                                                } else if result.plans.is_empty() {
                                                    hidden_search_recent.insert(
                                                        target_key,
                                                        (
                                                            now + Duration::from_millis(750),
                                                            result.speed_tier,
                                                        ),
                                                    );
                                                    logger.log("hidden search completed: outcome=no_candidate");
                                                } else if wire_unverified_cache
                                                    .is_suppressed(target_key, current_speed_tier)
                                                {
                                                    logger.log("hidden search completed: outcome=wire_unverified_suppressed");
                                                } else {
                                                    logger.log(&format!("hidden search completed; candidate cached: gravity_current={}", result.stamp.gravity_version == stamp.gravity_version));
                                                    cached_volley::retain_target(
                                                        &mut hidden_search_ready,
                                                        result,
                                                    );
                                                }
                                            }
                                        }
                                        let mut ranked_targets: Vec<(usize, Point)> =
                                            ctx.enemies.iter().copied().enumerate().collect();
                                        ranked_targets.sort_by(|(a_index, a), (b_index, b)| {
                                            let rank = |index: usize, target: Point| {
                                                ctx.enemy_weights.get(index).copied().unwrap_or(0.0)
                                                    - 0.015 * ctx.origin.dist(target)
                                            };
                                            rank(*b_index, *b).total_cmp(&rank(*a_index, *a))
                                        });
                                        let mut quick_opener: Option<(
                                            Point,
                                            ShotPlan,
                                            WirePlanChoice,
                                        )> = None;
                                        if cached_volley::should_try_quick(
                                            &hidden_search_ready,
                                            &ctx,
                                            energy,
                                        ) {
                                            if let Some(quick_plan) = choose_hidden_quick_opener(
                                                &ctx,
                                                &mut gravity,
                                                energy,
                                                &obstacles,
                                                &exhausted,
                                                &crashed_angles,
                                            ) {
                                                let choice = validate_hidden_candidate(
                                                    &ctx,
                                                    &quick_plan,
                                                    false,
                                                    false,
                                                    enforce_speed_10,
                                                    &mut feedback,
                                                    &mut gravity,
                                                    &obstacles,
                                                    &[],
                                                );
                                                if choice.verified_hit {
                                                    quick_opener = Some((
                                                        choice.plan.target,
                                                        choice.plan.clone(),
                                                        choice,
                                                    ));
                                                } else {
                                                    logger.log(&format!(
                                                      "deferred unverified quick hidden opener: {}; target=({:.1},{:.1}) speed={:.2} angle={:.4}",
                                                      choice.reason.as_str(),
                                                      choice.plan.target.x,
                                                      choice.plan.target.y,
                                                      choice.plan.speed,
                                                      choice.plan.angle,
                                                  ));
                                                    if choice.plan.learned_field {
                                                        if let Some(target_key) =
                                                            matching_target_key(
                                                                choice.plan.target,
                                                                &targets,
                                                            )
                                                        {
                                                            wire_unverified_cache.record(
                                                                stamp,
                                                                target_key,
                                                                current_speed_tier,
                                                            );
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let ready_value = |result: &HiddenSearchResult,
                                                         plan: &ShotPlan,
                                                         remaining: f64,
                                                         followup: bool| {
                                          let weight = current_enemies.iter()
                                             .position(|&(id, _)| id == result.target_id)
                                             .and_then(|index| ctx.enemy_weights.get(index))
                                             .copied()
                                             .unwrap_or_default();
                                          let flight = if plan.flight_frames > 0.0 {
                                              plan.flight_frames
                                          } else {
                                              ctx.origin.dist(result.target) / plan.speed
                                          };
                                           let incoming = current_enemies
                                              .iter()
                                              .position(|&(id, _)| id == result.target_id)
                                              .and_then(|index| ctx.enemy_incoming.get(index))
                                               .copied()
                                               .flatten();
                                           let race_penalty = incoming::incoming_race_penalty(incoming, flight);
                                           if followup && incoming.is_some() && race_penalty > 0.0 {
                                               return f64::NEG_INFINITY;
                                           }
                                           if !followup && plan.speed < 15.0 {
                                               if let Some(fast_flight) = result
                                                   .plans
                                                   .iter()
                                                   .filter(|candidate| {
                                                       candidate.speed >= 15.0
                                                           && candidate.speed <= remaining
                                                   })
                                                   .map(|candidate| candidate.flight_frames)
                                                   .filter(|candidate_flight| candidate_flight.is_finite())
                                                   .min_by(f64::total_cmp)
                                               {
                                                   let loses_race = ctx.competitive_pressure
                                                       || incoming.is_some_and(|hint| {
                                                           incoming::incoming_race_penalty(
                                                               Some(hint),
                                                               flight,
                                                           ) > 0.0
                                                       });
                                                   if should_keep_fast_opener(
                                                       remaining,
                                                       loses_race,
                                                       flight,
                                                       fast_flight,
                                                   ) {
                                                       return f64::NEG_INFINITY;
                                                   }
                                               }
                                           }
                                           let flight_penalty = if ctx.min_slingshots == 0 {
                                               hidden_flight_penalty(flight)
                                          } else {
                                              0.06 * flight
                                          };
                                           weight
                                               - flight_penalty
                                               - race_penalty
                                               - speed_cost_weight(
                                                   remaining,
                                                   ctx.enemies.len(),
                                                   followup,
                                               ) * plan.speed
                                        };
                                        let mut selected_volley: Vec<ShotPlan> = Vec::new();
                                        let quick_target =
                                            quick_opener.as_ref().map(|(point, _, _)| *point);
                                        if let Some((_, plan, choice)) = quick_opener {
                                            selected_volley.push(plan);
                                            prevalidated_choice = Some(choice);
                                        }
                                        let ready_choices = if selected_volley.is_empty() {
                                            cached_volley::select(
                                                &mut hidden_search_ready,
                                                cached_volley::VolleyBudget {
                                                    slots: volley_budget
                                                        .saturating_sub(pending_volley.len()),
                                                    energy: energy
                                                        - pending_volley
                                                            .iter()
                                                            .map(|shot| shot.wire_speed)
                                                            .sum::<f64>(),
                                                },
                                                ready_value,
                                                |result, lead_plan| {
                                                    hidden_search_recent.insert(
                                                        (
                                                            result.target_id,
                                                            result.target,
                                                            result.target_generation,
                                                        ),
                                                        (
                                                            now + Duration::from_millis(750),
                                                            result.speed_tier,
                                                        ),
                                                    );
                                                    let choice = validate_hidden_candidate(
                                                        &ctx,
                                                        lead_plan,
                                                        false,
                                                        false,
                                                        enforce_speed_10,
                                                        &mut feedback,
                                                        &mut gravity,
                                                        &obstacles,
                                                        &result.alternate_plans,
                                                    );
                                                    if !choice.plan.learned_field
                                                        || choice.verified_hit
                                                    {
                                                        return Some(choice);
                                                    }
                                                    logger.log(&format!(
                                             "deferred unverified cached hidden plan: {}; target=({:.1},{:.1}) speed={:.2} angle={:.4}",
                                             choice.reason.as_str(),
                                             choice.plan.target.x,
                                             choice.plan.target.y,
                                             choice.plan.speed,
                                             choice.plan.angle,
                                         ));
                                                    if result.stamp.gravity_version
                                                        == stamp.gravity_version
                                                    {
                                                        wire_unverified_cache.record(
                                                            stamp,
                                                            (
                                                                result.target_id,
                                                                result.target,
                                                                result.target_generation,
                                                            ),
                                                            current_speed_tier,
                                                        );
                                                    }
                                                    None
                                                },
                                            )
                                        } else {
                                            Vec::new()
                                        };
                                        let mut choices = ready_choices.into_iter();
                                        if let Some((result, choice)) = choices.next() {
                                            alternate_plans = result.alternate_plans;
                                            selected_volley.push(choice.plan.clone());
                                            prevalidated_choice = Some(choice);
                                            selected_volley
                                                .extend(choices.map(|(_, choice)| choice.plan));
                                        }
                                        let search_job_limit =
                                            (crate::thread_pool::global_pool().num_threads() / 3)
                                                .clamp(1, 3);
                                        let mut search_snapshot: Option<Arc<GravitySnapshot>> =
                                            None;
                                        for (index, target) in ranked_targets {
                                            if hidden_search_jobs.len() >= search_job_limit {
                                                break;
                                            }
                                            let target_key = targets[index];
                                            if quick_target == Some(target)
                                                || hidden_search_cooldown_applies(
                                                    &hidden_search_recent,
                                                    target_key,
                                                    now,
                                                    current_speed_tier,
                                                )
                                                || wire_unverified_cache.is_suppressed(
                                                    targets[index],
                                                    current_speed_tier,
                                                )
                                                || hidden_search_ready.iter().any(|result| {
                                                    result.target_id == targets[index].0
                                                })
                                                || hidden_search_jobs
                                                    .iter()
                                                    .any(|(pending, _)| *pending == target_key)
                                            {
                                                continue;
                                            }
                                            let (target_id, _, target_generation) = targets[index];
                                            let mut search_context = ctx.clone();
                                            search_context.enemies = vec![target];
                                            search_context.enemy_weights = vec![ctx
                                                .enemy_weights
                                                .get(index)
                                                .copied()
                                                .unwrap_or(0.0)];
                                            search_context.enemy_incoming = vec![ctx
                                                .enemy_incoming
                                                .get(index)
                                                .copied()
                                                .flatten()];
                                            search_context.blocked_enemies =
                                                ctx.blocked_enemies.clone();
                                            let search_gravity = if use_gravity_snapshot {
                                                let snapshot = search_snapshot
                                                    .get_or_insert_with(|| gravity.snapshot());
                                                HiddenSearchGravity::Snapshot(Arc::clone(snapshot))
                                            } else {
                                                HiddenSearchGravity::Cloned(Box::new(
                                                    gravity.clone(),
                                                ))
                                            };
                                            let request = HiddenSearchJobRequest {
                                                stamp,
                                                target,
                                                target_id,
                                                target_generation,
                                                speed_tier: current_speed_tier,
                                                context: search_context,
                                                gravity: search_gravity,
                                                energy,
                                                max_shots: volley_budget.min(1),
                                                obstacles: obstacles.clone(),
                                                engaged_target: last_target_pt,
                                                exhausted: exhausted.clone(),
                                                crashed_angles: crashed_angles.clone(),
                                                recent_trajectories: recent_trajs.clone(),
                                                collect_alternates,
                                            };
                                            hidden_search_jobs.push((
                                                target_key,
                                                thread::spawn(move || {
                                                    execute_hidden_search_job(request).0
                                                }),
                                            ));
                                            logger.log(&format!(
                                              "hidden search queued: target=({:.1},{:.1}) running={} ready={}",
                                              target.x,
                                              target.y,
                                              hidden_search_jobs.len(),
                                              hidden_search_ready.len()
                                          ));
                                        }
                                        if selected_volley.is_empty() {
                                            let max_sync_attempts = targets.len().clamp(1, 4);
                                            for attempt_idx in 0..max_sync_attempts {
                                                let filtered_ctx = filter_aim_context_enemies(
                                                    &ctx,
                                                    &targets,
                                                    &wire_unverified_cache,
                                                    current_speed_tier,
                                                );
                                                if filtered_ctx.enemies.is_empty() {
                                                    break;
                                                }
                                                if attempt_idx == 0 {
                                                    fire_debug.note("background_fallback_direct");
                                                }
                                                let mut sync_alternates = Vec::new();
                                                let sync_volley = choose_hidden_multishot(
                                                    &filtered_ctx,
                                                    &mut gravity,
                                                    energy,
                                                    volley_budget,
                                                    &obstacles,
                                                    last_target_pt,
                                                    &exhausted,
                                                    &crashed_angles,
                                                    &recent_trajs,
                                                    collect_alternates
                                                        .then_some(&mut sync_alternates),
                                                );
                                                let Some(lead_plan) = sync_volley.first() else {
                                                    break;
                                                };
                                                let choice = validate_hidden_candidate(
                                                    &ctx,
                                                    lead_plan,
                                                    false,
                                                    false,
                                                    enforce_speed_10,
                                                    &mut feedback,
                                                    &mut gravity,
                                                    &obstacles,
                                                    &sync_alternates,
                                                );
                                                if !choice.plan.learned_field || choice.verified_hit
                                                {
                                                    alternate_plans = sync_alternates;
                                                    prevalidated_choice = Some(choice);
                                                    selected_volley = sync_volley;
                                                    break;
                                                }
                                                logger.log(&format!(
                                                 "deferred unverified direct hidden plan: {}; target=({:.1},{:.1}) speed={:.2} angle={:.4}",
                                                 choice.reason.as_str(),
                                                 choice.plan.target.x,
                                                 choice.plan.target.y,
                                                 choice.plan.speed,
                                                 choice.plan.angle,
                                             ));
                                                if let Some(target_key) = matching_target_key(
                                                    choice.plan.target,
                                                    &targets,
                                                ) {
                                                    wire_unverified_cache.record(
                                                        stamp,
                                                        target_key,
                                                        current_speed_tier,
                                                    );
                                                } else {
                                                    break;
                                                }
                                            }
                                        }
                                        if selected_volley.is_empty() {
                                            all_targets_wire_unverified = !targets.is_empty()
                                                && targets.iter().all(|&target_key| {
                                                    wire_unverified_cache.is_suppressed(
                                                        target_key,
                                                        current_speed_tier,
                                                    )
                                                });
                                            if should_probe_after_wire_unverified_stall(
                                                all_targets_wire_unverified,
                                                live_own_shots,
                                                shot_history.len(),
                                                energy,
                                                last_unverified_probe_at,
                                                now,
                                            ) {
                                                let probe_speeds: Vec<f64> = [10.0, 15.0]
                                                    .into_iter()
                                                    .filter(|&s| s + ENERGY_RESERVE <= energy)
                                                    .collect();
                                                if !probe_speeds.is_empty() {
                                                    let probe_plan = exploration_shot(
                                                        &ctx,
                                                        &probe_speeds,
                                                        &obstacles,
                                                        &HashSet::new(),
                                                        Some(&mut gravity),
                                                        &crashed_angles,
                                                        &recent_trajs,
                                                        false,
                                                    );
                                                    last_unverified_probe_at = Some(now);
                                                    used_stall_probe = true;
                                                    logger.log(&format!(
                                                     "firing bounded learning probe after all {} targets failed wire verification (speed={:.1}, angle={:.2}°)",
                                                     targets.len(),
                                                     probe_plan.speed,
                                                     probe_plan.angle,
                                                 ));
                                                    selected_volley = vec![probe_plan];
                                                }
                                            }
                                        }
                                        selected_volley
                                    };
                                    if !volley.is_empty() {
                                        plan = Some(volley.remove(0));
                                        extra_plans = volley;
                                    }
                                    if let Some(ref viz) = visualizer {
                                        viz.publish_planner_grid(&gravity);
                                    }
                                    aiming_mode = if plan.as_ref().is_some_and(|p| p.learned_field)
                                    {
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
                                let p_tuples: Vec<Planet> = if informed && options.mode != "search"
                                {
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
                                let mut fallback = empirical_plan(
                                    &mut feedback,
                                    &ctx,
                                    energy,
                                    if enforce_speed_10 { 10.0 } else { 0.0 },
                                    &obstacles,
                                    &mut gravity,
                                );
                                if fallback.is_none() {
                                    fallback =
                                        reverse_trace_candidates(&reverse_data).into_iter().next();
                                }
                                if fallback.is_some() {
                                    plan = fallback;
                                    aiming_mode = "handout";
                                }
                            }

                            let planning_ms = planning_started.elapsed().as_secs_f64() * 1000.0;
                            perf_metrics.record_planning(planning_ms);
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

                            let mut plan = plan;
                            if plan.is_none()
                                && !use_planets
                                && !handout_planning
                                && !engaged
                                && energy < 10.0
                                && energy_stalled_below_10
                                    .is_some_and(|(since, _)| now_m - since >= 2.5)
                            {
                                let stalled_for =
                                    energy_stalled_below_10.map_or(0.0, |(since, _)| now_m - since);
                                let fallback_speeds =
                                    affordable_speed_tiers(energy, ctx.min_slingshots);
                                if !fallback_speeds.is_empty() {
                                    let crashed = feedback.crashed_for_origin(ctx.origin);
                                    let recent = feedback.recent_trajectories();
                                    plan = Some(exploration_shot(
                                        &ctx,
                                        &fallback_speeds,
                                        &obstacles,
                                        &HashSet::new(),
                                        Some(&mut gravity),
                                        &crashed,
                                        &recent,
                                        false,
                                    ));
                                    aiming_mode = "low-energy-fallback";
                                    logger.log(&format!(
                                    "allowing low-energy hidden fallback after {:.1}s stalled below 10 energy",
                                    stalled_for
                                ));
                                }
                            }
                            let Some(mut chosen_plan) = plan else {
                                fire_debug.note(if all_targets_wire_unverified {
                                    "wire_unverified"
                                } else {
                                    "planner_no_candidate"
                                });
                                waiting_for_energy = true;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback {
                                            0.2
                                        } else {
                                            0.75
                                        }),
                                );
                                continue;
                            };

                            let mut primary_wire_verified = false;
                            let target_pid: Option<u32>;
                            if use_planets {
                                target_pid = players
                                    .iter()
                                    .find(|&(&pid, &pt)| {
                                        Some(pid) != own_id
                                            && (pt.x - chosen_plan.target.x)
                                                .hypot(pt.y - chosen_plan.target.y)
                                                <= PLAYER_RADIUS
                                    })
                                    .map(|(&pid, _)| pid);
                            } else {
                                let original_plan = chosen_plan.clone();
                                let choice = if let Some(prevalidated) = prevalidated_choice.take()
                                {
                                    prevalidated
                                } else {
                                    validate_hidden_candidate(
                                        &ctx,
                                        &original_plan,
                                        engaged,
                                        use_planets,
                                        enforce_speed_10,
                                        &mut feedback,
                                        &mut gravity,
                                        &obstacles,
                                        &alternate_plans,
                                    )
                                };
                                primary_wire_verified = choice.verified_hit;
                                chosen_plan = choice.plan.clone();
                                let mut used_exploration_fallback = used_stall_probe;
                                if chosen_plan.learned_field
                                    && !choice.verified_hit
                                    && (gravity.paths_seen < 6 || obstacles.len() < 4)
                                {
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
                                            Some(&mut gravity),
                                            &crashed,
                                            &recent,
                                            false,
                                        );
                                        aiming_mode = "exploration";
                                        used_exploration_fallback = true;
                                    }
                                }
                                if ctx.min_slingshots > 0 {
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
                                        min_speed: hidden_wire_min_speed(
                                            &chosen_plan,
                                            enforce_speed_10,
                                        ),
                                        observations: wire_obs,
                                    };
                                    if !constrained_hidden_shot_safe(
                                        &chosen_plan,
                                        &mut wire_context,
                                    ) {
                                        logger.log("deferred constrained hidden shot with a predicted premature hit");
                                        pending_context = None;
                                        energy_request_pending = false;
                                        waiting_for_energy = true;
                                        energy_retry_at = Some(
                                            Instant::now()
                                                + Duration::from_secs_f64(if loopback {
                                                    0.2
                                                } else {
                                                    0.75
                                                }),
                                        );
                                        continue;
                                    }
                                }
                                if chosen_plan.learned_field && !choice.verified_hit {
                                    if engaged && ctx.min_slingshots == 0 {
                                        feedback.reject_engagement(&ctx);
                                    }
                                    fire_debug.note("wire_unverified");
                                    logger.log(&format!(
                                    "deferred unverified hidden plan: {}; source={aiming_mode} target=({:.1},{:.1}) speed={:.2} angle={:.4}",
                                    choice.reason.as_str(),
                                    chosen_plan.target.x,
                                    chosen_plan.target.y,
                                    chosen_plan.speed,
                                    chosen_plan.angle,
                                ));
                                    pending_context = None;
                                    energy_request_pending = false;
                                    waiting_for_energy = true;
                                    energy_retry_at = Some(
                                        Instant::now()
                                            + Duration::from_secs_f64(if loopback {
                                                0.2
                                            } else {
                                                0.75
                                            }),
                                    );
                                    continue;
                                }
                                choice_reason = Some(
                                    if used_stall_probe {
                                        "exploration_after_wire_unverified_stall"
                                    } else if used_exploration_fallback {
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
                                    logger.log(&format!(
                                        "hidden wire validation: {}",
                                        choice.reason.as_str()
                                    ));
                                }
                                if collect_alternates {
                                    logger.log(&format!(
                                    "hidden accuracy shortlist: collected={} validated={} result={}",
                                    alternate_plans.len(),
                                    alternate_plans.len().min(crate::hidden_wire::MAX_WIRE_ALTERNATES),
                                    choice.reason.as_str()
                                ));
                                }
                                target_pid = players
                                    .iter()
                                    .find(|&(&pid, &pt)| {
                                        Some(pid) != own_id
                                            && (pt.x - chosen_plan.target.x)
                                                .hypot(pt.y - chosen_plan.target.y)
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
                            if !wire_spd.is_finite()
                                || (!use_planets
                                    && ctx.min_slingshots == 0
                                    && !hidden_speed_allowed(
                                        wire_spd,
                                        chosen_plan.learned_field,
                                        primary_wire_verified,
                                        chosen_plan.flight_frames,
                                        enforce_speed_10,
                                    ))
                            {
                                fire_debug.note("speed_gate");
                                waiting_for_energy = true;
                                pending_context = None;
                                energy_request_pending = false;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback {
                                            0.2
                                        } else {
                                            0.75
                                        }),
                                );
                                continue;
                            }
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
                                        logger.log(&format!(
                                            "deferring launch at locked target {tpid}"
                                        ));
                                        pending_context = None;
                                        waiting_for_energy = true;
                                        energy_retry_at = Some(
                                            Instant::now()
                                                + Duration::from_secs_f64(if loopback {
                                                    0.2
                                                } else {
                                                    0.75
                                                }),
                                        );
                                        continue;
                                    }
                                }
                                if shot_history.iter().any(|r| {
                                    r.angle == wire_ang
                                        && r.speed == wire_spd
                                        && r.origin == ctx.origin
                                }) {
                                    logger.log("deferring duplicate outstanding shot tuple aimed at a different target");
                                    pending_context = None;
                                    waiting_for_energy = true;
                                    energy_retry_at = Some(
                                        Instant::now()
                                            + Duration::from_secs_f64(if loopback {
                                                0.2
                                            } else {
                                                0.75
                                            }),
                                    );
                                    continue;
                                }
                            }

                            let mut queued_pids: HashSet<u32> = pending_volley
                                .iter()
                                .filter_map(|queued| queued.target_pid)
                                .collect();
                            if let Some(pid) = target_pid {
                                queued_pids.insert(pid);
                            }
                            let mut used_energy = wire_spd
                                + pending_volley
                                    .iter()
                                    .map(|queued| queued.wire_speed)
                                    .sum::<f64>();
                            for extra_plan in extra_plans
                                .into_iter()
                                .take(volley_budget.saturating_sub(1))
                            {
                                if used_energy + extra_plan.speed > energy {
                                    break;
                                }
                                let Some(extra_target_pid) = current_enemies
                                    .iter()
                                    .find(|(_, point)| {
                                        (point.x - extra_plan.target.x)
                                            .hypot(point.y - extra_plan.target.y)
                                            <= PLAYER_RADIUS
                                    })
                                    .map(|(pid, _)| *pid)
                                else {
                                    continue;
                                };
                                if use_planets
                                    && active_peer_exists
                                    && peer_assigned.contains(&extra_target_pid)
                                    && !own_assigned.contains(&extra_target_pid)
                                {
                                    continue;
                                }
                                if !current_enemy_pids.contains(&extra_target_pid)
                                    || queued_pids.contains(&extra_target_pid)
                                    || in_flight_targets.get(&extra_target_pid).is_some_and(
                                        |lock| {
                                            lock.0
                                                == move_generations
                                                    .get(&extra_target_pid)
                                                    .copied()
                                                    .unwrap_or(0)
                                        },
                                    )
                                    || awaiting_respawn.contains_key(&extra_target_pid)
                                {
                                    continue;
                                }
                                let mut accepted_plan = extra_plan;
                                let mut extra_wire_angle = wire_angle_4dp(accepted_plan.angle);
                                let raw_extra_speed = if accepted_plan.speed > 0.0 {
                                    accepted_plan.speed.max(5.0)
                                } else {
                                    accepted_plan.speed
                                };
                                let (_, extra_wire_speed) = format_speed_value(raw_extra_speed);
                                if extra_wire_speed <= 0.0
                                    || (!use_planets
                                        && enforce_speed_10
                                        && extra_wire_speed
                                            < hidden_wire_min_speed(
                                                &accepted_plan,
                                                enforce_speed_10,
                                            ))
                                    || used_energy + extra_wire_speed > energy
                                {
                                    break;
                                }
                                if use_planets {
                                    let other_pids: Vec<u32> = players
                                        .keys()
                                        .copied()
                                        .filter(|&pid| Some(pid) != own_id)
                                        .collect();
                                    let other_pts: Vec<Point> =
                                        other_pids.iter().map(|pid| players[pid]).collect();
                                    let (hit_index, hit_miss, flight_frames) = simulate_live_shot(
                                        ctx.origin.x,
                                        ctx.origin.y,
                                        extra_wire_angle,
                                        extra_wire_speed,
                                        &planets,
                                        &other_pts,
                                        None,
                                        None,
                                    );
                                    if hit_index < 0
                                        || hit_miss > PLAYER_RADIUS
                                        || other_pids[hit_index as usize] != extra_target_pid
                                    {
                                        continue;
                                    }
                                    accepted_plan.flight_frames = flight_frames;
                                    accepted_plan.target = players[&extra_target_pid];
                                } else if accepted_plan.learned_field {
                                    let corrected = feedback.correct(
                                        &ctx,
                                        &accepted_plan,
                                        &obstacles,
                                        Some(&mut gravity),
                                    );
                                    let mut wire_context = WireValidationContext {
                                        origin: ctx.origin,
                                        enemies: ctx
                                            .enemies
                                            .iter()
                                            .map(|point| (point.x, point.y))
                                            .collect(),
                                        gravity: &mut gravity,
                                        obstacles: obstacles.clone(),
                                        min_slingshots: ctx.min_slingshots,
                                        min_speed: hidden_wire_min_speed(
                                            &accepted_plan,
                                            enforce_speed_10,
                                        ),
                                        observations: feedback.matching_observations(
                                            &ShotKey::for_plan(&ctx, &accepted_plan),
                                            0.6,
                                        ),
                                    };
                                    let choice = validate_hidden_wire_plan(
                                        &accepted_plan,
                                        &corrected,
                                        &mut wire_context,
                                        &[],
                                    );
                                    if !choice.verified_hit {
                                        continue;
                                    }
                                    accepted_plan = choice.plan;
                                    if !hidden_speed_allowed(
                                        accepted_plan.speed,
                                        accepted_plan.learned_field,
                                        choice.verified_hit,
                                        accepted_plan.flight_frames,
                                        enforce_speed_10,
                                    ) {
                                        continue;
                                    }
                                    if (accepted_plan.target.x - players[&extra_target_pid].x)
                                        .hypot(
                                            accepted_plan.target.y - players[&extra_target_pid].y,
                                        )
                                        > PLAYER_RADIUS
                                    {
                                        continue;
                                    }
                                    extra_wire_angle = wire_angle_4dp(accepted_plan.angle);
                                } else {
                                    let crashed = feedback
                                        .crashed_for_origin(ctx.origin)
                                        .iter()
                                        .any(|&(speed, angle)| {
                                            (speed - extra_wire_speed).abs() <= 0.6
                                                && angle_delta_deg(angle, extra_wire_angle).abs()
                                                    <= 2.5
                                        });
                                    if gravity.paths_seen >= 4 || crashed {
                                        continue;
                                    }
                                }
                                let (_, validated_wire_speed) =
                                    format_speed_value(if accepted_plan.speed > 0.0 {
                                        accepted_plan.speed.max(5.0)
                                    } else {
                                        accepted_plan.speed
                                    });
                                if validated_wire_speed <= 0.0
                                    || (!use_planets
                                        && !hidden_speed_allowed(
                                            validated_wire_speed,
                                            accepted_plan.learned_field,
                                            accepted_plan.learned_field
                                                && accepted_plan.flight_frames.is_finite()
                                                && accepted_plan.flight_frames
                                                    <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT,
                                            accepted_plan.flight_frames,
                                            enforce_speed_10,
                                        ))
                                    || used_energy + validated_wire_speed > energy
                                {
                                    break;
                                }
                                let extra_wire_speed = validated_wire_speed;
                                accepted_plan.angle = extra_wire_angle;
                                accepted_plan.speed = extra_wire_speed;
                                accepted_plan.target = players[&extra_target_pid];
                                let mut queued_plan = ShotPlan::new(
                                    extra_wire_angle,
                                    extra_wire_speed,
                                    accepted_plan.learned_field,
                                    accepted_plan.target,
                                );
                                queued_plan.slingshots = accepted_plan.slingshots;
                                queued_plan.flight_frames = accepted_plan.flight_frames;
                                queued_plan.exact_planets = accepted_plan.exact_planets;
                                queued_plan.exact_collision_radii =
                                    accepted_plan.exact_collision_radii;
                                let extra_generation = move_generations
                                    .get(&extra_target_pid)
                                    .copied()
                                    .unwrap_or(0);
                                if shot_history.iter().any(|record| {
                                    record.angle == extra_wire_angle
                                        && record.speed == extra_wire_speed
                                        && record.origin == ctx.origin
                                }) || pending_volley.iter().any(|queued| {
                                    queued.wire_angle == extra_wire_angle
                                        && queued.wire_speed == extra_wire_speed
                                        && queued.origin == ctx.origin
                                }) {
                                    continue;
                                }
                                let local_seq = next_local_shot_seq;
                                next_local_shot_seq = next_local_shot_seq.wrapping_add(1).max(1);
                                pending_volley.push_back(DeferredSend {
                                    epoch: round_epoch,
                                    gravity_version: gravity.planet_version,
                                    local_seq,
                                    origin: ctx.origin,
                                    target_pid: Some(extra_target_pid),
                                    generation: extra_generation,
                                    use_planets,
                                    context: ctx.clone(),
                                    plan: queued_plan,
                                    wire_angle: extra_wire_angle,
                                    wire_speed: extra_wire_speed,
                                    aiming_mode: if use_planets {
                                        "informed"
                                    } else if accepted_plan.learned_field {
                                        "learned-field"
                                    } else {
                                        "exploration"
                                    },
                                    planning_ms,
                                    total_aim_ms: planning_started.elapsed().as_secs_f64() * 1000.0,
                                    energy,
                                    energy_estimated: from_estimate,
                                    obstacles: obstacles.clone(),
                                    choice_reason: Some("multishot_volley".to_string()),
                                    selected_wire_miss: None,
                                });
                                queued_pids.insert(extra_target_pid);
                                used_energy += extra_wire_speed;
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
                            let generation = target_pid
                                .and_then(|pid| move_generations.get(&pid).copied())
                                .unwrap_or(0);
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
                                    ctx.origin, wire_ang, wire_spd, target_pid, own_id, &planets,
                                    &players,
                                )
                            {
                                waiting_for_energy = true;
                                pending_context = None;
                                energy_request_pending = false;
                                energy_retry_at =
                                    Some(Instant::now() + Duration::from_secs_f64(0.04));
                                continue;
                            }

                            let now_gate_inst = Instant::now();
                            let now_gate = mono_secs(now_gate_inst);
                            prune_own_ring_slots(&mut own_ring_slots, now_gate);
                            let ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16].is_some();
                            let stalled_below_10_now = energy_stalled_below_10
                                .is_some_and(|(since, _)| now_gate - since >= 2.5);
                            let enforce_send_speed_10 = !stalled_below_10_now
                                && ctx.min_slingshots == 0
                                && gravity.paths_seen >= 4;
                            let slow_hidden_plan = !use_planets
                                && ctx.min_slingshots == 0
                                && gravity.paths_seen >= 4
                                && !hidden_speed_allowed(
                                    wire_spd,
                                    final_plan.learned_field,
                                    primary_wire_verified,
                                    final_plan.flight_frames,
                                    enforce_send_speed_10,
                                );
                            let peer_claim_invalid = if use_planets && target_pid.is_some() {
                                let active_peer_live = peer_last_primary_shot
                                    .values()
                                    .any(|&shot_at| now_gate - shot_at <= 20.0);
                                if active_peer_live
                                    && (live_own_shots > 0 || !shot_history.is_empty())
                                {
                                    let enemies: Vec<(u32, Point)> = players
                                        .iter()
                                        .filter(|(pid, _)| {
                                            Some(**pid) != own_id
                                                && !awaiting_respawn.contains_key(*pid)
                                        })
                                        .map(|(&pid, &point)| (pid, point))
                                        .collect();
                                    let active_flights = external_shots.active(now_gate);
                                    let (own_now, peers_now) = own_id.map_or_else(
                                        || (HashSet::new(), HashSet::new()),
                                        |oid| {
                                            compute_contender_deconfliction(
                                                oid,
                                                &players,
                                                &awaiting_respawn,
                                                &enemies,
                                                &active_flights,
                                                options.min_slingshots,
                                                effective_max_shots,
                                            )
                                        },
                                    );
                                    target_pid.is_some_and(|pid| {
                                        peers_now.contains(&pid) && !own_now.contains(&pid)
                                    })
                                } else {
                                    false
                                }
                            } else {
                                false
                            };
                            if round_boundary_pending
                                || intermission_suspected
                                || ring_guard
                                || !(_last_known_energy >= wire_spd)
                                || slow_hidden_plan
                                || peer_claim_invalid
                            {
                                fire_debug.note(if round_boundary_pending {
                                    "round_pending"
                                } else if intermission_suspected {
                                    "intermission"
                                } else if ring_guard {
                                    "ring_guard"
                                } else if !(_last_known_energy >= wire_spd) {
                                    "insufficient_energy"
                                } else if slow_hidden_plan {
                                    "slow_hidden_plan"
                                } else {
                                    "peer_claim"
                                });
                                waiting_for_energy = true;
                                pending_context = None;
                                energy_request_pending = false;
                                energy_retry_at = Some(
                                    Instant::now()
                                        + Duration::from_secs_f64(if loopback {
                                            0.2
                                        } else {
                                            0.75
                                        }),
                                );
                                continue;
                            }
                            let local_seq = next_local_shot_seq;
                            next_local_shot_seq = next_local_shot_seq.wrapping_add(1).max(1);
                            let remaining_interval = last_shot_sent_at
                                .map(|sent_at| min_shot_interval - sent_at.elapsed().as_secs_f64())
                                .unwrap_or(0.0);
                            let needed_wait = remaining_interval
                                .max(limiter.wait_time_for_bytes(payload.len(), CRITICAL_RESERVE));
                            if needed_wait > 0.0 || has_pending_data(&connection)? {
                                deferred_send = Some(DeferredSend {
                                    epoch: round_epoch,
                                    gravity_version: gravity.planet_version,
                                    local_seq,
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
                                    energy_estimated: from_estimate,
                                    obstacles,
                                    choice_reason,
                                    selected_wire_miss,
                                });
                                if needed_wait > 0.0 {
                                    let _ = wait_readable_or_timeout(
                                        &connection,
                                        Duration::from_secs_f64(needed_wait),
                                    )?;
                                }
                                pending_context = None;
                                energy_request_pending = false;
                                waiting_for_energy = false;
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
                                                    now_send
                                                        + (hit_ff / 5.0 + 2.5).clamp(4.0, 25.0),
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
                                seq: local_seq,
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
                            launch_times.insert(local_seq, now_send_inst);
                            feedback.record_shot(ctx.origin, wire_ang, wire_spd);
                            limiter.send(payload, CRITICAL_RESERVE, false)?;
                            spawn_zone_experiment.note_shot_sent();
                            energy_estimator.record_spend(wire_spd, Instant::now());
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
                                (server_round_id > 0).then_some(server_round_id),
                                round_epoch,
                            );
                            last_sent_speed = Some(wire_spd);
                            last_shot_sent_at = Some(Instant::now());
                            launch_number += 1;
                            started = true;
                            awaiting_launch_ack = true;
                            pending_launch_acks.push_back((
                                wire_ang,
                                wire_spd,
                                now_send_inst,
                                from_estimate,
                            ));
                            shot_started_at = Some(Instant::now());
                            active_shot = Some((final_plan.angle, final_plan.speed));
                            pending_context = None;
                            waiting_for_energy = false;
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
                    if protocol_version < 10 && informed && planets != new_planets {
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
                        energy_estimator.reset(20.0, Instant::now());
                        energy_synced = true;
                        local_plan_retry_at = None;
                        pending_plan_energy = None;
                        energy_stalled_below_10 = None;
                        gravity.clear();
                        hidden_incoming_threats.clear();
                        last_sent_speed = None;
                        feedback.clear();
                        feedback.clear_recent_shots();
                        compare_announced = false;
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
                        expired_shot_history.clear();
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
                        spawn_zone_experiment.on_round_reset(
                            mono_secs(Instant::now()),
                            "layout_change",
                            false,
                            round_epoch,
                            server_round_id,
                            own_id.and_then(|oid| players.get(&oid).copied()),
                        );
                        intermission_suspected = false;
                        deferred_send = None;
                        pending_volley.clear();
                        peer_last_primary_shot.clear();
                        sim_launches.clear();
                        last_shotfin_at = Instant::now();
                        let now_rst = mono_secs(last_shotfin_at);
                        player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                        player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                        pending_context = None;
                        energy_request_pending = false;
                        waiting_for_energy = false;
                        energy_retry_at = None;
                        local_plan_retry_at = None;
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
                                (
                                    "event".to_string(),
                                    JsonValue::Str("round_reset_audit".to_string()),
                                ),
                                (
                                    "reset".to_string(),
                                    JsonValue::Int(reset_audit_count as i64),
                                ),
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
                    if options.compare_real_planets {
                        comparison_truth_planets = new_planets;
                        comparison_truth_fresh = true;
                        if let Some(ref viz) = visualizer {
                            viz.set_truth_planets(&comparison_truth_planets);
                        }
                        if !compare_announced {
                            println!(
                            "blind planet comparison active: received {} ground-truth planets for telemetry only (planner remains blind)",
                            comparison_truth_planets.len()
                        );
                            let _ = io::stdout().flush();
                            compare_announced = true;
                        }
                        continue;
                    } else {
                        planets = new_planets;
                        informed = true;
                        if options.hidden_planner {
                            gravity.seed_known_planets(&planets);
                        }
                        spawn_zone_experiment.on_planets(
                            &planets,
                            round_epoch,
                            server_round_id,
                            mono_secs(Instant::now()),
                        );
                    }
                }
                ServerMessage::RoundId(rid) => {
                    server_round_id = rid;
                    round_epoch += 1;
                    let now_round = mono_secs(Instant::now());
                    spawn_zone_experiment.on_round_reset(
                        now_round,
                        "round_id",
                        !planets.is_empty(),
                        round_epoch,
                        server_round_id,
                        own_id.and_then(|oid| players.get(&oid).copied()),
                    );
                    if !planets.is_empty() {
                        spawn_zone_experiment.on_planets(
                            &planets,
                            round_epoch,
                            server_round_id,
                            now_round,
                        );
                    }
                    round_boundary_pending = false;
                    compare_announced = false;
                    gravity.clear();
                    hidden_incoming_threats.clear();
                    if options.hidden_planner
                        && !options.compare_real_planets
                        && !planets.is_empty()
                    {
                        gravity.seed_known_planets(&planets);
                    }
                    last_sent_speed = None;
                    feedback.clear();
                    feedback.clear_recent_shots();
                    in_flight_targets.clear();
                    shot_history.clear();
                    expired_shot_history.clear();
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
                    last_shotfin_at = Instant::now();
                    let now_rst = mono_secs(last_shotfin_at);
                    player_alive_since = players.keys().map(|&pid| (pid, now_rst)).collect();
                    player_energy_est = players.keys().map(|&pid| (pid, 20.0)).collect();
                    pending_context = None;
                    energy_request_pending = false;
                    waiting_for_energy = false;
                    energy_retry_at = None;
                    incoming_to_own.clear();
                    incoming_to_enemies.clear();
                    position_changes.clear();
                    position_reset_done = true;
                    own_ring_slots = vec![None; 16];
                    own_ring_cursor = 0;
                    _last_known_energy = 20.0;
                    energy_estimator.reset(20.0, Instant::now());
                    energy_synced = true;
                    local_plan_retry_at = None;
                    pending_plan_energy = None;
                    energy_stalled_below_10 = None;
                    intermission_suspected = false;
                    deferred_send = None;
                    pending_volley.clear();
                    peer_last_primary_shot.clear();
                    if let Some(ref viz) = visualizer {
                        viz.clear();
                    }
                    if options.compare_real_planets {
                        if comparison_truth_fresh {
                            if let Some(ref viz) = visualizer {
                                viz.set_truth_planets(&comparison_truth_planets);
                            }
                            comparison_truth_fresh = false;
                        } else {
                            comparison_truth_planets.clear();
                            if let Some(ref viz) = visualizer {
                                viz.set_truth_planets(&[]);
                            }
                        }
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

            let live_informed_mode =
                informed && options.mode != "search" && !options.hidden_planner;
            if deferred_send.is_some()
                || round_boundary_pending
                || (live_informed_mode && has_pending_data(&connection)?)
            {
                fire_debug.note_gate(fire_debug::GateSnapshot {
                    reason: "deferred_or_round",
                    history: shot_history.len(),
                    ring: own_ring_slots[(own_ring_cursor + 1) % 16].is_some(),
                    unengaged: players
                        .keys()
                        .filter(|&&pid| {
                            Some(pid) != own_id && !in_flight_targets.contains_key(&pid)
                        })
                        .count(),
                    locks: in_flight_targets.len(),
                });
                continue;
            }
            let now_m_inst = Instant::now();
            let now_m = mono_secs(now_m_inst);
            for slot in &mut own_ring_slots {
                if slot.is_some_and(|entry| entry.expiry <= now_m) {
                    *slot = None;
                }
            }
            let ring_guard = own_ring_slots[(own_ring_cursor + 1) % 16].is_some();
            let history_guard =
                shot_history_blocks_firing(shot_history.len(), live_own_shots, effective_max_shots);
            let live_informed_guard = live_informed_mode
                && ((if hidden_pipeline {
                    history_guard
                } else {
                    !shot_history.is_empty() || live_own_shots > 0
                }) || awaiting_launch_ack);
            if own_id.is_none_or(|oid| !players.contains_key(&oid))
                || live_own_shots >= 14
                || ring_guard
                || live_informed_guard
                || if hidden_pipeline {
                    history_guard || awaiting_launch_ack
                } else {
                    started || !shot_history.is_empty() || live_own_shots > 0
                }
            {
                fire_debug.note_gate(fire_debug::GateSnapshot {
                    reason: if ring_guard {
                        "ring_guard"
                    } else if history_guard {
                        "history_guard"
                    } else if awaiting_launch_ack {
                        "await_ack"
                    } else {
                        "firing_guard"
                    },
                    history: shot_history.len(),
                    ring: ring_guard,
                    unengaged: players
                        .keys()
                        .filter(|&&pid| {
                            Some(pid) != own_id && !in_flight_targets.contains_key(&pid)
                        })
                        .count(),
                    locks: in_flight_targets.len(),
                });
                continue;
            }

            if !intermission_suspected && sim_hz_samples.len() >= 2 && !shot_history.is_empty() {
                let mut ordered: Vec<f64> = sim_hz_samples.iter().copied().collect();
                ordered.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let measured_sim_hz = ordered[ordered.len() / 2].max(10.0);
                for rec in &shot_history {
                    let Some(launched_at) = launch_times.get(&rec.seq) else {
                        continue;
                    };
                    let ff = if rec.plan.flight_frames > 0.0 {
                        rec.plan.flight_frames
                    } else {
                        80.0
                    };
                    let exp_s = ff.max(15.0) / measured_sim_hz;
                    let since_launch = now_m_inst
                        .saturating_duration_since(*launched_at)
                        .as_secs_f64();
                    let since_fin = now_m_inst
                        .saturating_duration_since(last_shotfin_at)
                        .as_secs_f64();
                    if since_launch > (exp_s * 1.5 + 0.45).max(1.0)
                        && since_fin > (exp_s * 1.35 + 0.35).max(1.0)
                    {
                        intermission_suspected = true;
                        peer_last_primary_shot.clear();
                        energy_request_pending = false;
                        waiting_for_energy = false;
                        pending_volley.clear();
                        logger.log(&format!(
                        "intermission detected (sim_hz={measured_sim_hz:.1}, no shotfin for {since_fin:.1}s); pausing fire"
                    ));
                        break;
                    }
                }
            }
            if intermission_suspected {
                fire_debug.note("intermission");
                continue;
            }

            in_flight_targets.retain(|pid, lock| lock.1 > now_m && players.contains_key(pid));
            let expired_history: Vec<(u64, Option<u64>, Option<u32>, f64, f64)> = shot_history
                .iter()
                .filter(|record| record.safety_expires_at <= now_m)
                .map(|record| {
                    (
                        record.seq,
                        record.server_shot_id,
                        record.server_round_id,
                        record.angle,
                        record.speed,
                    )
                })
                .collect();
            for (seq, shot_id, round_id, angle, speed) in expired_history {
                if let Some(pos) = shot_history.iter().position(|record| record.seq == seq) {
                    let timed_out = shot_history.remove(pos).unwrap();
                    live_own_shots = live_own_shots.saturating_sub(1);
                    if !(informed && options.mode != "search" && !options.hidden_planner)
                        || timed_out.plan.learned_field
                    {
                        feedback.record_crashed_shot(
                            timed_out.origin,
                            timed_out.speed,
                            timed_out.angle,
                        );
                    }
                    if expired_shot_history.len() >= 16 {
                        expired_shot_history.pop_front();
                    }
                    expired_shot_history.push_back(timed_out);
                }
                launch_times.remove(&seq);
                clear_own_ring_slot(
                    &mut own_ring_slots,
                    own_ring_cursor,
                    shot_id,
                    round_id,
                    angle,
                    speed,
                );
                if let Some(pos) = pending_launch_acks
                    .iter()
                    .position(|ack| (ack.0 - angle).abs() <= 1e-6 && (ack.1 - speed).abs() <= 1e-6)
                {
                    pending_launch_acks.remove(pos);
                }
            }
            awaiting_launch_ack = !pending_launch_acks.is_empty();
            awaiting_respawn.retain(|_, exp| *exp > now_m);
            let flight_locks = external_shots.locks(now_m);
            let doomed_by_external: HashSet<u32> =
                flight_locks.iter().map(|l| l.player_id).collect();
            let live_informed = informed && options.mode != "search";
            let mut unengaged_pairs: Vec<(u32, Point)> = players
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
            unengaged_pairs.sort_by_key(|(pid, _)| *pid);
            let unengaged: Vec<Point> = unengaged_pairs.iter().map(|&(_, pt)| pt).collect();

            if unengaged.is_empty() {
                fire_debug.note_gate(fire_debug::GateSnapshot {
                    reason: "no_unengaged_opponent",
                    history: shot_history.len(),
                    ring: ring_guard,
                    unengaged: 0,
                    locks: in_flight_targets.len(),
                });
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
                            let now_poll = Instant::now();
                            let delay =
                                energy_poll_delay(loopback, energy_estimator.estimate(now_poll));
                            if !poll_budget_allows(
                                limiter.effective_rate(),
                                limiter.remaining_byte_budget(),
                            ) {
                                fire_debug.note("poll_budget");
                                waiting_for_energy = true;
                                energy_retry_at = Some(now_poll + delay);
                            } else if energy_poll_cooldown_elapsed(
                                last_energy_poll_at,
                                now_poll,
                                delay,
                            ) {
                                limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                                last_energy_poll_at = Some(now_poll);
                                energy_request_pending = true;
                                energy_retry_at = Some(now_poll + delay);
                            } else {
                                waiting_for_energy = true;
                                energy_retry_at =
                                    Some(next_energy_poll_at(last_energy_poll_at, now_poll, delay));
                            }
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
            let now_poll = Instant::now();
            let delay = energy_poll_delay(loopback, energy_estimator.estimate(now_poll));
            let ready_to_poll = !energy_request_pending
                && (!waiting_for_energy || energy_retry_at.is_none_or(|t| now_poll >= t));
            let poll_budget =
                poll_budget_allows(limiter.effective_rate(), limiter.remaining_byte_budget());
            let poll_due = energy_poll_cooldown_elapsed(last_energy_poll_at, now_poll, delay);
            if loopback {
                if ready_to_poll {
                    if !poll_budget {
                        fire_debug.note("poll_budget");
                        energy_retry_at = Some(now_poll + delay);
                        waiting_for_energy = true;
                        continue;
                    }
                    if !poll_due {
                        energy_retry_at =
                            Some(next_energy_poll_at(last_energy_poll_at, now_poll, delay));
                        waiting_for_energy = true;
                        continue;
                    }
                    limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                    last_energy_poll_at = Some(now_poll);
                    energy_request_pending = true;
                    waiting_for_energy = false;
                    energy_retry_at = Some(now_poll + delay);
                }
            } else if !energy_request_pending {
                let at_concurrency_cap = shot_history.len() >= effective_max_shots
                    || live_own_shots >= effective_max_shots;
                let local_guards_pass = !unengaged_pairs.is_empty()
                    && deferred_send.is_none()
                    && !intermission_suspected
                    && !round_boundary_pending
                    && !at_concurrency_cap
                    && !awaiting_launch_ack
                    && !ring_guard;
                if poll_due && poll_budget {
                    limiter.send(b"u\n", CRITICAL_RESERVE, false)?;
                    last_energy_poll_at = Some(now_poll);
                    energy_request_pending = true;
                    waiting_for_energy = false;
                    energy_retry_at = Some(now_poll + delay);
                } else if local_guards_pass
                    && energy_synced
                    && local_plan_retry_at.is_none_or(|retry_at| now_poll >= retry_at)
                {
                    pending_plan_energy =
                        Some((energy_estimator.conservative_estimate(now_poll), true));
                    waiting_for_energy = false;
                    energy_retry_at = None;
                    continue;
                } else if ready_to_poll {
                    if !poll_budget {
                        fire_debug.note("poll_budget");
                        energy_retry_at = Some(now_poll + delay);
                    } else {
                        energy_retry_at =
                            Some(next_energy_poll_at(last_energy_poll_at, now_poll, delay));
                    }
                    waiting_for_energy = true;
                    continue;
                }
            }
        }
    })();

    anim_stop.stop();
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
    let program = args.first().map(String::as_str).unwrap_or("newtonwars_bot");
    let mut host: Option<String> = None;
    let mut port: u16 = 3490;
    let mut mode = "auto".to_string();
    let mut name = "NewtonBot".to_string();
    let mut min_slingshots: usize = 0;
    let mut min_shot_interval: Option<f64> = None;
    let mut remote_byte_rate: Option<f64> = None;
    let mut dummy = false;
    let mut hidden_planner = false;
    let mut compare_real_planets = false;
    let mut spawn_zones = false;
    let mut spawn_zone_self_kill = false;
    let mut spawn_zone_self_kill_mode = SelfKillMode::Off;
    let mut animate_name = false;
    let mut name_animation: Option<String> = None;
    let mut name_animation_frames: Option<Vec<String>> = None;
    let mut name_animation_interval: Option<f64> = None;
    let mut debug_level = fire_debug::DebugLevel::Off;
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
                     [--min-slingshots X] [--min-shot-interval S] [--action-byte-rate B]\n\
                     (legacy alias: --remote-byte-rate B)\n\
                     [--dummy] [--hidden-planner] [--compare-real-planets] [--animate-name] [--name-animation PRESET]\n\
                     [--name-animation-frames F1|F2] [--name-animation-interval S]\n\
                     [--debug-level off|info|debug|trace] (legacy: --debug, --debug-fire)\n\
                     [--visualize] [--visualize-port PORT] [--export-viz PATH]\n\
                     [--threads N] [--audit-resets] [--spawn-zones] [--spawn-zone-self-kill] [--spawn-zone-self-kill-mode off|immediate|after-shot] [--protocol-version N]"
                );
                return Err(0);
            }
            "--port" => {
                i += 1;
                port = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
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
                let Some(val) = args.get(i) else {
                    eprintln!("error: --name requires a value");
                    return Err(2);
                };
                if val.is_empty() {
                    eprintln!("error: --name must not be empty");
                    return Err(2);
                }
                name = val.clone();
            }
            "--min-slingshots" | "--slingshots" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<isize>()
                else {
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
            "--action-byte-rate" | "--remote-byte-rate" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --action-byte-rate requires a number");
                    return Err(2);
                };
                if !v.is_finite() || v < 0.0 {
                    eprintln!("error: --action-byte-rate must be finite and non-negative");
                    return Err(2);
                }
                remote_byte_rate = Some(v);
            }
            "--dummy" => dummy = true,
            "--hidden-planner" => hidden_planner = true,
            "--compare-real-planets" => compare_real_planets = true,
            "--spawn-zones" => spawn_zones = true,
            "--spawn-zone-self-kill" => {
                spawn_zones = true;
                spawn_zone_self_kill = true;
                if !spawn_zone_self_kill_mode.is_enabled() {
                    spawn_zone_self_kill_mode = SelfKillMode::AfterShot;
                }
            }
            "--spawn-zone-self-kill-mode" => {
                i += 1;
                let val = args.get(i).map(String::as_str).unwrap_or("");
                let Some(parsed) = SelfKillMode::parse(val) else {
                    eprintln!(
                        "error: --spawn-zone-self-kill-mode must be one of: off, immediate, after-shot"
                    );
                    return Err(2);
                };
                spawn_zone_self_kill_mode = parsed;
                if parsed.is_enabled() {
                    spawn_zones = true;
                    spawn_zone_self_kill = true;
                } else {
                    spawn_zone_self_kill = false;
                }
            }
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
            "--debug-level" => {
                i += 1;
                let val = args.get(i).map(String::as_str).unwrap_or("");
                let Some(level) = fire_debug::DebugLevel::parse(val) else {
                    eprintln!("error: --debug-level must be one of: off, info, debug, trace");
                    return Err(2);
                };
                debug_level = debug_level.max(level);
            }
            "--debug" => debug_level = debug_level.max(fire_debug::DebugLevel::Debug),
            "--debug-fire" => debug_level = debug_level.max(fire_debug::DebugLevel::Info),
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
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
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
    if hidden_planner && compare_real_planets {
        eprintln!("error: --hidden-planner and --compare-real-planets cannot be combined");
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

    let runtime_config = RuntimeConfig::from_env();
    let effective_debug = debug_level.max(fire_debug::DebugLevel::from_startup_level(
        runtime_config.debug_level,
    ));
    let mut opts = Options::new(host, port, mode, name);
    opts.debug_level = effective_debug;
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
    opts.compare_real_planets = compare_real_planets;
    opts.spawn_zones = spawn_zones;
    opts.spawn_zone_self_kill = spawn_zone_self_kill;
    opts.spawn_zone_self_kill_mode = spawn_zone_self_kill_mode;
    opts.protocol_version = protocol_version;
    opts.threads = threads;
    opts.audit_resets = audit_resets;
    opts.runtime_config =
        Some(runtime_config.with_cli_overrides(effective_debug.to_startup_level(), threads));
    Ok(opts)
}

pub fn cli_main(audit_default: bool) -> i32 {
    let args: Vec<String> = env::args().collect();
    let opts = match parse_cli_args(&args, audit_default) {
        Ok(o) => o,
        Err(code) => return code,
    };
    let loopback = is_loopback_host(&opts.host, opts.port);
    let mut retry_delays = [1, 2, 4].into_iter();
    let observed_sim_hz = AtomicU64::new(0);
    let mut attempt: usize = 0;
    loop {
        let attempt_started_at = Instant::now();
        let err = match run_with_telemetry(opts.clone(), Some(&observed_sim_hz)) {
            Ok(()) => return 0,
            Err(err) => err,
        };
        println!("server connection ended; discarding session data: {err}");
        if opts.audit_resets
            || !matches!(
                err.kind(),
                io::ErrorKind::UnexpectedEof
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::TimedOut
            )
        {
            return 1;
        }
        let Some(base_delay) = retry_delays.next() else {
            return 1;
        };
        let hz_bits = observed_sim_hz.load(Ordering::Relaxed);
        let prior_sim_hz = (hz_bits != 0).then(|| f64::from_bits(hz_bits));
        let remote_cooldown = remote_reconnect_cooldown(attempt, prior_sim_hz);
        let delay = reconnect_delay_with_cooldown(
            base_delay,
            loopback,
            attempt_started_at.elapsed(),
            remote_cooldown,
        );
        attempt += 1;
        let delay_label = if delay.subsec_nanos() == 0 {
            format!("{}s", delay.as_secs())
        } else {
            format!("{:.1}s", delay.as_secs_f64())
        };
        println!("reconnecting in {delay_label} with the same byte-rate settings");
        thread::sleep(delay);
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::{
        ack_history_single_pass_enabled_from, adaptive_byte_rate_cap, clear_own_ring_slot,
        compute_contender_deconfliction, energy_poll_cooldown_elapsed, energy_poll_delay,
        fire_debug, has_pending_data, hidden_search_cooldown_applies, invalidate_player_target,
        is_loopback_host, is_server_loopback_ip, matching_shot_index_legacy,
        matching_shot_index_single_pass, name_animation_frames, next_energy_poll_at,
        parse_cli_args, poll_budget_allows, reconnect_delay, reconnect_delay_with_cooldown,
        record_shot_fin_hz_samples, remote_reconnect_cooldown, sanitize_wire_name,
        shot_history_blocks_firing, take_finished_shot_record, update_energy_stall_below_10,
        wait_readable_or_timeout, BudgetState, CachedMedian, OwnRingSlot, RateLimiter, ShotRecord,
        CRITICAL_RESERVE, DEFAULT_REMOTE_BYTE_RATE, INITIAL_BYTE_BUDGET, MAX_BYTE_BUDGET,
        NAME_MAX_LENGTH, POLL_RESERVE,
    };
    use crate::flight_tracking::{Flight, ShotSignal};
    use crate::protocol::Point;
    use crate::strategy::{AimContext, ShotPlan};
    use std::collections::{HashMap, VecDeque};
    use std::io::{Read, Write};
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
    use std::time::{Duration, Instant};

    #[test]
    fn readiness_probe_preserves_timeout_and_pending_bytes() {
        // Given a blocking local TCP connection with a pre-existing read timeout.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut writer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut reader, _) = listener.accept().unwrap();
        let prior_timeout = Duration::from_secs(2);
        reader.set_read_timeout(Some(prior_timeout)).unwrap();

        // When one thousand empty readiness probes run before the peer sends a byte.
        let started_at = Instant::now();
        for _ in 0..1_000 {
            assert!(!has_pending_data(&reader).unwrap());
        }
        assert!(started_at.elapsed() < Duration::from_millis(50));
        writer.write_all(b"x").unwrap();
        assert!(has_pending_data(&reader).unwrap());

        // Then the probe leaves the timeout intact and does not consume the byte.
        assert_eq!(reader.read_timeout().unwrap(), Some(prior_timeout));
        let mut byte = [0u8; 1];
        reader.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"x");
    }

    #[test]
    fn readiness_wait_observes_timeout_and_pending_data_without_mutation() {
        // Given a blocking local TCP connection with a pre-existing read timeout.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut writer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (reader, _) = listener.accept().unwrap();
        let prior_timeout = Duration::from_secs(2);
        reader.set_read_timeout(Some(prior_timeout)).unwrap();

        // When an empty 500us wait runs before the peer sends a byte.
        assert!(!wait_readable_or_timeout(&reader, Duration::from_micros(500)).unwrap());
        assert_eq!(reader.read_timeout().unwrap(), Some(prior_timeout));

        // When the peer sends one byte and a 50ms readiness wait runs.
        writer.write_all(b"z").unwrap();
        assert!(wait_readable_or_timeout(&reader, Duration::from_millis(50)).unwrap());

        // Then the timeout remains unchanged and the observed byte can be consumed.
        assert_eq!(reader.read_timeout().unwrap(), Some(prior_timeout));
        let mut byte = [0u8; 1];
        (&reader).read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"z");
    }

    #[test]
    fn player_leave_invalidates_reservation_for_same_coordinate_respawn() {
        // Given a target reservation owned by the player's current life.
        let player_id = 7;
        let mut generations = HashMap::from([(player_id, 3)]);
        let mut reservations = HashMap::from([(player_id, (3, 60.0))]);

        // When the server reports the player leaving.
        invalidate_player_target(player_id, &mut generations, &mut reservations);

        // Then a same-coordinate return belongs to a new generation without the old lock.
        assert_eq!(generations.get(&player_id), Some(&4));
        assert!(!reservations.contains_key(&player_id));
    }

    #[test]
    fn hidden_search_cooldown_is_scoped_to_target_identity() {
        // Given equal-position targets with distinct IDs or movement generations,
        // and a live, relevant cooldown for one full identity.
        let now = Instant::now();
        let position = Point::new(400.0, 100.0);
        let first = (2, position, 4);
        let mut recent = HashMap::from([(first, (now + Duration::from_millis(750), 20.0))]);

        // When cooldown eligibility is checked across partial/full identities and tiers.
        let first_suppressed = hidden_search_cooldown_applies(&recent, first, now, 15.0);
        let second_id_eligible =
            hidden_search_cooldown_applies(&recent, (3, position, 4), now, 15.0);
        let new_generation_eligible =
            hidden_search_cooldown_applies(&recent, (2, position, 5), now, 15.0);
        let moved_position_eligible =
            hidden_search_cooldown_applies(&recent, (2, Point::new(420.0, 100.0), 4), now, 15.0);
        let higher_speed_eligible = hidden_search_cooldown_applies(&recent, first, now, 25.0);
        recent.insert(first, (now, 20.0));
        let expired_eligible = hidden_search_cooldown_applies(&recent, first, now, 15.0);

        // Then only the same unexpired identity at a relevant speed tier is suppressed.
        assert!(first_suppressed);
        assert!(!second_id_eligible);
        assert!(!new_generation_eligible);
        assert!(!moved_position_eligible);
        assert!(!higher_speed_eligible);
        assert!(!expired_eligible);
    }

    #[test]
    fn energy_poll_delay_slows_down_when_energy_is_healthy() {
        // Given healthy energy on a remote server, When the delay is chosen,
        // Then polling happens every 2s; low energy still gets a fast 0.75s retry.
        assert_eq!(
            energy_poll_delay(false, 100.0),
            Duration::from_secs_f64(2.0)
        );
        assert_eq!(
            energy_poll_delay(false, 10.0),
            Duration::from_secs_f64(0.75)
        );
        assert_eq!(energy_poll_delay(true, 100.0), Duration::from_secs_f64(0.2));
    }

    #[test]
    fn finished_shot_without_path_stops_blocking_firing() {
        // Given four live records at the concurrency cap, one already finished by the server.
        let mut history = VecDeque::new();
        for seq in 0..4u64 {
            history.push_back(ShotRecord {
                seq,
                angle: 20.0 + seq as f64,
                speed: 20.0,
                origin: Point::new(100.0, 200.0),
                context: AimContext::new(Point::new(100.0, 200.0), Vec::new(), 0, 0),
                plan: ShotPlan::new(20.0, 20.0, false, Point::new(300.0, 400.0)),
                target_pid: None,
                target_generation: 0,
                target_point: Point::new(300.0, 400.0),
                safety_expires_at: 100.0,
                target_moved: false,
                server_shot_id: Some(seq + 1),
                server_round_id: Some(7),
            });
        }
        assert!(shot_history_blocks_firing(history.len(), 0, 4));

        // When ShotFin for that shot arrives without a trajectory path.
        let removed = take_finished_shot_record(&mut history, Some(2), Some(7), 21.0, 20.0);

        // Then the finished record is gone and firing is no longer blocked by history.
        assert_eq!(removed.map(|record| record.seq), Some(1));
        assert_eq!(history.len(), 3);
        assert!(!shot_history_blocks_firing(history.len(), 0, 4));
    }

    #[test]
    fn single_pass_shot_history_matching_matches_legacy_results() {
        // Given histories with no, one, equivalent duplicate, or conflicting duplicate matches,
        // When each matcher searches for the same launch, Then both choose identical results.
        let origin = Point::new(100.0, 200.0);
        let target = Point::new(300.0, 400.0);
        let mut history = Vec::new();
        for (seq, target_pid, target_point, angle) in [
            (0, Some(7), target, 19.0),
            (1, Some(8), target, 20.0),
            (2, Some(8), target, 20.0),
            (3, Some(9), target, 20.0),
        ] {
            history.push(ShotRecord {
                seq,
                angle,
                speed: 20.0,
                origin,
                context: AimContext::new(origin, Vec::new(), 0, 0),
                plan: ShotPlan::new(angle, 20.0, false, target_point),
                target_pid,
                target_generation: 0,
                target_point,
                safety_expires_at: 100.0,
                target_moved: false,
                server_shot_id: None,
                server_round_id: None,
            });
        }

        for (angle, expected) in [(21.0, None), (19.0, Some(0)), (20.0, None)] {
            assert_eq!(
                matching_shot_index_legacy(&history, angle, 20.0, origin),
                matching_shot_index_single_pass(&history, angle, 20.0, origin)
            );
            assert_eq!(
                matching_shot_index_legacy(&history, angle, 20.0, origin),
                expected
            );
        }

        let equivalent_duplicates = &history[1..3];
        assert_eq!(
            matching_shot_index_legacy(equivalent_duplicates, 20.0, 20.0, origin),
            matching_shot_index_single_pass(equivalent_duplicates, 20.0, 20.0, origin)
        );
        assert_eq!(
            matching_shot_index_single_pass(equivalent_duplicates, 20.0, 20.0, origin),
            Some(0)
        );
    }

    #[test]
    fn ack_history_toggle_defaults_on_and_disables_on_zero() {
        // Given unset, enabled, and opt-out values, When the toggle is parsed,
        // Then only the explicit zero value disables the single-pass path.
        assert!(ack_history_single_pass_enabled_from(None));
        assert!(ack_history_single_pass_enabled_from(Some("1")));
        assert!(!ack_history_single_pass_enabled_from(Some("0")));
    }

    #[test]
    fn debug_level_option_and_legacy_flags_select_verbosity() {
        // Given each supported debug spelling, When options are parsed,
        // Then the corresponding verbosity level is selected.
        for (flag, expected) in [
            (
                vec!["--debug-level", "trace"],
                fire_debug::DebugLevel::Trace,
            ),
            (vec!["--debug-level", "info"], fire_debug::DebugLevel::Info),
            (vec!["--debug"], fire_debug::DebugLevel::Debug),
            (vec!["--debug-fire"], fire_debug::DebugLevel::Info),
        ] {
            let mut args = vec!["bot".to_string(), "localhost".to_string()];
            args.extend(flag.into_iter().map(ToString::to_string));
            let options = parse_cli_args(&args, false).expect("valid debug option");
            assert_eq!(options.debug_level, expected);
        }
    }

    #[test]
    fn debug_level_rejects_unknown_verbosity() {
        // Given an unknown debug level, When options are parsed, Then parsing fails.
        let args = vec![
            "bot".to_string(),
            "localhost".to_string(),
            "--debug-level".to_string(),
            "verbose".to_string(),
        ];
        assert!(matches!(parse_cli_args(&args, false), Err(2)));
    }

    #[test]
    fn action_byte_rate_and_legacy_alias_preserve_values() {
        // Given each supported spelling and a finite non-negative value,
        // When command-line options are parsed, Then the same rate is selected.
        for flag in ["--action-byte-rate", "--remote-byte-rate"] {
            let args = vec![
                "bot".to_string(),
                "localhost".to_string(),
                flag.to_string(),
                "0".to_string(),
            ];
            let options = parse_cli_args(&args, false).expect("valid action-byte-rate option");
            assert_eq!(options.remote_byte_rate, Some(0.0));
        }
    }

    #[test]
    fn action_byte_rate_rejects_nonfinite_and_negative_values() {
        // Given invalid rate values, When command-line options are parsed,
        // Then parsing returns the usage error status.
        for value in ["NaN", "inf", "-0.1"] {
            let args = vec![
                "bot".to_string(),
                "localhost".to_string(),
                "--action-byte-rate".to_string(),
                value.to_string(),
            ];
            assert!(matches!(parse_cli_args(&args, false), Err(2)));
        }
    }

    #[test]
    fn multishot_contender_with_one_flight_keeps_distinct_target_assignment() {
        let own_id = 1;
        let players = HashMap::from([(1, Point::new(1500.0, 0.0)), (3, Point::new(470.0, 0.0))]);
        let awaiting_respawn = HashMap::new();
        let enemies = vec![(2, Point::new(1450.0, 0.0)), (4, Point::new(472.0, 0.0))];
        let active_flights = vec![Flight::new(
            ShotSignal {
                shooter: 3,
                angle: 0.0,
                speed: 10.0,
                shot_id: Some(1),
                round_id: Some(1),
            },
            players[&3],
            1.0,
        )];

        let (own_assigned, peer_assigned) = compute_contender_deconfliction(
            own_id,
            &players,
            &awaiting_respawn,
            &enemies,
            &active_flights,
            0,
            4,
        );
        assert!(peer_assigned.contains(&4));
        assert!(!own_assigned.contains(&4));
        assert!(own_assigned.contains(&2));

        let (own_single_shot, peer_single_shot) = compute_contender_deconfliction(
            own_id,
            &players,
            &awaiting_respawn,
            &enemies,
            &active_flights,
            0,
            1,
        );
        assert!(!peer_single_shot.contains(&4));
        assert!(own_single_shot.contains(&2));
    }

    #[test]
    fn one_enemy_contender_respects_own_shooter_cap() {
        let own_id = 1;
        let players = HashMap::from([(1, Point::new(90.0, 0.0)), (3, Point::new(0.0, 0.0))]);
        let enemy = vec![(2, Point::new(100.0, 0.0))];
        let own_flight = Flight::new(
            ShotSignal {
                shooter: own_id,
                angle: 0.0,
                speed: 10.0,
                shot_id: Some(1),
                round_id: Some(1),
            },
            players[&own_id],
            1.0,
        );

        let (capped_own, capped_peer) = compute_contender_deconfliction(
            own_id,
            &players,
            &HashMap::new(),
            &enemy,
            &[own_flight.clone()],
            0,
            1,
        );
        assert!(!capped_own.contains(&2));
        assert!(capped_peer.contains(&2));

        let own_only = HashMap::from([(own_id, players[&own_id])]);
        let (eligible_own, _) = compute_contender_deconfliction(
            own_id,
            &own_only,
            &HashMap::new(),
            &enemy,
            &[own_flight],
            0,
            2,
        );
        assert!(eligible_own.contains(&2));
    }

    #[test]
    fn idle_own_shooter_is_not_starved_by_closer_busy_peer() {
        let own_id = 1;
        let players = HashMap::from([(own_id, Point::new(100.0, 0.0)), (3, Point::new(1.0, 0.0))]);
        let enemy = vec![(2, Point::new(0.0, 0.0))];
        let busy_peer_flight = Flight::new(
            ShotSignal {
                shooter: 3,
                angle: 180.0,
                speed: 10.0,
                shot_id: Some(7),
                round_id: Some(1),
            },
            players[&3],
            1.0,
        );

        let (own_assigned, peer_assigned) = compute_contender_deconfliction(
            own_id,
            &players,
            &HashMap::new(),
            &enemy,
            &[busy_peer_flight],
            0,
            2,
        );

        assert!(own_assigned.contains(&2));
        assert!(!peer_assigned.contains(&2));
    }

    #[test]
    fn slow_recharge_does_not_start_low_energy_stall_timer() {
        let mut state = None;
        for step in 0..=30 {
            let now = step as f64 * 0.1;
            let energy = 5.0 + step as f64 * 0.015;
            state = update_energy_stall_below_10(state, now, energy);
        }
        let now = 3.0;
        assert!(!state.is_some_and(|(since, _)| now - since >= 2.5));
    }

    #[test]
    fn unchanged_low_energy_starts_stall_timer_after_two_and_a_half_seconds() {
        let mut state = update_energy_stall_below_10(None, 0.0, 6.0);
        for step in 1..=10 {
            state = update_energy_stall_below_10(state, step as f64 * 0.3, 6.0);
        }
        assert!(state.is_some_and(|(since, _)| 3.0 - since >= 2.5));
    }

    #[test]
    fn v10_ring_clear_uses_shot_and_round_identity_before_tuple_fallback() {
        let mut slots = vec![None; 4];
        slots[1] = Some(OwnRingSlot {
            angle: 25.0,
            speed: 20.0,
            expiry: 100.0,
            shot_id: Some(41),
            round_id: Some(2),
        });
        slots[2] = Some(OwnRingSlot {
            angle: 25.0,
            speed: 20.0,
            expiry: 120.0,
            shot_id: Some(42),
            round_id: Some(2),
        });

        assert!(clear_own_ring_slot(
            &mut slots,
            0,
            Some(41),
            Some(2),
            25.0,
            20.0,
        ));
        assert!(slots[1].is_none());
        assert_eq!(slots[2].unwrap().shot_id, Some(42));
        assert!(!clear_own_ring_slot(
            &mut slots,
            0,
            Some(41),
            Some(2),
            25.0,
            20.0,
        ));
        assert_eq!(slots[2].unwrap().shot_id, Some(42));
    }

    #[test]
    fn v9_ring_clear_uses_oldest_matching_tuple_from_cursor() {
        let mut slots = vec![None; 4];
        slots[2] = Some(OwnRingSlot {
            angle: 90.0,
            speed: 15.0,
            expiry: 100.0,
            shot_id: None,
            round_id: None,
        });
        slots[3] = Some(OwnRingSlot {
            angle: 90.005,
            speed: 15.00005,
            expiry: 120.0,
            shot_id: None,
            round_id: None,
        });

        assert!(clear_own_ring_slot(&mut slots, 1, None, None, 90.0, 15.0,));
        assert!(slots[2].is_none());
        assert!(slots[3].is_some());
    }

    #[test]
    fn rate_limiter_burst_and_adaptive_pacing_stay_within_newtonwars_bucket() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (mut server_rx, _) = listener.accept().unwrap();
        server_rx
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();

        let limiter = RateLimiter::new(client, DEFAULT_REMOTE_BYTE_RATE);
        let mut server_limit: i32 = 512;
        let payload = b"v 20\n123.4567\n"; // 14 bytes
        let mut sent_burst = 0usize;
        while limiter.send(payload, CRITICAL_RESERVE, true).unwrap() {
            sent_burst += payload.len();
        }
        assert!(sent_burst <= (INITIAL_BYTE_BUDGET - CRITICAL_RESERVE) as usize);
        let mut drained = vec![0u8; 512];
        let mut total_read = 0usize;
        while total_read < sent_burst {
            let n = server_rx.read(&mut drained[total_read..]).unwrap();
            assert!(n > 0);
            server_limit -= n as i32;
            total_read += n;
            assert!(
                server_limit >= 0,
                "initial burst exceeded server 512B bucket"
            );
        }
        assert_eq!(total_read, sent_burst);

        // Simulate degraded 30 Hz server (10.0 B/s = +1 B per 3 ticks at 30 Hz)
        let samples = VecDeque::from([30.0, 29.9, 30.1, 30.0]);
        let mut median = CachedMedian::default();
        median.update(&samples);
        limiter.update_adaptive_rate(&median);
        assert!((limiter.effective_rate() - 9.0).abs() < 1e-6);

        // Simulate 60 seconds of saturated 30 Hz ticks (1800 ticks, +600 B refill)
        let mut state = BudgetState {
            writer: TcpStream::connect(addr).unwrap(),
            base_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            effective_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            byte_budget: MAX_BYTE_BUDGET,
            budget_updated_at: Instant::now(),
        };
        let t0 = state.budget_updated_at;
        state.update_adaptive_rate(&median, t0);
        let mut server_bucket: i32 = 512;
        for tick in 1..=1800 {
            if tick % 3 == 0 {
                server_bucket = (server_bucket + 1).min(512);
            }
            let now = t0 + Duration::from_secs_f64(tick as f64 / 30.0);
            state.refill(now);
            if state.byte_budget >= payload.len() as f64 + CRITICAL_RESERVE {
                state.byte_budget -= payload.len() as f64;
                server_bucket -= payload.len() as i32;
                assert!(
                    server_bucket >= 0,
                    "tick {tick}: server bucket dropped below 0 ({server_bucket})"
                );
            }
        }
    }

    #[test]
    fn adaptive_byte_rate_cap_handles_sample_count_and_server_tick_rates() {
        let too_few = VecDeque::from([30.0, 30.0, 30.0]);
        assert_eq!(adaptive_byte_rate_cap(18.0, &too_few), 18.0);

        let nominal_60hz = VecDeque::from([59.5, 60.0, 60.2, 60.1]);
        assert!((adaptive_byte_rate_cap(18.0, &nominal_60hz) - 18.0).abs() < 1e-6);
        assert!((adaptive_byte_rate_cap(13.5, &nominal_60hz) - 13.5).abs() < 1e-6);

        let degraded_30hz = VecDeque::from([29.8, 30.0, 30.2, 30.1]);
        assert!((adaptive_byte_rate_cap(18.0, &degraded_30hz) - 9.0).abs() < 0.05);
        assert!((adaptive_byte_rate_cap(13.5, &degraded_30hz) - 9.0).abs() < 0.05);

        let fastmode_600hz = VecDeque::from([600.0, 610.0, 595.0, 605.0]);
        assert_eq!(adaptive_byte_rate_cap(18.0, &fastmode_600hz), 18.0);
        assert_eq!(adaptive_byte_rate_cap(0.0, &degraded_30hz), 0.0);
    }

    #[test]
    fn cached_rate_median_preserves_parity_and_recomputes_only_for_new_observations() {
        // Given a rolling sample window, When it is queried repeatedly, Then its cached
        // upper-middle median is reused until a new observation is recorded.
        let mut median = CachedMedian::default();
        let mut samples = VecDeque::new();

        assert_eq!(median.get(), None);
        samples.push_back(20.0);
        median.update(&samples);
        assert_eq!(median.get(), None);
        assert_eq!(median.recomputations(), 1);

        samples.clear();
        samples.extend([20.0, 40.0]);
        median.update(&samples);
        assert_eq!(median.get(), Some((2, 40.0)));
        assert_eq!(median.get(), Some((2, 40.0)));
        assert_eq!(median.recomputations(), 2);

        samples.push_back(30.0);
        median.update(&samples);
        assert_eq!(median.get(), Some((3, 30.0)));
        assert_eq!(median.recomputations(), 3);

        samples.extend([f64::NAN, 0.0]);
        median.update(&samples);
        assert_eq!(median.get(), Some((3, 30.0)));
        assert_eq!(median.recomputations(), 4);

        samples.clear();
        median.update(&samples);
        assert_eq!(median.get(), None);
        assert_eq!(median.recomputations(), 5);
    }

    #[test]
    fn cached_rate_median_detects_stale_cache_when_source_mutated_without_invalidation() {
        // Test double: source window is mutated directly without invoking update().
        let mut median = CachedMedian::default();
        let mut samples = VecDeque::from([20.0, 40.0, 30.0]);
        median.update(&samples);
        assert_eq!(median.get(), Some((3, 30.0)));

        // Mutate underlying observations without invalidating the cache.
        samples.extend([10.0, 12.0, 14.0]);
        let mut fresh_oracle = CachedMedian::default();
        fresh_oracle.update(&samples);

        assert_ne!(
            median.get(),
            fresh_oracle.get(),
            "stale cache must diverge when source mutates without invalidation"
        );

        // Explicit invalidation via update() restores exact parity.
        median.update(&samples);
        assert_eq!(median.get(), fresh_oracle.get());
    }

    #[test]
    fn energy_poll_cooldown_and_poll_reserve_decouple_short_planner_retries() {
        let t0 = Instant::now();
        let delay = energy_poll_delay(false, 80.0);
        assert_eq!(delay, Duration::from_secs_f64(2.0));
        assert!(energy_poll_cooldown_elapsed(None, t0, delay));

        let last_poll = Some(t0);
        let short_retry = t0 + Duration::from_millis(40);
        assert!(!energy_poll_cooldown_elapsed(last_poll, short_retry, delay));
        assert_eq!(
            next_energy_poll_at(last_poll, short_retry, delay),
            t0 + delay
        );
        assert!(energy_poll_cooldown_elapsed(last_poll, t0 + delay, delay));

        assert!(!poll_budget_allows(18.0, 2.0 + POLL_RESERVE - 0.1));
        assert!(poll_budget_allows(18.0, 2.0 + POLL_RESERVE));
        assert!(poll_budget_allows(0.0, 0.0));
    }

    #[test]
    fn reconnect_delay_enforces_remote_cooldown_and_keeps_loopback_fast() {
        assert_eq!(
            reconnect_delay(1, true, Duration::ZERO),
            Duration::from_secs(1)
        );
        assert_eq!(
            reconnect_delay(4, true, Duration::from_millis(100)),
            Duration::from_secs(4)
        );
        assert_eq!(
            reconnect_delay(1, false, Duration::ZERO),
            Duration::from_secs(11)
        );
        assert_eq!(
            reconnect_delay(1, false, Duration::from_secs(3)),
            Duration::from_secs(8)
        );
        assert_eq!(
            reconnect_delay(1, false, Duration::from_secs(12)),
            Duration::from_secs(1)
        );
        assert_eq!(
            reconnect_delay(4, false, Duration::from_secs(12)),
            Duration::from_secs(4)
        );
    }

    #[test]
    fn sanitize_wire_name_strips_control_and_caps_to_fifteen_ascii_chars() {
        assert_eq!(sanitize_wire_name("Alpha\n q\r"), "Alpha q");
        let long = "VeryLongBotNameExceedingFifteenBytes".repeat(20);
        let sanitized = sanitize_wire_name(&long);
        assert_eq!(sanitized.len(), NAME_MAX_LENGTH);
        assert_eq!(sanitized, "VeryLongBotName");
        assert_eq!(sanitize_wire_name("äöü\n\t"), "NewtonBot");
    }

    #[test]
    fn server_loopback_ip_matches_newtonwars_exemptions() {
        assert!(is_server_loopback_ip(IpAddr::V4(Ipv4Addr::new(
            127, 0, 0, 1
        ))));
        assert!(is_server_loopback_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(is_server_loopback_ip(IpAddr::V6(
            "::ffff:127.0.0.1".parse().unwrap()
        )));
        assert!(!is_server_loopback_ip(IpAddr::V4(Ipv4Addr::new(
            127, 0, 0, 2
        ))));
        assert!(!is_server_loopback_ip(IpAddr::V4(Ipv4Addr::new(
            192, 168, 1, 5
        ))));
        assert!(is_loopback_host("127.0.0.1", 3490));
        assert!(!is_loopback_host("127.0.0.2", 3490));
    }

    #[test]
    fn short_shot_fin_updates_rate_hz_samples_without_polluting_sim_hz_samples() {
        let mut sim_hz_samples = VecDeque::with_capacity(9);
        let mut rate_hz_samples = VecDeque::with_capacity(9);
        let mut rate_hz_median = CachedMedian::default();

        // 5-point ShotFin at 60 Hz takes 4/60 = 0.0667s (< 0.08s) and is skipped for both.
        assert!(!record_shot_fin_hz_samples(
            5,
            4.0 / 60.0,
            &mut sim_hz_samples,
            &mut rate_hz_samples,
            &mut rate_hz_median,
        ));
        assert!(sim_hz_samples.is_empty());
        assert!(rate_hz_samples.is_empty());

        // 5-point ShotFin at 24 Hz takes 4/24 = 0.1667s (>= 0.08s): feeds rate_hz_samples only.
        for _ in 0..2 {
            assert!(record_shot_fin_hz_samples(
                5,
                4.0 / 24.0,
                &mut sim_hz_samples,
                &mut rate_hz_samples,
                &mut rate_hz_median,
            ));
        }
        assert!(
            sim_hz_samples.is_empty(),
            "short <10-point ShotFin must not pollute sim_hz_samples"
        );
        assert_eq!(rate_hz_samples.len(), 2);

        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let _server = listener.accept().unwrap();
        let mut state = BudgetState {
            writer: client,
            base_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            effective_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            byte_budget: INITIAL_BYTE_BUDGET,
            budget_updated_at: Instant::now(),
        };
        let t0 = state.budget_updated_at;
        state.update_adaptive_rate(&rate_hz_median, t0);
        // 24 Hz * (1/3) * 0.90 = 7.2 B/s, clamped promptly after 2 degraded samples.
        assert!((state.effective_byte_rate - 7.2).abs() < 1e-6);

        // >= 10-point ShotFin populates both sim_hz_samples and rate_hz_samples.
        assert!(record_shot_fin_hz_samples(
            16,
            15.0 / 60.0,
            &mut sim_hz_samples,
            &mut rate_hz_samples,
            &mut rate_hz_median,
        ));
        assert_eq!(sim_hz_samples.len(), 1);
        assert_eq!(rate_hz_samples.len(), 3);
    }

    #[test]
    fn budget_state_recovers_exactly_to_base_byte_rate() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let _server = listener.accept().unwrap();
        let mut state = BudgetState {
            writer: client,
            base_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            effective_byte_rate: DEFAULT_REMOTE_BYTE_RATE,
            byte_budget: INITIAL_BYTE_BUDGET,
            budget_updated_at: Instant::now(),
        };
        let t0 = state.budget_updated_at;

        // Drop to 30 Hz -> 9.0 B/s
        let mut degraded_median = CachedMedian::default();
        degraded_median.update(&VecDeque::from([30.0, 30.0, 30.0, 30.0]));
        state.update_adaptive_rate(&degraded_median, t0);
        assert!((state.effective_byte_rate - 9.0).abs() < 1e-6);

        // Partial recovery to 59 Hz -> 17.7 B/s (within 0.5 B/s hysteresis of 18.0)
        let mut partial_recovery_median = CachedMedian::default();
        partial_recovery_median.update(&VecDeque::from([59.0, 59.0, 59.0, 59.0]));
        state.update_adaptive_rate(&partial_recovery_median, t0 + Duration::from_secs(1));
        assert!((state.effective_byte_rate - 17.7).abs() < 1e-6);

        // Full recovery to 60 Hz -> exact 18.0 B/s even though delta (0.3) < hysteresis (0.5)
        let mut full_recovery_median = CachedMedian::default();
        full_recovery_median.update(&VecDeque::from([60.0, 60.0, 60.0, 60.0]));
        state.update_adaptive_rate(&full_recovery_median, t0 + Duration::from_secs(2));
        assert_eq!(state.effective_byte_rate, DEFAULT_REMOTE_BYTE_RATE);
    }

    #[test]
    fn remote_reconnect_cooldown_escalates_and_uses_observed_sim_hz() {
        assert_eq!(remote_reconnect_cooldown(0, None), Duration::from_secs(11));
        assert_eq!(remote_reconnect_cooldown(1, None), Duration::from_secs(22));
        assert_eq!(remote_reconnect_cooldown(2, None), Duration::from_secs(44));
        assert_eq!(remote_reconnect_cooldown(3, None), Duration::from_secs(60));

        // 30 Hz -> 600/30 + 1.5 = 21.5s; 24 Hz -> 26.5s; 60 Hz -> 11.5s; invalid -> 11s
        assert_eq!(
            remote_reconnect_cooldown(0, Some(30.0)),
            Duration::from_secs_f64(21.5)
        );
        assert_eq!(
            remote_reconnect_cooldown(0, Some(24.0)),
            Duration::from_secs_f64(26.5)
        );
        assert_eq!(
            remote_reconnect_cooldown(0, Some(60.0)),
            Duration::from_secs_f64(11.5)
        );
        assert_eq!(
            remote_reconnect_cooldown(0, Some(f64::NAN)),
            Duration::from_secs(11)
        );
        assert_eq!(
            reconnect_delay_with_cooldown(
                2,
                true,
                Duration::ZERO,
                remote_reconnect_cooldown(2, Some(24.0)),
            ),
            Duration::from_secs(2)
        );
        assert_eq!(
            reconnect_delay_with_cooldown(
                2,
                false,
                Duration::from_secs(1),
                remote_reconnect_cooldown(1, None),
            ),
            Duration::from_secs(21)
        );
    }

    #[test]
    fn name_animation_frames_skips_empty_custom_frames_and_falls_back_safely() {
        let custom = vec![
            "a\nb".to_string(),
            "🚀".to_string(),
            "ABCDEFGHIJKLMNOPQRST".to_string(),
            String::new(),
        ];
        let frames = name_animation_frames("SafeBase", None, Some(&custom)).unwrap();
        assert_eq!(frames, vec!["ab", "ABCDEFGHIJKLMNO"]);

        let all_empty = vec!["🚀".to_string(), "\n\t".to_string()];
        assert_eq!(
            name_animation_frames("SafeBase", None, Some(&all_empty)).unwrap(),
            vec!["SafeBase"]
        );
        assert_eq!(
            name_animation_frames("🚀", None, Some(&all_empty)).unwrap(),
            vec!["NewtonBot"]
        );

        let args = vec![
            "bot".to_string(),
            "127.0.0.1".to_string(),
            "--name".to_string(),
            String::new(),
        ];
        assert!(matches!(parse_cli_args(&args, false), Err(2)));
    }
}
