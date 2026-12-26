//! Parallelized trajectory simulation, precomputed gravity grids, and
//! informed/hidden/slingshot planning algorithms.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::adaptive_gravity::AdaptiveTiles;
use crate::gravity::{
    GravityEvalContext, GravityField, GravitySnapshot, PlanetRegion, SnapshotGravityEval,
    WorkerGravityCache,
};
use crate::protocol::{
    angle_delta_deg, canon_f64_bits, wire_angle_4dp, Planet, Point, ARENA_MARGIN, BATTLEFIELD_H,
    BATTLEFIELD_W, EARLY_HIT_RADIUS_SQ, ENERGY_RESERVE, PLAYER_RADIUS, PLAYER_RADIUS_SQ,
};
use crate::thread_pool::global_pool;
use crate::visible_refinement::{
    affordable_speed_tiers, constrained_horizon_frames, preserve_seed_angles, refine_wire_speed,
    EvaluationInput, EvaluationResult, RefinementRequest,
};

#[path = "strategy/direct_root.rs"]
mod direct_root;

pub const SHOT_SPEEDS: &[f64] = &[5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0];
pub const LEARNED_MIN_PATHS: usize = 12;
pub const LEARNED_MIN_CONFIDENCE: f64 = 0.65;

pub const SLINGSHOT_FLYBY_MARGIN: f64 = 65.0;
pub const SLINGSHOT_MIN_SWEEP: f64 = 0.85;
pub const SLINGSHOT_MIN_BEND: f64 = 0.22;
pub const SLINGSHOT_DEEP_SWEEP: f64 = 1.50;
pub const SLINGSHOT_DEEP_BEND: f64 = 0.35;

const WINDOW_BRACKET_OFFSETS: &[f64] = &[
    -0.70, -0.48, -0.32, -0.20, -0.12, -0.07, -0.035, -0.015, 0.015, 0.035, 0.07, 0.12, 0.20, 0.32,
    0.48, 0.70,
];

const INF_GW: usize = 290;
const INF_GH: usize = 208;
const INF_XMIN: f64 = -500.0;
const INF_YMIN: f64 = -500.0;
const INF_INV: f64 = 0.1;

const HID_GW: usize = 145;
const HID_GH: usize = 104;
const HID_XMIN: f64 = -500.0;
const HID_YMIN: f64 = -500.0;
const HID_INV: f64 = 0.05;

const HIDDEN_EXPECTED_PLANETS: usize = 24;
const HIDDEN_MATURE_FAST_SPEEDS: &[f64] = &[20.0, 15.0, 25.0, 12.0, 30.0, 10.0, 40.0, 50.0];
const HIDDEN_MATURE_PLANET_TOLERANCE: f64 = 0.05;
const HIDDEN_MATURE_MASS_REL_TOLERANCE: f64 = 0.002;

pub const HIDDEN_CHEAP_VERIFIED_MIN_SPEED: f64 = 8.0;
pub const HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT: f64 = 42.0;

/// Enforces the learned-field minimum speed while permitting only fast, verified cheap hits.
pub fn hidden_speed_allowed(
    speed: f64,
    learned_field: bool,
    verified_hit: bool,
    flight_frames: f64,
    enforce_speed_10: bool,
) -> bool {
    if !enforce_speed_10 {
        return speed >= 5.0;
    }
    if speed >= 10.0 {
        return true;
    }
    speed >= HIDDEN_CHEAP_VERIFIED_MIN_SPEED
        && learned_field
        && verified_hit
        && flight_frames.is_finite()
        && flight_frames > 0.0
        && flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
}

/// Energy preference used only by the hidden learned-field solver.
pub fn speed_cost_weight(energy: f64, live_enemies: usize, fast_multishot: bool) -> f64 {
    if energy >= 60.0 {
        0.04
    } else if fast_multishot {
        if energy < 35.0 {
            0.38
        } else {
            0.24
        }
    } else if live_enemies >= 2 && energy < 32.0 {
        0.22
    } else {
        0.12
    }
}

/// Whether a verified >=15-speed plan must outrank a cheaper opener.
pub fn should_keep_fast_opener(
    energy: f64,
    loses_incoming_race: bool,
    slow_flight_frames: f64,
    fast_flight_frames: f64,
) -> bool {
    energy >= 60.0
        || loses_incoming_race
        || !slow_flight_frames.is_finite()
        || !fast_flight_frames.is_finite()
        || slow_flight_frames > 30.0
        || slow_flight_frames - fast_flight_frames > 8.0
}

pub fn hidden_speed_selection_cost(
    speed: f64,
    flight_frames: f64,
    energy: f64,
    live_enemies: usize,
    fast_multishot: bool,
) -> f64 {
    hidden_flight_penalty(flight_frames)
        + speed_cost_weight(energy, live_enemies, fast_multishot) * speed
}

fn incoming_speed_pressure(context: &AimContext, target_index: usize) -> bool {
    let Some(Some((_, certainty))) = context.enemy_incoming.get(target_index) else {
        return false;
    };
    if !certainty.is_finite() || *certainty <= 0.0 {
        return false;
    }
    let Some(target) = context.enemies.get(target_index) else {
        return false;
    };
    let distance = context.origin.dist(*target);
    let fast_penalty = incoming_race_penalty(context.enemy_incoming[target_index], distance / 20.0);
    let slower_penalty =
        incoming_race_penalty(context.enemy_incoming[target_index], distance / 10.0);
    slower_penalty > fast_penalty
}

pub(crate) fn hidden_speed_order(
    context: &AimContext,
    energy: f64,
    fast_multishot: bool,
) -> Vec<f64> {
    const SURPLUS_ORDER: &[f64] = &[20.0, 15.0, 25.0, 12.0, 30.0, 10.0, 40.0, 50.0];
    const RACE_ORDER: &[f64] = &[20.0, 15.0, 25.0, 12.0, 10.0, 8.0, 30.0];
    const FOLLOWUP_ORDER: &[f64] = &[10.0, 8.0, 12.0, 15.0, 20.0];
    const OPENER_ORDER: &[f64] = &[20.0, 15.0, 12.0, 10.0, 8.0];
    let active_race = context.competitive_pressure
        || context
            .enemies
            .iter()
            .enumerate()
            .any(|(index, _)| incoming_speed_pressure(context, index));
    let order = if energy >= 60.0 {
        SURPLUS_ORDER
    } else if fast_multishot {
        FOLLOWUP_ORDER
    } else if active_race {
        RACE_ORDER
    } else {
        OPENER_ORDER
    };
    order
        .iter()
        .copied()
        .filter(|speed| *speed <= energy)
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct AimContext {
    pub origin: Point,
    pub enemies: Vec<Point>,
    pub shot_number: usize,
    pub min_slingshots: usize,
    pub enemy_weights: Vec<f64>,
    pub enemy_incoming: Vec<Option<(f64, f64)>>,
    pub competitive_pressure: bool,
    pub blocked_enemies: Vec<Point>,
}

impl AimContext {
    pub(crate) fn prefer_economical_opener(&self, energy: f64) -> bool {
        self.enemies.len() > 1 && energy < 35.0 && self.min_slingshots == 0
    }

    pub fn new(
        origin: Point,
        enemies: Vec<Point>,
        shot_number: usize,
        min_slingshots: usize,
    ) -> Self {
        Self {
            origin,
            enemies,
            shot_number,
            min_slingshots,
            enemy_weights: Vec::new(),
            enemy_incoming: Vec::new(),
            competitive_pressure: false,
            blocked_enemies: Vec::new(),
        }
    }
}

/// Rank penalty for a candidate shot that is unlikely to reach a target first.
pub fn incoming_race_penalty(race_hint: Option<(f64, f64)>, own_flight_frames: f64) -> f64 {
    let Some((eta_frames, certainty)) = race_hint else {
        return 0.0;
    };
    if !eta_frames.is_finite() || !certainty.is_finite() || !own_flight_frames.is_finite() {
        return 0.0;
    }
    if own_flight_frames + 6.0 < eta_frames {
        return 0.0;
    }
    let lag = (own_flight_frames + 6.0 - eta_frames).max(0.0);
    let lag_scale = (lag / 14.0).clamp(0.30, 1.60);
    certainty.clamp(0.0, 1.0) * lag_scale * 24.0
}

/// Hidden-mode preference for short shots, especially once the learned field is mature.
pub fn hidden_flight_penalty(flight_frames: f64) -> f64 {
    if !flight_frames.is_finite() || flight_frames <= 0.0 {
        return 0.0;
    }
    if flight_frames < 60.0 {
        0.09 * flight_frames
    } else {
        0.09 * 60.0 + 0.24 * (flight_frames - 60.0) + 0.40 * (flight_frames - 100.0).max(0.0)
    }
}

#[derive(Debug, Clone)]
pub struct ShotTrajectory {
    pub context: AimContext,
    pub speed: f64,
    pub timestep: f64,
    pub max_frames: Option<f64>,
    pub first_target_frame: Option<f64>,
}

impl ShotTrajectory {
    pub fn new(context: AimContext, speed: f64) -> Self {
        Self {
            context,
            speed,
            timestep: 1.0,
            max_frames: None,
            first_target_frame: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotPlan {
    pub angle: f64,
    pub speed: f64,
    pub learned_field: bool,
    pub target: Point,
    pub slingshots: usize,
    pub flight_frames: f64,
    pub exact_planets: Option<Vec<Planet>>,
    pub exact_collision_radii: Option<Vec<f64>>,
}

impl ShotPlan {
    pub fn new(angle: f64, speed: f64, learned_field: bool, target: Point) -> Self {
        Self {
            angle,
            speed,
            learned_field,
            target,
            slingshots: 0,
            flight_frames: 0.0,
            exact_planets: None,
            exact_collision_radii: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SimEvalResult {
    pub miss: f64,
    pub signed_miss: f64,
    pub confidence: f64,
    pub flight_frames: f64,
    pub min_planet_clearance: f64,
    pub target_index: i32,
    pub slingshots: i32,
    pub max_slingshots: i32,
}

#[derive(Debug, Clone)]
pub struct InformedGrid {
    key_planets: Vec<(f64, f64, f64, f64)>,
    ax: Vec<f32>,
    ay: Vec<f32>,
    close_mask: Vec<u64>,
    flyby_mask: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct HiddenGrid {
    field_id: u64,
    planet_version: usize,
    total_samples: usize,
    cells_len: usize,
    adaptive_enabled: bool,
    rax: Vec<f32>,
    ray: Vec<f32>,
    cov: Vec<f32>,
    tax: Vec<f32>,
    tay: Vec<f32>,
    conf: Vec<f32>,
    adaptive_tiles: AdaptiveTiles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenGridMode {
    Fixed,
    Adaptive,
}

impl HiddenGridMode {
    const fn adaptive_enabled(self) -> bool {
        matches!(self, Self::Adaptive)
    }
}

impl HiddenGrid {
    pub fn adaptive_tile_bounds(&self) -> Vec<(f64, f64, f64)> {
        self.adaptive_tiles.active_bounds()
    }

    pub const fn adaptive_base_grid() -> (f64, f64, f64, usize, usize) {
        (
            HID_XMIN + 0.5 / HID_INV,
            HID_YMIN + 0.5 / HID_INV,
            1.0 / HID_INV,
            HID_GW,
            HID_GH,
        )
    }

    pub fn adaptive_enabled(&self) -> bool {
        self.adaptive_enabled
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PlannerGridMetadata {
    pub x: f64,
    pub y: f64,
    pub step: f64,
    pub columns: usize,
    pub rows: usize,
    pub tiles: Vec<[f64; 5]>,
}

/// Returns metadata for the exact cached grid identity without building or refitting it.
pub fn cached_hidden_grid_metadata(gravity: &GravityField) -> Option<PlannerGridMetadata> {
    let mode = if gravity.runtime_config().hidden_adaptive_grid {
        HiddenGridMode::Adaptive
    } else {
        HiddenGridMode::Fixed
    };
    cached_hidden_grid_metadata_with_mode(gravity, mode)
}

/// Returns metadata for the exact cached grid identity and explicit sampler mode.
pub fn cached_hidden_grid_metadata_with_mode(
    gravity: &GravityField,
    mode: HiddenGridMode,
) -> Option<PlannerGridMetadata> {
    let adaptive_enabled = mode.adaptive_enabled();
    let guard = hidden_grid_cache().try_lock().ok()?;
    let grid = guard.as_ref()?;
    if grid.field_id != gravity.id
        || grid.planet_version != gravity.planet_version
        || grid.total_samples != gravity.samples
        || grid.cells_len != gravity.cells.len()
        || grid.adaptive_enabled != adaptive_enabled
    {
        return None;
    }
    let (x, y, step, columns, rows) = HiddenGrid::adaptive_base_grid();
    let tiles = if grid.adaptive_enabled {
        grid.adaptive_tiles
            .active_metadata()
            .into_iter()
            .map(|(x, y, size, step, offset)| [x, y, size, step, offset])
            .collect()
    } else {
        Vec::new()
    };
    Some(PlannerGridMetadata {
        x,
        y,
        step,
        columns,
        rows,
        tiles,
    })
}

#[cfg(test)]
mod planner_grid_snapshot_tests {
    use super::{cached_hidden_grid_metadata, hidden_grid_cache, sync_hidden_grid};
    use crate::gravity::GravityField;
    use crate::runtime_config::RuntimeConfig;

    #[test]
    fn planner_metadata_lookup_does_not_wait_for_cache_lock() {
        let gravity = GravityField::new();
        let _guard = hidden_grid_cache().lock().unwrap();
        assert!(cached_hidden_grid_metadata(&gravity).is_none());
    }

    #[test]
    fn installed_runtime_config_controls_grid_and_survives_clear() {
        let mut gravity = GravityField::new();
        let cfg = RuntimeConfig {
            hidden_adaptive_grid: true,
            ..RuntimeConfig::default()
        };
        gravity.set_runtime_config(cfg);

        // Even if process env does not enable NW_HIDDEN_ADAPTIVE_GRID, installed config wins.
        let (_, grid) = sync_hidden_grid(&mut gravity);
        assert!(grid.adaptive_enabled());
        assert!(cached_hidden_grid_metadata(&gravity).is_some());

        gravity.clear();
        assert_eq!(gravity.configured_runtime_config(), Some(cfg));
    }
}

static INFORMED_GRID_CACHE: OnceLock<Mutex<Option<Arc<InformedGrid>>>> = OnceLock::new();
static HIDDEN_GRID_CACHE: OnceLock<Mutex<Option<Arc<HiddenGrid>>>> = OnceLock::new();
static HIDDEN_MATURE_GRID_CACHE: OnceLock<Mutex<Option<MatureHiddenGridCache>>> = OnceLock::new();

#[allow(clippy::type_complexity)]
static SLINGSHOT_CORRIDOR_CACHE: OnceLock<
    Mutex<
        VecDeque<(
            (Point, Vec<Planet>, usize, Point),
            Vec<(f64, f64, f64, usize, f64)>,
        )>,
    >,
> = OnceLock::new();

fn informed_grid_cache() -> &'static Mutex<Option<Arc<InformedGrid>>> {
    INFORMED_GRID_CACHE.get_or_init(|| Mutex::new(None))
}

fn hidden_grid_cache() -> &'static Mutex<Option<Arc<HiddenGrid>>> {
    HIDDEN_GRID_CACHE.get_or_init(|| Mutex::new(None))
}

#[derive(Clone)]
struct MatureHiddenGridCache {
    field_id: u64,
    samples: usize,
    cells_len: usize,
    planets: Vec<(f64, f64, f64, f64)>,
    grid: Arc<HiddenGrid>,
}

fn hidden_mature_grid_cache() -> &'static Mutex<Option<MatureHiddenGridCache>> {
    HIDDEN_MATURE_GRID_CACHE.get_or_init(|| Mutex::new(None))
}

fn mature_planet_key_matches(
    cached: &[(f64, f64, f64, f64)],
    current: &[(f64, f64, f64, f64)],
) -> bool {
    cached.len() == current.len()
        && cached.iter().zip(current).all(|(old, new)| {
            let old_radius = old.2.max(0.0).sqrt();
            let new_radius = new.2.max(0.0).sqrt();
            let mass_scale = old.3.abs().max(new.3.abs()).max(1.0);
            (old.0 - new.0).abs() <= HIDDEN_MATURE_PLANET_TOLERANCE
                && (old.1 - new.1).abs() <= HIDDEN_MATURE_PLANET_TOLERANCE
                && (old_radius - new_radius).abs() <= HIDDEN_MATURE_PLANET_TOLERANCE
                && (old.3 - new.3).abs() <= mass_scale * HIDDEN_MATURE_MASS_REL_TOLERANCE
        })
}

fn hidden_mature_speed_order(
    context: &AimContext,
    energy: f64,
    min_slingshots: usize,
    fast_multishot: bool,
) -> Vec<f64> {
    if min_slingshots == 0 {
        return hidden_speed_order(context, energy, fast_multishot);
    }
    let affordable = affordable_speed_tiers(energy, min_slingshots);
    HIDDEN_MATURE_FAST_SPEEDS
        .iter()
        .copied()
        .filter(|speed| affordable.iter().any(|allowed| allowed == speed))
        .collect()
}

fn sync_mature_hidden_grid(
    gravity: &mut GravityField,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    sync_mature_hidden_grid_eval(gravity)
}

fn sync_mature_hidden_grid_eval<G: GravityEvalContext>(
    gravity: &mut G,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    let field_id = gravity.field_id();
    let samples = gravity.samples();
    let cells_len = gravity.cells_len();
    let current_planets = gravity.planet_tuple();
    let adaptive_enabled = gravity.runtime_config().hidden_adaptive_grid;
    {
        let guard = hidden_mature_grid_cache().lock().unwrap();
        if let Some(cached) = guard.as_ref() {
            if cached.field_id == field_id
                && cached.cells_len == cells_len
                && samples == cached.samples
                && cached.grid.adaptive_enabled == adaptive_enabled
                && cached.grid.total_samples == samples
                && mature_planet_key_matches(&cached.planets, &current_planets)
            {
                return (current_planets, Arc::clone(&cached.grid));
            }
        }
    }

    let (planets, grid) = sync_hidden_grid_eval(gravity);
    let mut guard = hidden_mature_grid_cache().lock().unwrap();
    *guard = Some(MatureHiddenGridCache {
        field_id,
        samples,
        cells_len,
        planets: planets.clone(),
        grid: Arc::clone(&grid),
    });
    (planets, grid)
}

fn slingshot_corridor_cache() -> &'static Mutex<
    VecDeque<(
        (Point, Vec<Planet>, usize, Point),
        Vec<(f64, f64, f64, usize, f64)>,
    )>,
> {
    SLINGSHOT_CORRIDOR_CACHE.get_or_init(|| Mutex::new(VecDeque::new()))
}

fn get_or_build_informed_grid(planets: &[Planet]) -> Arc<InformedGrid> {
    let n = planets.len().min(64);
    let key: Vec<(f64, f64, f64, f64)> = planets[..n]
        .iter()
        .map(|p| (p.x, p.y, p.radius, p.mass))
        .collect();
    {
        let guard = informed_grid_cache().lock().unwrap();
        if let Some(ref grid) = *guard {
            if grid.key_planets == key {
                return Arc::clone(grid);
            }
        }
    }

    struct GridBuildCtx {
        px: Vec<f64>,
        py: Vec<f64>,
        pm: Vec<f64>,
        close_sq: Vec<f64>,
        flyby_sq: Vec<f64>,
    }
    let ctx = Arc::new(GridBuildCtx {
        px: key.iter().map(|p| p.0).collect(),
        py: key.iter().map(|p| p.1).collect(),
        pm: key.iter().map(|p| p.3).collect(),
        close_sq: key.iter().map(|p| (p.2 + 28.0).powi(2)).collect(),
        flyby_sq: key.iter().map(|p| (p.2 + 90.0).powi(2)).collect(),
    });

    let rows = global_pool().par_map(INF_GH, 8, ctx, |ctx, gy| {
        let y = INF_YMIN + gy as f64 * 10.0;
        let mut row_ax = Vec::with_capacity(INF_GW);
        let mut row_ay = Vec::with_capacity(INF_GW);
        let mut row_cm = Vec::with_capacity(INF_GW);
        let mut row_fm = Vec::with_capacity(INF_GW);
        let n_p = ctx.px.len();
        for gx in 0..INF_GW {
            let x = INF_XMIN + gx as f64 * 10.0;
            let mut ax = 0.0;
            let mut ay = 0.0;
            let mut cmask = 0u64;
            let mut fmask = 0u64;
            for i in 0..n_p {
                let dx = ctx.px[i] - x;
                let dy = ctx.py[i] - y;
                let raw_d2 = dx * dx + dy * dy;
                if raw_d2 <= ctx.flyby_sq[i] {
                    fmask |= 1u64 << i;
                    if raw_d2 <= ctx.close_sq[i] {
                        cmask |= 1u64 << i;
                    }
                }
                let d2 = raw_d2.max(100.0).max(1e-6);
                let inv_d = 1.0 / d2.sqrt();
                let f = ctx.pm[i] * inv_d * inv_d * inv_d;
                ax += dx * f;
                ay += dy * f;
            }
            row_ax.push(ax as f32);
            row_ay.push(ay as f32);
            row_cm.push(cmask);
            row_fm.push(fmask);
        }
        (row_ax, row_ay, row_cm, row_fm)
    });

    let total = INF_GW * INF_GH;
    let mut ax = Vec::with_capacity(total);
    let mut ay = Vec::with_capacity(total);
    let mut close_mask = Vec::with_capacity(total);
    let mut flyby_mask = Vec::with_capacity(total);
    for (rax, ray, rcm, rfm) in rows {
        ax.extend(rax);
        ay.extend(ray);
        close_mask.extend(rcm);
        flyby_mask.extend(rfm);
    }

    let built = Arc::new(InformedGrid {
        key_planets: key,
        ax,
        ay,
        close_mask,
        flyby_mask,
    });
    let mut guard = informed_grid_cache().lock().unwrap();
    *guard = Some(Arc::clone(&built));
    built
}

pub fn sync_hidden_grid(
    gravity: &mut GravityField,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    sync_hidden_grid_eval(gravity)
}

/// Builds or reuses the hidden sampler from an immutable snapshot and worker-local cache.
pub fn sync_hidden_grid_snapshot(
    snapshot: &GravitySnapshot,
    cache: &mut WorkerGravityCache,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    let mut eval = SnapshotGravityEval::new(snapshot, cache);
    sync_hidden_grid_eval(&mut eval)
}

fn sync_hidden_grid_eval<G: GravityEvalContext>(
    gravity: &mut G,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    let mode = if gravity.runtime_config().hidden_adaptive_grid {
        HiddenGridMode::Adaptive
    } else {
        HiddenGridMode::Fixed
    };
    sync_hidden_grid_with_mode_eval(gravity, mode)
}

/// Builds or reuses the hidden sampler for a caller-selected prediction mode.
pub fn sync_hidden_grid_with_mode(
    gravity: &mut GravityField,
    mode: HiddenGridMode,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    sync_hidden_grid_with_mode_eval(gravity, mode)
}

/// Builds or reuses the hidden sampler for an explicit mode using an immutable snapshot.
pub fn sync_hidden_grid_with_mode_snapshot(
    snapshot: &GravitySnapshot,
    cache: &mut WorkerGravityCache,
    mode: HiddenGridMode,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    let mut eval = SnapshotGravityEval::new(snapshot, cache);
    sync_hidden_grid_with_mode_eval(&mut eval, mode)
}

fn sync_hidden_grid_with_mode_eval<G: GravityEvalContext>(
    gravity: &mut G,
    mode: HiddenGridMode,
) -> (Vec<(f64, f64, f64, f64)>, Arc<HiddenGrid>) {
    let field_id = gravity.field_id();
    let pver = gravity.planet_version();
    let samples = gravity.samples();
    let cells_len = gravity.cells_len();
    let adaptive_enabled = mode.adaptive_enabled();
    let planets = gravity.planet_tuple();
    {
        let guard = hidden_grid_cache().lock().unwrap();
        if let Some(ref grid) = *guard {
            if grid.field_id == field_id
                && grid.planet_version == pver
                && grid.total_samples == samples
                && grid.cells_len == cells_len
                && grid.adaptive_enabled == adaptive_enabled
            {
                return (planets, Arc::clone(grid));
            }
        }
    }

    let cell_list = gravity.shared_cell_residuals_list();
    let adaptive_tiles = if adaptive_enabled {
        let adaptive_samples = gravity.adaptive_residual_samples();
        AdaptiveTiles::build(&adaptive_samples)
    } else {
        AdaptiveTiles::empty()
    };
    let n_planets = planets.len().min(64);

    // Index 50x50 cells covering xi in [-12..51], yi in [-12..35]
    let mut buckets: Vec<Vec<(f64, f64, f64, f64, f64, usize)>> = vec![Vec::new(); 64 * 48];
    for &(cx, cy, rx, ry, rel, cnt) in cell_list.iter().take(2048) {
        let bxi = (cx / 50.0).floor() as i32 + 12;
        let byi = (cy / 50.0).floor() as i32 + 12;
        if (0..64).contains(&bxi) && (0..48).contains(&byi) {
            buckets[(byi as usize) * 64 + (bxi as usize)].push((cx, cy, rx, ry, rel, cnt));
        }
    }

    struct HidBuildCtx {
        planets: Vec<(f64, f64, f64, f64)>,
        buckets: Vec<Vec<(f64, f64, f64, f64, f64, usize)>>,
        disable_residual: bool,
    }
    let ctx = Arc::new(HidBuildCtx {
        planets: planets[..n_planets].to_vec(),
        buckets,
        disable_residual: n_planets >= HIDDEN_EXPECTED_PLANETS && !adaptive_enabled,
    });

    let rows = global_pool().par_map(HID_GH, 4, ctx, |ctx, gy| {
        let base_conf = (0.024 * ctx.planets.len() as f64).min(0.55);
        let conf_scale = 1.0 - base_conf;
        let inv_cell_sq = 1.0 / (85.0 * 85.0);

        let qy = HID_YMIN + (gy as f64 + 0.5) * 20.0;
        let cy_i = (qy / 50.0).floor() as i32;
        let qxs: [f64; HID_GW] = std::array::from_fn(|gx| HID_XMIN + (gx as f64 + 0.5) * 20.0);
        let qys = [qy; HID_GW];
        let mut planet_ax = [0.0; HID_GW];
        let mut planet_ay = [0.0; HID_GW];
        crate::simd_gravity::gravity_accelerations(
            &qxs,
            &qys,
            &ctx.planets,
            &mut planet_ax,
            &mut planet_ay,
        );

        let mut r_rax = Vec::with_capacity(HID_GW);
        let mut r_ray = Vec::with_capacity(HID_GW);
        let mut r_cov = Vec::with_capacity(HID_GW);
        let mut r_tax = Vec::with_capacity(HID_GW);
        let mut r_tay = Vec::with_capacity(HID_GW);
        let mut r_conf = Vec::with_capacity(HID_GW);

        for gx in 0..HID_GW {
            let qx = qxs[gx];
            let cx_i = (qx / 50.0).floor() as i32;
            let mut wx = 0.0;
            let mut wy = 0.0;
            let mut wt = 0.0;
            let mut cov = 0.0;
            let mut wide_wx = 0.0;
            let mut wide_wy = 0.0;
            let mut wide_wt = 0.0;

            for xi in (cx_i - 2)..=(cx_i + 2) {
                let bxi = xi + 12;
                if !(0..64).contains(&bxi) {
                    continue;
                }
                for yi in (cy_i - 2)..=(cy_i + 2) {
                    let byi = yi + 12;
                    if !(0..48).contains(&byi) {
                        continue;
                    }
                    let bucket = &ctx.buckets[(byi as usize) * 64 + (bxi as usize)];
                    for &(cell_cx, cell_cy, cell_rx, cell_ry, cell_rel, cell_cnt) in bucket {
                        let d2 = (qx - cell_cx).powi(2) + (qy - cell_cy).powi(2);
                        let kernel = 1.0 / (1.0 + 2.0 * d2 * inv_cell_sq);
                        let w = kernel * cell_rel;
                        wx += cell_rx * w;
                        wy += cell_ry * w;
                        wt += kernel;
                        let cnt_f = (cell_cnt as f64 / 4.0).min(1.0);
                        cov += kernel * cnt_f;
                    }
                }
            }
            if wt < 0.4 {
                for xi in (cx_i - 4)..=(cx_i + 4) {
                    let bxi = xi + 12;
                    if !(0..64).contains(&bxi) {
                        continue;
                    }
                    for yi in (cy_i - 4)..=(cy_i + 4) {
                        if (xi - cx_i).abs() <= 2 && (yi - cy_i).abs() <= 2 {
                            continue;
                        }
                        let byi = yi + 12;
                        if !(0..48).contains(&byi) {
                            continue;
                        }
                        let bucket = &ctx.buckets[(byi as usize) * 64 + (bxi as usize)];
                        for &(cell_cx, cell_cy, cell_rx, cell_ry, cell_rel, _) in bucket {
                            let d2 = (qx - cell_cx).powi(2) + (qy - cell_cy).powi(2);
                            let kernel = 1.0 / (1.0 + d2 / (180.0 * 180.0));
                            let w = kernel * cell_rel;
                            wide_wx += cell_rx * w;
                            wide_wy += cell_ry * w;
                            wide_wt += w;
                        }
                    }
                }
            }
            let (mut rax, mut ray, rcov) = if wt > 0.0 {
                let shrink = wt + 0.28;
                (wx / shrink, wy / shrink, (cov * 0.6).min(1.0))
            } else {
                (0.0, 0.0, 0.0)
            };
            if wt < 0.4 && wide_wt > 0.0 {
                let blend = 0.25 * (1.0 - wt / 0.4).clamp(0.0, 1.0);
                rax += blend * wide_wx / wide_wt;
                ray += blend * wide_wy / wide_wt;
            }
            if ctx.disable_residual {
                rax = 0.0;
                ray = 0.0;
            }
            let c = (base_conf + conf_scale * rcov).min(1.0);
            r_rax.push(rax as f32);
            r_ray.push(ray as f32);
            r_cov.push(rcov as f32);
            r_tax.push((planet_ax[gx] + rax) as f32);
            r_tay.push((planet_ay[gx] + ray) as f32);
            r_conf.push(c as f32);
        }
        (r_rax, r_ray, r_cov, r_tax, r_tay, r_conf)
    });

    let total = HID_GW * HID_GH;
    let mut rax = Vec::with_capacity(total);
    let mut ray = Vec::with_capacity(total);
    let mut cov = Vec::with_capacity(total);
    let mut tax = Vec::with_capacity(total);
    let mut tay = Vec::with_capacity(total);
    let mut conf = Vec::with_capacity(total);
    for (a, b, c, d, e, f) in rows {
        rax.extend(a);
        ray.extend(b);
        cov.extend(c);
        tax.extend(d);
        tay.extend(e);
        conf.extend(f);
    }

    let built = Arc::new(HiddenGrid {
        field_id,
        planet_version: pver,
        total_samples: samples,
        cells_len,
        adaptive_enabled,
        rax,
        ray,
        cov,
        tax,
        tay,
        conf,
        adaptive_tiles,
    });
    let mut guard = hidden_grid_cache().lock().unwrap();
    *guard = Some(Arc::clone(&built));
    (planets, built)
}

#[inline]
fn closest_segment_sq(
    x: f64,
    y: f64,
    sdx: f64,
    sdy: f64,
    seg_sq: f64,
    tx: f64,
    ty: f64,
) -> (f64, f64, f64) {
    if seg_sq > 0.0 {
        let u = ((tx - x) * sdx + (ty - y) * sdy) / seg_sq;
        let frac = u.clamp(0.0, 1.0);
        let dx = x + frac * sdx - tx;
        let dy = y + frac * sdy - ty;
        (dx * dx + dy * dy, dx, dy)
    } else {
        let dx = x - tx;
        let dy = y - ty;
        (dx * dx + dy * dy, dx, dy)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn informed_update_slingshots(
    rx: f64,
    ry: f64,
    sdx: f64,
    sdy: f64,
    d2: f64,
    dx: f64,
    dy: f64,
    mass: f64,
    inv_d: f64,
    vx: f64,
    vy: f64,
    dt: f64,
    v_sq: f64,
    swept: &mut f64,
    bent: &mut f64,
    approached: &mut bool,
) -> bool {
    let radial_dot = rx * sdx + ry * sdy;
    if radial_dot < 0.0 {
        *approached = true;
    }
    if !*approached {
        return false;
    }
    *swept += (rx * sdy - ry * sdx) / d2;
    let f = mass * inv_d * inv_d * inv_d;
    let pax = dx * f;
    let pay = dy * f;
    *bent += (vx * pay - vy * pax).abs() * dt / v_sq;
    (swept.abs() >= SLINGSHOT_MIN_SWEEP && *bent >= SLINGSHOT_MIN_BEND && radial_dot > 0.0)
        || (swept.abs() >= SLINGSHOT_DEEP_SWEEP && *bent >= SLINGSHOT_DEEP_BEND)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn hidden_update_slingshots(
    r0x: f64,
    r0y: f64,
    r1x: f64,
    r1y: f64,
    sdx: f64,
    sdy: f64,
    d2: f64,
    dx: f64,
    dy: f64,
    mass: f64,
    vx: f64,
    vy: f64,
    dt: f64,
    v_sq: f64,
    swept: &mut f64,
    bent: &mut f64,
    approached: &mut bool,
) -> bool {
    let radial_dot = r1x * sdx + r1y * sdy;
    if radial_dot < 0.0 {
        *approached = true;
    }
    if !*approached {
        return false;
    }
    *swept += (r0x * r1y - r0y * r1x).atan2(r0x * r1x + r0y * r1y).abs();
    let inv_d = 1.0 / d2.max(1e-6).sqrt();
    let f = mass * inv_d * inv_d * inv_d;
    let pax = dx * f;
    let pay = dy * f;
    *bent += (vx * pay - vy * pax).abs() * dt / v_sq;
    (swept.abs() >= SLINGSHOT_MIN_SWEEP && *bent >= SLINGSHOT_MIN_BEND && radial_dot > 0.0)
        || (swept.abs() >= SLINGSHOT_DEEP_SWEEP && *bent >= SLINGSHOT_DEEP_BEND)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_informed_single(
    ox: f64,
    oy: f64,
    px: &[f64],
    py: &[f64],
    pr: &[f64],
    pr_sq: &[f64],
    pm: &[f64],
    ex: &[f64],
    ey: &[f64],
    angle: f64,
    speed: f64,
    base_dt: f64,
    max_frames: f64,
    min_slingshots: i32,
    grid: Option<&InformedGrid>,
    first_target_frame: Option<f64>,
) -> SimEvalResult {
    let n_planets = px.len().min(64);
    let n_enemies = ex.len();
    let mut arena_xmin = -ARENA_MARGIN;
    let mut arena_ymin = -ARENA_MARGIN;
    let mut arena_xmax = BATTLEFIELD_W + ARENA_MARGIN;
    let mut arena_ymax = BATTLEFIELD_H + ARENA_MARGIN;
    for i in 0..n_planets {
        arena_xmin = arena_xmin.min(px[i] - 500.0);
        arena_xmax = arena_xmax.max(px[i] + 500.0);
        arena_ymin = arena_ymin.min(py[i] - 500.0);
        arena_ymax = arena_ymax.max(py[i] + 500.0);
    }
    for i in 0..n_enemies {
        arena_xmin = arena_xmin.min(ex[i] - 500.0);
        arena_xmax = arena_xmax.max(ex[i] + 500.0);
        arena_ymin = arena_ymin.min(ey[i] - 500.0);
        arena_ymax = arena_ymax.max(ey[i] + 500.0);
    }

    let mut close_sq = [0.0f64; 64];
    let mut fly_sq = [0.0f64; 64];
    for i in 0..n_planets {
        let fr = pr[i] + 65.0;
        fly_sq[i] = fr * fr;
        let cr = pr[i] + if min_slingshots > 0 { 65.0 } else { 28.0 };
        close_sq[i] = cr * cr;
    }

    let rad = angle.to_radians();
    let mut vx = speed * rad.cos();
    let mut vy = -speed * rad.sin();
    let mut x = ox;
    let mut y = oy;
    let mut ax = 0.0;
    let mut ay = 0.0;
    let mut near_planet = false;
    for i in 0..n_planets {
        let dx = px[i] - x;
        let dy = py[i] - y;
        let d2 = dx * dx + dy * dy;
        if d2 <= close_sq[i] {
            near_planet = true;
        }
        let floor_d2 = d2.max(1e-6);
        let inv_d = 1.0 / floor_d2.sqrt();
        let f = pm[i] * inv_d * inv_d * inv_d;
        ax += dx * f;
        ay += dy * f;
    }

    let mut swept = [0.0f64; 64];
    let mut bent = [0.0f64; 64];
    let mut approached = [false; 64];
    let mut completed_mask = 0u64;
    let mut slingshots = 0i32;
    let mut left_source = false;

    let mut best_sq = 1e30f64;
    let mut best_signed_sq = 0.0f64;
    let mut best_signed_positive = true;
    let mut best_signed_valid = false;
    let mut best_target = 0usize;
    let mut best_frame = 1.0f64;
    let mut best_slingshots = 0i32;
    let mut t_frame = 0.0f64;

    while t_frame < max_frames {
        let dt = if base_dt > 0.25 && near_planet {
            0.25
        } else {
            base_dt
        };
        let dt_half = 0.5 * dt;
        let dt_sq_half = 0.5 * dt * dt;

        let nx = x + vx * dt + ax * dt_sq_half;
        let ny = y + vy * dt + ay * dt_sq_half;
        if nx < arena_xmin || nx > arena_xmax || ny < arena_ymin || ny > arena_ymax {
            break;
        }
        let sdx = nx - x;
        let sdy = ny - y;
        let seg_sq = sdx * sdx + sdy * sdy;
        let v_sq = (vx * vx + vy * vy).max(1e-6);
        t_frame += dt;

        let mut nax = 0.0;
        let mut nay = 0.0;
        let mut crashed = false;

        let used_grid = if let Some(g) = grid {
            let gx = ((nx - INF_XMIN) * INF_INV) as isize;
            let gy = ((ny - INF_YMIN) * INF_INV) as isize;
            if gx >= 0 && gx < (INF_GW - 1) as isize && gy >= 0 && gy < (INF_GH - 1) as isize {
                let cell_idx = (gy as usize) * INF_GW + (gx as usize);
                let step_mask = if min_slingshots > 0 {
                    g.flyby_mask[cell_idx]
                } else {
                    g.close_mask[cell_idx]
                };
                if step_mask == 0 {
                    near_planet = false;
                    let fx = (nx - INF_XMIN) * INF_INV - gx as f64;
                    let fy = (ny - INF_YMIN) * INF_INV - gy as f64;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    nax = w00 * g.ax[cell_idx] as f64
                        + w10 * g.ax[cell_idx + 1] as f64
                        + w01 * g.ax[cell_idx + INF_GW] as f64
                        + w11 * g.ax[cell_idx + INF_GW + 1] as f64;
                    nay = w00 * g.ay[cell_idx] as f64
                        + w10 * g.ay[cell_idx + 1] as f64
                        + w01 * g.ay[cell_idx + INF_GW] as f64
                        + w11 * g.ay[cell_idx + INF_GW + 1] as f64;
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if !used_grid {
            near_planet = false;
            for i in 0..n_planets {
                let dx = px[i] - nx;
                let dy = py[i] - ny;
                let d2 = dx * dx + dy * dy;
                let floor_d2 = d2.max(1e-6);
                let inv_d = 1.0 / floor_d2.sqrt();
                let f = pm[i] * inv_d * inv_d * inv_d;
                nax += dx * f;
                nay += dy * f;

                if d2 <= close_sq[i] {
                    near_planet = true;
                    if d2 <= pr_sq[i] {
                        crashed = true;
                        break;
                    }
                    if dt >= 0.2
                        && seg_sq > 0.0
                        && closest_segment_sq(x, y, sdx, sdy, seg_sq, px[i], py[i]).0 <= pr_sq[i]
                    {
                        crashed = true;
                        break;
                    }
                }
                if min_slingshots > 0
                    && (completed_mask & (1u64 << i)) == 0
                    && d2 <= fly_sq[i]
                    && informed_update_slingshots(
                        -dx,
                        -dy,
                        sdx,
                        sdy,
                        d2,
                        dx,
                        dy,
                        pm[i],
                        inv_d,
                        vx,
                        vy,
                        dt,
                        v_sq,
                        &mut swept[i],
                        &mut bent[i],
                        &mut approached[i],
                    )
                {
                    completed_mask |= 1u64 << i;
                    slingshots += 1;
                }
            }
        }

        if crashed {
            let passed_dot = if n_enemies > 0 {
                (nx - ex[best_target]) * vx + (ny - ey[best_target]) * vy
            } else {
                0.0
            };
            if !(best_sq <= 16.0 && best_slingshots >= min_slingshots)
                && !((base_dt > 0.1 || grid.is_some())
                    && best_sq <= 225.0
                    && passed_dot > 0.0
                    && best_slingshots >= min_slingshots)
            {
                best_sq = 1e30;
            }
            break;
        }

        let nvx = vx + (ax + nax) * dt_half;
        let nvy = vy + (ay + nay) * dt_half;

        let src_d2 = (nx - ox).powi(2) + (ny - oy).powi(2);
        if left_source && src_d2 <= 16.0 {
            if best_sq > 16.0 || best_slingshots < min_slingshots {
                best_sq = 1e30;
            }
            break;
        }
        if src_d2 > 25.0 {
            left_source = true;
        }

        if let Some(ftf) = first_target_frame {
            if t_frame <= ftf {
                x = nx;
                y = ny;
                vx = nvx;
                vy = nvy;
                ax = nax;
                ay = nay;
                continue;
            }
        }

        if slingshots < min_slingshots {
            let mut early_hit = false;
            for e in 0..n_enemies {
                let edx0 = nx - ex[e];
                let edy0 = ny - ey[e];
                if edx0 * edx0 + edy0 * edy0 > 3600.0 {
                    continue;
                }
                let d2 = if seg_sq > 0.0 {
                    closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e]).0
                } else {
                    edx0 * edx0 + edy0 * edy0
                };
                if d2 <= EARLY_HIT_RADIUS_SQ {
                    early_hit = true;
                    break;
                }
            }
            if early_hit {
                best_sq = 1e30;
                slingshots = -1;
                break;
            }
        } else {
            for e in 0..n_enemies {
                let mut px_e = nx - ex[e];
                let mut py_e = ny - ey[e];
                let d2_end = px_e * px_e + py_e * py_e;
                if d2_end > best_sq + 3600.0 {
                    continue;
                }
                let d2 = if dt >= 0.2 && seg_sq > 0.0 && d2_end < 3600.0 {
                    let (sd2, dx_o, dy_o) =
                        closest_segment_sq(x, y, sdx, sdy, seg_sq, ex[e], ey[e]);
                    px_e = dx_o;
                    py_e = dy_o;
                    sd2
                } else {
                    d2_end
                };
                if d2 < best_sq {
                    best_sq = d2;
                    best_target = e;
                    best_frame = t_frame;
                    best_slingshots = slingshots;
                    best_signed_sq = d2;
                    best_signed_positive = (sdx * py_e - sdy * px_e) >= 0.0;
                    best_signed_valid = true;
                }
            }
            if best_sq <= 16.0 && best_frame < t_frame {
                break;
            }
        }

        x = nx;
        y = ny;
        vx = nvx;
        vy = nvy;
        ax = nax;
        ay = nay;
    }

    let miss = if best_sq < 1e29 { best_sq.sqrt() } else { 1e30 };
    let signed_miss = if !best_signed_valid {
        1e30
    } else {
        let sd = if best_sq == best_signed_sq && best_sq < 1e29 {
            miss
        } else {
            best_signed_sq.sqrt()
        };
        if best_signed_positive {
            sd
        } else {
            -sd
        }
    };
    SimEvalResult {
        miss,
        signed_miss,
        confidence: 1.0,
        flight_frames: best_frame,
        min_planet_clearance: 1e30,
        target_index: best_target as i32,
        slingshots: best_slingshots,
        max_slingshots: slingshots,
    }
}

struct InformedBatchCtx {
    ox: f64,
    oy: f64,
    px: Vec<f64>,
    py: Vec<f64>,
    pr: Vec<f64>,
    pr_sq: Vec<f64>,
    pm: Vec<f64>,
    ex: Vec<f64>,
    ey: Vec<f64>,
    angles: Vec<f64>,
    speeds: Option<Vec<f64>>,
    horizons: Option<Vec<f64>>,
    speed: f64,
    base_dt: f64,
    max_frames: f64,
    min_slingshots: i32,
    grid: Option<Arc<InformedGrid>>,
}

#[allow(clippy::too_many_arguments)]
pub fn eval_informed_batch_par(
    ox: f64,
    oy: f64,
    planets: &[Planet],
    collision_radii: Option<&[f64]>,
    enemies: &[Point],
    angles: &[f64],
    speed: f64,
    base_dt: f64,
    max_frames: f64,
    min_slingshots: usize,
    use_grid: bool,
) -> Vec<SimEvalResult> {
    let grid = if use_grid {
        Some(get_or_build_informed_grid(planets))
    } else {
        None
    };
    let n_p = planets.len().min(64);
    let col_r: Vec<f64> = match collision_radii {
        Some(cr) if cr.len() == planets.len() => cr[..n_p].to_vec(),
        _ => planets[..n_p].iter().map(|p| p.radius).collect(),
    };
    let ctx = Arc::new(InformedBatchCtx {
        ox,
        oy,
        px: planets[..n_p].iter().map(|p| p.x).collect(),
        py: planets[..n_p].iter().map(|p| p.y).collect(),
        pr_sq: col_r.iter().map(|r| r * r).collect(),
        pr: col_r,
        pm: planets[..n_p].iter().map(|p| p.mass).collect(),
        ex: enemies.iter().map(|e| e.x).collect(),
        ey: enemies.iter().map(|e| e.y).collect(),
        angles: angles.to_vec(),
        speeds: None,
        horizons: None,
        speed,
        base_dt,
        max_frames,
        min_slingshots: min_slingshots as i32,
        grid,
    });
    let pool = global_pool();
    let chunk = pool.balanced_chunk_size(angles.len(), if base_dt <= 0.1 { 4 } else { 24 });
    pool.par_map(angles.len(), chunk, ctx, |ctx, i| {
        eval_informed_single(
            ctx.ox,
            ctx.oy,
            &ctx.px,
            &ctx.py,
            &ctx.pr,
            &ctx.pr_sq,
            &ctx.pm,
            &ctx.ex,
            &ctx.ey,
            ctx.angles[i],
            ctx.speed,
            ctx.base_dt,
            ctx.max_frames,
            ctx.min_slingshots,
            ctx.grid.as_deref(),
            None,
        )
    })
}

pub fn eval_informed_multi_dt004_par(
    ox: f64,
    oy: f64,
    planets: &[Planet],
    collision_radii: Option<&[f64]>,
    enemies: &[Point],
    angles: &[f64],
    speeds: &[f64],
    horizons: &[f64],
    min_slingshots: usize,
) -> Vec<SimEvalResult> {
    let n_p = planets.len().min(64);
    let col_r: Vec<f64> = match collision_radii {
        Some(cr) if cr.len() == planets.len() => cr[..n_p].to_vec(),
        _ => planets[..n_p].iter().map(|p| p.radius).collect(),
    };
    let ctx = Arc::new(InformedBatchCtx {
        ox,
        oy,
        px: planets[..n_p].iter().map(|p| p.x).collect(),
        py: planets[..n_p].iter().map(|p| p.y).collect(),
        pr_sq: col_r.iter().map(|r| r * r).collect(),
        pr: col_r,
        pm: planets[..n_p].iter().map(|p| p.mass).collect(),
        ex: enemies.iter().map(|e| e.x).collect(),
        ey: enemies.iter().map(|e| e.y).collect(),
        angles: angles.to_vec(),
        speeds: Some(speeds.to_vec()),
        horizons: Some(horizons.to_vec()),
        speed: 0.0,
        base_dt: 0.04,
        max_frames: 1998.0,
        min_slingshots: min_slingshots as i32,
        grid: None,
    });
    let pool = global_pool();
    let chunk = pool.balanced_chunk_size(angles.len(), 4);
    pool.par_map(angles.len(), chunk, ctx, |ctx, i| {
        let sp = ctx.speeds.as_ref().unwrap()[i];
        let hor = ctx.horizons.as_ref().unwrap()[i];
        eval_informed_single(
            ctx.ox,
            ctx.oy,
            &ctx.px,
            &ctx.py,
            &ctx.pr,
            &ctx.pr_sq,
            &ctx.pm,
            &ctx.ex,
            &ctx.ey,
            ctx.angles[i],
            sp,
            0.04,
            hor,
            ctx.min_slingshots,
            None,
            None,
        )
    })
}

#[inline]
fn sample_hidden_grid(grid: &HiddenGrid, x: f64, y: f64) -> (f64, f64, f64) {
    let mut ux = (x - HID_XMIN) * HID_INV - 0.5;
    let mut uy = (y - HID_YMIN) * HID_INV - 0.5;
    let mut gx = ux.floor() as isize;
    let mut gy = uy.floor() as isize;
    if gx < 0 {
        gx = 0;
        ux = 0.0;
    }
    if gy < 0 {
        gy = 0;
        uy = 0.0;
    }
    if gx >= (HID_GW - 1) as isize {
        gx = (HID_GW - 2) as isize;
        ux = gx as f64;
    }
    if gy >= (HID_GH - 1) as isize {
        gy = (HID_GH - 2) as isize;
        uy = gy as f64;
    }
    let fx = ux - gx as f64;
    let fy = uy - gy as f64;
    let weights = [
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    ];
    let gxu = gx as usize;
    let gyu = gy as usize;
    let indices = [
        gyu * HID_GW + gxu,
        gyu * HID_GW + gxu + 1,
        (gyu + 1) * HID_GW + gxu,
        (gyu + 1) * HID_GW + gxu + 1,
    ];
    let mut total = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sc = 0.0;
    for k in 0..4 {
        let idx = indices[k];
        let coverage = (grid.cov[idx] as f64).max(0.05);
        let w = weights[k] * coverage;
        sx += w * grid.tax[idx] as f64;
        sy += w * grid.tay[idx] as f64;
        sc += weights[k] * grid.conf[idx] as f64;
        total += w;
    }
    let (mut ax, mut ay) = if total > 1e-9 {
        (sx / total, sy / total)
    } else {
        (0.0, 0.0)
    };
    if grid.adaptive_enabled {
        let (dx, dy) = grid.adaptive_tiles.correction(x, y);
        ax += dx;
        ay += dy;
    }
    (ax, ay, sc)
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hidden_single(
    ox: f64,
    oy: f64,
    planets: &[(f64, f64, f64, f64)],
    grid: &HiddenGrid,
    obstacles: &[(f64, f64, f64, f64)],
    enemies: &[(f64, f64)],
    max_enemy_frames: &[f64],
    angle: f64,
    speed: f64,
    dt: f64,
    max_steps: usize,
    min_slingshots: i32,
    exact: bool,
) -> SimEvalResult {
    eval_hidden_single_impl::<false>(
        ox,
        oy,
        planets,
        grid,
        obstacles,
        enemies,
        max_enemy_frames,
        angle,
        speed,
        dt,
        max_steps,
        min_slingshots,
        exact,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hidden_single_trace(
    ox: f64,
    oy: f64,
    planets: &[(f64, f64, f64, f64)],
    grid: &HiddenGrid,
    obstacles: &[(f64, f64, f64, f64)],
    enemies: &[(f64, f64)],
    max_enemy_frames: &[f64],
    angle: f64,
    speed: f64,
    dt: f64,
    max_steps: usize,
    min_slingshots: i32,
    exact: bool,
) -> (SimEvalResult, Vec<Point>, bool) {
    let mut positions = Vec::with_capacity(max_steps / 25 + 1);
    let mut planet_collision = false;
    let result = eval_hidden_single_impl::<true>(
        ox,
        oy,
        planets,
        grid,
        obstacles,
        enemies,
        max_enemy_frames,
        angle,
        speed,
        dt,
        max_steps,
        min_slingshots,
        exact,
        Some(&mut positions),
        Some(&mut planet_collision),
    );
    (result, positions, planet_collision)
}

#[allow(clippy::too_many_arguments)]
fn eval_hidden_single_impl<const TRACK_POSITIONS: bool>(
    ox: f64,
    oy: f64,
    planets: &[(f64, f64, f64, f64)],
    grid: &HiddenGrid,
    obstacles: &[(f64, f64, f64, f64)],
    enemies: &[(f64, f64)],
    max_enemy_frames: &[f64],
    angle: f64,
    speed: f64,
    dt: f64,
    max_steps: usize,
    min_slingshots: i32,
    exact: bool,
    mut tracked_positions: Option<&mut Vec<Point>>,
    mut tracked_planet_collision: Option<&mut bool>,
) -> SimEvalResult {
    let n_planets = planets.len().min(64);
    let n_enemies = enemies.len();
    let mut arena_xmin = -ARENA_MARGIN;
    let mut arena_ymin = -ARENA_MARGIN;
    let mut arena_xmax = BATTLEFIELD_W + ARENA_MARGIN;
    let mut arena_ymax = BATTLEFIELD_H + ARENA_MARGIN;
    let mut l_px = [0.0f64; 64];
    let mut l_py = [0.0f64; 64];
    let mut l_pr_sq = [0.0f64; 64];
    let mut l_pr = [0.0f64; 64];
    let mut l_pm = [0.0f64; 64];
    let mut flyby_r_sq = [0.0f64; 64];
    for i in 0..n_planets {
        l_px[i] = planets[i].0;
        l_py[i] = planets[i].1;
        l_pr_sq[i] = planets[i].2;
        l_pm[i] = planets[i].3;
        l_pr[i] = planets[i].2.sqrt();
        let fr = l_pr[i] + 65.0;
        flyby_r_sq[i] = fr * fr;
        arena_xmin = arena_xmin.min(l_px[i] - 500.0);
        arena_xmax = arena_xmax.max(l_px[i] + 500.0);
        arena_ymin = arena_ymin.min(l_py[i] - 500.0);
        arena_ymax = arena_ymax.max(l_py[i] + 500.0);
    }
    for &(ex_i, ey_i) in enemies {
        arena_xmin = arena_xmin.min(ex_i - 500.0);
        arena_xmax = arena_xmax.max(ex_i + 500.0);
        arena_ymin = arena_ymin.min(ey_i - 500.0);
        arena_ymax = arena_ymax.max(ey_i + 500.0);
    }

    let base_conf = (0.024 * n_planets as f64).min(0.55);
    let conf_scale = 1.0 - base_conf;
    let dt_half = 0.5 * dt;
    let dt_sq_half = 0.5 * dt * dt;

    let sample_field = |sx: f64, sy: f64| -> (f64, f64, f64) {
        if sx >= HID_XMIN
            && sx < HID_XMIN + HID_GW as f64 * 20.0
            && sy >= HID_YMIN
            && sy < HID_YMIN + HID_GH as f64 * 20.0
        {
            if exact {
                let pure_analytic_24 =
                    n_planets >= HIDDEN_EXPECTED_PLANETS && !grid.adaptive_enabled;
                let near_any = pure_analytic_24
                    || (0..n_planets).any(|p| {
                        let dx = l_px[p] - sx;
                        let dy = l_py[p] - sy;
                        dx * dx + dy * dy <= flyby_r_sq[p]
                    });
                if near_any {
                    let gx0 = ((sx - HID_XMIN) * HID_INV).floor() as usize;
                    let gy0 = ((sy - HID_YMIN) * HID_INV).floor() as usize;
                    let idx0 = gy0 * HID_GW + gx0;
                    let (mut ax, mut ay) = if pure_analytic_24 {
                        (0.0, 0.0)
                    } else {
                        (grid.rax[idx0] as f64, grid.ray[idx0] as f64)
                    };
                    let c = base_conf + conf_scale * grid.cov[idx0] as f64;
                    for p in 0..n_planets {
                        let dx = l_px[p] - sx;
                        let dy = l_py[p] - sy;
                        let d2 = (dx * dx + dy * dy).max(l_pr_sq[p]).max(1e-6);
                        let inv_d = 1.0 / d2.sqrt();
                        let f = l_pm[p] * inv_d * inv_d * inv_d;
                        ax += dx * f;
                        ay += dy * f;
                    }
                    if grid.adaptive_enabled {
                        let (dx, dy) = grid.adaptive_tiles.correction(sx, sy);
                        ax += dx;
                        ay += dy;
                    }
                    return (ax, ay, c);
                }
            }
            sample_hidden_grid(grid, sx, sy)
        } else {
            (0.0, 0.0, 0.0)
        }
    };

    let rad = angle.to_radians();
    let mut vx = speed * rad.cos();
    let mut vy = -speed * rad.sin();
    let mut x = ox;
    let mut y = oy;
    if TRACK_POSITIONS {
        if let Some(positions) = tracked_positions.as_deref_mut() {
            positions.push(Point::new(x, y));
        }
    }
    let (mut ax, mut ay, mut c) = if x >= HID_XMIN
        && x < HID_XMIN + HID_GW as f64 * 20.0
        && y >= HID_YMIN
        && y < HID_YMIN + HID_GH as f64 * 20.0
    {
        sample_field(x, y)
    } else {
        (0.0, 0.0, base_conf)
    };

    let mut swept = [0.0f64; 64];
    let mut bent = [0.0f64; 64];
    let mut approached = [false; 64];
    let mut completed = [false; 64];
    let mut slingshots = 0i32;
    let mut left_source = false;

    let mut best_sq = 1e30f64;
    let mut best_signed = 1e30f64;
    let mut best_conf = 0.0f64;
    let mut nearest_planet_samples = [(f64::INFINITY, 0.0, 0.0); 64];
    let mut conf_total = 0.0f64;
    let mut best_target = 0usize;
    let mut best_step = 1usize;
    let mut best_slingshots = 0i32;

    for s in 0..max_steps {
        let mut step_c = c;
        let nx = x + vx * dt + ax * dt_sq_half;
        let ny = y + vy * dt + ay * dt_sq_half;
        if dt <= 0.1 {
            for (nearest, &(px, py, _, _)) in
                nearest_planet_samples.iter_mut().zip(&planets[..n_planets])
            {
                let dx = nx - px;
                let dy = ny - py;
                let distance_sq = dx * dx + dy * dy;
                if distance_sq < nearest.0 {
                    *nearest = (distance_sq, dx, dy);
                }
            }
        }
        let sdx = nx - x;
        let sdy = ny - y;
        let abs_dx = sdx.abs();
        let abs_dy = sdy.abs();
        let seg_sq = sdx * sdx + sdy * sdy;
        let v_sq = (vx * vx + vy * vy).max(1e-6);
        let t_frame = (s + 1) as f64 * dt;

        let mut hit_obs = false;
        let mut planet_hit = false;
        for &(obx, oby, obr, obr_sq) in obstacles {
            let dox = nx - obx;
            if dox.abs() > obr + 4.0 + abs_dx {
                continue;
            }
            let doy = ny - oby;
            if doy.abs() > obr + 4.0 + abs_dy {
                continue;
            }
            let d_obs_sq = if seg_sq == 0.0 {
                dox * dox + doy * doy
            } else {
                closest_segment_sq(x, y, sdx, sdy, seg_sq, obx, oby).0
            };
            if d_obs_sq <= obr_sq {
                let src_to_obs = (ox - obx).powi(2) + (oy - oby).powi(2);
                if src_to_obs > obr_sq + 0.5 || d_obs_sq < src_to_obs - 4.0 {
                    hit_obs = true;
                    break;
                }
            }
            let graze_r = obr + 3.0;
            if d_obs_sq <= graze_r * graze_r {
                step_c *= 0.70;
            }
        }
        conf_total += step_c;
        if !hit_obs {
            for p in 0..n_planets {
                // Reject outside the segment's expanded bounds before projecting.
                let pad = l_pr[p] + 1e-9;
                if (nx - l_px[p]).abs() > pad + abs_dx || (ny - l_py[p]).abs() > pad + abs_dy {
                    continue;
                }
                let d_planet_sq = if seg_sq == 0.0 {
                    (nx - l_px[p]).powi(2) + (ny - l_py[p]).powi(2)
                } else {
                    closest_segment_sq(x, y, sdx, sdy, seg_sq, l_px[p], l_py[p]).0
                };
                if d_planet_sq <= l_pr_sq[p] {
                    let src_to_planet = (ox - l_px[p]).powi(2) + (oy - l_py[p]).powi(2);
                    if src_to_planet > l_pr_sq[p] + 0.5 || d_planet_sq < src_to_planet - 4.0 {
                        hit_obs = true;
                        planet_hit = true;
                        break;
                    }
                }
            }
        }
        if hit_obs {
            if TRACK_POSITIONS && planet_hit {
                if let Some(planet_collision) = tracked_planet_collision.as_deref_mut() {
                    *planet_collision = true;
                }
            }
            let passed_dot = if n_enemies > 0 {
                (nx - enemies[best_target].0) * vx + (ny - enemies[best_target].1) * vy
            } else {
                0.0
            };
            if !(best_sq <= 16.0 && best_slingshots >= min_slingshots)
                && !(best_sq <= 225.0 && passed_dot > 0.0 && best_slingshots >= min_slingshots)
            {
                best_sq = 1e30;
            }
            break;
        }

        if min_slingshots > 0 {
            for i in 0..n_planets {
                if completed[i] {
                    continue;
                }
                let dx = l_px[i] - nx;
                let dy = l_py[i] - ny;
                let d2 = dx * dx + dy * dy;
                let r0x = x - l_px[i];
                let r0y = y - l_py[i];
                let fraction = if seg_sq > 0.0 {
                    (-((x - l_px[i]) * sdx + (y - l_py[i]) * sdy) / seg_sq).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let rx = x + fraction * sdx - l_px[i];
                let ry = y + fraction * sdy - l_py[i];
                let closest_d2 = rx * rx + ry * ry;
                if closest_d2 <= flyby_r_sq[i]
                    && closest_d2 > l_pr_sq[i]
                    && hidden_update_slingshots(
                        r0x,
                        r0y,
                        nx - l_px[i],
                        ny - l_py[i],
                        sdx,
                        sdy,
                        d2,
                        dx,
                        dy,
                        l_pm[i],
                        vx,
                        vy,
                        dt,
                        v_sq,
                        &mut swept[i],
                        &mut bent[i],
                        &mut approached[i],
                    )
                {
                    completed[i] = true;
                    slingshots += 1;
                }
            }
        }

        if slingshots < min_slingshots {
            let mut early_hit = false;
            for &(ex_e, ey_e) in enemies {
                let edx0 = nx - ex_e;
                let edy0 = ny - ey_e;
                if edx0 * edx0 + edy0 * edy0 > 3600.0 {
                    continue;
                }
                let d2 = if seg_sq > 0.0 {
                    closest_segment_sq(x, y, sdx, sdy, seg_sq, ex_e, ey_e).0
                } else {
                    edx0 * edx0 + edy0 * edy0
                };
                if d2 <= EARLY_HIT_RADIUS_SQ {
                    early_hit = true;
                    break;
                }
            }
            if early_hit {
                best_sq = 1e30;
                slingshots = -1;
                break;
            }
        } else {
            for (e, &(ex_e, ey_e)) in enemies.iter().enumerate() {
                if t_frame > max_enemy_frames[e] {
                    continue;
                }
                let diff_x = nx - ex_e;
                let diff_y = ny - ey_e;
                let (d2, px_e, py_e) = if (exact && dt == 0.04)
                    || diff_x.abs() > 60.0 + abs_dx
                    || diff_y.abs() > 60.0 + abs_dy
                    || seg_sq == 0.0
                {
                    (diff_x * diff_x + diff_y * diff_y, diff_x, diff_y)
                } else {
                    closest_segment_sq(x, y, sdx, sdy, seg_sq, ex_e, ey_e)
                };
                if d2 < best_sq {
                    best_sq = d2;
                    best_target = e;
                    best_step = s + 1;
                    best_conf = conf_total / best_step as f64;
                    best_slingshots = slingshots;
                    let d_val = d2.sqrt();
                    best_signed = if (sdx * py_e - sdy * px_e) >= 0.0 {
                        d_val
                    } else {
                        -d_val
                    };
                }
            }
            if best_sq <= 16.0 && best_step <= s {
                break;
            }
        }

        let (nax, nay, nc) = sample_field(nx, ny);
        c = nc;
        vx += (ax + nax) * dt_half;
        vy += (ay + nay) * dt_half;
        ax = nax;
        ay = nay;
        x = nx;
        y = ny;
        if TRACK_POSITIONS && (s + 1) % 25 == 0 {
            if let Some(positions) = tracked_positions.as_deref_mut() {
                positions.push(Point::new(x, y));
            }
        }

        let src_d2 = (x - ox).powi(2) + (y - oy).powi(2);
        if left_source && src_d2 <= 16.0 {
            if best_sq > 16.0 {
                best_sq = 1e30;
            }
            break;
        }
        if src_d2 > 25.0 {
            left_source = true;
        }
        if x < arena_xmin || x > arena_xmax || y < arena_ymin || y > arena_ymax {
            break;
        }
    }

    let min_planet_clearance = nearest_planet_samples[..n_planets]
        .iter()
        .zip(&l_pr)
        .filter(|(nearest, _)| nearest.0.is_finite())
        .fold(1e30_f64, |best, (&(_, dx, dy), &radius)| {
            best.min(dx.hypot(dy) - radius)
        });
    let miss = if best_sq < 1e29 { best_sq.sqrt() } else { 1e30 };
    SimEvalResult {
        miss,
        signed_miss: best_signed,
        confidence: if best_sq < 1e29 { best_conf } else { 0.0 },
        flight_frames: best_step as f64 * dt,
        min_planet_clearance,
        target_index: best_target as i32,
        slingshots: best_slingshots,
        max_slingshots: slingshots,
    }
}

struct HiddenBatchCtx {
    ox: f64,
    oy: f64,
    planets: Vec<(f64, f64, f64, f64)>,
    grid: Arc<HiddenGrid>,
    obstacles: Vec<(f64, f64, f64, f64)>,
    enemies: Vec<(f64, f64)>,
    max_enemy_frames: Vec<f64>,
    angles: Vec<f64>,
    speeds: Option<Vec<f64>>,
    max_steps_arr: Option<Vec<usize>>,
    speed: f64,
    dt: f64,
    max_steps: usize,
    min_slingshots: i32,
    exact: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hidden_batch_par(
    ox: f64,
    oy: f64,
    planets: &[(f64, f64, f64, f64)],
    grid: Arc<HiddenGrid>,
    obstacles: &[(f64, f64, f64, f64)],
    enemies: &[(f64, f64)],
    max_enemy_frames: &[f64],
    angles: &[f64],
    speed: f64,
    dt: f64,
    max_steps: usize,
    min_slingshots: usize,
    exact: bool,
) -> Vec<SimEvalResult> {
    let ctx = Arc::new(HiddenBatchCtx {
        ox,
        oy,
        planets: planets.to_vec(),
        grid,
        obstacles: obstacles.to_vec(),
        enemies: enemies.to_vec(),
        max_enemy_frames: max_enemy_frames.to_vec(),
        angles: angles.to_vec(),
        speeds: None,
        max_steps_arr: None,
        speed,
        dt,
        max_steps,
        min_slingshots: min_slingshots as i32,
        exact,
    });
    let pool = global_pool();
    let chunk = pool.balanced_chunk_size(angles.len(), if dt <= 0.1 { 4 } else { 24 });
    pool.par_map(angles.len(), chunk, ctx, |ctx, i| {
        eval_hidden_single(
            ctx.ox,
            ctx.oy,
            &ctx.planets,
            &ctx.grid,
            &ctx.obstacles,
            &ctx.enemies,
            &ctx.max_enemy_frames,
            ctx.angles[i],
            ctx.speed,
            ctx.dt,
            ctx.max_steps,
            ctx.min_slingshots,
            ctx.exact,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn eval_hidden_multi_dt004_par(
    ox: f64,
    oy: f64,
    planets: &[(f64, f64, f64, f64)],
    grid: Arc<HiddenGrid>,
    obstacles: &[(f64, f64, f64, f64)],
    enemies: &[(f64, f64)],
    angles: &[f64],
    speeds: &[f64],
    horizons: &[usize],
    min_slingshots: usize,
) -> Vec<SimEvalResult> {
    let max_steps_arr: Vec<usize> = horizons
        .iter()
        .map(|&h| ((h as f64) / 0.04).round() as usize)
        .collect();
    let max_enemy_frames = vec![1998.0 + 10.0; enemies.len()];
    let ctx = Arc::new(HiddenBatchCtx {
        ox,
        oy,
        planets: planets.to_vec(),
        grid,
        obstacles: obstacles.to_vec(),
        enemies: enemies.to_vec(),
        max_enemy_frames,
        angles: angles.to_vec(),
        speeds: Some(speeds.to_vec()),
        max_steps_arr: Some(max_steps_arr),
        speed: 0.0,
        dt: 0.04,
        max_steps: 0,
        min_slingshots: min_slingshots as i32,
        exact: true,
    });
    let pool = global_pool();
    let chunk = pool.balanced_chunk_size(angles.len(), 4);
    pool.par_map(angles.len(), chunk, ctx, |ctx, i| {
        let sp = ctx.speeds.as_ref().unwrap()[i];
        let ms = ctx.max_steps_arr.as_ref().unwrap()[i];
        let mef = vec![ms as f64 * 0.04 + 10.0; ctx.enemies.len()];
        eval_hidden_single(
            ctx.ox,
            ctx.oy,
            &ctx.planets,
            &ctx.grid,
            &ctx.obstacles,
            &ctx.enemies,
            &mef,
            ctx.angles[i],
            sp,
            0.04,
            ms,
            ctx.min_slingshots,
            true,
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn single_target_eval_clearance(
    origin_x: f64,
    origin_y: f64,
    ex: f64,
    ey: f64,
    speed: f64,
    angle: f64,
    dt: f64,
    max_steps: usize,
    gravity: &mut GravityField,
    obstacle_data: &[(f64, f64, f64, f64)],
    min_slingshots: usize,
    all_enemies: &[(f64, f64)],
) -> (f64, f64, f64, f64, i32, f64) {
    single_target_eval_clearance_eval(
        origin_x,
        origin_y,
        ex,
        ey,
        speed,
        angle,
        dt,
        max_steps,
        gravity,
        obstacle_data,
        min_slingshots,
        all_enemies,
    )
}

#[allow(clippy::too_many_arguments)]
fn single_target_eval_clearance_eval<G: GravityEvalContext>(
    origin_x: f64,
    origin_y: f64,
    ex: f64,
    ey: f64,
    speed: f64,
    angle: f64,
    dt: f64,
    max_steps: usize,
    gravity: &mut G,
    obstacle_data: &[(f64, f64, f64, f64)],
    min_slingshots: usize,
    all_enemies: &[(f64, f64)],
) -> (f64, f64, f64, f64, i32, f64) {
    let (planets, grid) = sync_hidden_grid_eval(gravity);
    let single_enemy = [(ex, ey)];
    let enemy_coords = single_target_enemy_coords(all_enemies, &single_enemy);
    let max_ef = vec![max_steps as f64 * dt + 10.0; enemy_coords.len()];
    let r0 = eval_hidden_single(
        origin_x,
        origin_y,
        &planets,
        &grid,
        obstacle_data,
        &enemy_coords,
        &max_ef,
        angle.rem_euclid(360.0),
        speed,
        dt,
        max_steps,
        min_slingshots as i32,
        true,
    );
    if r0.miss >= 1e29 {
        (
            f64::INFINITY,
            f64::INFINITY,
            0.0,
            r0.flight_frames,
            r0.target_index,
            r0.min_planet_clearance,
        )
    } else {
        (
            r0.signed_miss,
            r0.miss,
            r0.confidence,
            r0.flight_frames,
            r0.target_index,
            r0.min_planet_clearance,
        )
    }
}

fn single_target_enemy_coords<'a>(
    all_enemies: &'a [(f64, f64)],
    fallback: &'a [(f64, f64)],
) -> Cow<'a, [(f64, f64)]> {
    Cow::Borrowed(if all_enemies.is_empty() {
        fallback
    } else {
        all_enemies
    })
}

#[cfg(test)]
mod scratch_context_tests {
    use super::single_target_enemy_coords;
    use std::borrow::Cow;

    #[test]
    fn single_target_context_borrows_fallback_and_supplied_enemies() {
        let fallback = [(12.0, 34.0)];
        let enemies = [(1.0, 2.0), (3.0, 4.0)];

        let fallback_coords = single_target_enemy_coords(&[], &fallback);
        assert_eq!(fallback_coords.as_ref(), fallback.as_slice());
        assert!(matches!(fallback_coords, Cow::Borrowed(_)));

        let enemy_coords = single_target_enemy_coords(&enemies, &fallback);
        assert_eq!(enemy_coords.as_ref(), enemies.as_slice());
        assert!(matches!(enemy_coords, Cow::Borrowed(_)));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn single_target_eval(
    origin_x: f64,
    origin_y: f64,
    ex: f64,
    ey: f64,
    speed: f64,
    angle: f64,
    dt: f64,
    max_steps: usize,
    gravity: &mut GravityField,
    obstacle_data: &[(f64, f64, f64, f64)],
    min_slingshots: usize,
    all_enemies: &[(f64, f64)],
) -> (f64, f64, f64, f64, i32) {
    single_target_eval_eval(
        origin_x,
        origin_y,
        ex,
        ey,
        speed,
        angle,
        dt,
        max_steps,
        gravity,
        obstacle_data,
        min_slingshots,
        all_enemies,
    )
}

#[allow(clippy::too_many_arguments)]
fn single_target_eval_eval<G: GravityEvalContext>(
    origin_x: f64,
    origin_y: f64,
    ex: f64,
    ey: f64,
    speed: f64,
    angle: f64,
    dt: f64,
    max_steps: usize,
    gravity: &mut G,
    obstacle_data: &[(f64, f64, f64, f64)],
    min_slingshots: usize,
    all_enemies: &[(f64, f64)],
) -> (f64, f64, f64, f64, i32) {
    let res = single_target_eval_clearance_eval(
        origin_x,
        origin_y,
        ex,
        ey,
        speed,
        angle,
        dt,
        max_steps,
        gravity,
        obstacle_data,
        min_slingshots,
        all_enemies,
    );
    (res.0, res.1, res.2, res.3, res.4)
}

pub fn known_trajectory_score(
    trajectory: &ShotTrajectory,
    angle: f64,
    planets: &[Planet],
) -> (f64, f64, i32) {
    let context = &trajectory.context;
    let ox = context.origin.x;
    let oy = context.origin.y;
    let dt = trajectory.timestep;
    let max_frames = trajectory
        .max_frames
        .unwrap_or_else(|| planning_frames(trajectory) as f64);
    let n_p = planets.len().min(64);
    let px: Vec<f64> = planets[..n_p].iter().map(|p| p.x).collect();
    let py: Vec<f64> = planets[..n_p].iter().map(|p| p.y).collect();
    let pr: Vec<f64> = planets[..n_p].iter().map(|p| p.radius).collect();
    let pr_sq: Vec<f64> = planets[..n_p].iter().map(|p| p.radius * p.radius).collect();
    let pm: Vec<f64> = planets[..n_p].iter().map(|p| p.mass).collect();
    let ex: Vec<f64> = context.enemies.iter().map(|e| e.x).collect();
    let ey: Vec<f64> = context.enemies.iter().map(|e| e.y).collect();
    let r = eval_informed_single(
        ox,
        oy,
        &px,
        &py,
        &pr,
        &pr_sq,
        &pm,
        &ex,
        &ey,
        angle.rem_euclid(360.0),
        trajectory.speed,
        dt,
        max_frames,
        context.min_slingshots as i32,
        None,
        trajectory.first_target_frame,
    );
    (
        if r.miss >= 1e29 {
            f64::INFINITY
        } else {
            r.miss
        },
        r.flight_frames,
        r.target_index,
    )
}

pub fn gravity_acc_at(pt: Point, planets: &[Planet]) -> (f64, f64) {
    let mut ax = 0.0;
    let mut ay = 0.0;
    for p in planets {
        let dx = p.x - pt.x;
        let dy = p.y - pt.y;
        let d2 = (dx * dx + dy * dy).max(1e-6);
        let inv_d = 1.0 / d2.sqrt();
        let f = p.mass * inv_d * inv_d * inv_d;
        ax += dx * f;
        ay += dy * f;
    }
    (ax, ay)
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_live_shot_with_acc(
    ox: f64,
    oy: f64,
    angle: f64,
    speed: f64,
    planets: &[Planet],
    enemies: &[Point],
    collision_radii: Option<&[f64]>,
    after_frames: Option<f64>,
    initial_acc: Option<(f64, f64)>,
) -> (i32, f64, f64) {
    if enemies.is_empty() {
        return (-1, f64::INFINITY, 0.0);
    }
    let adjusted: Vec<Planet> = match collision_radii {
        Some(cr) if cr.len() == planets.len() => planets
            .iter()
            .zip(cr.iter())
            .map(|(p, &r)| Planet::new(p.x, p.y, r, p.mass))
            .collect(),
        _ => planets.to_vec(),
    };
    let is_debris_shot = speed > 0.0 && speed < 4.5;
    if is_debris_shot {
        if let Some((iax, iay)) = initial_acc {
            let dt = 0.04;
            let rad = angle.rem_euclid(360.0).to_radians();
            let vx0 = speed * rad.cos();
            let vy0 = -speed * rad.sin();
            let x1 = ox + vx0 * dt + 0.5 * iax * dt * dt;
            let y1 = oy + vy0 * dt + 0.5 * iay * dt * dt;
            if adjusted
                .iter()
                .any(|p| (p.x - x1).hypot(p.y - y1) <= p.radius)
            {
                return (-1, f64::INFINITY, 0.0);
            }
            let (nax, nay) = gravity_acc_at(Point::new(x1, y1), &adjusted);
            let vx1 = vx0 + 0.5 * (iax + nax) * dt;
            let vy1 = vy0 + 0.5 * (iay + nay) * dt;
            let speed1 = vx1.hypot(vy1);
            let angle1 = (-vy1).atan2(vx1).to_degrees().rem_euclid(360.0);
            let mut traj = ShotTrajectory::new(
                AimContext::new(Point::new(x1, y1), enemies.to_vec(), 0, 0),
                speed1,
            );
            traj.timestep = dt;
            traj.max_frames = Some(160.0);
            traj.first_target_frame = after_frames.map(|af| (af - dt).max(0.0));
            let (miss, flight, target) = known_trajectory_score(&traj, angle1, &adjusted);
            let max_miss = PLAYER_RADIUS + 0.65;
            return if miss >= 1e20
                || miss > max_miss
                || target < 0
                || target as usize >= enemies.len()
            {
                (-1, f64::INFINITY, 0.0)
            } else {
                (target, miss, flight + dt)
            };
        }
    }
    let horizon = if is_debris_shot { 120.0 } else { 1999.0 };
    let mut traj = ShotTrajectory::new(
        AimContext::new(Point::new(ox, oy), enemies.to_vec(), 0, 0),
        speed,
    );
    traj.timestep = 0.04;
    traj.max_frames = Some(horizon);
    traj.first_target_frame = after_frames;
    let (miss, flight, target) = known_trajectory_score(&traj, angle, &adjusted);
    let max_miss = if is_debris_shot {
        PLAYER_RADIUS + 1.5
    } else {
        PLAYER_RADIUS + 0.45
    };
    if miss >= 1e20 || miss > max_miss || target < 0 || target as usize >= enemies.len() {
        (-1, f64::INFINITY, 0.0)
    } else {
        (target, miss, flight)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn simulate_live_shot(
    ox: f64,
    oy: f64,
    angle: f64,
    speed: f64,
    planets: &[Planet],
    enemies: &[Point],
    collision_radii: Option<&[f64]>,
    after_frames: Option<f64>,
) -> (i32, f64, f64) {
    simulate_live_shot_with_acc(
        ox,
        oy,
        angle,
        speed,
        planets,
        enemies,
        collision_radii,
        after_frames,
        None,
    )
}

pub fn count_path_slingshots(path: &[Point], planets: &[Planet], target: Option<Point>) -> usize {
    if path.len() < 4 {
        return 0;
    }
    let n_p = planets.len();
    let mut swept = vec![0.0; n_p];
    let mut bent = vec![0.0; n_p];
    let mut approached = vec![false; n_p];
    let mut completed = vec![false; n_p];
    let mut slingshots = 0usize;

    let mut stop_index = path.len() - 1;
    if let Some(t) = target {
        let mut best_d2 = f64::INFINITY;
        for (i, pt) in path.iter().enumerate() {
            let d2 = (pt.x - t.x).powi(2) + (pt.y - t.y).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                stop_index = i;
            }
            if best_d2 <= PLAYER_RADIUS_SQ && i > stop_index {
                break;
            }
        }
    }

    let end_idx = stop_index.min(path.len() - 1);
    for idx in 0..end_idx {
        let p0 = path[idx];
        let p1 = path[idx + 1];
        let sdx = p1.x - p0.x;
        let sdy = p1.y - p0.y;
        let v_sq = sdx * sdx + sdy * sdy;
        if v_sq < 1e-6 {
            continue;
        }
        let n_sub = ((v_sq.sqrt() / 3.0).ceil() as usize).clamp(1, 8);
        let dt_sub = 1.0 / n_sub as f64;
        for sub in 0..n_sub {
            let q0 = Point::new(
                p0.x + sdx * (sub as f64) * dt_sub,
                p0.y + sdy * (sub as f64) * dt_sub,
            );
            let q1 = Point::new(
                p0.x + sdx * ((sub + 1) as f64) * dt_sub,
                p0.y + sdy * ((sub + 1) as f64) * dt_sub,
            );
            let sub_dx = q1.x - q0.x;
            let sub_dy = q1.y - q0.y;
            let v_sub_sq = sub_dx * sub_dx + sub_dy * sub_dy;
            if v_sub_sq <= 1e-12 {
                continue;
            }
            for (i, p) in planets.iter().enumerate() {
                if completed[i] {
                    continue;
                }
                let pr_sq = p.radius * p.radius;
                let fly_sq = (p.radius + SLINGSHOT_FLYBY_MARGIN).powi(2);
                let dx = p.x - q1.x;
                let dy = p.y - q1.y;
                let d2 = dx * dx + dy * dy;
                let projection = ((p.x - q0.x) * sub_dx + (p.y - q0.y) * sub_dy) / v_sub_sq;
                let fraction = projection.clamp(0.0, 1.0);
                let rx = q0.x + fraction * sub_dx - p.x;
                let ry = q0.y + fraction * sub_dy - p.y;
                let closest_sq = rx * rx + ry * ry;
                if closest_sq > pr_sq && closest_sq <= fly_sq {
                    let r0x = q0.x - p.x;
                    let r0y = q0.y - p.y;
                    let radial_start = r0x * sub_dx + r0y * sub_dy;
                    let radial_end = -dx * sub_dx - dy * sub_dy;
                    let radial_dot = radial_end;
                    if radial_start < 0.0 || radial_end < 0.0 {
                        approached[i] = true;
                    }
                    if approached[i] {
                        swept[i] += (r0x * (-dy) - r0y * (-dx))
                            .atan2(r0x * (-dx) + r0y * (-dy))
                            .abs();
                        let inv_d = 1.0 / d2.sqrt();
                        let f = p.mass * inv_d * inv_d * inv_d;
                        let pax = dx * f * dt_sub;
                        let pay = dy * f * dt_sub;
                        let d_psi = (sub_dx * pay - sub_dy * pax).abs() / v_sub_sq;
                        bent[i] += d_psi;
                        if (swept[i] >= SLINGSHOT_MIN_SWEEP
                            && bent[i] >= SLINGSHOT_MIN_BEND
                            && radial_dot > 0.0)
                            || (swept[i] >= SLINGSHOT_DEEP_SWEEP && bent[i] >= SLINGSHOT_DEEP_BEND)
                        {
                            completed[i] = true;
                            slingshots += 1;
                        }
                    }
                }
            }
        }
    }
    slingshots
}

pub fn count_path_slingshots_tuples(
    path: &[Point],
    planet_tuples: &[(f64, f64, f64, f64)],
    target: Option<Point>,
) -> usize {
    let planets: Vec<Planet> = planet_tuples
        .iter()
        .map(|&(x, y, r_sq, m)| Planet::new(x, y, r_sq.sqrt(), m))
        .collect();
    count_path_slingshots(path, &planets, target)
}

pub fn available_speeds(energy: f64) -> Vec<f64> {
    let mut out: Vec<f64> = SHOT_SPEEDS
        .iter()
        .copied()
        .chain(std::iter::once(25.0))
        .filter(|&s| s + ENERGY_RESERVE <= energy)
        .collect();
    out.shrink_to_fit();
    out
}

pub fn planning_frames(trajectory: &ShotTrajectory) -> usize {
    let origin = trajectory.context.origin;
    let min_slingshots = trajectory.context.min_slingshots;
    let distance = trajectory
        .context
        .enemies
        .iter()
        .map(|t| (t.x - origin.x).hypot(t.y - origin.y))
        .fold(0.0f64, f64::max);
    if min_slingshots == 0 {
        ((2.3 * distance / trajectory.speed + 45.0).ceil() as usize).clamp(120, 420)
    } else {
        constrained_horizon_frames(distance, trajectory.speed, min_slingshots)
    }
}

fn refine_horizon_frames(
    min_slingshots: usize,
    estimated_frames: usize,
    coarse_frames: f64,
) -> usize {
    if min_slingshots > 0 {
        return estimated_frames.clamp(55, 1200);
    }
    let cap = if coarse_frames >= 250.0 { 600 } else { 320 };
    estimated_frames.clamp(55, cap)
}

fn filter_blocked_angles(angles: &[f64], speed: f64, crashed_angles: &[(f64, f64)]) -> Vec<f64> {
    let blocked: Vec<f64> = crashed_angles
        .iter()
        .filter(|&&(cs, _)| (cs - speed).abs() < 0.1)
        .map(|&(_, ca)| ca)
        .collect();
    angles
        .iter()
        .copied()
        .filter(|&a| {
            !blocked
                .iter()
                .any(|&ba| angle_delta_deg(a, ba).abs() <= 1.4 + 1e-9)
        })
        .collect()
}

pub fn hidden_physics_risk(
    regions: &[PlanetRegion],
    speed: f64,
    confidence: f64,
    flight_frames: f64,
    min_slingshots: usize,
    energy: f64,
) -> (f64, f64, f64) {
    let mapped: f64 = regions
        .iter()
        .map(|r| {
            (0.65 * r.hits as f64
                + 0.25 * r.supporting_paths as f64
                + 0.10 * r.ray_intersections as f64)
                .min(1.0)
        })
        .sum();
    let density = (24.0 - mapped).max(0.0) / (BATTLEFIELD_W * BATTLEFIELD_H);
    let mean_r = if regions.len() >= 2 {
        regions.iter().map(|r| r.radius).sum::<f64>() / regions.len() as f64
    } else {
        (30.0 + regions.iter().map(|r| r.radius).sum::<f64>()) / (1.0 + regions.len() as f64)
    };
    let mean_m = if regions.len() >= 2 {
        regions.iter().map(|r| r.mass).sum::<f64>() / regions.len() as f64
    } else {
        (2700.0 + regions.iter().map(|r| r.mass).sum::<f64>()) / (1.0 + regions.len() as f64)
    };
    let r_cap = mean_r * (1.0 + 2.0 * mean_m / (mean_r * speed * speed)).sqrt();
    let hazard = 2.0 * r_cap * (1.0 - confidence) * speed * flight_frames * density;
    let survival = (-hazard).exp();
    let long_term = if min_slingshots == 0 {
        (flight_frames / 25.0).powi(2).min(28.0) * (15.0 / (speed + 15.0))
    } else {
        0.0
    };
    let sigma = (1.0 - confidence) * (16.0 * (18.0 / speed.max(10.0)) + long_term);
    let energy_risk = if min_slingshots == 0 {
        (speed / energy.max(speed)) * (1.0 - survival) * 14.0
    } else {
        0.0
    };
    (hazard, survival, sigma + 14.0 * hazard + energy_risk)
}

fn select_secant_bracket(samples: &[(f64, Option<f64>)]) -> Option<((f64, f64), (f64, f64))> {
    let mut ordered = samples.to_vec();
    ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut best: Option<((f64, f64), (f64, f64))> = None;
    let mut best_sum = f64::INFINITY;
    for win in ordered.windows(2) {
        if let ((la, Some(lm)), (ra, Some(rm))) = (win[0], win[1]) {
            if la.is_finite() && lm.is_finite() && ra.is_finite() && rm.is_finite() && lm * rm < 0.0
            {
                let sum = lm.abs() + rm.abs();
                if sum < best_sum {
                    best_sum = sum;
                    best = Some(((la, lm), (ra, rm)));
                }
            }
        }
    }
    best
}

fn secant_proposal(bracket: ((f64, f64), (f64, f64))) -> f64 {
    let ((la, lm), (ra, rm)) = bracket;
    let secant = la - lm * (ra - la) / (rm - lm);
    if secant > la && secant < ra {
        secant
    } else {
        0.5 * (la + ra)
    }
}

fn secant_retry_angles(bracket: ((f64, f64), (f64, f64)), evaluated_angles: &[f64]) -> Vec<f64> {
    let midpoint = 0.5 * (bracket.0 .0 + bracket.1 .0);
    let prop = secant_proposal(bracket);
    let same = |a: f64, b: f64| angle_delta_deg(a, b).abs() < 1e-8;
    let mut out = Vec::new();
    for (idx, cand) in [prop, midpoint].into_iter().enumerate() {
        if !same(cand, bracket.0 .0)
            && !same(cand, bracket.1 .0)
            && !evaluated_angles.iter().any(|&p| same(cand, p))
            && (idx == 0 || !same(cand, prop))
        {
            out.push(cand);
        }
    }
    out
}

fn candidate_angles(context: &AimContext, planets: &[Planet], min_slingshots: usize) -> Vec<f64> {
    let ox = context.origin.x;
    let oy = context.origin.y;
    let step_deg: f64 = if min_slingshots >= 4 {
        0.14
    } else if min_slingshots == 3 {
        0.16
    } else if min_slingshots >= 1 {
        0.18
    } else {
        0.25
    };
    let n_base = (360.0 / step_deg).round() as usize;
    let mut angles = Vec::with_capacity(n_base + 512);
    for i in 0..n_base {
        angles.push((i as f64 * step_deg).rem_euclid(360.0));
    }
    if min_slingshots == 0 {
        const OFFSETS: [f64; 25] = [
            -18.0, -15.0, -12.5, -10.2, -8.2, -6.5, -5.0, -3.8, -2.8, -2.0, -1.3, -0.7, 0.0, 0.7,
            1.3, 2.0, 2.8, 3.8, 5.0, 6.5, 8.2, 10.2, 12.5, 15.0, 18.0,
        ];
        for target in &context.enemies {
            let bearing = (oy - target.y)
                .atan2(target.x - ox)
                .to_degrees()
                .rem_euclid(360.0);
            for offset in OFFSETS {
                angles.push((bearing + offset).rem_euclid(360.0));
            }
        }
    }

    let clearances: &[f64] = if min_slingshots > 0 {
        &[1.0, 2.5, 4.5, 7.5, 11.5, 16.5, 22.5, 30.0, 40.0, 52.0]
    } else {
        &[6.0, 16.0, 32.0]
    };
    let deltas: &[f64] = if min_slingshots > 0 {
        &[-0.7, -0.35, -0.15, 0.0, 0.15, 0.35, 0.7]
    } else {
        &[0.0]
    };
    for p in planets {
        let dist = (p.x - ox).hypot(p.y - oy);
        if dist <= p.radius + 2.0 {
            continue;
        }
        let bearing = (oy - p.y).atan2(p.x - ox).to_degrees().rem_euclid(360.0);
        for &cl in clearances {
            let ratio = ((p.radius + cl) / dist).min(0.99);
            let limb_off = ratio.asin().to_degrees();
            for &d in deltas {
                angles.push((bearing + limb_off + d).rem_euclid(360.0));
                angles.push((bearing - limb_off + d).rem_euclid(360.0));
            }
        }
    }
    preserve_seed_angles(&angles)
}

fn capture_radius(oradius: f64, speed: f64) -> f64 {
    let r = (oradius - 6.0).max(20.0);
    r * (1.0 + (r * r) / (5.0 * speed * speed)).sqrt() + 6.0
}

fn is_recent_route(
    origin_x: f64,
    origin_y: f64,
    angle: f64,
    speed: f64,
    recent_trajectories: &[(f64, f64, f64, f64)],
) -> bool {
    recent_trajectories.iter().any(|&(rx, ry, ra, rs)| {
        (origin_x - rx).hypot(origin_y - ry) <= 12.0
            && (speed - rs).abs() <= 0.6
            && angle_delta_deg(angle, ra).abs() <= 2.5
    })
}

#[allow(clippy::too_many_arguments)]
pub fn exploration_shot(
    context: &AimContext,
    speeds: &[f64],
    obstacles: &[(f64, f64, f64)],
    exhausted_targets: &HashSet<(Point, u64)>,
    gravity: Option<&mut GravityField>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    rank_warm_probes: bool,
) -> ShotPlan {
    exploration_shot_eval(
        context,
        speeds,
        obstacles,
        exhausted_targets,
        gravity,
        crashed_angles,
        recent_trajectories,
        rank_warm_probes,
    )
}

#[allow(clippy::too_many_arguments)]
fn exploration_shot_eval<G: GravityEvalContext>(
    context: &AimContext,
    speeds: &[f64],
    obstacles: &[(f64, f64, f64)],
    exhausted_targets: &HashSet<(Point, u64)>,
    gravity: Option<&mut G>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    rank_warm_probes: bool,
) -> ShotPlan {
    let mut gravity_opt = gravity;
    let min_slingshots = context.min_slingshots;
    let mut ordered = context.enemies.clone();
    ordered.sort_by(|a, b| {
        let da = (a.x - context.origin.x).hypot(a.y - context.origin.y);
        let db = (b.x - context.origin.x).hypot(b.y - context.origin.y);
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut target_pool = if min_slingshots == 0 {
        ordered[..ordered.len().min(3)].to_vec()
    } else {
        ordered
    };
    let early_hidden_probe =
        min_slingshots == 0 && gravity_opt.as_ref().is_some_and(|g| g.paths_seen() < 4);
    if early_hidden_probe {
        let cx = BATTLEFIELD_W * 0.5 - context.origin.x;
        let cy = BATTLEFIELD_H * 0.5 - context.origin.y;
        target_pool.sort_by(|a, b| {
            let da = -((a.x - context.origin.x) * cx + (a.y - context.origin.y) * cy);
            let db = -((b.x - context.origin.x) * cx + (b.y - context.origin.y) * cy);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    let enemy_index = (context.shot_number
        + if rank_warm_probes {
            recent_trajectories.len()
        } else {
            0
        })
        % target_pool.len();
    let mut rotated_enemies = target_pool[enemy_index..].to_vec();
    rotated_enemies.extend_from_slice(&target_pool[..enemy_index]);
    let target = rotated_enemies[0];
    let origin_x = context.origin.x;
    let origin_y = context.origin.y;
    let bearing = (origin_y - target.y)
        .atan2(target.x - origin_x)
        .to_degrees();

    let (rotated_offsets, candidate_speeds): (Vec<f64>, Vec<f64>) = if min_slingshots > 0 {
        let offsets = [
            -14.0, 14.0, -9.0, 9.0, -6.0, 6.0, -4.0, 4.0, -18.0, 18.0, -24.0, 24.0, -32.0, 32.0,
        ];
        let bot_seed = (origin_x * 0.17 + origin_y * 0.31) as usize;
        let now_ticks = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
            * 5.0) as usize;
        let offset_index = (context.shot_number * 3 + now_ticks + bot_seed) % offsets.len();
        let mut rot = offsets[offset_index..].to_vec();
        rot.extend_from_slice(&offsets[..offset_index]);
        let mut cs: Vec<f64> = [7.0, 8.0, 6.0, 10.0, 5.0, 12.0, 15.0]
            .into_iter()
            .filter(|s| speeds.contains(s))
            .collect();
        if cs.is_empty() {
            cs = speeds.to_vec();
        }
        (rot, cs)
    } else {
        let offsets = [
            0.0, -1.2, 1.2, -2.5, 2.5, -4.5, 4.5, -7.5, 7.5, -12.0, 12.0, -18.0, 18.0, -26.0, 26.0,
        ];
        let offset_index = context.shot_number % offsets.len();
        let mut rot = offsets[offset_index..].to_vec();
        rot.extend_from_slice(&offsets[..offset_index]);
        let pref: &[f64] = if early_hidden_probe {
            &[8.0, 10.0, 7.0, 15.0, 20.0]
        } else {
            &[30.0, 20.0, 15.0, 10.0]
        };
        let mut cs: Vec<f64> = pref
            .iter()
            .copied()
            .filter(|s| speeds.contains(s))
            .collect();
        if cs.is_empty() {
            cs = vec![*speeds.last().unwrap()];
        }
        (rot, cs)
    };

    let sim_obstacles: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|&(ox, oy, orad)| (ox, oy, orad, orad * orad))
        .collect();
    let enemy_coords: Vec<(f64, f64)> = context.enemies.iter().map(|e| (e.x, e.y)).collect();
    let mut best_candidate: Option<(f64, ShotPlan)> = None;

    for enemy in &rotated_enemies {
        for &speed in &candidate_speeds {
            if exhausted_targets.contains(&(*enemy, canon_f64_bits(speed))) {
                continue;
            }
            let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
                .iter()
                .map(|&(ox, oy, orad)| {
                    let cap_r = capture_radius(orad, speed);
                    (ox, oy, cap_r, cap_r * cap_r)
                })
                .collect();
            let b = (origin_y - enemy.y).atan2(enemy.x - origin_x).to_degrees();
            let dist = (enemy.x - origin_x).hypot(enemy.y - origin_y);
            for &offset in &rotated_offsets {
                let cand_angle = (b + offset).rem_euclid(360.0);
                let crashed = crashed_angles.iter().any(|&(cs, ca)| {
                    (speed - cs).abs() < 0.1 && angle_delta_deg(cand_angle, ca).abs() <= 1.4
                });
                let rad = cand_angle.to_radians();
                let ray_dx = dist * rad.cos();
                let ray_dy = -dist * rad.sin();
                let seg_sq = ray_dx * ray_dx + ray_dy * ray_dy;
                let mut clear = true;
                let mut min_obs_clear = f64::INFINITY;
                for &(ox, oy, cap_r, r_sq) in &obstacle_data {
                    if seg_sq == 0.0 {
                        let d_sq = (origin_x - ox).powi(2) + (origin_y - oy).powi(2);
                        if d_sq <= r_sq {
                            clear = false;
                        }
                        min_obs_clear = min_obs_clear.min(d_sq.sqrt() - cap_r);
                        continue;
                    }
                    let u = ((ox - origin_x) * ray_dx + (oy - origin_y) * ray_dy) / seg_sq;
                    if u <= 0.0 {
                        continue;
                    }
                    let frac = u.min(1.0);
                    let d_sq = (origin_x + frac * ray_dx - ox).powi(2)
                        + (origin_y + frac * ray_dy - oy).powi(2);
                    if d_sq <= r_sq {
                        clear = false;
                    }
                    min_obs_clear = min_obs_clear.min(d_sq.sqrt() - cap_r);
                }
                if clear {
                    if let Some(ref mut grav) = gravity_opt {
                        if grav.paths_seen() > 0 || !sim_obstacles.is_empty() || min_slingshots > 0
                        {
                            let (_, miss0, _, _, _) = single_target_eval_eval(
                                origin_x,
                                origin_y,
                                enemy.x,
                                enemy.y,
                                speed,
                                cand_angle,
                                1.0,
                                200,
                                *grav,
                                &sim_obstacles,
                                0,
                                &enemy_coords,
                            );
                            if !miss0.is_finite() {
                                clear = false;
                                min_obs_clear = min_obs_clear.min(-10.0);
                            } else if min_slingshots > 0 && miss0 <= 12.0 {
                                clear = false;
                                min_obs_clear = min_obs_clear.min(-25.0);
                            }
                        }
                    }
                }
                let mut recent =
                    is_recent_route(origin_x, origin_y, cand_angle, speed, recent_trajectories);
                if rank_warm_probes && !recent_trajectories.is_empty() {
                    recent = recent
                        || recent_trajectories.iter().any(|&(rx, ry, ra, _)| {
                            (origin_x - rx).hypot(origin_y - ry) <= 12.0
                                && angle_delta_deg(cand_angle, ra).abs() <= 5.0
                        });
                }
                if clear && !crashed && !recent && !(rank_warm_probes && early_hidden_probe) {
                    return ShotPlan::new(cand_angle, speed, false, *enemy);
                }
                if !crashed
                    && !recent
                    && best_candidate
                        .as_ref()
                        .is_none_or(|(best_clr, _)| min_obs_clear > *best_clr)
                {
                    best_candidate = Some((
                        min_obs_clear,
                        ShotPlan::new(cand_angle, speed, false, *enemy),
                    ));
                }
            }
        }
    }

    if let Some((_, plan)) = best_candidate {
        return plan;
    }
    let fallback_off = if min_slingshots == 0 {
        rotated_offsets[0]
    } else {
        45.0
    };
    ShotPlan::new(
        (bearing + fallback_off).rem_euclid(360.0),
        candidate_speeds[0],
        false,
        target,
    )
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
struct HiddenCorridorChoice {
    not_hit: bool,
    miss: f64,
    cost: f64,
    speed: f64,
    angle: f64,
    target_index: usize,
    confidence: f64,
    flight_frames: f64,
    slingshots: usize,
}

fn select_hidden_finalists(
    ranked: &[HiddenCorridorChoice],
    min_slingshots: usize,
    enemies: &[Point],
    collect_alternates: bool,
    fast_multishot: bool,
) -> Vec<HiddenCorridorChoice> {
    let max_finalists = if fast_multishot {
        2
    } else if collect_alternates {
        6
    } else {
        4
    };
    let mut finalists: Vec<HiddenCorridorChoice> = Vec::new();
    let distinct = |choice: &HiddenCorridorChoice, fins: &[HiddenCorridorChoice]| -> bool {
        for f in fins {
            let ang_delta = angle_delta_deg(choice.angle, f.angle).abs();
            let same_target =
                enemies[choice.target_index].dist(enemies[f.target_index]) <= PLAYER_RADIUS;
            if min_slingshots > 0
                && same_target
                && (choice.speed - f.speed).abs() <= 0.5
                && ang_delta < 3.0
            {
                return false;
            }
            if choice.speed == f.speed && ang_delta < 3.0 {
                return false;
            }
        }
        true
    };
    for c in ranked {
        if finalists.iter().all(|o| c.target_index != o.target_index) && distinct(c, &finalists) {
            finalists.push(c.clone());
        }
        if finalists.len() >= max_finalists {
            break;
        }
    }
    for c in ranked {
        if finalists.len() >= max_finalists {
            break;
        }
        if distinct(c, &finalists) {
            finalists.push(c.clone());
        }
    }
    finalists
}

fn clearance_adjusted_cost(
    cost: f64,
    miss: f64,
    confidence: f64,
    clearance: f64,
    clearance_rank_enabled: bool,
) -> f64 {
    if clearance_rank_enabled && miss <= PLAYER_RADIUS && confidence >= 0.30 && clearance < 1e29 {
        cost + (18.0 - clearance).max(0.0) * 0.12 - 0.015 * clearance.clamp(0.0, 120.0)
    } else {
        cost
    }
}

fn verify_hidden_wire_window<F>(
    finalists: &[EvaluationInput],
    evaluator: &mut F,
) -> Option<(EvaluationInput, EvaluationResult)>
where
    F: FnMut(&[EvaluationInput]) -> Vec<EvaluationResult>,
{
    if finalists.iter().any(|c| c.min_slingshots > 0) {
        return None;
    }
    for candidate in finalists.iter().take(6) {
        let wa = wire_angle_4dp(candidate.angle);
        let wire_cand = EvaluationInput {
            angle: wa,
            ..*candidate
        };
        let n1 = EvaluationInput {
            angle: (wa - 0.004).rem_euclid(360.0),
            ..*candidate
        };
        let n2 = EvaluationInput {
            angle: (wa + 0.004).rem_euclid(360.0),
            ..*candidate
        };
        let results = evaluator(&[wire_cand, n1, n2]);
        let center = results[0];
        if !center.miss.is_finite()
            || center.miss > PLAYER_RADIUS
            || center.target != candidate.target
        {
            continue;
        }
        let ok = results[1..].iter().all(|r| {
            r.miss.is_finite() && r.miss <= PLAYER_RADIUS + 0.25 && r.target == candidate.target
        });
        if ok {
            return Some((wire_cand, center));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct MatureHiddenCandidate {
    angle: f64,
    result: SimEvalResult,
    target_index: usize,
    cost: f64,
}

pub fn choose_hidden_quick_opener(
    context: &AimContext,
    gravity: &mut GravityField,
    energy: f64,
    obstacles: &[(f64, f64, f64)],
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
) -> Option<ShotPlan> {
    if context.min_slingshots != 0
        || gravity.paths_seen < 4
        || energy < HIDDEN_CHEAP_VERIFIED_MIN_SPEED
    {
        return None;
    }

    let regions = gravity.planet_regions(&[], &[]);
    let high_support_planets = regions.iter().filter(|region| region.hits >= 2).count();
    let mature = regions.len() >= HIDDEN_EXPECTED_PLANETS.saturating_sub(1)
        && high_support_planets >= HIDDEN_EXPECTED_PLANETS * 5 / 6;
    let (planets, grid) = if mature {
        sync_mature_hidden_grid(gravity)
    } else {
        sync_hidden_grid(gravity)
    };
    let clearance_extra = if high_support_planets < 12 {
        9.5
    } else if high_support_planets < 20 {
        6.5
    } else {
        3.5
    };
    let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|&(x, y, radius)| {
            let radius = radius + clearance_extra;
            (x, y, radius, radius * radius)
        })
        .collect();
    let speeds = hidden_speed_order(context, energy, false);
    if speeds.is_empty() {
        return None;
    }

    direct_root::Search {
        context,
        planets: &planets,
        grid,
        obstacle_data: &obstacle_data,
        crashed_angles,
        speeds: &speeds,
        clean_miss: 1.2,
        clean_flight: 55.0,
        energy,
        fast_multishot: false,
    }
    .run_quick(exhausted_targets)
}

fn choose_hidden_mature_shot<G: GravityEvalContext>(
    context: &AimContext,
    gravity: &mut G,
    regions: &[PlanetRegion],
    detected_planets: &[Planet],
    high_support_planets: usize,
    energy: f64,
    engaged_target: Option<Point>,
    obstacles: &[(f64, f64, f64)],
    crashed_angles: &[(f64, f64)],
    exhausted_targets: &HashSet<(Point, u64)>,
    fast_multishot: bool,
    direct_root_enabled: bool,
) -> Option<ShotPlan> {
    if context.enemies.is_empty() {
        return None;
    }

    let min_slingshots = context.min_slingshots;
    let speeds = hidden_mature_speed_order(context, energy, min_slingshots, fast_multishot);
    if speeds.is_empty() {
        return None;
    }

    let (planets, grid) = sync_mature_hidden_grid_eval(gravity);
    let clearance_extra = if min_slingshots > 0 {
        0.0
    } else if high_support_planets < 12 {
        9.5
    } else if high_support_planets < 20 {
        6.5
    } else {
        3.5
    };
    let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|&(x, y, radius)| {
            let radius = radius + clearance_extra;
            (x, y, radius, radius * radius)
        })
        .collect();
    let angles = focused_direct_angles(context, detected_planets);
    if angles.is_empty() {
        return None;
    }

    let origin_x = context.origin.x;
    let origin_y = context.origin.y;
    let enemy_coords: Vec<(f64, f64)> = context.enemies.iter().map(|e| (e.x, e.y)).collect();
    let max_distance = context
        .enemies
        .iter()
        .map(|enemy| (enemy.x - origin_x).hypot(enemy.y - origin_y))
        .fold(0.0, f64::max);
    let finalist_cap = if fast_multishot { 2 } else { 4 };
    let clean_miss = if fast_multishot { 1.5 } else { 1.2 };
    let clean_flight = if fast_multishot { 65.0 } else { 45.0 };
    let enemy_weights = &context.enemy_weights;
    let mut best_extended: Option<(f64, ShotPlan)> = None;

    if direct_root_enabled && min_slingshots == 0 {
        let request = direct_root::Search {
            context,
            planets: &planets,
            grid: Arc::clone(&grid),
            obstacle_data: &obstacle_data,
            crashed_angles,
            speeds: &speeds,
            clean_miss,
            clean_flight,
            energy,
            fast_multishot,
        };
        if let Some(plan) = request.run_excluding(exhausted_targets) {
            let target_index = context
                .enemies
                .iter()
                .position(|enemy| *enemy == plan.target);
            let race_penalty = incoming_race_penalty(
                target_index
                    .and_then(|index| context.enemy_incoming.get(index))
                    .copied()
                    .flatten(),
                plan.flight_frames,
            );
            let score = plan.flight_frames * 0.25
                + if min_slingshots == 0 {
                    hidden_flight_penalty(plan.flight_frames)
                } else {
                    0.0
                }
                + race_penalty
                + speed_cost_weight(energy, context.enemies.len(), fast_multishot) * plan.speed;
            best_extended = Some((score, plan));
        }
    }

    let mut fast_arrivals: HashMap<usize, f64> = HashMap::new();
    for speed in speeds {
        let valid_angles = filter_blocked_angles(&angles, speed, crashed_angles);
        if valid_angles.is_empty() {
            continue;
        }
        let coarse_dt = 0.5;
        let max_frames = (2.5 * max_distance / speed + 60.0).clamp(120.0, 600.0);
        let max_steps = (max_frames / coarse_dt).ceil() as usize;
        let max_enemy_frames = vec![max_frames + 10.0; enemy_coords.len()];
        let coarse_results = eval_hidden_batch_par(
            origin_x,
            origin_y,
            &planets,
            Arc::clone(&grid),
            &obstacle_data,
            &enemy_coords,
            &max_enemy_frames,
            &valid_angles,
            speed,
            coarse_dt,
            max_steps,
            min_slingshots,
            true,
        );
        let coarse: Vec<MatureHiddenCandidate> = coarse_results
            .into_iter()
            .enumerate()
            .filter_map(|(index, result)| {
                let target_index = usize::try_from(result.target_index).ok()?;
                if target_index >= context.enemies.len()
                    || exhausted_targets
                        .contains(&(context.enemies[target_index], canon_f64_bits(speed)))
                    || !result.miss.is_finite()
                    || result.miss > 24.0
                    || result.slingshots < min_slingshots as i32
                    || (speed < 10.0 && result.flight_frames > HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT)
                    || (fast_multishot
                        && result.flight_frames
                            > if speed < 10.0 {
                                HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
                            } else {
                                55.0
                            })
                {
                    return None;
                }
                let target_point = context.enemies[target_index];
                let is_engaged = engaged_target
                    .is_some_and(|engaged| target_point.dist(engaged) <= PLAYER_RADIUS);
                if min_slingshots == 0
                    && gravity.paths_seen() >= 4
                    && energy < 80.0
                    && !is_engaged
                    && result.flight_frames > 115.0
                {
                    return None;
                }
                let (_, _, physics_risk) = hidden_physics_risk(
                    regions,
                    speed,
                    result.confidence,
                    result.flight_frames,
                    min_slingshots,
                    energy,
                );
                let target_bonus = enemy_weights.get(target_index).copied().unwrap_or(0.0);
                let flight_penalty = if min_slingshots == 0 {
                    hidden_flight_penalty(result.flight_frames)
                } else {
                    result.flight_frames * 0.05
                };
                let race_penalty = incoming_race_penalty(
                    context.enemy_incoming.get(target_index).copied().flatten(),
                    result.flight_frames,
                );
                let cost = (result.miss - PLAYER_RADIUS).max(0.0)
                    + 0.35 * result.miss.min(PLAYER_RADIUS)
                    + physics_risk
                    + flight_penalty
                    + race_penalty
                    - target_bonus;
                Some(MatureHiddenCandidate {
                    angle: valid_angles[index],
                    result,
                    target_index,
                    cost,
                })
            })
            .collect();
        let finalists = select_mature_hidden_finalists(coarse, finalist_cap);

        for candidate in finalists {
            let fine_offsets = [-0.12, -0.06, -0.03, 0.0, 0.03, 0.06, 0.12];
            let fine_unwrapped: Vec<f64> = fine_offsets
                .iter()
                .map(|offset| candidate.angle + offset)
                .collect();
            let fine_angles: Vec<f64> =
                fine_unwrapped.iter().map(|a| a.rem_euclid(360.0)).collect();
            let fine_steps = ((candidate.result.flight_frames + 30.0) / 0.04)
                .ceil()
                .clamp(120.0, (max_frames / 0.04).ceil()) as usize;
            let fine_max_enemy_frames = vec![fine_steps as f64 * 0.04 + 10.0; enemy_coords.len()];
            let fine_results = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets,
                Arc::clone(&grid),
                &obstacle_data,
                &enemy_coords,
                &fine_max_enemy_frames,
                &fine_angles,
                speed,
                0.04,
                fine_steps,
                min_slingshots,
                true,
            );
            let Some((best_index, mut best_result)) = fine_results
                .iter()
                .enumerate()
                .filter(|(_, result)| {
                    result.target_index == candidate.target_index as i32
                        && result.miss.is_finite()
                        && result.slingshots >= min_slingshots as i32
                })
                .min_by(|(_, left), (_, right)| {
                    left.miss
                        .partial_cmp(&right.miss)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(index, result)| (index, *result))
            else {
                continue;
            };
            if best_result.confidence < 0.35 {
                continue;
            }

            let verified_center = wire_angle_4dp(fine_unwrapped[best_index]);
            let mut refined_angle = verified_center;
            let mut evaluated_angles = fine_unwrapped.clone();
            let mut signed_samples: Vec<(f64, Option<f64>)> = fine_unwrapped
                .iter()
                .zip(&fine_results)
                .map(|(&angle, result)| {
                    (
                        angle,
                        (result.target_index == candidate.target_index as i32
                            && result.miss.is_finite())
                        .then_some(result.signed_miss),
                    )
                })
                .collect();
            for _ in 0..4 {
                if best_result.miss <= 0.4 {
                    break;
                }
                let Some(bracket) = select_secant_bracket(&signed_samples) else {
                    break;
                };
                let retries = secant_retry_angles(bracket, &evaluated_angles);
                let Some(&retry) = retries.first() else {
                    break;
                };
                let retry_results = eval_hidden_batch_par(
                    origin_x,
                    origin_y,
                    &planets,
                    Arc::clone(&grid),
                    &obstacle_data,
                    &enemy_coords,
                    &fine_max_enemy_frames,
                    &[retry.rem_euclid(360.0)],
                    speed,
                    0.04,
                    fine_steps,
                    min_slingshots,
                    true,
                );
                let result = retry_results[0];
                evaluated_angles.push(retry);
                signed_samples.push((
                    retry,
                    (result.target_index == candidate.target_index as i32
                        && result.miss.is_finite())
                    .then_some(result.signed_miss),
                ));
                if result.target_index == candidate.target_index as i32
                    && result.miss < best_result.miss
                    && result.miss.is_finite()
                {
                    refined_angle = wire_angle_4dp(retry);
                    best_result = result;
                }
            }
            if best_result.miss > 2.8 {
                continue;
            }
            let neighbor_angles = [
                (refined_angle - 0.03).rem_euclid(360.0),
                refined_angle,
                (refined_angle + 0.03).rem_euclid(360.0),
            ];
            let neighbor_results = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets,
                Arc::clone(&grid),
                &obstacle_data,
                &enemy_coords,
                &fine_max_enemy_frames,
                &neighbor_angles,
                speed,
                0.04,
                fine_steps,
                min_slingshots,
                true,
            );
            let neighbor_robust = neighbor_results.iter().all(|result| {
                result.target_index == candidate.target_index as i32
                    && result.miss.is_finite()
                    && result.miss <= PLAYER_RADIUS + 0.25
                    && result.slingshots >= min_slingshots as i32
            });
            if !neighbor_robust {
                continue;
            }

            if speed >= 15.0 {
                fast_arrivals
                    .entry(candidate.target_index)
                    .and_modify(|flight| *flight = flight.min(best_result.flight_frames))
                    .or_insert(best_result.flight_frames);
            } else if !fast_multishot && speed < 15.0 {
                if let Some(&fast_flight) = fast_arrivals.get(&candidate.target_index) {
                    let race_hint = context
                        .enemy_incoming
                        .get(candidate.target_index)
                        .copied()
                        .flatten();
                    let loses_race = context.competitive_pressure
                        || incoming_race_penalty(race_hint, best_result.flight_frames) > 0.0;
                    if should_keep_fast_opener(
                        energy,
                        loses_race,
                        best_result.flight_frames,
                        fast_flight,
                    ) {
                        continue;
                    }
                }
            }

            let mut plan = ShotPlan::new(
                refined_angle,
                speed,
                true,
                context.enemies[candidate.target_index],
            );
            plan.slingshots = best_result.slingshots.max(0) as usize;
            plan.flight_frames = best_result.flight_frames;
            let candidate_clean_flight = if fast_multishot {
                if speed < 10.0 {
                    HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
                } else {
                    55.0
                }
            } else {
                clean_flight
            };
            if best_result.miss <= clean_miss && best_result.flight_frames <= candidate_clean_flight
            {
                let flight_penalty = if min_slingshots == 0 {
                    hidden_flight_penalty(best_result.flight_frames)
                } else {
                    0.0
                };
                let score = best_result.miss
                    + 0.25 * best_result.flight_frames
                    + flight_penalty
                    + incoming_race_penalty(
                        context
                            .enemy_incoming
                            .get(candidate.target_index)
                            .copied()
                            .flatten(),
                        best_result.flight_frames,
                    );
                let score = score
                    + speed_cost_weight(energy, context.enemies.len(), fast_multishot) * speed;
                if best_extended.as_ref().is_none_or(|(best, _)| score < *best) {
                    best_extended = Some((score, plan));
                }
                continue;
            }
            let flight_limit = if fast_multishot {
                65.0
            } else if speed <= 12.0 {
                52.0
            } else {
                95.0
            };
            if best_result.flight_frames <= flight_limit
                && !exhausted_targets.contains(&(plan.target, canon_f64_bits(speed)))
            {
                let mass_sens = if best_result.flight_frames > 42.0 {
                    let px: Vec<f64> = detected_planets.iter().map(|p| p.x).collect();
                    let py: Vec<f64> = detected_planets.iter().map(|p| p.y).collect();
                    let pr: Vec<f64> = detected_planets.iter().map(|p| p.radius).collect();
                    let pr_sq: Vec<f64> = pr.iter().map(|r| r * r).collect();
                    let ex: Vec<f64> = enemy_coords.iter().map(|p| p.0).collect();
                    let ey: Vec<f64> = enemy_coords.iter().map(|p| p.1).collect();
                    let mut perturbed = Vec::with_capacity(3);
                    for scale in [1.0, 0.975, 1.025] {
                        let pm: Vec<f64> =
                            detected_planets.iter().map(|p| p.mass * scale).collect();
                        perturbed.push(eval_informed_single(
                            origin_x,
                            origin_y,
                            &px,
                            &py,
                            &pr,
                            &pr_sq,
                            &pm,
                            &ex,
                            &ey,
                            refined_angle,
                            speed,
                            0.04,
                            best_result.flight_frames + 30.0,
                            min_slingshots as i32,
                            None,
                            None,
                        ));
                    }
                    if perturbed
                        .iter()
                        .all(|r| r.target_index == candidate.target_index as i32 && r.miss < 1e20)
                    {
                        let nominal = perturbed[0].signed_miss;
                        Some(
                            (perturbed[2].signed_miss - nominal)
                                .abs()
                                .max((perturbed[1].signed_miss - nominal).abs()),
                        )
                    } else {
                        None
                    }
                } else {
                    Some(0.0)
                };
                if mass_sens.is_some_and(|sensitivity| {
                    best_result.flight_frames <= 42.0
                        || sensitivity <= if speed <= 15.0 { 6.5 } else { 9.0 }
                }) {
                    let mass_sens = mass_sens.unwrap_or(0.0);
                    let target_bonus = enemy_weights
                        .get(candidate.target_index)
                        .copied()
                        .unwrap_or(0.0);
                    let score = best_result.miss
                        + 0.25 * best_result.flight_frames
                        + if min_slingshots == 0 {
                            hidden_flight_penalty(best_result.flight_frames)
                        } else {
                            0.0
                        }
                        + incoming_race_penalty(
                            context
                                .enemy_incoming
                                .get(candidate.target_index)
                                .copied()
                                .flatten(),
                            best_result.flight_frames,
                        )
                        + speed_cost_weight(energy, context.enemies.len(), fast_multishot) * speed
                        + 1.5 * mass_sens
                        + if speed <= 12.0 { 6.0 } else { 0.0 }
                        - target_bonus;
                    if best_extended.as_ref().is_none_or(|(best, _)| score < *best) {
                        best_extended = Some((score, plan));
                    }
                }
            }
        }
    }
    best_extended.map(|(_, plan)| plan)
}

fn select_mature_hidden_finalists(
    candidates: Vec<MatureHiddenCandidate>,
    finalist_cap: usize,
) -> Vec<MatureHiddenCandidate> {
    let mut ranked: Vec<(usize, MatureHiddenCandidate)> =
        candidates.into_iter().enumerate().collect();
    if finalist_cap == 0 || ranked.is_empty() {
        return Vec::new();
    }
    if ranked
        .iter()
        .any(|(_, candidate)| !candidate.cost.is_finite())
    {
        ranked.sort_by(|left, right| {
            left.1
                .cost
                .partial_cmp(&right.1.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        return mature_hidden_diverse_prefix(&ranked, finalist_cap, ranked.len());
    }
    let mut prefix_len = finalist_cap.min(ranked.len());

    loop {
        ranked.select_nth_unstable_by(prefix_len.saturating_sub(1), |left, right| {
            left.1
                .cost
                .partial_cmp(&right.1.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });
        ranked[..prefix_len].sort_by(|left, right| {
            left.1
                .cost
                .partial_cmp(&right.1.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.0.cmp(&right.0))
        });

        let finalists = mature_hidden_diverse_prefix(&ranked, finalist_cap, prefix_len);
        if finalists.len() == finalist_cap || prefix_len == ranked.len() {
            return finalists;
        }
        prefix_len = (prefix_len.saturating_mul(2)).min(ranked.len());
    }
}

fn mature_hidden_diverse_prefix(
    ranked: &[(usize, MatureHiddenCandidate)],
    finalist_cap: usize,
    prefix_len: usize,
) -> Vec<MatureHiddenCandidate> {
    let mut finalists: Vec<MatureHiddenCandidate> = Vec::with_capacity(finalist_cap);
    for (_, candidate) in ranked.iter().take(prefix_len) {
        if finalists.iter().all(|other| {
            other.target_index != candidate.target_index
                || angle_delta_deg(other.angle, candidate.angle).abs() > 1.2
        }) {
            finalists.push(*candidate);
            if finalists.len() >= finalist_cap {
                break;
            }
        }
    }
    finalists
}

#[cfg(test)]
mod mature_finalist_selection_tests {
    use super::{
        angle_delta_deg, select_mature_hidden_finalists, MatureHiddenCandidate, SimEvalResult,
    };

    fn candidate(target_index: usize, angle: f64, cost: f64) -> MatureHiddenCandidate {
        MatureHiddenCandidate {
            angle,
            result: SimEvalResult::default(),
            target_index,
            cost,
        }
    }

    fn full_stable_sort_oracle(
        candidates: &[MatureHiddenCandidate],
        finalist_cap: usize,
    ) -> Vec<MatureHiddenCandidate> {
        let mut ranked = candidates.to_vec();
        ranked.sort_by(|left, right| {
            left.cost
                .partial_cmp(&right.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut finalists: Vec<MatureHiddenCandidate> = Vec::with_capacity(finalist_cap);
        for candidate in ranked {
            if finalists.iter().all(|other| {
                other.target_index != candidate.target_index
                    || angle_delta_deg(other.angle, candidate.angle).abs() > 1.2
            }) {
                finalists.push(candidate);
                if finalists.len() >= finalist_cap {
                    break;
                }
            }
        }
        finalists
    }

    fn assert_same_selection(candidates: Vec<MatureHiddenCandidate>, finalist_cap: usize) {
        let expected = full_stable_sort_oracle(&candidates, finalist_cap);
        let actual = select_mature_hidden_finalists(candidates, finalist_cap);
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.target_index, expected.target_index);
            assert_eq!(actual.angle.to_bits(), expected.angle.to_bits());
            assert_eq!(actual.cost.to_bits(), expected.cost.to_bits());
        }
    }

    #[test]
    fn finite_ties_preserve_original_positions_and_angle_wrap() {
        let candidates = vec![
            candidate(0, 359.7, 1.0),
            candidate(0, 0.3, 1.0),
            candidate(1, 42.0, 1.0),
            candidate(2, 90.0, 1.0),
        ];
        let finalists = select_mature_hidden_finalists(candidates.clone(), 4);
        assert_eq!(
            finalists
                .iter()
                .map(|candidate| candidate.angle)
                .collect::<Vec<_>>(),
            [359.7, 42.0, 90.0]
        );
        assert_same_selection(candidates, 4);
    }

    #[test]
    fn clustered_prefix_expands_until_two_or_four_diverse_candidates_are_found() {
        for (cluster_size, cap) in [(2, 2), (5, 2), (3, 4), (9, 4)] {
            let mut candidates: Vec<_> = (0..cluster_size)
                .map(|index| candidate(0, index as f64 * 0.1, index as f64))
                .collect();
            candidates.extend(
                (0..6).map(|index| {
                    candidate(index + 1, 20.0 + index as f64 * 3.0, 10.0 + index as f64)
                }),
            );
            let finalists = select_mature_hidden_finalists(candidates.clone(), cap);
            let naive_prefix =
                full_stable_sort_oracle(&candidates[..cap.min(candidates.len())], cap);
            if cluster_size == 5 && cap == 2 {
                assert_eq!(candidates.len(), 11);
                assert_eq!(finalists.len(), 2);
                assert_eq!(naive_prefix.len(), 1);
            }
            assert_same_selection(candidates, cap);
        }
    }

    #[test]
    fn non_finite_costs_retain_legacy_stable_sort_order() {
        let candidates = vec![
            candidate(0, 0.0, f64::NAN),
            candidate(1, 10.0, 1.0),
            candidate(2, 20.0, f64::INFINITY),
            candidate(3, 30.0, 0.5),
        ];
        assert_same_selection(candidates, 4);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn choose_hidden_shot(
    context: &AimContext,
    gravity: &mut GravityField,
    energy: f64,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    alternate_plans: Option<&mut Vec<ShotPlan>>,
) -> Option<ShotPlan> {
    choose_hidden_shot_impl(
        context,
        gravity,
        energy,
        obstacles,
        engaged_target,
        exhausted_targets,
        crashed_angles,
        recent_trajectories,
        alternate_plans,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn choose_hidden_fast_followup_snapshot(
    context: &AimContext,
    snapshot: &GravitySnapshot,
    cache: &mut WorkerGravityCache,
    energy: f64,
    max_speed: f64,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
) -> Option<ShotPlan> {
    let mut eval = SnapshotGravityEval::new(snapshot, cache);
    choose_hidden_fast_followup_eval(
        context,
        &mut eval,
        energy,
        max_speed,
        obstacles,
        engaged_target,
        exhausted_targets,
        crashed_angles,
        recent_trajectories,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_hidden_fast_followup_eval<G: GravityEvalContext>(
    context: &AimContext,
    gravity: &mut G,
    energy: f64,
    max_speed: f64,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
) -> Option<ShotPlan> {
    if max_speed < HIDDEN_CHEAP_VERIFIED_MIN_SPEED || energy < HIDDEN_CHEAP_VERIFIED_MIN_SPEED {
        return None;
    }
    let plan = choose_hidden_shot_impl(
        context,
        gravity,
        energy.min(max_speed),
        obstacles,
        engaged_target,
        exhausted_targets,
        crashed_angles,
        recent_trajectories,
        None,
        true,
        None,
    )?;
    (plan.learned_field
        && plan.speed <= max_speed
        && plan.flight_frames.is_finite()
        && plan.flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT)
        .then_some(plan)
}

#[allow(clippy::too_many_arguments)]
fn choose_hidden_shot_impl<G: GravityEvalContext>(
    context: &AimContext,
    gravity: &mut G,
    energy: f64,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    mut alternate_plans: Option<&mut Vec<ShotPlan>>,
    fast_multishot: bool,
    direct_followups: Option<&mut Vec<ShotPlan>>,
) -> Option<ShotPlan> {
    let collect_alternates = alternate_plans.is_some() && !fast_multishot;
    if let Some(ref mut alts) = alternate_plans {
        alts.clear();
    }
    let runtime_cfg = gravity.runtime_config();
    let hit_robustness_enabled = runtime_cfg.hidden_hit_robust;
    let min_slingshots = context.min_slingshots;
    let paths_seen = gravity.paths_seen();
    let speeds = if min_slingshots > 0 {
        affordable_speed_tiers(energy, min_slingshots)
    } else if paths_seen >= 4 {
        hidden_speed_order(context, energy, fast_multishot)
    } else {
        available_speeds(energy)
    };
    if speeds.is_empty() {
        return None;
    }
    if min_slingshots == 0 && paths_seen >= 4 && energy < HIDDEN_CHEAP_VERIFIED_MIN_SPEED {
        return None;
    }

    let regions = gravity.planet_regions();
    let detected_planets: Vec<Planet> = regions
        .iter()
        .map(|r| Planet::new(r.x, r.y, r.radius, r.mass))
        .collect();
    let high_support_planets = regions.iter().filter(|r| r.hits >= 2).count();
    if regions.len() >= HIDDEN_EXPECTED_PLANETS.saturating_sub(1)
        && high_support_planets >= HIDDEN_EXPECTED_PLANETS * 5 / 6
    {
        if let Some(mature_plan) = choose_hidden_mature_shot(
            context,
            gravity,
            &regions,
            &detected_planets,
            high_support_planets,
            energy,
            engaged_target,
            obstacles,
            crashed_angles,
            exhausted_targets,
            fast_multishot,
            runtime_cfg.experiment_direct_root,
        ) {
            return Some(mature_plan);
        }

        // Keep the established informed-style hidden solver as a conservative
        // fallback when the bounded hidden search cannot certify a clean lane.
        let fallback_energy = energy.min(30.0);
        let col_radii: Vec<f64> = regions
            .iter()
            .map(|r| {
                let extra = if r.hits <= 1 {
                    4.5
                } else if r.hits == 2 {
                    2.8
                } else {
                    1.8
                };
                (r.radius + extra).min(44.0)
            })
            .collect();
        if let Some(mut inf_plan) = choose_informed_shot(
            context,
            &detected_planets,
            fallback_energy,
            Some(min_slingshots),
            crashed_angles,
            Some(&col_radii),
        ) {
            if exhausted_targets.contains(&(inf_plan.target, canon_f64_bits(inf_plan.speed))) {
                let mut filtered = context.clone();
                let retained: Vec<usize> = filtered
                    .enemies
                    .iter()
                    .enumerate()
                    .filter_map(|(i, target)| (*target != inf_plan.target).then_some(i))
                    .collect();
                filtered.enemies = retained.iter().map(|&i| filtered.enemies[i]).collect();
                filtered.enemy_weights = retained
                    .iter()
                    .filter_map(|&i| context.enemy_weights.get(i).copied())
                    .collect();
                filtered.enemy_incoming = retained
                    .iter()
                    .map(|&i| context.enemy_incoming.get(i).copied().flatten())
                    .collect();
                if !filtered.enemies.is_empty() {
                    if let Some(retry) = choose_informed_shot(
                        &filtered,
                        &detected_planets,
                        fallback_energy,
                        Some(min_slingshots),
                        crashed_angles,
                        Some(&col_radii),
                    ) {
                        inf_plan = retry;
                    }
                }
            }
            let blocked_for_speed: Vec<f64> = crashed_angles
                .iter()
                .filter(|&&(spd, _)| (spd - inf_plan.speed).abs() < 0.1)
                .map(|&(_, ang)| ang)
                .collect();
            if !exhausted_targets.contains(&(inf_plan.target, canon_f64_bits(inf_plan.speed)))
                && !blocked_for_speed
                    .iter()
                    .any(|&bang| angle_delta_deg(inf_plan.angle, bang).abs() <= 1.4)
            {
                let mut selected_plan = inf_plan.clone();
                if runtime_cfg.hidden_mass_robust {
                    let mut cands = vec![inf_plan.clone()];
                    for scale in [0.9, 1.1] {
                        let model: Vec<Planet> = detected_planets
                            .iter()
                            .map(|p| Planet::new(p.x, p.y, p.radius, p.mass * scale))
                            .collect();
                        if let Some(c) = choose_informed_shot(
                            context,
                            &model,
                            energy,
                            Some(min_slingshots),
                            crashed_angles,
                            Some(&col_radii),
                        ) {
                            cands.push(c);
                        }
                    }
                    let model_scenarios: Vec<Vec<Planet>> = [1.0, 0.9, 1.1]
                        .into_iter()
                        .map(|scale| {
                            detected_planets
                                .iter()
                                .enumerate()
                                .map(|(i, p)| Planet::new(p.x, p.y, col_radii[i], p.mass * scale))
                                .collect()
                        })
                        .collect();
                    let nominal_misses: Vec<f64> = model_scenarios
                        .iter()
                        .map(|m| {
                            let mut tr = ShotTrajectory::new(
                                AimContext::new(
                                    context.origin,
                                    vec![cands[0].target],
                                    context.shot_number,
                                    min_slingshots,
                                ),
                                cands[0].speed,
                            );
                            tr.timestep = 0.04;
                            known_trajectory_score(&tr, wire_angle_4dp(cands[0].angle), m).0
                        })
                        .collect();
                    let nominal_hits = nominal_misses[0] <= PLAYER_RADIUS;
                    let mut best_cand = &cands[0];
                    let mut best_key = (
                        nominal_misses
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max),
                        nominal_misses[0],
                    );
                    for cand in &cands[1..] {
                        let misses: Vec<f64> = model_scenarios
                            .iter()
                            .map(|m| {
                                let mut tr = ShotTrajectory::new(
                                    AimContext::new(
                                        context.origin,
                                        vec![cand.target],
                                        context.shot_number,
                                        min_slingshots,
                                    ),
                                    cand.speed,
                                );
                                tr.timestep = 0.04;
                                known_trajectory_score(&tr, wire_angle_4dp(cand.angle), m).0
                            })
                            .collect();
                        if nominal_hits && misses[0] > PLAYER_RADIUS {
                            continue;
                        }
                        let key = (
                            misses.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                            misses[0],
                        );
                        if key < best_key {
                            best_key = key;
                            best_cand = cand;
                        }
                    }
                    selected_plan = best_cand.clone();
                }
                if min_slingshots == 0 && paths_seen >= 4 && selected_plan.speed < 10.0 {
                    // Leave the residual HiddenGrid stages available for a faster lane.
                } else if min_slingshots == 0
                    && paths_seen >= 4
                    && energy < 80.0
                    && !engaged_target
                        .is_some_and(|engaged| selected_plan.target.dist(engaged) <= PLAYER_RADIUS)
                    && selected_plan.flight_frames > 115.0
                {
                    // Long unengaged lobes are not viable in the mature learned field.
                } else if min_slingshots == 0
                    && selected_plan.speed <= 12.0
                    && (selected_plan.flight_frames > 125.0
                        || (energy < 15.5 && selected_plan.flight_frames > 52.0)
                        || (energy < 22.0 && selected_plan.flight_frames > 75.0))
                {
                    // Likewise, reject only this informed fallback.
                } else {
                    let target_index = context
                        .enemies
                        .iter()
                        .position(|enemy| *enemy == selected_plan.target);
                    let race_penalty = incoming_race_penalty(
                        target_index
                            .and_then(|index| context.enemy_incoming.get(index))
                            .copied()
                            .flatten(),
                        selected_plan.flight_frames,
                    );
                    if race_penalty < 8.0 || context.enemies.len() == 1 {
                        return Some(ShotPlan {
                            angle: selected_plan.angle,
                            speed: selected_plan.speed,
                            learned_field: true,
                            target: selected_plan.target,
                            slingshots: selected_plan.slingshots,
                            flight_frames: selected_plan.flight_frames,
                            exact_planets: None,
                            exact_collision_radii: None,
                        });
                    }
                }
            }
        }
        if min_slingshots == 0 {
            return None;
        }
    }

    let mature_field = regions.len() >= HIDDEN_EXPECTED_PLANETS.saturating_sub(1)
        && high_support_planets >= HIDDEN_EXPECTED_PLANETS * 5 / 6;
    if direct_root::midgame_enabled(paths_seen, min_slingshots, mature_field) {
        let midgame_speeds: Vec<f64> = speeds
            .iter()
            .copied()
            .filter(|&speed| speed >= HIDDEN_CHEAP_VERIFIED_MIN_SPEED && speed <= energy)
            .collect();
        if !midgame_speeds.is_empty() {
            let (planets, grid) = sync_hidden_grid_eval(gravity);
            let clearance = if high_support_planets < 12 {
                9.5
            } else if high_support_planets < 20 {
                6.5
            } else {
                3.5
            };
            let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
                .iter()
                .map(|&(x, y, radius)| {
                    let radius = radius + clearance;
                    (x, y, radius, radius * radius)
                })
                .collect();
            let midgame_request = direct_root::Search {
                context,
                planets: &planets,
                grid,
                obstacle_data: &obstacle_data,
                crashed_angles,
                speeds: &midgame_speeds,
                clean_miss: 1.2,
                clean_flight: 45.0,
                energy,
                fast_multishot,
            };
            let mut candidates = midgame_request.run_midgame(exhausted_targets).into_iter();
            if let Some(plan) = candidates.next() {
                if let Some(alternates) = alternate_plans.as_deref_mut() {
                    alternates.extend(candidates.as_slice().iter().cloned());
                }
                if let Some(followups) = direct_followups {
                    followups.extend(candidates);
                }
                return Some(plan);
            }
        }
    }

    let (planets_tuple, hid_grid) = sync_hidden_grid_eval(gravity);
    if direct_root::early_enabled(
        runtime_cfg.experiment_early_direct_root,
        paths_seen,
        min_slingshots,
    ) {
        let clearance = if high_support_planets < 12 {
            9.5
        } else if high_support_planets < 20 {
            6.5
        } else {
            3.5
        };
        let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
            .iter()
            .map(|&(x, y, radius)| {
                let radius = radius + clearance;
                (x, y, radius, radius * radius)
            })
            .collect();
        let early_request = direct_root::Search {
            context,
            planets: &planets_tuple,
            grid: Arc::clone(&hid_grid),
            obstacle_data: &obstacle_data,
            crashed_angles,
            speeds: &speeds,
            clean_miss: 1.2,
            clean_flight: 45.0,
            energy,
            fast_multishot,
        };
        if let Some(plan) = early_request.run() {
            return Some(plan);
        }
    }
    if paths_seen == 0 && obstacles.is_empty() {
        return Some(exploration_shot_eval(
            context,
            &speeds,
            obstacles,
            exhausted_targets,
            Some(gravity),
            crashed_angles,
            recent_trajectories,
            collect_alternates,
        ));
    }

    let default_clearance = if min_slingshots > 0 {
        0.0
    } else if high_support_planets < 12 {
        9.5
    } else if high_support_planets < 20 {
        6.5
    } else {
        3.5
    };
    let clearance_extra = runtime_cfg
        .hidden_clearance
        .unwrap_or(default_clearance)
        .max(0.0);
    let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|&(ox, oy, orad)| {
            let r = orad + clearance_extra;
            (ox, oy, r, r * r)
        })
        .collect();

    let active_enemy_count = context.enemies.len();
    let mut all_enemies_list = context.enemies.clone();
    if min_slingshots > 0 && !context.blocked_enemies.is_empty() {
        all_enemies_list.extend_from_slice(&context.blocked_enemies);
    }
    let enemy_coords: Vec<(f64, f64)> = all_enemies_list.iter().map(|e| (e.x, e.y)).collect();
    let enemy_weights = &context.enemy_weights;
    let origin_x = context.origin.x;
    let origin_y = context.origin.y;
    let mut distances: Vec<f64> = context
        .enemies
        .iter()
        .map(|e| (e.x - origin_x).hypot(e.y - origin_y))
        .collect();
    let max_distance = distances.iter().copied().fold(0.0f64, f64::max);

    let eval_speeds: Vec<f64> = if min_slingshots > 0 {
        let tiers = affordable_speed_tiers(energy, min_slingshots);
        let mean_r = if regions.len() >= 2 {
            regions.iter().map(|r| r.radius).sum::<f64>() / regions.len() as f64
        } else {
            (30.0 + regions.iter().map(|r| r.radius).sum::<f64>()) / (1.0 + regions.len() as f64)
        };
        let mean_m = if regions.len() >= 2 {
            regions.iter().map(|r| r.mass).sum::<f64>() / regions.len() as f64
        } else {
            (2700.0 + regions.iter().map(|r| r.mass).sum::<f64>()) / (1.0 + regions.len() as f64)
        };
        let v_flyby =
            (mean_m / (1.25 * mean_r * SLINGSHOT_MIN_BEND * min_slingshots as f64).max(1.0)).sqrt();
        let min_t = tiers.iter().copied().fold(f64::INFINITY, f64::min);
        let mut ordered = tiers;
        ordered.sort_by(|&a, &b| {
            let ka = (a.max(5.0) / v_flyby.max(5.0)).ln().abs()
                + if min_slingshots <= 2 && a <= 15.0 {
                    0.22 * (15.0 - a).max(0.0) / 5.0
                } else {
                    0.0
                }
                + if (a - 12.0).abs() < 1e-9 && min_slingshots <= 2 {
                    0.25
                } else {
                    0.0
                }
                + if a < 10.0 { 0.35 * (10.0 - a) } else { 0.0 }
                + if context.enemies.len() > 1 && energy - a < min_t {
                    0.45
                } else {
                    0.0
                }
                + if a >= 20.0 { 0.65 } else { 0.0 };
            let kb = (b.max(5.0) / v_flyby.max(5.0)).ln().abs()
                + if min_slingshots <= 2 && b <= 15.0 {
                    0.22 * (15.0 - b).max(0.0) / 5.0
                } else {
                    0.0
                }
                + if (b - 12.0).abs() < 1e-9 && min_slingshots <= 2 {
                    0.25
                } else {
                    0.0
                }
                + if b < 10.0 { 0.35 * (10.0 - b) } else { 0.0 }
                + if context.enemies.len() > 1 && energy - b < min_t {
                    0.45
                } else {
                    0.0
                }
                + if b >= 20.0 { 0.65 } else { 0.0 };
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        if energy >= 10.0 {
            let high: Vec<f64> = ordered.iter().copied().filter(|&s| s >= 8.0).collect();
            if high.is_empty() {
                ordered
            } else {
                high
            }
        } else if energy >= 7.0 {
            let high: Vec<f64> = ordered.iter().copied().filter(|&s| s >= 7.0).collect();
            if high.is_empty() {
                ordered
            } else {
                high
            }
        } else {
            ordered
        }
    } else if paths_seen >= 4 {
        hidden_speed_order(context, energy, fast_multishot)
    } else {
        let med_dist = exact_distance_median(&mut distances);
        let est_conf = (regions
            .iter()
            .map(|r| {
                (0.65 * r.hits as f64
                    + 0.25 * r.supporting_paths as f64
                    + 0.10 * r.ray_intersections as f64)
                    .min(1.0)
            })
            .sum::<f64>()
            / 24.0)
            .min(0.85);
        let mut ordered = speeds.clone();
        ordered.sort_by(|&a, &b| {
            let ka = hidden_physics_risk(&regions, a, est_conf, med_dist / a.max(5.0), 0, energy).2
                + (med_dist / a.max(5.0)) * 0.07;
            let kb = hidden_physics_risk(&regions, b, est_conf, med_dist / b.max(5.0), 0, energy).2
                + (med_dist / b.max(5.0)) * 0.07;
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        if energy >= 10.0 {
            let high: Vec<f64> = ordered.iter().copied().filter(|&s| s >= 10.0).collect();
            if high.is_empty() {
                ordered
            } else {
                high
            }
        } else {
            ordered
        }
    };

    let planet_objs: Vec<Planet> = planets_tuple
        .iter()
        .map(|&(x, y, r_sq, m)| Planet::new(x, y, r_sq.sqrt(), m))
        .collect();
    let focused_candidates = if min_slingshots == 0 {
        focused_direct_angles(context, &planet_objs)
    } else {
        candidate_angles(context, &planet_objs, min_slingshots)
    };
    let mut choices: Vec<HiddenCorridorChoice> = Vec::new();
    let mut direct_hit_count = 0usize;
    let mut checked_speeds_with_hit = 0usize;
    let mut best_hit_hazard = f64::INFINITY;
    let mut stop_fast_search = false;

    let stage1_speeds: &[f64] = if min_slingshots > 0 && planets_tuple.len() < min_slingshots {
        &[]
    } else {
        &eval_speeds
    };

    for phase in 0..=usize::from(min_slingshots == 0) {
        if phase == 1 && (choices.iter().any(|c| !c.not_hit) || direct_hit_count > 0) {
            break;
        }
        let fallback_candidates;
        let candidates = if phase == 0 {
            &focused_candidates
        } else {
            fallback_candidates = fallback_direct_angles(context, &planet_objs);
            &fallback_candidates
        };
        for &speed in stage1_speeds {
            let valid_angs = filter_blocked_angles(candidates, speed, crashed_angles);
            if valid_angs.is_empty() {
                continue;
            }
            let coarse_dt = if min_slingshots > 0 { 1.0 } else { 1.25 };
            let (max_frames, max_ef) = if min_slingshots > 0 {
                let mf = (2.4 * max_distance / speed + 100.0)
                    .max(420.0 + min_slingshots as f64 * 160.0)
                    .min(1100.0);
                (mf, vec![mf + 10.0; enemy_coords.len()])
            } else {
                let mf = (2.5 * max_distance / speed + 60.0).clamp(120.0, 600.0);
                let mef = enemy_coords
                    .iter()
                    .map(|&(ex, ey)| 2.5 * (ex - origin_x).hypot(ey - origin_y) / speed + 60.0)
                    .collect();
                (mf, mef)
            };
            let max_steps = (max_frames / coarse_dt).round() as usize;
            let res_arr = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets_tuple,
                Arc::clone(&hid_grid),
                &obstacle_data,
                &enemy_coords,
                &max_ef,
                &valid_angs,
                speed,
                coarse_dt,
                max_steps,
                min_slingshots,
                min_slingshots > 0,
            );
            let mut speed_has_hit = false;
            for (i, r) in res_arr.into_iter().enumerate() {
                if r.miss >= 1e29
                    || r.target_index < 0
                    || (r.target_index as usize) >= active_enemy_count
                {
                    continue;
                }
                let tidx = r.target_index as usize;
                if speed < 10.0 && r.flight_frames > HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT {
                    continue;
                }
                if fast_multishot && speed >= 10.0 && r.flight_frames > 55.0 {
                    continue;
                }
                let target_pt = context.enemies[tidx];
                let is_engaged =
                    engaged_target.is_some_and(|et| target_pt.dist(et) <= PLAYER_RADIUS);
                if min_slingshots == 0
                    && paths_seen >= 4
                    && energy < 80.0
                    && !is_engaged
                    && r.flight_frames > 115.0
                {
                    continue;
                }
                if speed < 10.0
                    && !obstacles.is_empty()
                    && r.miss > if min_slingshots > 0 { 28.0 } else { 16.0 }
                {
                    continue;
                }
                if exhausted_targets.contains(&(target_pt, canon_f64_bits(speed))) {
                    continue;
                }
                let engagement_bonus = if is_engaged { 6.0 } else { 0.0 };
                let target_bonus = enemy_weights.get(tidx).copied().unwrap_or(0.0);
                let (hazard, _, physics_risk) = hidden_physics_risk(
                    &regions,
                    speed,
                    r.confidence,
                    r.flight_frames,
                    min_slingshots,
                    energy,
                );
                let flight_penalty = if min_slingshots == 0 {
                    hidden_flight_penalty(r.flight_frames)
                } else {
                    r.flight_frames * 0.015
                };
                let race_penalty = incoming_race_penalty(
                    context.enemy_incoming.get(tidx).copied().flatten(),
                    r.flight_frames,
                );
                let miss_pen = (r.miss - PLAYER_RADIUS).max(0.0) + 0.35 * r.miss.min(PLAYER_RADIUS);
                let cost = miss_pen + physics_risk + flight_penalty + race_penalty
                    - engagement_bonus
                    - target_bonus
                    + if min_slingshots == 0 {
                        speed_cost_weight(energy, context.enemies.len(), fast_multishot) * speed
                    } else {
                        0.0
                    };
                let is_hit_cand = r.miss <= PLAYER_RADIUS && r.confidence >= 0.30;
                if is_hit_cand {
                    speed_has_hit = true;
                    best_hit_hazard = best_hit_hazard.min(hazard);
                    let is_distinct = !choices.iter().any(|choice| {
                        !choice.not_hit
                            && (choice.speed - speed).abs() < 1e-9
                            && angle_delta_deg(choice.angle, valid_angs[i]).abs() < 3.0
                    });
                    if is_distinct {
                        direct_hit_count += 1;
                    }
                }
                choices.push(HiddenCorridorChoice {
                    not_hit: !is_hit_cand,
                    miss: r.miss,
                    cost,
                    speed,
                    angle: valid_angs[i],
                    target_index: tidx,
                    confidence: r.confidence,
                    flight_frames: r.flight_frames,
                    slingshots: r.slingshots.max(0) as usize,
                });
            }
            if phase == 0 && speed_has_hit {
                checked_speeds_with_hit += 1;
            }
            let active_race_pressure = context.competitive_pressure
                || context
                    .enemies
                    .iter()
                    .enumerate()
                    .any(|(index, _)| incoming_speed_pressure(context, index));
            if min_slingshots == 0
                && phase == 0
                && ((direct_hit_count >= 2 && best_hit_hazard <= 0.35)
                    || (direct_hit_count >= 1
                        && best_hit_hazard <= 0.25
                        && (!collect_alternates || checked_speeds_with_hit >= 2)))
                && (fast_multishot || energy >= 60.0 || active_race_pressure)
            {
                break;
            }
            if fast_multishot
                && (energy >= 60.0 || speed <= HIDDEN_CHEAP_VERIFIED_MIN_SPEED)
                && choices.iter().any(|choice| {
                    !choice.not_hit && choice.miss <= 1.5 && choice.flight_frames <= 65.0
                })
            {
                stop_fast_search = true;
                break;
            }
            if phase == 1 && (choices.iter().any(|c| !c.not_hit) || direct_hit_count > 0) {
                break;
            }
        }
        if stop_fast_search {
            break;
        }
    }

    if min_slingshots == 0 && !fast_multishot {
        let mut fast_flights = HashMap::new();
        for choice in choices
            .iter()
            .filter(|choice| !choice.not_hit && choice.speed >= 15.0)
        {
            fast_flights
                .entry(choice.target_index)
                .and_modify(|flight: &mut f64| *flight = flight.min(choice.flight_frames))
                .or_insert(choice.flight_frames);
        }
        choices.retain(|choice| {
            if choice.not_hit || choice.speed >= 15.0 {
                return true;
            }
            let Some(&fast_flight) = fast_flights.get(&choice.target_index) else {
                return true;
            };
            let race_hint = context
                .enemy_incoming
                .get(choice.target_index)
                .copied()
                .flatten();
            let loses_race = context.competitive_pressure
                || incoming_race_penalty(race_hint, choice.flight_frames) > 0.0;
            !should_keep_fast_opener(energy, loses_race, choice.flight_frames, fast_flight)
        });
    }

    if choices.is_empty() {
        if min_slingshots == 0 || (energy < 8.0 && (paths_seen == 0 || paths_seen >= 2)) {
            return None;
        }
        return Some(exploration_shot_eval(
            context,
            &speeds,
            obstacles,
            exhausted_targets,
            Some(gravity),
            crashed_angles,
            recent_trajectories,
            collect_alternates,
        ));
    }

    choices.sort_by(|a, b| {
        a.not_hit.cmp(&b.not_hit).then_with(|| {
            a.cost
                .partial_cmp(&b.cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });
    let finalists = select_hidden_finalists(
        &choices,
        min_slingshots,
        &context.enemies,
        collect_alternates,
        fast_multishot,
    );

    let mut s2_offsets: Vec<f64> = (-15..=15).map(|k| k as f64 * 0.04).collect();
    s2_offsets.extend((-14..=-5).map(|k| k as f64 * 0.12));
    s2_offsets.extend((6..=14).map(|k| k as f64 * 0.12));

    struct Stage2Winner {
        miss: f64,
        cert: f64,
        flight: f64,
        speed: f64,
        index: usize,
        slingshots: usize,
        samples_s2: Vec<(f64, f64)>,
    }

    let mut stage2_winners: Vec<Stage2Winner> = Vec::new();
    for fin in &finalists {
        let speed = fin.speed;
        let base_angle = fin.angle;
        let index = fin.target_index;
        let blocked_for_speed: Vec<f64> = crashed_angles
            .iter()
            .filter(|&&(spd, _)| (spd - speed).abs() < 0.1)
            .map(|&(_, ang)| ang)
            .collect();
        let target_pt = context.enemies[index];
        let dist_to_target = (target_pt.x - origin_x).hypot(target_pt.y - origin_y);
        let est_frames =
            ((fin.flight_frames as usize) + 28).max((1.3 * dist_to_target / speed) as usize + 20);
        let refine_frames = refine_horizon_frames(min_slingshots, est_frames, fin.flight_frames);
        let s2_dt = 0.5;
        let refine_steps = ((refine_frames as f64) / s2_dt).round() as usize;
        let max_ef1 = vec![refine_frames as f64 + 10.0; enemy_coords.len()];
        let unwrapped_list: Vec<f64> = s2_offsets
            .iter()
            .map(|&off| base_angle + off)
            .filter(|&u| {
                !blocked_for_speed
                    .iter()
                    .any(|&bang| angle_delta_deg(u, bang).abs() <= 1.2)
            })
            .collect();
        let mut samples_s2 = Vec::new();
        let mut best_med: Option<(f64, f64, f64, f64, usize)> = None;
        if !unwrapped_list.is_empty() {
            let wrapped_list: Vec<f64> =
                unwrapped_list.iter().map(|u| u.rem_euclid(360.0)).collect();
            let res_arr = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets_tuple,
                Arc::clone(&hid_grid),
                &obstacle_data,
                &enemy_coords,
                &max_ef1,
                &wrapped_list,
                speed,
                s2_dt,
                refine_steps,
                min_slingshots,
                true,
            );
            for (&cand_u, rk) in unwrapped_list.iter().zip(res_arr.into_iter()) {
                if rk.miss >= 1e29 || rk.target_index != index as i32 {
                    continue;
                }
                samples_s2.push((cand_u, rk.signed_miss));
                if best_med.is_none_or(|b| rk.miss < b.0) {
                    best_med = Some((
                        rk.miss,
                        rk.confidence,
                        rk.flight_frames,
                        cand_u,
                        rk.slingshots.max(0) as usize,
                    ));
                }
            }
        }
        if let Some((miss, cert, flight, _, slings)) = best_med {
            stage2_winners.push(Stage2Winner {
                miss,
                cert,
                flight,
                speed,
                index,
                slingshots: slings,
                samples_s2,
            });
        }
    }

    if stage2_winners.is_empty() {
        let b = &choices[0];
        let mut p = ShotPlan::new(
            b.angle.rem_euclid(360.0),
            b.speed,
            true,
            context.enemies[b.target_index],
        );
        p.slingshots = b.slingshots;
        p.flight_frames = b.flight_frames;
        return Some(p);
    }

    let mut stage2_fast_flights = HashMap::new();
    if min_slingshots == 0 && !fast_multishot {
        for winner in stage2_winners
            .iter()
            .filter(|winner| winner.speed >= 15.0 && winner.miss <= PLAYER_RADIUS)
        {
            stage2_fast_flights
                .entry(winner.index)
                .and_modify(|flight: &mut f64| *flight = flight.min(winner.flight))
                .or_insert(winner.flight);
        }
        stage2_winners.retain(|winner| {
            if winner.speed >= 15.0 {
                return true;
            }
            let Some(&fast_flight) = stage2_fast_flights.get(&winner.index) else {
                return true;
            };
            let race_hint = context.enemy_incoming.get(winner.index).copied().flatten();
            let loses_race = context.competitive_pressure
                || incoming_race_penalty(race_hint, winner.flight) > 0.0;
            !should_keep_fast_opener(energy, loses_race, winner.flight, fast_flight)
        });
        if stage2_winners.is_empty() {
            let b = &choices[0];
            let mut p = ShotPlan::new(
                b.angle.rem_euclid(360.0),
                b.speed,
                true,
                context.enemies[b.target_index],
            );
            p.slingshots = b.slingshots;
            p.flight_frames = b.flight_frames;
            return Some(p);
        }
    }

    stage2_winners.sort_by(|a, b| {
        let rank = |w: &Stage2Winner| -> (bool, f64) {
            let t_pt = context.enemies[w.index];
            let eng = if engaged_target.is_some_and(|et| t_pt.dist(et) <= PLAYER_RADIUS) {
                8.0
            } else {
                0.0
            };
            let (_, _, unc) =
                hidden_physics_risk(&regions, w.speed, w.cert, w.flight, min_slingshots, energy);
            let spd_pen = if min_slingshots > 0 {
                (40.0 - w.speed) * 0.08
            } else {
                speed_cost_weight(energy, context.enemies.len(), fast_multishot) * w.speed
            };
            let flight_penalty = if min_slingshots == 0 {
                hidden_flight_penalty(w.flight)
            } else {
                0.015 * w.flight
            };
            let is_hit = w.miss <= PLAYER_RADIUS + 1.0 && w.cert >= 0.30;
            let miss_pen = (w.miss - PLAYER_RADIUS).max(0.0) + 0.35 * w.miss.min(PLAYER_RADIUS);
            let race_penalty = incoming_race_penalty(
                context.enemy_incoming.get(w.index).copied().flatten(),
                w.flight,
            );
            (
                !is_hit,
                miss_pen + unc + spd_pen + flight_penalty + race_penalty - eng,
            )
        };
        let ra = rank(a);
        let rb = rank(b);
        ra.0.cmp(&rb.0)
            .then_with(|| ra.1.partial_cmp(&rb.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    let fine_dt: f64 = 0.04;
    #[derive(Clone)]
    struct RefinedCand {
        not_hit: bool,
        cost: f64,
        speed: f64,
        angle: f64,
        index: usize,
        slingshots: usize,
        flight: f64,
        miss: f64,
        cert: f64,
        neighbor_robust: bool,
        worst_neighbor_miss: f64,
    }

    let mut best_overall: Option<RefinedCand> = None;
    let mut hidden_wire_finalists: Vec<(f64, EvaluationInput)> = Vec::new();
    let mut refined_alternates: Vec<(bool, f64, ShotPlan)> = Vec::new();
    const FINE_OFFSETS: [f64; 15] = [
        0.0, -0.012, 0.012, -0.025, 0.025, -0.045, 0.045, -0.075, 0.075, -0.12, 0.12, -0.18, 0.18,
        -0.26, 0.26,
    ];

    let stage3_limit = if fast_multishot {
        2
    } else if min_slingshots == 0 {
        4
    } else {
        6
    };
    for mut w in stage2_winners.into_iter().take(stage3_limit) {
        if min_slingshots == 0
            && !collect_alternates
            && best_overall
                .as_ref()
                .is_some_and(|b| !b.not_hit && b.neighbor_robust && b.miss <= 2.5)
        {
            break;
        }
        if min_slingshots == 0
            && collect_alternates
            && refined_alternates.len() >= 2
            && hidden_wire_finalists.len() >= 2
            && best_overall
                .as_ref()
                .is_some_and(|b| !b.not_hit && b.neighbor_robust && b.miss <= 2.5)
        {
            break;
        }
        let speed = w.speed;
        let index = w.index;
        let blocked_for_speed: Vec<f64> = crashed_angles
            .iter()
            .filter(|&&(spd, _)| (spd - speed).abs() < 0.1)
            .map(|&(_, ang)| ang)
            .collect();
        let target_pt = context.enemies[index];
        let is_engaged = engaged_target.is_some_and(|et| target_pt.dist(et) <= PLAYER_RADIUS);
        let engagement_bonus = if is_engaged { 12.0 } else { 0.0 };
        let cap_steps = if min_slingshots > 0 {
            (1300.0 / fine_dt).round() as usize
        } else {
            (600.0 / fine_dt).round() as usize
        };
        let fine_steps = ((w.flight / fine_dt).round() as usize).max(
            (((w.flight + 18.0) / fine_dt).round() as usize)
                .max(80)
                .min(cap_steps),
        );
        w.samples_s2.sort_by(|a, b| {
            a.1.abs()
                .partial_cmp(&b.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let center_ang = w.samples_s2[0].0;
        let mut fine_samples: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        let mut fine_bracket_samples: Vec<(f64, Option<f64>)> = Vec::new();

        let mut unwrapped_f = Vec::new();
        for &off in &FINE_OFFSETS {
            let u = center_ang + off;
            if blocked_for_speed
                .iter()
                .any(|&bang| angle_delta_deg(u, bang).abs() <= 1.0)
            {
                fine_bracket_samples.push((u, None));
            } else {
                unwrapped_f.push(u);
            }
        }
        if !unwrapped_f.is_empty() {
            let wrapped_f: Vec<f64> = unwrapped_f.iter().map(|u| u.rem_euclid(360.0)).collect();
            let max_ef1 = vec![fine_steps as f64 * fine_dt + 10.0; enemy_coords.len()];
            let res_arr = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets_tuple,
                Arc::clone(&hid_grid),
                &obstacle_data,
                &enemy_coords,
                &max_ef1,
                &wrapped_f,
                speed,
                fine_dt,
                fine_steps,
                min_slingshots,
                true,
            );
            for (&cand_u, rk) in unwrapped_f.iter().zip(res_arr.into_iter()) {
                let eligible = rk.miss.is_finite()
                    && rk.signed_miss.is_finite()
                    && rk.miss < 1e29
                    && rk.target_index == index as i32
                    && rk.slingshots >= min_slingshots as i32;
                fine_bracket_samples
                    .push((cand_u, if eligible { Some(rk.signed_miss) } else { None }));
                if eligible {
                    fine_samples.push((
                        cand_u,
                        rk.signed_miss,
                        rk.confidence,
                        rk.flight_frames,
                        rk.min_planet_clearance,
                    ));
                }
            }
        }

        let mut evaluations = 0usize;
        while evaluations < 4 {
            if fine_samples.is_empty() {
                break;
            }
            fine_samples.sort_by(|a, b| {
                a.1.abs()
                    .partial_cmp(&b.1.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            if fine_samples[0].1.abs() <= 0.5 {
                break;
            }
            let Some(bracket) = select_secant_bracket(&fine_bracket_samples) else {
                break;
            };
            let tried: Vec<f64> = fine_bracket_samples.iter().map(|&(a, _)| a).collect();
            let retry_angles = secant_retry_angles(bracket, &tried);
            let retry_limit = 4 - evaluations;
            if retry_angles.is_empty() {
                break;
            }
            let best_miss_before = fine_samples
                .iter()
                .map(|s| s.1.abs())
                .fold(f64::INFINITY, f64::min);
            let mut made_progress = false;
            for next_ang in retry_angles.into_iter().take(retry_limit) {
                let candidate = next_ang.rem_euclid(360.0);
                if blocked_for_speed
                    .iter()
                    .any(|&bang| angle_delta_deg(candidate, bang).abs() <= 1.0)
                {
                    fine_bracket_samples.push((next_ang, None));
                    continue;
                }
                let (s_m, a_m, cert, flight, actual_index, clearance) =
                    single_target_eval_clearance_eval(
                        origin_x,
                        origin_y,
                        target_pt.x,
                        target_pt.y,
                        speed,
                        candidate,
                        fine_dt,
                        fine_steps,
                        gravity,
                        &obstacle_data,
                        min_slingshots,
                        &enemy_coords,
                    );
                if actual_index >= 0
                    && (actual_index as usize) < context.enemies.len()
                    && actual_index != index as i32
                    && a_m <= PLAYER_RADIUS
                {
                    if let Some(ref mut alts) = alternate_plans {
                        let mut alt = ShotPlan::new(
                            candidate,
                            speed,
                            true,
                            context.enemies[actual_index as usize],
                        );
                        alt.slingshots = w.slingshots;
                        alt.flight_frames = flight;
                        alts.push(alt);
                    }
                }
                evaluations += 1;
                let eligible = s_m.is_finite() && a_m.is_finite();
                fine_bracket_samples.push((next_ang, if eligible { Some(s_m) } else { None }));
                if eligible {
                    fine_samples.push((next_ang, s_m, cert, flight, clearance));
                    if s_m.abs() < best_miss_before {
                        made_progress = true;
                        break;
                    }
                }
            }
            if !made_progress {
                break;
            }
        }

        let (best_ang, best_miss, best_cert, best_flight, best_clearance) =
            if !fine_samples.is_empty() {
                fine_samples.sort_by(|a, b| {
                    a.1.abs()
                        .partial_cmp(&b.1.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let (u, sm, cert, fl, clr) = fine_samples[0];
                (u.rem_euclid(360.0), sm.abs(), cert, fl, clr)
            } else {
                (center_ang.rem_euclid(360.0), w.miss, w.cert, w.flight, 0.0)
            };

        if (speed < 10.0 && best_flight > HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT)
            || (fast_multishot && speed >= 10.0 && best_flight > 55.0)
        {
            continue;
        }

        if min_slingshots == 0 && !fast_multishot && speed < 15.0 {
            if let Some(&fast_flight) = stage2_fast_flights.get(&index) {
                let race_hint = context.enemy_incoming.get(index).copied().flatten();
                let loses_race = context.competitive_pressure
                    || incoming_race_penalty(race_hint, best_flight) > 0.0;
                if should_keep_fast_opener(energy, loses_race, best_flight, fast_flight) {
                    continue;
                }
            }
        }

        let (_, _, unc) = hidden_physics_risk(
            &regions,
            speed,
            best_cert,
            best_flight,
            min_slingshots,
            energy,
        );
        let spd_pen = if min_slingshots > 0 {
            (40.0 - speed) * 0.08
        } else {
            0.0
        };
        let target_bonus = enemy_weights.get(index).copied().unwrap_or(0.0);
        let flight_penalty = if min_slingshots == 0 {
            hidden_flight_penalty(best_flight)
        } else {
            0.015 * best_flight
        };
        let race_penalty = incoming_race_penalty(
            context.enemy_incoming.get(index).copied().flatten(),
            best_flight,
        );
        let raw_cost = (best_miss - PLAYER_RADIUS).max(0.0)
            + 0.35 * best_miss.min(PLAYER_RADIUS)
            + unc
            + spd_pen
            + flight_penalty
            + race_penalty
            + if min_slingshots == 0 {
                speed_cost_weight(energy, context.enemies.len(), fast_multishot) * speed
            } else {
                0.0
            }
            - engagement_bonus
            - target_bonus;
        let cost = clearance_adjusted_cost(
            raw_cost,
            best_miss,
            best_cert,
            best_clearance,
            runtime_cfg.hidden_clearance_rank,
        );
        let not_hit = best_miss > PLAYER_RADIUS || best_cert < 0.30;

        let mut neighbor_robust = false;
        let mut worst_neighbor_miss = f64::INFINITY;
        if hit_robustness_enabled && best_miss.is_finite() && best_miss <= PLAYER_RADIUS {
            let max_ef1 = vec![fine_steps as f64 * fine_dt + 10.0; enemy_coords.len()];
            let nb_angs: Vec<f64> = if fast_multishot {
                [-0.03, 0.03]
                    .into_iter()
                    .map(|offset| (best_ang + offset).rem_euclid(360.0))
                    .collect()
            } else if min_slingshots == 0 {
                [-0.08, -0.05, 0.05, 0.08]
                    .into_iter()
                    .map(|offset| (best_ang + offset).rem_euclid(360.0))
                    .collect()
            } else {
                [-0.05, 0.05]
                    .into_iter()
                    .map(|offset| (best_ang + offset).rem_euclid(360.0))
                    .collect()
            };
            let nb_res = eval_hidden_batch_par(
                origin_x,
                origin_y,
                &planets_tuple,
                Arc::clone(&hid_grid),
                &obstacle_data,
                &enemy_coords,
                &max_ef1,
                &nb_angs,
                speed,
                fine_dt,
                fine_steps,
                min_slingshots,
                true,
            );
            worst_neighbor_miss = nb_res
                .iter()
                .map(|r| {
                    if r.miss >= 1e29 {
                        f64::INFINITY
                    } else {
                        r.miss
                    }
                })
                .fold(f64::NEG_INFINITY, f64::max);
            neighbor_robust = nb_res.iter().all(|r| {
                r.miss.is_finite() && r.miss <= PLAYER_RADIUS && r.target_index == index as i32
            });
        }

        let cand = RefinedCand {
            not_hit,
            cost,
            speed,
            angle: best_ang,
            index,
            slingshots: w.slingshots,
            flight: best_flight,
            miss: best_miss,
            cert: best_cert,
            neighbor_robust,
            worst_neighbor_miss,
        };
        let mut alt_plan = ShotPlan::new(best_ang, speed, true, target_pt);
        alt_plan.slingshots = w.slingshots;
        alt_plan.flight_frames = best_flight;
        refined_alternates.push((not_hit, cost, alt_plan));

        if best_miss <= 12.0 && best_cert >= 0.20 {
            let hor = planning_frames(&ShotTrajectory::new(context.clone(), speed))
                .max(120)
                .max((best_flight + 30.0).ceil() as usize);
            hidden_wire_finalists.push((
                cost,
                EvaluationInput {
                    angle: best_ang,
                    speed,
                    target: (target_pt.x, target_pt.y),
                    min_slingshots,
                    horizon_frames: hor,
                },
            ));
        }

        best_overall = match best_overall {
            None => Some(cand),
            Some(cur) => {
                let cand_better = if hit_robustness_enabled {
                    let cur_key = (
                        cur.not_hit,
                        !cur.neighbor_robust,
                        cur.cost,
                        if cur.neighbor_robust {
                            cur.worst_neighbor_miss
                        } else {
                            0.0
                        },
                    );
                    let new_key = (
                        cand.not_hit,
                        !cand.neighbor_robust,
                        cand.cost,
                        if cand.neighbor_robust {
                            cand.worst_neighbor_miss
                        } else {
                            0.0
                        },
                    );
                    new_key < cur_key
                } else {
                    (cand.not_hit, cand.cost) < (cur.not_hit, cur.cost)
                };
                if cand_better {
                    Some(cand)
                } else {
                    Some(cur)
                }
            }
        };
    }

    if let Some(ref mut alts) = alternate_plans {
        refined_alternates.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        for (_, _, p) in refined_alternates.into_iter().take(6) {
            alts.push(p);
        }
    }

    let Some(best_overall) = best_overall else {
        let b = &choices[0];
        let mut p = ShotPlan::new(
            b.angle.rem_euclid(360.0),
            b.speed,
            true,
            context.enemies[b.target_index],
        );
        p.slingshots = b.slingshots;
        p.flight_frames = b.flight_frames;
        return Some(p);
    };

    let mut chosen_plan = ShotPlan::new(
        best_overall.angle.rem_euclid(360.0),
        best_overall.speed,
        true,
        context.enemies[best_overall.index],
    );
    chosen_plan.slingshots = best_overall.slingshots;
    chosen_plan.flight_frames = best_overall.flight;
    let mut chosen_miss = best_overall.miss;
    let mut chosen_cert = best_overall.cert;
    let mut chosen_flight = best_overall.flight;

    let mapped_planets: f64 = regions
        .iter()
        .map(|r| {
            (0.65 * r.hits as f64
                + 0.25 * r.supporting_paths as f64
                + 0.10 * r.ray_intersections as f64)
                .min(1.0)
        })
        .sum();
    let min_viable_speed = if min_slingshots > 0 || paths_seen >= 4 {
        HIDDEN_CHEAP_VERIFIED_MIN_SPEED
    } else {
        10.0
    };

    let stage3_has_robust_hit =
        !best_overall.not_hit && best_overall.neighbor_robust && best_overall.miss <= 6.0;
    if !hidden_wire_finalists.is_empty()
        && (min_slingshots > 0
            || high_support_planets >= 16
            || (!best_overall.not_hit && paths_seen >= 20))
        && (min_slingshots > 0 || !stage3_has_robust_hit)
    {
        hidden_wire_finalists
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let finalists_wire: Vec<EvaluationInput> = hidden_wire_finalists
            .into_iter()
            .take(if min_slingshots == 0 { 2 } else { 6 })
            .map(|(_, c)| c)
            .collect();

        let (pl_tup, hg) = sync_hidden_grid_eval(gravity);
        let mut batch_eval = |batch: &[EvaluationInput]| -> Vec<EvaluationResult> {
            let mut valid_indices = Vec::new();
            let mut b_ang = Vec::new();
            let mut b_spd = Vec::new();
            let mut b_hor = Vec::new();
            for (idx, c) in batch.iter().enumerate() {
                if c.speed >= 5.0 && !(energy >= min_viable_speed && c.speed < min_viable_speed) {
                    valid_indices.push(idx);
                    b_ang.push(c.angle);
                    b_spd.push(c.speed);
                    b_hor.push(c.horizon_frames);
                }
            }
            let mut out = batch
                .iter()
                .map(|c| EvaluationResult {
                    signed_miss: f64::INFINITY,
                    miss: f64::INFINITY,
                    confidence: 0.0,
                    flight_frames: 0.0,
                    target: c.target,
                    slingshots: min_slingshots,
                })
                .collect::<Vec<_>>();
            if !valid_indices.is_empty() {
                let res = eval_hidden_multi_dt004_par(
                    origin_x,
                    origin_y,
                    &pl_tup,
                    Arc::clone(&hg),
                    &obstacle_data,
                    &enemy_coords,
                    &b_ang,
                    &b_spd,
                    &b_hor,
                    min_slingshots,
                );
                for (orig_idx, r) in valid_indices.into_iter().zip(res) {
                    let miss = if r.miss >= 1e29 {
                        f64::INFINITY
                    } else {
                        r.miss
                    };
                    out[orig_idx] = EvaluationResult {
                        signed_miss: if miss.is_finite() {
                            r.signed_miss
                        } else {
                            f64::INFINITY
                        },
                        miss,
                        confidence: if miss.is_finite() { r.confidence } else { 0.0 },
                        flight_frames: r.flight_frames,
                        target: batch[orig_idx].target,
                        slingshots: min_slingshots,
                    };
                }
            }
            out
        };

        let refined_hidden = refine_wire_speed(
            &RefinementRequest {
                finalists: finalists_wire.clone(),
                energy,
                min_slingshots,
                crashed_angles: crashed_angles.to_vec(),
                max_enemy_distance: Some(max_distance),
            },
            &mut batch_eval,
        );
        if let Some(refined_plan) = refined_hidden.plan {
            if min_slingshots == 0 {
                let mut verification_cands = vec![refined_plan];
                for c in finalists_wire {
                    if c != refined_plan {
                        verification_cands.push(c);
                    }
                }
                if let Some((vc, cr)) =
                    verify_hidden_wire_window(&verification_cands, &mut batch_eval)
                {
                    chosen_plan = ShotPlan {
                        angle: vc.angle,
                        speed: vc.speed,
                        learned_field: true,
                        target: Point::new(vc.target.0, vc.target.1),
                        slingshots: min_slingshots,
                        flight_frames: cr.flight_frames,
                        exact_planets: None,
                        exact_collision_radii: None,
                    };
                    chosen_miss = cr.miss;
                    chosen_cert = cr.confidence;
                    chosen_flight = cr.flight_frames;
                }
            } else {
                let refined_eval = refined_hidden.evaluation;
                let rf = refined_eval.map_or(best_overall.flight, |e| e.flight_frames);
                chosen_plan = ShotPlan {
                    angle: refined_plan.angle,
                    speed: refined_plan.speed,
                    learned_field: true,
                    target: Point::new(refined_plan.target.0, refined_plan.target.1),
                    slingshots: min_slingshots,
                    flight_frames: rf,
                    exact_planets: None,
                    exact_collision_radii: None,
                };
                if let Some(re) = refined_eval {
                    chosen_miss = re.miss;
                    chosen_cert = re.confidence;
                    chosen_flight = re.flight_frames;
                }
            }
        }
    }

    if paths_seen > 0 && energy < min_viable_speed && chosen_plan.speed < min_viable_speed {
        let (hazard, survival, total_risk) = hidden_physics_risk(
            &regions,
            chosen_plan.speed,
            chosen_cert,
            chosen_flight,
            min_slingshots,
            energy,
        );
        let u_eff = (1.0 - chosen_cert).max(0.65 * (1.0 - mapped_planets / 18.0).max(0.0));
        let sigma_lat = (total_risk - 14.0 * hazard).max(0.0)
            + u_eff * (chosen_flight * 0.35) * (15.0 / (chosen_plan.speed + 10.0));
        let eff_spread = PLAYER_RADIUS.hypot(sigma_lat);
        let p_hit = survival
            * (PLAYER_RADIUS / eff_spread)
            * (-((chosen_miss - PLAYER_RADIUS).max(0.0)).powi(2) / (2.0 * eff_spread * eff_spread))
                .exp();
        if min_slingshots == 0 {
            let min_hit_probability = (chosen_plan.speed / (chosen_plan.speed + 18.0))
                .max(if energy < 10.0 { 0.45 } else { 0.0 });
            let max_hazard = if energy < 10.0 { 0.30 } else { 0.38 };
            if p_hit < min_hit_probability || hazard > max_hazard {
                return None;
            }
        } else if chosen_miss > PLAYER_RADIUS + 0.8
            || hazard > 0.35
            || p_hit < chosen_plan.speed / (chosen_plan.speed + 18.0)
        {
            return None;
        }
    }

    if min_slingshots == 0 && paths_seen >= 4 && chosen_plan.speed < 10.0 {
        let simulation_verified = !best_overall.not_hit
            && best_overall.neighbor_robust
            && chosen_miss <= PLAYER_RADIUS
            && chosen_cert >= 0.30;
        if !hidden_speed_allowed(
            chosen_plan.speed,
            chosen_plan.learned_field,
            simulation_verified,
            chosen_flight,
            true,
        ) {
            return None;
        }
    }

    if min_slingshots == 0
        && paths_seen >= 4
        && regions.len() < 18
        && energy < 15.0
        && chosen_plan.speed >= 10.0
        && chosen_plan.speed <= 10.0
        && (chosen_cert < 0.65 || chosen_flight > 55.0 || chosen_miss > PLAYER_RADIUS)
    {
        return None;
    }

    if mature_field
        && min_slingshots == 0
        && chosen_plan.speed <= 12.0
        && (chosen_flight > 125.0 || (energy < 22.0 && chosen_flight > 75.0))
    {
        return None;
    }

    Some(chosen_plan)
}

fn focused_direct_angles(context: &AimContext, planets: &[Planet]) -> Vec<f64> {
    let ox = context.origin.x;
    let oy = context.origin.y;
    let mut bins: HashMap<i64, f64> = HashMap::new();
    let finest_step = context
        .enemies
        .iter()
        .map(|e| {
            let d = (e.x - ox).hypot(e.y - oy).max(PLAYER_RADIUS);
            ((PLAYER_RADIUS.atan2(d).to_degrees()) * 0.45).clamp(0.05, 0.35)
        })
        .fold(f64::INFINITY, f64::min);
    let finest_step = if finest_step.is_finite() {
        finest_step
    } else {
        0.25
    };
    let bin_size = (finest_step * 0.5).min(0.04);

    for enemy in &context.enemies {
        let dx = enemy.x - ox;
        let dy = enemy.y - oy;
        let distance = dx.hypot(dy);
        let base = (-dy.atan2(dx).to_degrees()).rem_euclid(360.0);
        let alpha = PLAYER_RADIUS
            .atan2(distance.max(PLAYER_RADIUS))
            .to_degrees();
        let step = (alpha * 0.45).clamp(0.05, 0.35);
        let core = alpha.max(1.2);
        let count = (core / step).ceil() as isize;
        for i in -count..=count {
            let angle = (base + i as f64 * step).rem_euclid(360.0);
            bins.insert((angle / bin_size).round() as i64, angle);
        }
        let base_deg = (PLAYER_RADIUS * 2.5)
            .atan2(distance.max(1.0))
            .to_degrees()
            .clamp(0.8, 3.2);
        for mult in [-6.0, -4.0, -2.5, -1.5, 1.5, 2.5, 4.0, 6.0] {
            let angle = (base + mult * base_deg).rem_euclid(360.0);
            bins.insert((angle / bin_size).round() as i64, angle);
        }
        for planet in planets {
            let px = planet.x - ox;
            let py = planet.y - oy;
            let pd = px.hypot(py);
            if pd <= 0.0 || pd > distance + planet.radius + 120.0 {
                continue;
            }
            let bearing = (-py.atan2(px).to_degrees()).rem_euclid(360.0);
            if angle_delta_deg(bearing, base).abs() > 45.0 || pd <= planet.radius {
                continue;
            }
            let limb = (planet.radius / pd).min(0.999).asin().to_degrees();
            for angle in [
                bearing - limb - 0.3,
                bearing - limb + 0.3,
                bearing + limb - 0.3,
                bearing + limb + 0.3,
            ] {
                let norm = angle.rem_euclid(360.0);
                bins.insert((norm / bin_size).round() as i64, norm);
            }
        }
    }
    let mut out: Vec<f64> = bins.into_values().collect();
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out
}

fn fallback_direct_angles(context: &AimContext, planets: &[Planet]) -> Vec<f64> {
    let mut angles: Vec<f64> = (0..720).map(|i| i as f64 * 0.5).collect();
    for planet in planets {
        let dx = planet.x - context.origin.x;
        let dy = planet.y - context.origin.y;
        let distance = dx.hypot(dy);
        if distance <= planet.radius + 2.0 {
            continue;
        }
        let bearing = (-dy.atan2(dx).to_degrees()).rem_euclid(360.0);
        for clearance in [3.5, 6.5, 9.5] {
            let limb = ((planet.radius + clearance) / distance)
                .min(0.999)
                .asin()
                .to_degrees();
            angles.push((bearing - limb).rem_euclid(360.0));
            angles.push((bearing + limb).rem_euclid(360.0));
        }
    }
    preserve_seed_angles(&angles)
}

#[allow(clippy::too_many_arguments)]
fn search_informed_speed_phase(
    context: &AimContext,
    planets: &[Planet],
    phase_angles: &[f64],
    phase_speeds: &[f64],
    is_focused: bool,
    energy: f64,
    crashed_angles: &[(f64, f64)],
    collision_radii: Option<&[f64]>,
    fast_multishot: bool,
) -> Option<ShotPlan> {
    let ox = context.origin.x;
    let oy = context.origin.y;
    let ne = context.enemies.len();
    let enemy_weights = &context.enemy_weights;
    let n_ang = phase_angles.len();
    if n_ang == 0 || ne == 0 {
        return None;
    }

    let n_p = planets.len().min(64);
    let col_r: Vec<f64> = match collision_radii {
        Some(cr) if cr.len() == planets.len() => cr[..n_p].to_vec(),
        _ => planets[..n_p].iter().map(|p| p.radius).collect(),
    };
    let px: Vec<f64> = planets[..n_p].iter().map(|p| p.x).collect();
    let py: Vec<f64> = planets[..n_p].iter().map(|p| p.y).collect();
    let pr: Vec<f64> = col_r.clone();
    let pr_sq: Vec<f64> = col_r.iter().map(|r| r * r).collect();
    let pm: Vec<f64> = planets[..n_p].iter().map(|p| p.mass).collect();
    let ex: Vec<f64> = context.enemies.iter().map(|e| e.x).collect();
    let ey: Vec<f64> = context.enemies.iter().map(|e| e.y).collect();

    let stage1_dt = if n_ang <= 96 { 0.25 } else { 0.50 };
    let max_enemy_dist = context
        .enemies
        .iter()
        .map(|e| (e.x - ox).hypot(e.y - oy))
        .fold(0.0f64, f64::max);

    let max_weight = enemy_weights.iter().copied().fold(0.0f64, f64::max);

    struct VerifiedCand {
        cost: f64,
        width: f64,
        clearance: f64,
        any_slow: bool,
        plan: ShotPlan,
        miss: f64,
        preferred: bool,
    }
    let mut best_verified: Option<VerifiedCand> = None;
    let mut verified_finalists: Vec<(f64, ShotPlan)> = Vec::new();
    let mut checked_speeds = 0usize;
    let mut found_valid = false;

    for &speed in phase_speeds {
        checked_speeds += 1;
        let max_f = (max_enemy_dist / speed * if is_focused { 1.65 } else { 2.2 }
            + if is_focused { 25.0 } else { 80.0 })
        .min(1998.0);
        let res_arr = eval_informed_batch_par(
            ox,
            oy,
            planets,
            collision_radii,
            &context.enemies,
            phase_angles,
            speed,
            stage1_dt,
            max_f,
            0,
            true,
        );
        let blocked: Vec<f64> = crashed_angles
            .iter()
            .filter(|&&(bs, _)| (bs - speed).abs() < 0.1)
            .map(|&(_, ba)| ba)
            .collect();

        let mut speed_corridors: Vec<(f64, f64, usize, usize, f64, f64)> = Vec::new();
        for (&angle, result) in phase_angles.iter().zip(res_arr.into_iter()) {
            if blocked
                .iter()
                .any(|&ba| angle_delta_deg(angle, ba).abs() <= 1.4)
            {
                continue;
            }
            if result.target_index >= 0
                && (result.target_index as usize) < ne
                && result.miss < 200.0
                && result.slingshots >= context.min_slingshots as i32
            {
                let tidx = result.target_index as usize;
                let target = context.enemies[tidx];
                let distance = (target.x - ox).hypot(target.y - oy);
                let t_bonus = enemy_weights.get(tidx).copied().unwrap_or(0.0);
                let cost = (result.miss - PLAYER_RADIUS).max(0.0)
                    + speed * 0.5
                    + result.flight_frames * 0.045
                    + if n_p < 20 { distance * 0.02 } else { 0.0 }
                    - t_bonus;
                speed_corridors.push((
                    cost,
                    angle,
                    tidx,
                    result.slingshots.max(0) as usize,
                    result.flight_frames,
                    result.miss,
                ));
            }
        }
        speed_corridors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut finalists: Vec<(f64, f64, usize, usize, f64, f64)> = Vec::new();
        let finalist_cap = if fast_multishot { 4 } else { 10 };
        for cand in speed_corridors.into_iter().filter(|c| c.5 < 42.0) {
            let separated = finalists
                .iter()
                .all(|f| angle_delta_deg(cand.1, f.1).abs() > 1.2);
            let distinct_target = finalists.iter().all(|f| cand.2 != f.2);
            if finalists.len() < finalist_cap && (separated || distinct_target) {
                finalists.push(cand);
            }
        }

        for &(_, base_ang, tidx, _, coarse_f, _) in &finalists {
            let target_dist = (context.enemies[tidx].x - ox).hypot(context.enemies[tidx].y - oy);
            let stage2_step = (PLAYER_RADIUS
                .atan2(target_dist.max(PLAYER_RADIUS))
                .to_degrees()
                * 0.5)
                .clamp(0.01, 0.08);
            let med_unwrapped: Vec<f64> = (-4..=4)
                .map(|k| base_ang + (k as f64) * stage2_step * 1.5)
                .collect();
            let med_wrapped: Vec<f64> = med_unwrapped.iter().map(|a| a.rem_euclid(360.0)).collect();
            let max_f_exact = (coarse_f + 45.0).min(1998.0);
            let med_res = eval_informed_batch_par(
                ox,
                oy,
                planets,
                collision_radii,
                &context.enemies,
                &med_wrapped,
                speed,
                0.25,
                max_f_exact,
                context.min_slingshots,
                false,
            );
            let valid: Vec<(f64, f64, f64, i32, i32)> = med_res
                .iter()
                .zip(med_unwrapped.iter())
                .filter(|(r, _)| {
                    r.miss < 1e20
                        && r.target_index == tidx as i32
                        && r.slingshots >= context.min_slingshots as i32
                })
                .map(|(r, &u)| (r.miss, u, r.flight_frames, r.slingshots, r.target_index))
                .collect();
            if valid.is_empty() {
                continue;
            }
            let min_valid = valid
                .iter()
                .copied()
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap();
            if is_focused && min_valid.0 > 18.0 {
                continue;
            }
            let center_ang = min_valid.1;
            let step_span = stage2_step * 1.1;
            let fine_offsets = [
                -step_span,
                -step_span * 0.25,
                0.0,
                step_span * 0.25,
                step_span,
            ];
            let max_f_fine = (min_valid.2 + 10.0).min(1998.0);
            let fine_wrapped: Vec<f64> = fine_offsets
                .iter()
                .map(|o| (center_ang + o).rem_euclid(360.0))
                .collect();
            let fine_res = eval_informed_batch_par(
                ox,
                oy,
                planets,
                collision_radii,
                &context.enemies,
                &fine_wrapped,
                speed,
                0.04,
                max_f_fine,
                context.min_slingshots,
                false,
            );
            let mut samples: Vec<(f64, f64, f64, i32, f64, i32)> = Vec::new();
            let mut bracket_samples: Vec<(f64, Option<f64>)> = Vec::new();
            for (&off, r) in fine_offsets.iter().zip(fine_res.into_iter()) {
                let u = center_ang + off;
                let ok = r.miss.is_finite()
                    && r.signed_miss.is_finite()
                    && r.miss < 1e20
                    && r.target_index == tidx as i32
                    && r.slingshots >= context.min_slingshots as i32
                    && !blocked
                        .iter()
                        .any(|&bad| angle_delta_deg(u, bad).abs() <= 1.4);
                bracket_samples.push((u, if ok { Some(r.signed_miss) } else { None }));
                if ok {
                    samples.push((
                        u,
                        r.signed_miss,
                        r.miss,
                        r.slingshots,
                        r.flight_frames,
                        r.target_index,
                    ));
                }
            }

            let mut evaluations = 0usize;
            while evaluations < 6 {
                if samples.is_empty() {
                    break;
                }
                samples.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
                if samples[0].2 <= 0.03 {
                    break;
                }
                let Some(bracket) = select_secant_bracket(&bracket_samples) else {
                    break;
                };
                let best_miss_before = samples[0].2;
                let tried: Vec<f64> = bracket_samples.iter().map(|&(a, _)| a).collect();
                let retry_angles = secant_retry_angles(bracket, &tried);
                let rem = 6 - evaluations;
                if retry_angles.is_empty() {
                    break;
                }
                let mut made_progress = false;
                for next_angle in retry_angles.into_iter().take(rem) {
                    if blocked
                        .iter()
                        .any(|&bad| angle_delta_deg(next_angle, bad).abs() <= 1.4)
                    {
                        bracket_samples.push((next_angle, None));
                        continue;
                    }
                    let r = eval_informed_single(
                        ox,
                        oy,
                        &px,
                        &py,
                        &pr,
                        &pr_sq,
                        &pm,
                        &ex,
                        &ey,
                        next_angle.rem_euclid(360.0),
                        speed,
                        0.04,
                        max_f_fine,
                        context.min_slingshots as i32,
                        None,
                        None,
                    );
                    evaluations += 1;
                    let ok = r.miss.is_finite()
                        && r.signed_miss.is_finite()
                        && r.miss < 1e20
                        && r.target_index == tidx as i32
                        && r.slingshots >= context.min_slingshots as i32;
                    bracket_samples.push((next_angle, if ok { Some(r.signed_miss) } else { None }));
                    if ok {
                        samples.push((
                            next_angle,
                            r.signed_miss,
                            r.miss,
                            r.slingshots,
                            r.flight_frames,
                            r.target_index,
                        ));
                        if r.miss < best_miss_before {
                            made_progress = true;
                            break;
                        }
                    }
                }
                if !made_progress {
                    break;
                }
            }
            if samples.is_empty() {
                continue;
            }
            samples.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
            let (win_ang, _, win_miss, win_s, win_f, win_tidx) = samples[0];
            if win_tidx != tidx as i32
                || win_miss > PLAYER_RADIUS
                || win_s < context.min_slingshots as i32
            {
                continue;
            }

            let bracket_angles: Vec<f64> =
                WINDOW_BRACKET_OFFSETS.iter().map(|o| win_ang + o).collect();
            let bracket_wrapped: Vec<f64> =
                bracket_angles.iter().map(|a| a.rem_euclid(360.0)).collect();
            let max_f_fine2 = (win_f + 10.0).min(1998.0);
            let bracket_res = eval_informed_batch_par(
                ox,
                oy,
                planets,
                collision_radii,
                &context.enemies,
                &bracket_wrapped,
                speed,
                0.04,
                max_f_fine2,
                context.min_slingshots,
                false,
            );
            let mut ordered: Vec<(f64, Option<SimEvalResult>)> = bracket_angles
                .into_iter()
                .zip(bracket_res.into_iter().map(Some))
                .collect();
            ordered.push((win_ang, None));
            ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let center_index = ordered
                .iter()
                .position(|(a, r)| *a == win_ang && r.is_none())
                .unwrap();
            let valid_ws = |item: &(f64, Option<SimEvalResult>)| -> bool {
                item.1.is_some_and(|r| {
                    r.target_index == win_tidx
                        && r.miss <= PLAYER_RADIUS
                        && r.slingshots >= context.min_slingshots as i32
                })
            };
            let mut left = center_index;
            while left > 0 && valid_ws(&ordered[left - 1]) {
                left -= 1;
            }
            let mut right = center_index;
            while right + 1 < ordered.len() && valid_ws(&ordered[right + 1]) {
                right += 1;
            }
            let lo_off = ordered[left].0 - win_ang;
            let hi_off = ordered[right].0 - win_ang;
            let width = hi_off - lo_off;
            let clearance = (-lo_off).min(hi_off);
            let wire_mid = wire_angle_4dp(win_ang + 0.5 * (lo_off + hi_off));
            let wire_orig = wire_angle_4dp(win_ang);
            let wire_angles = [wire_mid, wire_orig];
            let wire_res = eval_informed_batch_par(
                ox,
                oy,
                planets,
                collision_radii,
                &context.enemies,
                &wire_angles,
                speed,
                0.04,
                max_f_fine2,
                context.min_slingshots,
                false,
            );
            if width <= 0.0 {
                let jitter = 1.5e-4f64
                    .atan2((win_f * speed).max(PLAYER_RADIUS))
                    .to_degrees();
                let nb_angles = [
                    (win_ang - jitter).rem_euclid(360.0),
                    (win_ang + jitter).rem_euclid(360.0),
                ];
                let nb_res = eval_informed_batch_par(
                    ox,
                    oy,
                    planets,
                    collision_radii,
                    &context.enemies,
                    &nb_angles,
                    speed,
                    0.04,
                    max_f_fine2,
                    context.min_slingshots,
                    false,
                );
                let nb_worst = nb_res
                    .iter()
                    .map(|r| {
                        if r.target_index == tidx as i32 && r.miss < 1e20 {
                            r.miss
                        } else {
                            f64::INFINITY
                        }
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                if nb_worst >= PLAYER_RADIUS {
                    continue;
                }
            }
            let Some(vi) = (0..2)
                .find(|&i| {
                    wire_res[i].miss <= PLAYER_RADIUS - 0.15
                        && wire_res[i].target_index == tidx as i32
                        && wire_res[i].slingshots >= context.min_slingshots as i32
                })
                .or_else(|| {
                    (0..2).find(|&i| {
                        wire_res[i].miss <= PLAYER_RADIUS
                            && wire_res[i].target_index == tidx as i32
                            && wire_res[i].slingshots >= context.min_slingshots as i32
                    })
                })
            else {
                continue;
            };
            let verified_angle = wire_angles[vi];
            let verified = wire_res[vi];
            let mut plan = ShotPlan::new(
                verified_angle.rem_euclid(360.0),
                speed,
                false,
                context.enemies[verified.target_index as usize],
            );
            plan.slingshots = verified.slingshots.max(0) as usize;
            plan.flight_frames = verified.flight_frames;
            let any_slow =
                ((speed == 6.0 || speed == 7.0) && verified.flight_frames > 36.0 && energy >= 10.0)
                    || (speed == 8.0 && verified.flight_frames > 54.0 && energy >= 14.0)
                    || (speed == 10.0 && verified.flight_frames > 72.0 && energy >= 22.0)
                    || (speed <= 12.0 && verified.flight_frames > 60.0 && energy >= 45.0);
            let t_bonus = enemy_weights
                .get(verified.target_index as usize)
                .copied()
                .unwrap_or(0.0);
            let cost = 10.0 / (width + 0.03).max(0.04)
                + (verified.miss - 1.0).max(0.0) * 2.0
                + speed * 0.04
                + verified.flight_frames * 0.25
                - t_bonus;
            found_valid = true;
            verified_finalists.push((cost, plan.clone()));
            if best_verified.as_ref().is_none_or(|b| cost < b.cost) {
                best_verified = Some(VerifiedCand {
                    cost,
                    width,
                    clearance,
                    any_slow,
                    plan,
                    miss: verified.miss,
                    preferred: t_bonus >= max_weight - 1.0,
                });
            }
            if fast_multishot
                && best_verified
                    .as_ref()
                    .is_some_and(|b| b.preferred && b.plan.flight_frames <= 75.0)
            {
                break;
            }
        }
        // Fast follow-up shots can stop only after finding an exact wire hit on a
        // preferred target within the short-flight threshold; lower-priority hits keep
        // the search moving through later speed tiers.
        if fast_multishot
            && best_verified
                .as_ref()
                .is_some_and(|b| b.preferred && b.plan.flight_frames <= 75.0)
        {
            break;
        }
        if let Some(ref bv) = best_verified {
            if bv.preferred
                && bv.width >= 0.32
                && bv.clearance >= 0.16
                && bv.miss <= 1.5
                && !bv.any_slow
                && bv.plan.flight_frames <= 65.0
            {
                break;
            }
            if bv.preferred
                && found_valid
                && checked_speeds >= 4
                && (!fast_multishot || bv.plan.flight_frames <= 75.0)
            {
                break;
            }
        }
    }

    if !verified_finalists.is_empty() {
        verified_finalists
            .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let best_cost = verified_finalists[0].0;
        let mut wire_seeds: Vec<EvaluationInput> = Vec::new();
        for (cost, plan) in &verified_finalists {
            if !wire_seeds.is_empty() && *cost > best_cost + 12.0 {
                break;
            }
            let tkey = (plan.target.x, plan.target.y);
            if wire_seeds
                .iter()
                .any(|s| s.speed == plan.speed && s.angle == plan.angle && s.target == tkey)
            {
                continue;
            }
            wire_seeds.push(EvaluationInput {
                angle: plan.angle,
                speed: plan.speed,
                target: tkey,
                min_slingshots: context.min_slingshots,
                horizon_frames: ((plan.flight_frames + 15.0).ceil() as usize).clamp(24, 1998),
            });
            if wire_seeds.len() == 2 {
                break;
            }
        }

        let mut batch_eval = |batch: &[EvaluationInput]| -> Vec<EvaluationResult> {
            let mut valid_indices = Vec::new();
            let mut b_ang = Vec::new();
            let mut b_spd = Vec::new();
            let mut b_hor = Vec::new();
            for (idx, c) in batch.iter().enumerate() {
                if c.speed >= 5.0 {
                    valid_indices.push(idx);
                    b_ang.push(c.angle);
                    b_spd.push(c.speed);
                    b_hor.push(c.horizon_frames as f64);
                }
            }
            let mut out = batch
                .iter()
                .map(|c| EvaluationResult {
                    signed_miss: f64::INFINITY,
                    miss: f64::INFINITY,
                    confidence: 0.0,
                    flight_frames: 0.0,
                    target: c.target,
                    slingshots: context.min_slingshots,
                })
                .collect::<Vec<_>>();
            if !valid_indices.is_empty() {
                let res = eval_informed_multi_dt004_par(
                    ox,
                    oy,
                    planets,
                    collision_radii,
                    &context.enemies,
                    &b_ang,
                    &b_spd,
                    &b_hor,
                    context.min_slingshots,
                );
                for (orig_idx, r) in valid_indices.into_iter().zip(res) {
                    let target_pt = if r.target_index >= 0 && (r.target_index as usize) < ne {
                        let e = context.enemies[r.target_index as usize];
                        (e.x, e.y)
                    } else {
                        (f64::INFINITY, f64::INFINITY)
                    };
                    out[orig_idx] = EvaluationResult {
                        signed_miss: r.signed_miss,
                        miss: if r.miss < 1e20 { r.miss } else { f64::INFINITY },
                        confidence: r.confidence,
                        flight_frames: r.flight_frames,
                        target: target_pt,
                        slingshots: r.slingshots.max(0) as usize,
                    };
                }
            }
            out
        };

        let refined = refine_wire_speed(
            &RefinementRequest {
                finalists: wire_seeds,
                energy,
                min_slingshots: context.min_slingshots,
                crashed_angles: crashed_angles.to_vec(),
                max_enemy_distance: Some(max_enemy_dist),
            },
            &mut batch_eval,
        );
        if let Some(rp) = refined.plan {
            let target = Point::new(rp.target.0, rp.target.1);
            let source_plan = verified_finalists
                .iter()
                .map(|(_, p)| p)
                .find(|p| p.speed == rp.speed && (p.target.x, p.target.y) == rp.target);
            let flight = refined
                .evaluation
                .map(|e| e.flight_frames)
                .unwrap_or_else(|| source_plan.map_or(0.0, |p| p.flight_frames));
            let slingshots = refined
                .evaluation
                .map(|e| e.slingshots)
                .unwrap_or_else(|| source_plan.map_or(context.min_slingshots, |p| p.slingshots));
            let mut out = ShotPlan::new(rp.angle, rp.speed, false, target);
            out.slingshots = slingshots;
            out.flight_frames = flight;
            return Some(out);
        }
    }

    best_verified.map(|b| b.plan)
}

pub fn choose_informed_shot(
    context: &AimContext,
    planets: &[Planet],
    energy: f64,
    min_slingshots_override: Option<usize>,
    crashed_angles: &[(f64, f64)],
    collision_radii: Option<&[f64]>,
) -> Option<ShotPlan> {
    choose_informed_shot_impl(
        context,
        planets,
        energy,
        min_slingshots_override,
        crashed_angles,
        collision_radii,
        false,
    )
}

fn choose_informed_shot_impl(
    context: &AimContext,
    planets: &[Planet],
    energy: f64,
    min_slingshots_override: Option<usize>,
    crashed_angles: &[(f64, f64)],
    collision_radii: Option<&[f64]>,
    fast_multishot: bool,
) -> Option<ShotPlan> {
    if context.enemies.is_empty() {
        return None;
    }
    let req_slingshots = min_slingshots_override.unwrap_or(context.min_slingshots);
    let owned_ctx;
    let context = if req_slingshots != context.min_slingshots {
        owned_ctx = AimContext {
            origin: context.origin,
            enemies: context.enemies.clone(),
            shot_number: context.shot_number,
            min_slingshots: req_slingshots,
            enemy_weights: context.enemy_weights.clone(),
            enemy_incoming: context.enemy_incoming.clone(),
            competitive_pressure: context.competitive_pressure,
            blocked_enemies: context.blocked_enemies.clone(),
        };
        &owned_ctx
    } else {
        context
    };

    let speeds = if req_slingshots > 0 {
        affordable_speed_tiers(energy, req_slingshots)
    } else {
        available_speeds(energy)
    };
    if speeds.is_empty() {
        return None;
    }

    let mean_radius = if planets.is_empty() {
        30.0
    } else {
        planets.iter().map(|p| p.radius).sum::<f64>() / planets.len() as f64
    };
    let mean_mass = if planets.is_empty() {
        2700.0
    } else {
        planets.iter().map(|p| p.mass).sum::<f64>() / planets.len() as f64
    };

    let (ordered_speeds, low_first): (Vec<f64>, bool) = if req_slingshots > 0 {
        let v_flyby = (mean_mass
            / (1.25 * mean_radius * SLINGSHOT_MIN_BEND * req_slingshots as f64).max(1.0))
        .sqrt();
        let mut ord = speeds.clone();
        ord.sort_by(|&a, &b| {
            let ka = (a.max(5.0) / v_flyby.max(5.0)).ln().abs()
                + if a < 12.0 { 0.45 * (12.0 - a) } else { 0.0 }
                + if a > 25.0 {
                    0.35 * (a - 25.0) / 5.0
                } else {
                    0.0
                };
            let kb = (b.max(5.0) / v_flyby.max(5.0)).ln().abs()
                + if b < 12.0 { 0.45 * (12.0 - b) } else { 0.0 }
                + if b > 25.0 {
                    0.35 * (b - 25.0) / 5.0
                } else {
                    0.0
                };
            ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
        });
        (ord, false)
    } else {
        let speed_order: &[f64] = &[
            15.0, 20.0, 12.0, 25.0, 10.0, 30.0, 8.0, 40.0, 50.0, 7.0, 6.0, 5.0,
        ];
        let mut ord: Vec<f64> = speed_order
            .iter()
            .copied()
            .filter(|&s| s <= energy)
            .collect();
        if ord.is_empty() {
            ord = speeds.clone();
        }
        (ord, true)
    };

    if req_slingshots == 0 {
        let focused_angles = focused_direct_angles(context, planets);
        if let Some(plan) = search_informed_speed_phase(
            context,
            planets,
            &focused_angles,
            &ordered_speeds,
            true,
            energy,
            crashed_angles,
            collision_radii,
            fast_multishot,
        ) {
            return Some(plan);
        }
        let full_angles = candidate_angles(context, planets, 0);
        if let Some(plan) = search_informed_speed_phase(
            context,
            planets,
            &full_angles,
            &ordered_speeds,
            false,
            energy,
            crashed_angles,
            collision_radii,
            fast_multishot,
        ) {
            return Some(plan);
        }
        if !low_first && energy >= 8.0 {
            let slow_speeds: Vec<f64> = [6.0, 7.0].into_iter().filter(|&s| s <= energy).collect();
            return search_informed_speed_phase(
                context,
                planets,
                &focused_angles,
                &slow_speeds,
                true,
                energy,
                crashed_angles,
                collision_radii,
                fast_multishot,
            )
            .or_else(|| {
                search_informed_speed_phase(
                    context,
                    planets,
                    &full_angles,
                    &slow_speeds,
                    false,
                    energy,
                    crashed_angles,
                    collision_radii,
                    fast_multishot,
                )
            });
        }
        return None;
    }

    // Slingshot-constrained informed planning
    let candidates = candidate_angles(context, planets, req_slingshots);
    let ox = context.origin.x;
    let oy = context.origin.y;
    let np = planets.len();
    let n_p = np.min(64);
    let col_r: Vec<f64> = match collision_radii {
        Some(cr) if cr.len() == np => cr[..n_p].to_vec(),
        _ => planets[..n_p].iter().map(|p| p.radius).collect(),
    };
    let px: Vec<f64> = planets[..n_p].iter().map(|p| p.x).collect();
    let py: Vec<f64> = planets[..n_p].iter().map(|p| p.y).collect();
    let pr: Vec<f64> = col_r.clone();
    let pr_sq: Vec<f64> = col_r.iter().map(|r| r * r).collect();
    let pm: Vec<f64> = planets[..n_p].iter().map(|p| p.mass).collect();
    let active_ne = context.enemies.len();
    let mut all_enemies = context.enemies.clone();
    if !context.blocked_enemies.is_empty() {
        all_enemies.extend_from_slice(&context.blocked_enemies);
    }
    let _ne = all_enemies.len();
    let ex: Vec<f64> = all_enemies.iter().map(|e| e.x).collect();
    let ey: Vec<f64> = all_enemies.iter().map(|e| e.y).collect();
    let enemy_weights = &context.enemy_weights;
    let max_weight = enemy_weights.iter().copied().fold(0.0f64, f64::max);

    let angle_tiers: Vec<Vec<f64>> = if candidates.len() > 2400 {
        let stride = if req_slingshots <= 2 { 2 } else { 2 };
        let t1: Vec<f64> = candidates.iter().step_by(stride).copied().collect();
        let t1_set: HashSet<u64> = t1.iter().map(|&a| canon_f64_bits(a)).collect();
        let t2: Vec<f64> = candidates
            .iter()
            .copied()
            .filter(|a| !t1_set.contains(&canon_f64_bits(*a)))
            .collect();
        if t2.is_empty() {
            vec![t1]
        } else {
            vec![t1, t2]
        }
    } else {
        vec![candidates]
    };

    #[derive(Clone, Copy)]
    struct CorridorEntry {
        not_hit: bool,
        cost: f64,
        speed: f64,
        angle: f64,
        tidx: usize,
        slingshots: usize,
        flight_frames: f64,
    }
    let mut corridors: Vec<CorridorEntry> = Vec::new();
    let mut best_exact: Option<(bool, f64, f64, f64, usize, usize, f64, f64)> = None;
    let mut exact_finalists: Vec<(bool, f64, f64, f64, usize, usize, f64, f64)> = Vec::new();
    let ff_weight = 0.22;
    let exact_horizon_cap = 1998.0;

    let mut s2_dense_offs: Vec<f64> = (-20..=20).map(|k| k as f64 * 0.02).collect();
    s2_dense_offs.extend((-18..=-6).map(|k| k as f64 * 0.08));
    s2_dense_offs.extend((6..=18).map(|k| k as f64 * 0.08));
    s2_dense_offs.extend([-3.5, -3.0, -2.5, -2.0, -1.7, 1.7, 2.0, 2.5, 3.0, 3.5]);

    let mut fine_offs: Vec<f64> = (-5..=5).map(|k| k as f64 * 0.001).collect();
    fine_offs.extend([
        -0.015, -0.010, -0.007, 0.007, 0.010, 0.015, -0.03, 0.03, -0.06, 0.06, -0.10, 0.10, -0.15,
        0.15,
    ]);

    let refine_corridor_list =
        |speed_finalists: &[CorridorEntry],
         exact_finalists: &mut Vec<(bool, f64, f64, f64, usize, usize, f64, f64)>,
         best_exact: &mut Option<(bool, f64, f64, f64, usize, usize, f64, f64)>| {
            let mut added_in_call = 0usize;
            for c in speed_finalists {
                let pref_count = exact_finalists
                    .iter()
                    .filter(|f| enemy_weights.get(f.4).copied().unwrap_or(0.0) >= max_weight - 1.0)
                    .count();
                if pref_count >= 2 || added_in_call >= 2 {
                    break;
                }
                let c_is_pref =
                    enemy_weights.get(c.tidx).copied().unwrap_or(0.0) >= max_weight - 1.0;
                if !c_is_pref && !exact_finalists.is_empty() {
                    continue;
                }
                let spd = c.speed;
                let base_ang = c.angle;
                let tidx = c.tidx;
                let coarse_f = c.flight_frames;
                let med_unwrapped = filter_blocked_angles(
                    &s2_dense_offs
                        .iter()
                        .map(|o| base_ang + o)
                        .collect::<Vec<_>>(),
                    spd,
                    crashed_angles,
                );
                if med_unwrapped.is_empty() {
                    continue;
                }
                let med_wrapped: Vec<f64> =
                    med_unwrapped.iter().map(|u| u.rem_euclid(360.0)).collect();
                let max_f_exact = (coarse_f + 45.0).min(exact_horizon_cap);
                let m_res = eval_informed_batch_par(
                    ox,
                    oy,
                    planets,
                    collision_radii,
                    &all_enemies,
                    &med_wrapped,
                    spd,
                    0.25,
                    max_f_exact,
                    req_slingshots,
                    false,
                );
                let mut best_m: Option<(bool, f64, f64, f64, f64, usize, usize)> = None;
                let mut s2_ordered: Vec<(f64, f64, f64, f64, usize)> = Vec::new();
                for (&u, r) in med_unwrapped.iter().zip(m_res.into_iter()) {
                    if r.miss.is_finite()
                        && r.miss < 1e20
                        && r.target_index == tidx as i32
                        && r.slingshots >= req_slingshots as i32
                    {
                        if r.signed_miss.is_finite() {
                            s2_ordered.push((
                                u,
                                r.signed_miss,
                                r.miss,
                                r.flight_frames,
                                r.slingshots.max(0) as usize,
                            ));
                        }
                        let cand_m = (
                            r.miss > PLAYER_RADIUS,
                            r.miss + r.flight_frames * ff_weight,
                            r.miss,
                            u,
                            r.flight_frames,
                            r.slingshots.max(0) as usize,
                            r.target_index as usize,
                        );
                        if best_m
                            .as_ref()
                            .is_none_or(|bm| (cand_m.0, cand_m.1) < (bm.0, bm.1))
                        {
                            best_m = Some(cand_m);
                        }
                    }
                }
                let Some(bm) = best_m else {
                    continue;
                };
                let mut center_ang = bm.3;
                let mut center_flight = bm.4;
                if req_slingshots >= 2 && bm.2 > PLAYER_RADIUS && s2_ordered.len() >= 2 {
                    s2_ordered
                        .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    let mut best_cross: Option<(f64, f64, f64)> = None;
                    for win in s2_ordered.windows(2) {
                        let (left_s, right_s) = (win[0], win[1]);
                        if left_s.1 * right_s.1 < 0.0 && (right_s.0 - left_s.0) <= 0.25 {
                            let span_miss = left_s.1.abs() + right_s.1.abs();
                            let t_interp = left_s.1.abs() / span_miss.max(1e-9);
                            let cross_ang = left_s.0 + t_interp * (right_s.0 - left_s.0);
                            let cross_f = left_s.3.max(right_s.3);
                            if best_cross.is_none_or(|bc| span_miss < bc.0) {
                                best_cross = Some((span_miss, cross_ang, cross_f));
                            }
                        }
                    }
                    if let Some((_, ca, cf)) = best_cross {
                        center_ang = ca;
                        center_flight = cf;
                    }
                }
                let max_f_fine = (center_flight + 30.0).min(exact_horizon_cap);
                let focus_tidx = bm.6;
                let fine_angles_all: Vec<f64> = fine_offs.iter().map(|o| center_ang + o).collect();
                let fine_unwrapped = filter_blocked_angles(&fine_angles_all, spd, crashed_angles);
                if fine_unwrapped.is_empty() {
                    continue;
                }
                let fine_wrapped: Vec<f64> =
                    fine_unwrapped.iter().map(|a| a.rem_euclid(360.0)).collect();
                let f_res = eval_informed_batch_par(
                    ox,
                    oy,
                    planets,
                    collision_radii,
                    &all_enemies,
                    &fine_wrapped,
                    spd,
                    0.04,
                    max_f_fine,
                    req_slingshots,
                    false,
                );
                let mut samples: Vec<(f64, f64, f64, usize, f64, usize)> = Vec::new();
                let mut bracket_samples: Vec<(f64, Option<f64>)> = Vec::new();
                let mut f_idx = 0usize;
                for o in &fine_offs {
                    let abs_ang = center_ang + o;
                    if filter_blocked_angles(&[abs_ang], spd, crashed_angles).is_empty() {
                        bracket_samples.push((abs_ang, None));
                        continue;
                    }
                    let rk = f_res[f_idx];
                    f_idx += 1;
                    let eligible = rk.miss.is_finite()
                        && rk.signed_miss.is_finite()
                        && rk.miss < 1e20
                        && rk.target_index == tidx as i32
                        && rk.slingshots >= req_slingshots as i32;
                    bracket_samples
                        .push((abs_ang, if eligible { Some(rk.signed_miss) } else { None }));
                    if eligible {
                        samples.push((
                            abs_ang,
                            rk.signed_miss,
                            rk.miss,
                            rk.slingshots.max(0) as usize,
                            rk.flight_frames,
                            rk.target_index as usize,
                        ));
                    }
                }
                let mut evaluations = 0usize;
                while evaluations < 5 {
                    if samples.is_empty() {
                        break;
                    }
                    samples
                        .sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
                    if samples[0].2 <= 0.04 {
                        break;
                    }
                    let Some(bracket) = select_secant_bracket(&bracket_samples) else {
                        break;
                    };
                    let tried: Vec<f64> = bracket_samples.iter().map(|&(a, _)| a).collect();
                    let proposals = secant_retry_angles(bracket, &tried);
                    let retry_angles = filter_blocked_angles(&proposals, spd, crashed_angles);
                    for &p in &proposals {
                        if filter_blocked_angles(&[p], spd, crashed_angles).is_empty() {
                            bracket_samples.push((p, None));
                        }
                    }
                    if retry_angles.is_empty() {
                        break;
                    }
                    let best_miss_before = samples[0].2;
                    let mut made_progress = false;
                    let rem = 5 - evaluations;
                    for nxt in retry_angles.into_iter().take(rem) {
                        let r1 = eval_informed_single(
                            ox,
                            oy,
                            &px,
                            &py,
                            &pr,
                            &pr_sq,
                            &pm,
                            &ex,
                            &ey,
                            nxt.rem_euclid(360.0),
                            spd,
                            0.04,
                            max_f_fine,
                            req_slingshots as i32,
                            None,
                            None,
                        );
                        evaluations += 1;
                        let eligible = r1.miss.is_finite()
                            && r1.signed_miss.is_finite()
                            && r1.miss < 1e20
                            && r1.target_index == focus_tidx as i32
                            && r1.slingshots >= req_slingshots as i32;
                        bracket_samples
                            .push((nxt, if eligible { Some(r1.signed_miss) } else { None }));
                        if eligible {
                            samples.push((
                                nxt,
                                r1.signed_miss,
                                r1.miss,
                                r1.slingshots.max(0) as usize,
                                r1.flight_frames,
                                r1.target_index as usize,
                            ));
                            if r1.miss < best_miss_before {
                                made_progress = true;
                                break;
                            }
                        }
                    }
                    if !made_progress {
                        break;
                    }
                }
                if !samples.is_empty() {
                    samples
                        .sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
                    let (win_ang, _, win_miss, win_s, win_f, win_tidx) = samples[0];
                    let speed_cost = spd * 0.02;
                    let extra_s_pen = win_s.saturating_sub(req_slingshots) as f64 * 16.0;
                    let t_bonus = enemy_weights.get(win_tidx).copied().unwrap_or(0.0);
                    let cost = (win_miss - PLAYER_RADIUS).max(0.0)
                        + speed_cost
                        + win_f * ff_weight
                        + extra_s_pen
                        - t_bonus;
                    let cand_e = (
                        win_miss > PLAYER_RADIUS,
                        cost,
                        spd,
                        win_ang.rem_euclid(360.0),
                        win_tidx,
                        win_s,
                        win_f,
                        win_miss,
                    );
                    if win_miss <= PLAYER_RADIUS {
                        exact_finalists.push(cand_e);
                        added_in_call += 1;
                    }
                    if best_exact
                        .as_ref()
                        .is_none_or(|be| (cand_e.0, cand_e.1) < (be.0, be.1))
                    {
                        *best_exact = Some(cand_e);
                    }
                    if win_miss <= 0.8 && win_f <= 300.0 && t_bonus >= max_weight - 1.0 {
                        break;
                    }
                }
            }
        };

    let cache_enabled = !planets.is_empty();
    let mut cache_hit_sufficient = false;
    if cache_enabled {
        let mut cached_finalists: Vec<CorridorEntry> = Vec::new();
        {
            let guard = slingshot_corridor_cache().lock().unwrap();
            for (tidx, &enemy_pt) in context.enemies.iter().enumerate() {
                let t_bonus = enemy_weights.get(tidx).copied().unwrap_or(0.0);
                let key = (context.origin, planets.to_vec(), req_slingshots, enemy_pt);
                if let Some((_, entries)) = guard.iter().find(|(k, _)| *k == key) {
                    for &(base_cost, speed, angle, sling_count, flight) in entries {
                        let blocked_sp = crashed_angles.iter().any(|&(cs, bang)| {
                            (cs - speed).abs() < 0.1 && angle_delta_deg(angle, bang).abs() <= 1.4
                        });
                        if !ordered_speeds.contains(&speed) || blocked_sp {
                            continue;
                        }
                        cached_finalists.push(CorridorEntry {
                            not_hit: false,
                            cost: base_cost - t_bonus,
                            speed,
                            angle,
                            tidx,
                            slingshots: sling_count,
                            flight_frames: flight,
                        });
                    }
                }
            }
        }
        if !cached_finalists.is_empty() {
            cached_finalists.sort_by(|a, b| {
                a.cost
                    .partial_cmp(&b.cost)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut diverse: Vec<CorridorEntry> = Vec::new();
            for c in &cached_finalists {
                if diverse.iter().all(|f| c.tidx != f.tidx) {
                    diverse.push(*c);
                }
                if diverse.len() >= 6 {
                    break;
                }
            }
            for c in &cached_finalists {
                if diverse.len() >= 6 {
                    break;
                }
                if diverse.iter().all(|f| {
                    c.tidx != f.tidx
                        || c.speed != f.speed
                        || angle_delta_deg(c.angle, f.angle).abs() >= 2.0
                }) {
                    diverse.push(*c);
                }
            }
            refine_corridor_list(&diverse, &mut exact_finalists, &mut best_exact);
            if !exact_finalists.is_empty() {
                let best_f = exact_finalists
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.0.cmp(&b.0).then_with(|| {
                            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                        })
                    })
                    .unwrap();
                let target_pt = context.enemies[best_f.4];
                let l_planet = (BATTLEFIELD_W * BATTLEFIELD_H / planets.len().max(1) as f64).sqrt();
                let orbital_detour = req_slingshots as f64
                    * (l_planet + std::f64::consts::PI * (mean_radius + SLINGSHOT_FLYBY_MARGIN));
                let expected_ff = ((target_pt.x - ox).hypot(target_pt.y - oy) + orbital_detour)
                    / best_f.2.max(5.0);
                let best_is_pref =
                    enemy_weights.get(best_f.4).copied().unwrap_or(0.0) >= max_weight - 1.0;
                if best_is_pref
                    && best_f.7 <= 0.65 * PLAYER_RADIUS
                    && best_f.6 <= (1.20 * expected_ff).min(95.0 + 25.0 * req_slingshots as f64)
                {
                    cache_hit_sufficient = true;
                }
            }
        }
    }

    let mut speeds_since_hit = 0usize;
    let mut fallback_speeds_since_hit = 0usize;
    for (tier_idx, tier_angles) in angle_tiers.iter().enumerate() {
        if cache_hit_sufficient || (tier_idx > 0 && !exact_finalists.is_empty()) {
            break;
        }
        let tier_speeds: &[f64] = if tier_idx == 0 {
            &ordered_speeds
        } else {
            &ordered_speeds[..ordered_speeds.len().min(6)]
        };
        for &speed in tier_speeds {
            let max_f = planning_frames(&ShotTrajectory::new(context.clone(), speed)) as f64;
            let stage1_dt = if req_slingshots >= 4 { 0.50 } else { 1.0 };
            let res_arr = eval_informed_batch_par(
                ox,
                oy,
                planets,
                collision_radii,
                &all_enemies,
                tier_angles,
                speed,
                stage1_dt,
                max_f,
                req_slingshots,
                true,
            );
            let blocked_for_speed: Vec<f64> = crashed_angles
                .iter()
                .filter(|&&(spd, _)| (spd - speed).abs() < 0.1)
                .map(|&(_, ang)| ang)
                .collect();
            let mut speed_corridors: Vec<CorridorEntry> = Vec::new();
            for (&ang, r) in tier_angles.iter().zip(res_arr.into_iter()) {
                if blocked_for_speed
                    .iter()
                    .any(|&bang| angle_delta_deg(ang, bang).abs() <= 1.4)
                {
                    continue;
                }
                if r.miss < 280.0
                    && r.target_index >= 0
                    && (r.target_index as usize) < active_ne
                    && r.slingshots >= req_slingshots as i32
                {
                    let tidx = r.target_index as usize;
                    let t_pt = context.enemies[tidx];
                    let dist_to_t = (t_pt.x - ox).hypot(t_pt.y - oy);
                    let dist_pen = if np < 20 { dist_to_t * 0.02 } else { 0.0 };
                    let extra_s_pen =
                        (r.slingshots as usize).saturating_sub(req_slingshots) as f64 * 16.0;
                    let speed_cost = speed * 0.02;
                    let t_bonus = enemy_weights.get(tidx).copied().unwrap_or(0.0);
                    let cost = (r.miss - PLAYER_RADIUS).max(0.0)
                        + speed_cost
                        + r.flight_frames * ff_weight
                        + dist_pen
                        + extra_s_pen
                        - t_bonus;
                    let entry = CorridorEntry {
                        not_hit: r.miss > PLAYER_RADIUS,
                        cost,
                        speed,
                        angle: ang,
                        tidx,
                        slingshots: r.slingshots.max(0) as usize,
                        flight_frames: r.flight_frames,
                    };
                    corridors.push(entry);
                    if r.miss <= 65.0 {
                        speed_corridors.push(entry);
                    }
                }
            }
            if !speed_corridors.is_empty() {
                speed_corridors.sort_by(|a, b| {
                    a.not_hit.cmp(&b.not_hit).then_with(|| {
                        a.cost
                            .partial_cmp(&b.cost)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                });
                let mut speed_finalists: Vec<CorridorEntry> = Vec::new();
                for &c in &speed_corridors {
                    if speed_finalists.iter().all(|f| c.tidx != f.tidx) {
                        speed_finalists.push(c);
                    }
                    if speed_finalists.len() >= 4 {
                        break;
                    }
                }
                if cache_enabled {
                    let mut guard = slingshot_corridor_cache().lock().unwrap();
                    for (tidx, &enemy_pt) in context.enemies.iter().enumerate() {
                        let top_enemy: Vec<(f64, f64, f64, usize, f64)> = speed_corridors
                            .iter()
                            .filter(|c| c.tidx == tidx)
                            .take(3)
                            .map(|c| {
                                let t_bonus_store = enemy_weights.get(tidx).copied().unwrap_or(0.0);
                                (
                                    c.cost + t_bonus_store,
                                    c.speed,
                                    c.angle,
                                    c.slingshots,
                                    c.flight_frames,
                                )
                            })
                            .collect();
                        if !top_enemy.is_empty() {
                            let cache_key =
                                (context.origin, planets.to_vec(), req_slingshots, enemy_pt);
                            if let Some(pos) = guard.iter().position(|(k, _)| *k == cache_key) {
                                guard.remove(pos);
                            }
                            guard.push_back((cache_key, top_enemy));
                            while guard.len() > 256 {
                                guard.pop_front();
                            }
                        }
                    }
                }
                for &c in &speed_corridors {
                    if speed_finalists.len() >= 4 {
                        break;
                    }
                    if speed_finalists
                        .iter()
                        .all(|f| angle_delta_deg(c.angle, f.angle).abs() >= 2.0)
                    {
                        speed_finalists.push(c);
                    }
                }
                refine_corridor_list(&speed_finalists, &mut exact_finalists, &mut best_exact);
            }
            if !exact_finalists.is_empty() {
                let best_f = exact_finalists
                    .iter()
                    .copied()
                    .min_by(|a, b| {
                        a.0.cmp(&b.0).then_with(|| {
                            a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
                        })
                    })
                    .unwrap();
                let best_is_pref =
                    enemy_weights.get(best_f.4).copied().unwrap_or(0.0) >= max_weight - 1.0;
                if best_is_pref {
                    let target_pt = context.enemies[best_f.4];
                    let l_planet =
                        (BATTLEFIELD_W * BATTLEFIELD_H / planets.len().max(1) as f64).sqrt();
                    let orbital_detour = req_slingshots as f64
                        * (l_planet
                            + std::f64::consts::PI * (mean_radius + SLINGSHOT_FLYBY_MARGIN));
                    let expected_ff = ((target_pt.x - ox).hypot(target_pt.y - oy) + orbital_detour)
                        / best_f.2.max(5.0);
                    if best_f.7 <= 0.65 * PLAYER_RADIUS
                        && best_f.6 <= (1.20 * expected_ff).min(95.0 + 25.0 * req_slingshots as f64)
                    {
                        break;
                    }
                    speeds_since_hit += 1;
                    let max_pref_speeds = if req_slingshots >= 2 { 2 } else { 3 };
                    if (speeds_since_hit >= 1
                        && best_f.7 <= 0.8 * PLAYER_RADIUS
                        && best_f.6 <= 115.0 + 30.0 * req_slingshots as f64)
                        || speeds_since_hit >= max_pref_speeds
                    {
                        break;
                    }
                } else {
                    fallback_speeds_since_hit += 1;
                    let max_fallback_speeds = if req_slingshots >= 2 { 2 } else { 4 };
                    if fallback_speeds_since_hit >= max_fallback_speeds {
                        break;
                    }
                }
            }
        }
    }

    if exact_finalists.is_empty() && !corridors.is_empty() {
        corridors.sort_by(|a, b| {
            a.not_hit.cmp(&b.not_hit).then_with(|| {
                a.cost
                    .partial_cmp(&b.cost)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        let mut finalists: Vec<CorridorEntry> = Vec::new();
        for &c in &corridors {
            if finalists.iter().all(|f| c.tidx != f.tidx) {
                finalists.push(c);
            }
            if finalists.len() >= 6 {
                break;
            }
        }
        for &c in &corridors {
            if finalists.len() >= 6 {
                break;
            }
            if finalists
                .iter()
                .all(|f| c.speed != f.speed || angle_delta_deg(c.angle, f.angle).abs() >= 2.0)
            {
                finalists.push(c);
            }
        }
        refine_corridor_list(&finalists, &mut exact_finalists, &mut best_exact);
    }

    if corridors.is_empty() && exact_finalists.is_empty() {
        return None;
    }

    if !exact_finalists.is_empty() {
        exact_finalists.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let best_rank = exact_finalists[0].0;
        let best_cost = exact_finalists[0].1;
        let mut wire_seeds: Vec<EvaluationInput> = Vec::new();
        for f in &exact_finalists {
            if !wire_seeds.is_empty() && (f.0 != best_rank || f.1 > best_cost + 12.0) {
                break;
            }
            let tpt = context.enemies[f.4];
            let tkey = (tpt.x, tpt.y);
            if wire_seeds
                .iter()
                .any(|s| s.target == tkey && s.speed == f.2 && s.angle == f.3)
            {
                continue;
            }
            let horizon = constrained_horizon_frames(
                max_enemy_dist_from(ox, oy, &context.enemies),
                f.2,
                req_slingshots,
            );
            wire_seeds.push(EvaluationInput {
                angle: f.3,
                speed: f.2,
                target: tkey,
                min_slingshots: req_slingshots,
                horizon_frames: horizon,
            });
            if wire_seeds.len() == 2 {
                break;
            }
        }

        let mut batch_eval = |batch: &[EvaluationInput]| -> Vec<EvaluationResult> {
            let mut valid_indices = Vec::new();
            let mut b_ang = Vec::new();
            let mut b_spd = Vec::new();
            let mut b_hor = Vec::new();
            for (idx, c) in batch.iter().enumerate() {
                if c.speed >= 5.0 {
                    valid_indices.push(idx);
                    b_ang.push(c.angle);
                    b_spd.push(c.speed);
                    b_hor.push(c.horizon_frames as f64);
                }
            }
            let mut out = batch
                .iter()
                .map(|c| EvaluationResult {
                    signed_miss: f64::INFINITY,
                    miss: f64::INFINITY,
                    confidence: 0.0,
                    flight_frames: 0.0,
                    target: c.target,
                    slingshots: req_slingshots,
                })
                .collect::<Vec<_>>();
            if !valid_indices.is_empty() {
                let res = eval_informed_multi_dt004_par(
                    ox,
                    oy,
                    planets,
                    collision_radii,
                    &all_enemies,
                    &b_ang,
                    &b_spd,
                    &b_hor,
                    req_slingshots,
                );
                for (orig_idx, r) in valid_indices.into_iter().zip(res) {
                    let target_pt = if r.target_index >= 0 && (r.target_index as usize) < active_ne
                    {
                        let e = context.enemies[r.target_index as usize];
                        (e.x, e.y)
                    } else {
                        (f64::INFINITY, f64::INFINITY)
                    };
                    out[orig_idx] = EvaluationResult {
                        signed_miss: r.signed_miss,
                        miss: if r.miss < 1e20 { r.miss } else { f64::INFINITY },
                        confidence: r.confidence,
                        flight_frames: r.flight_frames,
                        target: target_pt,
                        slingshots: r.slingshots.max(0) as usize,
                    };
                }
            }
            out
        };

        let refined = refine_wire_speed(
            &RefinementRequest {
                finalists: wire_seeds,
                energy,
                min_slingshots: req_slingshots,
                crashed_angles: crashed_angles.to_vec(),
                max_enemy_distance: Some(max_enemy_dist_from(ox, oy, &context.enemies)),
            },
            &mut batch_eval,
        );
        let Some(rp) = refined.plan else {
            return None;
        };
        let target = Point::new(rp.target.0, rp.target.1);
        let flight = refined.evaluation.map_or(0.0, |e| e.flight_frames);
        let slingshots = refined.evaluation.map_or(req_slingshots, |e| e.slingshots);
        let mut out = ShotPlan::new(rp.angle, rp.speed, false, target);
        out.slingshots = slingshots;
        out.flight_frames = flight;
        return Some(out);
    }

    if let Some((is_miss, _, spd, ang, tidx, s_cnt, f_f, best_miss)) = best_exact {
        if filter_blocked_angles(&[ang], spd, crashed_angles).is_empty() {
            return None;
        }
        if !(is_miss && best_miss > PLAYER_RADIUS) {
            let mut out = ShotPlan::new(ang.rem_euclid(360.0), spd, false, context.enemies[tidx]);
            out.slingshots = s_cnt;
            out.flight_frames = f_f;
            return Some(out);
        }
    }
    if !corridors.is_empty() && best_exact.is_some_and(|be| be.7 <= PLAYER_RADIUS) {
        let top_c = corridors[0];
        if !filter_blocked_angles(&[top_c.angle], top_c.speed, crashed_angles).is_empty() {
            let mut out = ShotPlan::new(
                top_c.angle.rem_euclid(360.0),
                top_c.speed,
                false,
                context.enemies[top_c.tidx],
            );
            out.slingshots = top_c.slingshots;
            out.flight_frames = top_c.flight_frames;
            return Some(out);
        }
    }
    let _ = Instant::now();
    None
}

fn max_enemy_dist_from(ox: f64, oy: f64, enemies: &[Point]) -> f64 {
    enemies
        .iter()
        .map(|e| (e.x - ox).hypot(e.y - oy))
        .fold(0.0f64, f64::max)
}

fn multishot_context(
    context: &AimContext,
    enemies: &[Point],
    weights: &[f64],
    blocked: &[Point],
    shot_number: usize,
) -> AimContext {
    AimContext {
        origin: context.origin,
        enemies: enemies.to_vec(),
        shot_number,
        min_slingshots: context.min_slingshots,
        enemy_weights: weights.to_vec(),
        enemy_incoming: enemies
            .iter()
            .map(|enemy| {
                context
                    .enemies
                    .iter()
                    .position(|original| original == enemy)
                    .and_then(|index| context.enemy_incoming.get(index).copied())
                    .flatten()
            })
            .collect(),
        competitive_pressure: context.competitive_pressure,
        blocked_enemies: blocked.to_vec(),
    }
}

fn remove_multishot_target(
    target: Point,
    enemies: &mut Vec<Point>,
    weights: &mut Vec<f64>,
) -> Option<Point> {
    let closest = enemies
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            (a.x - target.x)
                .hypot(a.y - target.y)
                .total_cmp(&(b.x - target.x).hypot(b.y - target.y))
        })
        .map(|(index, point)| (index, *point));
    let (index, point) = closest?;
    if (point.x - target.x).hypot(point.y - target.y) > PLAYER_RADIUS {
        return None;
    }
    enemies.remove(index);
    if index < weights.len() {
        weights.remove(index);
    }
    Some(point)
}

pub fn choose_informed_multishot(
    context: &AimContext,
    planets: &[Planet],
    energy: f64,
    max_shots: usize,
    min_slingshots_override: Option<usize>,
    crashed_angles: &[(f64, f64)],
    collision_radii: Option<&[f64]>,
) -> Vec<ShotPlan> {
    let req_slingshots = min_slingshots_override.unwrap_or(context.min_slingshots);
    if max_shots <= 1 || req_slingshots > 0 || context.enemies.len() <= 1 {
        return choose_informed_shot(
            context,
            planets,
            energy,
            min_slingshots_override,
            crashed_angles,
            collision_radii,
        )
        .into_iter()
        .collect();
    }

    let cap = max_shots.clamp(1, 8).min(context.enemies.len());
    let mut rem_enemies = context.enemies.clone();
    let mut rem_weights = if context.enemy_weights.len() == context.enemies.len() {
        context.enemy_weights.clone()
    } else {
        vec![0.0; context.enemies.len()]
    };
    let mut blocked = context.blocked_enemies.clone();
    let mut remaining_energy = energy;
    let mut plans = Vec::with_capacity(cap);
    let mut shot_number = context.shot_number;

    while plans.len() < cap && rem_enemies.len() > 0 && remaining_energy >= 8.0 {
        let fast = !plans.is_empty();
        let plan_context =
            multishot_context(context, &rem_enemies, &rem_weights, &blocked, shot_number);
        let mut candidate = if rem_enemies.len() >= 2 && remaining_energy >= 24.0 {
            choose_informed_shot_impl(
                &plan_context,
                planets,
                remaining_energy.min(25.0),
                min_slingshots_override,
                crashed_angles,
                collision_radii,
                fast,
            )
            .or_else(|| {
                choose_informed_shot_impl(
                    &plan_context,
                    planets,
                    remaining_energy,
                    min_slingshots_override,
                    crashed_angles,
                    collision_radii,
                    fast,
                )
            })
        } else {
            choose_informed_shot_impl(
                &plan_context,
                planets,
                remaining_energy,
                min_slingshots_override,
                crashed_angles,
                collision_radii,
                fast,
            )
        };
        let Some(plan) = candidate.take() else {
            break;
        };
        if plan.speed > remaining_energy {
            break;
        }
        let (hit_index, hit_miss, _) = simulate_live_shot(
            context.origin.x,
            context.origin.y,
            wire_angle_4dp(plan.angle),
            plan.speed,
            planets,
            &rem_enemies,
            collision_radii,
            None,
        );
        let verified_target = (hit_index >= 0 && hit_miss <= PLAYER_RADIUS + 0.1)
            .then(|| rem_enemies[hit_index as usize]);
        if verified_target.is_none() && !plans.is_empty() {
            break;
        }

        let target_to_remove = verified_target.unwrap_or(plan.target);
        let removed = remove_multishot_target(target_to_remove, &mut rem_enemies, &mut rem_weights);
        if removed.is_none() && !plans.is_empty() {
            break;
        }
        blocked.push(plan.target);
        remaining_energy -= plan.speed;
        shot_number += 1;
        plans.push(plan);
    }
    plans
}

#[allow(clippy::too_many_arguments)]
pub fn choose_hidden_multishot(
    context: &AimContext,
    gravity: &mut GravityField,
    energy: f64,
    max_shots: usize,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    alternate_plans: Option<&mut Vec<ShotPlan>>,
) -> Vec<ShotPlan> {
    choose_hidden_multishot_eval(
        context,
        gravity,
        energy,
        max_shots,
        obstacles,
        engaged_target,
        exhausted_targets,
        crashed_angles,
        recent_trajectories,
        alternate_plans,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn choose_hidden_multishot_snapshot(
    context: &AimContext,
    snapshot: &GravitySnapshot,
    cache: &mut WorkerGravityCache,
    energy: f64,
    max_shots: usize,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    alternate_plans: Option<&mut Vec<ShotPlan>>,
) -> Vec<ShotPlan> {
    let mut eval = SnapshotGravityEval::new(snapshot, cache);
    choose_hidden_multishot_eval(
        context,
        &mut eval,
        energy,
        max_shots,
        obstacles,
        engaged_target,
        exhausted_targets,
        crashed_angles,
        recent_trajectories,
        alternate_plans,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_hidden_multishot_eval<G: GravityEvalContext>(
    context: &AimContext,
    gravity: &mut G,
    energy: f64,
    max_shots: usize,
    obstacles: &[(f64, f64, f64)],
    engaged_target: Option<Point>,
    exhausted_targets: &HashSet<(Point, u64)>,
    crashed_angles: &[(f64, f64)],
    recent_trajectories: &[(f64, f64, f64, f64)],
    mut alternate_plans: Option<&mut Vec<ShotPlan>>,
) -> Vec<ShotPlan> {
    if max_shots <= 1 || context.min_slingshots > 0 || context.enemies.len() <= 1 {
        return choose_hidden_shot_impl(
            context,
            gravity,
            energy,
            obstacles,
            engaged_target,
            exhausted_targets,
            crashed_angles,
            recent_trajectories,
            alternate_plans,
            false,
            None,
        )
        .into_iter()
        .collect();
    }

    if gravity.paths_seen() < 4 && energy >= 20.0 && max_shots >= 2 && context.enemies.len() >= 2 {
        let Some(plan1) = choose_hidden_shot_impl(
            context,
            gravity,
            energy,
            obstacles,
            engaged_target,
            exhausted_targets,
            crashed_angles,
            recent_trajectories,
            alternate_plans.as_deref_mut(),
            false,
            None,
        ) else {
            return Vec::new();
        };
        let mut plans = vec![plan1.clone()];
        if energy - plan1.speed < 10.0 {
            return plans;
        }
        let mut rem_enemies = context.enemies.clone();
        let mut rem_weights = if context.enemy_weights.len() == context.enemies.len() {
            context.enemy_weights.clone()
        } else {
            vec![0.0; context.enemies.len()]
        };
        let mut blocked = context.blocked_enemies.clone();
        if let Some(target) =
            remove_multishot_target(plan1.target, &mut rem_enemies, &mut rem_weights)
        {
            blocked.push(target);
        }
        for target in rem_enemies {
            let bearing = (context.origin.y - target.y)
                .atan2(target.x - context.origin.x)
                .to_degrees()
                .rem_euclid(360.0);
            if angle_delta_deg(bearing, plan1.angle).abs() < 35.0 {
                continue;
            }
            let probe_context = multishot_context(
                context,
                &[target],
                &[0.0],
                &blocked,
                context.shot_number + 1,
            );
            let plan2 = exploration_shot_eval(
                &probe_context,
                &[10.0],
                obstacles,
                exhausted_targets,
                Some(gravity),
                crashed_angles,
                recent_trajectories,
                false,
            );
            if (plan2.target.x - plan1.target.x).hypot(plan2.target.y - plan1.target.y)
                > PLAYER_RADIUS
                && angle_delta_deg(plan2.angle, plan1.angle).abs() >= 35.0
                && (plan2.target.x - target.x).hypot(plan2.target.y - target.y) <= PLAYER_RADIUS
            {
                plans.push(plan2);
                break;
            }
        }
        return plans;
    }

    let cap = max_shots.clamp(1, 8).min(context.enemies.len());
    let mut rem_enemies = context.enemies.clone();
    let mut rem_weights = if context.enemy_weights.len() == context.enemies.len() {
        context.enemy_weights.clone()
    } else {
        vec![0.0; context.enemies.len()]
    };
    let mut blocked = context.blocked_enemies.clone();
    let mut remaining_energy = energy;
    let mut plans = Vec::with_capacity(cap);
    let mut shot_number = context.shot_number;

    while plans.len() < cap && !rem_enemies.is_empty() {
        if !plans.is_empty() && remaining_energy < HIDDEN_CHEAP_VERIFIED_MIN_SPEED {
            break;
        }
        let plan_context =
            multishot_context(context, &rem_enemies, &rem_weights, &blocked, shot_number);
        let alternate = if plans.is_empty() {
            alternate_plans.as_deref_mut()
        } else {
            None
        };
        let mut direct_followups = Vec::new();
        let candidate = choose_hidden_shot_impl(
            &plan_context,
            gravity,
            remaining_energy,
            obstacles,
            engaged_target,
            exhausted_targets,
            crashed_angles,
            recent_trajectories,
            alternate,
            !plans.is_empty(),
            Some(&mut direct_followups),
        );
        let Some(plan) = candidate else {
            break;
        };
        if plan.speed > remaining_energy || (!plans.is_empty() && !plan.learned_field) {
            break;
        }
        let Some(removed) =
            remove_multishot_target(plan.target, &mut rem_enemies, &mut rem_weights)
        else {
            break;
        };
        blocked.push(removed);
        remaining_energy -= plan.speed;
        shot_number += 1;
        plans.push(plan);
        if !direct_followups.is_empty() {
            for followup in direct_followups {
                if plans.len() == cap {
                    break;
                }
                if followup.speed <= remaining_energy
                    && remove_multishot_target(followup.target, &mut rem_enemies, &mut rem_weights)
                        .is_some()
                {
                    remaining_energy -= followup.speed;
                    plans.push(followup);
                }
            }
            break;
        }
    }
    plans
}

fn exact_distance_median(distances: &mut [f64]) -> f64 {
    if distances.is_empty() {
        return 400.0;
    }

    let middle = distances.len() / 2;
    if distances.iter().all(|distance| distance.is_finite()) {
        let (_, median, _) = distances.select_nth_unstable_by(middle, |left, right| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        });
        *median
    } else {
        distances
            .sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        distances[middle]
    }
}

#[cfg(test)]
mod distance_median_tests {
    use super::exact_distance_median;

    fn sorted_median(values: &[f64]) -> f64 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        if sorted.is_empty() {
            400.0
        } else {
            sorted[sorted.len() / 2]
        }
    }

    #[test]
    fn partial_selection_matches_sorted_reference_for_finite_distances() {
        let fixtures: &[&[f64]] = &[
            &[],
            &[9.0, 1.0, 5.0],
            &[9.0, 1.0, 5.0, 3.0],
            &[4.0, 2.0, 2.0, 8.0, 2.0],
            &[f64::MAX, 1.0, 4.0],
            &[0.0, 0.0, f64::MAX, f64::MAX],
        ];
        for values in fixtures {
            let mut selected = values.to_vec();
            assert_eq!(exact_distance_median(&mut selected), sorted_median(values));
        }

        let mut state = 0x9e37_79b9_u64;
        for length in 0..128 {
            let mut values: Vec<f64> = (0..length)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    (state % 1_000_001) as f64
                })
                .collect();
            assert_eq!(exact_distance_median(&mut values), sorted_median(&values));
        }
    }

    #[test]
    fn non_finite_distances_keep_the_sorted_comparator_behavior() {
        for values in [
            &[f64::INFINITY, 2.0, 1.0][..],
            &[f64::NAN, 2.0, 1.0][..],
            &[1.0, f64::NEG_INFINITY, 5.0, f64::NAN][..],
        ] {
            let mut selected = values.to_vec();
            assert_eq!(
                exact_distance_median(&mut selected).to_bits(),
                sorted_median(values).to_bits()
            );
        }
    }
}

#[cfg(test)]
mod informed_multishot_tests {
    use super::{choose_informed_multishot, simulate_live_shot, AimContext, Point};

    #[test]
    fn first_informed_multishot_prefers_assigned_target_over_earlier_speed_hit() {
        let origin = Point::new(1000.0, 1000.0);
        let peer_target = Point::new(2200.0, 3000.0);
        let own_target = Point::new(5000.0, 1000.0);
        let enemies = vec![peer_target, own_target];

        let peer_angle = (origin.y - peer_target.y)
            .atan2(peer_target.x - origin.x)
            .to_degrees();
        assert_eq!(
            simulate_live_shot(
                origin.x,
                origin.y,
                peer_angle,
                15.0,
                &[],
                &enemies,
                None,
                None,
            )
            .0,
            0
        );
        assert_eq!(
            simulate_live_shot(origin.x, origin.y, 0.0, 20.0, &[], &enemies, None, None,).0,
            1
        );

        let mut context = AimContext::new(origin, enemies, 0, 0);
        context.enemy_weights = vec![-60.0, 60.0];
        let plans = choose_informed_multishot(&context, &[], 20.0, 2, None, &[(15.0, 0.0)], None);

        assert!(!plans.is_empty());
        assert_eq!(plans[0].target, own_target);
        assert_eq!(plans[0].speed, 20.0);
    }
}
