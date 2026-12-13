//! Online gravity-field learning, impact clustering, matched-filter discovery,
//! Levenberg-Marquardt joint planet refinement, and residual field interpolation.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_GRAVITY_FIELD_ID: AtomicU64 = AtomicU64::new(1);

use crate::protocol::{Point, Planet, BATTLEFIELD_H, BATTLEFIELD_W};
use crate::runtime_config::RuntimeConfig;
use crate::thread_pool::global_pool;
use crate::trajectory_fit::{
    fit_planets_with_contacts_and_coupled, holdout_accepts_planets,
    removal_preserves_local_trajectory_loss, PlanetFit, TrajectoryObservation,
};

mod discovery;
mod joint_fit_window;
use joint_fit_window::{FIT_ITERATIONS, FREE_POINT_RADIUS, POSITION_STEP_LIMIT, SAMPLE_RADIUS};

pub const CELL_SIZE: f64 = 100.0;
pub const VOTE_BIN_SIZE: f64 = 60.0;
pub const FREE_SPACE_BIN: f64 = 20.0;
pub const MAX_ACCELERATION: f64 = 8.0;
pub const MIN_SOURCE_ACCELERATION: f64 = 0.12;
pub const PLANET_PLAYER_CLEARANCE: f64 = 4.0;
pub const SPAWN_POTENTIAL_EPSILON: f64 = 1e-6;
pub const SPAWN_POTENTIAL_BAND: f64 = 40.0;
pub const RAW_SAMPLES_PER_CELL: usize = 96;
pub const RESIDUAL_GRID: f64 = 20.0;

pub fn spawn_potential(planets: &[(f64, f64, f64, f64)], point: Point) -> f64 {
    let mut potential = 0.0;
    for &(x, y, radius, mass) in planets {
        let distance = (point.x - x).hypot(point.y - y);
        if distance <= radius {
            return 0.0;
        }
        potential += mass / distance.max(SPAWN_POTENTIAL_EPSILON);
    }
    potential
}

pub fn spawn_band_ok(
    planets: &[(f64, f64, f64, f64)],
    spawns: &[Point],
    tolerance: f64,
) -> bool {
    if spawns.len() <= 1 {
        return true;
    }
    let mut potentials = Vec::with_capacity(spawns.len());
    for &spawn in spawns {
        if planets.iter().any(|&(x, y, radius, _)| {
            (spawn.x - x).hypot(spawn.y - y) < radius + PLANET_PLAYER_CLEARANCE
        }) {
            return false;
        }
        potentials.push(spawn_potential(planets, spawn));
    }
    let min_p = potentials.iter().copied().fold(f64::INFINITY, f64::min);
    let max_p = potentials.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max_p - min_p <= SPAWN_POTENTIAL_BAND + tolerance
}

/// Independent A/B toggle for immutable gravity snapshots and worker-local caches.
pub fn gravity_snapshot_enabled() -> bool {
    std::env::var("NW_PERF_GRAVITY_SNAPSHOT").ok().as_deref() != Some("0")
}

#[inline]
fn mix_u64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[allow(clippy::too_many_arguments)]
fn compute_snapshot_checksum(
    field_id: u64,
    planet_version: usize,
    samples: usize,
    paths_seen: usize,
    cells: &HashMap<(i32, i32), AccelerationCell>,
    impact_clusters: &[ImpactCluster],
    free_space: &HashMap<(i32, i32), Vec<(f64, f64)>>,
    cached_planets: Option<&[PlanetRegion]>,
) -> u64 {
    let mut h = mix_u64(field_id ^ 0x517c_c1b7_2722_0a95);
    h = mix_u64(h ^ planet_version as u64);
    h = mix_u64(h ^ samples as u64);
    h = mix_u64(h ^ paths_seen as u64);
    h = mix_u64(h ^ cells.len() as u64);
    h = mix_u64(h ^ impact_clusters.len() as u64);
    h = mix_u64(h ^ free_space.len() as u64);

    // Order-independent mixing across HashMap entries keeps checksums deterministic.
    let mut cells_xor = 0u64;
    let mut cells_sum = 0u64;
    for (&(kx, ky), cell) in cells {
        let mut ch = mix_u64(((kx as i64 as u64) << 32) ^ (ky as u32 as u64));
        ch = mix_u64(ch ^ cell.count as u64);
        ch = mix_u64(ch ^ cell.raw.len() as u64);
        ch = mix_u64(ch ^ cell.x_total.to_bits());
        ch = mix_u64(ch ^ cell.y_total.to_bits());
        ch = mix_u64(ch ^ cell.position_x_total.to_bits());
        ch = mix_u64(ch ^ cell.position_y_total.to_bits());
        ch = mix_u64(ch ^ cell.squared_acceleration_total.to_bits());
        ch = mix_u64(ch ^ cell.mean_ax.to_bits());
        ch = mix_u64(ch ^ cell.mean_ay.to_bits());
        ch = mix_u64(ch ^ cell.center_x.to_bits());
        ch = mix_u64(ch ^ cell.center_y.to_bits());
        ch = mix_u64(ch ^ cell.cached_consistency.to_bits());
        cells_xor ^= ch;
        cells_sum = cells_sum.wrapping_add(ch);
    }
    h = mix_u64(h ^ cells_xor);
    h = mix_u64(h ^ cells_sum);

    for cluster in impact_clusters {
        h = mix_u64(h ^ cluster.center_x.to_bits());
        h = mix_u64(h ^ cluster.center_y.to_bits());
        h = mix_u64(h ^ cluster.radius.to_bits());
        h = mix_u64(h ^ cluster.mass.to_bits());
        h = mix_u64(h ^ cluster.hits as u64);
        h = mix_u64(h ^ cluster.contacts.len() as u64);
    }

    let mut free_xor = 0u64;
    let mut free_sum = 0u64;
    for (&(bx, by), bucket) in free_space {
        let mut bh = mix_u64(((bx as i64 as u64) << 32) ^ (by as u32 as u64));
        bh = mix_u64(bh ^ bucket.len() as u64);
        for &(fx, fy) in bucket {
            bh = mix_u64(bh ^ fx.to_bits());
            bh = mix_u64(bh ^ fy.to_bits());
        }
        free_xor ^= bh;
        free_sum = free_sum.wrapping_add(bh);
    }
    h = mix_u64(h ^ free_xor);
    h = mix_u64(h ^ free_sum);

    if let Some(regions) = cached_planets {
        h = mix_u64(h ^ 0xa5a5_5a5a_f0f0_0f0f);
        h = mix_u64(h ^ regions.len() as u64);
        for region in regions {
            h = mix_u64(h ^ region.x.to_bits());
            h = mix_u64(h ^ region.y.to_bits());
            h = mix_u64(h ^ region.radius.to_bits());
            h = mix_u64(h ^ region.mass.to_bits());
            h = mix_u64(h ^ region.hits as u64);
            h = mix_u64(h ^ region.supporting_paths as u64);
            h = mix_u64(h ^ region.ray_intersections as u64);
        }
    }
    h
}

fn trajectory_focus_and_curvature(observation: &TrajectoryObservation) -> (Point, f64) {
    let path = &observation.path;
    if path.len() < 3 {
        return (
            path.get(path.len() / 2).copied().unwrap_or(Point::new(0.0, 0.0)),
            0.0,
        );
    }
    let mut focus = path[path.len() / 2];
    let mut max_curvature = 0.0f64;
    for i in 1..(path.len() - 1) {
        let curvature = (path[i - 1].x - 2.0 * path[i].x + path[i + 1].x)
            .hypot(path[i - 1].y - 2.0 * path[i].y + path[i + 1].y);
        if curvature > max_curvature {
            max_curvature = curvature;
            focus = path[i];
        }
    }
    (focus, max_curvature)
}

fn retain_diverse_trajectory_observations(observations: &mut Vec<TrajectoryObservation>) {
    const MAX_OBSERVATIONS: usize = 48;
    if observations.len() <= MAX_OBSERVATIONS {
        return;
    }
    let metrics: Vec<(Point, f64)> = observations
        .iter()
        .map(trajectory_focus_and_curvature)
        .collect();
    let max_curvature = metrics
        .iter()
        .map(|(_, curvature)| *curvature)
        .fold(0.0f64, f64::max)
        .max(1e-9);
    let mut drop_index = 0usize;
    let mut lowest_priority = f64::INFINITY;
    let debris_count = observations.iter().filter(|obs| obs.speed < 5.0).count();
    for (idx, (focus, curvature)) in metrics.iter().enumerate() {
        if debris_count > 12 && observations[idx].speed >= 5.0 {
            continue;
        }
        let nearest = metrics
            .iter()
            .enumerate()
            .filter(|(other_idx, _)| *other_idx != idx)
            .map(|(_, (other, _))| (focus.x - other.x).hypot(focus.y - other.y))
            .fold(f64::INFINITY, f64::min);
        let spatial_diversity = (nearest / 500.0).min(1.0);
        let curve_priority = (*curvature / max_curvature).sqrt();
        let priority = 0.55 * curve_priority + 0.45 * spatial_diversity;
        if priority < lowest_priority {
            lowest_priority = priority;
            drop_index = idx;
        }
    }
    observations.remove(drop_index);
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlanetRegion {
    pub x: f64,
    pub y: f64,
    pub supporting_paths: usize,
    pub ray_intersections: usize,
    pub near_spawn: bool,
    pub mass: f64,
    pub radius: f64,
    pub contacts: Vec<Point>,
    pub hits: usize,
}

#[derive(Debug, Clone)]
pub struct ImpactCluster {
    pub center_x: f64,
    pub center_y: f64,
    pub radius: f64,
    pub mass: f64,
    pub contacts: Vec<Point>,
    pub pre_points: Vec<Point>,
    pub normals: Vec<(f64, f64)>,
    pub hits: usize,
}

#[derive(Debug, Clone)]
pub struct AccelerationCell {
    pub count: usize,
    pub x_total: f64,
    pub y_total: f64,
    pub path_ids: HashSet<usize>,
    pub position_x_total: f64,
    pub position_y_total: f64,
    pub squared_acceleration_total: f64,
    pub mean_ax: f64,
    pub mean_ay: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub cached_consistency: f64,
    pub raw: Vec<(f64, f64, f64, f64)>,
    pub raw_path_ids: Vec<usize>,
}

impl Default for AccelerationCell {
    fn default() -> Self {
        Self {
            count: 0,
            x_total: 0.0,
            y_total: 0.0,
            path_ids: HashSet::new(),
            position_x_total: 0.0,
            position_y_total: 0.0,
            squared_acceleration_total: 0.0,
            mean_ax: 0.0,
            mean_ay: 0.0,
            center_x: 0.0,
            center_y: 0.0,
            cached_consistency: 1.0,
            raw: Vec::new(),
            raw_path_ids: Vec::new(),
        }
    }
}

impl AccelerationCell {
    pub fn add(&mut self, position: Point, acceleration: Point, path_id: usize) {
        self.count += 1;
        if self.raw.len() < RAW_SAMPLES_PER_CELL {
            self.raw.push((position.x, position.y, acceleration.x, acceleration.y));
            self.raw_path_ids.push(path_id);
        } else {
            let idx = self.count % RAW_SAMPLES_PER_CELL;
            let new_sq = acceleration.x * acceleration.x + acceleration.y * acceleration.y;
            let old = self.raw[idx];
            if new_sq >= old.2 * old.2 + old.3 * old.3 || new_sq >= 0.04 {
                self.raw[idx] = (position.x, position.y, acceleration.x, acceleration.y);
                self.raw_path_ids[idx] = path_id;
            } else {
                let alt = (self.count * 7 + 3) % RAW_SAMPLES_PER_CELL;
                let aold = self.raw[alt];
                if aold.2 * aold.2 + aold.3 * aold.3 < 0.04 {
                    self.raw[alt] = (position.x, position.y, acceleration.x, acceleration.y);
                    self.raw_path_ids[alt] = path_id;
                }
            }
        }
        self.x_total += acceleration.x;
        self.y_total += acceleration.y;
        self.position_x_total += position.x;
        self.position_y_total += position.y;
        self.squared_acceleration_total += acceleration.x * acceleration.x + acceleration.y * acceleration.y;
        let inv_count = 1.0 / (self.count as f64);
        self.mean_ax = self.x_total * inv_count;
        self.mean_ay = self.y_total * inv_count;
        self.center_x = self.position_x_total * inv_count;
        self.center_y = self.position_y_total * inv_count;
        let magnitude_squared = self.mean_ax * self.mean_ax + self.mean_ay * self.mean_ay;
        let variance = (self.squared_acceleration_total * inv_count - magnitude_squared).max(0.0);
        self.cached_consistency = 1.0 / (1.0 + variance / (magnitude_squared + 0.01));
    }

    pub fn position(&self) -> Point {
        Point::new(self.center_x, self.center_y)
    }

    pub fn consistency(&self) -> f64 {
        self.cached_consistency
    }
}

pub type CellResidualEntry = (f64, f64, f64, f64, f64, usize);

/// Bounded hit/miss and invalidation counters for snapshot and worker-local gravity caches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GravityCacheTelemetry {
    pub snapshot_hits: u64,
    pub snapshot_misses: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub invalidations: u64,
    pub checksum_rejections: u64,
}

/// Validation failure returned when a gravity snapshot is stale or corrupted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GravitySnapshotError {
    StaleSnapshot {
        expected: GravitySnapshotKey,
        actual: GravitySnapshotKey,
    },
    ChecksumMismatch {
        expected: u64,
        actual: u64,
    },
}

/// Generation and integrity identity for an immutable [`GravitySnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GravitySnapshotKey {
    pub field_id: u64,
    pub planet_version: usize,
    pub samples: usize,
    pub cells_len: usize,
    pub checksum: u64,
}

/// Immutable learned gravity-field state shared across worker threads via [`Arc`].
#[derive(Debug, Clone)]
pub struct GravitySnapshot {
    pub key: GravitySnapshotKey,
    pub id: u64,
    pub planet_version: usize,
    pub samples: usize,
    pub paths_seen: usize,
    pub cells: HashMap<(i32, i32), AccelerationCell>,
    pub impact_clusters: Vec<ImpactCluster>,
    pub free_space: HashMap<(i32, i32), Vec<(f64, f64)>>,
    pub cached_planets: Option<Vec<PlanetRegion>>,
    unfiltered_regions: Vec<PlanetRegion>,
    cached_residuals_list: Option<(Vec<(f64, f64, f64, f64)>, Arc<[CellResidualEntry]>)>,
    runtime_config: RuntimeConfig,
}

/// Worker-local mutable evaluation scratch/cache bound to a validated [`GravitySnapshotKey`].
#[derive(Debug, Clone)]
pub struct WorkerGravityCache {
    caching_enabled: bool,
    bound_key: Option<GravitySnapshotKey>,
    planets: Option<Vec<(f64, f64, f64, f64)>>,
    regions: Option<Vec<PlanetRegion>>,
    residuals_list: Option<Arc<[CellResidualEntry]>>,
    local_cells: HashMap<(i32, i32), (f64, f64, f64)>,
    local_residuals: HashMap<(i32, i32), (f64, f64, f64)>,
    local_accel: HashMap<(i32, i32), (f64, f64, f64)>,
    telemetry: GravityCacheTelemetry,
}

pub(crate) trait GravityEvalContext {
    fn field_id(&self) -> u64;
    fn planet_version(&self) -> usize;
    fn samples(&self) -> usize;
    fn cells_len(&self) -> usize;
    fn paths_seen(&self) -> usize;
    fn runtime_config(&self) -> RuntimeConfig;
    fn planet_regions(&mut self) -> Vec<PlanetRegion>;
    fn planet_tuple(&mut self) -> Vec<(f64, f64, f64, f64)>;
    fn shared_cell_residuals_list(&mut self) -> Arc<[CellResidualEntry]>;
    fn adaptive_residual_samples(&mut self) -> Vec<crate::adaptive_gravity::Observation>;
}

/// Pairs an immutable [`GravitySnapshot`] with a worker-local [`WorkerGravityCache`].
pub(crate) struct SnapshotGravityEval<'a> {
    pub snapshot: &'a GravitySnapshot,
    pub cache: &'a mut WorkerGravityCache,
}

impl<'a> SnapshotGravityEval<'a> {
    pub(crate) fn new(snapshot: &'a GravitySnapshot, cache: &'a mut WorkerGravityCache) -> Self {
        Self { snapshot, cache }
    }
}

#[derive(Debug, Clone)]
pub struct GravityField {
    pub id: u64,
    pub cells: HashMap<(i32, i32), AccelerationCell>,
    pub samples: usize,
    pub paths_seen: usize,
    pub dropped: usize,
    pub acceleration_cache: HashMap<(i32, i32), (f64, f64, f64)>,
    pub impact_clusters: Vec<ImpactCluster>,
    pub free_space: HashMap<(i32, i32), Vec<(f64, f64)>>,
    pub cached_planets: Option<Vec<PlanetRegion>>,
    pub planet_version: usize,
    cached_planet_tuple: Option<Vec<(f64, f64, f64, f64)>>,
    planet_tuple_version: isize,
    pub residual_cache: HashMap<(i32, i32), (f64, f64, f64)>,
    cache_metrics_enabled: bool,
    cache_hits: u64,
    cache_misses: u64,
    residual_cells: HashMap<(i32, i32), (f64, f64, f64, usize)>,
    residual_version: isize,
    cached_residuals_list: Option<Arc<[CellResidualEntry]>>,
    cached_residuals_samples: isize,
    cached_residuals_version: isize,
    trajectory_observations: Vec<TrajectoryObservation>,
    primary_traces_seen: usize,
    cached_snapshot: Option<Arc<GravitySnapshot>>,
    snapshot_telemetry: GravityCacheTelemetry,
    runtime_config: Option<RuntimeConfig>,
}

pub struct ReadonlyFieldEvaluator<'a> {
    field: &'a GravityField,
    planets: Vec<(f64, f64, f64, f64)>,
    local_cells: HashMap<(i32, i32), (f64, f64, f64)>,
    local_residuals: HashMap<(i32, i32), (f64, f64, f64)>,
    local_accel: HashMap<(i32, i32), (f64, f64, f64)>,
    telemetry: GravityCacheTelemetry,
}

impl Default for GravityField {
    fn default() -> Self {
        Self::new()
    }
}

impl GravityField {
    pub fn new() -> Self {
        Self {
            id: NEXT_GRAVITY_FIELD_ID.fetch_add(1, Ordering::Relaxed),
            cells: HashMap::new(),
            samples: 0,
            paths_seen: 0,
            dropped: 0,
            acceleration_cache: HashMap::new(),
            impact_clusters: Vec::new(),
            free_space: HashMap::new(),
            cached_planets: None,
            planet_version: 0,
            cached_planet_tuple: None,
            planet_tuple_version: -1,
            residual_cache: HashMap::new(),
            cache_metrics_enabled: false,
            cache_hits: 0,
            cache_misses: 0,
            residual_cells: HashMap::new(),
            residual_version: -1,
            cached_residuals_list: None,
            cached_residuals_samples: -1,
            cached_residuals_version: -1,
            trajectory_observations: Vec::new(),
            primary_traces_seen: 0,
            cached_snapshot: None,
            snapshot_telemetry: GravityCacheTelemetry::default(),
            runtime_config: None,
        }
    }

    /// Install an immutable startup configuration on this gravity field.
    pub fn set_runtime_config(&mut self, config: RuntimeConfig) {
        self.runtime_config = Some(config);
        self.cached_snapshot = None;
        self.cached_planet_tuple = None;
        self.planet_tuple_version = -1;
    }

    /// Return the installed startup configuration, or resolve from env for standalone callers.
    pub fn runtime_config(&self) -> RuntimeConfig {
        self.runtime_config.unwrap_or_else(RuntimeConfig::from_env)
    }

    /// Return the installed startup configuration if one was explicitly configured.
    pub fn configured_runtime_config(&self) -> Option<RuntimeConfig> {
        self.runtime_config
    }

    pub fn coverage(&self) -> usize {
        self.cells.len()
    }

    pub(crate) fn set_cache_metrics_enabled(&mut self, enabled: bool) {
        self.cache_metrics_enabled = enabled;
    }

    pub(crate) fn take_cache_metrics(&mut self) -> (u64, u64) {
        let counts = (self.cache_hits, self.cache_misses);
        self.cache_hits = 0;
        self.cache_misses = 0;
        counts
    }

    pub fn trajectory_observations(&self) -> &[TrajectoryObservation] {
        &self.trajectory_observations
    }

    pub fn readonly_evaluator(&self) -> ReadonlyFieldEvaluator<'_> {
        ReadonlyFieldEvaluator::new(self, self.planet_tuple_readonly())
    }

    pub fn readonly_evaluator_with_regions(
        &self,
        regions: &[PlanetRegion],
    ) -> ReadonlyFieldEvaluator<'_> {
        ReadonlyFieldEvaluator::new(
            self,
            planet_tuple_from_regions(regions, self.runtime_config().hidden_accuracy),
        )
    }

    #[cfg(test)]
    pub(crate) fn residual_cache_sizes(&self) -> (usize, usize) {
        (self.residual_cache.len(), self.residual_cells.len())
    }

    #[cfg(test)]
    pub(crate) fn readonly_cache_state(&self) -> (usize, usize, usize, bool, bool) {
        (
            self.acceleration_cache.len(),
            self.residual_cache.len(),
            self.residual_cells.len(),
            self.cached_planets.is_some(),
            self.cached_planet_tuple.is_some(),
        )
    }

    pub fn snapshot_telemetry(&self) -> GravityCacheTelemetry {
        self.snapshot_telemetry
    }

    pub fn take_snapshot_telemetry(&mut self) -> GravityCacheTelemetry {
        std::mem::take(&mut self.snapshot_telemetry)
    }

    pub fn snapshot_checksum(&self) -> u64 {
        compute_snapshot_checksum(
            self.id,
            self.planet_version,
            self.samples,
            self.paths_seen,
            &self.cells,
            &self.impact_clusters,
            &self.free_space,
            self.cached_planets.as_deref(),
        )
    }

    pub fn snapshot_key(&self) -> GravitySnapshotKey {
        GravitySnapshotKey {
            field_id: self.id,
            planet_version: self.planet_version,
            samples: self.samples,
            cells_len: self.cells.len(),
            checksum: self.snapshot_checksum(),
        }
    }

    fn build_snapshot(
        &self,
        key: GravitySnapshotKey,
        unfiltered_regions: Vec<PlanetRegion>,
    ) -> GravitySnapshot {
        let cached_residuals_list = if !self.cache_metrics_enabled
            && self.cached_residuals_samples == self.samples as isize
            && self.cached_residuals_version == self.planet_version as isize
            && self.planet_tuple_version == self.planet_version as isize
        {
            self.cached_planet_tuple
                .as_ref()
                .zip(self.cached_residuals_list.as_ref())
                .map(|(planets, list)| (planets.clone(), Arc::clone(list)))
        } else {
            None
        };
        GravitySnapshot {
            key,
            id: self.id,
            planet_version: self.planet_version,
            samples: self.samples,
            paths_seen: self.paths_seen,
            cells: self.cells.clone(),
            impact_clusters: self.impact_clusters.clone(),
            free_space: self.free_space.clone(),
            cached_planets: self.cached_planets.clone(),
            unfiltered_regions,
            cached_residuals_list,
            runtime_config: self.runtime_config(),
        }
    }

    /// Build or reuse an immutable [`Arc<GravitySnapshot>`] for worker evaluation.
    pub fn snapshot(&mut self) -> Arc<GravitySnapshot> {
        self.snapshot_with_reuse(gravity_snapshot_enabled())
    }

    /// Build an immutable snapshot, optionally reusing `cached_snapshot` when unmodified.
    pub fn snapshot_with_reuse(&mut self, reuse_cached: bool) -> Arc<GravitySnapshot> {
        if self.cached_planets.is_none() {
            self.refresh_planets();
        }
        let key = self.snapshot_key();
        if reuse_cached {
            if let Some(ref existing) = self.cached_snapshot {
                if existing.key == key {
                    self.snapshot_telemetry.snapshot_hits =
                        self.snapshot_telemetry.snapshot_hits.saturating_add(1);
                    return Arc::clone(existing);
                }
                self.snapshot_telemetry.invalidations =
                    self.snapshot_telemetry.invalidations.saturating_add(1);
            }
        }
        self.snapshot_telemetry.snapshot_misses =
            self.snapshot_telemetry.snapshot_misses.saturating_add(1);
        let unfiltered_regions = self.cached_planets.clone().unwrap_or_default();
        let built = Arc::new(self.build_snapshot(key, unfiltered_regions));
        self.cached_snapshot = reuse_cached.then(|| Arc::clone(&built));
        built
    }

    /// Build an immutable snapshot from a shared `&GravityField` without mutating field caches.
    pub fn readonly_snapshot(&self) -> Arc<GravitySnapshot> {
        let key = self.snapshot_key();
        let unfiltered_regions = self
            .cached_planets
            .as_deref()
            .map(<[PlanetRegion]>::to_vec)
            .unwrap_or_else(|| self.compute_planets(self.impact_clusters.clone()).0);
        Arc::new(self.build_snapshot(key, unfiltered_regions))
    }

    pub(crate) fn adaptive_residual_samples(
        &mut self,
    ) -> Vec<crate::adaptive_gravity::Observation> {
        let planets = self.planet_tuple();
        compute_adaptive_residual_samples(&self.cells, &planets)
    }

    pub fn impact_points(&self) -> Vec<Point> {
        self.impact_clusters
            .iter()
            .map(|c| Point::new(c.center_x, c.center_y))
            .collect()
    }

    /// Return planet gravity tuples `(x, y, radius_sq, scaled_mass)`.
    pub fn planet_tuple(&mut self) -> Vec<(f64, f64, f64, f64)> {
        if self.cached_planet_tuple.is_none()
            || self.planet_tuple_version != self.planet_version as isize
        {
            let regions = self.planet_regions(&[], &[]);
            let new_tuple =
                planet_tuple_from_regions(&regions, self.runtime_config().hidden_accuracy);
            if self.cached_planet_tuple.as_ref() != Some(&new_tuple) {
                self.cached_planet_tuple = Some(new_tuple);
                self.residual_cells.clear();
            }
            self.planet_tuple_version = self.planet_version as isize;
        }
        self.cached_planet_tuple.clone().unwrap_or_default()
    }

    fn planet_tuple_readonly(&self) -> Vec<(f64, f64, f64, f64)> {
        if self.planet_tuple_version == self.planet_version as isize {
            if let Some(cached) = &self.cached_planet_tuple {
                return cached.clone();
            }
        }
        planet_tuple_from_regions(
            &self.planet_regions_readonly(&[], &[]),
            self.runtime_config().hidden_accuracy,
        )
    }

    /// Return `(center_x, center_y, rx, ry, reliability, count)` on 50x50 sub-cells.
    pub fn cell_residuals_list(&mut self) -> Vec<CellResidualEntry> {
        self.shared_cell_residuals_list().to_vec()
    }

    /// Return the cached residual work list with shared ownership.
    pub fn shared_cell_residuals_list(&mut self) -> Arc<[CellResidualEntry]> {
        if let Some(ref cached) = self.cached_residuals_list {
            if self.cached_residuals_samples == self.samples as isize
                && self.cached_residuals_version == self.planet_version as isize
            {
                return Arc::clone(cached);
            }
        }
        let planets = self.planet_tuple();
        let out: Arc<[CellResidualEntry]> = compute_cell_residuals_list(&self.cells, &planets).into();
        self.cached_residuals_list = Some(Arc::clone(&out));
        self.cached_residuals_samples = self.samples as isize;
        self.cached_residuals_version = self.planet_version as isize;
        out
    }

    pub fn analytic_at_xy(&mut self, px: f64, py: f64) -> (f64, f64) {
        let planets = self.planet_tuple();
        analytic_acceleration(px, py, &planets)
    }

    fn compute_cell_residual(
        sample: &AccelerationCell,
        planets: &[(f64, f64, f64, f64)],
    ) -> (f64, f64, f64, usize) {
        let mut residual_x = 0.0;
        let mut residual_y = 0.0;
        let mut residual_count = 0usize;
        let mut far_ax = 0.0;
        let mut far_ay = 0.0;
        let mut near_planets = Vec::new();
        for &(cx, cy, r_sq, mass) in planets {
            let dx = cx - sample.center_x;
            let dy = cy - sample.center_y;
            if dx * dx + dy * dy > 440.0 * 440.0 {
                let d_sq = (dx * dx + dy * dy).max(r_sq);
                let factor = mass / (d_sq * d_sq.sqrt());
                far_ax += dx * factor;
                far_ay += dy * factor;
            } else {
                near_planets.push((cx, cy, r_sq, mass));
            }
        }
        for &(px, py, ax, ay) in &sample.raw {
            let mut pax = far_ax;
            let mut pay = far_ay;
            let mut overlaps = false;
            for &(cx, cy, r_sq, mass) in &near_planets {
                let dx = cx - px;
                let dy = cy - py;
                let mut d_sq = dx * dx + dy * dy;
                if d_sq < r_sq * 0.90 {
                    overlaps = true;
                    break;
                }
                d_sq = d_sq.max(r_sq);
                let factor = mass / (d_sq * d_sq.sqrt());
                pax += dx * factor;
                pay += dy * factor;
            }
            if !overlaps {
                residual_x += ax - pax;
                residual_y += ay - pay;
                residual_count += 1;
            }
        }
        let (rx, ry, weight) = if residual_count == 0 {
            (0.0, 0.0, 0.0)
        } else {
            (
                residual_x / residual_count as f64,
                residual_y / residual_count as f64,
                (residual_count as f64 / 6.0).min(1.0) * sample.cached_consistency,
            )
        };
        (rx, ry, weight, sample.count)
    }

    pub fn residual_at_xy(&mut self, px: f64, py: f64) -> (f64, f64, f64) {
        let key = (
            (px / RESIDUAL_GRID).floor() as i32,
            (py / RESIDUAL_GRID).floor() as i32,
        );
        if let Some(&cached) = self.residual_cache.get(&key) {
            if self.cache_metrics_enabled {
                self.cache_hits = self.cache_hits.saturating_add(1);
            }
            return cached;
        }
        if self.cache_metrics_enabled {
            self.cache_misses = self.cache_misses.saturating_add(1);
        }
        let result = self.compute_residual_at_key(key);
        self.residual_cache.insert(key, result);
        result
    }

    pub fn residual_at_xy_readonly(&self, px: f64, py: f64) -> (f64, f64, f64) {
        self.readonly_evaluator().residual_at_xy(px, py)
    }

    fn compute_residual_at_key(&mut self, key: (i32, i32)) -> (f64, f64, f64) {
        let planets = self.planet_tuple();
        if self.residual_version != self.planet_version as isize {
            self.residual_version = self.planet_version as isize;
        }
        let cells = &self.cells;
        let residual_cells = &mut self.residual_cells;
        collect_residual_at_key(cells, key, |cell_key| {
            let Some(sample) = cells.get(&cell_key) else {
                return (0.0, 0.0, 0.0);
            };
            if let Some(&(rx, ry, w, cnt)) = residual_cells.get(&cell_key) {
                if cnt == sample.count {
                    return (rx, ry, w);
                }
            }
            let residual = Self::compute_cell_residual(sample, &planets);
            residual_cells.insert(cell_key, residual);
            (residual.0, residual.1, residual.2)
        })
    }

    fn combine_residual_samples(
        qx: f64,
        qy: f64,
        samples: &[(f64, f64, usize, f64, f64, f64)],
    ) -> (f64, f64, f64) {
        let inv_cell_sq = 1.0 / (CELL_SIZE * CELL_SIZE);
        let mut wx = 0.0;
        let mut wy = 0.0;
        let mut wt = 0.0;
        let mut cov = 0.0;
        for &(center_x, center_y, count, rx, ry, rel) in samples {
            let d_sq = (qx - center_x).powi(2) + (qy - center_y).powi(2);
            let kernel = 1.0 / (1.0 + 2.0 * d_sq * inv_cell_sq);
            let w = kernel * rel;
            wx += rx * w;
            wy += ry * w;
            wt += kernel;
            cov += kernel * (count as f64 / 8.0).min(1.0);
        }
        if wt > 0.0 {
            let shrink = wt + 0.6;
            (wx / shrink, wy / shrink, (cov * 0.6).min(1.0))
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    fn record_free_point(&mut self, px: f64, py: f64) {
        if px < -20.0 || px > 1905.0 || py < -20.0 || py > 1080.0 {
            return;
        }
        let bkey = (
            (px / FREE_SPACE_BIN).floor() as i32,
            (py / FREE_SPACE_BIN).floor() as i32,
        );
        let bucket = self.free_space.entry(bkey).or_default();
        for &(ex, ey) in bucket.iter() {
            if (px - ex).powi(2) + (py - ey).powi(2) <= 16.0 {
                return;
            }
        }
        if bucket.len() < 24 {
            bucket.push((px, py));
        }
    }

    pub fn max_clear_radius(&self, x: f64, y: f64) -> f64 {
        max_clear_radius_in(&self.free_space, x, y)
    }

    fn invalidate_cache_around(&mut self, x: f64, y: f64) {
        if self.acceleration_cache.is_empty() && self.residual_cache.is_empty() {
            return;
        }
        let cx = (x / CELL_SIZE).floor() as i32;
        let cy = (y / CELL_SIZE).floor() as i32;
        let ratio = CELL_SIZE / RESIDUAL_GRID;
        let min_kx = ((cx - 2) as f64 * ratio).floor() as i32;
        let max_kx = ((cx + 3) as f64 * ratio).ceil() as i32;
        let min_ky = ((cy - 2) as f64 * ratio).floor() as i32;
        let max_ky = ((cy + 3) as f64 * ratio).ceil() as i32;
        for kx in min_kx..=max_kx {
            for ky in min_ky..=max_ky {
                self.acceleration_cache.remove(&(kx, ky));
                self.residual_cache.remove(&(kx, ky));
            }
        }
    }

    pub fn observe_drop_acceleration(&mut self, origin: Point, acceleration: Point) {
        let cell_key = (
            (origin.x / CELL_SIZE).floor() as i32,
            (origin.y / CELL_SIZE).floor() as i32,
        );
        self.cells
            .entry(cell_key)
            .or_default()
            .add(origin, acceleration, usize::MAX);
        self.samples += 1;
        self.residual_cells.remove(&cell_key);
        self.invalidate_cache_around(origin.x, origin.y);
        self.cached_snapshot = None;
    }

    fn local_residual_samples(
        &self,
        cx: f64,
        cy: f64,
        exclude_ptrs: &[*const ImpactCluster],
        max_dist: f64,
    ) -> Vec<(f64, f64, f64, f64)> {
        let cell_x = (cx / CELL_SIZE).floor() as i32;
        let cell_y = (cy / CELL_SIZE).floor() as i32;
        let max_d_sq = max_dist * max_dist;
        let limit_other_sq = (max_dist + 180.0).powi(2);
        let others: Vec<&ImpactCluster> = self
            .impact_clusters
            .iter()
            .filter(|o| {
                let ptr = *o as *const ImpactCluster;
                !exclude_ptrs.contains(&ptr)
                    && {
                        let d2 = (o.center_x - cx).powi(2) + (o.center_y - cy).powi(2);
                        d2 > 144.0 && d2 <= limit_other_sq
                    }
            })
            .collect();
        let mut candidates: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        let cell_span = (max_dist / CELL_SIZE).ceil().max(1.0) as i32;
        for xi in (cell_x - cell_span)..=(cell_x + cell_span) {
            for yi in (cell_y - cell_span)..=(cell_y + cell_span) {
                let cell = match self.cells.get(&(xi, yi)) {
                    Some(c) => c,
                    None => continue,
                };
                for &(px, py, ax, ay) in &cell.raw {
                    let d_sq = (cx - px).powi(2) + (cy - py).powi(2);
                    if d_sq > max_d_sq || d_sq < 324.0 {
                        continue;
                    }
                    let mut rax = ax;
                    let mut ray = ay;
                    let mut skip = false;
                    for o in &others {
                        let odx = o.center_x - px;
                        let ody = o.center_y - py;
                        let od_sq = odx * odx + ody * ody;
                        if od_sq <= o.radius * o.radius * 0.90 {
                            skip = true;
                            break;
                        }
                        let od = od_sq.sqrt();
                        let oa = o.mass / (od_sq * od);
                        rax -= odx * oa;
                        ray -= ody * oa;
                    }
                    if skip {
                        continue;
                    }
                    let rmag_sq = rax * rax + ray * ray;
                    if rmag_sq < 0.0049 {
                        continue;
                    }
                    candidates.push((d_sq / (rmag_sq + 0.05), px, py, rax, ray));
                }
            }
        }
        candidates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        candidates
            .into_iter()
            .take(18)
            .map(|(_, px, py, rax, ray)| (px, py, rax, ray))
            .collect()
    }

    fn gravity_fit_loss(
        &self,
        cx: f64,
        cy: f64,
        r: f64,
        samples: &[(f64, f64, f64, f64)],
    ) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let m = r.powi(3) / 10.0;
        let r_in_sq = (r - 1.2).powi(2);
        let mut total = 0.0;
        for &(px, py, rax, ray) in samples {
            let dx = cx - px;
            let dy = cy - py;
            let d_sq = dx * dx + dy * dy;
            if d_sq < r_in_sq {
                total += 0.40;
                continue;
            }
            let d = d_sq.sqrt();
            let f = m / (d_sq * d);
            let err_sq = (rax - dx * f).powi(2) + (ray - dy * f).powi(2);
            let norm = 0.08 + rax * rax + ray * ray;
            total += (err_sq / norm).min(0.35);
        }
        total / samples.len() as f64
    }

    fn gravity_radius_estimates(
        cx: f64,
        cy: f64,
        samples: &[(f64, f64, f64, f64)],
    ) -> Vec<f64> {
        let mut ests = Vec::new();
        for &(px, py, rax, ray) in samples {
            let dx = cx - px;
            let dy = cy - py;
            let d = (dx * dx + dy * dy).sqrt();
            if !(19.0..=145.0).contains(&d) {
                continue;
            }
            let amag = rax.hypot(ray);
            if amag < 0.08 {
                continue;
            }
            let dot = rax * dx + ray * dy;
            if dot / (amag * d) >= 0.72 {
                let m_est = dot * d;
                if (650.0..=7000.0).contains(&m_est) {
                    ests.push((10.0 * m_est).cbrt().clamp(20.0, 40.0));
                }
            }
        }
        ests.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        ests
    }

    fn local_free_points(&self, cx: f64, cy: f64, radius: f64) -> Vec<(f64, f64)> {
        let bx = (cx / FREE_SPACE_BIN).floor() as i32;
        let by = (cy / FREE_SPACE_BIN).floor() as i32;
        let span = (radius / FREE_SPACE_BIN).ceil() as i32;
        let r_sq = radius * radius;
        let mut pts = Vec::new();
        for ix in (bx - span)..=(bx + span) {
            for iy in (by - span)..=(by + span) {
                if let Some(bucket) = self.free_space.get(&(ix, iy)) {
                    for &(fx, fy) in bucket {
                        if (fx - cx).powi(2) + (fy - cy).powi(2) <= r_sq {
                            pts.push((fx, fy));
                        }
                    }
                }
            }
        }
        pts
    }

    fn refit_cluster_with_exclude(
        &self,
        cluster: &mut ImpactCluster,
        exclude_ptrs: &[*const ImpactCluster],
        use_gravity: bool,
    ) {
        let c_start = cluster.contacts.len().saturating_sub(24);
        let contacts = &cluster.contacts[c_start..];
        let pre_points = &cluster.pre_points[cluster.pre_points.len().saturating_sub(24)..];
        let normals = &cluster.normals[cluster.normals.len().saturating_sub(24)..];
        let k = contacts.len();
        let local_raw = if use_gravity {
            self.local_residual_samples(cluster.center_x, cluster.center_y, exclude_ptrs, 155.0)
        } else {
            Vec::new()
        };
        let grav_weight = if local_raw.is_empty() {
            0.0
        } else if local_raw.len() >= 4 {
            14.0
        } else {
            8.0
        };
        let local_free = self.local_free_points(cluster.center_x, cluster.center_y, 65.0);

        let fast_clear_r = |cx: f64, cy: f64| -> f64 {
            let mut min_sq = 1681.0f64;
            for &(fx, fy) in &local_free {
                let dx = cx - fx;
                if dx > -41.0 && dx < 41.0 {
                    let dy = cy - fy;
                    if dy > -41.0 && dy < 41.0 {
                        let d_sq = dx * dx + dy * dy;
                        if d_sq < min_sq {
                            min_sq = d_sq;
                        }
                    }
                }
            }
            min_sq.sqrt()
        };

        if k == 0 {
            if local_raw.len() < 2 {
                return;
            }
            let mut best_cx = cluster.center_x;
            let mut best_cy = cluster.center_y;
            let r_ests = Self::gravity_radius_estimates(best_cx, best_cy, &local_raw);
            let mut best_r = if !r_ests.is_empty() {
                r_ests[r_ests.len() / 2]
            } else {
                cluster.radius.clamp(20.0, 40.0)
            };
            let score_flyby = |cx: f64, cy: f64, r: f64| -> f64 {
                let mut loss = grav_weight * self.gravity_fit_loss(cx, cy, r, &local_raw);
                let clear_r = fast_clear_r(cx, cy);
                if clear_r < r - 0.5 {
                    loss += 60.0 * (r - 0.5 - clear_r).powi(2);
                }
                loss
            };
            let mut best_loss = score_flyby(best_cx, best_cy, best_r);
            for step in [3.0, 0.8] {
                for _ in 0..6 {
                    let mut improved = false;
                    let bx = best_cx;
                    let by = best_cy;
                    for dx in [-step, 0.0, step] {
                        for dy in [-step, 0.0, step] {
                            if dx == 0.0 && dy == 0.0 {
                                continue;
                            }
                            let nx_c = bx + dx;
                            let ny_c = by + dy;
                            let r_cand_list = Self::gravity_radius_estimates(nx_c, ny_c, &local_raw);
                            let nr = if !r_cand_list.is_empty() {
                                r_cand_list[r_cand_list.len() / 2]
                            } else {
                                best_r
                            };
                            let l = score_flyby(nx_c, ny_c, nr);
                            if l + 1e-4 < best_loss {
                                best_loss = l;
                                best_cx = nx_c;
                                best_cy = ny_c;
                                best_r = nr;
                                improved = true;
                            }
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }
            for r_step in [1.5, 0.4] {
                for dr in [-r_step, r_step] {
                    let nr = (best_r + dr).clamp(20.0, 40.0);
                    let l = score_flyby(best_cx, best_cy, nr);
                    if l + 1e-4 < best_loss {
                        best_loss = l;
                        best_r = nr;
                    }
                }
            }
            cluster.center_x = best_cx;
            cluster.center_y = best_cy;
            cluster.radius = best_r;
            cluster.mass = best_r.powi(3) / 10.0;
            return;
        }

        if k == 1 {
            let p = contacts[0];
            let q = pre_points[0];
            let (nx, ny) = normals[0];
            let base_angle = ny.atan2(nx);
            let r0 = cluster.radius.clamp(20.0, 40.0);
            let r_cands = [20.0, 24.0, 28.0, 32.0, 36.0, 40.0];
            let mut best_loss = f64::INFINITY;
            let mut best_cx = cluster.center_x;
            let mut best_cy = cluster.center_y;
            let mut best_r = r0;
            for deg_off in [0.0f64, -10.0, 10.0, -22.0, 22.0] {
                let ang = base_angle + deg_off.to_radians();
                let ux = ang.cos();
                let uy = ang.sin();
                for r in r_cands {
                    let cx = p.x + r * ux;
                    let cy = p.y + r * uy;
                    let dq = (q.x - cx).hypot(q.y - cy);
                    let clear_r = fast_clear_r(cx, cy);
                    let mut loss = (if local_raw.is_empty() {
                        (r - r0).abs() * 0.05
                    } else {
                        0.0
                    }) + deg_off.abs() * 0.06;
                    if dq <= r + 0.3 {
                        loss += 60.0 * (r + 0.8 - dq).powi(2);
                    }
                    if clear_r < r - 0.8 {
                        loss += 80.0 * (r - 0.8 - clear_r).powi(2);
                    }
                    if !local_raw.is_empty() {
                        loss += grav_weight * self.gravity_fit_loss(cx, cy, r, &local_raw);
                    }
                    if loss < best_loss {
                        best_loss = loss;
                        best_cx = cx;
                        best_cy = cy;
                        best_r = r;
                    }
                }
            }
            if !local_raw.is_empty() {
                for r_step in [1.5, 0.4] {
                    for _ in 0..3 {
                        let mut changed = false;
                        for dr in [-r_step, r_step] {
                            let nr = (best_r + dr).clamp(20.0, 40.0);
                            let mag = (best_cx - p.x).hypot(best_cy - p.y) + 1e-6;
                            let ux = (best_cx - p.x) / mag;
                            let uy = (best_cy - p.y) / mag;
                            let nx_c = p.x + nr * ux;
                            let ny_c = p.y + nr * uy;
                            let clear_r = fast_clear_r(nx_c, ny_c);
                            let mut l = grav_weight * self.gravity_fit_loss(nx_c, ny_c, nr, &local_raw);
                            if clear_r < nr - 0.8 {
                                l += 80.0 * (nr - 0.8 - clear_r).powi(2);
                            }
                            if l + 1e-4 < best_loss {
                                best_loss = l;
                                best_cx = nx_c;
                                best_cy = ny_c;
                                best_r = nr;
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                }
            }
            cluster.center_x = best_cx;
            cluster.center_y = best_cy;
            cluster.radius = best_r.clamp(20.0, 40.0);
            cluster.mass = cluster.radius.powi(3) / 10.0;
            return;
        }

        let cluster_radius = cluster.radius;
        let score_state = |cx: f64,
                           cy: f64,
                           r_override: Option<f64>,
                           with_grav: bool,
                           with_clear: bool|
         -> (f64, f64) {
            let mut dists = Vec::with_capacity(k);
            let mut sum_d = 0.0;
            for p in contacts {
                let d = (p.x - cx).hypot(p.y - cy);
                dists.push(d);
                sum_d += d;
            }
            let mean_d = sum_d / k as f64;
        let est_r = (mean_d / 0.9925).clamp(20.0, 40.0);
            let r = r_override.unwrap_or(est_r).clamp(20.0, 40.0);
            let mut loss = dists
                .iter()
                .map(|&d| {
                    let err = d - 0.9925 * r;
                    let scale = if d > r { 2.0 } else { 1.0 };
                    scale * err * err
                })
                .sum::<f64>()
                / k as f64;
            if k <= 2 {
                let radius_prior = if !local_raw.is_empty() { 0.03 } else { 0.12 };
                loss = 0.15 * loss + radius_prior * (r - cluster_radius).powi(2);
            }
            if r_override.is_none() && !(20.0..=40.0).contains(&(mean_d / 0.9925)) {
                loss += 4.0 * (mean_d / 0.9925 - r).powi(2);
            }
            let mut normal_term = 0.0;
            for (((p, q), &(nx, ny)), &d) in contacts
                .iter()
                .zip(pre_points.iter())
                .zip(normals.iter())
                .zip(dists.iter())
            {
                let dq = (q.x - cx).hypot(q.y - cy);
                if dq <= r + 0.3 {
                    loss += 60.0 * (r + 0.8 - dq).powi(2) / k as f64;
                }
                let cos_n = ((cx - p.x) * nx + (cy - p.y) * ny) / (d + 1e-6);
                if cos_n < 0.0 {
                    normal_term += 40.0 * (0.2 - cos_n).powi(2);
                } else if k == 2 {
                    normal_term -= 0.4 * cos_n;
                }
            }
            loss += normal_term / k as f64;
            if with_clear {
                let clear_r = fast_clear_r(cx, cy);
                if k <= 2 && clear_r < r - 0.8 {
                    loss += 80.0 * (r - 0.8 - clear_r).powi(2);
                } else if k >= 3 && clear_r < r - 1.5 {
                    loss += 40.0 * (r - 1.5 - clear_r).powi(2);
                }
            }
            if with_grav && !local_raw.is_empty() {
                loss += grav_weight * self.gravity_fit_loss(cx, cy, r, &local_raw);
            }
            (loss, r)
        };

        let mut seeds: Vec<(f64, f64)> = vec![(cluster.center_x, cluster.center_y)];
        let tail_start = contacts.len().saturating_sub(6);
        let recent_pts = &contacts[tail_start..];
        let recent_norms = &normals[normals.len().saturating_sub(recent_pts.len())..];
        for (p, &(nx, ny)) in recent_pts.iter().zip(recent_norms.iter()) {
            for r in [22.0, 28.0, 35.0] {
                seeds.push((p.x + r * nx, p.y + r * ny));
            }
        }
        for i in 0..recent_pts.len() {
            let p1 = recent_pts[i];
            for j in (i + 1)..recent_pts.len() {
                let p2 = recent_pts[j];
                let chord_x = p2.x - p1.x;
                let chord_y = p2.y - p1.y;
                let chord = chord_x.hypot(chord_y);
                if !(3.0..=78.0).contains(&chord) {
                    continue;
                }
                let mx = 0.5 * (p1.x + p2.x);
                let my = 0.5 * (p1.y + p2.y);
                let px = -chord_y / chord;
                let py = chord_x / chord;
                for r in [23.0, 29.0, 36.0] {
                    if chord <= 2.0 * r {
                        let h = (r * r - 0.25 * chord * chord).max(0.0).sqrt();
                        seeds.push((mx + h * px, my + h * py));
                        seeds.push((mx - h * px, my - h * py));
                    }
                }
                for p3 in &recent_pts[(j + 1)..] {
                    let denom = 2.0
                        * (p1.x * (p2.y - p3.y) + p2.x * (p3.y - p1.y) + p3.x * (p1.y - p2.y));
                    if denom.abs() > 25.0 {
                        let s1 = p1.x * p1.x + p1.y * p1.y;
                        let s2 = p2.x * p2.x + p2.y * p2.y;
                        let s3 = p3.x * p3.x + p3.y * p3.y;
                        let ux_c = (s1 * (p2.y - p3.y)
                            + s2 * (p3.y - p1.y)
                            + s3 * (p1.y - p2.y))
                            / denom;
                        let uy_c = (s1 * (p3.x - p2.x)
                            + s2 * (p1.x - p3.x)
                            + s3 * (p2.x - p1.x))
                            / denom;
                        let cr = (p1.x - ux_c).hypot(p1.y - uy_c);
                        if (19.0..=41.0).contains(&cr) {
                            seeds.push((ux_c, uy_c));
                        }
                    }
                }
            }
        }

        let mut coarse_ranked: Vec<(f64, f64, f64)> = seeds
            .iter()
            .map(|&(sx, sy)| (score_state(sx, sy, None, false, false).0, sx, sy))
            .collect();
        coarse_ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        coarse_ranked.truncate(24);

        let mut geom_ranked: Vec<(f64, f64, f64)> = coarse_ranked
            .iter()
            .map(|&(_, sx, sy)| (score_state(sx, sy, None, false, true).0, sx, sy))
            .collect();
        geom_ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        geom_ranked.truncate(8);

        let mut best_cx = cluster.center_x;
        let mut best_cy = cluster.center_y;
        let (mut best_loss, mut best_r) = score_state(best_cx, best_cy, None, true, true);
        for &(_, sx, sy) in &geom_ranked {
            let (loss, r) = score_state(sx, sy, None, true, true);
            if loss < best_loss {
                best_loss = loss;
                best_r = r;
                best_cx = sx;
                best_cy = sy;
            }
            if !local_raw.is_empty() {
                let r_ests = Self::gravity_radius_estimates(sx, sy, &local_raw);
                if !r_ests.is_empty() {
                    let gr = r_ests[r_ests.len() / 2];
                    let (l2, r2) = score_state(sx, sy, Some(gr), true, true);
                    if l2 < best_loss {
                        best_loss = l2;
                        best_r = r2;
                        best_cx = sx;
                        best_cy = sy;
                    }
                }
            }
        }

        let steps: &[f64] = if use_gravity { &[2.0, 0.5] } else { &[2.0] };
        for &step in steps {
            for _ in 0..4 {
                let mut improved = false;
                let base_x = best_cx;
                let base_y = best_cy;
                for dx in [-step, 0.0, step] {
                    for dy in [-step, 0.0, step] {
                        if dx == 0.0 && dy == 0.0 {
                            continue;
                        }
                        let (loss, r) = score_state(base_x + dx, base_y + dy, None, true, true);
                        if loss + 1e-4 < best_loss {
                            best_loss = loss;
                            best_r = r;
                            best_cx = base_x + dx;
                            best_cy = base_y + dy;
                            improved = true;
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }
        if !local_raw.is_empty() || k <= 2 {
            for r_step in [1.5, 0.4] {
                for _ in 0..2 {
                    let mut improved = false;
                    for dr in [-r_step, r_step] {
                        let nr = (best_r + dr).clamp(20.0, 40.0);
                        let (loss, r) = score_state(best_cx, best_cy, Some(nr), true, true);
                        if loss + 1e-4 < best_loss {
                            best_loss = loss;
                            best_r = r;
                            improved = true;
                        }
                    }
                    if !improved {
                        break;
                    }
                }
            }
        }
        let clear_r = fast_clear_r(best_cx, best_cy);
        let final_r = if k <= 2 {
            best_r.min(clear_r.max(20.0)).clamp(20.0, 40.0)
        } else {
            best_r.min((clear_r + 0.5).max(20.0)).clamp(20.0, 40.0)
        };
        cluster.center_x = best_cx;
        cluster.center_y = best_cy;
        cluster.radius = final_r;
        cluster.mass = final_r.powi(3) / 10.0;
    }

    fn cluster_fit_valid(cluster: &ImpactCluster) -> bool {
        if !cluster.center_x.is_finite()
            || !cluster.center_y.is_finite()
            || !cluster.radius.is_finite()
            || !(20.0..=40.0).contains(&cluster.radius)
        {
            return false;
        }
        let contacts = &cluster.contacts[cluster.contacts.len().saturating_sub(24)..];
        let pre_points = &cluster.pre_points[cluster.pre_points.len().saturating_sub(24)..];
        let k = contacts.len();
        if k <= 1 {
            return true;
        }
        for (idx, p1) in contacts.iter().enumerate() {
            for p2 in &contacts[(idx + 1)..] {
                if (p1.x - p2.x).powi(2) + (p1.y - p2.y).powi(2) > 6642.0 {
                    return false;
                }
            }
        }
        let cx = cluster.center_x;
        let cy = cluster.center_y;
        let r = cluster.radius;
        let dists: Vec<f64> = contacts.iter().map(|p| (p.x - cx).hypot(p.y - cy)).collect();
        let rms = (dists.iter().map(|d| (d - r).powi(2)).sum::<f64>() / k as f64).sqrt();
        if (k >= 3
            && (!(rms <= 2.2) || dists.iter().any(|d| !((d - r).abs() <= 3.8))))
            || (k == 2
                && (!(rms <= 3.8) || dists.iter().any(|d| !((d - r).abs() <= 6.5))))
        {
            return false;
        }
        for (q, &d) in pre_points.iter().zip(dists.iter()) {
            let dq = (q.x - cx).hypot(q.y - cy);
            if dq < d - 1.5 || dq < r - 3.0 {
                return false;
            }
        }
        true
    }

    fn cluster_separated_from_others(&self, candidate: &ImpactCluster, excluded: &[usize]) -> bool {
        self.max_clear_radius(candidate.center_x, candidate.center_y) >= 20.0
            && self.impact_clusters.iter().enumerate().all(|(index, other)| {
                excluded.contains(&index)
                    || (candidate.center_x - other.center_x)
                        .hypot(candidate.center_y - other.center_y)
                        > candidate.radius + other.radius
            })
    }

    fn merge_overlapping_clusters(&mut self) {
        let mut i = 0usize;
        while i < self.impact_clusters.len() {
            let mut merged = false;
            for j in (i + 1)..self.impact_clusters.len() {
                let c1 = &self.impact_clusters[i];
                let c2 = &self.impact_clusters[j];
                let dist = (c1.center_x - c2.center_x).hypot(c1.center_y - c2.center_y);
                let contact_on_surface = |single: &ImpactCluster, other: &ImpactCluster| {
                    let Some(p) = single.contacts.first() else { return false; };
                    let Some(&(nx, ny)) = single.normals.first() else { return false; };
                    let dx = other.center_x - p.x;
                    let dy = other.center_y - p.y;
                    ((p.x - other.center_x).hypot(p.y - other.center_y) - other.radius).abs() <= 1.8
                        && dx * nx + dy * ny > 0.35 * dx.hypot(dy)
                };
                let contact_on_surface = (c2.contacts.len() == 1 && c1.contacts.len() >= 2
                    && contact_on_surface(c2, c1))
                    || (c1.contacts.len() == 1 && c2.contacts.len() >= 2
                    && contact_on_surface(c1, c2));
                if dist < (c1.radius + c2.radius - 1.5) || contact_on_surface {
                    let c1_tail = &c1.contacts[c1.contacts.len().saturating_sub(12)..];
                    let c2_tail = &c2.contacts[c2.contacts.len().saturating_sub(12)..];
                    let mut span_ok = true;
                    'span: for p1 in c1_tail {
                        for p2 in c2_tail {
                            if (p1.x - p2.x).powi(2) + (p1.y - p2.y).powi(2) > 6642.0 {
                                span_ok = false;
                                break 'span;
                            }
                        }
                    }
                    if span_ok {
                        let mut combined_contacts = c1.contacts.clone();
                        combined_contacts.extend_from_slice(&c2.contacts);
                        let mut combined_pre = c1.pre_points.clone();
                        combined_pre.extend_from_slice(&c2.pre_points);
                        let mut combined_normals = c1.normals.clone();
                        combined_normals.extend_from_slice(&c2.normals);
                        let mut trial = ImpactCluster {
                            center_x: 0.5 * (c1.center_x + c2.center_x),
                            center_y: 0.5 * (c1.center_y + c2.center_y),
                            radius: 0.5 * (c1.radius + c2.radius),
                            mass: c1.mass,
                            contacts: combined_contacts,
                            pre_points: combined_pre,
                            normals: combined_normals,
                            hits: c1.hits + c2.hits,
                        };
                        let excl = [
                            c1 as *const ImpactCluster,
                            c2 as *const ImpactCluster,
                        ];
                        self.refit_cluster_with_exclude(&mut trial, &excl, false);
                        if Self::cluster_fit_valid(&trial)
                            && self.max_clear_radius(trial.center_x, trial.center_y) >= 20.0
                        {
                            let original_c1 = self.impact_clusters[i].clone();
                            let original_c2 = self.impact_clusters[j].clone();
                            self.impact_clusters[i] = trial;
                            self.impact_clusters.remove(j);
                            let mut refitted = self.impact_clusters[i].clone();
                            let excl_i = [&self.impact_clusters[i] as *const ImpactCluster];
                            self.refit_cluster_with_exclude(&mut refitted, &excl_i, true);
                            self.impact_clusters[i] = refitted;
                            if Self::cluster_fit_valid(&self.impact_clusters[i])
                                && self.cluster_separated_from_others(
                                    &self.impact_clusters[i],
                                    &[i],
                                )
                            {
                                merged = true;
                                break;
                            }
                            self.impact_clusters[i] = original_c1;
                            self.impact_clusters.insert(j, original_c2);
                        }
                    }
                    if dist >= 40.0 {
                        let c1_len = self.impact_clusters[i].contacts.len();
                        let c2_len = self.impact_clusters[j].contacts.len();
                        if c1_len >= c2_len && c1_len >= 3 {
                            let r1 = self.impact_clusters[i].radius;
                            let new_r2 = self.impact_clusters[j].radius.min(dist - r1).max(20.0);
                            self.impact_clusters[j].radius = new_r2;
                            self.impact_clusters[j].mass = new_r2.powi(3) / 10.0;
                        } else if c2_len > c1_len && c2_len >= 3 {
                            let r2 = self.impact_clusters[j].radius;
                            let new_r1 = self.impact_clusters[i].radius.min(dist - r2).max(20.0);
                            self.impact_clusters[i].radius = new_r1;
                            self.impact_clusters[i].mass = new_r1.powi(3) / 10.0;
                        }
                    }
                }
            }
            if !merged {
                i += 1;
            }
        }
    }

    fn joint_optimize_clusters(&mut self, exclusions: &[Point]) -> bool {
        if self.impact_clusters.is_empty() || self.samples < 8 {
            return false;
        }
        let mut keys: Vec<(i32, i32)> = self.cells.keys().copied().collect();
        keys.sort_unstable();
        let mut raw_samples: Vec<(f64, f64, f64, f64)> = Vec::new();
        'collect: for k in keys {
            let raw = &self.cells[&k].raw;
            if raw.is_empty() {
                continue;
            }
            let step = (raw.len() / 6).max(1);
            for item in raw.iter().step_by(step) {
                raw_samples.push(*item);
                if raw_samples.len() >= 2048 {
                    break 'collect;
                }
            }
        }
        if raw_samples.len() < 6 {
            return false;
        }
        let n_planets = self.impact_clusters.len();
        let n_samples = raw_samples.len();
        let mut px: Vec<f64> = self.impact_clusters.iter().map(|c| c.center_x).collect();
        let mut py: Vec<f64> = self.impact_clusters.iter().map(|c| c.center_y).collect();
        let mut pr: Vec<f64> = self.impact_clusters.iter().map(|c| c.radius).collect();
        let old_sig: Vec<(i64, i64, i64)> = self
            .impact_clusters
            .iter()
            .map(|c| {
                (
                    (c.center_x * 100.0).round() as i64,
                    (c.center_y * 100.0).round() as i64,
                    (c.radius * 100.0).round() as i64,
                )
            })
            .collect();

        let mut contacts: Vec<(f64, f64)> = Vec::new();
        let mut pre_pts: Vec<(f64, f64)> = Vec::new();
        let mut c_offsets: Vec<usize> = vec![0];
        for cl in &self.impact_clusters {
            let tc = &cl.contacts[cl.contacts.len().saturating_sub(24)..];
            let tp = &cl.pre_points[cl.pre_points.len().saturating_sub(24)..];
            for (pt, pre) in tc.iter().zip(tp.iter()) {
                contacts.push((pt.x, pt.y));
                pre_pts.push((pre.x, pre.y));
            }
            c_offsets.push(contacts.len());
        }
        let mut free_pts: Vec<(f64, f64)> = Vec::new();
        for bucket in self.free_space.values() {
            for &pt in bucket.iter().take(4) {
                free_pts.push(pt);
            }
        }

        let mut tot_ax = vec![0.0; n_samples];
        let mut tot_ay = vec![0.0; n_samples];
        for (s, &(sx, sy, _, _)) in raw_samples.iter().enumerate() {
            let mut ax = 0.0;
            let mut ay = 0.0;
            for p in 0..n_planets {
                let dx = px[p] - sx;
                let dy = py[p] - sy;
                let r2 = pr[p] * pr[p];
                let d2 = (dx * dx + dy * dy).max(r2);
                let f = (pr[p] * pr[p] * pr[p] * 0.1) / (d2 * d2.sqrt());
                ax += dx * f;
                ay += dy * f;
            }
            tot_ax[s] = ax;
            tot_ay[s] = ay;
        }
        let mut other_ax = vec![0.0; n_samples];
        let mut other_ay = vec![0.0; n_samples];
        let mut window = joint_fit_window::JointFitWindow::default();

        for _sweep in 0..3 {
            for p in 0..n_planets {
                let mut cx = px[p];
                let mut cy = py[p];
                let mut r = pr[p];
                window.refresh(Point::new(cx, cy), &raw_samples, &free_pts);
                let m = r * r * r * 0.1;
                let r2 = r * r;
                for (s, &(sx, sy, _, _)) in raw_samples.iter().enumerate() {
                    let dx = cx - sx;
                    let dy = cy - sy;
                    let d2 = (dx * dx + dy * dy).max(r2);
                    let f = m / (d2 * d2.sqrt());
                    other_ax[s] = tot_ax[s] - dx * f;
                    other_ay[s] = tot_ay[s] - dy * f;
                }
                let c_start = c_offsets[p];
                let c_end = c_offsets[p + 1];
                let mut cur_obj = eval_planet_obj(
                    p,
                    cx,
                    cy,
                    r,
                    &px,
                    &py,
                    &pr,
                    &raw_samples,
                    &window.samples,
                    &other_ax,
                    &other_ay,
                    &contacts[c_start..c_end],
                    &pre_pts[c_start..c_end],
                    &window.free_points,
                    exclusions,
                );
                if cur_obj >= 1e29 {
                    continue;
                }
                for _iter in 0..FIT_ITERATIONS {
                    let mut h = [0.0f64; 9];
                    let mut g = [0.0f64; 3];
                    let m_cur = r * r * r * 0.1;
                    let r_min_sq = (r - 0.5).powi(2);
                    let g_cnt = window.samples
                        .iter()
                        .filter(|&&s| {
                            let (sx, sy, _, _) = raw_samples[s];
                            let d2 = (cx - sx).powi(2) + (cy - sy).powi(2);
                            d2 <= SAMPLE_RADIUS * SAMPLE_RADIUS && d2 >= r_min_sq
                        })
                        .count();
                    let gw = if g_cnt > 0 {
                        (if g_cnt >= 6 { 16.0 } else { 10.0 }) / g_cnt as f64
                    } else {
                        0.0
                    };
                    for &s in &window.samples {
                        let (sx, sy, sax, say) = raw_samples[s];
                        let dx = cx - sx;
                        let dy = cy - sy;
                        let d2 = dx * dx + dy * dy;
                        if d2 > SAMPLE_RADIUS * SAMPLE_RADIUS || d2 < r_min_sq {
                            continue;
                        }
                        let d = d2.sqrt();
                        let inv_d3 = 1.0 / (d2 * d);
                        let inv_d5 = inv_d3 / d2;
                        let ax_p = m_cur * dx * inv_d3;
                        let ay_p = m_cur * dy * inv_d3;
                        let rax = sax - other_ax[s];
                        let ray = say - other_ay[s];
                        let ex = ax_p - rax;
                        let ey = ay_p - ray;
                        let norm = 0.06 + rax * rax + ray * ray;
                        let ratio = (ex * ex + ey * ey) / norm;
                        let w = gw / (norm * (1.0 + 4.0 * ratio));
                        let jx = [
                            m_cur * (inv_d3 - 3.0 * dx * dx * inv_d5),
                            -3.0 * m_cur * dx * dy * inv_d5,
                            (3.0 / r) * ax_p,
                        ];
                        let jy = [
                            jx[1],
                            m_cur * (inv_d3 - 3.0 * dy * dy * inv_d5),
                            (3.0 / r) * ay_p,
                        ];
                        for a in 0..3 {
                            g[a] -= w * (jx[a] * ex + jy[a] * ey);
                            for b in 0..3 {
                                h[3 * a + b] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
                            }
                        }
                    }
                    let n_c = c_end - c_start;
                    if n_c > 0 {
                        let cw = 3.5 / n_c as f64;
                        for &(kx, ky) in &contacts[c_start..c_end] {
                            let dx = cx - kx;
                            let dy = cy - ky;
                            let d = dx.hypot(dy);
                            if d < 1e-6 {
                                continue;
                            }
                            let err = d - r;
                            let j = [dx / d, dy / d, -1.0];
                            for a in 0..3 {
                                g[a] -= cw * j[a] * err;
                                for b in 0..3 {
                                    h[3 * a + b] += cw * j[a] * j[b];
                                }
                            }
                        }
                    }
                    h[0] += 0.25;
                    h[4] += 0.25;
                    h[8] += 0.50;
                    let mut delta = match solve_3x3(&h, &g) {
                        Some(d) => d,
                        None => break,
                    };
                    let step_pos = delta[0].hypot(delta[1]);
                    if step_pos > POSITION_STEP_LIMIT {
                        let sc = POSITION_STEP_LIMIT / step_pos;
                        delta[0] *= sc;
                        delta[1] *= sc;
                    }
                    delta[2] = delta[2].clamp(-2.5, 2.5);
                    let mut accepted = false;
                    for alpha in [1.0, 0.5, 0.25, 0.125] {
                        let ncx = cx + alpha * delta[0];
                        let ncy = cy + alpha * delta[1];
                        let nr = (r + alpha * delta[2]).clamp(20.0, 40.0);
                        let nobj = eval_planet_obj(
                            p,
                            ncx,
                            ncy,
                            nr,
                            &px,
                            &py,
                            &pr,
                            &raw_samples,
                            &window.samples,
                            &other_ax,
                            &other_ay,
                            &contacts[c_start..c_end],
                            &pre_pts[c_start..c_end],
                            &window.free_points,
                            exclusions,
                        );
                        if nobj + 1e-5 < cur_obj {
                            cx = ncx;
                            cy = ncy;
                            r = nr;
                            cur_obj = nobj;
                            accepted = true;
                            break;
                        }
                    }
                    if !accepted {
                        break;
                    }
                }
                px[p] = cx;
                py[p] = cy;
                pr[p] = r;
                let nm = r * r * r * 0.1;
                let nr2 = r * r;
                for (s, &(sx, sy, _, _)) in raw_samples.iter().enumerate() {
                    let dx = cx - sx;
                    let dy = cy - sy;
                    let d2 = (dx * dx + dy * dy).max(nr2);
                    let f = nm / (d2 * d2.sqrt());
                    tot_ax[s] = other_ax[s] + dx * f;
                    tot_ay[s] = other_ay[s] + dy * f;
                }
            }
        }

        let mut changed = false;
        for (i, cl) in self.impact_clusters.iter_mut().enumerate() {
            let nx = px[i];
            let ny = py[i];
            let nr = pr[i].clamp(20.0, 40.0);
            if nx.is_finite() && ny.is_finite() && nr.is_finite() {
                cl.center_x = nx;
                cl.center_y = ny;
                cl.radius = nr;
                cl.mass = nr.powi(3) / 10.0;
                let new_sig = (
                    (nx * 100.0).round() as i64,
                    (ny * 100.0).round() as i64,
                    (nr * 100.0).round() as i64,
                );
                if new_sig != old_sig[i] {
                    changed = true;
                }
            }
        }
        changed
    }

    fn discover_matched_filter_planets(&mut self, exclusions: &[Point]) -> bool {
        if self.impact_clusters.len() >= 24 || self.samples < 12 {
            return false;
        }
        let mut keys: Vec<(i32, i32)> = self.cells.keys().copied().collect();
        keys.sort_unstable();
        let res_samples = if self.runtime_config().gravity_subcell_discovery {
            let samples = discovery::subcell_residual_samples(&self.cells, &self.impact_clusters);
            if samples.len() >= 4 {
                samples
            } else {
                discovery::cell_residual_samples(&self.cells, &self.impact_clusters, &keys)
            }
        } else {
            discovery::cell_residual_samples(&self.cells, &self.impact_clusters, &keys)
        };
        if res_samples.len() < 4 {
            return false;
        }

        let known: Vec<(f64, f64, f64)> = self
            .impact_clusters
            .iter()
            .map(|c| (c.center_x, c.center_y, c.radius))
            .collect();
        let mut free_pts: Vec<(f64, f64)> = Vec::new();
        for bucket in self.free_space.values() {
            for &pt in bucket.iter().take(4) {
                free_pts.push(pt);
            }
        }
        let mut cy_vals = Vec::new();
        let mut cy = 22.0;
        while cy <= BATTLEFIELD_H - 22.0 {
            cy_vals.push(cy);
            cy += 14.0;
        }

        struct ScanCtx {
            cy_vals: Vec<f64>,
            res_samples: Vec<(f64, f64, f64, f64)>,
            known: Vec<(f64, f64, f64)>,
            free_pts: Vec<(f64, f64)>,
            exclusions: Vec<Point>,
        }
        let ctx = Arc::new(ScanCtx {
            cy_vals: cy_vals.clone(),
            res_samples,
            known,
            free_pts,
            exclusions: exclusions.to_vec(),
        });

        let row_hits = global_pool().par_map(cy_vals.len(), 4, ctx, |ctx, row_idx| {
            let cy = ctx.cy_vals[row_idx];
            let mut row_cands: Vec<(f64, f64, f64, f64)> = Vec::new();
            let mut cx = 22.0;
            while cx <= BATTLEFIELD_W - 22.0 {
                let blocked_known = ctx.known.iter().any(|&(kx, ky, kr)| {
                    let md = kr + 17.5;
                    (cx - kx).powi(2) + (cy - ky).powi(2) < md * md
                });
                if blocked_known {
                    cx += 14.0;
                    continue;
                }
                let blocked_excl = ctx
                    .exclusions
                    .iter()
                    .any(|p| (cx - p.x).powi(2) + (cy - p.y).powi(2) < 25.0 * 25.0);
                if blocked_excl {
                    cx += 14.0;
                    continue;
                }
                let mut num = 0.0;
                let mut den = 0.0;
                let mut null_e = 0.0;
                let mut inward = 0usize;
                let mut outward = 0usize;
                for &(sx, sy, ax, ay) in &ctx.res_samples {
                    let dx = cx - sx;
                    if dx.abs() > 145.0 {
                        continue;
                    }
                    let dy = cy - sy;
                    if dy.abs() > 145.0 {
                        continue;
                    }
                    let d2 = dx * dx + dy * dy;
                    if d2 > 145.0 * 145.0 || d2 < 21.0 * 21.0 {
                        continue;
                    }
                    let d = d2.sqrt();
                    let a2 = ax * ax + ay * ay;
                    let amag = a2.sqrt();
                    let dot = ax * dx + ay * dy;
                    let cos_a = if amag > 1e-6 { dot / (amag * d) } else { 0.0 };
                    if amag >= 0.10 {
                        if cos_a >= 0.68 {
                            inward += 1;
                        } else if cos_a <= -0.20 {
                            outward += 1;
                        }
                    }
                    let inv_d3 = 1.0 / (d2 * d);
                    num += dot * inv_d3;
                    den += 1.0 / (d2 * d2);
                    null_e += a2;
                }
                if inward < 3 || inward <= outward * 2 || den <= 1e-12 || null_e < 0.08 {
                    cx += 14.0;
                    continue;
                }
                let m_est = num / den;
                if !(720.0..=6700.0).contains(&m_est) {
                    cx += 14.0;
                    continue;
                }
                let r_est = (10.0 * m_est).cbrt().clamp(20.0, 40.0);
                let mut clear_sq = 42.0 * 42.0;
                for &(fx, fy) in &ctx.free_pts {
                    let dx = cx - fx;
                    if dx.abs() > 42.0 {
                        continue;
                    }
                    let dy = cy - fy;
                    if dy.abs() > 42.0 {
                        continue;
                    }
                    let d2 = dx * dx + dy * dy;
                    if d2 < clear_sq {
                        clear_sq = d2;
                    }
                }
                if clear_sq < (r_est - 8.0).max(12.0).powi(2) {
                    cx += 14.0;
                    continue;
                }
                let excl_hit = ctx.exclusions.iter().any(|p| {
                    let md = r_est + 4.0;
                    (cx - p.x).powi(2) + (cy - p.y).powi(2) < md * md
                });
                if excl_hit {
                    cx += 14.0;
                    continue;
                }
                let m_fit = r_est.powi(3) * 0.1;
                let mut fit_e = 0.0;
                for &(sx, sy, ax, ay) in &ctx.res_samples {
                    let dx = cx - sx;
                    if dx.abs() > 145.0 {
                        continue;
                    }
                    let dy = cy - sy;
                    if dy.abs() > 145.0 {
                        continue;
                    }
                    let d2 = dx * dx + dy * dy;
                    if d2 > 145.0 * 145.0 || d2 < 21.0 * 21.0 {
                        continue;
                    }
                    let f = m_fit / (d2 * d2.sqrt());
                    let ex = ax - dx * f;
                    let ey = ay - dy * f;
                    fit_e += ex * ex + ey * ey;
                }
                let reduction = (null_e - fit_e) / null_e;
                if reduction >= 0.55 && (null_e - fit_e) >= 0.08 {
                    let score = (null_e - fit_e) * reduction;
                    row_cands.push((score, cx, cy, r_est));
                }
                    cx += 14.0;
            }
            row_cands
        });

        let mut best: Vec<(f64, f64, f64, f64)> = Vec::new();
        for cands in row_hits {
            for (score, cx, cy, r_est) in cands {
                let mut replaced = false;
                for item in &mut best {
                    if (cx - item.1).powi(2) + (cy - item.2).powi(2) < 42.0 * 42.0 {
                        if score > item.0 {
                            *item = (score, cx, cy, r_est);
                        }
                        replaced = true;
                        break;
                    }
                }
                if !replaced {
                    if best.len() < 6 {
                        best.push((score, cx, cy, r_est));
                    } else if let Some((w_idx, w_val)) = best
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1 .0.partial_cmp(&b.1 .0).unwrap_or(std::cmp::Ordering::Equal))
                    {
                        if score > w_val.0 {
                            best[w_idx] = (score, cx, cy, r_est);
                        }
                    }
                }
            }
        }
        best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut added = false;
        for (_, cx, cy, est_r) in best {
            if self.impact_clusters.len() >= 24 {
                break;
            }
            let est_r = est_r.clamp(20.0, 40.0);
            if self.impact_clusters.iter().any(|cl| {
                (cx - cl.center_x).hypot(cy - cl.center_y) < cl.radius + est_r - 1.0
            }) {
                continue;
            }
            let mut cand = ImpactCluster {
                center_x: cx,
                center_y: cy,
                radius: est_r,
                mass: est_r.powi(3) / 10.0,
                contacts: Vec::new(),
                pre_points: Vec::new(),
                normals: Vec::new(),
                hits: 1,
            };
            self.refit_cluster_with_exclude(&mut cand, &[], true);
            if !Self::cluster_fit_valid(&cand)
                || !self.cluster_separated_from_others(&cand, &[])
            {
                continue;
            }
            if exclusions.iter().any(|p| {
                (cand.center_x - p.x).hypot(cand.center_y - p.y)
                    < cand.radius + PLANET_PLAYER_CLEARANCE
            }) {
                continue;
            }
            let local = self.local_residual_samples(cand.center_x, cand.center_y, &[], 155.0);
            if local.len() < 3 {
                continue;
            }
            let null_loss = local
                .iter()
                .map(|&(_, _, rax, ray)| {
                    let r2 = rax * rax + ray * ray;
                    (r2 / (0.08 + r2)).min(0.35)
                })
                .sum::<f64>()
                / local.len() as f64;
            let fit_loss = self.gravity_fit_loss(cand.center_x, cand.center_y, cand.radius, &local);
            if fit_loss < null_loss * 0.65 {
                let cx_i = cand.center_x;
                let cy_i = cand.center_y;
                self.impact_clusters.push(cand);
                self.invalidate_cache_around(cx_i, cy_i);
                added = true;
            }
        }
        added
    }

    pub fn observe_path(
        &mut self,
        path: &[Point],
        player_positions: &[Point],
        angle: Option<f64>,
        speed: Option<f64>,
        possible_player_hit: bool,
    ) -> usize {
        self.observe_path_impl(
            path,
            player_positions,
            angle,
            speed,
            possible_player_hit,
            true,
            true,
        )
    }

    pub fn observe_path_with_primary(
        &mut self,
        path: &[Point],
        player_positions: &[Point],
        angle: Option<f64>,
        speed: Option<f64>,
        possible_player_hit: bool,
        is_primary: bool,
    ) -> usize {
        self.observe_path_impl(
            path,
            player_positions,
            angle,
            speed,
            possible_player_hit,
            is_primary,
            false,
        )
    }

    fn observe_path_impl(
        &mut self,
        path: &[Point],
        player_positions: &[Point],
        angle: Option<f64>,
        speed: Option<f64>,
        possible_player_hit: bool,
        is_primary: bool,
        legacy_fit_cadence: bool,
    ) -> usize {
        if !path.iter().all(|point| point.x.is_finite() && point.y.is_finite())
            || angle.is_some_and(|value| !value.is_finite())
            || speed.is_some_and(|value| !value.is_finite())
        {
            return 0;
        }
        let before = self.samples;
        let previous_clusters: Vec<(f64, f64, f64, f64)> = self
            .impact_clusters
            .iter()
            .map(|cluster| (cluster.center_x, cluster.center_y, cluster.radius, cluster.mass))
            .collect();
        let previous_cluster_len = previous_clusters.len();
        let path_id = self.paths_seen;
        let adaptive_path_id = if path.len() >= 4 && path.iter().all(|point| point.is_finite()) {
            path_id
        } else {
            usize::MAX
        };
        self.paths_seen += 1;
        self.cached_snapshot = None;
        let mut accepted_primary_advanced = false;

        if let (Some(ang), Some(spd)) = (angle, speed) {
            if path.len() >= 2 && path.len() < 1999 {
                if is_primary {
                    self.primary_traces_seen += 1;
                    accepted_primary_advanced = true;
                }
                self.trajectory_observations.push(TrajectoryObservation {
                    path: path.to_vec(),
                    angle: ang,
                    speed: spd,
                    terminal_sample: true,
                });
                retain_diverse_trajectory_observations(&mut self.trajectory_observations);
            }
        } else if angle.is_none() && speed.is_none() && path.len() >= 10 && path.len() < 1999 {
            let first_five = &path[..5];
            let smooth = first_five.iter().all(|point| point.is_finite())
                && (1..4).all(|i| {
                    let previous = first_five[i - 1];
                    let current = first_five[i];
                    let following = first_five[i + 1];
                    let ax = following.x - 2.0 * current.x + previous.x;
                    let ay = following.y - 2.0 * current.y + previous.y;
                    ax.hypot(ay) <= MAX_ACCELERATION
                });
            if smooth {
                let vx = (8.0 * (path[3].x - path[1].x) - (path[4].x - path[0].x)) / 12.0;
                let vy = (8.0 * (path[3].y - path[1].y) - (path[4].y - path[0].y)) / 12.0;
                let spd = vx.hypot(vy);
                if spd.is_finite() && (1.0..=15.0).contains(&spd) {
                    if is_primary {
                        self.primary_traces_seen += 1;
                        accepted_primary_advanced = true;
                    }
                    let ang = (-vy).atan2(vx).to_degrees().rem_euclid(360.0);
                    self.trajectory_observations.push(TrajectoryObservation {
                        path: path[2..].to_vec(),
                        angle: ang,
                        speed: spd,
                        terminal_sample: true,
                    });
                    retain_diverse_trajectory_observations(&mut self.trajectory_observations);
                }
            }
        }
        if path.len() >= 2 {
            for pt in &path[..path.len() - 1] {
                self.record_free_point(pt.x, pt.y);
            }
        }

        let mut touched_cells = HashSet::new();
        if angle.is_some() && speed.is_some() && path.len() == 2 {
            self.dropped += 1;
        } else if let (Some(ang), Some(spd)) = (angle, speed) {
            if path.len() >= 3 {
                let rad = ang.to_radians();
                let vx0 = spd * rad.cos();
                let vy0 = -spd * rad.sin();
                let ax0 = 2.0 * (path[1].x - path[0].x - vx0);
                let ay0 = 2.0 * (path[1].y - path[0].y - vy0);
                if ax0.hypot(ay0) <= MAX_ACCELERATION {
                    let cell_key = (
                        (path[0].x / CELL_SIZE).floor() as i32,
                        (path[0].y / CELL_SIZE).floor() as i32,
                    );
                    let cell = self.cells.entry(cell_key).or_default();
                    cell.add(path[0], Point::new(ax0, ay0), adaptive_path_id);
                    cell.path_ids.insert(path_id);
                    self.samples += 1;
                    touched_cells.insert(cell_key);
                } else {
                    self.dropped += 1;
                }
            }
        }

        if path.len() >= 4 {
            for i in 1..(path.len() - 2) {
                let previous = path[i - 1];
                let current = path[i];
                let following = path[i + 1];
                let ax = following.x - 2.0 * current.x + previous.x;
                let ay = following.y - 2.0 * current.y + previous.y;
                if !(ax.hypot(ay) <= MAX_ACCELERATION) {
                    self.dropped += 1;
                    continue;
                }
                let cell_key = (
                    (current.x / CELL_SIZE).floor() as i32,
                    (current.y / CELL_SIZE).floor() as i32,
                );
                let adaptive_sample_path_id = if adaptive_path_id != usize::MAX
                    && current.is_finite()
                    && ax.is_finite()
                    && ay.is_finite()
                {
                    path_id
                } else {
                    usize::MAX
                };
                let cell = self.cells.entry(cell_key).or_default();
                cell.add(current, Point::new(ax, ay), adaptive_sample_path_id);
                cell.path_ids.insert(path_id);
                self.samples += 1;
                touched_cells.insert(cell_key);
            }
        }

        let mut cluster_changed = false;
        if !possible_player_hit
            && (path.len() >= 3 || (path.len() == 2 && angle.is_some() && speed.is_some()))
            && path.len() < 1999
        {
            let end = path[path.len() - 1];
            if (0.0..=BATTLEFIELD_W).contains(&end.x) && (0.0..=BATTLEFIELD_H).contains(&end.y) {
                let far_from_players = player_positions
                    .iter()
                    .all(|p| (end.x - p.x).hypot(end.y - p.y) > 8.0);
                if far_from_players {
                    let mut pre = path[path.len() - 2];
                    if (end.x - pre.x).hypot(end.y - pre.y) < 0.5 && path.len() >= 3 {
                        pre = path[path.len() - 3];
                    }
                    let dx = end.x - pre.x;
                    let dy = end.y - pre.y;
                    let dmag = dx.hypot(dy);
                    let (vux, vuy) = if dmag > 1e-6 {
                        (dx / dmag, dy / dmag)
                    } else if let (Some(ang), Some(_)) = (angle, speed) {
                        let r = ang.to_radians();
                        (r.cos(), -r.sin())
                    } else {
                        (1.0, 0.0)
                    };
                    let mut ux = vux;
                    let mut uy = vuy;
                    let mut est_r = 28.0;
                    let mut est_cx = end.x + est_r * ux;
                    let mut est_cy = end.y + est_r * uy;
                    if path.len() >= 4 {
                        let p0 = path[path.len() - 4];
                        let p1 = path[path.len() - 3];
                        let p2 = path[path.len() - 2];
                        let mut ax = p2.x - 2.0 * p1.x + p0.x;
                        let mut ay = p2.y - 2.0 * p1.y + p0.y;
                        for other_c in &self.impact_clusters {
                            if (end.x - other_c.center_x).hypot(end.y - other_c.center_y)
                                > other_c.radius + 35.0
                            {
                                let odx = other_c.center_x - p1.x;
                                let ody = other_c.center_y - p1.y;
                                let od_sq = odx * odx + ody * ody;
                                if od_sq > other_c.radius * other_c.radius {
                                    let od = od_sq.sqrt();
                                    let oa = other_c.mass / (od_sq * od);
                                    ax -= odx * oa;
                                    ay -= ody * oa;
                                }
                            }
                        }
                        let amag = ax.hypot(ay);
                        if amag > 0.06 && amag <= MAX_ACCELERATION {
                            let uax = ax / amag;
                            let uay = ay / amag;
                            let mut best_ray_loss = f64::INFINITY;
                            let mut solved: Option<(f64, f64, f64)> = None;
                            for s_int in (18..95).step_by(2) {
                                let s = s_int as f64;
                                let cx = p1.x + s * uax;
                                let cy = p1.y + s * uay;
                                let r = (cx - end.x).hypot(cy - end.y);
                                if !(18.0..=42.0).contains(&r) {
                                    continue;
                                }
                                if (cx - p2.x).hypot(cy - p2.y) <= r - 0.5 {
                                    continue;
                                }
                                let r_c = r.clamp(20.0, 40.0);
                                let a_pred = r_c.powi(3) / (10.0 * s * s);
                                let clear_r = self.max_clear_radius(cx, cy);
                                let mut loss = (a_pred - amag).abs() / amag;
                                if clear_r < r_c - 1.0 {
                                    loss += 5.0 * (r_c - 1.0 - clear_r);
                                }
                                if loss < best_ray_loss {
                                    best_ray_loss = loss;
                                    solved = Some((cx, cy, r_c));
                                }
                            }
                            if let Some((cx, cy, r_c)) = solved {
                                est_cx = cx;
                                est_cy = cy;
                                est_r = r_c;
                                let ndx = est_cx - end.x;
                                let ndy = est_cy - end.y;
                                let nmag = ndx.hypot(ndy);
                                if nmag > 1e-6 {
                                    ux = ndx / nmag;
                                    uy = ndy / nmag;
                                }
                            }
                        }
                    }

                    let mut matched_idx: Option<usize> = None;
                    let mut best_match_dist = f64::INFINITY;
                    for (idx, cluster) in self.impact_clusters.iter().enumerate() {
                        let dist_to_center =
                            (est_cx - cluster.center_x).hypot(est_cy - cluster.center_y);
                        let dist_from_contact =
                            (end.x - cluster.center_x).hypot(end.y - cluster.center_y);
                        let dist_pre = (pre.x - cluster.center_x).hypot(pre.y - cluster.center_y);
                        if dist_pre < dist_from_contact - 1.5 {
                            continue;
                        }
                        if (cluster.center_x - end.x) * vux + (cluster.center_y - end.y) * vuy
                            < -4.0
                        {
                            continue;
                        }
                        let tail = &cluster.contacts[cluster.contacts.len().saturating_sub(16)..];
                        if tail
                            .iter()
                            .any(|c_pt| (end.x - c_pt.x).powi(2) + (end.y - c_pt.y).powi(2) > 6642.0)
                        {
                            continue;
                        }
                        let cand_match = if cluster.contacts.len() >= 3 {
                            ((dist_from_contact - cluster.radius).abs() <= 6.5
                                && (cluster.center_x - end.x) * ux
                                    + (cluster.center_y - end.y) * uy
                                    >= 0.25 * dist_from_contact)
                                || ((dist_from_contact - cluster.radius).abs() <= 8.5
                                    && dist_to_center <= 36.0)
                        } else {
                            dist_to_center <= 38.0
                                || (dist_from_contact <= cluster.radius + 12.0
                                    && dist_to_center <= 48.0)
                        };
                        if cand_match && dist_to_center < best_match_dist {
                            if cluster.contacts.len() >= 8
                                && (dist_from_contact - cluster.radius).abs() <= 3.0
                            {
                                best_match_dist = dist_to_center;
                                matched_idx = Some(idx);
                            } else {
                                let mut trial = cluster.clone();
                                trial.contacts.push(end);
                                trial.pre_points.push(pre);
                                trial.normals.push((ux, uy));
                                trial.hits += 1;
                                let excl = [cluster as *const ImpactCluster];
                                self.refit_cluster_with_exclude(&mut trial, &excl, false);
                                if Self::cluster_fit_valid(&trial) {
                                    best_match_dist = dist_to_center;
                                    matched_idx = Some(idx);
                                }
                            }
                        }
                    }

                    if let Some(m_idx) = matched_idx {
                        let cl = &mut self.impact_clusters[m_idx];
                        cl.hits += 1;
                        cl.contacts.push(end);
                        cl.pre_points.push(pre);
                        cl.normals.push((ux, uy));
                        let need_refit = cl.contacts.len() <= 10 || cl.hits.is_multiple_of(4);
                        let cl_x = cl.center_x;
                        let cl_y = cl.center_y;
                        if need_refit {
                            let mut clone_cl = self.impact_clusters[m_idx].clone();
                            let excl = [&self.impact_clusters[m_idx] as *const ImpactCluster];
                            self.refit_cluster_with_exclude(&mut clone_cl, &excl, true);
                            let cx_new = clone_cl.center_x;
                            let cy_new = clone_cl.center_y;
                            self.impact_clusters[m_idx] = clone_cl;
                            self.merge_overlapping_clusters();
                            self.invalidate_cache_around(cx_new, cy_new);
                        } else {
                            self.invalidate_cache_around(cl_x, cl_y);
                        }
                        cluster_changed = true;
                    } else {
                        let mut new_cluster = ImpactCluster {
                            center_x: est_cx,
                            center_y: est_cy,
                            radius: est_r,
                            mass: est_r.powi(3) / 10.0,
                            contacts: vec![end],
                            pre_points: vec![pre],
                            normals: vec![(ux, uy)],
                            hits: 1,
                        };
                        self.refit_cluster_with_exclude(&mut new_cluster, &[], true);
                        let ncx = new_cluster.center_x;
                        let ncy = new_cluster.center_y;
                        self.impact_clusters.push(new_cluster);
                        self.merge_overlapping_clusters();
                        if self.impact_clusters.len() > 32 {
                            if let Some((weak_idx, _)) =
                                self.impact_clusters.iter().enumerate().min_by_key(|(_, c)| {
                                    (c.hits > 0, c.hits, c.contacts.len())
                                })
                            {
                                self.impact_clusters.remove(weak_idx);
                            }
                        }
                        self.invalidate_cache_around(ncx, ncy);
                        cluster_changed = true;
                    }
                }
            }
        }

        // 4. Triangulate non-impacted planets from high-curvature slingshot periapsis peaks
        if path.len() >= 8 && self.impact_clusters.len() < 24 {
            let mut res_accs: Vec<(f64, f64, f64, f64, f64)> =
                Vec::with_capacity(path.len().saturating_sub(3));
            for i in 1..(path.len() - 2) {
                let previous = path[i - 1];
                let current = path[i];
                let following = path[i + 1];
                let mut rax = following.x - 2.0 * current.x + previous.x;
                let mut ray = following.y - 2.0 * current.y + previous.y;
                if !(rax.abs() <= MAX_ACCELERATION) || !(ray.abs() <= MAX_ACCELERATION) {
                    res_accs.push((current.x, current.y, 0.0, 0.0, 0.0));
                    continue;
                }
                for cl in &self.impact_clusters {
                    let cdx = cl.center_x - current.x;
                    let cdy = cl.center_y - current.y;
                    let cd_sq = cdx * cdx + cdy * cdy;
                    if cd_sq > cl.radius * cl.radius {
                        let cd = cd_sq.sqrt();
                        let ca = cl.mass / (cd_sq * cd);
                        rax -= cdx * ca;
                        ray -= cdy * ca;
                    }
                }
                let rmag = rax.hypot(ray);
                res_accs.push((current.x, current.y, rax, ray, rmag));
            }
            if res_accs.len() >= 5 {
                for idx in 2..(res_accs.len() - 2) {
                    let (x0, y0, ax0, ay0, m0) = res_accs[idx];
                    if m0 < 0.18 || m0 < res_accs[idx - 1].4 || m0 < res_accs[idx + 1].4 {
                        continue;
                    }
                    for k in [2usize, 3, 1, 4] {
                        if idx < k || idx + k >= res_accs.len() {
                            continue;
                        }
                        let (x1, y1, ax1, ay1, m1) = res_accs[idx - k];
                        let (x2, y2, ax2, ay2, m2) = res_accs[idx + k];
                        if m1 < 0.08 || m2 < 0.08 {
                            continue;
                        }
                        let u1x = ax1 / m1;
                        let u1y = ay1 / m1;
                        let u2x = ax2 / m2;
                        let u2y = ay2 / m2;
                        let denom = u1x * u2y - u1y * u2x;
                        if denom.abs() < 0.16 {
                            continue;
                        }
                        let ox_d = x2 - x1;
                        let oy_d = y2 - y1;
                        let s1 = (ox_d * u2y - oy_d * u2x) / denom;
                        let s2 = (ox_d * u1y - oy_d * u1x) / denom;
                        if !((18.0..=150.0).contains(&s1) && (18.0..=150.0).contains(&s2)) {
                            continue;
                        }
                        let cx = x1 + s1 * u1x;
                        let cy = y1 + s1 * u1y;
                        if !((20.0..=1865.0).contains(&cx) && (20.0..=1040.0).contains(&cy)) {
                            continue;
                        }
                        let pdx = cx - x0;
                        let pdy = cy - y0;
                        let d_peak = pdx.hypot(pdy);
                        if !(18.0..=140.0).contains(&d_peak) {
                            continue;
                        }
                        if (pdx * ax0 + pdy * ay0) / (d_peak * m0) < 0.88 {
                            continue;
                        }
                        let est_m = m0 * d_peak * d_peak;
                        if !(600.0..=7200.0).contains(&est_m) {
                            continue;
                        }
                        let est_r = (10.0 * est_m).cbrt().clamp(20.0, 40.0);
                        let clear_r = self.max_clear_radius(cx, cy);
                        if clear_r < 20.0 || est_r > d_peak - 1.5 {
                            continue;
                        }
                        if player_positions.iter().any(|p| {
                            (cx - p.x).hypot(cy - p.y) < est_r + PLANET_PLAYER_CLEARANCE
                        }) {
                            continue;
                        }
                        let mut flyby_matched = false;
                        for cl in &mut self.impact_clusters {
                            let dist_cl = (cx - cl.center_x).hypot(cy - cl.center_y);
                            if dist_cl < cl.radius + est_r - 2.0 {
                                flyby_matched = true;
                                if cl.contacts.is_empty() && dist_cl <= 28.0 {
                                    let w = 1.0 / (cl.hits as f64 + 1.0);
                                    cl.center_x = (1.0 - w) * cl.center_x + w * cx;
                                    cl.center_y = (1.0 - w) * cl.center_y + w * cy;
                                    cl.radius =
                                        ((1.0 - w) * cl.radius + w * est_r).clamp(20.0, 40.0);
                                    cl.mass = cl.radius.powi(3) / 10.0;
                                    cl.hits += 1;
                                    cluster_changed = true;
                                }
                                break;
                            }
                        }
                        if !flyby_matched && self.impact_clusters.len() < 28 {
                            let mut flyby_cl = ImpactCluster {
                                center_x: cx,
                                center_y: cy,
                                radius: est_r,
                                mass: est_r.powi(3) / 10.0,
                                contacts: Vec::new(),
                                pre_points: Vec::new(),
                                normals: Vec::new(),
                                hits: 1,
                            };
                            self.refit_cluster_with_exclude(&mut flyby_cl, &[], true);
                            let fcx = flyby_cl.center_x;
                            let fcy = flyby_cl.center_y;
                            self.impact_clusters.push(flyby_cl);
                            self.invalidate_cache_around(fcx, fcy);
                            cluster_changed = true;
                        }
                        break;
                    }
                }
            }
        }

        if !self.impact_clusters.is_empty() {
            let before_len = self.impact_clusters.len();
            let drained = std::mem::take(&mut self.impact_clusters);
            let mut kept = Vec::with_capacity(before_len);
            for cl in drained {
                if !cl.contacts.is_empty() || self.max_clear_radius(cl.center_x, cl.center_y) >= 19.5
                {
                    kept.push(cl);
                }
            }
            self.impact_clusters = kept;
            if self.impact_clusters.len() != before_len {
                cluster_changed = true;
            }
            if !self.impact_clusters.is_empty() {
                let rr_idx = self.paths_seen % self.impact_clusters.len();
                let old_sig = (
                    (self.impact_clusters[rr_idx].center_x * 10.0).round() as i64,
                    (self.impact_clusters[rr_idx].center_y * 10.0).round() as i64,
                    (self.impact_clusters[rr_idx].radius * 10.0).round() as i64,
                );
                let mut rr_cl = self.impact_clusters[rr_idx].clone();
                let excl = [&self.impact_clusters[rr_idx] as *const ImpactCluster];
                self.refit_cluster_with_exclude(&mut rr_cl, &excl, true);
                let mut popped = false;
                if rr_cl.contacts.is_empty() {
                    let local = self.local_residual_samples(
                        rr_cl.center_x,
                        rr_cl.center_y,
                        &excl,
                        155.0,
                    );
                    if local.len() >= 2 {
                        let null_loss = local
                            .iter()
                            .map(|&(_, _, rax, ray)| {
                                let r2 = rax * rax + ray * ray;
                                (r2 / (0.08 + r2)).min(0.35)
                            })
                            .sum::<f64>()
                            / local.len() as f64;
                        let fit_loss =
                            self.gravity_fit_loss(rr_cl.center_x, rr_cl.center_y, rr_cl.radius, &local);
                        if fit_loss >= null_loss * 0.78 {
                            let preserve = if self.trajectory_observations.len() >= 6
                                && self.impact_clusters.len() >= 2
                            {
                                let current_fits: Vec<PlanetFit> = self
                                    .impact_clusters
                                    .iter()
                                    .map(|cluster| PlanetFit {
                                        x: cluster.center_x,
                                        y: cluster.center_y,
                                        radius: cluster.radius,
                                        mass: cluster.mass,
                                    })
                                    .collect();
                                removal_preserves_local_trajectory_loss(
                                    &self.trajectory_observations,
                                    &current_fits,
                                    rr_idx,
                                )
                            } else {
                                true
                            };
                            if preserve {
                                self.impact_clusters.remove(rr_idx);
                                cluster_changed = true;
                                popped = true;
                            }
                        }
                    }
                }
                if !popped {
                    let new_sig = (
                        (rr_cl.center_x * 10.0).round() as i64,
                        (rr_cl.center_y * 10.0).round() as i64,
                        (rr_cl.radius * 10.0).round() as i64,
                    );
                    self.impact_clusters[rr_idx] = rr_cl;
                    if new_sig != old_sig {
                        cluster_changed = true;
                    }
                }
                if cluster_changed {
                    self.merge_overlapping_clusters();
                }
            }
        }

        if self.paths_seen >= 3
            && self.impact_clusters.len() < 24
            && ((self.paths_seen <= 24 && self.paths_seen.is_multiple_of(3))
                || ((25..=48).contains(&self.paths_seen) && self.paths_seen.is_multiple_of(6))
                || (self.paths_seen > 48 && self.paths_seen.is_multiple_of(15)))
            && self.discover_matched_filter_planets(player_positions)
        {
            self.merge_overlapping_clusters();
            cluster_changed = true;
        }

        if !self.impact_clusters.is_empty()
            && ((cluster_changed && (self.paths_seen <= 20 || self.paths_seen.is_multiple_of(3)))
                || ((self.impact_clusters.len() < 24 || self.primary_traces_seen < 12)
                    && self.paths_seen.is_multiple_of(8)))
            && self.joint_optimize_clusters(player_positions)
        {
            self.merge_overlapping_clusters();
            cluster_changed = true;
        }

        if !self.impact_clusters.is_empty()
            && self.trajectory_observations.len() >= 3
            && if legacy_fit_cadence {
                fit_cadence_due(self.paths_seen)
            } else {
                primary_fit_due(accepted_primary_advanced, self.primary_traces_seen)
            }
        {
            let initial: Vec<PlanetFit> = self
                .impact_clusters
                .iter()
                .map(|c| PlanetFit {
                    x: c.center_x,
                    y: c.center_y,
                    radius: c.radius,
                    mass: c.mass,
                })
                .collect();
            let contacts: Vec<Vec<Point>> = self
                .impact_clusters
                .iter()
                .map(|cluster| cluster.contacts.clone())
                .collect();
            let fitted = fit_planets_with_contacts_and_coupled(
                &self.trajectory_observations,
                &initial,
                &contacts,
                self.runtime_config().experiment_coupled_fit,
            );
            if fitted.final_loss < fitted.initial_loss {
                let candidate_clusters: Vec<ImpactCluster> = fitted
                    .planets
                    .iter()
                    .zip(self.impact_clusters.iter())
                    .map(|(planet, previous)| ImpactCluster {
                        center_x: planet.x,
                        center_y: planet.y,
                        radius: planet.radius,
                        mass: planet.mass,
                        contacts: previous.contacts.clone(),
                        pre_points: previous.pre_points.clone(),
                        normals: previous.normals.clone(),
                        hits: previous.hits,
                    })
                    .collect();
                let candidate_regions: Vec<PlanetRegion> = candidate_clusters
                    .iter()
                    .map(|cluster| PlanetRegion {
                        x: cluster.center_x,
                        y: cluster.center_y,
                        supporting_paths: cluster.hits,
                        ray_intersections: cluster.hits * 2,
                        near_spawn: false,
                        mass: cluster.mass,
                        radius: cluster.radius,
                        contacts: cluster.contacts.clone(),
                        hits: cluster.hits,
                    })
                    .collect();
                let filtered_regions = self.filter_planet_geometry(candidate_regions.clone());
                let filtered_planets: Vec<PlanetFit> = filtered_regions
                    .iter()
                    .map(|region| PlanetFit {
                        x: region.x,
                        y: region.y,
                        radius: region.radius,
                        mass: region.mass,
                    })
                    .collect();
                let filtering_changed = filtered_planets.len() != fitted.planets.len()
                    || fitted.planets.iter().any(|planet| {
                        !filtered_planets.iter().any(|filtered| {
                            (planet.x - filtered.x).abs() <= 1e-9
                                && (planet.y - filtered.y).abs() <= 1e-9
                                && (planet.radius - filtered.radius).abs() <= 1e-9
                        })
                    });
                let filter_accepted = !filtering_changed
                    || holdout_accepts_planets(
                        &self.trajectory_observations,
                        &initial,
                        &filtered_planets,
                        fitted.final_loss < fitted.initial_loss * 0.98,
                    );
                if filter_accepted && !filtered_regions.is_empty() {
                    let installed: Vec<ImpactCluster> = if filtering_changed {
                        filtered_regions
                            .iter()
                            .map(|region| {
                                let source_idx = candidate_regions
                                    .iter()
                                    .enumerate()
                                    .min_by(|(_, left), (_, right)| {
                                        (left.x - region.x)
                                            .hypot(left.y - region.y)
                                            .total_cmp(
                                                &(right.x - region.x)
                                                    .hypot(right.y - region.y),
                                            )
                                    })
                                    .map(|(idx, _)| idx)
                                    .unwrap_or(0);
                                let mut cluster = candidate_clusters[source_idx].clone();
                                cluster.center_x = region.x;
                                cluster.center_y = region.y;
                                cluster.radius = region.radius;
                                cluster.mass = region.mass;
                                cluster
                            })
                            .collect()
                    } else {
                        candidate_clusters.clone()
                    };
                    let fitted_changed = installed.len() != self.impact_clusters.len()
                        || installed
                            .iter()
                            .zip(&self.impact_clusters)
                            .any(|(new, old)| {
                                new.center_x != old.center_x
                                    || new.center_y != old.center_y
                                    || new.radius != old.radius
                                    || new.mass != old.mass
                            });
                    if fitted_changed {
                        self.impact_clusters = installed;
                        self.merge_overlapping_clusters();
                        self.acceleration_cache.clear();
                        self.residual_cache.clear();
                        self.residual_cells.clear();
                        cluster_changed = true;
                    }
                }
            }
        }

        let material_cluster_change = self.impact_clusters.len() != previous_cluster_len
            || self.impact_clusters.iter().zip(&previous_clusters).any(|(cluster, old)| {
                (cluster.center_x - old.0).abs() >= 0.03
                    || (cluster.center_y - old.1).abs() >= 0.03
                    || (cluster.radius - old.2).abs() >= 0.03
                    || (cluster.mass - old.3).abs() >= 0.0015 * old.3.abs().max(1.0)
            });
        let should_bump = if self.impact_clusters.len() < 24 {
            cluster_changed || self.paths_seen <= 16 || self.paths_seen.is_multiple_of(4)
        } else {
            material_cluster_change
        };
        if should_bump {
            self.cached_planets = None;
            self.bump_planet_version();
        }
        if !touched_cells.is_empty()
            && (!self.acceleration_cache.is_empty()
                || !self.residual_cache.is_empty()
                || !self.residual_cells.is_empty())
        {
            let ratio = CELL_SIZE / RESIDUAL_GRID;
            for (cx, cy) in touched_cells {
                self.residual_cells.remove(&(cx, cy));
                let min_kx = ((cx - 2) as f64 * ratio).floor() as i32;
                let max_kx = ((cx + 3) as f64 * ratio).ceil() as i32;
                let min_ky = ((cy - 2) as f64 * ratio).floor() as i32;
                let max_ky = ((cy + 3) as f64 * ratio).ceil() as i32;
                for kx in min_kx..=max_kx {
                    for ky in min_ky..=max_ky {
                        self.acceleration_cache.remove(&(kx, ky));
                        self.residual_cache.remove(&(kx, ky));
                    }
                }
            }
        }

        self.samples - before
    }

    pub fn clear(&mut self) {
        self.cache_hits = 0;
        self.cache_misses = 0;
        self.cells.clear();
        self.samples = 0;
        self.paths_seen = 0;
        self.primary_traces_seen = 0;
        self.dropped = 0;
        self.acceleration_cache.clear();
        self.residual_cache.clear();
        self.residual_cells.clear();
        self.impact_clusters.clear();
        self.free_space.clear();
        self.cached_planets = None;
        self.cached_planet_tuple = None;
        self.cached_residuals_list = None;
        self.cached_residuals_samples = -1;
        self.cached_residuals_version = -1;
        self.trajectory_observations.clear();
        self.cached_snapshot = None;
        self.bump_planet_version();
    }

    fn bump_planet_version(&mut self) {
        self.planet_version += 1;
        self.acceleration_cache.clear();
        self.residual_cache.clear();
        self.residual_cells.clear();
        self.cached_residuals_list = None;
        self.cached_snapshot = None;
    }

    pub fn seed_known_planets(&mut self, planets: &[Planet]) {
        self.cached_planets = Some(
            planets
                .iter()
                .map(|p| PlanetRegion {
                    x: p.x,
                    y: p.y,
                    supporting_paths: 4,
                    ray_intersections: 6,
                    near_spawn: false,
                    mass: p.mass,
                    radius: p.radius,
                    contacts: Vec::new(),
                    hits: 2,
                })
                .collect(),
        );
        self.cached_planet_tuple = None;
        self.residual_cells.clear();
        self.acceleration_cache.clear();
        self.residual_cache.clear();
        self.bump_planet_version();
    }

    pub fn obstacles(
        &mut self,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<(f64, f64, f64)> {
        let exclusions = dedup_points(player_positions, spawn_points);
        let regions = self.planet_regions(player_positions, spawn_points);
        let acc_flag = self.runtime_config().hidden_accuracy;
        let mut result = Vec::new();
        for region in regions {
            let mut confidence = 1.0;
            if acc_flag && region.hits == 0 {
                confidence = (region.supporting_paths as f64 / 4.0)
                    .min(region.ray_intersections as f64 / 6.0)
                    .min(1.0);
                if confidence < 0.25 {
                    continue;
                }
            }
            let margin = if region.hits <= 1 {
                5.5
            } else if region.hits == 2 {
                3.5
            } else {
                2.2
            };
            let mut r_obs = (region.radius + margin) * confidence;
            let min_p_dist = exclusions
                .iter()
                .map(|p| (region.x - p.x).hypot(region.y - p.y))
                .fold(f64::INFINITY, f64::min);
            if min_p_dist < region.radius + PLANET_PLAYER_CLEARANCE {
                continue;
            }
            if min_p_dist < r_obs + 2.0 {
                r_obs = (region.radius * confidence).max(min_p_dist - 2.0);
            }
            result.push((region.x, region.y, r_obs));
        }
        result
    }

    pub fn planet_regions(
        &mut self,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<PlanetRegion> {
        if self.cached_planets.is_none() {
            self.refresh_planets();
        }
        self.filter_planet_regions(player_positions, spawn_points)
    }

    pub fn planet_regions_readonly(
        &self,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<PlanetRegion> {
        self.filter_planet_regions(player_positions, spawn_points)
    }

    fn filter_planet_regions(
        &self,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<PlanetRegion> {
        let base_regions = self
            .cached_planets
            .as_deref()
            .map(<[PlanetRegion]>::to_vec)
            .unwrap_or_else(|| self.compute_planets(self.impact_clusters.clone()).0);
        filter_planet_regions_from(
            base_regions,
            player_positions,
            spawn_points,
            self.runtime_config().handout_spawn_filter_enabled(),
        )
    }

    fn refresh_planets(&mut self) {
        let (regions, clusters) = self.compute_planets(self.impact_clusters.clone());
        self.impact_clusters = clusters;
        self.cached_planets = Some(regions);
        self.cached_snapshot = None;
    }

    fn compute_planets(
        &self,
        mut clusters: Vec<ImpactCluster>,
    ) -> (Vec<PlanetRegion>, Vec<ImpactCluster>) {
        let mut final_regions: Vec<PlanetRegion> = Vec::new();
        let mut cell_keys: Vec<(i32, i32)> = self.cells.keys().copied().collect();
        cell_keys.sort_unstable();

        let n_clusters = clusters.len();
        for c_idx in 0..n_clusters {
            let cl_x = clusters[c_idx].center_x;
            let cl_y = clusters[c_idx].center_y;
            let mut cl_r = clusters[c_idx].radius.clamp(20.0, 40.0);
            let cl_hits = clusters[c_idx].hits;
            let cl_contacts = clusters[c_idx].contacts.clone();

            let mut cell_masses: Vec<f64> = Vec::new();
            let mut supporting_paths: HashSet<usize> = HashSet::new();
            if cl_contacts.len() < 3 {
                for &ck in &cell_keys {
                    let sample = &self.cells[&ck];
                    let dx = cl_x - sample.center_x;
                    let dy = cl_y - sample.center_y;
                    let d = dx.hypot(dy);
                    if d > cl_r + 5.0 && d < 180.0 {
                        let mut sax = sample.mean_ax;
                        let mut say = sample.mean_ay;
                        for (o_idx, other) in clusters.iter().enumerate() {
                            if o_idx == c_idx {
                                continue;
                            }
                            let odx = other.center_x - sample.center_x;
                            let ody = other.center_y - sample.center_y;
                            let od_sq = odx * odx + ody * ody;
                            if od_sq > other.radius * other.radius {
                                let od = od_sq.sqrt();
                                let oa = other.mass / (od_sq * od);
                                sax -= odx * oa;
                                say -= ody * oa;
                            }
                        }
                        let amag = sax.hypot(say);
                        if amag >= 0.08 {
                            let cos_align = (sax * dx + say * dy) / (amag * d);
                            if cos_align >= 0.65 {
                                let m = amag * (d * d);
                                if (600.0..=7000.0).contains(&m) {
                                    cell_masses.push(m);
                                    supporting_paths.extend(sample.path_ids.iter().copied());
                                }
                            }
                        }
                    }
                }
            }
            if cl_contacts.is_empty() && self.max_clear_radius(cl_x, cl_y) < 19.5 {
                continue;
            }
            cl_r = cl_r.clamp(20.0, 40.0);
            let est_m = cl_r.powi(3) / 10.0;
            clusters[c_idx].radius = cl_r;
            clusters[c_idx].mass = est_m;
            final_regions.push(PlanetRegion {
                x: cl_x,
                y: cl_y,
                supporting_paths: cl_hits.max(supporting_paths.len()),
                ray_intersections: cl_hits * 2 + cell_masses.len(),
                near_spawn: false,
                mass: est_m,
                radius: cl_r,
                contacts: cl_contacts,
                hits: cl_hits,
            });
        }

        if final_regions.len() > 24 {
            final_regions.sort_by(|a, b| {
                (b.hits >= 2, b.hits, b.supporting_paths).cmp(&(
                    a.hits >= 2,
                    a.hits,
                    a.supporting_paths,
                ))
            });
            final_regions.truncate(24);
        }

        if final_regions.len() >= 24 {
            return (self.filter_planet_geometry(final_regions), clusters);
        }

        let mut sources: Vec<(Point, f64, f64, f64, &HashSet<usize>)> = Vec::new();
        for &ck in &cell_keys {
            let sample = &self.cells[&ck];
            if sample.cached_consistency < 0.60 {
                continue;
            }
            let mut rax = sample.mean_ax;
            let mut ray = sample.mean_ay;
            for cluster in &clusters {
                let cdx = cluster.center_x - sample.center_x;
                let cdy = cluster.center_y - sample.center_y;
                let cd_sq = cdx * cdx + cdy * cdy;
                if cd_sq > cluster.radius * cluster.radius {
                    let cd = cd_sq.sqrt();
                    let ca = cluster.mass / (cd_sq * cd);
                    rax -= cdx * ca;
                    ray -= cdy * ca;
                }
            }
            let magnitude = rax.hypot(ray);
            if magnitude < 0.16 {
                continue;
            }
            sources.push((
                sample.position(),
                rax / magnitude,
                ray / magnitude,
                magnitude,
                &sample.path_ids,
            ));
        }

        let mut votes: HashMap<(i32, i32), (HashSet<usize>, HashSet<(usize, usize)>, f64, f64)> =
            HashMap::new();
        for (source_index, &(point, dx, dy, _, path_ids)) in sources.iter().enumerate() {
            for &(other, ox, oy, _, other_paths) in &sources[(source_index + 1)..] {
                let union_len = path_ids.union(other_paths).count();
                if union_len < 2 {
                    continue;
                }
                let denominator = dx * oy - dy * ox;
                if denominator.abs() < 0.18 {
                    continue;
                }
                let offset_x = other.x - point.x;
                let offset_y = other.y - point.y;
                let distance = (offset_x * oy - offset_y * ox) / denominator;
                let other_distance = (offset_x * dy - offset_y * dx) / denominator;
                if !(distance > 15.0 && distance <= 190.0 && other_distance > 15.0 && other_distance <= 190.0) {
                    continue;
                }
                let x = point.x + distance * dx;
                let y = point.y + distance * dy;
                if !(20.0..=1865.0).contains(&x) || !(20.0..=1040.0).contains(&y) {
                    continue;
                }
                if self.max_clear_radius(x, y) < 22.0 {
                    continue;
                }
                if final_regions
                    .iter()
                    .any(|ex| (x - ex.x).hypot(y - ex.y) < ex.radius + 28.0)
                {
                    continue;
                }
                let region_key = (
                    (x / VOTE_BIN_SIZE).floor() as i32,
                    (y / VOTE_BIN_SIZE).floor() as i32,
                );
                let entry = votes.entry(region_key).or_default();
                entry.0.extend(path_ids.iter().copied());
                entry.0.extend(other_paths.iter().copied());
                let mut added_pair = false;
                for &pa in path_ids {
                    for &pb in other_paths {
                        if pa != pb {
                            let pair = (pa.min(pb), pa.max(pb));
                            if entry.1.insert(pair) {
                                added_pair = true;
                            }
                        }
                    }
                }
                if added_pair {
                    entry.2 += x;
                    entry.3 += y;
                }
            }
        }

        let mut candidates: Vec<PlanetRegion> = Vec::new();
        let mut vote_keys: Vec<(i32, i32)> = votes.keys().copied().collect();
        vote_keys.sort_unstable();
        for vk in vote_keys {
            let (paths, path_pairs, x_total, y_total) = &votes[&vk];
            let intersections = path_pairs.len();
            if paths.len() < 2 || intersections < 3 {
                continue;
            }
            let xc = x_total / intersections as f64;
            let yc = y_total / intersections as f64;
            let clear_r = self.max_clear_radius(xc, yc);
            if clear_r < 20.0 {
                continue;
            }
            let mut inward_masses = Vec::new();
            let mut outward_count = 0usize;
            for &(center, ux, uy, mag, _) in &sources {
                let dx = xc - center.x;
                let dy = yc - center.y;
                let d = dx.hypot(dy);
                if d > 20.0 && d < 170.0 {
                    let cos_align = (ux * dx + uy * dy) / d;
                    if cos_align >= 0.60 {
                        let m = mag * (d * d);
                        if (800.0..=6000.0).contains(&m) {
                            inward_masses.push(m);
                        }
                    } else if cos_align < -0.15 {
                        outward_count += 1;
                    }
                }
            }
            if inward_masses.len() < 2 || inward_masses.len() <= outward_count * 2 {
                continue;
            }
            inward_masses.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let est_m = inward_masses[inward_masses.len() / 2].clamp(800.0, 6000.0);
            let est_r = (10.0 * est_m).cbrt().clamp(20.0, 40.0);
            let est_m = est_r.powi(3) / 10.0;
            candidates.push(PlanetRegion {
                x: xc,
                y: yc,
                supporting_paths: paths.len(),
                ray_intersections: intersections,
                near_spawn: false,
                mass: est_m,
                radius: est_r,
                contacts: Vec::new(),
                hits: 0,
            });
        }

        candidates.sort_by(|a, b| {
            (b.supporting_paths, b.ray_intersections)
                .cmp(&(a.supporting_paths, a.ray_intersections))
        });
        for cand in candidates {
            if final_regions.iter().all(|existing| {
                (cand.x - existing.x).hypot(cand.y - existing.y)
                    >= cand.radius + existing.radius + if existing.hits >= 2 { 12.0 } else { 0.0 }
            }) {
                final_regions.push(cand);
                if final_regions.len() >= 24 {
                    break;
                }
            }
        }
        (self.filter_planet_geometry(final_regions), clusters)
    }

    fn filter_planet_geometry(&self, mut regions: Vec<PlanetRegion>) -> Vec<PlanetRegion> {
        regions.sort_by(|a, b| {
            (b.hits >= 2, b.hits, b.supporting_paths, b.ray_intersections)
                .cmp(&(a.hits >= 2, a.hits, a.supporting_paths, a.ray_intersections))
                .then_with(|| a.x.total_cmp(&b.x))
                .then_with(|| a.y.total_cmp(&b.y))
        });
        let mut accepted: Vec<PlanetRegion> = Vec::with_capacity(regions.len());
        for mut region in regions {
            if !region.x.is_finite()
                || !region.y.is_finite()
                || !region.radius.is_finite()
                || !region.mass.is_finite()
            {
                continue;
            }
            let clear_r = self.max_clear_radius(region.x, region.y);
            if clear_r < 20.0 {
                continue;
            }
            if clear_r < region.radius {
                let radius_delta = region.radius - clear_r;
                let allowed_delta = if region.contacts.is_empty() { 2.5 } else { 4.0 };
                if radius_delta > allowed_delta {
                    continue;
                }
                region.radius = clear_r.clamp(20.0, 40.0);
                region.mass = region.radius.powi(3) / 10.0;
            }
            if accepted.iter().all(|other| {
                (region.x - other.x).hypot(region.y - other.y) > region.radius + other.radius
            }) {
                accepted.push(region);
            }
        }
        accepted
    }

    fn filter_handout_spawn_regions(
        regions: Vec<PlanetRegion>,
        spawn_points: &[Point],
        enabled: bool,
    ) -> Vec<PlanetRegion> {
        if !enabled {
            return regions;
        }
        regions
            .into_iter()
            .filter(|region| {
                spawn_points.iter().all(|spawn| {
                    (region.x - spawn.x).hypot(region.y - spawn.y)
                        >= region.radius + PLANET_PLAYER_CLEARANCE
                })
            })
            .collect()
    }

    pub fn acceleration_at(&mut self, point: Point) -> (f64, f64, f64) {
        self.acceleration_at_xy(point.x, point.y)
    }

    pub fn acceleration_at_xy(&mut self, px: f64, py: f64) -> (f64, f64, f64) {
        let key = ((px * 0.05).floor() as i32, (py * 0.05).floor() as i32);
        if let Some(&cached) = self.acceleration_cache.get(&key) {
            return cached;
        }
        let val = self.estimate_at_xy((key.0 as f64 + 0.5) * 20.0, (key.1 as f64 + 0.5) * 20.0);
        self.acceleration_cache.insert(key, val);
        val
    }

    pub fn acceleration_at_xy_readonly(&self, px: f64, py: f64) -> (f64, f64, f64) {
        self.readonly_evaluator().acceleration_at_xy(px, py)
    }

    pub fn estimate_at_xy(&mut self, px: f64, py: f64) -> (f64, f64, f64) {
        let planets = self.planet_tuple();
        let (pax, pay) = analytic_acceleration(px, py, &planets);
        let (rax, ray, cov) = self.residual_at_xy(px, py);
        with_residual_confidence(pax, pay, rax, ray, cov, planets.len())
    }

}

fn planet_tuple_from_regions(
    regions: &[PlanetRegion],
    acc_flag: bool,
) -> Vec<(f64, f64, f64, f64)> {
    regions
        .iter()
        .map(|region| {
            let mass = if acc_flag && region.hits == 0 {
                let scale = (region.supporting_paths as f64 / 4.0)
                    .min(region.ray_intersections as f64 / 6.0)
                    .min(1.0);
                region.mass * scale
            } else {
                region.mass
            };
            (
                region.x,
                region.y,
                region.radius * region.radius,
                mass,
            )
        })
        .collect()
}

fn filter_planet_regions_from(
    base_regions: Vec<PlanetRegion>,
    player_positions: &[Point],
    spawn_points: &[Point],
    handout_spawn_filter: bool,
) -> Vec<PlanetRegion> {
    let exclusions = dedup_points(player_positions, spawn_points);
    let regions = base_regions
        .into_iter()
        .filter(|region| {
            exclusions.iter().all(|point| {
                (region.x - point.x).hypot(region.y - point.y)
                    >= region.radius + PLANET_PLAYER_CLEARANCE
            })
        })
        .map(|mut region| {
            region.near_spawn = exclusions.iter().any(|point| {
                (region.x - point.x).hypot(region.y - point.y)
                    <= region.radius + PLANET_PLAYER_CLEARANCE + 20.0
            });
            region
        })
        .collect();
    GravityField::filter_handout_spawn_regions(regions, spawn_points, handout_spawn_filter)
}

fn max_clear_radius_in(free_space: &HashMap<(i32, i32), Vec<(f64, f64)>>, x: f64, y: f64) -> f64 {
    let bx = (x / FREE_SPACE_BIN).floor() as i32;
    let by = (y / FREE_SPACE_BIN).floor() as i32;
    let mut min_d_sq = 1681.0f64;
    for ix in (bx - 2)..=(bx + 2) {
        for iy in (by - 2)..=(by + 2) {
            if let Some(bucket) = free_space.get(&(ix, iy)) {
                for &(fx, fy) in bucket {
                    let d_sq = (x - fx).powi(2) + (y - fy).powi(2);
                    if d_sq < min_d_sq {
                        min_d_sq = d_sq;
                    }
                }
            }
        }
    }
    min_d_sq.sqrt()
}

fn compute_adaptive_residual_samples(
    cells: &HashMap<(i32, i32), AccelerationCell>,
    planets: &[(f64, f64, f64, f64)],
) -> Vec<crate::adaptive_gravity::Observation> {
    let mut keys: Vec<(i32, i32)> = cells.keys().copied().collect();
    keys.sort_unstable();
    let mut observations = Vec::new();
    for key in keys {
        let cell = &cells[&key];
        for (raw, &path_id) in cell.raw.iter().zip(&cell.raw_path_ids) {
            if path_id == usize::MAX {
                continue;
            }
            let (x, y, observed_x, observed_y) = *raw;
            let mut fixed_x = 0.0;
            let mut fixed_y = 0.0;
            for &(px, py, radius_sq, mass) in planets {
                let dx = px - x;
                let dy = py - y;
                let distance_sq = (dx * dx + dy * dy).max(radius_sq).max(1e-6);
                let factor = mass / (distance_sq * distance_sq.sqrt());
                fixed_x += dx * factor;
                fixed_y += dy * factor;
            }
            observations.push(crate::adaptive_gravity::Observation {
                x,
                y,
                dx: observed_x - fixed_x,
                dy: observed_y - fixed_y,
                shot: path_id as u64,
            });
        }
    }
    observations
}

fn compute_cell_residuals_list(
    cells: &HashMap<(i32, i32), AccelerationCell>,
    planets: &[(f64, f64, f64, f64)],
) -> Vec<CellResidualEntry> {
    let mut keys: Vec<(i32, i32)> = cells.keys().copied().collect();
    keys.sort_unstable();

    let mut out = Vec::new();
    for key in keys {
        let sample = &cells[&key];
        if sample.raw.is_empty() {
            continue;
        }
        let mut quads: HashMap<(i32, i32), Vec<(f64, f64, f64, f64)>> = HashMap::new();
        for &raw in &sample.raw {
            let qkey = (
                (raw.0 / 50.0).floor() as i32,
                (raw.1 / 50.0).floor() as i32,
            );
            quads.entry(qkey).or_default().push(raw);
        }
        let mut qkeys: Vec<(i32, i32)> = quads.keys().copied().collect();
        qkeys.sort_unstable();
        for qk in qkeys {
            let q_raw = &quads[&qk];
            let cx = q_raw.iter().map(|r| r.0).sum::<f64>() / q_raw.len() as f64;
            let cy = q_raw.iter().map(|r| r.1).sum::<f64>() / q_raw.len() as f64;
            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut valid = 0usize;
            for &(px, py, ax, ay) in q_raw {
                let mut pax = 0.0;
                let mut pay = 0.0;
                let mut overlaps = false;
                for &(pcx, pcy, r2, pm) in planets {
                    let dx = pcx - px;
                    let dy = pcy - py;
                    let mut d2 = dx * dx + dy * dy;
                    if d2 < r2 * 0.90 {
                        overlaps = true;
                        break;
                    }
                    if d2 < r2 {
                        d2 = r2;
                    }
                    let f = pm / (d2 * d2.sqrt());
                    pax += dx * f;
                    pay += dy * f;
                }
                if overlaps {
                    continue;
                }
                sx += ax - pax;
                sy += ay - pay;
                valid += 1;
            }
            if valid > 0 {
                let rel = (valid as f64 / 6.0).min(1.0) * sample.cached_consistency;
                if rel > 0.0 {
                    out.push((
                        cx,
                        cy,
                        sx / valid as f64,
                        sy / valid as f64,
                        rel,
                        q_raw.len(),
                    ));
                }
            }
        }
    }
    out
}

fn collect_residual_at_key<F>(
    cells: &HashMap<(i32, i32), AccelerationCell>,
    key: (i32, i32),
    mut cell_residual_fn: F,
) -> (f64, f64, f64)
where
    F: FnMut((i32, i32)) -> (f64, f64, f64),
{
    let qx = (key.0 as f64 + 0.5) * RESIDUAL_GRID;
    let qy = (key.1 as f64 + 0.5) * RESIDUAL_GRID;
    let cell_x = (qx / CELL_SIZE).floor() as i32;
    let cell_y = (qy / CELL_SIZE).floor() as i32;
    let mut samples = Vec::with_capacity(25);
    for xi in (cell_x - 2)..=(cell_x + 2) {
        for yi in (cell_y - 2)..=(cell_y + 2) {
            let Some((center_x, center_y, count)) = cells
                .get(&(xi, yi))
                .map(|sample| (sample.center_x, sample.center_y, sample.count))
            else {
                continue;
            };
            let (rx, ry, reliability) = cell_residual_fn((xi, yi));
            samples.push((center_x, center_y, count, rx, ry, reliability));
        }
    }
    GravityField::combine_residual_samples(qx, qy, &samples)
}

impl GravitySnapshot {
    pub fn key(&self) -> GravitySnapshotKey {
        self.key
    }

    pub fn cells_len(&self) -> usize {
        self.cells.len()
    }

    pub fn coverage(&self) -> usize {
        self.cells.len()
    }

    pub fn compute_checksum(&self) -> u64 {
        compute_snapshot_checksum(
            self.id,
            self.planet_version,
            self.samples,
            self.paths_seen,
            &self.cells,
            &self.impact_clusters,
            &self.free_space,
            self.cached_planets.as_deref(),
        )
    }

    pub fn verify_checksum(&self) -> bool {
        self.key.checksum == self.compute_checksum()
    }

    pub fn is_current_for(&self, field: &GravityField) -> bool {
        self.key.field_id == field.id
            && self.key.planet_version == field.planet_version
            && self.key.samples == field.samples
            && self.key.cells_len == field.cells.len()
            && self.key.checksum == field.snapshot_checksum()
    }

    pub fn max_clear_radius(&self, x: f64, y: f64) -> f64 {
        max_clear_radius_in(&self.free_space, x, y)
    }

    pub fn planet_regions(
        &self,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<PlanetRegion> {
        filter_planet_regions_from(
            self.unfiltered_regions.clone(),
            player_positions,
            spawn_points,
            self.runtime_config.handout_spawn_filter_enabled(),
        )
    }

    pub fn planet_tuple(&self) -> Vec<(f64, f64, f64, f64)> {
        planet_tuple_from_regions(
            &self.planet_regions(&[], &[]),
            self.runtime_config.hidden_accuracy,
        )
    }

    pub(crate) fn adaptive_residual_samples(
        &self,
        planets: &[(f64, f64, f64, f64)],
    ) -> Vec<crate::adaptive_gravity::Observation> {
        compute_adaptive_residual_samples(&self.cells, planets)
    }
}

impl Default for WorkerGravityCache {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerGravityCache {
    pub fn new() -> Self {
        Self::with_caching(gravity_snapshot_enabled())
    }

    pub fn with_caching(caching_enabled: bool) -> Self {
        Self {
            caching_enabled,
            bound_key: None,
            planets: None,
            regions: None,
            residuals_list: None,
            local_cells: HashMap::new(),
            local_residuals: HashMap::new(),
            local_accel: HashMap::new(),
            telemetry: GravityCacheTelemetry::default(),
        }
    }

    pub fn telemetry(&self) -> GravityCacheTelemetry {
        self.telemetry
    }

    pub fn take_telemetry(&mut self) -> GravityCacheTelemetry {
        std::mem::take(&mut self.telemetry)
    }

    pub fn reset_telemetry(&mut self) {
        self.telemetry = GravityCacheTelemetry::default();
    }

    pub fn bound_snapshot_key(&self) -> Option<GravitySnapshotKey> {
        self.bound_key
    }

    pub fn cache_sizes(&self) -> (usize, usize, usize) {
        (
            self.local_accel.len(),
            self.local_residuals.len(),
            self.local_cells.len(),
        )
    }

    fn clear_entries(&mut self) {
        self.bound_key = None;
        self.planets = None;
        self.regions = None;
        self.residuals_list = None;
        self.local_cells.clear();
        self.local_residuals.clear();
        self.local_accel.clear();
    }

    /// Validate that `snapshot` matches its integrity checksum, clearing any stale state on mismatch.
    pub fn try_validate_snapshot(
        &mut self,
        snapshot: &GravitySnapshot,
    ) -> Result<(), GravitySnapshotError> {
        let actual_checksum = snapshot.compute_checksum();
        if actual_checksum != snapshot.key.checksum {
            if self.bound_key.is_some() {
                self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
            }
            self.clear_entries();
            self.telemetry.checksum_rejections =
                self.telemetry.checksum_rejections.saturating_add(1);
            self.telemetry.snapshot_misses = self.telemetry.snapshot_misses.saturating_add(1);
            return Err(GravitySnapshotError::ChecksumMismatch {
                expected: snapshot.key.checksum,
                actual: actual_checksum,
            });
        }
        self.bind_snapshot_with_validated_checksum(snapshot);
        Ok(())
    }

    /// Validate that `snapshot` is still current for `field` and passes checksum verification.
    pub fn try_validate_for_field(
        &mut self,
        snapshot: &GravitySnapshot,
        field: &GravityField,
    ) -> Result<(), GravitySnapshotError> {
        let expected = field.snapshot_key();
        if snapshot.key != expected {
            if self.bound_key.is_some() {
                self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
            }
            self.clear_entries();
            self.telemetry.snapshot_misses = self.telemetry.snapshot_misses.saturating_add(1);
            return Err(GravitySnapshotError::StaleSnapshot {
                expected,
                actual: snapshot.key,
            });
        }
        self.try_validate_snapshot(snapshot)
    }

    fn bind_snapshot_with_validated_checksum(&mut self, snapshot: &GravitySnapshot) -> bool {
        if self.caching_enabled && self.bound_key == Some(snapshot.key) {
            self.telemetry.snapshot_hits = self.telemetry.snapshot_hits.saturating_add(1);
            return true;
        }
        if self.bound_key.is_some() {
            self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
        }
        self.clear_entries();
        self.telemetry.snapshot_misses = self.telemetry.snapshot_misses.saturating_add(1);
        if self.caching_enabled {
            self.bound_key = Some(snapshot.key);
        }
        false
    }

    fn bind_snapshot(&mut self, snapshot: &GravitySnapshot) -> Result<bool, GravitySnapshotError> {
        if self.caching_enabled && self.bound_key == Some(snapshot.key) {
            self.telemetry.snapshot_hits = self.telemetry.snapshot_hits.saturating_add(1);
            return Ok(true);
        }
        if self.bound_key.is_some() {
            self.telemetry.invalidations = self.telemetry.invalidations.saturating_add(1);
        }
        self.clear_entries();
        let actual_checksum = snapshot.compute_checksum();
        if actual_checksum != snapshot.key.checksum {
            self.telemetry.checksum_rejections =
                self.telemetry.checksum_rejections.saturating_add(1);
            self.telemetry.snapshot_misses = self.telemetry.snapshot_misses.saturating_add(1);
            return Err(GravitySnapshotError::ChecksumMismatch {
                expected: snapshot.key.checksum,
                actual: actual_checksum,
            });
        }
        self.telemetry.snapshot_misses = self.telemetry.snapshot_misses.saturating_add(1);
        if self.caching_enabled {
            self.bound_key = Some(snapshot.key);
        }
        Ok(false)
    }

    fn resolve_planets(
        &mut self,
        snapshot: &GravitySnapshot,
        use_cache: bool,
    ) -> Vec<(f64, f64, f64, f64)> {
        if use_cache {
            if let Some(ref cached) = self.planets {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return cached.clone();
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let computed = if use_cache {
            let regions = self.resolve_default_regions(snapshot, true);
            planet_tuple_from_regions(&regions, snapshot.runtime_config.hidden_accuracy)
        } else {
            snapshot.planet_tuple()
        };
        if use_cache {
            self.planets = Some(computed.clone());
        }
        computed
    }

    fn resolve_default_regions(
        &mut self,
        snapshot: &GravitySnapshot,
        use_cache: bool,
    ) -> Vec<PlanetRegion> {
        if use_cache {
            if let Some(ref cached) = self.regions {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return cached.clone();
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let computed = snapshot.planet_regions(&[], &[]);
        if use_cache {
            self.regions = Some(computed.clone());
        }
        computed
    }

    pub fn planet_regions(
        &mut self,
        snapshot: &GravitySnapshot,
        player_positions: &[Point],
        spawn_points: &[Point],
    ) -> Vec<PlanetRegion> {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        if player_positions.is_empty() && spawn_points.is_empty() {
            return self.resolve_default_regions(snapshot, use_cache);
        }
        let base = if use_cache {
            self.resolve_default_regions(snapshot, true)
        } else {
            snapshot.unfiltered_regions.clone()
        };
        filter_planet_regions_from(
            base,
            player_positions,
            spawn_points,
            snapshot.runtime_config.handout_spawn_filter_enabled(),
        )
    }

    pub fn try_planet_tuple(
        &mut self,
        snapshot: &GravitySnapshot,
    ) -> Result<Vec<(f64, f64, f64, f64)>, GravitySnapshotError> {
        self.try_validate_snapshot(snapshot)?;
        Ok(self.resolve_planets(snapshot, self.caching_enabled))
    }

    pub fn planet_tuple(&mut self, snapshot: &GravitySnapshot) -> Vec<(f64, f64, f64, f64)> {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        self.resolve_planets(snapshot, use_cache)
    }

    pub fn shared_cell_residuals_list(
        &mut self,
        snapshot: &GravitySnapshot,
    ) -> Arc<[CellResidualEntry]> {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        if use_cache {
            if let Some(ref cached) = self.residuals_list {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return Arc::clone(cached);
            }
        }
        let planets = self.resolve_planets(snapshot, use_cache);
        if use_cache {
            if let Some((ref snap_planets, ref snap_list)) = snapshot.cached_residuals_list {
                if *snap_planets == planets {
                    self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                    let list = Arc::clone(snap_list);
                    self.residuals_list = Some(Arc::clone(&list));
                    return list;
                }
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let list: Arc<[CellResidualEntry]> =
            compute_cell_residuals_list(&snapshot.cells, &planets).into();
        if use_cache {
            self.residuals_list = Some(Arc::clone(&list));
        }
        list
    }

    pub fn cell_residuals_list(&mut self, snapshot: &GravitySnapshot) -> Vec<CellResidualEntry> {
        self.shared_cell_residuals_list(snapshot).to_vec()
    }

    pub(crate) fn adaptive_residual_samples(
        &mut self,
        snapshot: &GravitySnapshot,
    ) -> Vec<crate::adaptive_gravity::Observation> {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        let planets = self.resolve_planets(snapshot, use_cache);
        snapshot.adaptive_residual_samples(&planets)
    }

    fn cell_residual_inner(
        &mut self,
        snapshot: &GravitySnapshot,
        planets: &[(f64, f64, f64, f64)],
        key: (i32, i32),
        use_cache: bool,
    ) -> (f64, f64, f64) {
        if use_cache {
            if let Some(&cached) = self.local_cells.get(&key) {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return cached;
            }
        }
        let Some(sample) = snapshot.cells.get(&key) else {
            return (0.0, 0.0, 0.0);
        };
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let (rx, ry, weight, _) = GravityField::compute_cell_residual(sample, planets);
        let value = (rx, ry, weight);
        if use_cache {
            self.local_cells.insert(key, value);
        }
        value
    }

    fn residual_at_xy_inner(
        &mut self,
        snapshot: &GravitySnapshot,
        planets: &[(f64, f64, f64, f64)],
        px: f64,
        py: f64,
        use_cache: bool,
    ) -> (f64, f64, f64) {
        let key = (
            (px / RESIDUAL_GRID).floor() as i32,
            (py / RESIDUAL_GRID).floor() as i32,
        );
        if use_cache {
            if let Some(&cached) = self.local_residuals.get(&key) {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return cached;
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let result = collect_residual_at_key(&snapshot.cells, key, |cell_key| {
            self.cell_residual_inner(snapshot, planets, cell_key, use_cache)
        });
        if use_cache {
            self.local_residuals.insert(key, result);
        }
        result
    }

    pub fn try_residual_at_xy(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
    ) -> Result<(f64, f64, f64), GravitySnapshotError> {
        self.try_validate_snapshot(snapshot)?;
        let use_cache = self.caching_enabled;
        let planets = self.resolve_planets(snapshot, use_cache);
        Ok(self.residual_at_xy_inner(snapshot, &planets, px, py, use_cache))
    }

    pub fn residual_at_xy(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
    ) -> (f64, f64, f64) {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        let planets = self.resolve_planets(snapshot, use_cache);
        self.residual_at_xy_inner(snapshot, &planets, px, py, use_cache)
    }

    pub fn try_acceleration_at_xy(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
    ) -> Result<(f64, f64, f64), GravitySnapshotError> {
        self.try_validate_snapshot(snapshot)?;
        Ok(self.acceleration_at_xy_inner(snapshot, px, py, self.caching_enabled))
    }

    pub fn acceleration_at_xy(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
    ) -> (f64, f64, f64) {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        self.acceleration_at_xy_inner(snapshot, px, py, use_cache)
    }

    fn acceleration_at_xy_inner(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
        use_cache: bool,
    ) -> (f64, f64, f64) {
        let key = ((px * 0.05).floor() as i32, (py * 0.05).floor() as i32);
        if use_cache {
            if let Some(&cached) = self.local_accel.get(&key) {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                return cached;
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let planets = self.resolve_planets(snapshot, use_cache);
        let (gx, gy) = ((key.0 as f64 + 0.5) * 20.0, (key.1 as f64 + 0.5) * 20.0);
        let (pax, pay) = analytic_acceleration(gx, gy, &planets);
        let (rax, ray, coverage) = self.residual_at_xy_inner(snapshot, &planets, gx, gy, use_cache);
        let result = with_residual_confidence(pax, pay, rax, ray, coverage, planets.len());
        if use_cache {
            self.local_accel.insert(key, result);
        }
        result
    }

    pub fn analytic_at_xy(&mut self, snapshot: &GravitySnapshot, px: f64, py: f64) -> (f64, f64) {
        let planets = self.planet_tuple(snapshot);
        analytic_acceleration(px, py, &planets)
    }

    pub fn estimate_at_xy(
        &mut self,
        snapshot: &GravitySnapshot,
        px: f64,
        py: f64,
    ) -> (f64, f64, f64) {
        let use_cache = self.bind_snapshot(snapshot).is_ok() && self.caching_enabled;
        let planets = self.resolve_planets(snapshot, use_cache);
        let (pax, pay) = analytic_acceleration(px, py, &planets);
        let (rax, ray, cov) = self.residual_at_xy_inner(snapshot, &planets, px, py, use_cache);
        with_residual_confidence(pax, pay, rax, ray, cov, planets.len())
    }
}

impl GravityEvalContext for GravityField {
    fn field_id(&self) -> u64 {
        self.id
    }

    fn planet_version(&self) -> usize {
        self.planet_version
    }

    fn samples(&self) -> usize {
        self.samples
    }

    fn cells_len(&self) -> usize {
        self.cells.len()
    }

    fn paths_seen(&self) -> usize {
        self.paths_seen
    }

    fn runtime_config(&self) -> RuntimeConfig {
        GravityField::runtime_config(self)
    }

    fn planet_regions(&mut self) -> Vec<PlanetRegion> {
        GravityField::planet_regions(self, &[], &[])
    }

    fn planet_tuple(&mut self) -> Vec<(f64, f64, f64, f64)> {
        GravityField::planet_tuple(self)
    }

    fn shared_cell_residuals_list(&mut self) -> Arc<[CellResidualEntry]> {
        GravityField::shared_cell_residuals_list(self)
    }

    fn adaptive_residual_samples(&mut self) -> Vec<crate::adaptive_gravity::Observation> {
        GravityField::adaptive_residual_samples(self)
    }
}

impl GravityEvalContext for SnapshotGravityEval<'_> {
    fn field_id(&self) -> u64 {
        self.snapshot.id
    }

    fn planet_version(&self) -> usize {
        self.snapshot.planet_version
    }

    fn samples(&self) -> usize {
        self.snapshot.samples
    }

    fn cells_len(&self) -> usize {
        self.snapshot.cells_len()
    }

    fn paths_seen(&self) -> usize {
        self.snapshot.paths_seen
    }

    fn runtime_config(&self) -> RuntimeConfig {
        self.snapshot.runtime_config
    }

    fn planet_regions(&mut self) -> Vec<PlanetRegion> {
        self.cache.planet_regions(self.snapshot, &[], &[])
    }

    fn planet_tuple(&mut self) -> Vec<(f64, f64, f64, f64)> {
        self.cache.planet_tuple(self.snapshot)
    }

    fn shared_cell_residuals_list(&mut self) -> Arc<[CellResidualEntry]> {
        self.cache.shared_cell_residuals_list(self.snapshot)
    }

    fn adaptive_residual_samples(&mut self) -> Vec<crate::adaptive_gravity::Observation> {
        self.cache.adaptive_residual_samples(self.snapshot)
    }
}

impl<'a> ReadonlyFieldEvaluator<'a> {
    fn new(field: &'a GravityField, planets: Vec<(f64, f64, f64, f64)>) -> Self {
        Self {
            field,
            planets,
            local_cells: HashMap::new(),
            local_residuals: HashMap::new(),
            local_accel: HashMap::new(),
            telemetry: GravityCacheTelemetry::default(),
        }
    }

    pub fn telemetry(&self) -> GravityCacheTelemetry {
        self.telemetry
    }

    fn field_caches_current(&self) -> bool {
        self.field.residual_version == self.field.planet_version as isize
            && self.field.planet_tuple_version == self.field.planet_version as isize
    }

    fn cell_residual(&mut self, key: (i32, i32)) -> (f64, f64, f64) {
        if let Some(&cached) = self.local_cells.get(&key) {
            self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
            return cached;
        }
        let Some(sample) = self.field.cells.get(&key) else {
            return (0.0, 0.0, 0.0);
        };
        if self.field_caches_current() {
            if let Some(&(rx, ry, weight, count)) = self.field.residual_cells.get(&key) {
                if count == sample.count {
                    self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                    let value = (rx, ry, weight);
                    self.local_cells.insert(key, value);
                    return value;
                }
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let (rx, ry, weight, _) = GravityField::compute_cell_residual(sample, &self.planets);
        let value = (rx, ry, weight);
        self.local_cells.insert(key, value);
        value
    }

    pub fn residual_at_xy(&mut self, px: f64, py: f64) -> (f64, f64, f64) {
        let key = (
            (px / RESIDUAL_GRID).floor() as i32,
            (py / RESIDUAL_GRID).floor() as i32,
        );
        if let Some(&cached) = self.local_residuals.get(&key) {
            self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
            return cached;
        }
        if self.field_caches_current() {
            if let Some(&cached) = self.field.residual_cache.get(&key) {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                self.local_residuals.insert(key, cached);
                return cached;
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let result = collect_residual_at_key(&self.field.cells, key, |cell_key| {
            self.cell_residual(cell_key)
        });
        self.local_residuals.insert(key, result);
        result
    }

    pub fn acceleration_at_xy(&mut self, px: f64, py: f64) -> (f64, f64, f64) {
        let key = ((px * 0.05).floor() as i32, (py * 0.05).floor() as i32);
        if let Some(&cached) = self.local_accel.get(&key) {
            self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
            return cached;
        }
        if self.field_caches_current() {
            if let Some(&cached) = self.field.acceleration_cache.get(&key) {
                self.telemetry.cache_hits = self.telemetry.cache_hits.saturating_add(1);
                self.local_accel.insert(key, cached);
                return cached;
            }
        }
        self.telemetry.cache_misses = self.telemetry.cache_misses.saturating_add(1);
        let (gx, gy) = ((key.0 as f64 + 0.5) * 20.0, (key.1 as f64 + 0.5) * 20.0);
        let (pax, pay) = analytic_acceleration(gx, gy, &self.planets);
        let (rax, ray, coverage) = self.residual_at_xy(gx, gy);
        let result = with_residual_confidence(pax, pay, rax, ray, coverage, self.planets.len());
        self.local_accel.insert(key, result);
        result
    }
}

fn analytic_acceleration(px: f64, py: f64, planets: &[(f64, f64, f64, f64)]) -> (f64, f64) {
    let mut pax = 0.0;
    let mut pay = 0.0;
    for &(cx, cy, r_sq, mass) in planets {
        let dx = cx - px;
        let dy = cy - py;
        let d_sq = (dx * dx + dy * dy).max(r_sq);
        let factor = mass / (d_sq * d_sq.sqrt());
        pax += dx * factor;
        pay += dy * factor;
    }
    (pax, pay)
}

fn with_residual_confidence(
    planet_x: f64,
    planet_y: f64,
    residual_x: f64,
    residual_y: f64,
    coverage: f64,
    planet_count: usize,
) -> (f64, f64, f64) {
    let base_conf = (0.024 * planet_count as f64).min(0.55);
    let confidence = (base_conf + (1.0 - base_conf) * coverage).min(1.0);
    (planet_x + residual_x, planet_y + residual_y, confidence)
}

fn dedup_points(a: &[Point], b: &[Point]) -> Vec<Point> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(a.len() + b.len());
    for &p in a.iter().chain(b.iter()) {
        if seen.insert(p) {
            out.push(p);
        }
    }
    out
}

fn solve_3x3(a: &[f64; 9], b: &[f64; 3]) -> Option<[f64; 3]> {
    let mut m = [
        [a[0], a[1], a[2], b[0]],
        [a[3], a[4], a[5], b[1]],
        [a[6], a[7], a[8], b[2]],
    ];
    for col in 0..3 {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
        }
        let inv = 1.0 / m[col][col];
        for r in (col + 1)..3 {
            let f = m[r][col] * inv;
            for c in (col + 1)..4 {
                m[r][c] -= f * m[col][c];
            }
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut sum = m[r][3];
        for c in (r + 1)..3 {
            sum -= m[r][c] * x[c];
        }
        x[r] = sum / m[r][r];
    }
    if x.iter().all(|v| v.is_finite()) {
        Some(x)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_planet_obj(
    idx: usize,
    cx: f64,
    cy: f64,
    r: f64,
    px: &[f64],
    py: &[f64],
    pr: &[f64],
    samples: &[(f64, f64, f64, f64)],
    sample_indices: &[usize],
    other_ax: &[f64],
    other_ay: &[f64],
    contacts: &[(f64, f64)],
    pre_pts: &[(f64, f64)],
    free_pts: &[(f64, f64)],
    exclusions: &[Point],
) -> f64 {
    if !(20.0..=40.0).contains(&r) {
        return 1e30;
    }
    if cx < r - 1.0
        || cx > BATTLEFIELD_W - r + 1.0
        || cy < r - 1.0
        || cy > BATTLEFIELD_H - r + 1.0
    {
        return 1e30;
    }
    for j in 0..px.len() {
        if j == idx {
            continue;
        }
        let min_d = r + pr[j] - 0.5;
        if (cx - px[j]).powi(2) + (cy - py[j]).powi(2) < min_d * min_d {
            return 1e30;
        }
    }
    for ep in exclusions {
        let min_d = r + 4.0;
        if (cx - ep.x).powi(2) + (cy - ep.y).powi(2) < min_d * min_d {
            return 1e30;
        }
    }
    let mut loss = 0.0;
    let m = r * r * r * 0.1;
    let r_in_sq = (r - 1.0).powi(2);
    let n_c = contacts.len();
    if n_c > 0 {
        let cw = 3.5 / n_c as f64;
        for (&(kx, ky), &(qx, qy)) in contacts.iter().zip(pre_pts.iter()) {
            let d = (kx - cx).hypot(ky - cy);
            let err = d - 0.9925 * r;
            let scale = if d > r { 2.0 } else { 1.0 };
            loss += cw * scale * err * err;
            let dq = (qx - cx).hypot(qy - cy);
            if dq <= r + 0.3 {
                let pen = r + 0.8 - dq;
                loss += (50.0 / n_c as f64) * pen * pen;
            }
        }
    }
    let mut min_free_sq = (r + 1.0).powi(2);
    for &(fx, fy) in free_pts {
        let dx = fx - cx;
        if dx.abs() > FREE_POINT_RADIUS {
            continue;
        }
        let dy = fy - cy;
        if dy.abs() > FREE_POINT_RADIUS {
            continue;
        }
        let d2 = dx * dx + dy * dy;
        if d2 < min_free_sq {
            min_free_sq = d2;
        }
    }
    let clear_r = min_free_sq.sqrt();
    let clear_margin = if n_c >= 3 { r - 1.2 } else { r - 0.6 };
    if clear_r < clear_margin {
        let pen = clear_margin - clear_r;
        loss += 70.0 * pen * pen;
    }
    let mut g_sum = 0.0;
    let mut g_cnt = 0usize;
    for &s in sample_indices {
        let (sx, sy, sax, say) = samples[s];
        let dx = cx - sx;
        let dy = cy - sy;
        let d2 = dx * dx + dy * dy;
        if d2 > SAMPLE_RADIUS * SAMPLE_RADIUS {
            continue;
        }
        if d2 < r_in_sq {
            g_sum += 0.45;
            g_cnt += 1;
            continue;
        }
        let d = d2.sqrt();
        let f = m / (d2 * d);
        let rax = sax - other_ax[s];
        let ray = say - other_ay[s];
        let rx = rax - dx * f;
        let ry = ray - dy * f;
        let norm = 0.06 + rax * rax + ray * ray;
        let ratio = (rx * rx + ry * ry) / norm;
        g_sum += 0.25 * (ratio * 4.0).ln_1p();
        g_cnt += 1;
    }
    if g_cnt > 0 {
        let gw = if g_cnt >= 6 { 16.0 } else { 10.0 };
        loss += gw * (g_sum / g_cnt as f64);
    }
    loss
}

#[cfg(test)]
mod tests {
    use super::{
        primary_fit_due, retain_diverse_trajectory_observations, GravityField, ImpactCluster,
        PlanetRegion, TrajectoryObservation, WorkerGravityCache,
    };
    use crate::protocol::{Planet, Point};

    #[test]
    fn residual_cache_metrics_are_opt_in_and_count_hits() {
        // Given metrics disabled by default, When one residual key is read,
        // Then no diagnostic counters are maintained.
        let mut disabled = GravityField::new();
        disabled.residual_at_xy(40.0, 60.0);
        disabled.residual_at_xy(40.0, 60.0);
        assert_eq!(disabled.take_cache_metrics(), (0, 0));

        // Given cache metrics enabled, When one key misses then hits,
        // Then only those diagnostic events are reported.
        let mut enabled = GravityField::new();
        enabled.set_cache_metrics_enabled(true);
        enabled.residual_at_xy(40.0, 60.0);
        enabled.residual_at_xy(40.0, 60.0);
        assert_eq!(enabled.take_cache_metrics(), (1, 1));
        assert_eq!(enabled.take_cache_metrics(), (0, 0));
    }

    #[test]
    fn clear_resets_cache_metrics_without_disabling_them() {
        let mut field = GravityField::new();
        field.set_cache_metrics_enabled(true);
        field.residual_at_xy(40.0, 60.0);
        field.residual_at_xy(40.0, 60.0);

        field.clear();
        field.residual_at_xy(40.0, 60.0);

        assert_eq!(field.take_cache_metrics(), (0, 1));
    }

    #[test]
    fn close_binary_planet_contact_with_opposite_normal_is_not_merged() {
        let mut gravity = GravityField::new();
        let c1 = ImpactCluster { center_x: 405.6, center_y: 279.5, radius: 28.4, mass: 1000.0,
            contacts: vec![Point::new(380.0, 270.0), Point::new(390.0, 295.0)], pre_points: vec![], normals: vec![], hits: 2 };
        let dx = c1.center_x - 452.7; let dy = c1.center_y - 256.4; let d = dx.hypot(dy);
        let p = Point::new(452.7 + dx / d * 23.6, 256.4 + dy / d * 23.6);
        let c2 = ImpactCluster { center_x: 452.7, center_y: 256.4, radius: 22.4, mass: 800.0,
            contacts: vec![p], pre_points: vec![], normals: vec![(-dx / d, -dy / d)], hits: 1 };
        gravity.impact_clusters = vec![c1, c2];
        gravity.merge_overlapping_clusters();
        assert_eq!(gravity.impact_clusters.len(), 2);
    }

    #[test]
    fn empty_contact_region_radius_is_clamped_only_within_geometry_tolerance() {
        let mut gravity = GravityField::new();
        gravity.record_free_point(1022.0, 1000.0);
        gravity.record_free_point(1123.5, 1000.0);
        let region = |x: f64, radius: f64| PlanetRegion {
            x,
            y: 1000.0,
            supporting_paths: 0,
            ray_intersections: 0,
            near_spawn: false,
            mass: radius.powi(3) / 10.0,
            radius,
            contacts: Vec::new(),
            hits: 1,
        };
        let kept = gravity.filter_planet_geometry(vec![region(1000.0, 23.5)]);
        assert_eq!(kept.len(), 1);
        assert!((kept[0].radius - 22.0).abs() < 1e-9);
        assert!(gravity.filter_planet_geometry(vec![region(1100.0, 27.0)]).is_empty());
    }

    #[test]
    fn debris_observations_do_not_advance_primary_fit_cadence() {
        // Given a fresh field and an accepted debris trajectory.
        let mut gravity = GravityField::new();
        let path: Vec<Point> = (0..12).map(|x| Point::new(x as f64, 0.0)).collect();

        // When debris and then a primary trajectory are observed.
        gravity.observe_path_with_primary(&path, &[], None, None, false, false);
        assert_eq!(gravity.paths_seen, 1);
        assert_eq!(gravity.primary_traces_seen, 0);
        gravity.observe_path_with_primary(&path, &[], Some(0.0), Some(1.0), false, true);

        // Then only the accepted primary advances the fit cadence.
        assert_eq!(gravity.paths_seen, 2);
        assert_eq!(gravity.primary_traces_seen, 1);
    }

    #[test]
    fn primary_fit_cadence_requires_a_new_accepted_primary_milestone() {
        // Given a cadence count at or around a scheduled milestone.
        // When debris, rejected observations, or a valid primary reach the fit gate.
        // Then only the valid primary observation at the milestone is eligible.
        assert!(!primary_fit_due(false, 0));
        assert!(!primary_fit_due(false, 3));
        assert!(!primary_fit_due(true, 0));
        assert!(!primary_fit_due(true, 2));
        assert!(primary_fit_due(true, 3));
    }

    #[test]
    fn observe_path_rejects_nonfinite_paths_without_mutating_learning_state() {
        let mut gravity = GravityField::new();
        for invalid in [
            Point::new(f64::NAN, 12.0),
            Point::new(12.0, f64::INFINITY),
        ] {
            let before_cells = gravity.cells.clone();
            let before_samples = gravity.samples;
            let before_paths = gravity.paths_seen;
            let before_observations = gravity.trajectory_observations().to_vec();

            let learned = gravity.observe_path(
                &[Point::new(0.0, 0.0), invalid, Point::new(20.0, 5.0)],
                &[],
                Some(0.0),
                Some(10.0),
                false,
            );

            assert_eq!(learned, 0);
            assert_eq!(gravity.cells.len(), before_cells.len());
            assert_eq!(gravity.samples, before_samples);
            assert_eq!(gravity.paths_seen, before_paths);
            assert_eq!(gravity.trajectory_observations(), before_observations);
        }
    }

    #[test]
    fn bump_planet_version_clears_all_field_caches() {
        let mut gravity = GravityField::new();
        gravity.acceleration_cache.insert((1, 2), (1.0, 2.0, 0.5));
        gravity.residual_cache.insert((3, 4), (0.1, 0.2, 0.3));
        gravity.residual_cells.insert((5, 6), (0.4, 0.5, 0.6, 7));

        gravity.bump_planet_version();

        assert!(gravity.acceleration_cache.is_empty());
        assert!(gravity.residual_cache.is_empty());
        assert!(gravity.residual_cells.is_empty());
    }

    #[test]
    fn shared_residual_list_reuses_storage_and_preserves_order() {
        let mut gravity = GravityField::new();
        gravity.observe_drop_acceleration(Point::new(101.0, 101.0), Point::new(1.0, 2.0));
        gravity.observe_drop_acceleration(Point::new(11.0, 11.0), Point::new(3.0, 4.0));

        let first = gravity.shared_cell_residuals_list();
        let second = gravity.shared_cell_residuals_list();

        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(first.len(), 2);
        assert!(first[0].0 < first[1].0);
        assert_eq!(first[0], (11.0, 11.0, 3.0, 4.0, 1.0 / 6.0, 1));
        assert_eq!(first[1], (101.0, 101.0, 1.0, 2.0, 1.0 / 6.0, 1));
    }

    #[test]
    fn residual_list_snapshot_survives_sample_and_planet_invalidation() {
        let mut gravity = GravityField::new();
        gravity.observe_drop_acceleration(Point::new(11.0, 11.0), Point::new(3.0, 4.0));
        let held = gravity.shared_cell_residuals_list();

        gravity.observe_drop_acceleration(Point::new(12.0, 12.0), Point::new(5.0, 6.0));
        let after_sample = gravity.shared_cell_residuals_list();

        assert!(!std::sync::Arc::ptr_eq(&held, &after_sample));
        assert_eq!(held.len(), 1);
        assert_eq!(held[0], (11.0, 11.0, 3.0, 4.0, 1.0 / 6.0, 1));
        assert_eq!(after_sample.len(), 1);
        assert_eq!(after_sample[0].5, 2);

        gravity.bump_planet_version();
        let after_planet_version = gravity.shared_cell_residuals_list();

        assert!(!std::sync::Arc::ptr_eq(&after_sample, &after_planet_version));
        assert_eq!(after_sample, after_planet_version);
        assert_eq!(after_sample[0].5, 2);
    }

    #[test]
    fn debris_flood_cannot_evict_primary_trajectory_observations() {
        let path = vec![Point::new(100.0, 100.0), Point::new(120.0, 130.0), Point::new(150.0, 180.0)];
        let mut observations: Vec<TrajectoryObservation> = (0..16).map(|i| TrajectoryObservation {
            path: path.iter().map(|p| Point::new(p.x + i as f64 * 10.0, p.y)).collect(),
            angle: 0.0, speed: 12.0, terminal_sample: false,
        }).collect();
        observations.extend((0..40).map(|i| TrajectoryObservation {
            path: path.iter().map(|p| Point::new(p.x + i as f64, p.y + 1.0)).collect(),
            angle: 0.0, speed: 3.0, terminal_sample: false,
        }));
        retain_diverse_trajectory_observations(&mut observations);
        assert_eq!(observations.iter().filter(|obs| obs.speed >= 5.0).count(), 16);
    }

    #[test]
    fn border_planet_near_corner_is_discovered_and_24_clusters_keep_version_on_trivial_path() {
        let planet = Planet::new(31.0, 1036.0, 22.0, 1064.8);
        let mut gravity = GravityField::new();
        for (launch_x, launch_y, offset) in [
            (70.0, 970.0, 30.0), (82.0, 985.0, 35.0), (95.0, 1000.0, 40.0),
            (110.0, 1015.0, 45.0), (125.0, 1030.0, 50.0), (140.0, 1045.0, 55.0),
            (100.0, 1060.0, 60.0), (80.0, 1075.0, 65.0), (55.0, 1040.0, 75.0),
        ] {
            let rad = (launch_y - (planet.y + offset)).atan2(planet.x - launch_x);
            let mut x = launch_x;
            let mut y = launch_y;
            let speed = 5.0;
            let mut vx = speed * rad.cos();
            let mut vy = -speed * rad.sin();
            let mut path = vec![Point::new(x, y)];
            for _ in 0..34 {
                for _ in 0..25 {
                    let dx = planet.x - x;
                    let dy = planet.y - y;
                    let r_sq = (dx * dx + dy * dy).max(4.0);
                    let factor = planet.mass / (r_sq * r_sq.sqrt());
                    let ax = factor * dx;
                    let ay = factor * dy;
                    x += vx * 0.04 + ax * 0.0008;
                    y += vy * 0.04 + ay * 0.0008;
                    vx += ax * 0.04;
                    vy += ay * 0.04;
                    if (x - planet.x).hypot(y - planet.y) <= planet.radius
                        || !(0.0..=1920.0).contains(&x)
                        || !(0.0..=1080.0).contains(&y)
                    {
                        break;
                    }
                }
                path.push(Point::new(x, y));
                if (x - planet.x).hypot(y - planet.y) <= planet.radius
                    || !(0.0..=1920.0).contains(&x)
                    || !(0.0..=1080.0).contains(&y)
                {
                    break;
                }
            }
            gravity.observe_path(&path, &[], Some(rad.to_degrees().rem_euclid(360.0)), Some(speed), false);
        }
        let found = gravity.planet_regions(&[], &[]);
        assert!(found.iter().any(|r| (r.x - planet.x).hypot(r.y - planet.y) <= 14.0));

        let mut gravity = GravityField::new();
        gravity.paths_seen = 24;
        gravity.impact_clusters = (0..24).map(|i| ImpactCluster {
            center_x: 150.0 + (i % 6) as f64 * 300.0,
            center_y: 200.0 + (i / 6) as f64 * 240.0,
            radius: 20.0,
            mass: 1500.0,
            contacts: vec![],
            pre_points: vec![],
            normals: vec![],
            hits: 2,
        }).collect();
        let version_before = gravity.planet_version;
        let far_straight_path = [Point::new(40.0, 60.0)];
        gravity.observe_path(&far_straight_path, &[], Some(0.0), Some(20.0), false);
        assert_eq!(gravity.planet_version, version_before);
    }

    fn populated_field_with_planet(planet: Planet) -> GravityField {
        let mut gravity = GravityField::new();
        for offset in [35.0, 50.0, 65.0, -40.0, -55.0] {
            let launch_x = 180.0;
            let launch_y = 380.0 + offset;
            let rad = (launch_y - planet.y).atan2(planet.x - launch_x);
            let speed = 8.0;
            let mut x = launch_x;
            let mut y = launch_y;
            let mut vx = speed * rad.cos();
            let mut vy = -speed * rad.sin();
            let mut path = vec![Point::new(x, y)];
            for _ in 0..24 {
                for _ in 0..25 {
                    let dx = planet.x - x;
                    let dy = planet.y - y;
                    let r_sq = (dx * dx + dy * dy).max(4.0);
                    let factor = planet.mass / (r_sq * r_sq.sqrt());
                    let ax = factor * dx;
                    let ay = factor * dy;
                    x += vx * 0.04 + ax * 0.0008;
                    y += vy * 0.04 + ay * 0.0008;
                    vx += ax * 0.04;
                    vy += ay * 0.04;
                    if (x - planet.x).hypot(y - planet.y) <= planet.radius
                        || !(0.0..=1920.0).contains(&x)
                        || !(0.0..=1080.0).contains(&y)
                    {
                        break;
                    }
                }
                path.push(Point::new(x, y));
                if (x - planet.x).hypot(y - planet.y) <= planet.radius
                    || !(0.0..=1920.0).contains(&x)
                    || !(0.0..=1080.0).contains(&y)
                {
                    break;
                }
            }
            gravity.observe_path(
                &path,
                &[],
                Some(rad.to_degrees().rem_euclid(360.0)),
                Some(speed),
                false,
            );
        }
        gravity.seed_known_planets(&[planet]);
        gravity
    }

    #[test]
    fn happy_snapshot_and_worker_cache_preserve_exact_field_parity_and_record_hits() {
        let mut field = populated_field_with_planet(Planet::new(500.0, 400.0, 28.0, 2195.2));
        let snap1 = field.snapshot_with_reuse(true);
        let snap2 = field.snapshot_with_reuse(true);
        assert!(std::sync::Arc::ptr_eq(&snap1, &snap2));
        let field_tel = field.snapshot_telemetry();
        assert_eq!(field_tel.snapshot_misses, 1);
        assert_eq!(field_tel.snapshot_hits, 1);

        let mut worker = WorkerGravityCache::with_caching(true);
        let expected_tuple = field.planet_tuple();
        assert_eq!(worker.planet_tuple(&snap1), expected_tuple);
        assert_eq!(worker.planet_tuple(&snap1), expected_tuple);
        assert_eq!(
            worker.cell_residuals_list(&snap1),
            field.cell_residuals_list()
        );

        let queries = [
            (225.0, 385.0),
            (226.0, 386.0), // same 20x20 grid bucket -> hits local_accel
            (310.0, 415.0),
            (310.0, 415.0),
            (410.0, 425.0),
            (410.0, 425.0),
        ];
        for &(qx, qy) in &queries {
            let (ax, ay, ac) = worker.acceleration_at_xy(&snap1, qx, qy);
            let (ex, ey, ec) = field.acceleration_at_xy(qx, qy);
            assert_eq!(ax.to_bits(), ex.to_bits());
            assert_eq!(ay.to_bits(), ey.to_bits());
            assert_eq!(ac.to_bits(), ec.to_bits());

            let (rx, ry, rc) = worker.residual_at_xy(&snap1, qx, qy);
            let (erx, ery, erc) = field.residual_at_xy(qx, qy);
            assert_eq!(rx.to_bits(), erx.to_bits());
            assert_eq!(ry.to_bits(), ery.to_bits());
            assert_eq!(rc.to_bits(), erc.to_bits());
        }

        let tel = worker.telemetry();
        assert!(tel.snapshot_hits > 0, "expected snapshot hits, got {tel:?}");
        assert!(tel.cache_hits > 0, "expected cache hits, got {tel:?}");
        assert!(tel.cache_misses > 0, "expected cache misses, got {tel:?}");
        assert_eq!(tel.checksum_rejections, 0);

        let taken = worker.take_telemetry();
        assert_eq!(taken, tel);
        assert_eq!(worker.telemetry(), super::GravityCacheTelemetry::default());

        // ReadonlyFieldEvaluator also tracks hits/misses without mutating field.
        let mut readonly = field.readonly_evaluator();
        let _ = readonly.acceleration_at_xy(225.0, 385.0);
        let _ = readonly.acceleration_at_xy(225.0, 385.0);
        assert!(readonly.telemetry().cache_hits > 0);

        // Concurrent worker threads sharing one immutable Arc<GravitySnapshot>.
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let shared = std::sync::Arc::clone(&snap1);
                std::thread::spawn(move || {
                    let mut local = WorkerGravityCache::with_caching(true);
                    let first = local.acceleration_at_xy(&shared, 225.0, 385.0);
                    let second = local.acceleration_at_xy(&shared, 225.0, 385.0);
                    assert_eq!(first.0.to_bits(), second.0.to_bits());
                    assert_eq!(first.1.to_bits(), second.1.to_bits());
                    assert_eq!(first.2.to_bits(), second.2.to_bits());
                    assert!(local.telemetry().cache_hits > 0);
                    first
                })
            })
            .collect();
        let expected_acc = field.acceleration_at_xy(225.0, 385.0);
        for handle in handles {
            let got = handle.join().unwrap();
            assert_eq!(got.0.to_bits(), expected_acc.0.to_bits());
            assert_eq!(got.1.to_bits(), expected_acc.1.to_bits());
            assert_eq!(got.2.to_bits(), expected_acc.2.to_bits());
        }
    }

    #[test]
    fn failure_stale_snapshot_version_bump_and_checksum_mismatch_reject_stale_reuse() {
        let mut field = populated_field_with_planet(Planet::new(500.0, 400.0, 28.0, 2195.2));
        let snap1 = field.snapshot_with_reuse(true);
        let mut worker = WorkerGravityCache::with_caching(true);
        let stale_acc = worker
            .try_acceleration_at_xy(&snap1, 240.0, 390.0)
            .expect("valid snapshot should evaluate");
        let stale_tuple = worker.try_planet_tuple(&snap1).unwrap();
        assert!(worker.cache_sizes().0 > 0);

        // 1) Planet update + version bump makes snap1 stale; worker rejects stale reuse.
        field.seed_known_planets(&[Planet::new(620.0, 460.0, 32.0, 3276.8)]);
        assert!(!snap1.is_current_for(&field));
        let stale_err = worker
            .try_validate_for_field(&snap1, &field)
            .expect_err("stale snapshot must be rejected after planet_version bump");
        assert!(matches!(
            stale_err,
            super::GravitySnapshotError::StaleSnapshot { .. }
        ));
        assert_eq!(worker.cache_sizes(), (0, 0, 0));

        let snap2 = field.snapshot_with_reuse(true);
        assert!(!std::sync::Arc::ptr_eq(&snap1, &snap2));
        let updated_acc = worker.try_acceleration_at_xy(&snap2, 240.0, 390.0).unwrap();
        let expected_acc = field.acceleration_at_xy(240.0, 390.0);
        assert_eq!(updated_acc.0.to_bits(), expected_acc.0.to_bits());
        assert_eq!(updated_acc.1.to_bits(), expected_acc.1.to_bits());
        assert_eq!(updated_acc.2.to_bits(), expected_acc.2.to_bits());
        assert_ne!(updated_acc.0.to_bits(), stale_acc.0.to_bits());
        assert_ne!(worker.try_planet_tuple(&snap2).unwrap(), stale_tuple);

        // 2) Direct planet_version bump or sample addition without seed also invalidates.
        field.planet_version += 1;
        assert!(!snap2.is_current_for(&field));
        field.observe_drop_acceleration(Point::new(350.0, 350.0), Point::new(0.4, 0.2));
        let snap3 = field.snapshot_with_reuse(true);
        assert!(!std::sync::Arc::ptr_eq(&snap2, &snap3));
        assert!(snap3.is_current_for(&field));
        let after_drop = worker.try_acceleration_at_xy(&snap3, 355.0, 355.0).unwrap();
        let field_after_drop = field.acceleration_at_xy(355.0, 355.0);
        assert_eq!(after_drop.0.to_bits(), field_after_drop.0.to_bits());
        assert_eq!(after_drop.1.to_bits(), field_after_drop.1.to_bits());

        // 3) Checksum mismatch on snapshot key or corrupted cell payload is rejected.
        let mut bad_key = (*snap3).clone();
        bad_key.key.checksum ^= 0x55aa_55aa_55aa_55aa;
        assert!(!bad_key.verify_checksum());
        let err = worker
            .try_acceleration_at_xy(&bad_key, 355.0, 355.0)
            .expect_err("corrupted snapshot checksum must be rejected");
        assert!(matches!(
            err,
            super::GravitySnapshotError::ChecksumMismatch { .. }
        ));
        assert_eq!(worker.bound_snapshot_key(), None);
        assert_eq!(worker.cache_sizes(), (0, 0, 0));
        assert!(worker.telemetry().checksum_rejections >= 1);

        let mut bad_payload = (*snap3).clone();
        bad_payload.samples += 1;
        assert!(!bad_payload.verify_checksum());
        assert!(matches!(
            worker.try_validate_snapshot(&bad_payload),
            Err(super::GravitySnapshotError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn toggle_disabled_bypasses_snapshot_and_worker_cache_reuse() {
        let mut field = populated_field_with_planet(Planet::new(500.0, 400.0, 28.0, 2195.2));
        let snap_a = field.snapshot_with_reuse(false);
        let snap_b = field.snapshot_with_reuse(false);
        assert!(!std::sync::Arc::ptr_eq(&snap_a, &snap_b));
        let snap_tel = field.snapshot_telemetry();
        assert_eq!(snap_tel.snapshot_hits, 0);
        assert_eq!(snap_tel.snapshot_misses, 2);

        let mut worker = WorkerGravityCache::with_caching(false);
        let a = worker.acceleration_at_xy(&snap_a, 240.0, 390.0);
        let b = worker.acceleration_at_xy(&snap_a, 240.0, 390.0);
        let expected = field.acceleration_at_xy(240.0, 390.0);
        assert_eq!(a.0.to_bits(), expected.0.to_bits());
        assert_eq!(b.0.to_bits(), expected.0.to_bits());
        assert_eq!(worker.telemetry().cache_hits, 0);
        assert!(worker.telemetry().cache_misses >= 2);
        assert_eq!(worker.cache_sizes(), (0, 0, 0));

        // Isolated subprocess probe verifies NW_PERF_GRAVITY_SNAPSHOT default and "0" override.
        if std::env::var_os("NW_PERF_GRAVITY_SNAPSHOT_PROBE").is_none() {
            let default_out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gravity::tests::gravity_snapshot_toggle_probe",
                    "--nocapture",
                ])
                .env_remove("NW_PERF_GRAVITY_SNAPSHOT")
                .env("NW_PERF_GRAVITY_SNAPSHOT_PROBE", "default")
                .output()
                .unwrap();
            assert!(default_out.status.success());

            let disabled_out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gravity::tests::gravity_snapshot_toggle_probe",
                    "--nocapture",
                ])
                .env("NW_PERF_GRAVITY_SNAPSHOT", "0")
                .env("NW_PERF_GRAVITY_SNAPSHOT_PROBE", "disabled")
                .output()
                .unwrap();
            assert!(disabled_out.status.success());
        }
    }

    #[test]
    fn gravity_snapshot_toggle_probe() {
        match std::env::var("NW_PERF_GRAVITY_SNAPSHOT_PROBE").as_deref() {
            Ok("default") => assert!(super::gravity_snapshot_enabled()),
            Ok("disabled") => assert!(!super::gravity_snapshot_enabled()),
            _ => {}
        }
    }
}

fn primary_fit_due(accepted_primary_advanced: bool, primary_traces_seen: usize) -> bool {
    accepted_primary_advanced
        && fit_cadence_due(primary_traces_seen)
}

fn fit_cadence_due(traces_seen: usize) -> bool {
    traces_seen > 0
        && ((traces_seen <= 24 && traces_seen.is_multiple_of(3))
            || ((25..=60).contains(&traces_seen) && traces_seen.is_multiple_of(5))
            || (traces_seen > 60 && traces_seen.is_multiple_of(12)))
}
