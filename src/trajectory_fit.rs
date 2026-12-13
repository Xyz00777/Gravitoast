//! Nonlinear trajectory-window fitting for refining inferred hidden planets in parallel.

use std::sync::Arc;

use crate::protocol::{Point, BATTLEFIELD_H, BATTLEFIELD_W};
use crate::thread_pool::global_pool;

mod coupled;

const DT: f64 = 1.0 / 25.0;
const MAX_PATH_POINTS: usize = 120;
const MAX_TRAINING_TRACES: usize = 20;
const LATE_WINDOW_POINTS: usize = 48;
const MAX_FITTED_PLANETS: usize = 24;
const MAX_POSITION_ERROR_SQ: f64 = 400.0;
const WINDOW_BOUNDS_PADDING: f64 = 280.0;
const CONTACT_WEIGHT: f64 = 3.0;
const OVERLAP_PENALTY: f64 = 2_500.0;
pub(super) const MAX_CONTACT_PENETRATION: f64 = 0.95;
pub(super) const CONTACT_SURFACE_SCALE: f64 = 0.9925;

#[inline]
pub(super) fn contact_anchor_weight(contact_count: usize) -> f64 {
    if contact_count <= 2 { 1.5 } else { 0.25 }
}

#[inline]
pub(super) fn contact_penetration_residual(distance: f64, radius: f64) -> f64 {
    if distance > radius {
        distance - radius
    } else if radius - distance > MAX_CONTACT_PENETRATION {
        (distance + MAX_CONTACT_PENETRATION) - radius
    } else {
        0.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryObservation {
    pub path: Vec<Point>,
    pub angle: f64,
    pub speed: f64,
    pub terminal_sample: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitWindow {
    pub path: Vec<Point>,
    pub velocity: Point,
    pub focus: Point,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlanetFit {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub mass: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FitResult {
    pub planets: Vec<PlanetFit>,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub evaluations: usize,
}

#[derive(Debug, Clone)]
struct PreparedWindow {
    fit: FitWindow,
    bounds: (f64, f64, f64, f64),
}

impl PreparedWindow {
    fn new(fit: FitWindow) -> Self {
        let (min_x, max_x, min_y, max_y) = fit.path.iter().fold(
            (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ),
            |(min_x, max_x, min_y, max_y), point| {
                (
                    min_x.min(point.x),
                    max_x.max(point.x),
                    min_y.min(point.y),
                    max_y.max(point.y),
                )
            },
        );
        Self {
            fit,
            bounds: (
                min_x - WINDOW_BOUNDS_PADDING,
                max_x + WINDOW_BOUNDS_PADDING,
                min_y - WINDOW_BOUNDS_PADDING,
                max_y + WINDOW_BOUNDS_PADDING,
            ),
        }
    }

    fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.bounds.0 && x <= self.bounds.1 && y >= self.bounds.2 && y <= self.bounds.3
    }
}

#[inline]
fn acceleration(x: f64, y: f64, planets: &[PlanetFit]) -> (f64, f64) {
    let mut ax = 0.0;
    let mut ay = 0.0;
    for planet in planets {
        let dx = planet.x - x;
        let dy = planet.y - y;
        let distance_sq = dx * dx + dy * dy;
        if distance_sq < 1e-12 {
            continue;
        }
        let distance = distance_sq.sqrt();
        let factor = planet.mass / (distance_sq * distance);
        ax += dx * factor;
        ay += dy * factor;
    }
    (ax, ay)
}

fn fit_window(observation: &TrajectoryObservation) -> FitWindow {
    let raw = &observation.path;
    let path = if observation.terminal_sample && !raw.is_empty() {
        &raw[..raw.len() - 1]
    } else {
        raw.as_slice()
    };
    if path.len() <= MAX_PATH_POINTS {
        let radians = observation.angle.to_radians();
        let velocity = Point::new(
            observation.speed * radians.cos(),
            -observation.speed * radians.sin(),
        );
        return FitWindow {
            path: path.to_vec(),
            velocity,
            focus: path[path.len() / 2],
        };
    }

    let mut peak = 1usize;
    let mut best_curv = -1.0f64;
    for i in 1..(path.len() - 1) {
        let curv = (path[i - 1].x - 2.0 * path[i].x + path[i + 1].x)
            .hypot(path[i - 1].y - 2.0 * path[i].y + path[i + 1].y);
        if curv > best_curv {
            best_curv = curv;
            peak = i;
        }
    }
    let max_start = path.len().saturating_sub(LATE_WINDOW_POINTS);
    let mut start = peak.saturating_sub(LATE_WINDOW_POINTS / 2).min(max_start);
    let velocity = if start < 2 {
        start = 0;
        let radians = observation.angle.to_radians();
        Point::new(
            observation.speed * radians.cos(),
            -observation.speed * radians.sin(),
        )
    } else {
        let before = path[start - 1];
        let after = path[start + 1];
        let outer_before = path[start - 2];
        let outer_after = path[start + 2];
        Point::new(
            (8.0 * (after.x - before.x) - (outer_after.x - outer_before.x)) / 12.0,
            (8.0 * (after.y - before.y) - (outer_after.y - outer_before.y)) / 12.0,
        )
    };
    let end = (start + LATE_WINDOW_POINTS).min(path.len());
    FitWindow {
        path: path[start..end].to_vec(),
        velocity,
        focus: path[peak],
    }
}

fn window_loss(window: &FitWindow, planets: &[PlanetFit]) -> f64 {
    let path = &window.path;
    if path.len() < 2 {
        return 0.0;
    }
    let mut x = path[0].x;
    let mut y = path[0].y;
    let mut vx = window.velocity.x;
    let mut vy = window.velocity.y;
    let (mut ax, mut ay) = acceleration(x, y, planets);
    let mut total_error = 0.0;
    let mut samples = 0usize;
    let dt_half = 0.5 * DT;
    let dt_sq_half = 0.5 * DT * DT;

    for observed in &path[1..] {
        let mut collided = false;
        for _ in 0..25 {
            let nx = x + vx * DT + ax * dt_sq_half;
            let ny = y + vy * DT + ay * dt_sq_half;
            let (nax, nay) = acceleration(nx, ny, planets);
            vx += (ax + nax) * dt_half;
            vy += (ay + nay) * dt_half;
            x = nx;
            y = ny;
            ax = nax;
            ay = nay;
            if planets
                .iter()
                .any(|p| (x - p.x).powi(2) + (y - p.y).powi(2) <= p.radius * p.radius)
            {
                collided = true;
                break;
            }
        }
        let error = (x - observed.x).powi(2) + (y - observed.y).powi(2);
        total_error += error.min(MAX_POSITION_ERROR_SQ);
        samples += 1;
        if collided {
            let remaining = path.len() - 1 - samples;
            total_error += MAX_POSITION_ERROR_SQ * remaining as f64;
            samples += remaining;
            break;
        }
        if ![x, y, vx, vy, ax, ay].iter().all(|v| v.is_finite()) {
            return MAX_POSITION_ERROR_SQ;
        }
    }
    if samples == 0 {
        0.0
    } else {
        total_error / samples as f64
    }
}

fn model_window_losses(windows: &[PreparedWindow], planets: &[PlanetFit]) -> Vec<f64> {
    if windows.is_empty() {
        return Vec::new();
    }
    if windows.len() < 4 {
        return windows
            .iter()
            .map(|window| window_loss(&window.fit, planets))
            .collect();
    }
    struct ModelLossContext {
        windows: Vec<PreparedWindow>,
        planets: Vec<PlanetFit>,
    }
    let ctx = Arc::new(ModelLossContext {
        windows: windows.to_vec(),
        planets: planets.to_vec(),
    });
    global_pool().par_map(windows.len(), 1, ctx, |ctx, index| {
        window_loss(&ctx.windows[index].fit, &ctx.planets)
    })
}

fn model_loss(windows: &[PreparedWindow], planets: &[PlanetFit]) -> f64 {
    let losses = model_window_losses(windows, planets);
    if losses.is_empty() {
        0.0
    } else {
        losses.iter().sum::<f64>() / losses.len() as f64
    }
}

#[derive(Clone, Copy, Default)]
struct NormalEquations {
    h: [[f64; 3]; 3],
    g: [f64; 3],
}

impl NormalEquations {
    fn add_residual(&mut self, jacobian: [f64; 3], residual: f64, weight: f64) {
        for row in 0..3 {
            self.g[row] += weight * jacobian[row] * residual;
            for column in 0..3 {
                self.h[row][column] += weight * jacobian[row] * jacobian[column];
            }
        }
    }

    fn add_position_residual(
        &mut self,
        jacobian_x: [f64; 3],
        residual_x: f64,
        jacobian_y: [f64; 3],
        residual_y: f64,
        weight: f64,
    ) {
        for row in 0..3 {
            self.g[row] += weight
                * (jacobian_x[row] * residual_x + jacobian_y[row] * residual_y);
            for column in 0..3 {
                self.h[row][column] += weight
                    * (jacobian_x[row] * jacobian_x[column]
                        + jacobian_y[row] * jacobian_y[column]);
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ForceJacobian {
    ax: f64,
    ay: f64,
    jxx: f64,
    jxy: f64,
    jyy: f64,
}

#[derive(Clone, Copy, Default)]
struct TrajectorySensitivity {
    px: [f64; 3],
    py: [f64; 3],
    vx: [f64; 3],
    vy: [f64; 3],
    ax: [f64; 3],
    ay: [f64; 3],
}

struct WindowNormalResult {
    normal: Vec<NormalEquations>,
    loss: f64,
}

fn force_jacobian(
    x: f64,
    y: f64,
    planets: &[PlanetFit],
    target_slots: &[usize],
    explicit_targets: &mut [[[f64; 3]; 2]],
) -> ForceJacobian {
    explicit_targets.fill([[0.0; 3]; 2]);
    let mut force = ForceJacobian::default();
    for (planet_idx, planet) in planets.iter().enumerate() {
        let dx = planet.x - x;
        let dy = planet.y - y;
        let distance_sq = dx * dx + dy * dy;
        if distance_sq < 1e-12 {
            continue;
        }
        let distance = distance_sq.sqrt();
        let inv_r3 = 1.0 / (distance_sq * distance);
        let inv_r5 = inv_r3 / distance_sq;
        let mass = planet.mass;
        let ax = mass * dx * inv_r3;
        let ay = mass * dy * inv_r3;
        let jxx = mass * (-inv_r3 + 3.0 * dx * dx * inv_r5);
        let jxy = 3.0 * mass * dx * dy * inv_r5;
        let jyy = mass * (-inv_r3 + 3.0 * dy * dy * inv_r5);
        force.ax += ax;
        force.ay += ay;
        force.jxx += jxx;
        force.jxy += jxy;
        force.jyy += jyy;
        let slot = target_slots[planet_idx];
        if slot != usize::MAX {
            explicit_targets[slot] = [
                [-jxx, -jxy, 3.0 * ax / planet.radius],
                [-jxy, -jyy, 3.0 * ay / planet.radius],
            ];
        }
    }
    force
}

fn acceleration_sensitivity(
    force: ForceJacobian,
    explicit: [[f64; 3]; 2],
    position_x: [f64; 3],
    position_y: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut ax = [0.0; 3];
    let mut ay = [0.0; 3];
    for parameter in 0..3 {
        ax[parameter] = force.jxx * position_x[parameter]
            + force.jxy * position_y[parameter]
            + explicit[0][parameter];
        ay[parameter] = force.jxy * position_x[parameter]
            + force.jyy * position_y[parameter]
            + explicit[1][parameter];
    }
    (ax, ay)
}

fn window_normal_equations(
    window: &FitWindow,
    planets: &[PlanetFit],
    active_planets: &[usize],
    window_counts: &[usize],
) -> WindowNormalResult {
    let mut result = vec![NormalEquations::default(); planets.len()];
    let path = &window.path;
    if path.len() < 2 {
        return WindowNormalResult {
            normal: result,
            loss: 0.0,
        };
    }
    if active_planets.is_empty() {
        return WindowNormalResult {
            normal: result,
            loss: window_loss(window, planets),
        };
    }
    let mut x = path[0].x;
    let mut y = path[0].y;
    let mut vx = window.velocity.x;
    let mut vy = window.velocity.y;
    let mut target_slots = vec![usize::MAX; planets.len()];
    for (slot, &planet_idx) in active_planets.iter().enumerate() {
        target_slots[planet_idx] = slot;
    }
    let mut explicit_targets = vec![[[0.0; 3]; 2]; active_planets.len()];
    let mut next_explicit_targets = vec![[[0.0; 3]; 2]; active_planets.len()];
    let mut force = force_jacobian(
        x,
        y,
        planets,
        &target_slots,
        &mut explicit_targets,
    );
    let mut sensitivities = Vec::with_capacity(active_planets.len());
    for &explicit in &explicit_targets {
        let (ax, ay) = acceleration_sensitivity(force, explicit, [0.0; 3], [0.0; 3]);
        sensitivities.push(TrajectorySensitivity {
            ax,
            ay,
            ..TrajectorySensitivity::default()
        });
    }
    let mut next_positions = vec![([0.0; 3], [0.0; 3]); sensitivities.len()];
    let dt_half = 0.5 * DT;
    let dt_sq_half = 0.5 * DT * DT;
    let mut total_error = 0.0;
    let mut samples = 0usize;

    for observed in &path[1..] {
        let mut collided = false;
        for _ in 0..25 {
            let nx = x + vx * DT + force.ax * dt_sq_half;
            let ny = y + vy * DT + force.ay * dt_sq_half;
            for (sensitivity, next_position) in
                sensitivities.iter().zip(next_positions.iter_mut())
            {
                let mut px = [0.0; 3];
                let mut py = [0.0; 3];
                for parameter in 0..3 {
                    px[parameter] = sensitivity.px[parameter]
                        + DT * sensitivity.vx[parameter]
                        + dt_sq_half * sensitivity.ax[parameter];
                    py[parameter] = sensitivity.py[parameter]
                        + DT * sensitivity.vy[parameter]
                        + dt_sq_half * sensitivity.ay[parameter];
                }
                *next_position = (px, py);
            }
            let next_force = force_jacobian(
                nx,
                ny,
                planets,
                &target_slots,
                &mut next_explicit_targets,
            );
            for ((sensitivity, &(px, py)), &explicit) in sensitivities
                .iter_mut()
                .zip(next_positions.iter())
                .zip(next_explicit_targets.iter())
            {
                let (next_ax, next_ay) = acceleration_sensitivity(next_force, explicit, px, py);
                for parameter in 0..3 {
                    sensitivity.vx[parameter] +=
                        dt_half * (sensitivity.ax[parameter] + next_ax[parameter]);
                    sensitivity.vy[parameter] +=
                        dt_half * (sensitivity.ay[parameter] + next_ay[parameter]);
                }
                sensitivity.px = px;
                sensitivity.py = py;
                sensitivity.ax = next_ax;
                sensitivity.ay = next_ay;
            }
            vx += (force.ax + next_force.ax) * dt_half;
            vy += (force.ay + next_force.ay) * dt_half;
            x = nx;
            y = ny;
            force = next_force;
            std::mem::swap(&mut explicit_targets, &mut next_explicit_targets);
            if planets
                .iter()
                .any(|planet| (x - planet.x).powi(2) + (y - planet.y).powi(2) <= planet.radius * planet.radius)
            {
                collided = true;
                break;
            }
        }
        if ![x, y, vx, vy, force.ax, force.ay]
            .iter()
            .all(|value| value.is_finite())
        {
            return WindowNormalResult {
                normal: result,
                loss: MAX_POSITION_ERROR_SQ,
            };
        }
        let residual_x = x - observed.x;
        let residual_y = y - observed.y;
        let error = residual_x * residual_x + residual_y * residual_y;
        total_error += error.min(MAX_POSITION_ERROR_SQ);
        samples += 1;
        if error < MAX_POSITION_ERROR_SQ {
            for (sensitivity, &planet_idx) in sensitivities.iter().zip(active_planets) {
                let weight = 1.0
                    / (window_counts[planet_idx] as f64 * (path.len() - 1) as f64);
                result[planet_idx].add_position_residual(
                    sensitivity.px,
                    residual_x,
                    sensitivity.py,
                    residual_y,
                    weight,
                );
            }
        }
        if collided {
            let remaining = path.len() - 1 - samples;
            total_error += MAX_POSITION_ERROR_SQ * remaining as f64;
            break;
        }
    }
    WindowNormalResult {
        normal: result,
        loss: total_error / (path.len() - 1) as f64,
    }
}

struct WindowGradientContext {
    windows: Vec<PreparedWindow>,
    planets: Vec<PlanetFit>,
    active_planets: Vec<Vec<usize>>,
    window_counts: Vec<usize>,
}

fn trajectory_normal_equations(
    windows: &[PreparedWindow],
    planets: &[PlanetFit],
    fit_indices: &[usize],
) -> (Vec<NormalEquations>, Vec<f64>) {
    let mut active_planets = Vec::with_capacity(windows.len());
    let mut window_counts = vec![0usize; planets.len()];
    for window in windows {
        let active: Vec<usize> = fit_indices
            .iter()
            .copied()
            .filter(|&index| window.contains(planets[index].x, planets[index].y))
            .collect();
        for &index in &active {
            window_counts[index] += 1;
        }
        active_planets.push(active);
    }
    let ctx = Arc::new(WindowGradientContext {
        windows: windows.to_vec(),
        planets: planets.to_vec(),
        active_planets,
        window_counts,
    });
    let partials = global_pool().par_map(ctx.windows.len(), 1, ctx, |ctx, window_idx| {
        window_normal_equations(
            &ctx.windows[window_idx].fit,
            &ctx.planets,
            &ctx.active_planets[window_idx],
            &ctx.window_counts,
        )
    });
    let mut combined = vec![NormalEquations::default(); planets.len()];
    let mut losses = Vec::with_capacity(partials.len());
    for partial in partials {
        losses.push(partial.loss);
        for (target, contribution) in combined.iter_mut().zip(partial.normal) {
            for row in 0..3 {
                target.g[row] += contribution.g[row];
                for column in 0..3 {
                    target.h[row][column] += contribution.h[row][column];
                }
            }
        }
    }
    (combined, losses)
}

fn add_geometric_regularization(
    normal: &mut [NormalEquations],
    planets: &[PlanetFit],
    contacts: &[Vec<Point>],
    fit_indices: &[usize],
) {
    let mut fitted = vec![false; planets.len()];
    for &idx in fit_indices {
        fitted[idx] = true;
        if let Some(points) = contacts.get(idx).filter(|points| !points.is_empty()) {
            let anchor_weight = contact_anchor_weight(points.len()) / points.len() as f64;
            let weight = CONTACT_WEIGHT / points.len() as f64;
            for point in points {
                let dx = planets[idx].x - point.x;
                let dy = planets[idx].y - point.y;
                let distance = dx.hypot(dy).max(1e-9);
                let anchor = distance - CONTACT_SURFACE_SCALE * planets[idx].radius;
                normal[idx].add_residual(
                    [dx / distance, dy / distance, -CONTACT_SURFACE_SCALE],
                    anchor,
                    anchor_weight,
                );
                let bound = contact_penetration_residual(distance, planets[idx].radius);
                if bound != 0.0 {
                    normal[idx].add_residual([dx / distance, dy / distance, -1.0], bound, weight);
                }
            }
        }
    }
    for i in 0..planets.len() {
        for j in (i + 1)..planets.len() {
            let dx = planets[i].x - planets[j].x;
            let dy = planets[i].y - planets[j].y;
            let distance = dx.hypot(dy).max(1e-9);
            let overlap = planets[i].radius + planets[j].radius - distance - 0.5;
            if overlap <= 0.0 {
                continue;
            }
            if fitted[i] {
                normal[i].add_residual(
                    [-dx / distance, -dy / distance, 1.0],
                    overlap,
                    OVERLAP_PENALTY,
                );
            }
            if fitted[j] {
                normal[j].add_residual(
                    [dx / distance, dy / distance, 1.0],
                    overlap,
                    OVERLAP_PENALTY,
                );
            }
        }
    }
}

fn solve_normal_equations(normal: NormalEquations) -> Option<[f64; 3]> {
    let max_diagonal = (0..3)
        .map(|index| normal.h[index][index].abs())
        .fold(0.0, f64::max);
    let damping = (max_diagonal * 1e-7).max(1e-8);
    let mut matrix = [
        [normal.h[0][0] + damping, normal.h[0][1], normal.h[0][2], -normal.g[0]],
        [normal.h[1][0], normal.h[1][1] + damping, normal.h[1][2], -normal.g[1]],
        [normal.h[2][0], normal.h[2][1], normal.h[2][2] + damping, -normal.g[2]],
    ];
    for column in 0..3 {
        let mut pivot = column;
        for row in (column + 1)..3 {
            if matrix[row][column].abs() > matrix[pivot][column].abs() {
                pivot = row;
            }
        }
        if matrix[pivot][column].abs() < 1e-14 {
            return None;
        }
        matrix.swap(column, pivot);
        let divisor = matrix[column][column];
        for entry in column..4 {
            matrix[column][entry] /= divisor;
        }
        for row in 0..3 {
            if row == column {
                continue;
            }
            let factor = matrix[row][column];
            for entry in column..4 {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
        }
    }
    let delta = [matrix[0][3], matrix[1][3], matrix[2][3]];
    delta.iter().all(|value| value.is_finite()).then_some(delta)
}

fn make_planet(x: f64, y: f64, radius: f64) -> PlanetFit {
    let radius = radius.clamp(20.0, 40.0);
    PlanetFit {
        x: x.clamp(radius, BATTLEFIELD_W - radius),
        y: y.clamp(radius, BATTLEFIELD_H - radius),
        radius,
        mass: radius.powi(3) / 10.0,
    }
}

fn regularization_loss(planets: &[PlanetFit], contacts: &[Vec<Point>]) -> f64 {
    let mut loss = 0.0;
    for (index, points) in contacts.iter().enumerate().take(planets.len()) {
        if points.is_empty() {
            continue;
        }
        let anchor_weight = contact_anchor_weight(points.len()) / points.len() as f64;
        let weight = CONTACT_WEIGHT / points.len() as f64;
        for point in points {
            let d = (point.x - planets[index].x).hypot(point.y - planets[index].y);
            let anchor = d - CONTACT_SURFACE_SCALE * planets[index].radius;
            let bound = contact_penetration_residual(d, planets[index].radius);
            loss += anchor_weight * anchor * anchor + weight * bound * bound;
        }
    }
    for i in 0..planets.len() {
        for j in (i + 1)..planets.len() {
            let overlap = planets[i].radius + planets[j].radius
                - (planets[i].x - planets[j].x).hypot(planets[i].y - planets[j].y)
                - 0.5;
            if overlap > 0.0 {
                loss += OVERLAP_PENALTY * overlap * overlap;
            }
        }
    }
    loss
}

pub fn fit_planets_to_trajectories(
    observations: &[TrajectoryObservation],
    planets: &[PlanetFit],
) -> FitResult {
    fit_planets_with_contacts(observations, planets, &[])
}

fn observation_is_finite(observation: &TrajectoryObservation) -> bool {
    if !observation.angle.is_finite()
        || !observation.speed.is_finite()
        || !observation.path.iter().all(|point| point.is_finite())
    {
        return false;
    }
    let window = fit_window(observation);
    window.velocity.is_finite()
        && window.focus.is_finite()
        && window.path.iter().all(|point| point.is_finite())
}

fn prepared_windows(observations: &[TrajectoryObservation]) -> Vec<PreparedWindow> {
    observations
        .iter()
        .filter(|observation| {
            let min_points = 2 + usize::from(observation.terminal_sample);
            observation.path.len() >= min_points && observation_is_finite(observation)
        })
        .map(|observation| PreparedWindow::new(fit_window(observation)))
        .collect()
}

pub(crate) fn removal_preserves_local_trajectory_loss(
    observations: &[TrajectoryObservation],
    planets: &[PlanetFit],
    removed_index: usize,
) -> bool {
    if removed_index >= planets.len() || planets.len() < 2 {
        return true;
    }
    let target = planets[removed_index];
    let windows = prepared_windows(observations);
    let affected: Vec<PreparedWindow> = windows
        .into_iter()
        .filter(|window| window.contains(target.x, target.y))
        .collect();
    let affected = &affected[affected.len().saturating_sub(8)..];
    if affected.is_empty() {
        return true;
    }
    let without: Vec<PlanetFit> = planets
        .iter()
        .enumerate()
        .filter_map(|(index, planet)| (index != removed_index).then_some(*planet))
        .collect();
    let loss_with = model_loss(affected, planets);
    let loss_without = model_loss(affected, &without);
    !loss_with.is_finite() || (loss_without.is_finite() && loss_without <= loss_with * 1.02)
}

pub(crate) fn holdout_accepts_planets(
    observations: &[TrajectoryObservation],
    previous: &[PlanetFit],
    candidate: &[PlanetFit],
    training_improved_strongly: bool,
) -> bool {
    if !previous.iter().chain(candidate).all(|planet| {
        planet.x.is_finite()
            && planet.y.is_finite()
            && planet.radius.is_finite()
            && planet.mass.is_finite()
    }) {
        return false;
    }
    let windows = prepared_windows(observations);
    let holdout_count = (windows.len() / 3).min(4);
    if holdout_count == 0 {
        return true;
    }
    let holdout = &windows[windows.len() - holdout_count..];
    let previous_loss = model_loss(holdout, previous);
    let candidate_loss = model_loss(holdout, candidate);
    previous_loss.is_finite()
        && candidate_loss.is_finite()
        && (candidate_loss < previous_loss
            || (training_improved_strongly && candidate_loss <= previous_loss * 1.002))
}

pub fn fit_planets_with_contacts(
    observations: &[TrajectoryObservation],
    planets: &[PlanetFit],
    contacts: &[Vec<Point>],
) -> FitResult {
    let coupled_enabled = std::env::var("NW_EXPERIMENT_COUPLED_FIT").ok().as_deref() != Some("0");
    fit_planets_with_contacts_and_coupled(observations, planets, contacts, coupled_enabled)
}

pub fn fit_planets_with_contacts_and_coupled(
    observations: &[TrajectoryObservation],
    planets: &[PlanetFit],
    contacts: &[Vec<Point>],
    coupled_enabled: bool,
) -> FitResult {
    let usable: Vec<&TrajectoryObservation> = observations
        .iter()
        .filter(|obs| {
            let min_pts = 2 + usize::from(obs.terminal_sample);
            obs.path.len() >= min_pts && observation_is_finite(obs)
        })
        .collect();
    if usable.is_empty()
        || planets.is_empty()
        || !planets.iter().all(|planet| {
            planet.x.is_finite()
                && planet.y.is_finite()
                && planet.radius.is_finite()
                && planet.mass.is_finite()
        })
        || (usable.last().unwrap().terminal_sample && usable.len() < 3)
    {
        return FitResult {
            planets: planets.to_vec(),
            initial_loss: 0.0,
            final_loss: 0.0,
            evaluations: 0,
        };
    }

    let holdout_count = (usable.len() / 3).min(4);
    let split = usable.len() - holdout_count;
    let holdout: Vec<PreparedWindow> = usable[split..]
        .iter()
        .map(|observation| PreparedWindow::new(fit_window(observation)))
        .collect();
    let mut candidates: Vec<PreparedWindow> = usable[..split]
        .iter()
        .map(|observation| PreparedWindow::new(fit_window(observation)))
        .collect();
    let mut training = Vec::new();
    if let Some(last) = candidates.pop() {
        training.push(last);
    }
    while !candidates.is_empty() && training.len() < MAX_TRAINING_TRACES {
        let mut best_idx = 0usize;
        let mut best_min_dist = -1.0f64;
        for (i, cand) in candidates.iter().enumerate() {
            let min_dist = training
                .iter()
                .map(|w: &PreparedWindow| {
                    (cand.fit.focus.x - w.fit.focus.x).hypot(cand.fit.focus.y - w.fit.focus.y)
                })
                .fold(f64::INFINITY, f64::min);
            if min_dist > best_min_dist {
                best_min_dist = min_dist;
                best_idx = i;
            }
        }
        training.push(candidates.remove(best_idx));
    }

    let selected = Arc::new(training);
    let mut fitted = planets.to_vec();

    let mut sorted_indices: Vec<usize> = (0..planets.len()).collect();
    sorted_indices.sort_by(|&a, &b| {
        planets[b]
            .mass
            .partial_cmp(&planets[a].mass)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    sorted_indices.truncate(MAX_FITTED_PLANETS);

    let (initial_normal, mut window_losses) =
        trajectory_normal_equations(&selected, &fitted, &sorted_indices);
    let initial_loss = window_losses.iter().sum::<f64>() / window_losses.len().max(1) as f64;
    let mut evaluations = 1usize;

    for pass in 0..2 {
        let mut proposed = fitted.clone();
        let mut normal = if pass == 0 {
            initial_normal.clone()
        } else {
            trajectory_normal_equations(&selected, &fitted, &sorted_indices).0
        };
        add_geometric_regularization(&mut normal, &fitted, contacts, &sorted_indices);
        let mut legacy_staged = || {
        for &index in &sorted_indices {
            if let Some(delta) = solve_normal_equations(normal[index]) {
                proposed[index] = make_planet(
                    fitted[index].x + delta[0],
                    fitted[index].y + delta[1],
                    fitted[index].radius + delta[2],
                );
            }
        }

        let refinement_steps = [(4.0, 2.0), (1.5, 0.6), (0.4, 0.18), (0.12, 0.0)];
        let mut staged = fitted.clone();
        for &index in &sorted_indices {
            let mut remaining_x = proposed[index].x - fitted[index].x;
            let mut remaining_y = proposed[index].y - fitted[index].y;
            let mut remaining_r = proposed[index].radius - fitted[index].radius;
            let (mut x, mut y, mut radius) =
                (fitted[index].x, fitted[index].y, fitted[index].radius);
            for (position_step, radius_step) in refinement_steps {
                let dx = remaining_x.clamp(-position_step, position_step);
                let dy = remaining_y.clamp(-position_step, position_step);
                let dr = remaining_r.clamp(-radius_step, radius_step);
                x += dx;
                y += dy;
                radius += dr;
                remaining_x -= dx;
                remaining_y -= dy;
                remaining_r -= dr;
            }
            staged[index] = make_planet(x, y, radius);
        }
        staged
        };
        let staged = legacy_staged();
        let before = fitted.clone();
        if staged != fitted {
        let affected_window_indices: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter_map(|(window_idx, window)| {
                sorted_indices
                    .iter()
                    .any(|&index| {
                        window.contains(fitted[index].x, fitted[index].y)
                            || window.contains(staged[index].x, staged[index].y)
                    })
                    .then_some(window_idx)
            })
            .collect();
        let affected_windows: Vec<PreparedWindow> = affected_window_indices
            .iter()
            .map(|&index| selected[index].clone())
            .collect();
        let baseline_model_loss = if affected_window_indices.is_empty() {
            0.0
        } else {
            affected_window_indices
                .iter()
                .map(|&index| window_losses[index])
                .sum::<f64>()
                / affected_window_indices.len() as f64
        };
        let baseline = baseline_model_loss + regularization_loss(&fitted, contacts);
        let mut improved = false;
        for factor in [1.0, 0.5, 0.25, 0.125] {
            let mut candidate = fitted.clone();
            for &index in &sorted_indices {
                candidate[index] = make_planet(
                    fitted[index].x + (staged[index].x - fitted[index].x) * factor,
                    fitted[index].y + (staged[index].y - fitted[index].y) * factor,
                    fitted[index].radius
                        + (staged[index].radius - fitted[index].radius) * factor,
                );
            }
            let candidate_window_losses = model_window_losses(&affected_windows, &candidate);
            let candidate_model_loss = if candidate_window_losses.is_empty() {
                0.0
            } else {
                candidate_window_losses.iter().sum::<f64>()
                    / candidate_window_losses.len() as f64
            };
            let candidate_objective =
                candidate_model_loss + regularization_loss(&candidate, contacts);
            evaluations += 1;
            if candidate_objective + 1e-10 < baseline {
                fitted = candidate;
                improved = true;
                for (&window_idx, loss) in affected_window_indices
                    .iter()
                    .zip(candidate_window_losses.into_iter())
                {
                    window_losses[window_idx] = loss;
                }
                break;
            }
        }
        if !improved || fitted == before {
            break;
        }
        } else {
            break;
        }
    }

    if coupled_enabled {
        if let Some(coupled_cand) = coupled::propose(
            &selected,
            &fitted,
            &sorted_indices[..sorted_indices.len().min(8)],
            contacts,
        ) {
            let affected_windows: Vec<PreparedWindow> = selected
                .iter()
                .filter(|window| {
                    sorted_indices.iter().any(|&index| {
                        window.contains(fitted[index].x, fitted[index].y)
                            || window.contains(coupled_cand[index].x, coupled_cand[index].y)
                    })
                })
                .cloned()
                .collect();
            let current_model = model_loss(&affected_windows, &fitted);
            let candidate_model = model_loss(&affected_windows, &coupled_cand);
            let current_objective = current_model + regularization_loss(&fitted, contacts);
            let coupled_objective = candidate_model + regularization_loss(&coupled_cand, contacts);
            evaluations += 2;
            if coupled_objective + 1e-10 < current_objective {
                fitted = coupled_cand;
                window_losses = selected.iter()
                    .map(|window| model_loss(std::slice::from_ref(window), &fitted))
                    .collect();
            }
        }
    }

    let final_loss = window_losses.iter().sum::<f64>() / window_losses.len().max(1) as f64;
    let training_improved = final_loss < initial_loss * 0.999;
    let mut accepted = training_improved;
    if accepted && !holdout.is_empty() {
        let holdout_before = model_loss(&holdout, planets);
        let holdout_after = model_loss(&holdout, &fitted);
        evaluations += 2;
        accepted = holdout_after < holdout_before
            || (holdout_after <= holdout_before * 1.002 && final_loss < initial_loss * 0.98);
    }

    if !accepted {
        return FitResult {
            planets: planets.to_vec(),
            initial_loss,
            final_loss: initial_loss,
            evaluations,
        };
    }

    FitResult {
        planets: fitted,
        initial_loss,
        final_loss,
        evaluations,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        fit_planets_with_contacts, fit_window, removal_preserves_local_trajectory_loss, PlanetFit,
        TrajectoryObservation, DT,
    };
    use crate::protocol::Point;

    #[test]
    fn fit_window_when_terminal_sample_is_player_hit_uses_interior_path() {
        // Given a usable path whose final sample is the player-hit terminal.
        let observation = TrajectoryObservation {
            path: vec![
                Point::new(0.0, 0.0),
                Point::new(1.0, 0.0),
                Point::new(2.0, 0.0),
                Point::new(1000.0, 1000.0),
            ],
            angle: 0.0,
            speed: 1.0,
            terminal_sample: true,
        };

        // When the trajectory is prepared for fitting.
        let window = fit_window(&observation);

        // Then the terminal contact is excluded while all interior points remain.
        assert_eq!(window.path, observation.path[..3]);
    }

    #[test]
    fn local_loss_guard_rejects_removing_real_planet_and_allows_spurious_one() {
        let real = PlanetFit { x: 420.0, y: 360.0, radius: 30.0, mass: 2700.0 };
        let mut observations = Vec::new();
        for (offset, angle, speed) in [(-48.0, 0.0_f64, 10.0), (48.0, 0.0, 12.0), (-52.0, 270.0, 14.0), (52.0, 270.0, 16.0)] {
            let (mut x, mut y) = if angle == 0.0 {
                (real.x - 120.0, real.y + offset)
            } else {
                (real.x + offset, real.y - 120.0)
            };
            let (mut vx, mut vy) = (speed * angle.to_radians().cos(), -speed * angle.to_radians().sin());
            let mut path = vec![Point::new(x, y)];
            for _ in 1..30 {
                for _ in 0..25 {
                    let (ax, ay) = super::acceleration(x, y, &[real]);
                    let nx = x + vx * DT + 0.5 * ax * DT * DT;
                    let ny = y + vy * DT + 0.5 * ay * DT * DT;
                    let (nax, nay) = super::acceleration(nx, ny, &[real]);
                    vx += 0.5 * (ax + nax) * DT;
                    vy += 0.5 * (ay + nay) * DT;
                    x = nx;
                    y = ny;
                }
                path.push(Point::new(x, y));
            }
            observations.push(TrajectoryObservation { path, angle, speed, terminal_sample: false });
        }
        let extra = PlanetFit { x: 455.0, y: 360.0, radius: 20.0, mass: 800.0 };
        assert!(!removal_preserves_local_trajectory_loss(&observations, &[real, extra], 0));
        assert!(removal_preserves_local_trajectory_loss(&observations, &[real, extra], 1));
    }

    #[test]
    fn interior_contact_penetration_does_not_bias_fitted_planet_radius() {
        let truth = [
            PlanetFit { x: 420.0, y: 360.0, radius: 30.0, mass: 2700.0 },
            PlanetFit { x: 860.0, y: 420.0, radius: 24.0, mass: 1382.4 },
        ];
        let mut observations = Vec::new();
        for target in truth.iter().copied() {
            for (horizontal_offset, vertical_offset, angle, speed) in [
                (48.0, None, 0.0_f64, 10.0),
                (-48.0, None, 0.0, 12.0),
                (0.0, Some(52.0), 270.0, 14.0),
                (0.0, Some(-52.0), 270.0, 16.0),
            ]
            .into_iter()
            {
                let (mut x, mut y) = if let Some(vertical_offset) = vertical_offset {
                    (target.x + vertical_offset, target.y - 120.0)
                } else {
                    (target.x - 120.0, target.y + horizontal_offset)
                };
                let (mut vx, mut vy) = (speed * angle.to_radians().cos(), -speed * angle.to_radians().sin());
                let mut path = vec![Point::new(x, y)];
                for _ in 1..30 {
                    for _ in 0..25 {
                        let (ax, ay) = super::acceleration(x, y, &truth);
                        let nx = x + vx * DT + 0.5 * ax * DT * DT;
                        let ny = y + vy * DT + 0.5 * ay * DT * DT;
                        let (nax, nay) = super::acceleration(nx, ny, &truth);
                        vx += 0.5 * (ax + nax) * DT;
                        vy += 0.5 * (ay + nay) * DT;
                        x = nx;
                        y = ny;
                    }
                    path.push(Point::new(x, y));
                }
                observations.push(TrajectoryObservation { path, angle, speed, terminal_sample: false });
            }
        }
        let contacts = truth
            .iter()
            .map(|p| {
                vec![
                    Point::new(p.x + p.radius * 0.9925, p.y),
                    Point::new(p.x - p.radius * 0.9925, p.y),
                ]
            })
            .collect::<Vec<_>>();
        let initial = [
            PlanetFit { radius: 29.75, mass: 29.75_f64.powi(3) / 10.0, ..truth[0] },
            PlanetFit { radius: 23.75, mass: 23.75_f64.powi(3) / 10.0, ..truth[1] },
        ];
        let fit = fit_planets_with_contacts(&observations, &initial, &contacts);
        for (fitted, target) in fit.planets.iter().zip(truth) {
            assert!((fitted.radius - target.radius).abs() <= 0.05, "radius: {fitted:?}");
            assert!((fitted.mass / target.mass - 1.0).abs() < 0.005, "mass: {fitted:?}");
        }
    }

}
