//! Nonlinear trajectory-window fitting for refining inferred hidden planets in parallel.

use std::sync::Arc;

use crate::protocol::{Point, BATTLEFIELD_H, BATTLEFIELD_W};
use crate::thread_pool::global_pool;

const DT: f64 = 1.0 / 25.0;
const MAX_PATH_POINTS: usize = 96;
const MAX_TRAINING_TRACES: usize = 4;
const LATE_WINDOW_POINTS: usize = 32;
const MAX_FITTED_PLANETS: usize = 4;
const MAX_POSITION_ERROR_SQ: f64 = 400.0;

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
    let mut errors = Vec::with_capacity(path.len() - 1);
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
        errors.push(error.min(MAX_POSITION_ERROR_SQ));
        if collided {
            while errors.len() < path.len() - 1 {
                errors.push(MAX_POSITION_ERROR_SQ);
            }
            break;
        }
        if ![x, y, vx, vy, ax, ay].iter().all(|v| v.is_finite()) {
            return MAX_POSITION_ERROR_SQ;
        }
    }
    if errors.is_empty() {
        0.0
    } else {
        errors.iter().sum::<f64>() / errors.len() as f64
    }
}

fn model_loss(windows: &[FitWindow], planets: &[PlanetFit]) -> f64 {
    if windows.is_empty() {
        return 0.0;
    }
    windows.iter().map(|w| window_loss(w, planets)).sum::<f64>() / windows.len() as f64
}

fn variants(planet: PlanetFit, scale: f64) -> Vec<PlanetFit> {
    const DELTAS: [(f64, f64, f64); 14] = [
        (-12.0, 0.0, 0.0),
        (12.0, 0.0, 0.0),
        (0.0, -12.0, 0.0),
        (0.0, 12.0, 0.0),
        (-12.0, -4.0, 0.0),
        (-12.0, 4.0, 0.0),
        (12.0, -4.0, 0.0),
        (12.0, 4.0, 0.0),
        (-4.0, -12.0, 0.0),
        (-4.0, 12.0, 0.0),
        (4.0, -12.0, 0.0),
        (4.0, 12.0, 0.0),
        (0.0, 0.0, -3.0),
        (0.0, 0.0, 3.0),
    ];
    let mut out = Vec::with_capacity(14);
    for (dx, dy, dr) in DELTAS {
        let radius = (planet.radius + dr * scale).clamp(20.0, 40.0);
        let x = (planet.x + dx * scale).clamp(radius, BATTLEFIELD_W - radius);
        let y = (planet.y + dy * scale).clamp(radius, BATTLEFIELD_H - radius);
        out.push(PlanetFit {
            x,
            y,
            radius,
            mass: radius.powi(3) / 10.0,
        });
    }
    out
}

struct VariantEvalCtx {
    windows: Arc<Vec<FitWindow>>,
    base_planets: Vec<PlanetFit>,
    target_idx: usize,
    candidates: Vec<PlanetFit>,
}

pub fn fit_planets_to_trajectories(
    observations: &[TrajectoryObservation],
    planets: &[PlanetFit],
) -> FitResult {
    let usable: Vec<&TrajectoryObservation> = observations
        .iter()
        .filter(|obs| {
            let min_pts = 2 + usize::from(obs.terminal_sample);
            obs.path.len() >= min_pts && obs.angle.is_finite() && obs.speed.is_finite()
        })
        .collect();
    if usable.is_empty()
        || planets.is_empty()
        || (usable.last().unwrap().terminal_sample && usable.len() < 3)
    {
        return FitResult {
            planets: planets.to_vec(),
            initial_loss: 0.0,
            final_loss: 0.0,
            evaluations: 0,
        };
    }

    let holdout_count = (usable.len() / 3).min(2);
    let split = usable.len() - holdout_count;
    let holdout: Vec<FitWindow> = usable[split..].iter().map(|o| fit_window(o)).collect();
    let mut candidates: Vec<FitWindow> = usable[..split].iter().map(|o| fit_window(o)).collect();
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
                .map(|w| (cand.focus.x - w.focus.x).hypot(cand.focus.y - w.focus.y))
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
    let initial_loss = model_loss(&selected, planets);
    let mut evaluations = 1usize;

    let mut sorted_indices: Vec<usize> = (0..planets.len()).collect();
    sorted_indices.sort_by(|&a, &b| {
        planets[b]
            .mass
            .partial_cmp(&planets[a].mass)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    sorted_indices.truncate(MAX_FITTED_PLANETS);

    let pool = global_pool();
    for scale in [1.0, 1.0, 0.5, 0.25] {
        for &index in &sorted_indices {
            let current = fitted[index];
            let mut best = current;
            let mut best_loss = model_loss(&selected, &fitted);
            evaluations += 1;
            let cands = variants(current, scale);
            let n_cands = cands.len();
            let ctx = Arc::new(VariantEvalCtx {
                windows: Arc::clone(&selected),
                base_planets: fitted.clone(),
                target_idx: index,
                candidates: cands,
            });
            let losses = pool.par_map(n_cands, 2, ctx, |ctx, i| {
                let mut trial = ctx.base_planets.clone();
                trial[ctx.target_idx] = ctx.candidates[i];
                model_loss(&ctx.windows, &trial)
            });
            evaluations += n_cands;
            let original_best_loss = best_loss;
            let cand_list = variants(current, scale);
            for (cand, loss) in cand_list.into_iter().zip(losses) {
                if loss < best_loss && loss < original_best_loss * 0.995 {
                    best = cand;
                    best_loss = loss;
                }
            }
            fitted[index] = best;
        }
    }

    let final_loss = model_loss(&selected, &fitted);
    if !holdout.is_empty() && final_loss < initial_loss {
        for window in &holdout {
            let before = window_loss(window, planets);
            let after = window_loss(window, &fitted);
            evaluations += 2;
            if after >= before * 0.995 {
                return FitResult {
                    planets: planets.to_vec(),
                    initial_loss,
                    final_loss: initial_loss,
                    evaluations,
                };
            }
        }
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
    use super::{fit_window, TrajectoryObservation};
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
}
