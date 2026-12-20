//! Experimental planner for shots that leave the player and later return to hit
//! their own launch point. The server permits self-hits once a missile has
//! travelled more than `playerSize + 1` from its source, so this module
//! reproduces the server's Verlet step and collision ordering before proposing
//! an opt-in self-kill shot.

use crate::protocol::{
    format_speed_value, wire_angle_4dp, Planet, Point, ARENA_MARGIN, BATTLEFIELD_H, BATTLEFIELD_W,
    PLAYER_RADIUS,
};
use crate::strategy::{gravity_acc_at, ShotPlan};

const SEGMENT_DT: f64 = 0.04;
#[cfg(test)]
const MAX_FLIGHT_SUBSTEPS: usize = 1_200;
const UPHILL_MAX_SUBSTEPS: usize = 900;
const FALLBACK_MAX_SUBSTEPS: usize = 900;
const LEFT_SOURCE_DISTANCE: f64 = PLAYER_RADIUS + 1.0;
const MIN_SELF_KILL_ENERGY: f64 = 0.25;
const DEBRIS_SPEED_AVOID_CENTER: f64 = 3.0;
const DEBRIS_SPEED_AVOID_HALF_WIDTH: f64 = 0.05;
const UPHILL_SPEED_MULTIPLIERS: [f64; 8] = [1.0, 1.06, 1.14, 1.25, 1.4, 1.65, 2.0, 0.94];
const UPHILL_COARSE_STEP_DEG: f64 = 0.5;
const UPHILL_COARSE_HALF_STEPS: i32 = 30;
const UPHILL_MISS_LIMIT: f64 = 30.0;
const UPHILL_REFINE_STEPS_DEG: [f64; 3] = [0.1, 0.02, 0.004];
const FALLBACK_SPEEDS: [f64; 7] = [2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 15.0];
const FALLBACK_COARSE_STEP_DEG: f64 = 4.0;
const FALLBACK_COARSE_COUNT: usize = 90;
const FALLBACK_CANDIDATES: usize = 2;
const FALLBACK_MISS_LIMIT: f64 = 100.0;
const FALLBACK_REFINE_STEPS_DEG: [f64; 4] = [0.5, 0.08, 0.01, 0.002];

#[derive(Debug, Clone, Copy)]
struct TrajectoryEval {
    hit: bool,
    miss: f64,
    frame: usize,
}

fn check_other_players_hit(position: Point, others: &[Point]) -> bool {
    let radius_sq = PLAYER_RADIUS * PLAYER_RADIUS;
    others.iter().any(|other| {
        let dx = position.x - other.x;
        let dy = position.y - other.y;
        dx * dx + dy * dy <= radius_sq
    })
}

fn simulate_self_return_bounded(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    angle: f64,
    speed: f64,
    max_substeps: usize,
) -> TrajectoryEval {
    let mut x = origin.x;
    let mut y = origin.y;
    let rad = angle.to_radians();
    let mut vx = speed * rad.cos();
    let mut vy = -speed * rad.sin();
    let (mut ax, mut ay) = gravity_acc_at(origin, planets);
    let mut left_source = false;
    let mut prior_dist_sq = 0.0;
    let mut best_miss = f64::INFINITY;
    let mut best_frame = 0usize;

    for frame in 1..=max_substeps {
        let nx = x + vx * SEGMENT_DT + 0.5 * ax * SEGMENT_DT * SEGMENT_DT;
        let ny = y + vy * SEGMENT_DT + 0.5 * ay * SEGMENT_DT * SEGMENT_DT;
        let (nax, nay) = gravity_acc_at(Point::new(nx, ny), planets);
        let nvx = vx + 0.5 * (ax + nax) * SEGMENT_DT;
        let nvy = vy + 0.5 * (ay + nay) * SEGMENT_DT;

        for planet in planets {
            let dx = nx - planet.x;
            let dy = ny - planet.y;
            if dx * dx + dy * dy <= planet.radius * planet.radius {
                return TrajectoryEval {
                    hit: false,
                    miss: best_miss,
                    frame: best_frame,
                };
            }
        }

        let dx_source = nx - origin.x;
        let dy_source = ny - origin.y;
        let dist_sq = dx_source * dx_source + dy_source * dy_source;
        if left_source && dist_sq <= PLAYER_RADIUS * PLAYER_RADIUS {
            return TrajectoryEval {
                hit: true,
                miss: dist_sq.sqrt(),
                frame,
            };
        }
        if left_source && check_other_players_hit(Point::new(nx, ny), other_players) {
            return TrajectoryEval {
                hit: false,
                miss: best_miss,
                frame: best_frame,
            };
        }
        if left_source && dist_sq < prior_dist_sq {
            let distance = dist_sq.sqrt();
            if distance < best_miss {
                best_miss = distance;
                best_frame = frame;
            }
        }
        if !left_source && dist_sq > LEFT_SOURCE_DISTANCE * LEFT_SOURCE_DISTANCE {
            left_source = true;
        }
        prior_dist_sq = dist_sq;

        if !(-ARENA_MARGIN..=BATTLEFIELD_W + ARENA_MARGIN).contains(&nx) {
            return TrajectoryEval {
                hit: false,
                miss: best_miss,
                frame: best_frame,
            };
        }
        if !(-ARENA_MARGIN..=BATTLEFIELD_H + ARENA_MARGIN).contains(&ny) {
            return TrajectoryEval {
                hit: false,
                miss: best_miss,
                frame: best_frame,
            };
        }

        x = nx;
        y = ny;
        vx = nvx;
        vy = nvy;
        ax = nax;
        ay = nay;
    }

    TrajectoryEval {
        hit: false,
        miss: best_miss,
        frame: best_frame,
    }
}

#[cfg(test)]
fn simulate_self_return(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    angle: f64,
    speed: f64,
) -> TrajectoryEval {
    simulate_self_return_bounded(
        origin,
        planets,
        other_players,
        angle,
        speed,
        MAX_FLIGHT_SUBSTEPS,
    )
}

fn verified_plan(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    raw_angle: f64,
    speed: f64,
    max_substeps: usize,
) -> Option<ShotPlan> {
    let (_, wire_speed) = format_speed_value(speed);
    let wire_angle = wire_angle_4dp(raw_angle);
    let eval = simulate_self_return_bounded(
        origin,
        planets,
        other_players,
        wire_angle,
        wire_speed,
        max_substeps,
    );
    if !eval.hit {
        return None;
    }
    let mut plan = ShotPlan::new(wire_angle, wire_speed, false, origin);
    plan.flight_frames = eval.frame as f64 * SEGMENT_DT;
    Some(plan)
}

#[derive(Debug, Clone, Copy)]
struct RefineConfig<'a> {
    steps: &'a [f64],
    half_width: i32,
    max_substeps: usize,
}

fn refine_candidate(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    seed_angle: f64,
    wire_speed: f64,
    config: RefineConfig<'_>,
) -> Option<ShotPlan> {
    let mut best_angle = seed_angle;
    let initial = simulate_self_return_bounded(
        origin,
        planets,
        other_players,
        best_angle,
        wire_speed,
        config.max_substeps,
    );
    if initial.hit {
        if let Some(plan) = verified_plan(
            origin,
            planets,
            other_players,
            best_angle,
            wire_speed,
            config.max_substeps,
        ) {
            return Some(plan);
        }
    }
    let mut best_miss = initial.miss;
    for &step in config.steps {
        let center = best_angle;
        let mut improved = false;
        for offset in -config.half_width..=config.half_width {
            if offset == 0 {
                continue;
            }
            let angle = center + offset as f64 * step;
            let eval = simulate_self_return_bounded(
                origin,
                planets,
                other_players,
                angle,
                wire_speed,
                config.max_substeps,
            );
            if eval.hit {
                if let Some(plan) = verified_plan(
                    origin,
                    planets,
                    other_players,
                    angle,
                    wire_speed,
                    config.max_substeps,
                ) {
                    return Some(plan);
                }
            }
            if eval.miss < best_miss {
                best_miss = eval.miss;
                best_angle = angle;
                improved = true;
            }
        }
        if !improved && best_miss.is_infinite() {
            break;
        }
    }
    verified_plan(
        origin,
        planets,
        other_players,
        best_angle,
        wire_speed,
        config.max_substeps,
    )
}

fn sanitize_candidate_speed(raw_speed: f64, energy: f64) -> Option<f64> {
    if !raw_speed.is_finite() || raw_speed < MIN_SELF_KILL_ENERGY {
        return None;
    }
    let mut rounded = (raw_speed * 100.0).ceil() / 100.0;
    if (rounded - DEBRIS_SPEED_AVOID_CENTER).abs() <= DEBRIS_SPEED_AVOID_HALF_WIDTH {
        let nudged = DEBRIS_SPEED_AVOID_CENTER + DEBRIS_SPEED_AVOID_HALF_WIDTH + 0.05;
        if nudged <= energy + 1e-9 {
            rounded = nudged;
        } else {
            rounded = DEBRIS_SPEED_AVOID_CENTER - DEBRIS_SPEED_AVOID_HALF_WIDTH - 0.05;
        }
    }
    let (_, wire_speed) = format_speed_value(rounded);
    (wire_speed >= MIN_SELF_KILL_ENERGY && wire_speed <= energy + 1e-9).then_some(wire_speed)
}

fn find_direct_uphill_plan(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    energy: f64,
) -> Option<ShotPlan> {
    let (ax, ay) = gravity_acc_at(origin, planets);
    let amag = ax.hypot(ay);
    if !amag.is_finite() || amag <= 1e-4 {
        return None;
    }
    // Velocity is (v*cos(a), -v*sin(a)); firing opposite (ax, ay) uses atan2(ay, -ax).
    let uphill_deg = ay.atan2(-ax).to_degrees().rem_euclid(360.0);
    // Minimum speed for apex > LEFT_SOURCE_DISTANCE (5.0) under constant gravity a is sqrt(10*a).
    let v_base = (10.8 * amag).sqrt().max(MIN_SELF_KILL_ENERGY);

    let mut speeds: Vec<f64> = Vec::with_capacity(UPHILL_SPEED_MULTIPLIERS.len());
    for &mult in &UPHILL_SPEED_MULTIPLIERS {
        if let Some(ws) = sanitize_candidate_speed(v_base * mult, energy) {
            if !speeds.iter().any(|&prev| (prev - ws).abs() < 1e-6) {
                speeds.push(ws);
            }
        }
    }

    for wire_speed in speeds {
        let mut best_near: Option<(f64, f64)> = None;
        for step_mag in 0..=UPHILL_COARSE_HALF_STEPS {
            let signs: &[i32] = if step_mag == 0 { &[0] } else { &[1, -1] };
            for &sign in signs {
                let angle = uphill_deg + (sign * step_mag) as f64 * UPHILL_COARSE_STEP_DEG;
                let eval = simulate_self_return_bounded(
                    origin,
                    planets,
                    other_players,
                    angle,
                    wire_speed,
                    UPHILL_MAX_SUBSTEPS,
                );
                if eval.hit {
                    if let Some(plan) = verified_plan(
                        origin,
                        planets,
                        other_players,
                        angle,
                        wire_speed,
                        UPHILL_MAX_SUBSTEPS,
                    ) {
                        return Some(plan);
                    }
                }
                if eval.miss <= UPHILL_MISS_LIMIT
                    && best_near.is_none_or(|(best_miss, _)| eval.miss < best_miss)
                {
                    best_near = Some((eval.miss, angle));
                }
            }
        }
        if let Some((_, seed_angle)) = best_near {
            if let Some(plan) = refine_candidate(
                origin,
                planets,
                other_players,
                seed_angle,
                wire_speed,
                RefineConfig {
                    steps: &UPHILL_REFINE_STEPS_DEG,
                    half_width: 5,
                    max_substeps: UPHILL_MAX_SUBSTEPS,
                },
            ) {
                return Some(plan);
            }
        }
    }
    None
}

/// Find a fast, low-energy shot that returns to `origin` and self-hits under server physics.
/// Prioritizes direct-uphill low-speed drop-backs (sub-millisecond) before falling back to
/// a bounded coarse sweep for near-zero-gravity saddle points.
pub fn find_self_kill_plan(
    origin: Point,
    planets: &[Planet],
    other_players: &[Point],
    energy: f64,
) -> Option<ShotPlan> {
    if planets.is_empty() || !energy.is_finite() || energy < MIN_SELF_KILL_ENERGY {
        return None;
    }

    if let Some(plan) = find_direct_uphill_plan(origin, planets, other_players, energy) {
        return Some(plan);
    }

    let mut speeds: Vec<f64> = FALLBACK_SPEEDS
        .iter()
        .filter_map(|&speed| sanitize_candidate_speed(speed, energy))
        .collect();
    speeds.sort_by(f64::total_cmp);
    speeds.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    for wire_speed in speeds {
        let mut candidates: Vec<(f64, f64)> = Vec::new();
        for step in 0..FALLBACK_COARSE_COUNT {
            let angle = step as f64 * FALLBACK_COARSE_STEP_DEG;
            let eval = simulate_self_return_bounded(
                origin,
                planets,
                other_players,
                angle,
                wire_speed,
                FALLBACK_MAX_SUBSTEPS,
            );
            if eval.hit {
                if let Some(plan) = verified_plan(
                    origin,
                    planets,
                    other_players,
                    angle,
                    wire_speed,
                    FALLBACK_MAX_SUBSTEPS,
                ) {
                    return Some(plan);
                }
            }
            if eval.miss <= FALLBACK_MISS_LIMIT {
                candidates.push((eval.miss, angle));
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.truncate(FALLBACK_CANDIDATES);

        for (_, seed_angle) in candidates {
            if let Some(plan) = refine_candidate(
                origin,
                planets,
                other_players,
                seed_angle,
                wire_speed,
                RefineConfig {
                    steps: &FALLBACK_REFINE_STEPS_DEG,
                    half_width: 5,
                    max_substeps: FALLBACK_MAX_SUBSTEPS,
                },
            ) {
                return Some(plan);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_plan_without_planets() {
        assert!(find_self_kill_plan(Point::new(100.0, 100.0), &[], &[], 20.0).is_none());
    }

    #[test]
    fn short_return_near_miss_survives_later_planet_collision() {
        // The C server integrator passes 4.265 units from the source at step
        // 144, then reaches the planet at 227, without ever going 100 units out.
        let origin = Point::new(100.0, 100.0);
        let planets = [Planet::new(150.0, 100.0, 20.0, 5000.0)];
        let result = simulate_self_return(origin, &planets, &[], 170.0, 5.0);
        assert!(!result.hit);
        assert_eq!(result.frame, 144);
        assert!((result.miss - 4.265_056_971).abs() < 1e-8);
    }

    #[test]
    fn wire_verified_short_return_matches_server_hit_time() {
        let origin = Point::new(100.0, 100.0);
        let planets = [Planet::new(150.0, 100.0, 20.0, 5000.0)];
        let plan = verified_plan(origin, &planets, &[], 175.000_01, 5.0, MAX_FLIGHT_SUBSTEPS)
            .expect("the C integrator hits the source at substep 128");
        assert_eq!(plan.angle, 175.0);
        assert!((plan.flight_frames - 5.12).abs() < 1e-9);
    }

    #[test]
    fn weak_edge_gravity_finds_fast_low_energy_uphill_return() {
        // Weak edge-like gravity (~0.25) where speed=5.0 took >40 frames or failed.
        let origin = Point::new(200.0, 20.0);
        let planets = [Planet::new(500.0, 220.0, 35.0, 32500.0)];
        let plan = find_self_kill_plan(origin, &planets, &[], 3.5)
            .expect("uphill low-speed return should succeed even with low leftover energy");
        assert!(plan.speed <= 3.5);
        assert!(
            plan.flight_frames < 22.0,
            "expected fast return, got {} frames",
            plan.flight_frames
        );
        let verify = simulate_self_return(origin, &planets, &[], plan.angle, plan.speed);
        assert!(verify.hit);
    }
}
