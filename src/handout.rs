//! Handout-driven aiming methods and their small immutable inputs.

use std::collections::HashMap;

use crate::aim_feedback::AimFeedback;
use crate::gravity::GravityField;
use crate::protocol::{Planet, Point, ENERGY_RESERVE, PLAYER_RADIUS};
use crate::strategy::{count_path_slingshots, AimContext, ShotPlan};

pub const HANDOUT_MODE_ENV: &str = "NW_HANDOUT_MODE";
pub const REVERSE_TRACE_RADIUS: f64 = 12.0;
pub const REVERSE_TRACE_MAX_POINTS: usize = 1999;
pub const ZERO_DISPLACEMENT: f64 = 0.01;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoutMode {
    Off,
    Handout,
    Combined,
}

impl HandoutMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Handout => "handout",
            Self::Combined => "combined",
        }
    }
}

pub fn handout_mode() -> HandoutMode {
    match std::env::var(HANDOUT_MODE_ENV).ok().as_deref() {
        Some("handout") => HandoutMode::Handout,
        Some("combined") => HandoutMode::Combined,
        _ => HandoutMode::Off,
    }
}

pub fn handout_active(mode: HandoutMode, use_planets: bool) -> bool {
    match mode {
        HandoutMode::Off => false,
        HandoutMode::Handout => true,
        HandoutMode::Combined => !use_planets,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExternalArc {
    pub shooter_pid: u32,
    pub origin: Point,
    pub angle: f64,
    pub speed: f64,
    pub path: Vec<Point>,
    pub expires_at: f64,
}

#[derive(Debug, Clone)]
pub struct ReverseInput {
    pub context: AimContext,
    pub arcs: Vec<ExternalArc>,
    pub players: Vec<(u32, Point)>,
    pub own_id: Option<u32>,
    pub energy: f64,
    pub planets: Vec<Planet>,
}

fn distance_to(a: Point, b: Point) -> f64 {
    (a.x - b.x).hypot(a.y - b.y)
}

/// Reverse eligible observed trajectories passing near the current origin.
pub fn reverse_trace_candidates(data: &ReverseInput) -> Vec<ShotPlan> {
    let current_players: HashMap<u32, Point> = data.players.iter().copied().collect();
    let mut plans: Vec<(f64, ShotPlan)> = Vec::new();
    for arc in &data.arcs {
        let Some(&player_position) = current_players.get(&arc.shooter_pid) else {
            continue;
        };
        if Some(arc.shooter_pid) == data.own_id
            || !arc.origin.is_finite()
            || !data.context.origin.is_finite()
            || !data.energy.is_finite()
            || !player_position.is_finite()
            || distance_to(player_position, arc.origin) > PLAYER_RADIUS
            || arc.path.len() < 5
            || arc.path.len() >= REVERSE_TRACE_MAX_POINTS
            || !arc.angle.is_finite()
            || !arc.speed.is_finite()
            || !arc.expires_at.is_finite()
            || !arc.path.iter().all(|p| p.is_finite())
        {
            continue;
        }
        let mut closest_index = 1usize;
        let mut best_dist = f64::INFINITY;
        for i in 1..(arc.path.len() - 1) {
            let d = distance_to(arc.path[i], data.context.origin);
            if d < best_dist {
                best_dist = d;
                closest_index = i;
            }
        }
        let approach = best_dist;
        if approach > REVERSE_TRACE_RADIUS {
            continue;
        }
        let before = arc.path[closest_index - 1];
        let after = arc.path[closest_index + 1];
        let vx = (after.x - before.x) * 0.5;
        let vy = (after.y - before.y) * 0.5;
        let reverse_speed = vx.hypot(vy).clamp(0.0, 50.0);
        if !vx.is_finite() || !vy.is_finite() || !reverse_speed.is_finite() {
            continue;
        }
        if reverse_speed + ENERGY_RESERVE > data.energy {
            continue;
        }
        let mut reversed_path: Vec<Point> = arc.path[..=closest_index].to_vec();
        reversed_path.reverse();
        let slingshots = if data.planets.is_empty() {
            0
        } else {
            count_path_slingshots(&reversed_path, &data.planets, Some(arc.origin))
        };
        if slingshots < data.context.min_slingshots {
            continue;
        }
        let Some(&target) = data
            .context
            .enemies
            .iter()
            .find(|&&point| distance_to(point, arc.origin) <= PLAYER_RADIUS)
        else {
            continue;
        };
        let angle = vy.atan2(-vx).to_degrees().rem_euclid(360.0);
        let mut plan = ShotPlan::new(angle, reverse_speed, false, target);
        plan.slingshots = slingshots;
        if !plans.iter().any(|(_, existing)| existing == &plan) {
            plans.push((approach, plan));
        }
    }
    plans.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.1.speed
                    .partial_cmp(&b.1.speed)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    plans.into_iter().map(|(_, p)| p).collect()
}

/// Infer local launch acceleration from the first completed trace step.
pub fn drop_acceleration(origin: Point, path: &[Point]) -> Option<Point> {
    if path.len() < 2 || distance_to(path[0], origin) > 1.0 {
        return None;
    }
    let acc = Point::new(2.0 * (path[1].x - origin.x), 2.0 * (path[1].y - origin.y));
    if !acc.is_finite() || (path[1].x - origin.x).hypot(path[1].y - origin.y) < ZERO_DISPLACEMENT {
        return None;
    }
    Some(acc)
}

/// Return AimFeedback's same-origin engagement correction, if one is ready.
pub fn empirical_plan(
    feedback: &mut AimFeedback,
    context: &AimContext,
    energy: f64,
    min_speed: f64,
    obstacles: &[(f64, f64, f64)],
    gravity: &mut GravityField,
) -> Option<ShotPlan> {
    let (plan, _wait) = feedback.engagement_plan(
        context,
        energy,
        ENERGY_RESERVE,
        min_speed,
        Some(gravity),
        obstacles,
    );
    plan
}
