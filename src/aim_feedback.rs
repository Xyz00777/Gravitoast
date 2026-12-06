//! Local angle correction from measured own-shot misses, never shared between bots.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};

use crate::gravity::GravityField;
use crate::protocol::{
    angle_delta_deg, canon_f64_bits, Planet, Point, BATTLEFIELD_H, BATTLEFIELD_W, PLAYER_RADIUS,
};
use crate::strategy::{
    count_path_slingshots, eval_hidden_batch_par, eval_hidden_single, sync_hidden_grid, AimContext,
    ShotPlan,
};

pub const PROBE_OFFSETS: &[f64] = &[3.0, -3.0, 7.0, -7.0, 14.0, -14.0, 24.0, -24.0, 38.0, -38.0];
pub const ATTEMPT_MEMORY: usize = 16;
pub const FEEDBACK_MATCH_RADIUS: f64 = 1.6;
pub const ANGLE_MATCH_RADIUS: f64 = 0.5;
pub const SECANT_MAX_STEP: f64 = 2.2;
pub const ENGAGE_RADIUS: f64 = 42.0;
pub const ENGAGE_MAX_STALL: usize = 3;
pub const ENGAGE_MAX_STEP: f64 = 3.5;
pub const ENGAGE_HISTORY: usize = 10;
pub const SPEED_MATCH_TOLERANCE: f64 = 0.6;
const MAX_TRACKED_KEYS: usize = 64;

#[derive(Debug, Clone, Copy)]
pub struct ShotKey {
    pub origin: Point,
    pub target: Point,
    pub speed: f64,
}

#[cfg(test)]
mod tests {
    use super::{AimFeedback, ShotKey, ENGAGE_MAX_STALL};
    use crate::protocol::Point;
    use crate::strategy::{AimContext, ShotPlan};

    #[test]
    fn reject_engagement_discards_unfired_attempt_and_counts_stall() {
        let origin = Point::new(100.0, 100.0);
        let target = Point::new(300.0, 100.0);
        let context = AimContext::new(origin, vec![target], 0, 0);
        let plan = ShotPlan::new(0.0, 50.0, true, target);
        let path = [origin, Point::new(200.0, 96.0), Point::new(320.0, 89.0)];
        let mut feedback = AimFeedback::new();
        feedback.observe(&context, &plan, &path, &[]).unwrap();
        let key = ShotKey::for_plan(&context, &plan);
        for _ in 0..ENGAGE_MAX_STALL {
            feedback.record_attempt(key, 1.0);
            feedback.reject_engagement(&context);
            assert!(feedback.attempts.get(&key).is_none_or(|records| records.iter().all(|attempt| attempt.miss.is_some())));
        }
        assert!(feedback.is_engagement_stalled(&key, 0));
    }
}

impl ShotKey {
    pub fn new(origin: Point, target: Point, speed: f64) -> Self {
        Self {
            origin,
            target,
            speed,
        }
    }

    pub fn for_plan(context: &AimContext, plan: &ShotPlan) -> Self {
        Self {
            origin: context.origin,
            target: plan.target,
            speed: plan.speed,
        }
    }
}

impl PartialEq for ShotKey {
    fn eq(&self, other: &Self) -> bool {
        self.origin == other.origin && self.target == other.target && self.speed == other.speed
    }
}

impl Eq for ShotKey {}

impl Hash for ShotKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.origin.hash(state);
        self.target.hash(state);
        canon_f64_bits(self.speed).hash(state);
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotOutcome {
    pub key: ShotKey,
    pub angle: f64,
    pub signed_miss: f64,
    pub distance: f64,
    pub axial_miss: f64,
    pub shortfall: bool,
    pub learned_field: bool,
}

#[derive(Debug, Clone)]
struct AttemptRecord {
    angle: f64,
    miss: Option<f64>,
}

/// Measure the lateral miss `(signed_miss, closest_distance)`, or explain why the trace cannot be measured.
pub fn evaluate_miss(key: &ShotKey, path: &[Point]) -> (Option<(f64, f64)>, String) {
    if path.len() < 3 {
        return (None, format!("trace has only {} points", path.len()));
    }
    let start_gap = (path[0].x - key.origin.x).hypot(path[0].y - key.origin.y);
    if start_gap > 1.0 {
        return (
            None,
            format!("trace starts {start_gap:.2} units away from the launch origin"),
        );
    }
    let dx = key.target.x - key.origin.x;
    let dy = key.target.y - key.origin.y;
    let distance = dx.hypot(dy);
    if distance <= PLAYER_RADIUS {
        return (
            None,
            "launch target lies within the player radius of the origin".to_string(),
        );
    }
    let ux = dx / distance;
    let uy = dy / distance;
    let mut closest = path[0];
    let mut closest_distance = distance;
    let mut closest_index = 0usize;
    let mut closest_sux = ux;
    let mut closest_suy = uy;

    for (index, pair) in path.windows(2).enumerate() {
        let start = pair[0];
        let end = pair[1];
        let sx = end.x - start.x;
        let sy = end.y - start.y;
        let length_sq = sx * sx + sy * sy;
        let fraction = if length_sq == 0.0 {
            0.0
        } else {
            (((key.target.x - start.x) * sx + (key.target.y - start.y) * sy) / length_sq)
                .clamp(0.0, 1.0)
        };
        let point = Point::new(start.x + fraction * sx, start.y + fraction * sy);
        let miss = (point.x - key.target.x).hypot(point.y - key.target.y);
        if miss < closest_distance {
            closest = point;
            closest_distance = miss;
            closest_index = index + 1;
            if length_sq > 0.0 {
                let seg_len = length_sq.sqrt();
                closest_sux = sx / seg_len;
                closest_suy = sy / seg_len;
            }
        }
    }

    let ex = closest.x - key.target.x;
    let ey = closest.y - key.target.y;
    let axial = ex * ux + ey * uy;
    let local_axial = ex * closest_sux + ey * closest_suy;
    let passed_target = closest_index < path.len() - 1;
    let tolerance = 32.0f64.max(distance * 0.15);
    let curved_pass = passed_target && local_axial.abs() <= 25.0 && closest_distance <= 100.0;
    if axial.abs() > tolerance && !curved_pass && closest_distance > PLAYER_RADIUS + 2.0 {
        let where_str = if closest_index == 0 {
            "trace start"
        } else if closest_index >= path.len() - 2 {
            "trace end"
        } else {
            "mid-trace"
        };
        return (
            None,
            format!(
                "closest approach {closest_distance:.1} units, {axial:+.1} off the target plane \
                 (tolerance {tolerance:.1}, nearest point at {where_str}, {} points)",
                path.len()
            ),
        );
    }

    // Use the local trajectory tangent when aligned with forward flight so curved trajectories
    // retain their full perpendicular miss magnitude instead of cos(phi) attenuation.
    let signed_miss = if closest_sux * ux + closest_suy * uy >= -0.25 {
        closest_sux * ey - closest_suy * ex
    } else {
        ux * ey - uy * ex
    };
    (Some((signed_miss, closest_distance)), String::new())
}

pub fn miss_geometry(key: &ShotKey, path: &[Point]) -> (f64, bool) {
    if path.len() < 2 {
        return (0.0, false);
    }
    let dx = key.target.x - key.origin.x;
    let dy = key.target.y - key.origin.y;
    let distance = dx.hypot(dy);
    if distance <= PLAYER_RADIUS {
        return (0.0, false);
    }
    let ux = dx / distance;
    let uy = dy / distance;
    let mut best_distance = f64::INFINITY;
    let mut closest_index = 0usize;
    let mut closest = path[0];
    for (index, pair) in path.windows(2).enumerate() {
        let start = pair[0];
        let end = pair[1];
        let sx = end.x - start.x;
        let sy = end.y - start.y;
        let ss = sx * sx + sy * sy;
        let t = if ss == 0.0 {
            0.0
        } else {
            (((key.target.x - start.x) * sx + (key.target.y - start.y) * sy) / ss).clamp(0.0, 1.0)
        };
        let point = Point::new(start.x + t * sx, start.y + t * sy);
        let d = (point.x - key.target.x).hypot(point.y - key.target.y);
        if d < best_distance {
            best_distance = d;
            closest = point;
            closest_index = index + 1;
        }
    }
    let axial = (closest.x - key.target.x) * ux + (closest.y - key.target.y) * uy;
    let passed_target = path
        .iter()
        .any(|p| (p.x - key.origin.x) * ux + (p.y - key.origin.y) * uy >= distance);
    let mut shortfall = (!passed_target && path.len() < 1999) || axial < -PLAYER_RADIUS;
    if passed_target && closest_index < path.len() - 2 {
        shortfall = false;
    }
    (axial, shortfall)
}

pub fn measure_miss(key: &ShotKey, path: &[Point]) -> Option<(f64, f64)> {
    evaluate_miss(key, path).0
}

#[derive(Debug, Clone)]
pub struct AimFeedback {
    observations: HashMap<ShotKey, Vec<ShotOutcome>>,
    obs_order: VecDeque<ShotKey>,
    attempts: HashMap<ShotKey, Vec<AttemptRecord>>,
    attempt_order: VecDeque<ShotKey>,
    probe_streak: HashMap<ShotKey, usize>,
    crashed_angles: HashMap<Point, Vec<(f64, f64)>>,
    history: HashMap<ShotKey, Vec<ShotOutcome>>,
    best_outcome: HashMap<ShotKey, ShotOutcome>,
    best_order: VecDeque<ShotKey>,
    engage_stall: HashMap<ShotKey, usize>,
    recent_shots: VecDeque<(f64, f64, f64, f64)>,
}

impl Default for AimFeedback {
    fn default() -> Self {
        Self::new()
    }
}

impl AimFeedback {
    pub fn new() -> Self {
        Self {
            observations: HashMap::new(),
            obs_order: VecDeque::new(),
            attempts: HashMap::new(),
            attempt_order: VecDeque::new(),
            probe_streak: HashMap::new(),
            crashed_angles: HashMap::new(),
            history: HashMap::new(),
            best_outcome: HashMap::new(),
            best_order: VecDeque::new(),
            engage_stall: HashMap::new(),
            recent_shots: VecDeque::with_capacity(16),
        }
    }

    pub fn observations_len(&self) -> usize {
        self.observations.len()
    }

    pub fn best_outcome_len(&self) -> usize {
        self.best_outcome.len()
    }

    pub fn best_outcomes(&self) -> &HashMap<ShotKey, ShotOutcome> {
        &self.best_outcome
    }

    pub fn record_crashed_shot(&mut self, origin: Point, speed: f64, angle: f64) {
        self.record_crashed_angle(origin, speed, angle, false);
    }

    pub fn observations_for(&self, key: &ShotKey) -> &[ShotOutcome] {
        self.observations
            .get(key)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn best_outcome_for(&self, key: &ShotKey) -> Option<&ShotOutcome> {
        self.best_outcome.get(key)
    }

    pub fn record_shot(&mut self, origin: Point, angle: f64, speed: f64) {
        if self.recent_shots.len() == 16 {
            self.recent_shots.pop_front();
        }
        self.recent_shots
            .push_back((origin.x, origin.y, angle.rem_euclid(360.0), speed));
    }

    pub fn recent_trajectories(&self) -> Vec<(f64, f64, f64, f64)> {
        self.recent_shots.iter().copied().collect()
    }

    pub fn clear(&mut self) {
        self.observations.clear();
        self.obs_order.clear();
        self.attempts.clear();
        self.attempt_order.clear();
        self.probe_streak.clear();
        self.crashed_angles.clear();
        self.history.clear();
        self.best_outcome.clear();
        self.best_order.clear();
        self.engage_stall.clear();
    }

    pub fn clear_recent_shots(&mut self) {
        self.recent_shots.clear();
    }

    pub fn discard_position(&mut self, position: Point) {
        let keep = |k: &ShotKey| k.origin != position && k.target != position;
        self.observations.retain(|k, _| keep(k));
        self.obs_order.retain(keep);
        self.attempts.retain(|k, _| keep(k));
        self.attempt_order.retain(keep);
        self.probe_streak.retain(|k, _| keep(k));
        self.history.retain(|k, _| keep(k));
        self.best_outcome.retain(|k, _| keep(k));
        self.best_order.retain(keep);
        self.engage_stall.retain(|k, _| keep(k));
        self.crashed_angles.remove(&position);
    }

    pub fn crashed_for_origin(&self, origin: Point) -> Vec<(f64, f64)> {
        self.crashed_angles
            .get(&origin)
            .cloned()
            .unwrap_or_default()
    }

    fn push_observation(&mut self, key: ShotKey, outcome: ShotOutcome) {
        let is_new = !self.observations.contains_key(&key);
        let entry = self.observations.entry(key).or_default();
        entry.push(outcome);
        if entry.len() > 2 {
            let excess = entry.len() - 2;
            entry.drain(..excess);
        }
        if is_new {
            self.obs_order.push_back(key);
            while self.observations.len() > MAX_TRACKED_KEYS {
                if let Some(oldest) = self.obs_order.pop_front() {
                    if self.observations.remove(&oldest).is_some() {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    fn record_crashed_angle(&mut self, origin: Point, speed: f64, angle: f64, dedup_recent: bool) {
        let bucket = self.crashed_angles.entry(origin).or_default();
        if dedup_recent && bucket.iter().rev().take(4).any(|&(s, a)| s == speed && a == angle) {
            return;
        }
        bucket.push((speed, angle));
        if bucket.len() > 48 {
            let excess = bucket.len() - 48;
            bucket.drain(..excess);
        }
    }

    fn update_history_and_engagement(
        &mut self,
        key: ShotKey,
        outcome: ShotOutcome,
        crashed_short_while_engaged: bool,
        evict_best_overflow: bool,
    ) {
        if !crashed_short_while_engaged {
            let hist = self.history.entry(key).or_default();
            hist.push(outcome.clone());
            if hist.len() > ENGAGE_HISTORY {
                let excess = hist.len() - ENGAGE_HISTORY;
                hist.drain(..excess);
            }
        }
        let best_opt = self.best_outcome.get(&key).cloned();
        let hist_slice = self.history.get(&key).map(Vec::as_slice).unwrap_or(&[]);
        let prior_len = hist_slice.len().saturating_sub(1);
        let had_opposite = best_opt.as_ref().is_some_and(|best| {
            hist_slice[..prior_len]
                .iter()
                .any(|h| h.signed_miss * best.signed_miss < 0.0 && !h.shortfall)
        });
        let valid_bracket_cross = best_opt.as_ref().is_some_and(|best| {
            !outcome.shortfall
                && outcome.distance <= (best.distance * 1.15 + 6.0).min(ENGAGE_RADIUS)
                && outcome.signed_miss * best.signed_miss < 0.0
                && !had_opposite
        });
        let is_new_best = best_opt.is_none();
        if best_opt
            .as_ref()
            .is_none_or(|best| outcome.distance < best.distance)
        {
            self.best_outcome.insert(key, outcome.clone());
            if is_new_best {
                self.best_order.push_back(key);
            }
        }
        let improved = best_opt.as_ref().is_none_or(|best| {
            outcome.distance
                < best.distance - 0.4f64.max(0.12 * (best.distance - PLAYER_RADIUS).max(0.0))
        });
        if improved || valid_bracket_cross {
            self.engage_stall.insert(key, 0);
        } else if evict_best_overflow {
            let count = self.engage_stall.get(&key).copied().unwrap_or(0) + 1;
            self.engage_stall.insert(key, count);
        }
        if evict_best_overflow {
            while self.best_outcome.len() > MAX_TRACKED_KEYS {
                if let Some(oldest) = self.best_order.pop_front() {
                    if self.best_outcome.remove(&oldest).is_some() {
                        self.history.remove(&oldest);
                        self.engage_stall.remove(&oldest);
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    pub fn observe(
        &mut self,
        context: &AimContext,
        plan: &ShotPlan,
        path: &[Point],
        planets: &[Planet],
    ) -> Option<ShotOutcome> {
        let key = ShotKey::for_plan(context, plan);
        let measured = measure_miss(&key, path);
        if measured.is_none_or(|(_, d)| d > ENGAGE_RADIUS) && path.len() >= 3 {
            let end = *path.last().unwrap();
            let start_ok = (path[0].x - key.origin.x).hypot(path[0].y - key.origin.y) <= 1.0;
            let clear_of_players = std::iter::once(key.origin)
                .chain(std::iter::once(key.target))
                .chain(context.enemies.iter().copied())
                .all(|p| (end.x - p.x).hypot(end.y - p.y) > 12.0);
            let clear_trace = measured.is_some()
                || path
                    .iter()
                    .all(|p| (p.x - key.target.x).hypot(p.y - key.target.y) > ENGAGE_RADIUS);
            if start_ok && clear_of_players && clear_trace {
                self.record_crashed_angle(key.origin, plan.speed, plan.angle, false);
            }
        }
        let Some((signed_miss, distance)) = measured else {
            if self.best_outcome.contains_key(&key) {
                let count = self.engage_stall.get(&key).copied().unwrap_or(0) + 1;
                self.engage_stall.insert(key, count);
            }
            return None;
        };
        if context.min_slingshots > 0 {
            let actual_slingshots = if planets.is_empty() {
                0
            } else {
                count_path_slingshots(path, planets, Some(key.target))
            };
            if plan.slingshots < context.min_slingshots
                && actual_slingshots < context.min_slingshots
            {
                if self.best_outcome.contains_key(&key) {
                    let count = self.engage_stall.get(&key).copied().unwrap_or(0) + 1;
                    self.engage_stall.insert(key, count);
                }
                return None;
            }
        }
        let (axial_miss, shortfall) = miss_geometry(&key, path);
        let shortfall_limit = if context.min_slingshots > 0 {
            24.0
        } else {
            16.0
        };
        if shortfall && distance > shortfall_limit && (3..1999).contains(&path.len()) {
            let end = *path.last().unwrap();
            let start_ok = (path[0].x - key.origin.x).hypot(path[0].y - key.origin.y) <= 1.0;
            let in_bounds =
                (0.0..=BATTLEFIELD_W).contains(&end.x) && (0.0..=BATTLEFIELD_H).contains(&end.y);
            let clear_of_players = std::iter::once(key.origin)
                .chain(std::iter::once(key.target))
                .chain(context.enemies.iter().copied())
                .all(|p| (end.x - p.x).hypot(end.y - p.y) > 12.0);
            if start_ok && in_bounds && clear_of_players {
                self.record_crashed_angle(key.origin, plan.speed, plan.angle, true);
            }
        }
        let outcome = ShotOutcome {
            key,
            angle: plan.angle,
            signed_miss,
            distance,
            axial_miss,
            shortfall,
            learned_field: plan.learned_field,
        };
        self.push_observation(key, outcome.clone());

        let best_opt = self.best_outcome.get(&key);
        let engage_limit = if context.min_slingshots > 0 {
            65.0
        } else {
            ENGAGE_RADIUS
        };
        let crashed_short_while_engaged = best_opt.is_some_and(|best| {
            (shortfall && distance > shortfall_limit.max(best.distance))
                || distance > (best.distance * 1.35).max(engage_limit)
        });
        if !crashed_short_while_engaged {
            if let Some(records) = self.attempts.get_mut(&key) {
                let mut matched_idx = Vec::new();
                for (i, rec) in records.iter().enumerate() {
                    if rec.miss.is_none()
                        && angle_delta_deg(rec.angle, plan.angle).abs() <= ANGLE_MATCH_RADIUS
                    {
                        matched_idx.push(i);
                    }
                }
                if matched_idx.len() == 1 {
                    records[matched_idx[0]].miss = Some(distance);
                }
            }
        }
        self.update_history_and_engagement(key, outcome.clone(), crashed_short_while_engaged, true);
        Some(outcome)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_opportunistic(
        &mut self,
        origin: Point,
        speed: f64,
        angle: f64,
        enemies: &[Point],
        path: &[Point],
        min_slingshots: usize,
        planets: &[Planet],
    ) {
        if path.len() < 12 {
            return;
        }
        let engage_radius = if min_slingshots > 0 {
            65.0
        } else {
            ENGAGE_RADIUS
        };
        for &enemy in enemies {
            let key = ShotKey::new(origin, enemy, speed);
            let Some((signed_miss, distance)) = measure_miss(&key, path) else {
                continue;
            };
            if distance > engage_radius {
                continue;
            }
            if min_slingshots > 0
                && (planets.is_empty()
                    || count_path_slingshots(path, planets, Some(enemy)) < min_slingshots)
            {
                continue;
            }
            let (axial_miss, shortfall) = miss_geometry(&key, path);
            if shortfall && distance > 14.0 {
                continue;
            }
            let outcome = ShotOutcome {
                key,
                angle,
                signed_miss,
                distance,
                axial_miss,
                shortfall,
                learned_field: false,
            };
            self.push_observation(key, outcome.clone());
            self.update_history_and_engagement(key, outcome, false, false);
        }
    }

    pub fn matching_observations(&self, key: &ShotKey, speed_tol: f64) -> Vec<ShotOutcome> {
        if let Some(exact) = self.observations.get(key) {
            if !exact.is_empty() {
                return exact.clone();
            }
        }
        let mut matched = Vec::new();
        for (other_key, outcomes) in &self.observations {
            if (other_key.speed - key.speed).abs() <= speed_tol
                && (other_key.origin.x - key.origin.x).hypot(other_key.origin.y - key.origin.y)
                    <= PLAYER_RADIUS
                && (other_key.target.x - key.target.x).hypot(other_key.target.y - key.target.y)
                    <= PLAYER_RADIUS
            {
                matched.extend(outcomes.iter().cloned());
            }
        }
        if matched.len() > 2 {
            matched.drain(..matched.len() - 2);
        }
        matched
    }

    pub fn engaged_key(&self, context: &AimContext) -> Option<ShotKey> {
        let mut chosen: Option<ShotKey> = None;
        let mut chosen_distance = f64::INFINITY;
        let ox = context.origin.x;
        let oy = context.origin.y;
        let engage_radius = if context.min_slingshots > 0 {
            65.0
        } else {
            ENGAGE_RADIUS
        };
        for (&key, best) in &self.best_outcome {
            if best.shortfall
                && best.distance
                    > if context.min_slingshots > 0 {
                        24.0
                    } else {
                        16.0
                    }
            {
                continue;
            }
            if key.speed < 8.0
                && (best.shortfall
                    || best.distance
                        > if context.min_slingshots > 0 {
                            28.0
                        } else {
                            24.0
                        })
            {
                continue;
            }
            let ranked_distance = best.distance
                * if best.shortfall { 1.45 } else { 1.0 }
                * (12.0 / key.speed.clamp(7.0, 18.0));
            if best.distance > engage_radius || ranked_distance >= chosen_distance {
                continue;
            }
            if (key.origin.x - ox).hypot(key.origin.y - oy) > 1.0 {
                continue;
            }
            let max_stall = if best.distance
                <= if context.min_slingshots > 0 {
                    28.0
                } else {
                    20.0
                }
                && !best.shortfall
            {
                ENGAGE_MAX_STALL
            } else {
                1
            };
            if self.engage_stall.get(&key).copied().unwrap_or(0) >= max_stall {
                continue;
            }
            if !context
                .enemies
                .iter()
                .any(|e| (e.x - key.target.x).hypot(e.y - key.target.y) <= PLAYER_RADIUS)
            {
                continue;
            }
            chosen = Some(key);
            chosen_distance = ranked_distance;
        }
        chosen
    }

    pub fn is_engagement_stalled(&self, key: &ShotKey, min_slingshots: usize) -> bool {
        let max_stall = self.best_outcome.get(key).map_or(1, |best| {
            if !best.shortfall
                && best.distance <= if min_slingshots > 0 { 28.0 } else { 20.0 }
            {
                ENGAGE_MAX_STALL
            } else {
                1
            }
        });
        self.engage_stall.get(key).copied().unwrap_or(0) >= max_stall
    }

    pub fn reject_engagement(&mut self, context: &AimContext) {
        if let Some(key) = self.engaged_key(context) {
            *self.engage_stall.entry(key).or_default() += 1;
            if let Some(records) = self.attempts.get_mut(&key) {
                if records.last().is_some_and(|record| record.miss.is_none()) {
                    records.pop();
                }
            }
        }
    }

    pub fn engagement_plan(
        &mut self,
        context: &AimContext,
        energy: f64,
        reserve: f64,
        min_speed: f64,
        mut gravity: Option<&mut GravityField>,
        obstacles: &[(f64, f64, f64)],
    ) -> (Option<ShotPlan>, bool) {
        if context.min_slingshots > 0 {
            if let Some(ref mut g) = gravity {
                if g.planet_tuple().len() < context.min_slingshots {
                    return (None, false);
                }
            }
        }
        let Some(key) = self.engaged_key(context) else {
            return (None, false);
        };
        if key.speed < min_speed {
            return (None, false);
        }
        let best = self.best_outcome.get(&key);
        if context.min_slingshots == 0
            && key.speed < 15.0
            && energy >= 21.0
            && best.is_none_or(|b| b.distance > 22.0 && !b.shortfall)
        {
            return (None, false);
        }
        if key.speed + reserve > energy {
            return (None, true);
        }
        let angle = self.engage_angle(
            key,
            gravity.as_deref_mut(),
            obstacles,
            context.min_slingshots,
        );
        self.record_attempt(key, angle);
        let mut plan = ShotPlan::new(angle.rem_euclid(360.0), key.speed, true, key.target);
        plan.slingshots = context.min_slingshots;
        (Some(plan), false)
    }

    #[allow(clippy::too_many_arguments)]
    fn physics_calibrated_step(
        &self,
        key: ShotKey,
        base_angle: f64,
        real_signed_miss: f64,
        max_step: f64,
        gravity: Option<&mut GravityField>,
        obstacles: &[(f64, f64, f64)],
        min_slingshots: usize,
    ) -> f64 {
        let lever = 80.0f64.max((key.target.x - key.origin.x).hypot(key.target.y - key.origin.y));
        let step_cap = if min_slingshots > 0 { 1.35 } else { max_step };
        let mut step0 = 0.85 * real_signed_miss.atan2(lever).to_degrees();
        if step0.abs() < 0.04 {
            step0 = if real_signed_miss > 0.0 { 0.04 } else { -0.04 };
        }
        step0 = step0.clamp(-step_cap, step_cap);
        let Some(g) = gravity else {
            return step0;
        };
        if g.paths_seen == 0 {
            return step0;
        }
        let (planets, grid) = sync_hidden_grid(g);
        let obs_data: Vec<(f64, f64, f64, f64)> = obstacles
            .iter()
            .map(|&(ox, oy, orad)| (ox, oy, orad, orad * orad))
            .collect();
        let enemies = [(key.target.x, key.target.y)];
        let max_steps = ((1.55 * lever / key.speed + 20.0) * 25.0) as usize;
        let max_steps = max_steps
            .max(2250 + min_slingshots * 6250)
            .min(if min_slingshots > 0 { 30000 } else { 16000 });
        let max_ef = [max_steps as f64 * 0.04 + 10.0];

        let probe = if min_slingshots > 0 {
            if real_signed_miss > 0.0 {
                0.04
            } else {
                -0.04
            }
        } else {
            step0
        };
        let base_norm = base_angle.rem_euclid(360.0);
        let probe_norm = (base_angle + probe).rem_euclid(360.0);

        let evals = eval_hidden_batch_par(
            key.origin.x,
            key.origin.y,
            &planets,
            grid.clone(),
            &obs_data,
            &enemies,
            &max_ef,
            &[base_norm, probe_norm],
            key.speed,
            0.04,
            max_steps,
            min_slingshots,
            true,
        );
        let r0 = evals[0];
        let r1 = evals[1];
        if r0.miss >= 1e29 {
            return if min_slingshots > 0 {
                0.35 * step0
            } else {
                step0
            };
        }
        if r1.miss < 1e29 {
            let s0 = r0.signed_miss;
            let s1 = r1.signed_miss;
            let ds = s1 - s0;
            if ds.abs() >= 0.05 {
                let step1 = (-0.90 * real_signed_miss * (probe / ds)).clamp(-step_cap, step_cap);
                let r2 = eval_hidden_single(
                    key.origin.x,
                    key.origin.y,
                    &planets,
                    &grid,
                    &obs_data,
                    &enemies,
                    &max_ef,
                    (base_angle + step1).rem_euclid(360.0),
                    key.speed,
                    0.04,
                    max_steps,
                    min_slingshots as i32,
                    true,
                );
                if r2.miss < 1e29 {
                    let s2 = r2.signed_miss;
                    if s2.abs() < s0.abs()
                        || ((s2 - s0) + real_signed_miss).abs()
                            <= ((s1 - s0) + real_signed_miss).abs() + 0.5
                    {
                        return step1;
                    }
                } else {
                    let half_step = 0.5 * step1;
                    let r3 = eval_hidden_single(
                        key.origin.x,
                        key.origin.y,
                        &planets,
                        &grid,
                        &obs_data,
                        &enemies,
                        &max_ef,
                        (base_angle + half_step).rem_euclid(360.0),
                        key.speed,
                        0.04,
                        max_steps,
                        min_slingshots as i32,
                        true,
                    );
                    if r3.miss < 1e29 {
                        return half_step;
                    }
                }
            }
            return if min_slingshots > 0 {
                (0.55 * step0).clamp(-step_cap, step_cap)
            } else {
                step0
            };
        }
        if min_slingshots > 0 {
            0.35 * step0
        } else {
            step0
        }
    }

    fn engage_angle(
        &self,
        key: ShotKey,
        mut gravity: Option<&mut GravityField>,
        obstacles: &[(f64, f64, f64)],
        min_slingshots: usize,
    ) -> f64 {
        let best = self.best_outcome[&key].clone();
        if best.shortfall && best.signed_miss.abs() < PLAYER_RADIUS {
            let tried: Vec<f64> = self
                .attempts
                .get(&key)
                .map(|recs| recs.iter().map(|r| r.angle).collect())
                .unwrap_or_default();
            for offset in [0.18, -0.18, 0.32, -0.32, 0.55, -0.55, 0.9, -0.9, 1.4, -1.4] {
                let candidate = best.angle + offset;
                let dup = tried
                    .iter()
                    .any(|&a| angle_delta_deg(candidate, a).abs() < 0.03);
                if !dup
                    && !(!obstacles.is_empty()
                        && self.ray_hits_obstacle(
                            key.origin,
                            candidate.rem_euclid(360.0),
                            key.target,
                            obstacles,
                            key.speed,
                            min_slingshots,
                            true,
                        ))
                {
                    return candidate;
                }
            }
        }
        if best.distance <= PLAYER_RADIUS {
            let mut step = self.physics_calibrated_step(
                key,
                best.angle,
                best.signed_miss,
                0.18,
                gravity.as_deref_mut(),
                obstacles,
                min_slingshots,
            );
            if step.abs() < 0.05 {
                step = if best.signed_miss >= 0.0 { 0.05 } else { -0.05 };
            }
            let mut candidate = best.angle + step;
            let dup = self.attempts.get(&key).is_some_and(|recs| {
                recs.iter()
                    .any(|r| angle_delta_deg(candidate, r.angle).abs() < 0.03)
            });
            if dup {
                candidate = best.angle + if step >= 0.0 { 0.10 } else { -0.10 };
            }
            return candidate;
        }
        let hist: Vec<ShotOutcome> = self
            .history
            .get(&key)
            .cloned()
            .unwrap_or_else(|| vec![best.clone()]);
        let lever = 80.0f64.max((key.target.x - key.origin.x).hypot(key.target.y - key.origin.y));

        let finalize = |candidate_angle: f64| -> f64 {
            let step_limit = if min_slingshots > 0 {
                1.35
            } else {
                ENGAGE_MAX_STEP
            };
            let mut step = angle_delta_deg(candidate_angle, best.angle).clamp(-step_limit, step_limit);
            let attempts_for_key = self.attempts.get(&key).map(Vec::as_slice).unwrap_or(&[]);
            let same_side_crashes: Vec<f64> = attempts_for_key
                .iter()
                .filter_map(|rec| {
                    if rec.miss.is_none() {
                        let d = angle_delta_deg(rec.angle, best.angle);
                        if d.abs() > 0.04
                            && d.abs() <= ENGAGE_MAX_STEP + 0.5
                            && d * step > 0.0
                            && d.abs() <= step.abs() + 0.12
                        {
                            return Some(d);
                        }
                    }
                    None
                })
                .collect();
            if let Some(&nearest_crash) = same_side_crashes
                .iter()
                .min_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap_or(std::cmp::Ordering::Equal))
            {
                step = if nearest_crash.abs() >= 0.24 {
                    0.5 * nearest_crash
                } else {
                    -0.45 * step
                };
            }
            let mut chosen = best.angle + step;
            let mut tried: Vec<f64> = attempts_for_key.iter().map(|r| r.angle).collect();
            tried.extend(hist.iter().map(|o| o.angle));
            let is_tried = |a: f64| tried.iter().any(|&t| angle_delta_deg(a, t).abs() <= 0.03);
            let is_blocked = |a: f64| {
                !obstacles.is_empty()
                    && self.ray_hits_obstacle(
                        key.origin,
                        a.rem_euclid(360.0),
                        key.target,
                        obstacles,
                        key.speed,
                        min_slingshots,
                        true,
                    )
            };
            if is_tried(chosen) || is_blocked(chosen) {
                let sign = if step >= 0.0 { 1.0 } else { -1.0 };
                let base_step = best
                    .distance
                    .atan2(lever)
                    .to_degrees()
                    .mul_add(0.5, 0.0)
                    .clamp(if min_slingshots > 0 { 0.06 } else { 0.14 }, 0.9);
                let mut found_alt = false;
                'outer: for mult in [1.0, 2.0, 3.5, 5.5] {
                    for sign_m in [1.0, -1.0] {
                        let alt = best.angle + sign * (sign_m * base_step * mult);
                        if !is_tried(alt) && !is_blocked(alt) {
                            chosen = alt;
                            found_alt = true;
                            break 'outer;
                        }
                    }
                }
                if !found_alt && is_tried(chosen) {
                    'outer2: for mult in [1.0, 2.0, 3.5, 5.5] {
                        for sign_m in [1.0, -1.0] {
                            let alt = best.angle + sign * (sign_m * base_step * mult);
                            if !is_tried(alt) {
                                chosen = alt;
                                break 'outer2;
                            }
                        }
                    }
                }
            }
            chosen
        };

        // 1. Bracketed root interpolation.
        let a_opt = hist
            .iter()
            .filter(|o| o.signed_miss > 0.0)
            .min_by(|a, b| {
                a.signed_miss
                    .partial_cmp(&b.signed_miss)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        let b_opt = hist
            .iter()
            .filter(|o| o.signed_miss < 0.0)
            .max_by(|a, b| {
                a.signed_miss
                    .partial_cmp(&b.signed_miss)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        if let (Some(a), Some(b)) = (a_opt, b_opt) {
            let span = angle_delta_deg(b.angle, a.angle);
            if span.abs() >= 0.005 && span.abs() <= 2.0 * ENGAGE_MAX_STEP + 1.5 {
                let t = (a.signed_miss / (a.signed_miss - b.signed_miss)).clamp(0.15, 0.85);
                return finalize(a.angle + t * span);
            }
        }

        // 2. Secant through best shot and closest other measured angle.
        let mut others: Vec<&ShotOutcome> = hist
            .iter()
            .filter(|o| angle_delta_deg(o.angle, best.angle).abs() >= 0.02)
            .collect();
        others.sort_by(|a, b| {
            a.distance
                .partial_cmp(&b.distance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(other) = others.first() {
            let d_angle = angle_delta_deg(best.angle, other.angle);
            let d_miss = best.signed_miss - other.signed_miss;
            if d_miss.abs() >= 0.3 {
                let slope = d_miss / d_angle;
                if slope.abs() >= 0.4 {
                    return finalize(best.angle - 0.88 * best.signed_miss / slope);
                }
            }
        }

        // 3. First near-miss: physics-calibrated step.
        let step = self.physics_calibrated_step(
            key,
            best.angle,
            best.signed_miss,
            ENGAGE_MAX_STEP,
            gravity,
            obstacles,
            min_slingshots,
        );
        finalize(best.angle + step)
    }

    pub fn is_exhausted(&self, key: &ShotKey) -> bool {
        self.probe_streak.get(key).copied().unwrap_or(0) >= PROBE_OFFSETS.len()
    }

    pub fn correct(
        &mut self,
        context: &AimContext,
        plan: &ShotPlan,
        obstacles: &[(f64, f64, f64)],
        mut gravity: Option<&mut GravityField>,
    ) -> ShotPlan {
        let min_slingshots = context.min_slingshots;
        let key = ShotKey::for_plan(context, plan);
        let mut outcomes = self.matching_observations(&key, SPEED_MATCH_TOLERANCE);
        if plan.learned_field {
            outcomes.retain(|outcome| {
                outcome.learned_field
                    && outcome.distance > PLAYER_RADIUS
                    && angle_delta_deg(plan.angle, outcome.angle).abs() <= FEEDBACK_MATCH_RADIUS
            });
        }
        let mut refined = plan.clone();
        let mut secant_applied = false;
        if outcomes.last().is_some_and(|o| o.distance <= PLAYER_RADIUS) {
            let previous = outcomes.last().unwrap();
            let tried: Vec<f64> = self
                .attempts
                .get(&key)
                .map(|r| r.iter().map(|a| a.angle).collect())
                .unwrap_or_default();
            let offsets = [0.05, -0.05, 0.10, -0.10, 0.18, -0.18, 0.30, -0.30];
            let angle = offsets
                .iter()
                .map(|&off| previous.angle + off)
                .find(|&cand| !tried.iter().any(|&old| angle_delta_deg(cand, old).abs() < 0.03))
                .unwrap_or(previous.angle + 0.10);
            if !self.ray_hits_obstacle(
                key.origin,
                angle,
                key.target,
                obstacles,
                plan.speed,
                min_slingshots,
                plan.learned_field,
            ) {
                refined = ShotPlan::new(angle, plan.speed, plan.learned_field, plan.target);
                refined.slingshots = plan.slingshots;
                refined.flight_frames = plan.flight_frames;
                secant_applied = true;
            }
        } else if outcomes.len() >= 2 && outcomes.last().unwrap().distance > PLAYER_RADIUS {
            if let Some(secant_plan) = self.secant_plan(plan, &outcomes, min_slingshots) {
                if !self.already_failed(&key, secant_plan.angle, min_slingshots)
                    && !self.ray_hits_obstacle(
                        key.origin,
                        secant_plan.angle,
                        key.target,
                        obstacles,
                        plan.speed,
                        min_slingshots,
                        plan.learned_field,
                    )
                {
                    refined = secant_plan;
                    secant_applied = true;
                }
            }
        } else if outcomes.len() == 1 {
            let d = outcomes[0].distance;
            let limit = if min_slingshots > 0 { 65.0 } else { 55.0 };
            if d > PLAYER_RADIUS && d <= limit {
                if let Some(prop_plan) = self.proportional_plan(
                    key,
                    plan,
                    &outcomes[0],
                    gravity.as_deref_mut(),
                    obstacles,
                    min_slingshots,
                ) {
                    if !self.already_failed(&key, prop_plan.angle, min_slingshots)
                        && !self.ray_hits_obstacle(
                            key.origin,
                            prop_plan.angle,
                            key.target,
                            obstacles,
                            plan.speed,
                            min_slingshots,
                            plan.learned_field,
                        )
                    {
                        refined = prop_plan;
                        secant_applied = true;
                    }
                }
            }
        }

        let blocked_by_obstacle = self.ray_hits_obstacle(
            key.origin,
            refined.angle,
            key.target,
            obstacles,
            refined.speed,
            min_slingshots,
            refined.learned_field,
        );
        let mut failed_angle = self.already_failed(&key, refined.angle, min_slingshots);
        if plan.learned_field {
            failed_angle = failed_angle
                && outcomes.iter().any(|outcome| {
                    outcome.learned_field
                        && outcome.distance > PLAYER_RADIUS
                        && angle_delta_deg(refined.angle, outcome.angle).abs()
                            <= FEEDBACK_MATCH_RADIUS
                });
        }
        if (!secant_applied && failed_angle) || blocked_by_obstacle {
            if !self.is_exhausted(&key) {
                refined = self.probe(key, &refined, obstacles, gravity, min_slingshots);
            }
        } else if !failed_angle {
            self.probe_streak.remove(&key);
        }
        self.record_attempt(key, refined.angle);
        refined
    }

    fn proportional_plan(
        &self,
        key: ShotKey,
        plan: &ShotPlan,
        outcome: &ShotOutcome,
        gravity: Option<&mut GravityField>,
        obstacles: &[(f64, f64, f64)],
        min_slingshots: usize,
    ) -> Option<ShotPlan> {
        if outcome.shortfall && outcome.signed_miss.abs() < PLAYER_RADIUS {
            return None;
        }
        let max_ang_diff = if min_slingshots > 0 { 1.8 } else { 6.0 };
        if angle_delta_deg(plan.angle, outcome.angle).abs() > max_ang_diff {
            return None;
        }
        let step_deg = self.physics_calibrated_step(
            key,
            outcome.angle,
            outcome.signed_miss,
            1.8,
            gravity,
            obstacles,
            min_slingshots,
        );
        if step_deg.abs() < 0.04 {
            return None;
        }
        let mut out = ShotPlan::new(
            (outcome.angle + step_deg).rem_euclid(360.0),
            plan.speed,
            plan.learned_field,
            plan.target,
        );
        out.slingshots = plan.slingshots;
        out.flight_frames = plan.flight_frames;
        Some(out)
    }

    fn secant_plan(
        &self,
        plan: &ShotPlan,
        outcomes: &[ShotOutcome],
        min_slingshots: usize,
    ) -> Option<ShotPlan> {
        let latest = &outcomes[outcomes.len() - 1];
        let previous = &outcomes[outcomes.len() - 2];
        if (latest.shortfall && latest.signed_miss.abs() < PLAYER_RADIUS)
            || (previous.shortfall && previous.signed_miss.abs() < PLAYER_RADIUS)
        {
            return None;
        }
        if min_slingshots > 0 && (latest.distance > 45.0 || previous.distance > 80.0) {
            return None;
        }
        let max_ang_diff = if min_slingshots > 0 { 1.8 } else { 8.0 };
        if angle_delta_deg(plan.angle, latest.angle).abs() > max_ang_diff {
            return None;
        }
        let angle_delta = angle_delta_deg(latest.angle, previous.angle);
        let miss_delta = latest.signed_miss - previous.signed_miss;
        if angle_delta.abs() < 0.05 || angle_delta.abs() > 8.0 || miss_delta.abs() < 0.5 {
            return None;
        }
        let correction =
            (-0.85 * latest.signed_miss * angle_delta / miss_delta).clamp(-SECANT_MAX_STEP, SECANT_MAX_STEP);
        let mut out = ShotPlan::new(
            (latest.angle + correction).rem_euclid(360.0),
            plan.speed,
            plan.learned_field,
            plan.target,
        );
        out.slingshots = plan.slingshots;
        out.flight_frames = plan.flight_frames;
        Some(out)
    }

    fn already_failed(&self, key: &ShotKey, angle: f64, min_slingshots: usize) -> bool {
        let match_rad = if min_slingshots > 0 {
            0.10
        } else {
            FEEDBACK_MATCH_RADIUS
        };
        self.attempts.get(key).is_some_and(|records| {
            records.iter().any(|record| {
                record.miss.is_none_or(|m| m > PLAYER_RADIUS)
                    && angle_delta_deg(record.angle, angle).abs() <= match_rad
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn ray_hits_obstacle(
        &self,
        origin: Point,
        angle: f64,
        target: Point,
        obstacles: &[(f64, f64, f64)],
        speed: f64,
        min_slingshots: usize,
        learned_field: bool,
    ) -> bool {
        if let Some(crashes) = self.crashed_angles.get(&origin) {
            let tol = if min_slingshots > 0 { 0.45 } else { 1.6 };
            if crashes
                .iter()
                .any(|&(c_spd, c_ang)| (c_spd - speed).abs() < 0.1 && angle_delta_deg(angle, c_ang).abs() <= tol)
            {
                return true;
            }
        }
        if learned_field || obstacles.is_empty() || min_slingshots > 0 {
            return false;
        }
        let dist = (target.x - origin.x).hypot(target.y - origin.y);
        let rad = angle.to_radians();
        let ray_dx = dist * rad.cos();
        let ray_dy = -dist * rad.sin();
        let seg_sq = ray_dx * ray_dx + ray_dy * ray_dy;
        if seg_sq == 0.0 {
            return false;
        }
        let spd_sq = 25.0f64.max(speed * speed);
        for &(ox, oy, oradius) in obstacles {
            let r = 20.0f64.max(oradius - 6.0);
            let cap_r = r * (1.0 + (r * r) / (5.0 * spd_sq)).sqrt() + 4.0;
            let r_sq = cap_r * cap_r;
            let u = ((ox - origin.x) * ray_dx + (oy - origin.y) * ray_dy) / seg_sq;
            if u <= 0.0 {
                continue;
            }
            let frac = u.min(1.0);
            let dx = origin.x + frac * ray_dx - ox;
            let dy = origin.y + frac * ray_dy - oy;
            if dx * dx + dy * dy <= r_sq {
                return true;
            }
        }
        false
    }

    fn probe(
        &mut self,
        key: ShotKey,
        plan: &ShotPlan,
        obstacles: &[(f64, f64, f64)],
        gravity: Option<&mut GravityField>,
        min_slingshots: usize,
    ) -> ShotPlan {
        // Parallelized physics sweep around the proposed angle when a learned field exists.
        if let Some(g) = gravity {
            let obs_data: Vec<(f64, f64, f64, f64)> = obstacles
                .iter()
                .map(|&(ox, oy, orad)| (ox, oy, orad, orad * orad))
                .collect();
            let max_s = if min_slingshots > 0 { 12000 } else { 4500 };
            let probe_deltas: &[f64] = if min_slingshots > 0 {
                &[0.08, -0.08, 0.16, -0.16, 0.28, -0.28, 0.45, -0.45, 0.70, -0.70]
            } else {
                &[
                    0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0,
                ]
            };
            let cand_angles: Vec<f64> = probe_deltas
                .iter()
                .map(|&delta| (plan.angle + delta).rem_euclid(360.0))
                .filter(|&cand| !self.already_failed(&key, cand, min_slingshots))
                .collect();
            if !cand_angles.is_empty() {
                let (planets, grid) = sync_hidden_grid(g);
                let enemies = [(key.target.x, key.target.y)];
                let max_ef = [max_s as f64 * 0.04 + 10.0];
                let evals = eval_hidden_batch_par(
                    key.origin.x,
                    key.origin.y,
                    &planets,
                    grid,
                    &obs_data,
                    &enemies,
                    &max_ef,
                    &cand_angles,
                    plan.speed,
                    0.04,
                    max_s,
                    min_slingshots,
                    true,
                );
                let mut best_cand_angle = None;
                let mut best_cand_miss = f64::INFINITY;
                for (&cand, res) in cand_angles.iter().zip(evals.iter()) {
                    if res.miss < 1e29 && res.miss < best_cand_miss {
                        best_cand_miss = res.miss;
                        best_cand_angle = Some(cand);
                    }
                }
                if let Some(best_ang) = best_cand_angle {
                    let mut out = ShotPlan::new(best_ang, plan.speed, plan.learned_field, plan.target);
                    out.slingshots = plan.slingshots;
                    return out;
                }
            }
        }

        if min_slingshots > 0 {
            let slingshot_probe_offsets = [0.2, -0.2, 0.4, -0.4, 0.65, -0.65, 0.95, -0.95];
            let mut streak = self.probe_streak.get(&key).copied().unwrap_or(0);
            while streak < slingshot_probe_offsets.len() {
                let offset = slingshot_probe_offsets[streak];
                streak += 1;
                let cand_angle = (plan.angle + offset).rem_euclid(360.0);
                if !self.already_failed(&key, cand_angle, min_slingshots) {
                    self.probe_streak.insert(key, streak);
                    let mut out =
                        ShotPlan::new(cand_angle, plan.speed, plan.learned_field, plan.target);
                    out.slingshots = plan.slingshots;
                    return out;
                }
            }
            self.probe_streak
                .insert(key, slingshot_probe_offsets.len());
            return plan.clone();
        }

        let mut streak = self.probe_streak.get(&key).copied().unwrap_or(0);
        while streak < PROBE_OFFSETS.len() {
            let offset = PROBE_OFFSETS[streak];
            streak += 1;
            let cand_angle = (plan.angle + offset).rem_euclid(360.0);
            if !self.ray_hits_obstacle(
                key.origin,
                cand_angle,
                key.target,
                obstacles,
                plan.speed,
                min_slingshots,
                plan.learned_field,
            ) {
                self.probe_streak.insert(key, streak);
                let mut out =
                    ShotPlan::new(cand_angle, plan.speed, plan.learned_field, plan.target);
                out.slingshots = plan.slingshots;
                return out;
            }
        }
        self.probe_streak.insert(key, PROBE_OFFSETS.len());
        plan.clone()
    }

    fn record_attempt(&mut self, key: ShotKey, angle: f64) {
        let is_new = !self.attempts.contains_key(&key);
        let records = self.attempts.entry(key).or_default();
        records.push(AttemptRecord { angle, miss: None });
        if records.len() > ATTEMPT_MEMORY {
            let excess = records.len() - ATTEMPT_MEMORY;
            records.drain(..excess);
        }
        if is_new {
            self.attempt_order.push_back(key);
            while self.attempts.len() > MAX_TRACKED_KEYS {
                if let Some(oldest) = self.attempt_order.pop_front() {
                    if self.attempts.remove(&oldest).is_some() {
                        self.probe_streak.remove(&oldest);
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }
}
