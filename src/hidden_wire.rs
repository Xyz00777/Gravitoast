//! Wire-precision hidden-physics validation, constrained slingshot safety verification,
//! and alternate-route wire verification.

use std::collections::HashMap;

use crate::aim_feedback::{ShotOutcome, ENGAGE_MAX_STEP, ENGAGE_RADIUS, FEEDBACK_MATCH_RADIUS, SECANT_MAX_STEP};
use crate::gravity::GravityField;
use crate::protocol::{
    angle_delta_deg, canon_f64_bits, wire_angle_4dp, Planet, Point, ARENA_MARGIN, BATTLEFIELD_H,
    BATTLEFIELD_W, PLAYER_RADIUS,
};
use crate::strategy::{
    count_path_slingshots_tuples, eval_hidden_multi_dt004_par, eval_hidden_single,
    known_trajectory_score, sync_hidden_grid, AimContext, ShotPlan, ShotTrajectory,
};

pub const WIRE_DT: f64 = 0.04;
pub const ORDINARY_HORIZON_FRAMES: usize = 1998;
pub const CONSTRAINED_HORIZON_FRAMES: usize = 1998;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireChoiceReason {
    CorrectedEligible,
    CorrectedUnmeasurable,
    OriginalHitPreserved,
    ObservedMissRetry,
    BothUnmeasurable,
    AlternateWireHit,
    AlternatesNoWireHit,
}

impl WireChoiceReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CorrectedEligible => "corrected_wire_plan_eligible",
            Self::CorrectedUnmeasurable => "corrected_unmeasurable_original_kept",
            Self::OriginalHitPreserved => "original_predicted_hit_preserved",
            Self::ObservedMissRetry => "correction_preferred_over_observed_miss",
            Self::BothUnmeasurable => "both_unmeasurable_exploration_kept",
            Self::AlternateWireHit => "alternate_route_wire_hit",
            Self::AlternatesNoWireHit => "alternate_shortlist_no_wire_hit",
        }
    }
}

pub struct WireValidationContext<'a> {
    pub origin: Point,
    pub enemies: Vec<(f64, f64)>,
    pub gravity: &'a mut GravityField,
    pub obstacles: Vec<(f64, f64, f64)>,
    pub min_slingshots: usize,
    pub min_speed: f64,
    pub observations: Vec<ShotOutcome>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WireEvaluation {
    pub angle: f64,
    pub signed_miss: f64,
    pub miss: f64,
    pub confidence: f64,
    pub target_matches: bool,
}

impl WireEvaluation {
    pub fn measurable(&self) -> bool {
        self.signed_miss.is_finite() && self.miss.is_finite() && self.confidence.is_finite()
    }

    pub fn hit(&self) -> bool {
        self.measurable() && self.target_matches && self.miss <= PLAYER_RADIUS
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WirePlanChoice {
    pub plan: ShotPlan,
    pub reason: WireChoiceReason,
    pub evaluations: Vec<WireEvaluation>,
    pub verified_hit: bool,
}

pub fn wire_angle(angle: f64) -> f64 {
    wire_angle_4dp(angle)
}

#[inline]
fn finite_or_inf(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        f64::INFINITY
    }
}

type PlanKey = (u64, u64, u64, u64);

fn plan_key(plan: &ShotPlan) -> PlanKey {
    (
        canon_f64_bits(finite_or_inf(wire_angle(plan.angle))),
        canon_f64_bits(finite_or_inf(plan.speed)),
        canon_f64_bits(finite_or_inf(plan.target.x)),
        canon_f64_bits(finite_or_inf(plan.target.y)),
    )
}

fn plan_horizon_frames(origin: Point, target: Point, speed: f64, flight_frames: f64, cap: usize) -> usize {
    let distance = (target.x - origin.x).hypot(target.y - origin.y);
    let est = (2.5 * distance / speed + 60.0).ceil() as usize;
    let fl = flight_frames.ceil().max(0.0) as usize + 25;
    cap.min(120usize.max(est).max(fl))
}

fn is_valid_wire_inputs(angle: f64, speed: f64, target: Point, flight_frames: f64) -> bool {
    speed > 0.0
        && speed.is_finite()
        && angle.is_finite()
        && target.x.is_finite()
        && target.y.is_finite()
        && flight_frames.is_finite()
}

fn dynamic_wire_margin(min_slingshots: usize, gravity: &mut GravityField) -> f64 {
    if min_slingshots > 0 {
        return 2.0;
    }
    let high_support = gravity
        .planet_regions(&[], &[])
        .iter()
        .filter(|region| region.hits >= 2)
        .count();
    if high_support < 12 {
        9.5
    } else if high_support < 20 {
        6.5
    } else {
        3.5
    }
}

fn evaluate_wire_plan(
    plan: &ShotPlan,
    context: &mut WireValidationContext<'_>,
    horizon_frames: usize,
) -> WireEvaluation {
    evaluate_wire_plan_with_margin(plan, context, horizon_frames, None)
}

fn evaluate_wire_plan_with_margin(
    plan: &ShotPlan,
    context: &mut WireValidationContext<'_>,
    horizon_frames: usize,
    margin_override: Option<f64>,
) -> WireEvaluation {
    let angle = wire_angle(plan.angle);
    let expected_index = context
        .enemies
        .iter()
        .position(|&e| e == (plan.target.x, plan.target.y))
        .map(|i| i as i32)
        .unwrap_or(-1);

    if let Some(ref exact_planets) = plan.exact_planets {
        let model: Vec<Planet> = exact_planets
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let r = plan
                    .exact_collision_radii
                    .as_ref()
                    .filter(|cr| cr.len() == exact_planets.len())
                    .map_or(p.radius, |cr| cr[i]);
                Planet::new(p.x, p.y, r, p.mass)
            })
            .collect();
        let enemies: Vec<Point> = context.enemies.iter().map(|&(x, y)| Point::new(x, y)).collect();
        let mut trajectory = ShotTrajectory::new(
            AimContext::new(context.origin, enemies, 0, context.min_slingshots),
            plan.speed,
        );
        trajectory.timestep = WIRE_DT;
        trajectory.max_frames = Some(horizon_frames as f64);
        let (miss, _flight, actual_index) = known_trajectory_score(&trajectory, angle, &model);
        return WireEvaluation {
            angle,
            signed_miss: miss,
            miss,
            confidence: 1.0,
            target_matches: actual_index == expected_index,
        };
    }

    let wire_margin = margin_override.unwrap_or_else(|| dynamic_wire_margin(context.min_slingshots, context.gravity));
    let obstacle_data: Vec<(f64, f64, f64, f64)> = context
        .obstacles
        .iter()
        .map(|&(x, y, raw_r)| {
            let r = raw_r + wire_margin;
            (x, y, r, r * r)
        })
        .collect();
    let max_steps = ((horizon_frames as f64) / WIRE_DT).round() as usize;
    let (planets, grid) = sync_hidden_grid(context.gravity);
    let max_ef = vec![max_steps as f64 * WIRE_DT + 10.0; context.enemies.len()];
    let res = eval_hidden_single(
        context.origin.x,
        context.origin.y,
        &planets,
        &grid,
        &obstacle_data,
        &context.enemies,
        &max_ef,
        angle.rem_euclid(360.0),
        plan.speed,
        WIRE_DT,
        max_steps,
        context.min_slingshots as i32,
        true,
    );
    let (signed_miss, miss, confidence) = if res.miss >= 1e29 {
        (f64::INFINITY, f64::INFINITY, 0.0)
    } else {
        (res.signed_miss, res.miss, res.confidence)
    };
    WireEvaluation {
        angle,
        signed_miss,
        miss,
        confidence,
        target_matches: res.target_index == expected_index,
    }
}

fn recenter_wire_hit(
    plan: &ShotPlan,
    initial: WireEvaluation,
    context: &mut WireValidationContext<'_>,
    cap_frames: usize,
) -> WireEvaluation {
    let expected_index = context
        .enemies
        .iter()
        .position(|&enemy| enemy == (plan.target.x, plan.target.y))
        .map(|index| index as i32)
        .unwrap_or(-1);
    let horizon = plan_horizon_frames(
        context.origin,
        plan.target,
        plan.speed,
        plan.flight_frames,
        cap_frames,
    );
    let wire_margin = dynamic_wire_margin(context.min_slingshots, context.gravity);
    let obstacle_data: Vec<(f64, f64, f64, f64)> = context
        .obstacles
        .iter()
        .map(|&(x, y, radius)| {
            let padded = radius + wire_margin;
            (x, y, padded, padded * padded)
        })
        .collect();
    let max_steps = ((horizon as f64) / WIRE_DT).round() as usize;
    let (planets, grid) = sync_hidden_grid(context.gravity);
    let max_ef = vec![max_steps as f64 * WIRE_DT + 10.0; context.enemies.len()];
    let eval_angle = |unwrapped_angle: f64| {
        let angle = wire_angle(unwrapped_angle);
        let result = eval_hidden_single(
            context.origin.x,
            context.origin.y,
            &planets,
            &grid,
            &obstacle_data,
            &context.enemies,
            &max_ef,
            angle.rem_euclid(360.0),
            plan.speed,
            WIRE_DT,
            max_steps,
            context.min_slingshots as i32,
            true,
        );
        let (signed_miss, miss, confidence) = if result.miss >= 1e29 {
            (f64::INFINITY, f64::INFINITY, 0.0)
        } else {
            (
                finite_or_inf(result.signed_miss),
                finite_or_inf(result.miss),
                result.confidence,
            )
        };
        WireEvaluation {
            angle,
            signed_miss,
            miss,
            confidence,
            target_matches: result.target_index == expected_index,
        }
    };
    let a0 = initial.angle;
    let mut best = initial;
    let mut evaluated = vec![a0];
    let mut samples = vec![(a0, initial.signed_miss)];
    let probe = |angle: f64,
                     evaluated: &mut Vec<f64>,
                     samples: &mut Vec<(f64, f64)>,
                     best: &mut WireEvaluation| {
        let result = eval_angle(angle);
        evaluated.push(angle);
        if result.target_matches && result.signed_miss.is_finite() {
            samples.push((angle, result.signed_miss));
        }
        if result.target_matches
            && result.miss < best.miss
            && result.confidence >= initial.confidence - 0.15
        {
            *best = result;
        }
        result
    };
    let plus = probe(a0 + 0.03, &mut evaluated, &mut samples, &mut best);
    if !plus.target_matches
        || !plus.miss.is_finite()
        || (plus.miss >= initial.miss
            && plus.signed_miss.signum() == initial.signed_miss.signum())
    {
        probe(a0 - 0.03, &mut evaluated, &mut samples, &mut best);
    }
    for _ in 0..3 {
        if best.miss <= 0.25 {
            break;
        }
        let mut opposite: Option<(usize, usize, f64)> = None;
        for i in 0..samples.len() {
            for j in i + 1..samples.len() {
                let (s0, s1) = (samples[i].1, samples[j].1);
                if s0 * s1 < 0.0 {
                    let score = s0.abs() + s1.abs();
                    if opposite.is_none_or(|(_, _, old)| score < old) {
                        opposite = Some((i, j, score));
                    }
                }
            }
        }
        let pair = opposite.map(|(i, j, _)| (i, j)).or_else(|| {
            let mut indices: Vec<usize> = (0..samples.len()).collect();
            indices.sort_by(|&i, &j| samples[i].1.abs().total_cmp(&samples[j].1.abs()));
            indices.into_iter().take(2).collect::<Vec<_>>().as_slice().first().copied().and_then(|i| {
                samples.iter().enumerate().filter(|(j, _)| *j != i).min_by(|(_, a), (_, b)| a.1.abs().total_cmp(&b.1.abs())).map(|(j, _)| (i, j))
            })
        });
        let Some((i, j)) = pair else { break };
        let (a0_s, s0_s) = samples[i];
        let (a1, s1) = samples[j];
        if (s1 - s0_s).abs() < 1e-9 {
            break;
        }
        let a_next = (a1 - s1 * (a1 - a0_s) / (s1 - s0_s)).clamp(a0 - 0.35, a0 + 0.35);
        let a_w = a0 + angle_delta_deg(wire_angle(a_next), a0);
        if evaluated.iter().any(|&angle| (angle - a_w).abs() < 1e-4) {
            break;
        }
        probe(a_w, &mut evaluated, &mut samples, &mut best);
    }
    best
}

fn evaluate_plan_batch(
    plans: &[ShotPlan],
    context: &mut WireValidationContext<'_>,
    cap_frames: usize,
) -> Vec<WireEvaluation> {
    if plans.is_empty() {
        return Vec::new();
    }
    let all_hidden_valid = plans.iter().all(|p| {
        p.exact_planets.is_none()
            && is_valid_wire_inputs(wire_angle(p.angle), p.speed, p.target, p.flight_frames)
    });
    if all_hidden_valid && plans.len() > 1 {
        let wire_margin = dynamic_wire_margin(context.min_slingshots, context.gravity);
        let obstacle_data: Vec<(f64, f64, f64, f64)> = context
            .obstacles
            .iter()
            .map(|&(x, y, raw_r)| {
                let r = raw_r + wire_margin;
                (x, y, r, r * r)
            })
            .collect();
        let mut angles = Vec::with_capacity(plans.len());
        let mut speeds = Vec::with_capacity(plans.len());
        let mut horizons = Vec::with_capacity(plans.len());
        let mut expected_indices = Vec::with_capacity(plans.len());
        for p in plans {
            let a = wire_angle(p.angle);
            angles.push(a);
            speeds.push(p.speed);
            horizons.push(plan_horizon_frames(
                context.origin,
                p.target,
                p.speed,
                p.flight_frames,
                cap_frames,
            ));
            let exp_idx = context
                .enemies
                .iter()
                .position(|&e| e == (p.target.x, p.target.y))
                .map(|i| i as i32)
                .unwrap_or(-1);
            expected_indices.push(exp_idx);
        }
        let (planets, grid) = sync_hidden_grid(context.gravity);
        let sim_results = eval_hidden_multi_dt004_par(
            context.origin.x,
            context.origin.y,
            &planets,
            grid,
            &obstacle_data,
            &context.enemies,
            &angles,
            &speeds,
            &horizons,
            context.min_slingshots,
        );
        return sim_results
            .into_iter()
            .enumerate()
            .map(|(i, res)| {
                let (signed_miss, miss, confidence) = if res.miss >= 1e29 {
                    (f64::INFINITY, f64::INFINITY, 0.0)
                } else {
                    (res.signed_miss, res.miss, res.confidence)
                };
                WireEvaluation {
                    angle: angles[i],
                    signed_miss,
                    miss,
                    confidence,
                    target_matches: res.target_index == expected_indices[i],
                }
            })
            .collect();
    }

    plans
        .iter()
        .map(|p| {
            let angle = wire_angle(p.angle);
            if !is_valid_wire_inputs(angle, p.speed, p.target, p.flight_frames) {
                return WireEvaluation {
                    angle,
                    signed_miss: f64::INFINITY,
                    miss: f64::INFINITY,
                    confidence: 0.0,
                    target_matches: false,
                };
            }
            let h = plan_horizon_frames(
                context.origin,
                p.target,
                p.speed,
                p.flight_frames,
                cap_frames,
            );
            let mut canonical_p = p.clone();
            canonical_p.angle = angle;
            evaluate_wire_plan(&canonical_p, context, h)
        })
        .collect()
}

pub fn validate_hidden_wire_plan(
    original: &ShotPlan,
    corrected: &ShotPlan,
    context: &mut WireValidationContext<'_>,
    alternate_plans: &[ShotPlan],
) -> WirePlanChoice {
    let cap_frames = if context.min_slingshots > 0 {
        CONSTRAINED_HORIZON_FRAMES
    } else {
        ORDINARY_HORIZON_FRAMES
    };

    // Preserve first-seen insertion order of `corrected` over `original` when keys differ,
    // or override with `original` if `reversed((original, corrected))` had identical keys.
    let mut unique_keys: Vec<PlanKey> = Vec::with_capacity(2);
    let mut candidate_map: HashMap<PlanKey, ShotPlan> = HashMap::with_capacity(2);
    for plan in [corrected, original] {
        let key = plan_key(plan);
        if let std::collections::hash_map::Entry::Vacant(e) = candidate_map.entry(key) {
            e.insert(plan.clone());
            unique_keys.push(key);
        } else {
            candidate_map.insert(key, plan.clone());
        }
    }

    let ordered_plans: Vec<ShotPlan> = unique_keys
        .iter()
        .map(|k| candidate_map[k].clone())
        .collect();
    let batch_evals = evaluate_plan_batch(&ordered_plans, context, cap_frames);
    let mut outcomes: HashMap<PlanKey, WireEvaluation> = HashMap::with_capacity(2);
    for (k, ev) in unique_keys.iter().zip(batch_evals.into_iter()) {
        outcomes.insert(*k, ev);
    }

    let original_key = plan_key(original);
    let corrected_key = plan_key(corrected);
    let original_result = outcomes[&original_key];
    let corrected_result = outcomes[&corrected_key];

    let mut chosen: ShotPlan;
    let mut reason: WireChoiceReason;
    let mut verified_hit: bool;
    let mut chosen_eval: WireEvaluation;

    if !corrected_result.measurable() {
        if original_result.measurable() {
            chosen = original.clone();
            reason = WireChoiceReason::CorrectedUnmeasurable;
            verified_hit = original_result.hit();
            chosen_eval = original_result;
        } else {
            chosen = corrected.clone();
            reason = WireChoiceReason::BothUnmeasurable;
            verified_hit = false;
            chosen_eval = corrected_result;
        }
    } else if original_result.hit() && !corrected_result.hit() {
        let observed = context.observations.iter().rev().find(|outcome| {
            (outcome.key.origin.x - context.origin.x).hypot(outcome.key.origin.y - context.origin.y)
                <= PLAYER_RADIUS
                && (outcome.key.target.x - original.target.x)
                    .hypot(outcome.key.target.y - original.target.y)
                    <= PLAYER_RADIUS
                && (outcome.key.speed - original.speed).abs() <= 0.6
                && angle_delta_deg(wire_angle(outcome.angle), original_result.angle).abs()
                    <= FEEDBACK_MATCH_RADIUS
        });
        let max_retry_dist = if context.min_slingshots > 0 {
            80.0
        } else {
            ENGAGE_RADIUS.max(60.0)
        };
        let can_retry = observed.is_some_and(|obs| {
            !obs.shortfall
                && PLAYER_RADIUS < obs.distance
                && obs.distance <= max_retry_dist
                && corrected.target == original.target
                && (corrected.speed - original.speed).abs() <= 0.6
                && angle_delta_deg(corrected_result.angle, original_result.angle).abs()
                    <= SECANT_MAX_STEP + 0.5
                && (corrected_result.miss <= obs.distance + 4.0
                    || original_result.confidence < 0.75)
                && corrected_result.target_matches
                && corrected_result.miss <= (obs.distance + 6.0).min(ENGAGE_RADIUS)
        });
        if can_retry {
            chosen = corrected.clone();
            reason = WireChoiceReason::ObservedMissRetry;
            verified_hit = true;
            chosen_eval = corrected_result;
        } else {
            chosen = original.clone();
            reason = WireChoiceReason::OriginalHitPreserved;
            verified_hit = original_result.hit();
            chosen_eval = original_result;
        }
    } else {
        chosen = corrected.clone();
        reason = WireChoiceReason::CorrectedEligible;
        verified_hit = corrected_result.hit();
        chosen_eval = corrected_result;
    }

    let mut evaluations: Vec<WireEvaluation> = unique_keys.iter().map(|k| outcomes[k]).collect();
    if !original_result.hit() && !corrected_result.hit() && !alternate_plans.is_empty() {
        let slice_len = alternate_plans.len().min(4);
        let alt_evals = evaluate_plan_batch(&alternate_plans[..slice_len], context, cap_frames);
        let mut found_alt = false;
        for (alternate, evaluation) in alternate_plans[..slice_len].iter().zip(alt_evals.into_iter()) {
            evaluations.push(evaluation);
            if evaluation.hit() {
                chosen = alternate.clone();
                reason = WireChoiceReason::AlternateWireHit;
                verified_hit = true;
                chosen_eval = evaluation;
                found_alt = true;
                break;
            }
        }
        if !found_alt {
            reason = WireChoiceReason::AlternatesNoWireHit;
        }
    }

    if verified_hit
        && chosen.exact_planets.is_none()
        && reason != WireChoiceReason::ObservedMissRetry
        && chosen_eval.target_matches
        && chosen_eval.miss.is_finite()
        && chosen_eval.miss > 0.65
        && chosen_eval.miss <= PLAYER_RADIUS
        && is_valid_wire_inputs(
            wire_angle(chosen.angle),
            chosen.speed,
            chosen.target,
            chosen.flight_frames,
        )
    {
        let polished = recenter_wire_hit(&chosen, chosen_eval, context, cap_frames);
        if polished.target_matches && polished.miss < chosen_eval.miss {
            chosen.angle = polished.angle;
            evaluations.push(polished);
        }
    }
    let mut canonical = chosen;
    canonical.angle = finite_or_inf(wire_angle(canonical.angle));
    WirePlanChoice {
        plan: canonical,
        reason,
        evaluations,
        verified_hit,
    }
}

pub fn engaged_wire_plan_plausible(
    plan: &ShotPlan,
    best: Option<&ShotOutcome>,
    context: &mut WireValidationContext<'_>,
) -> bool {
    let angle = wire_angle(plan.angle);
    let expected_index = context.enemies.iter().position(|&(x, y)| {
        (x - plan.target.x).hypot(y - plan.target.y) <= PLAYER_RADIUS
    });
    let Some(expected_index) = expected_index else {
        return false;
    };
    let horizon = plan_horizon_frames(
        context.origin,
        plan.target,
        plan.speed,
        plan.flight_frames,
        ORDINARY_HORIZON_FRAMES,
    );
    let mut canonical = plan.clone();
    canonical.angle = angle;
    canonical.target = Point::new(
        context.enemies[expected_index].0,
        context.enemies[expected_index].1,
    );
    let result = evaluate_wire_plan_with_margin(&canonical, context, horizon, Some(0.5));
    result.miss.is_finite()
        && result.miss < 1e29
        && result.target_matches
        && best.is_some_and(|b| {
            result.miss <= (b.distance + 8.0).clamp(16.0, ENGAGE_RADIUS)
                && angle_delta_deg(angle, wire_angle(b.angle)).abs() <= ENGAGE_MAX_STEP + 0.1
        })
}

fn hidden_shot_path(plan: &ShotPlan, context: &mut WireValidationContext<'_>) -> Vec<Point> {
    if !plan.angle.is_finite() || !plan.speed.is_finite() || plan.speed <= 0.0 {
        return Vec::new();
    }
    let radians = wire_angle(plan.angle).to_radians();
    let mut x = context.origin.x;
    let mut y = context.origin.y;
    let mut vx = plan.speed * radians.cos();
    let mut vy = -plan.speed * radians.sin();
    let (mut ax, mut ay, _) = context.gravity.acceleration_at_xy(x, y);
    let mut path = vec![Point::new(x, y)];
    let mut left_source = false;
    let total_steps = ((CONSTRAINED_HORIZON_FRAMES as f64) / WIRE_DT).round() as usize;
    let dt_half = WIRE_DT / 2.0;

    for _ in 0..total_steps {
        let nx = x + vx * WIRE_DT + ax * dt_half * WIRE_DT;
        let ny = y + vy * WIRE_DT + ay * dt_half * WIRE_DT;
        if nx < -ARENA_MARGIN
            || nx > BATTLEFIELD_W + ARENA_MARGIN
            || ny < -ARENA_MARGIN
            || ny > BATTLEFIELD_H + ARENA_MARGIN
        {
            break;
        }
        path.push(Point::new(nx, ny));
        if context
            .obstacles
            .iter()
            .any(|&(ox, oy, rad)| (nx - ox).powi(2) + (ny - oy).powi(2) <= (rad + 2.0).powi(2))
        {
            break;
        }
        let (nax, nay, _) = context.gravity.acceleration_at_xy(nx, ny);
        vx += (ax + nax) * dt_half;
        vy += (ay + nay) * dt_half;
        x = nx;
        y = ny;
        ax = nax;
        ay = nay;
        let source_dist_sq = (x - context.origin.x).powi(2) + (y - context.origin.y).powi(2);
        if left_source && source_dist_sq <= PLAYER_RADIUS * PLAYER_RADIUS {
            break;
        }
        left_source |= source_dist_sq > 25.0;
    }
    path
}

pub fn constrained_hidden_shot_safe(plan: &ShotPlan, context: &mut WireValidationContext<'_>) -> bool {
    if context.min_slingshots == 0 {
        return true;
    }
    let path = hidden_shot_path(plan, context);
    if path.is_empty() {
        return false;
    }
    let hit_radius_sq = (PLAYER_RADIUS + 0.8).powi(2);
    for index in 1..path.len() {
        let start = path[index - 1];
        let end = path[index];
        let dx = end.x - start.x;
        let dy = end.y - start.y;
        let segment_sq = dx * dx + dy * dy;
        for &(enemy_x, enemy_y) in &context.enemies {
            let (closest_x, closest_y) = if segment_sq > 0.0 {
                let proj = ((enemy_x - start.x) * dx + (enemy_y - start.y) * dy) / segment_sq;
                let frac = proj.clamp(0.0, 1.0);
                (start.x + frac * dx, start.y + frac * dy)
            } else {
                (start.x, start.y)
            };
            if (closest_x - enemy_x).powi(2) + (closest_y - enemy_y).powi(2) <= hit_radius_sq {
                let p_tuples = context.gravity.planet_tuple();
                let count = count_path_slingshots_tuples(
                    &path[..=index],
                    &p_tuples,
                    Some(Point::new(enemy_x, enemy_y)),
                );
                return count >= context.min_slingshots;
            }
        }
    }
    true
}

pub fn retry_hidden_route(
    original: &ShotPlan,
    context: &mut WireValidationContext<'_>,
) -> Option<WirePlanChoice> {
    if std::env::var("NW_HIDDEN_ROUTE_RETRY").ok().as_deref() != Some("1")
        || context.min_slingshots != 0
        || context.gravity.paths_seen < 4
    {
        return None;
    }

    let alternatives: Vec<(f64, f64)> = context
        .enemies
        .iter()
        .copied()
        .filter(|&(tx, ty)| {
            (tx - original.target.x).hypot(ty - original.target.y) > PLAYER_RADIUS
        })
        .take(2)
        .collect();
    if alternatives.is_empty() {
        return None;
    }

    let mut speeds = Vec::with_capacity(3);
    for s in [original.speed, original.speed * 0.8, original.speed * 0.6] {
        if s >= context.min_speed && !speeds.contains(&s) {
            speeds.push(s);
        }
    }
    if speeds.is_empty() {
        return None;
    }

    let origin_x = context.origin.x;
    let origin_y = context.origin.y;
    let mut route_plans = Vec::new();
    let mut angles = Vec::new();
    let mut speed_arr = Vec::new();
    let mut horizons = Vec::new();
    let mut expected_indices = Vec::new();

    for &(tx, ty) in &alternatives {
        let distance = (tx - origin_x).hypot(ty - origin_y);
        let angle = wire_angle((origin_y - ty).atan2(tx - origin_x).to_degrees());
        let exp_idx = context
            .enemies
            .iter()
            .position(|&e| e == (tx, ty))
            .map(|i| i as i32)
            .unwrap_or(-1);
        for &speed in &speeds {
            let h = ORDINARY_HORIZON_FRAMES
                .min(120usize.max((2.5 * distance / speed + 60.0).ceil() as usize));
            let plan = ShotPlan::new(angle, speed, false, Point::new(tx, ty));
            route_plans.push(plan);
            angles.push(angle);
            speed_arr.push(speed);
            horizons.push(h);
            expected_indices.push(exp_idx);
        }
    }

    let wire_margin = dynamic_wire_margin(context.min_slingshots, context.gravity);
    let obstacle_data: Vec<(f64, f64, f64, f64)> = context
        .obstacles
        .iter()
        .map(|&(x, y, raw_r)| {
            let r = raw_r + wire_margin;
            (x, y, r, r * r)
        })
        .collect();
    let (planets, grid) = sync_hidden_grid(context.gravity);
    let results = eval_hidden_multi_dt004_par(
        origin_x,
        origin_y,
        &planets,
        grid,
        &obstacle_data,
        &context.enemies,
        &angles,
        &speed_arr,
        &horizons,
        0,
    );

    for (i, res) in results.into_iter().enumerate() {
        let (signed_miss, miss, confidence) = if res.miss >= 1e29 {
            (f64::INFINITY, f64::INFINITY, 0.0)
        } else {
            (res.signed_miss, res.miss, res.confidence)
        };
        let eval = WireEvaluation {
            angle: angles[i],
            signed_miss,
            miss,
            confidence,
            target_matches: res.target_index == expected_indices[i],
        };
        if eval.hit() {
            let mut plan = route_plans[i].clone();
            plan.flight_frames = res.flight_frames;
            return Some(WirePlanChoice {
                plan,
                reason: WireChoiceReason::AlternateWireHit,
                evaluations: vec![eval],
                verified_hit: true,
            });
        }
    }
    None
}
