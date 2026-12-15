//! Wire-precision angle and speed refinement with batch parallel evaluation support.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use crate::protocol::{angle_delta_deg, canon_f64_bits, wire_angle_4dp};

pub const SPEED_TIERS: &[f64] = &[
    5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0,
];
pub const SPEED_OFFSETS: &[f64] = &[
    -2.0, -1.0, -0.5, -0.25, -0.1, -0.05, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0,
];
pub const ANGLE_OFFSETS: &[f64] = &[0.0, -0.002, 0.002];
pub const MAX_REFINEMENT_CALLS: usize = 110;
pub const MAX_MISS: f64 = 4.0;

#[derive(Debug, Clone, Copy)]
pub struct EvaluationInput {
    pub angle: f64,
    pub speed: f64,
    pub target: (f64, f64),
    pub min_slingshots: usize,
    pub horizon_frames: usize,
}

impl PartialEq for EvaluationInput {
    fn eq(&self, other: &Self) -> bool {
        self.angle == other.angle
            && self.speed == other.speed
            && self.target.0 == other.target.0
            && self.target.1 == other.target.1
            && self.min_slingshots == other.min_slingshots
            && self.horizon_frames == other.horizon_frames
    }
}

impl Eq for EvaluationInput {}

impl Hash for EvaluationInput {
    fn hash<H: Hasher>(&self, state: &mut H) {
        canon_f64_bits(self.angle).hash(state);
        canon_f64_bits(self.speed).hash(state);
        canon_f64_bits(self.target.0).hash(state);
        canon_f64_bits(self.target.1).hash(state);
        self.min_slingshots.hash(state);
        self.horizon_frames.hash(state);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvaluationResult {
    pub signed_miss: f64,
    pub miss: f64,
    pub confidence: f64,
    pub flight_frames: f64,
    pub target: (f64, f64),
    pub slingshots: usize,
}

#[derive(Debug, Clone)]
pub struct RefinementResult {
    pub plan: Option<EvaluationInput>,
    pub evaluation: Option<EvaluationResult>,
    pub evaluation_count: usize,
}

#[derive(Debug, Clone)]
pub struct RefinementRequest {
    pub finalists: Vec<EvaluationInput>,
    pub energy: f64,
    pub min_slingshots: usize,
    pub crashed_angles: Vec<(f64, f64)>,
    pub max_enemy_distance: Option<f64>,
}

/// Return affordable standard speed tiers in established preference order.
pub fn affordable_speed_tiers(energy: f64, min_slingshots: usize) -> Vec<f64> {
    if !energy.is_finite() {
        return Vec::new();
    }
    let tiers: Vec<f64> = SPEED_TIERS
        .iter()
        .copied()
        .filter(|&s| s <= energy)
        .collect();
    let preferred: &[f64] = if min_slingshots >= 4 {
        &[15.0, 10.0, 20.0]
    } else {
        &[15.0, 20.0, 10.0]
    };
    let mut ordered = Vec::with_capacity(tiers.len());
    for &p in preferred {
        if tiers.contains(&p) {
            ordered.push(p);
        }
    }
    let mut rest: Vec<f64> = tiers
        .into_iter()
        .filter(|s| !preferred.contains(s))
        .collect();
    rest.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ordered.extend(rest);
    ordered
}

pub fn constrained_horizon_frames(
    max_enemy_distance: f64,
    speed: f64,
    min_slingshots: usize,
) -> usize {
    if min_slingshots == 0 || !max_enemy_distance.is_finite() || !speed.is_finite() || speed <= 0.0
    {
        return 1998;
    }
    let est = (2.4 * max_enemy_distance / speed + 100.0).ceil() as usize;
    est.max(420 + 160 * min_slingshots).min(1998)
}

/// Normalize, sort, and deduplicate seed angles in `[0, 360)`.
pub fn preserve_seed_angles(angles: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(angles.len());
    out.extend(
        angles
            .iter()
            .copied()
            .filter(|angle| angle.is_finite())
            .map(|angle| angle.rem_euclid(360.0)),
    );
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    out.dedup_by(|left, right| canon_f64_bits(*left) == canon_f64_bits(*right));
    out
}

pub fn wire_speed(speed: f64, energy: f64) -> Option<f64> {
    if !speed.is_finite() || !energy.is_finite() || energy < 0.01 {
        return None;
    }
    let affordable_cap = energy.min(50.0);
    let clamped = speed.max(0.01).min(affordable_cap);
    let rounded = (clamped * 100.0).round() / 100.0;
    let floored_cap = (affordable_cap * 100.0).floor() / 100.0;
    Some(rounded.min(floored_cap))
}

fn eligible(candidate: &EvaluationInput, result: &EvaluationResult, slingshots: usize) -> bool {
    result.signed_miss.is_finite()
        && result.miss.is_finite()
        && result.confidence.is_finite()
        && result.flight_frames.is_finite()
        && candidate.angle.is_finite()
        && candidate.speed.is_finite()
        && result.miss <= MAX_MISS
        && result.target == candidate.target
        && result.slingshots >= slingshots
}

fn cost(result: &EvaluationResult, speed: f64) -> f64 {
    result.miss + 0.06 * result.flight_frames + 0.01 * speed
}

fn is_blocked(candidate: &EvaluationInput, crashed_angles: &[(f64, f64)]) -> bool {
    crashed_angles.iter().any(|&(cs, ca)| {
        (cs - candidate.speed).abs() < 0.1
            && angle_delta_deg(candidate.angle, ca).abs() <= 1.4 + 1e-9
    })
}

fn route_horizon(candidate: EvaluationInput, max_enemy_distance: Option<f64>) -> EvaluationInput {
    if candidate.min_slingshots == 0 {
        return candidate;
    }
    if let Some(max_d) = max_enemy_distance {
        let required = constrained_horizon_frames(max_d, candidate.speed, candidate.min_slingshots);
        let horizon = candidate.horizon_frames.max(required).min(1998);
        EvaluationInput {
            horizon_frames: horizon,
            ..candidate
        }
    } else {
        candidate
    }
}

fn neighbors(
    candidate: &EvaluationInput,
    energy: f64,
    max_enemy_distance: Option<f64>,
) -> Vec<EvaluationInput> {
    let pairs = [
        (candidate.angle - 0.004, candidate.speed),
        (candidate.angle + 0.004, candidate.speed),
        (candidate.angle, candidate.speed - 0.01),
        (candidate.angle, candidate.speed + 0.01),
    ];
    let mut out = Vec::with_capacity(4);
    for (ang, spd) in pairs {
        if let Some(ws) = wire_speed(spd, energy) {
            out.push(route_horizon(
                EvaluationInput {
                    angle: wire_angle_4dp(ang),
                    speed: ws,
                    target: candidate.target,
                    min_slingshots: candidate.min_slingshots,
                    horizon_frames: candidate.horizon_frames,
                },
                max_enemy_distance,
            ));
        }
    }
    out
}

fn eval_inputs_batch<F>(
    cands: &[EvaluationInput],
    evaluations: &mut HashMap<EvaluationInput, Option<EvaluationResult>>,
    crashed_angles: &[(f64, f64)],
    budget: Option<&mut usize>,
    actual_calls: &mut usize,
    batch_evaluator: &mut F,
) where
    F: FnMut(&[EvaluationInput]) -> Vec<EvaluationResult>,
{
    let mut pending = Vec::new();
    let mut rem_budget = budget.as_deref().copied().unwrap_or(usize::MAX);
    for &cand in cands {
        if evaluations.contains_key(&cand) {
            continue;
        }
        if is_blocked(&cand, crashed_angles) {
            evaluations.insert(cand, None);
            continue;
        }
        if !pending.contains(&cand) {
            if rem_budget == 0 {
                continue;
            }
            if rem_budget != usize::MAX {
                rem_budget -= 1;
            }
            pending.push(cand);
        }
    }
    if let Some(b) = budget {
        *b = rem_budget;
    }
    if pending.is_empty() {
        return;
    }
    let results = batch_evaluator(&pending);
    *actual_calls += pending.len();
    for (cand, res) in pending.into_iter().zip(results) {
        evaluations.insert(cand, Some(res));
    }
}

/// Refine at most two exact finalists using a strict 110-call shared budget.
pub fn refine_wire_speed<F>(request: &RefinementRequest, mut batch_evaluator: F) -> RefinementResult
where
    F: FnMut(&[EvaluationInput]) -> Vec<EvaluationResult>,
{
    if request.min_slingshots > 0 {
        let mut evaluations: HashMap<EvaluationInput, Option<EvaluationResult>> = HashMap::new();
        let mut actual_calls = 0usize;

        let mut chosen: Option<EvaluationInput> = None;
        let mut chosen_result: Option<EvaluationResult> = None;
        for original in request.finalists.iter().take(2) {
            if !original.angle.is_finite() || !original.speed.is_finite() {
                continue;
            }
            let Some(base_speed) = wire_speed(original.speed, request.energy) else {
                continue;
            };
            let base = route_horizon(
                EvaluationInput {
                    angle: wire_angle_4dp(original.angle),
                    speed: base_speed,
                    target: original.target,
                    min_slingshots: request.min_slingshots,
                    horizon_frames: original.horizon_frames,
                },
                request.max_enemy_distance,
            );
            eval_inputs_batch(
                &[base],
                &mut evaluations,
                &request.crashed_angles,
                None,
                &mut actual_calls,
                &mut batch_evaluator,
            );
            let Some(Some(base_result)) = evaluations.get(&base).copied() else {
                continue;
            };
            if !eligible(&base, &base_result, request.min_slingshots) {
                continue;
            }

            let offsets = [(-0.002, 0.0), (0.002, 0.0), (0.0, -0.05), (0.0, 0.05)];
            let mut probe_candidates = Vec::with_capacity(4);
            for (ang_off, spd_off) in offsets {
                if let Some(spd) = wire_speed(base.speed + spd_off, request.energy) {
                    probe_candidates.push(route_horizon(
                        EvaluationInput {
                            angle: wire_angle_4dp(base.angle + ang_off),
                            speed: spd,
                            target: base.target,
                            min_slingshots: request.min_slingshots,
                            horizon_frames: base.horizon_frames,
                        },
                        request.max_enemy_distance,
                    ));
                }
            }
            eval_inputs_batch(
                &probe_candidates,
                &mut evaluations,
                &request.crashed_angles,
                None,
                &mut actual_calls,
                &mut batch_evaluator,
            );

            let mut candidates = vec![(base, base_result)];
            for &cand in &probe_candidates {
                if let Some(Some(res)) = evaluations.get(&cand).copied() {
                    if eligible(&cand, &res, request.min_slingshots) {
                        candidates.push((cand, res));
                    }
                }
            }
            let left_cand = probe_candidates.first().copied();
            let right_cand = probe_candidates.get(1).copied();
            let left_ok = left_cand.is_some_and(|c| {
                evaluations
                    .get(&c)
                    .and_then(|r| *r)
                    .is_some_and(|r| eligible(&c, &r, request.min_slingshots))
            });
            let right_ok = right_cand.is_some_and(|c| {
                evaluations
                    .get(&c)
                    .and_then(|r| *r)
                    .is_some_and(|r| eligible(&c, &r, request.min_slingshots))
            });

            let slingshot_rank = |&(cand, res): &(EvaluationInput, EvaluationResult)| -> f64 {
                let mut score = cost(&res, cand.speed);
                if cand == base && (left_ok != right_ok) {
                    score += 0.35;
                } else if left_cand == Some(cand)
                    && left_ok
                    && !right_ok
                    && res.miss <= base_result.miss + 0.4
                {
                    score -= 0.15;
                } else if right_cand == Some(cand)
                    && right_ok
                    && !left_ok
                    && res.miss <= base_result.miss + 0.4
                {
                    score -= 0.15;
                }
                score
            };

            let (cand, res) = *candidates
                .iter()
                .min_by(|a, b| {
                    slingshot_rank(a)
                        .partial_cmp(&slingshot_rank(b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .unwrap();

            if chosen_result
                .is_none_or(|cr| cost(&res, cand.speed) < cost(&cr, chosen.unwrap().speed))
            {
                chosen = Some(cand);
                chosen_result = Some(res);
            }
        }
        return RefinementResult {
            plan: chosen,
            evaluation: chosen_result,
            evaluation_count: actual_calls,
        };
    }

    let mut budget = MAX_REFINEMENT_CALLS;
    let mut evaluations: HashMap<EvaluationInput, Option<EvaluationResult>> = HashMap::new();
    let mut actual_calls = 0usize;

    let mut chosen: Option<EvaluationInput> = None;
    let mut chosen_result: Option<EvaluationResult> = None;
    for original in request.finalists.iter().take(2) {
        if !original.angle.is_finite() || !original.speed.is_finite() {
            continue;
        }
        let Some(base_speed) = wire_speed(original.speed, request.energy) else {
            continue;
        };
        let base = route_horizon(
            EvaluationInput {
                angle: wire_angle_4dp(original.angle),
                speed: base_speed,
                target: original.target,
                min_slingshots: request.min_slingshots,
                horizon_frames: original.horizon_frames,
            },
            request.max_enemy_distance,
        );
        eval_inputs_batch(
            &[base],
            &mut evaluations,
            &request.crashed_angles,
            Some(&mut budget),
            &mut actual_calls,
            &mut batch_evaluator,
        );
        let Some(Some(base_result)) = evaluations.get(&base).copied() else {
            continue;
        };
        let base_measurable = base_result.signed_miss.is_finite()
            && base_result.miss.is_finite()
            && base_result.confidence.is_finite()
            && base_result.flight_frames.is_finite();
        let base_cost = if base_measurable {
            cost(&base_result, base.speed)
        } else {
            f64::INFINITY
        };
        if request.min_slingshots == 0 && chosen.is_none() {
            chosen = Some(base);
            chosen_result = if base_measurable {
                Some(base_result)
            } else {
                None
            };
        }

        let mut sweep_list = Vec::with_capacity((1 + SPEED_OFFSETS.len()) * ANGLE_OFFSETS.len());
        for &offset in std::iter::once(&0.0).chain(SPEED_OFFSETS.iter()) {
            let Some(speed) = wire_speed(base_speed + offset, request.energy) else {
                continue;
            };
            for &angle_offset in ANGLE_OFFSETS {
                sweep_list.push(route_horizon(
                    EvaluationInput {
                        angle: wire_angle_4dp(base.angle + angle_offset),
                        speed,
                        target: base.target,
                        min_slingshots: request.min_slingshots,
                        horizon_frames: base.horizon_frames,
                    },
                    request.max_enemy_distance,
                ));
            }
        }
        eval_inputs_batch(
            &sweep_list,
            &mut evaluations,
            &request.crashed_angles,
            Some(&mut budget),
            &mut actual_calls,
            &mut batch_evaluator,
        );

        let mut candidates: Vec<(EvaluationInput, EvaluationResult)> = Vec::new();
        let mut seen = HashSet::new();
        for cand in sweep_list {
            if !seen.insert(cand) {
                continue;
            }
            if let Some(Some(res)) = evaluations.get(&cand).copied() {
                if eligible(&cand, &res, request.min_slingshots) {
                    candidates.push((cand, res));
                }
            }
        }
        candidates.sort_by(|a, b| {
            cost(&a.1, a.0.speed)
                .partial_cmp(&cost(&b.1, b.0.speed))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (cand, res) in candidates.into_iter().take(3) {
            let cand_cost = cost(&res, cand.speed);
            if cand_cost + 1e-12 >= base_cost {
                continue;
            }
            let cand_neighbors = neighbors(&cand, request.energy, request.max_enemy_distance);
            eval_inputs_batch(
                &cand_neighbors,
                &mut evaluations,
                &request.crashed_angles,
                Some(&mut budget),
                &mut actual_calls,
                &mut batch_evaluator,
            );
            let robust = cand_neighbors.iter().all(|n| {
                evaluations
                    .get(n)
                    .and_then(|r| *r)
                    .is_some_and(|nr| eligible(n, &nr, request.min_slingshots))
            });
            if robust
                && (chosen_result.is_none()
                    || chosen.is_none()
                    || cand_cost < cost(&chosen_result.unwrap(), chosen.unwrap().speed))
            {
                chosen = Some(cand);
                chosen_result = Some(res);
            }
        }
    }

    RefinementResult {
        plan: chosen,
        evaluation: chosen_result,
        evaluation_count: actual_calls,
    }
}
