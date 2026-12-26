use std::collections::HashSet;
use std::sync::Arc;

use super::{
    eval_hidden_single, hidden_flight_penalty, incoming_race_penalty, should_keep_fast_opener,
    speed_cost_weight, AimContext, HiddenGrid, Point, ShotPlan, HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT,
};
use crate::protocol::{angle_delta_deg, canon_f64_bits, wire_angle_4dp, PLAYER_RADIUS};
use crate::thread_pool::global_pool;

#[path = "direct_root/midgame.rs"]
mod midgame;

#[path = "direct_root/root.rs"]
mod root;
use root::signed_miss_root;

const MIDGAME_SPEED_LIMIT: usize = 6;
const MIDGAME_TARGET_LIMIT: usize = 8;
const MIDGAME_MIN_CONFIDENCE: f64 = 0.45;

pub(super) struct Search<'a> {
    pub context: &'a AimContext,
    pub planets: &'a [(f64, f64, f64, f64)],
    pub grid: Arc<HiddenGrid>,
    pub obstacle_data: &'a [(f64, f64, f64, f64)],
    pub crashed_angles: &'a [(f64, f64)],
    pub speeds: &'a [f64],
    pub clean_miss: f64,
    pub clean_flight: f64,
    pub energy: f64,
    pub fast_multishot: bool,
}

impl Search<'_> {
    pub fn run(self) -> Option<ShotPlan> {
        self.run_excluding(&HashSet::new())
    }

    pub(in crate::strategy) fn run_excluding(
        self,
        exhausted: &HashSet<(Point, u64)>,
    ) -> Option<ShotPlan> {
        self.run_limited(usize::MAX, usize::MAX, 0.30, false, true, exhausted)
    }

    pub(in crate::strategy) fn run_quick(
        self,
        exhausted: &HashSet<(Point, u64)>,
    ) -> Option<ShotPlan> {
        let weight = |index: usize| {
            self.context
                .enemy_weights
                .get(index)
                .copied()
                .unwrap_or(0.0)
        };
        let mut targets: Vec<usize> = (0..self.context.enemies.len()).collect();
        // Don't let distant, older targets crowd every close lane out of the shortlist.
        let priority = |i| weight(i) - 0.015 * self.context.origin.dist(self.context.enemies[i]);
        targets.sort_by(|&left, &right| priority(right).total_cmp(&priority(left)));
        targets.truncate(6);
        let pairs: Vec<(f64, usize)> = self
            .speeds
            .iter()
            .flat_map(|&speed| {
                targets.iter().filter_map(move |&target| {
                    (!exhausted.contains(&(self.context.enemies[target], canon_f64_bits(speed))))
                        .then_some((speed, target))
                })
            })
            .collect();
        if pairs.is_empty() {
            return None;
        }

        let enemy_coords: Vec<(f64, f64)> = self
            .context
            .enemies
            .iter()
            .map(|enemy| (enemy.x, enemy.y))
            .collect();
        let mut context = self.pair_context_with_distance(enemy_coords, Vec::new(), 0.35, 850.0);
        context.clean_miss = 1.2;
        context.clean_flight = 55.0;
        // Each kill returns half the victim's energy. On a learned, crowded map
        // a short 8–12 speed hit can fund another shot instead of draining a spawn.
        let conserve =
            self.planets.len() >= 20 && self.context.prefer_economical_opener(self.energy);
        if conserve {
            // At 0.15 per flight frame, saving 3 energy is worth ~11 frames.
            context.speed_cost_weight = 0.55;
        }
        let pairs = Arc::new((context, pairs));
        let results = global_pool().par_map(
            pairs.1.len(),
            1,
            Arc::clone(&pairs),
            |(context, pairs), index| evaluate_pair(context, pairs[index]),
        );
        let mut candidates = Vec::new();
        for ((_, target), result) in pairs.1.iter().copied().zip(results) {
            let Some((plan, quality)) = result else {
                continue;
            };
            let score = weight(target) + quality;
            candidates.push((score, plan));
        }
        self.best_candidate(candidates, conserve)
    }

    #[cfg(test)]
    fn run_with_limits(
        self,
        speed_limit: usize,
        target_limit: usize,
        minimum_confidence: f64,
        rank_targets_by_evidence: bool,
        allow_parallel_pairs: bool,
    ) -> Option<ShotPlan> {
        self.run_limited(
            speed_limit,
            target_limit,
            minimum_confidence,
            rank_targets_by_evidence,
            allow_parallel_pairs,
            &HashSet::new(),
        )
    }

    fn run_limited(
        self,
        speed_limit: usize,
        target_limit: usize,
        minimum_confidence: f64,
        rank_targets_by_evidence: bool,
        allow_parallel_pairs: bool,
        exhausted: &HashSet<(Point, u64)>,
    ) -> Option<ShotPlan> {
        let enemy_coords: Vec<(f64, f64)> = self
            .context
            .enemies
            .iter()
            .map(|enemy| (enemy.x, enemy.y))
            .collect();
        let weight = |index: usize| {
            self.context
                .enemy_weights
                .get(index)
                .copied()
                .unwrap_or(0.0)
        };
        let mut target_indices: Vec<usize> = (0..enemy_coords.len()).collect();
        if rank_targets_by_evidence {
            target_indices.sort_by(|&left, &right| weight(right).total_cmp(&weight(left)));
        }
        target_indices.truncate(target_limit);
        let pool = global_pool();
        let mut candidates = Vec::new();
        for &speed in self.speeds.iter().take(speed_limit) {
            let speed_targets: Vec<usize> = target_indices
                .iter()
                .copied()
                .filter(|&target| {
                    !exhausted.contains(&(self.context.enemies[target], canon_f64_bits(speed)))
                })
                .collect();
            if speed_targets.is_empty() {
                continue;
            }
            let context = Arc::new(self.pair_context(
                enemy_coords.clone(),
                speed_targets,
                minimum_confidence,
            ));
            let results = if allow_parallel_pairs {
                pool.par_map(
                    context.targets.len(),
                    1,
                    Arc::clone(&context),
                    move |ctx, index| evaluate_pair(ctx, (speed, ctx.targets[index])),
                )
            } else {
                context
                    .targets
                    .iter()
                    .map(|&target| evaluate_pair(&context, (speed, target)))
                    .collect()
            };
            for (result, &target) in results.into_iter().zip(&context.targets) {
                let Some((plan, quality)) = result else {
                    continue;
                };
                let score = weight(target) + quality;
                candidates.push((score, plan));
            }
        }
        self.best_candidate(candidates, false)
    }

    fn best_candidate(&self, candidates: Vec<(f64, ShotPlan)>, conserve: bool) -> Option<ShotPlan> {
        candidates
            .iter()
            .filter_map(|(score, plan)| {
                if self.fast_multishot || plan.speed >= 15.0 {
                    return Some((*score, plan.clone()));
                }
                let target_index = self
                    .context
                    .enemies
                    .iter()
                    .position(|target| *target == plan.target)?;
                let Some(fast_flight) = candidates
                    .iter()
                    .filter(|(_, candidate)| {
                        candidate.target == plan.target && candidate.speed >= 15.0
                    })
                    .map(|(_, candidate)| candidate.flight_frames)
                    .filter(|flight| flight.is_finite())
                    .min_by(f64::total_cmp)
                else {
                    return Some((*score, plan.clone()));
                };
                let contested = incoming_race_penalty(
                    self.context
                        .enemy_incoming
                        .get(target_index)
                        .copied()
                        .flatten(),
                    plan.flight_frames,
                ) > 0.0;
                // A recent launch elsewhere isn't a race for this target.
                // Only relax the opener guard on short, uncontested lanes.
                if conserve && !contested && plan.flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT
                {
                    return Some((*score, plan.clone()));
                }
                let loses_race = self.context.competitive_pressure || contested;
                (!should_keep_fast_opener(self.energy, loses_race, plan.flight_frames, fast_flight))
                    .then_some((*score, plan.clone()))
            })
            .max_by(|left, right| left.0.total_cmp(&right.0))
            .map(|(_, plan)| plan)
    }

    fn pair_context(
        &self,
        enemies: Vec<(f64, f64)>,
        targets: Vec<usize>,
        minimum_confidence: f64,
    ) -> ParallelPairContext {
        self.pair_context_with_distance(enemies, targets, minimum_confidence, 550.0)
    }

    fn pair_context_with_distance(
        &self,
        enemies: Vec<(f64, f64)>,
        targets: Vec<usize>,
        minimum_confidence: f64,
        max_distance: f64,
    ) -> ParallelPairContext {
        ParallelPairContext {
            origin: self.context.origin,
            enemies,
            enemy_incoming: self.context.enemy_incoming.clone(),
            planets: self.planets.to_vec(),
            grid: Arc::clone(&self.grid),
            obstacles: self.obstacle_data.to_vec(),
            crashed_angles: self.crashed_angles.to_vec(),
            clean_miss: self.clean_miss,
            clean_flight: self.clean_flight,
            speed_cost_weight: speed_cost_weight(
                self.energy,
                self.context.enemies.len(),
                self.fast_multishot,
            ),
            fast_multishot: self.fast_multishot,
            minimum_confidence,
            max_distance,
            targets,
        }
    }
}

struct ParallelPairContext {
    origin: super::Point,
    enemies: Vec<(f64, f64)>,
    enemy_incoming: Vec<Option<(f64, f64)>>,
    planets: Vec<(f64, f64, f64, f64)>,
    grid: Arc<HiddenGrid>,
    obstacles: Vec<(f64, f64, f64, f64)>,
    crashed_angles: Vec<(f64, f64)>,
    clean_miss: f64,
    clean_flight: f64,
    speed_cost_weight: f64,
    fast_multishot: bool,
    minimum_confidence: f64,
    max_distance: f64,
    targets: Vec<usize>,
}

fn evaluate_pair(
    context: &ParallelPairContext,
    (speed, target_index): (f64, usize),
) -> Option<(ShotPlan, f64)> {
    let (origin_x, origin_y) = (context.origin.x, context.origin.y);
    let enemy_coords = &context.enemies;
    let enemy = Point::new(enemy_coords[target_index].0, enemy_coords[target_index].1);
    let distance = (enemy.x - origin_x).hypot(enemy.y - origin_y);
    if !distance.is_finite() || distance > context.max_distance || distance <= PLAYER_RADIUS {
        return None;
    }
    let bearing = (origin_y - enemy.y)
        .atan2(enemy.x - origin_x)
        .to_degrees()
        .rem_euclid(360.0);
    // Pairs are already parallel. Borrow their physics data for the probes
    // instead of cloning an entire batch context for each secant step.
    let max_frames = (2.5 * distance / speed + 60.0)
        .clamp(120.0, 600.0)
        .min(context.clean_flight + 5.0);
    let max_steps = (max_frames / 0.5).ceil() as usize;
    let probe = |angle| {
        let result = eval_hidden_single(
            origin_x,
            origin_y,
            &context.planets,
            &context.grid,
            &context.obstacles,
            &[enemy_coords[target_index]],
            &[max_frames],
            angle,
            speed,
            0.5,
            max_steps,
            0,
            true,
        );
        (result.miss < 1e29).then_some((result.signed_miss, target_index))
    };
    // A planet blocking one side of the sweep must not invalidate a sign
    // change on the other. Never bracket across an obstructed sample.
    let sample = |angle| probe(angle).map(|(miss, index)| (angle, miss, index));
    let mut left = sample(bearing);
    let mut right = left;
    let root = [4.0, 8.0, 16.0].into_iter().find_map(|offset| {
        let next_left = sample(bearing - offset);
        let next_right = sample(bearing + offset);
        let root = [(next_left, left), (right, next_right)]
            .into_iter()
            .find_map(|(lo, hi)| signed_miss_root(&[lo?, hi?], target_index, probe));
        left = next_left;
        right = next_right;
        root
    })?;
    // Always check all opponents at wire precision, including interceptors
    // deliberately left out of the coarse, single-target root search.
    let fine_steps = (max_frames / 0.04).ceil() as usize;
    let fine_enemy_frames = vec![max_frames; enemy_coords.len()];
    let center = wire_angle_4dp(root);
    let verify_angles = [center - 0.03, center, center + 0.03].map(|angle| angle.rem_euclid(360.0));
    let verified = verify_angles.map(|angle| {
        eval_hidden_single(
            origin_x,
            origin_y,
            &context.planets,
            &context.grid,
            &context.obstacles,
            enemy_coords,
            &fine_enemy_frames,
            angle,
            speed,
            0.04,
            fine_steps,
            0,
            true,
        )
    });
    let center_result = verified[1];
    let worst_miss = verified.iter().try_fold(0.0_f64, |worst, result| {
        (usize::try_from(result.target_index).ok() == Some(target_index)
            && result.miss.is_finite()
            && result.miss <= PLAYER_RADIUS + 0.25)
            .then(|| worst.max(result.miss))
    })?;
    if !center_result.confidence.is_finite()
        || !center_result.flight_frames.is_finite()
        || center_result.miss > context.clean_miss
        || center_result.confidence < context.minimum_confidence
        || center_result.flight_frames > context.clean_flight
        || (speed < 10.0 && center_result.flight_frames > HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT)
        || (context.fast_multishot && speed >= 10.0 && center_result.flight_frames > 55.0)
        || !avoids_crashed_angle(speed, center, &context.crashed_angles)
    {
        return None;
    }
    let mut plan = ShotPlan::new(center, speed, true, enemy);
    plan.flight_frames = center_result.flight_frames;
    let quality = center_result.confidence
        - 0.06 * plan.flight_frames
        - 0.25 * worst_miss
        - incoming_race_penalty(
            context.enemy_incoming.get(target_index).copied().flatten(),
            plan.flight_frames,
        )
        - hidden_flight_penalty(plan.flight_frames);
    let quality = quality - context.speed_cost_weight * plan.speed;
    Some((plan, quality))
}

pub(super) const fn early_enabled(enabled: bool, paths_seen: usize, min_slingshots: usize) -> bool {
    enabled && paths_seen > 0 && paths_seen < 4 && min_slingshots == 0
}

pub(super) const fn midgame_enabled(
    paths_seen: usize,
    min_slingshots: usize,
    mature: bool,
) -> bool {
    paths_seen >= 4 && min_slingshots == 0 && !mature
}

pub(super) fn avoids_crashed_angle(speed: f64, angle: f64, crashed_angles: &[(f64, f64)]) -> bool {
    !crashed_angles
        .iter()
        .any(|&(crashed_speed, crashed_angle)| {
            (crashed_speed - speed).abs() < 0.1
                && angle_delta_deg(angle, crashed_angle).abs() <= 1.4 + 1e-9
        })
}

#[cfg(test)]
#[path = "direct_root/tests.rs"]
mod tests;
