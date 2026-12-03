use std::sync::Arc;

use super::{eval_hidden_batch_par, AimContext, HiddenGrid, Point, ShotPlan};
use crate::protocol::{angle_delta_deg, wire_angle_4dp, PLAYER_RADIUS};
use crate::thread_pool::global_pool;

#[path = "direct_root/root.rs"]
mod root;
use root::signed_miss_root;

const MIDGAME_SPEED_LIMIT: usize = 3;
const MIDGAME_TARGET_LIMIT: usize = 4;
const MIDGAME_MIN_CONFIDENCE: f64 = 0.45;
const PARALLEL_PAIR_THRESHOLD: usize = 4;
const MAX_PARALLEL_PAIRS: usize = 3;

pub(super) struct Search<'a> {
    pub context: &'a AimContext,
    pub planets: &'a [(f64, f64, f64, f64)],
    pub grid: Arc<HiddenGrid>,
    pub obstacle_data: &'a [(f64, f64, f64, f64)],
    pub crashed_angles: &'a [(f64, f64)],
    pub speeds: &'a [f64],
    pub clean_miss: f64,
    pub clean_flight: f64,
}

impl Search<'_> {
    pub fn run(self) -> Option<ShotPlan> {
        self.run_with_limits(usize::MAX, usize::MAX, 0.30, false, true)
    }

    pub fn run_midgame(self) -> Option<ShotPlan> {
        self.run_with_limits(
            MIDGAME_SPEED_LIMIT,
            MIDGAME_TARGET_LIMIT,
            MIDGAME_MIN_CONFIDENCE,
            true,
            true,
        )
    }

    fn run_with_limits(
        self,
        speed_limit: usize,
        target_limit: usize,
        minimum_confidence: f64,
        rank_targets_by_evidence: bool,
        allow_parallel_pairs: bool,
    ) -> Option<ShotPlan> {
        let enemy_coords: Vec<(f64, f64)> = self
            .context
            .enemies
            .iter()
            .map(|enemy| (enemy.x, enemy.y))
            .collect();
        let mut target_indices: Vec<usize> = (0..self.context.enemies.len()).collect();
        if rank_targets_by_evidence {
            target_indices.sort_by(|&left, &right| {
                self.context
                    .enemy_weights
                    .get(right)
                    .copied()
                    .unwrap_or(0.0)
                    .partial_cmp(&self.context.enemy_weights.get(left).copied().unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        target_indices.truncate(target_limit);
        let pairs: Vec<(f64, usize)> = self
            .speeds
            .iter()
            .take(speed_limit)
            .flat_map(|&speed| target_indices.iter().map(move |&target| (speed, target)))
            .collect();
        let pool = global_pool();
        let mut pair_start = 0;
        while pair_start < pairs.len() {
            let pair_count = if pair_start > 0
                && allow_parallel_pairs
                && pool.num_threads() > 1
                && pairs.len() >= PARALLEL_PAIR_THRESHOLD
            {
                MAX_PARALLEL_PAIRS.min(pairs.len() - pair_start)
            } else {
                1
            };
            let pair_batch = &pairs[pair_start..pair_start + pair_count];
            let batch_results = if pair_count == 1 {
                vec![evaluate_pair(
                    &self,
                    &enemy_coords,
                    pair_batch[0],
                    minimum_confidence,
                )]
            } else {
                let context = Arc::new(ParallelPairContext {
                    origin: self.context.origin,
                    enemies: enemy_coords.clone(),
                    planets: self.planets.to_vec(),
                    grid: Arc::clone(&self.grid),
                    obstacles: self.obstacle_data.to_vec(),
                    crashed_angles: self.crashed_angles.to_vec(),
                    clean_miss: self.clean_miss,
                    clean_flight: self.clean_flight,
                    minimum_confidence,
                    pairs: pair_batch.to_vec(),
                });
                pool.par_map(pair_count, 1, context, |ctx, index| {
                    evaluate_pair_owned(ctx, index)
                })
            };
            if let Some(plan) = batch_results.into_iter().flatten().next() {
                return Some(plan);
            }
            pair_start += pair_count;
        }
        None
    }
}

struct ParallelPairContext {
    origin: super::Point,
    enemies: Vec<(f64, f64)>,
    planets: Vec<(f64, f64, f64, f64)>,
    grid: Arc<HiddenGrid>,
    obstacles: Vec<(f64, f64, f64, f64)>,
    crashed_angles: Vec<(f64, f64)>,
    clean_miss: f64,
    clean_flight: f64,
    minimum_confidence: f64,
    pairs: Vec<(f64, usize)>,
}

fn evaluate_pair(
    search: &Search<'_>,
    enemy_coords: &[(f64, f64)],
    pair: (f64, usize),
    minimum_confidence: f64,
) -> Option<ShotPlan> {
    let context = ParallelPairContext {
        origin: search.context.origin,
        enemies: enemy_coords.to_vec(),
        planets: search.planets.to_vec(),
        grid: Arc::clone(&search.grid),
        obstacles: search.obstacle_data.to_vec(),
        crashed_angles: search.crashed_angles.to_vec(),
        clean_miss: search.clean_miss,
        clean_flight: search.clean_flight,
        minimum_confidence,
        pairs: vec![pair],
    };
    evaluate_pair_owned(&context, 0)
}

fn evaluate_pair_owned(context: &ParallelPairContext, pair_index: usize) -> Option<ShotPlan> {
    let (origin_x, origin_y) = (context.origin.x, context.origin.y);
    let (speed, target_index) = context.pairs[pair_index];
    let enemy_coords = &context.enemies;
    let enemy = Point::new(enemy_coords[target_index].0, enemy_coords[target_index].1);
    let offsets = [-8.0, -4.0, 0.0, 4.0, 8.0];
    let distance = (enemy.x - origin_x).hypot(enemy.y - origin_y);
    if !distance.is_finite() || distance > 550.0 || distance <= PLAYER_RADIUS {
        return None;
    }
    let bearing = (origin_y - enemy.y)
        .atan2(enemy.x - origin_x)
        .to_degrees()
        .rem_euclid(360.0);
    let sample_angles: Vec<f64> = offsets.iter().map(|offset| bearing + offset).collect();
    let max_frames = (2.5 * distance / speed + 60.0).clamp(120.0, 600.0);
    let max_steps = (max_frames / 0.5).ceil() as usize;
    let max_enemy_frames = vec![max_frames + 10.0; enemy_coords.len()];
    let sample_results = eval_hidden_batch_par(
        origin_x,
        origin_y,
        &context.planets,
        Arc::clone(&context.grid),
        &context.obstacles,
        enemy_coords,
        &max_enemy_frames,
        &sample_angles,
        speed,
        0.5,
        max_steps,
        0,
        true,
    );
    if sample_results.len() != sample_angles.len() {
        return None;
    }
    let samples: Vec<(f64, f64, usize)> = sample_angles
        .iter()
        .copied()
        .zip(&sample_results)
        .map(|(angle, result)| {
            (
                angle,
                result.signed_miss,
                usize::try_from(result.target_index).unwrap_or(usize::MAX),
            )
        })
        .collect();
    let root = signed_miss_root(&samples, target_index, |angle| {
        let result = eval_hidden_batch_par(
            origin_x,
            origin_y,
            &context.planets,
            Arc::clone(&context.grid),
            &context.obstacles,
            enemy_coords,
            &max_enemy_frames,
            &[angle],
            speed,
            0.5,
            max_steps,
            0,
            true,
        )
        .into_iter()
        .next()?;
        Some((
            result.signed_miss,
            usize::try_from(result.target_index).unwrap_or(usize::MAX),
        ))
    })?;
    let fine_steps = ((max_frames + 30.0) / 0.04).ceil() as usize;
    let fine_enemy_frames = vec![fine_steps as f64 * 0.04 + 10.0; enemy_coords.len()];
    let center = wire_angle_4dp(root);
    let verify_angles = [center - 0.03, center, center + 0.03].map(|angle| angle.rem_euclid(360.0));
    let verified = eval_hidden_batch_par(
        origin_x,
        origin_y,
        &context.planets,
        Arc::clone(&context.grid),
        &context.obstacles,
        enemy_coords,
        &fine_enemy_frames,
        &verify_angles,
        speed,
        0.04,
        fine_steps,
        0,
        true,
    );
    if verified.len() != verify_angles.len() {
        return None;
    }
    let center_result = *verified.get(1)?;
    let neighbors_are_robust = verified.iter().all(|result| {
        result.target_index == target_index as i32
            && result.miss.is_finite()
            && result.miss <= PLAYER_RADIUS + 0.25
    });
    if !neighbors_are_robust
        || !center_result.miss.is_finite()
        || !center_result.confidence.is_finite()
        || !center_result.flight_frames.is_finite()
        || center_result.miss > context.clean_miss
        || center_result.confidence < context.minimum_confidence
        || center_result.flight_frames > context.clean_flight
        || !avoids_crashed_angle(speed, center, &context.crashed_angles)
    {
        return None;
    }
    let mut plan = ShotPlan::new(center, speed, true, enemy);
    plan.flight_frames = center_result.flight_frames;
    Some(plan)
}

pub(super) fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(super) const fn early_enabled(enabled: bool, paths_seen: usize, min_slingshots: usize) -> bool {
    enabled && paths_seen > 0 && paths_seen < 4 && min_slingshots == 0
}

pub(super) const fn midgame_enabled(
    enabled: bool,
    paths_seen: usize,
    min_slingshots: usize,
    mature: bool,
) -> bool {
    enabled && paths_seen >= 4 && min_slingshots == 0 && !mature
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
