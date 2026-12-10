use std::sync::Arc;

use super::{eval_hidden_batch_par, AimContext, HiddenGrid, Point, ShotPlan};
use crate::protocol::{angle_delta_deg, wire_angle_4dp, PLAYER_RADIUS};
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
}

impl Search<'_> {
    pub fn run(self) -> Option<ShotPlan> {
        self.run_with_limits(usize::MAX, usize::MAX, 0.30, false, true)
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
        let weight = |index: usize| self.context.enemy_weights.get(index).copied().unwrap_or(0.0);
        let mut target_indices: Vec<usize> = (0..enemy_coords.len()).collect();
        if rank_targets_by_evidence {
            target_indices.sort_by(|&left, &right| weight(right).total_cmp(&weight(left)));
        }
        target_indices.truncate(target_limit);
        let pool = global_pool();
        let context = Arc::new(self.pair_context(enemy_coords, target_indices, minimum_confidence));
        for &speed in self.speeds.iter().take(speed_limit) {
            let results = if allow_parallel_pairs {
                pool.par_map(context.targets.len(), 1, Arc::clone(&context), move |ctx, index| {
                    evaluate_pair(ctx, (speed, ctx.targets[index]))
                })
            } else {
                context
                    .targets
                    .iter()
                    .map(|&target| evaluate_pair(&context, (speed, target)))
                    .collect()
            };
            if let Some((_, plan)) = results
                .into_iter()
                .zip(&context.targets)
                .rev()
                .filter_map(|(result, &target)| {
                    result.map(|(plan, quality)| (weight(target) + quality, plan))
                })
                .max_by(|left, right| left.0.total_cmp(&right.0))
            {
                return Some(plan);
            }
        }
        None
    }

    fn pair_context(
        &self,
        enemies: Vec<(f64, f64)>,
        targets: Vec<usize>,
        minimum_confidence: f64,
    ) -> ParallelPairContext {
        ParallelPairContext {
            origin: self.context.origin,
            enemies,
            planets: self.planets.to_vec(),
            grid: Arc::clone(&self.grid),
            obstacles: self.obstacle_data.to_vec(),
            crashed_angles: self.crashed_angles.to_vec(),
            clean_miss: self.clean_miss,
            clean_flight: self.clean_flight,
            minimum_confidence,
            targets,
        }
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
    targets: Vec<usize>,
}

fn evaluate_pair(
    context: &ParallelPairContext,
    (speed, target_index): (f64, usize),
) -> Option<(ShotPlan, f64)> {
    let (origin_x, origin_y) = (context.origin.x, context.origin.y);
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
        || !avoids_crashed_angle(speed, center, &context.crashed_angles)
    {
        return None;
    }
    let mut plan = ShotPlan::new(center, speed, true, enemy);
    plan.flight_frames = center_result.flight_frames;
    let quality = center_result.confidence - 0.06 * plan.flight_frames - 0.25 * worst_miss;
    Some((plan, quality))
}

pub(super) fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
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
