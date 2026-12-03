use std::sync::Arc;

use super::{eval_hidden_batch_par, AimContext, HiddenGrid, ShotPlan};
use crate::protocol::{wire_angle_4dp, PLAYER_RADIUS};

const MAX_ROOT_STEPS: usize = 10;
const ROOT_MISS_TOLERANCE: f64 = 0.05;

pub(super) struct Search<'a> {
    pub context: &'a AimContext,
    pub planets: &'a [(f64, f64, f64, f64)],
    pub grid: Arc<HiddenGrid>,
    pub obstacle_data: &'a [(f64, f64, f64, f64)],
    pub speeds: &'a [f64],
    pub clean_miss: f64,
    pub clean_flight: f64,
}

impl Search<'_> {
    pub fn run(self) -> Option<ShotPlan> {
        let origin_x = self.context.origin.x;
        let origin_y = self.context.origin.y;
        let enemy_coords: Vec<(f64, f64)> = self
            .context
            .enemies
            .iter()
            .map(|enemy| (enemy.x, enemy.y))
            .collect();
        let offsets = [-8.0, -4.0, 0.0, 4.0, 8.0];

        for &speed in self.speeds {
            for (target_index, enemy) in self.context.enemies.iter().enumerate() {
                let distance = (enemy.x - origin_x).hypot(enemy.y - origin_y);
                if !distance.is_finite() || distance > 550.0 || distance <= PLAYER_RADIUS {
                    continue;
                }
                let bearing = (origin_y - enemy.y)
                    .atan2(enemy.x - origin_x)
                    .to_degrees()
                    .rem_euclid(360.0);
                let sample_angles: Vec<f64> = offsets
                    .iter()
                    .map(|offset| bearing + offset)
                    .collect();
                let max_frames = (2.5 * distance / speed + 60.0).clamp(120.0, 600.0);
                let max_steps = (max_frames / 0.5).ceil() as usize;
                let max_enemy_frames = vec![max_frames + 10.0; enemy_coords.len()];
                let sample_results = eval_hidden_batch_par(
                    origin_x,
                    origin_y,
                    self.planets,
                    Arc::clone(&self.grid),
                    self.obstacle_data,
                    &enemy_coords,
                    &max_enemy_frames,
                    &sample_angles,
                    speed,
                    0.5,
                    max_steps,
                    0,
                    true,
                );
                if sample_results.len() != sample_angles.len() {
                    continue;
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
                        self.planets,
                        Arc::clone(&self.grid),
                        self.obstacle_data,
                        &enemy_coords,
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
                });
                let Some(root) = root else {
                    continue;
                };
                let fine_steps = ((max_frames + 30.0) / 0.04).ceil() as usize;
                let fine_enemy_frames = vec![fine_steps as f64 * 0.04 + 10.0; enemy_coords.len()];
                let center = wire_angle_4dp(root);
                let verify_angles = [center - 0.03, center, center + 0.03]
                    .map(|angle| angle.rem_euclid(360.0));
                let verified = eval_hidden_batch_par(
                    origin_x,
                    origin_y,
                    self.planets,
                    Arc::clone(&self.grid),
                    self.obstacle_data,
                    &enemy_coords,
                    &fine_enemy_frames,
                    &verify_angles,
                    speed,
                    0.04,
                    fine_steps,
                    0,
                    true,
                );
                if verified.len() != verify_angles.len() {
                    continue;
                }
                let Some(center_result) = verified.get(1).copied() else {
                    continue;
                };
                let neighbors_are_robust = verified.iter().all(|result| {
                    result.target_index == target_index as i32
                        && result.miss.is_finite()
                        && result.miss <= PLAYER_RADIUS + 0.25
                });
                if !neighbors_are_robust
                    || !center_result.miss.is_finite()
                    || !center_result.confidence.is_finite()
                    || !center_result.flight_frames.is_finite()
                    || center_result.miss > self.clean_miss
                    || center_result.confidence < 0.30
                    || center_result.flight_frames > self.clean_flight
                {
                    continue;
                }
                let mut plan = ShotPlan::new(center, speed, true, *enemy);
                plan.flight_frames = center_result.flight_frames;
                return Some(plan);
            }
        }
        None
    }
}

pub(super) fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

pub(super) fn signed_miss_root(
    samples: &[(f64, f64, usize)],
    target_index: usize,
    mut evaluate: impl FnMut(f64) -> Option<(f64, usize)>,
) -> Option<f64> {
    if samples.len() < 2
        || samples.iter().any(|(angle, miss, target)| {
            !angle.is_finite() || !miss.is_finite() || *target != target_index
        })
        || samples.windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return None;
    }

    let increasing = samples.windows(2).all(|pair| pair[0].1 <= pair[1].1);
    let decreasing = samples.windows(2).all(|pair| pair[0].1 >= pair[1].1);
    if !increasing && !decreasing {
        return None;
    }

    let (mut low, mut high) = samples
        .windows(2)
        .find(|pair| pair[0].1 == 0.0 || pair[1].1 == 0.0 || pair[0].1.signum() != pair[1].1.signum())
        .map(|pair| (pair[0], pair[1]))?;
    if low.1 == 0.0 {
        return Some(low.0);
    }
    if high.1 == 0.0 {
        return Some(high.0);
    }

    for _ in 0..MAX_ROOT_STEPS {
        let angle = (low.0 + high.0) * 0.5;
        let (miss, target) = evaluate(angle)?;
        if !miss.is_finite() || target != target_index {
            return None;
        }
        if miss.abs() <= ROOT_MISS_TOLERANCE {
            return Some(angle);
        }
        if miss.signum() == low.1.signum() {
            low = (angle, miss, target);
        } else {
            high = (angle, miss, target);
        }
    }
    Some((low.0 + high.0) * 0.5)
}

#[cfg(test)]
mod tests {
    use super::signed_miss_root;

    #[test]
    fn signed_miss_root_finds_bracketed_same_target_route() {
        // Given finite, monotone samples bracketing the target's signed miss
        let samples = [(-2.0, -4.0, 3), (0.0, 0.0, 3), (2.0, 4.0, 3)];

        // When the continuation solver refines the bracket
        let root = signed_miss_root(&samples, 3, |angle| Some((angle * 2.0, 3)));

        // Then it returns an angle on the target's zero-miss crossing
        assert!(root.is_some_and(|angle| angle.abs() < 0.01));
    }

    #[test]
    fn direct_root_toggle_requires_exact_opt_in_value() {
        // Given absent or alternate toggle values
        let values = [None, Some("0"), Some("true"), Some("")];

        // When each value is checked
        let enabled = values.map(super::enabled);

        // Then none enables the experimental solver
        assert_eq!(enabled, [false; 4]);
        assert!(super::enabled(Some("1")));
    }

    #[test]
    fn signed_miss_root_falls_back_for_invalid_target_and_nonmonotone_branch() {
        // Given samples from a nonmonotone or mismatched route
        let nonmonotone = [(-2.0, -1.0, 3), (0.0, 2.0, 3), (2.0, -1.0, 3)];
        let wrong_target = [(-2.0, -1.0, 3), (2.0, 1.0, 4)];

        // When the continuation solver attempts to refine either branch
        let nonmonotone_root = signed_miss_root(&nonmonotone, 3, |angle| Some((angle, 3)));
        let wrong_target_root = signed_miss_root(&wrong_target, 3, |angle| Some((angle, 3)));
        let invalid_result = signed_miss_root(&[(-2.0, -1.0, 3), (2.0, 1.0, 3)], 3, |_| {
            Some((f64::NAN, 3))
        });

        // Then neither branch is eligible for the fast path
        assert!(nonmonotone_root.is_none());
        assert!(wrong_target_root.is_none());
        assert!(invalid_result.is_none());
    }
}
