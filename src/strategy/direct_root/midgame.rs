use std::collections::HashSet;
use std::sync::Arc;

use super::{
    evaluate_pair, global_pool, should_keep_fast_opener, Search, ShotPlan, MIDGAME_MIN_CONFIDENCE,
    MIDGAME_SPEED_LIMIT, MIDGAME_TARGET_LIMIT,
};
use crate::protocol::{canon_f64_bits, Point};
use crate::strategy::incoming_race_penalty;

impl Search<'_> {
    pub(in crate::strategy) fn run_midgame(
        self,
        exhausted: &HashSet<(Point, u64)>,
    ) -> Vec<ShotPlan> {
        let weight = |index| {
            self.context
                .enemy_weights
                .get(index)
                .copied()
                .unwrap_or(0.0_f64)
        };
        let mut targets: Vec<_> = (0..self.context.enemies.len()).collect();
        targets.sort_by(|&left, &right| weight(right).total_cmp(&weight(left)));
        targets.truncate(MIDGAME_TARGET_LIMIT);
        let pairs: Vec<_> = self
            .speeds
            .iter()
            .take(MIDGAME_SPEED_LIMIT)
            .flat_map(|&speed| {
                targets.iter().filter_map(move |&target| {
                    (!exhausted.contains(&(self.context.enemies[target], canon_f64_bits(speed))))
                        .then_some((speed, target))
                })
            })
            .collect();
        let enemies = self
            .context
            .enemies
            .iter()
            .map(|enemy| (enemy.x, enemy.y))
            .collect();
        let count = pairs.len();
        let context = Arc::new((
            self.pair_context(enemies, Vec::new(), MIDGAME_MIN_CONFIDENCE),
            pairs,
        ));
        let results =
            global_pool().par_map(count, 1, Arc::clone(&context), |(physics, pairs), index| {
                evaluate_pair(physics, pairs[index])
            });
        let mut candidates_by_target: Vec<Vec<(f64, ShotPlan)>> =
            vec![Vec::new(); self.context.enemies.len()];
        for ((_, target), result) in context.1.iter().copied().zip(results) {
            let Some((plan, quality)) = result else {
                continue;
            };
            let score = weight(target) + quality;
            candidates_by_target[target].push((score, plan));
        }
        let mut ranked = Vec::new();
        for (target_index, candidates) in candidates_by_target.into_iter().enumerate() {
            let fast_flight = candidates
                .iter()
                .filter(|(_, plan)| plan.speed >= 15.0)
                .map(|(_, plan)| plan.flight_frames)
                .filter(|flight| flight.is_finite())
                .min_by(f64::total_cmp);
            let selected = candidates
                .into_iter()
                .filter(|(_, plan)| {
                    if self.fast_multishot || plan.speed >= 15.0 {
                        return true;
                    }
                    let Some(fast_flight) = fast_flight else {
                        return true;
                    };
                    let race_hint = self
                        .context
                        .enemy_incoming
                        .get(target_index)
                        .copied()
                        .flatten();
                    let loses_race = self.context.competitive_pressure
                        || incoming_race_penalty(race_hint, plan.flight_frames) > 0.0;
                    !should_keep_fast_opener(
                        self.energy,
                        loses_race,
                        plan.flight_frames,
                        fast_flight,
                    )
                })
                .max_by(|left, right| left.0.total_cmp(&right.0));
            if let Some(selected) = selected {
                ranked.push(selected);
            }
        }
        ranked.sort_by(|left, right| right.0.total_cmp(&left.0));
        ranked.into_iter().map(|(_, plan)| plan).collect()
    }
}
