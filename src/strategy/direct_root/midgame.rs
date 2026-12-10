use std::collections::HashSet;
use std::sync::Arc;

use super::{
    evaluate_pair, global_pool, Search, ShotPlan, MIDGAME_MIN_CONFIDENCE, MIDGAME_SPEED_LIMIT,
    MIDGAME_TARGET_LIMIT,
};
use crate::protocol::{canon_f64_bits, Point};

impl Search<'_> {
    pub(in crate::strategy) fn run_midgame(self, exhausted: &HashSet<(Point, u64)>) -> Vec<ShotPlan> {
        let weight = |index| {
            self.context.enemy_weights.get(index).copied().unwrap_or(0.0_f64)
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
        let enemies = self.context.enemies.iter().map(|enemy| (enemy.x, enemy.y)).collect();
        let count = pairs.len();
        let context = Arc::new((self.pair_context(enemies, Vec::new(), MIDGAME_MIN_CONFIDENCE), pairs));
        let results = global_pool().par_map(
            count, 1, Arc::clone(&context),
            |(physics, pairs), index| evaluate_pair(physics, pairs[index]),
        );
        let mut best = vec![None; self.context.enemies.len()];
        for ((_, target), result) in context.1.iter().copied().zip(results) {
            let Some((plan, quality)) = result else {
                continue;
            };
            let score = weight(target) + quality - 0.02 * plan.speed;
            let slot = &mut best[target];
            if slot.as_ref().is_none_or(|(previous, _)| score > *previous) {
                *slot = Some((score, plan));
            }
        }
        let mut ranked: Vec<_> = best.into_iter().flatten().collect();
        ranked.sort_by(|left, right| right.0.total_cmp(&left.0));
        ranked.into_iter().map(|(_, plan)| plan).collect()
    }
}
