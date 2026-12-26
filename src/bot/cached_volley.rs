use super::{
    format_speed_value, AimContext, HiddenSearchResult, ShotPlan, WirePlanChoice,
    HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT,
};

/// Prefetch runs one target at a time, often before the previous launch was
/// charged. Don't skip the live sweep just because an expensive plan is ready.
pub(super) fn should_try_quick(
    ready: &[HiddenSearchResult],
    context: &AimContext,
    energy: f64,
) -> bool {
    let conserve = context.prefer_economical_opener(energy);
    !ready.iter().any(|result| {
        result.plans.first().is_some_and(|plan| {
            wire_cost(plan) <= energy
                && (!conserve
                    || (plan.speed <= 12.0
                        && plan.flight_frames > 0.0
                        && plan.flight_frames <= HIDDEN_CHEAP_VERIFIED_MAX_FLIGHT))
        })
    })
}

pub(super) fn retain_target(ready: &mut Vec<HiddenSearchResult>, result: HiddenSearchResult) {
    if let Some(slot) = ready
        .iter_mut()
        .find(|candidate| candidate.target_id == result.target_id)
    {
        *slot = result;
    } else {
        ready.push(result);
    }
}

pub(super) struct VolleyBudget {
    pub slots: usize,
    pub energy: f64,
}

pub(super) fn select(
    ready: &mut Vec<HiddenSearchResult>,
    budget: VolleyBudget,
    score: impl Fn(&HiddenSearchResult, &ShotPlan, f64, bool) -> f64,
    mut validate: impl FnMut(&HiddenSearchResult, &ShotPlan) -> Option<WirePlanChoice>,
) -> Vec<(HiddenSearchResult, WirePlanChoice)> {
    let mut selected: Vec<(HiddenSearchResult, WirePlanChoice)> = Vec::new();
    let mut remaining = budget.energy;
    while selected.len() < budget.slots {
        let is_followup = !selected.is_empty();
        let Some((index, _)) = ready
            .iter()
            .enumerate()
            .filter_map(|(index, result)| {
                let unique_target = selected.iter().all(|(prior, _)| {
                    prior.target_id != result.target_id && prior.target != result.target
                });
                if !unique_target {
                    return None;
                }
                let affordable: Vec<&ShotPlan> = result
                    .plans
                    .iter()
                    .filter(|plan| {
                        (!is_followup || plan.learned_field) && wire_cost(plan) <= remaining
                    })
                    .collect();
                if is_followup {
                    affordable
                        .iter()
                        .map(|plan| (index, score(result, plan, remaining, true)))
                        .filter(|(_, value)| value.is_finite())
                        .max_by(|left, right| left.1.total_cmp(&right.1))
                } else {
                    affordable
                        .first()
                        .map(|plan| (index, score(result, plan, remaining, false)))
                        .filter(|(_, value)| value.is_finite())
                }
            })
            .max_by(|left, right| left.1.total_cmp(&right.1))
        else {
            break;
        };
        let result = ready.remove(index);
        let mut candidate_plans: Vec<&ShotPlan> = result
            .plans
            .iter()
            .filter(|plan| (!is_followup || plan.learned_field) && wire_cost(plan) <= remaining)
            .collect();
        if is_followup {
            candidate_plans.sort_by(|left, right| {
                score(&result, right, remaining, true)
                    .total_cmp(&score(&result, left, remaining, true))
            });
        }
        for plan in candidate_plans {
            let Some(choice) = validate(&result, plan) else {
                continue;
            };
            let cost = wire_cost(&choice.plan);
            if choice.plan.target == result.target
                && (choice.verified_hit || (!is_followup && !choice.plan.learned_field))
                && cost > 0.0
                && cost <= remaining
            {
                remaining -= cost;
                selected.push((result.clone(), choice));
                break;
            }
        }
    }
    selected
}

fn wire_cost(plan: &ShotPlan) -> f64 {
    if !plan.speed.is_finite() || plan.speed <= 0.0 {
        return f64::INFINITY;
    }
    format_speed_value(plan.speed.max(5.0)).1
}

#[cfg(test)]
mod tests {
    use super::{
        retain_target, select, should_try_quick, AimContext, HiddenSearchResult, ShotPlan,
        VolleyBudget,
    };
    use crate::bot::HiddenSearchStamp;
    use crate::gravity::GravityField;
    use crate::hidden_wire::{validate_hidden_wire_plan, WireValidationContext};
    use crate::protocol::Point;

    #[test]
    fn quick_sweep_reconsiders_expensive_or_unaffordable_cached_leads() {
        let origin = Point::new(0.0, 0.0);
        let target = Point::new(300.0, 0.0);
        let mut ctx = AimContext::new(origin, vec![target, Point::new(0.0, 400.0)], 3, 0);
        let mut ready = [HiddenSearchResult {
            stamp: HiddenSearchStamp {
                epoch: 1,
                gravity_version: 0,
                origin,
            },
            target,
            target_id: 2,
            target_generation: 1,
            speed_tier: 20.0,
            plans: vec![ShotPlan::new(0.0, 20.0, true, target)],
            alternate_plans: vec![],
        }];
        ready[0].plans[0].flight_frames = 15.0;
        assert!(should_try_quick(&ready, &ctx, 20.0));
        assert!(!should_try_quick(&ready, &ctx, 60.0));
        ready[0].plans[0].speed = 12.0;
        assert!(!should_try_quick(&ready, &ctx, 20.0));
        ctx.enemies.truncate(1);
        assert!(should_try_quick(&ready, &ctx, 10.0));
    }

    #[test]
    fn ready_shortlist_grows_with_targets_and_replaces_duplicate_ids() {
        let origin = Point::new(0.0, 0.0);
        let result = |target_id, target_generation| HiddenSearchResult {
            stamp: HiddenSearchStamp {
                epoch: 1,
                gravity_version: 0,
                origin,
            },
            target: Point::new(f64::from(target_id) * 10.0, 10.0),
            target_id,
            target_generation,
            speed_tier: 15.0,
            plans: Vec::new(),
            alternate_plans: Vec::new(),
        };
        let mut ready = Vec::new();
        for id in 1..=12 {
            retain_target(&mut ready, result(id, 0));
        }

        retain_target(&mut ready, result(3, 1));

        assert_eq!(ready.len(), 12);
        assert_eq!(
            ready
                .iter()
                .find(|candidate| candidate.target_id == 3)
                .map(|candidate| candidate.target_generation),
            Some(1)
        );
    }

    #[test]
    fn cached_volley_fills_slots_with_distinct_affordable_wire_hits() {
        let origin = Point::new(100.0, 100.0);
        let targets = [
            Point::new(300.0, 100.0),
            Point::new(100.0, 300.0),
            Point::new(20.0, 100.0),
        ];
        let result = |target_id, target, angle, speed| HiddenSearchResult {
            stamp: HiddenSearchStamp {
                epoch: 1,
                gravity_version: 0,
                origin,
            },
            target,
            target_id,
            target_generation: 0,
            speed_tier: speed,
            plans: vec![ShotPlan::new(angle, speed, true, target)],
            alternate_plans: Vec::new(),
        };
        let mut ready = vec![
            result(1, targets[0], 0.0, 15.0),
            result(1, targets[0], 0.0, 10.0),
            result(2, targets[1], 270.0, 30.0),
            result(2, targets[1], 268.0, 10.0),
            result(3, targets[2], 180.0, 10.0),
        ];
        let mut gravity = GravityField::new();
        let mut context = WireValidationContext {
            origin,
            enemies: targets.map(|point| (point.x, point.y)).to_vec(),
            gravity: &mut gravity,
            obstacles: Vec::new(),
            min_slingshots: 0,
            min_speed: 10.0,
            observations: Vec::new(),
        };

        let selected = select(
            &mut ready,
            VolleyBudget {
                slots: 2,
                energy: 30.0,
            },
            |result, plan, _, _| -100.0 * f64::from(result.target_id) + plan.speed,
            |_, plan| Some(validate_hidden_wire_plan(plan, plan, &mut context, &[])),
        );

        let sent: Vec<_> = selected
            .into_iter()
            .map(|(result, choice)| {
                assert!(choice.verified_hit);
                (result.target_id, choice.plan.speed)
            })
            .collect();
        assert_eq!(sent, [(1, 15.0), (3, 10.0)]);
        assert_eq!(ready.len(), 2);
    }

    #[test]
    fn tight_budget_pairs_a_fast_opener_with_a_cheaper_verified_followup() {
        let origin = Point::new(0.0, 0.0);
        let target1 = Point::new(100.0, 0.0);
        let target2 = Point::new(0.0, 100.0);
        let result = |target_id, target, plans: Vec<ShotPlan>| HiddenSearchResult {
            stamp: HiddenSearchStamp {
                epoch: 1,
                gravity_version: 0,
                origin,
            },
            target,
            target_id,
            target_generation: 0,
            speed_tier: 15.0,
            plans,
            alternate_plans: Vec::new(),
        };
        let mut opener = ShotPlan::new(0.0, 15.0, true, target1);
        opener.flight_frames = 20.0;
        let mut opener_cheap = ShotPlan::new(0.0, 8.0, true, target1);
        opener_cheap.flight_frames = 25.0;
        let mut followup_fast = ShotPlan::new(90.0, 15.0, true, target2);
        followup_fast.flight_frames = 20.0;
        let mut followup_cheap = ShotPlan::new(90.0, 8.0, true, target2);
        followup_cheap.flight_frames = 24.0;
        let mut ready = vec![
            result(1, target1, vec![opener, opener_cheap]),
            result(2, target2, vec![followup_fast, followup_cheap]),
        ];

        let selected = select(
            &mut ready,
            VolleyBudget {
                slots: 2,
                energy: 23.0,
            },
            |result, plan, _, followup| {
                if followup {
                    -f64::from(result.target_id) - plan.speed
                } else {
                    -100.0 * f64::from(result.target_id) - plan.speed
                }
            },
            |_, plan| {
                Some(crate::hidden_wire::WirePlanChoice {
                    plan: plan.clone(),
                    reason: crate::hidden_wire::WireChoiceReason::OriginalHitPreserved,
                    evaluations: Vec::new(),
                    verified_hit: true,
                })
            },
        );

        let sent: Vec<_> = selected
            .into_iter()
            .map(|(result, choice)| (result.target_id, choice.plan.speed))
            .collect();
        assert_eq!(sent, [(1, 15.0), (2, 8.0)]);
    }
}
