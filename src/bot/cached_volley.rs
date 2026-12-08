use super::{format_speed_value, HiddenSearchResult, ShotPlan, WirePlanChoice};

pub(super) fn retain_target(ready: &mut Vec<HiddenSearchResult>, result: HiddenSearchResult) {
    if let Some(slot) = ready.iter_mut().find(|candidate| candidate.target_id == result.target_id) {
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
    score: impl Fn(&HiddenSearchResult, &ShotPlan) -> f64,
    mut validate: impl FnMut(&HiddenSearchResult, &ShotPlan) -> Option<WirePlanChoice>,
) -> Vec<(HiddenSearchResult, WirePlanChoice)> {
    let mut selected: Vec<(HiddenSearchResult, WirePlanChoice)> = Vec::new();
    let mut remaining = budget.energy;
    while selected.len() < budget.slots {
        let Some((index, _)) = ready
            .iter()
            .enumerate()
            .filter_map(|(index, result)| {
                let plan = result.plans.first()?;
                let unique_target = selected.iter().all(|(prior, _)| {
                    prior.target_id != result.target_id && prior.target != result.target
                });
                (unique_target && (selected.is_empty() || plan.learned_field)
                    && wire_cost(plan) <= remaining)
                    .then(|| (index, score(result, plan)))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            break;
        };
        let result = ready.remove(index);
        let Some(choice) = result.plans.first().and_then(|plan| validate(&result, plan)) else {
            continue;
        };
        let cost = wire_cost(&choice.plan);
        if choice.plan.target == result.target
            && (choice.verified_hit || (selected.is_empty() && !choice.plan.learned_field))
            && cost > 0.0
            && cost <= remaining
        {
            remaining -= cost;
            selected.push((result, choice));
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
    use super::{retain_target, select, HiddenSearchResult, ShotPlan, VolleyBudget};
    use crate::bot::HiddenSearchStamp;
    use crate::gravity::GravityField;
    use crate::hidden_wire::{validate_hidden_wire_plan, WireValidationContext};
    use crate::protocol::Point;

    #[test]
    fn ready_shortlist_grows_with_targets_and_replaces_duplicate_ids() {
        let origin = Point::new(0.0, 0.0);
        let result = |target_id, target_generation| HiddenSearchResult {
            stamp: HiddenSearchStamp { epoch: 1, gravity_version: 0, origin },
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
        assert_eq!(ready.iter().find(|candidate| candidate.target_id == 3).map(|candidate| candidate.target_generation), Some(1));
    }

    #[test]
    fn cached_volley_fills_slots_with_distinct_affordable_wire_hits() {
        let origin = Point::new(100.0, 100.0);
        let targets = [Point::new(300.0, 100.0), Point::new(100.0, 300.0), Point::new(20.0, 100.0)];
        let result = |target_id, target, angle, speed| HiddenSearchResult {
            stamp: HiddenSearchStamp { epoch: 1, gravity_version: 0, origin },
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
            VolleyBudget { slots: 2, energy: 30.0 },
            |result, plan| -100.0 * f64::from(result.target_id) + plan.speed,
            |_, plan| Some(validate_hidden_wire_plan(plan, plan, &mut context, &[])),
        );

        let sent: Vec<_> = selected.into_iter().map(|(result, choice)| {
            assert!(choice.verified_hit);
            (result.target_id, choice.plan.speed)
        }).collect();
        assert_eq!(sent, [(1, 15.0), (3, 10.0)]);
        assert_eq!(ready.len(), 2);
    }
}
