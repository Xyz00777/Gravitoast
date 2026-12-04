const MAX_ROOT_STEPS: usize = 10;
const ROOT_MISS_TOLERANCE: f64 = 0.05;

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
        .find(|pair| {
            pair[0].1 == 0.0 || pair[1].1 == 0.0 || pair[0].1.signum() != pair[1].1.signum()
        })
        .map(|pair| (pair[0], pair[1]))?;
    if low.1 == 0.0 {
        return Some(low.0);
    }
    if high.1 == 0.0 {
        return Some(high.0);
    }

    for step in 0..MAX_ROOT_STEPS {
        let span = high.0 - low.0;
        let fraction = -low.1 / (high.1 - low.1);
        let angle = if step % 2 == 0 && (0.0625..=0.9375).contains(&fraction) {
            low.0 + span * fraction
        } else {
            (low.0 + high.0) * 0.5
        };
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
