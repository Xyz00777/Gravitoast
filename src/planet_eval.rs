//! Deterministic comparison of inferred planets and blind gravity-field accuracy.

use crate::gravity::{GravityField, PlanetRegion, ReadonlyFieldEvaluator};
use crate::json::JsonValue;
use crate::protocol::{Planet, Point};
use crate::strategy::gravity_acc_at;

#[derive(Debug, Clone, PartialEq)]
pub struct PlanetMatch {
    pub inferred_index: usize,
    pub truth_index: usize,
    pub pos_err: f64,
    pub radius_err: f64,
    pub mass_rel_err: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlanetComparisonReport {
    pub true_count: usize,
    pub inferred_count: usize,
    pub matched: usize,
    pub false_positives: usize,
    pub missed: usize,
    pub recall: f64,
    pub precision: f64,
    pub mean_pos_err: f64,
    pub max_pos_err: f64,
    pub mean_radius_err: f64,
    pub max_radius_err: f64,
    pub mean_mass_rel_err: f64,
    pub mean_acc_rel_err: Option<f64>,
    pub matches: Vec<PlanetMatch>,
}

impl PlanetComparisonReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            (
                "true_count".to_string(),
                JsonValue::Int(self.true_count as i64),
            ),
            (
                "inferred_count".to_string(),
                JsonValue::Int(self.inferred_count as i64),
            ),
            ("matched".to_string(), JsonValue::Int(self.matched as i64)),
            (
                "false_positives".to_string(),
                JsonValue::Int(self.false_positives as i64),
            ),
            ("missed".to_string(), JsonValue::Int(self.missed as i64)),
            ("recall".to_string(), JsonValue::Float(self.recall)),
            ("precision".to_string(), JsonValue::Float(self.precision)),
            (
                "mean_pos_err".to_string(),
                JsonValue::Float(self.mean_pos_err),
            ),
            (
                "max_pos_err".to_string(),
                JsonValue::Float(self.max_pos_err),
            ),
            (
                "mean_radius_err".to_string(),
                JsonValue::Float(self.mean_radius_err),
            ),
            (
                "max_radius_err".to_string(),
                JsonValue::Float(self.max_radius_err),
            ),
            (
                "mean_mass_rel_err".to_string(),
                JsonValue::Float(self.mean_mass_rel_err),
            ),
            (
                "mean_acc_rel_err".to_string(),
                self.mean_acc_rel_err
                    .map(JsonValue::Float)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "matches".to_string(),
                JsonValue::Array(
                    self.matches
                        .iter()
                        .map(|matched| {
                            JsonValue::Object(vec![
                                (
                                    "inferred_index".to_string(),
                                    JsonValue::Int(matched.inferred_index as i64),
                                ),
                                (
                                    "truth_index".to_string(),
                                    JsonValue::Int(matched.truth_index as i64),
                                ),
                                ("pos_err".to_string(), JsonValue::Float(matched.pos_err)),
                                (
                                    "radius_err".to_string(),
                                    JsonValue::Float(matched.radius_err),
                                ),
                                (
                                    "mass_rel_err".to_string(),
                                    JsonValue::Float(matched.mass_rel_err),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    pub fn summary_line(&self) -> String {
        let acc_err = self
            .mean_acc_rel_err
            .map(|err| format!(" acc_err={:.1}%", err * 100.0))
            .unwrap_or_default();
        format!(
            "planet comparison: matched={}/{} fp={} pos_err={:.1} rad_err={:.1} mass_err={:.1}%{}",
            self.matched,
            self.true_count,
            self.false_positives,
            self.mean_pos_err,
            self.mean_radius_err,
            self.mean_mass_rel_err * 100.0,
            acc_err
        )
    }
}

/// Match inferred planets to truth using globally sorted closest candidate pairs.
pub fn compare_planets(
    inferred: &[PlanetRegion],
    truth: &[Planet],
    match_radius: f64,
) -> PlanetComparisonReport {
    let tuples: Vec<(f64, f64, f64, f64)> = inferred
        .iter()
        .map(|region| (region.x, region.y, region.radius, region.mass))
        .collect();
    compare_planet_tuples(&tuples, truth, match_radius)
}

/// Compare `(x, y, radius, mass)` tuples to truth with deterministic 1-to-1 matching.
pub fn compare_planet_tuples(
    inferred: &[(f64, f64, f64, f64)],
    truth: &[Planet],
    match_radius: f64,
) -> PlanetComparisonReport {
    let mut candidates = Vec::new();
    if match_radius.is_finite() && match_radius >= 0.0 {
        for (inferred_index, &(x, y, _, _)) in inferred.iter().enumerate() {
            for (truth_index, planet) in truth.iter().enumerate() {
                let dist = (x - planet.x).hypot(y - planet.y);
                if dist.is_finite() && dist <= match_radius {
                    candidates.push((dist, inferred_index, truth_index));
                }
            }
        }
    }
    candidates.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut inferred_used = vec![false; inferred.len()];
    let mut truth_used = vec![false; truth.len()];
    let mut matches = Vec::new();
    for (pos_err, inferred_index, truth_index) in candidates {
        if inferred_used[inferred_index] || truth_used[truth_index] {
            continue;
        }
        inferred_used[inferred_index] = true;
        truth_used[truth_index] = true;
        let (_, _, inferred_radius, inferred_mass) = inferred[inferred_index];
        let planet = truth[truth_index];
        let mass_denominator = if planet.mass == 0.0 {
            1.0
        } else {
            planet.mass.abs()
        };
        matches.push(PlanetMatch {
            inferred_index,
            truth_index,
            pos_err,
            radius_err: (inferred_radius - planet.radius).abs(),
            mass_rel_err: (inferred_mass - planet.mass).abs() / mass_denominator,
        });
    }

    let matched = matches.len();
    let mean = |value: fn(&PlanetMatch) -> f64| {
        if matched == 0 {
            0.0
        } else {
            matches.iter().map(value).sum::<f64>() / matched as f64
        }
    };
    let max = |value: fn(&PlanetMatch) -> f64| matches.iter().map(value).fold(0.0, f64::max);

    PlanetComparisonReport {
        true_count: truth.len(),
        inferred_count: inferred.len(),
        matched,
        false_positives: inferred.len() - matched,
        missed: truth.len() - matched,
        recall: if truth.is_empty() {
            0.0
        } else {
            matched as f64 / truth.len() as f64
        },
        precision: if inferred.is_empty() {
            0.0
        } else {
            matched as f64 / inferred.len() as f64
        },
        mean_pos_err: mean(|matched| matched.pos_err),
        max_pos_err: max(|matched| matched.pos_err),
        mean_radius_err: mean(|matched| matched.radius_err),
        max_radius_err: max(|matched| matched.radius_err),
        mean_mass_rel_err: mean(|matched| matched.mass_rel_err),
        mean_acc_rel_err: None,
        matches,
    }
}

/// Compare a learned acceleration field with the analytic field of true planets.
pub fn compare_field_acceleration(gravity: &GravityField, truth: &[Planet]) -> f64 {
    let mut evaluator = gravity.readonly_evaluator();
    compare_field_acceleration_with_eval(&mut evaluator, truth)
}

/// Compare a learned field while reusing an already-computed inferred planet snapshot.
pub fn compare_field_acceleration_with_regions(
    gravity: &GravityField,
    regions: &[PlanetRegion],
    truth: &[Planet],
) -> f64 {
    let mut evaluator = gravity.readonly_evaluator_with_regions(regions);
    compare_field_acceleration_with_eval(&mut evaluator, truth)
}

fn compare_field_acceleration_with_eval(
    evaluator: &mut ReadonlyFieldEvaluator<'_>,
    truth: &[Planet],
) -> f64 {
    if truth.is_empty() {
        return 0.0;
    }
    let x_step = (1805.0 - 80.0) / 15.0;
    let y_step = (980.0 - 80.0) / 8.0;
    let mut total = 0.0;
    let mut valid = 0usize;
    for yi in 0..9 {
        let y = 80.0 + yi as f64 * y_step;
        for xi in 0..16 {
            let x = 80.0 + xi as f64 * x_step;
            if truth
                .iter()
                .any(|planet| (x - planet.x).hypot(y - planet.y) <= planet.radius + 12.0)
            {
                continue;
            }
            let (ex, ey, _) = evaluator.acceleration_at_xy(x, y);
            let (tx, ty) = gravity_acc_at(Point::new(x, y), truth);
            total += (ex - tx).hypot(ey - ty) / (tx.hypot(ty) + 0.05);
            valid += 1;
        }
    }
    if valid == 0 {
        0.0
    } else {
        total / valid as f64
    }
}

#[cfg(test)]
mod tests {
    use super::{
        compare_field_acceleration, compare_field_acceleration_with_regions, compare_planet_tuples,
    };
    use crate::gravity::{GravityField, ImpactCluster};
    use crate::protocol::{Planet, Point};
    use crate::strategy::gravity_acc_at;

    fn sample_planets() -> [Planet; 2] {
        [
            Planet::new(500.0, 400.0, 30.0, 2700.0),
            Planet::new(1300.0, 750.0, 28.0, 2195.2),
        ]
    }

    fn sample_path() -> Vec<Point> {
        (0..12)
            .map(|index| {
                let index = index as f64;
                Point::new(100.0 + 15.0 * index, 150.0 + 0.04 * index * index)
            })
            .collect()
    }

    fn field_with_observations_and_planets() -> GravityField {
        let mut field = GravityField::new();
        field.observe_path(&sample_path(), &[], Some(0.0), Some(12.0), true);
        for planet in sample_planets() {
            field.impact_clusters.push(ImpactCluster {
                center_x: planet.x,
                center_y: planet.y,
                radius: planet.radius,
                mass: planet.mass,
                contacts: Vec::new(),
                pre_points: Vec::new(),
                normals: Vec::new(),
                hits: 2,
            });
        }
        field
    }

    fn mutable_grid_error(field: &mut GravityField, truth: &[Planet]) -> f64 {
        if truth.is_empty() {
            return 0.0;
        }
        let x_step = (1805.0 - 80.0) / 15.0;
        let y_step = (980.0 - 80.0) / 8.0;
        let mut total = 0.0;
        let mut valid = 0usize;
        for yi in 0..9 {
            let y = 80.0 + yi as f64 * y_step;
            for xi in 0..16 {
                let x = 80.0 + xi as f64 * x_step;
                if truth
                    .iter()
                    .any(|planet| (x - planet.x).hypot(y - planet.y) <= planet.radius + 12.0)
                {
                    continue;
                }
                let (ex, ey, _) = field.acceleration_at_xy(x, y);
                let (tx, ty) = gravity_acc_at(Point::new(x, y), truth);
                total += (ex - tx).hypot(ey - ty) / (tx.hypot(ty) + 0.05);
                valid += 1;
            }
        }
        if valid == 0 {
            0.0
        } else {
            total / valid as f64
        }
    }

    #[test]
    fn exact_planet_match_has_zero_error() {
        let truth = [Planet::new(500.0, 400.0, 28.0, 2195.2)];
        let report = compare_planet_tuples(&[(500.0, 400.0, 28.0, 2195.2)], &truth, 35.0);
        assert_eq!(report.matched, 1);
        assert_eq!(report.false_positives, 0);
        assert_eq!(report.missed, 0);
        assert_eq!(report.precision, 1.0);
        assert_eq!(report.recall, 1.0);
        assert_eq!(report.mean_pos_err, 0.0);
        assert_eq!(report.mean_radius_err, 0.0);
        assert_eq!(report.mean_mass_rel_err, 0.0);
    }

    #[test]
    fn partial_matching_reports_false_positive_and_missed_planet() {
        let truth = [
            Planet::new(500.0, 400.0, 28.0, 2195.2),
            Planet::new(900.0, 600.0, 25.0, 1562.5),
        ];
        let inferred = [(510.0, 400.0, 30.0, 2000.0), (1200.0, 700.0, 25.0, 1562.5)];
        let report = compare_planet_tuples(&inferred, &truth, 35.0);
        assert_eq!(report.matched, 1);
        assert_eq!(report.false_positives, 1);
        assert_eq!(report.missed, 1);
        assert_eq!(report.matches[0].pos_err, 10.0);
        assert_eq!(report.mean_radius_err, 2.0);
        assert!((report.mean_mass_rel_err - (195.2 / 2195.2)).abs() < 1e-12);
    }

    #[test]
    fn field_acceleration_matches_truth_and_empty_field_has_error() {
        let truth = [Planet::new(500.0, 400.0, 28.0, 2195.2)];
        let mut exact = GravityField::new();
        exact.seed_known_planets(&truth);
        let exact_error = compare_field_acceleration(&exact, &truth);

        let empty = GravityField::new();
        let error = compare_field_acceleration(&empty, &truth);
        assert!(exact_error < error);
        assert!(empty.residual_cache.is_empty());
        assert_eq!(compare_field_acceleration(&empty, &[]), 0.0);
        assert!(empty.residual_cache.is_empty());
    }

    #[test]
    fn field_comparison_does_not_insert_residual_cache_entries() {
        let truth = [Planet::new(500.0, 400.0, 28.0, 2195.2)];
        let mut gravity = GravityField::new();
        gravity.observe_path(
            &[
                crate::protocol::Point::new(100.0, 100.0),
                crate::protocol::Point::new(110.0, 100.0),
                crate::protocol::Point::new(120.0, 101.0),
            ],
            &[],
            Some(0.0),
            Some(10.0),
            false,
        );
        let before = gravity.residual_cache_sizes();

        let _ = compare_field_acceleration(&gravity, &truth);

        assert_eq!(gravity.residual_cache_sizes(), before);
        assert_eq!(before, (0, 0));
    }

    #[test]
    fn comparison_reuses_readonly_evaluator_without_mutating_field_caches() {
        let gravity = field_with_observations_and_planets();
        let truth = sample_planets();
        let before = gravity.readonly_cache_state();
        assert_eq!(before, (0, 0, 0, false, false));

        let inferred = gravity.planet_regions_readonly(&[], &[]);
        let readonly_error = compare_field_acceleration(&gravity, &truth);
        let regions_error =
            compare_field_acceleration_with_regions(&gravity, &inferred, &truth);
        let mut mutable = field_with_observations_and_planets();
        let mutable_error = mutable_grid_error(&mut mutable, &truth);

        assert!((readonly_error - regions_error).abs() <= 1e-12);
        assert!((readonly_error - mutable_error).abs() <= 1e-12);
        assert_eq!(gravity.readonly_cache_state(), before);
    }
}
