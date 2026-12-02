#[path = "../hidden_gravity_oracle.rs"]
pub mod oracle;

use std::time::{Duration, Instant};

use newtonwars_bot::protocol::Point;
use newtonwars_bot::strategy::{
    eval_hidden_single, eval_hidden_single_trace, HiddenGrid, SimEvalResult,
};

pub static HIDDEN_GRID_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub struct PredictionInput<'a> {
    pub grid: &'a HiddenGrid,
    pub planets: &'a [(f64, f64, f64, f64)],
    pub source: Point,
    pub target: Point,
    pub launch: &'a oracle::Launch,
}

pub struct Prediction {
    result: SimEvalResult,
    positions: Vec<Point>,
    runtime: Duration,
    planet_collision: bool,
}

#[derive(Default)]
pub struct ModeReport {
    pub frame_errors: Vec<f64>,
    pub warm_runtime: Vec<Duration>,
    pub censored_prediction_frames: usize,
    pub censored_oracle_frames: usize,
    pub hit_correct: usize,
    pub planet_correct: usize,
}

pub struct RolloutMetrics {
    pub fixed_median_error: f64,
    pub adaptive_median_error: f64,
    pub fixed_p90_error: f64,
    pub adaptive_p90_error: f64,
    pub fixed_hit_correct: usize,
    pub adaptive_hit_correct: usize,
    pub fixed_planet_correct: usize,
    pub adaptive_planet_correct: usize,
    pub fixed_warm_median_us: f64,
    pub adaptive_warm_median_us: f64,
    pub fixed_cold_median_us: f64,
    pub adaptive_cold_median_us: f64,
}

pub struct RolloutGate {
    pub median_improvement: f64,
    pub warm_runtime_ratio: f64,
    pub cold_runtime_ratio: f64,
    pub median_improvement_pass: bool,
    pub p90_nonregression_pass: bool,
    pub hit_nonregression_pass: bool,
    pub planet_nonregression_pass: bool,
    pub warm_runtime_pass: bool,
    pub cold_runtime_pass: bool,
    pub adaptive_approved: bool,
    pub fixed_default: bool,
}

pub fn evaluate_rollout_gate(metrics: RolloutMetrics) -> RolloutGate {
    let median_improvement =
        (metrics.fixed_median_error - metrics.adaptive_median_error) / metrics.fixed_median_error;
    let warm_runtime_ratio = metrics.adaptive_warm_median_us / metrics.fixed_warm_median_us;
    let cold_runtime_ratio = metrics.adaptive_cold_median_us / metrics.fixed_cold_median_us;
    let median_improvement_pass = median_improvement >= 0.10;
    let p90_nonregression_pass = metrics.adaptive_p90_error <= metrics.fixed_p90_error;
    let hit_nonregression_pass = metrics.adaptive_hit_correct >= metrics.fixed_hit_correct;
    let planet_nonregression_pass =
        metrics.adaptive_planet_correct >= metrics.fixed_planet_correct;
    let warm_runtime_pass = warm_runtime_ratio <= 1.10;
    let cold_runtime_pass = cold_runtime_ratio <= 1.25;
    let adaptive_approved = median_improvement_pass
        && p90_nonregression_pass
        && hit_nonregression_pass
        && planet_nonregression_pass
        && warm_runtime_pass
        && cold_runtime_pass;
    RolloutGate {
        median_improvement,
        warm_runtime_ratio,
        cold_runtime_ratio,
        median_improvement_pass,
        p90_nonregression_pass,
        hit_nonregression_pass,
        planet_nonregression_pass,
        warm_runtime_pass,
        cold_runtime_pass,
        adaptive_approved,
        fixed_default: !adaptive_approved,
    }
}

pub fn predict(input: &PredictionInput<'_>) -> Prediction {
    let started = Instant::now();
    let result = eval_hidden_single(
        input.source.x,
        input.source.y,
        input.planets,
        input.grid,
        &[],
        &[(input.target.x, input.target.y)],
        &[oracle::MAX_FRAMES as f64],
        input.launch.angle_degrees,
        input.launch.speed,
        oracle::DT,
        oracle::MAX_FRAMES * oracle::SUBSTEPS_PER_FRAME,
        0,
        true,
    );
    let runtime = started.elapsed();
    let (trace_result, positions, planet_collision) = eval_hidden_single_trace(
        input.source.x,
        input.source.y,
        input.planets,
        input.grid,
        &[],
        &[(input.target.x, input.target.y)],
        &[oracle::MAX_FRAMES as f64],
        input.launch.angle_degrees,
        input.launch.speed,
        oracle::DT,
        oracle::MAX_FRAMES * oracle::SUBSTEPS_PER_FRAME,
        0,
        true,
    );
    assert_eq!(result.miss, trace_result.miss);
    Prediction {
        result,
        positions,
        runtime,
        planet_collision,
    }
}

pub fn record_prediction(
    report: &mut ModeReport,
    prediction: &Prediction,
    reference: &oracle::Trace,
    expected_hit: bool,
    expected_planet: bool,
) -> (bool, bool) {
    let matched_frames = prediction.positions.len().min(reference.points.len());
    report.frame_errors.extend(
        prediction.positions[..matched_frames]
            .iter()
            .zip(&reference.points[..matched_frames])
            .map(|(predicted, actual)| predicted.dist(*actual)),
    );
    report.censored_prediction_frames += reference
        .points
        .len()
        .saturating_sub(prediction.positions.len());
    report.censored_oracle_frames += prediction
        .positions
        .len()
        .saturating_sub(reference.points.len());
    report.warm_runtime.push(prediction.runtime);

    let predicted_hit = prediction.result.miss < 1e29
        && prediction.result.miss <= 4.0
        && prediction.result.target_index == 0;
    let predicted_planet = prediction.planet_collision;
    report.hit_correct += usize::from(predicted_hit == expected_hit);
    report.planet_correct += usize::from(predicted_planet == expected_planet);
    (predicted_hit, predicted_planet)
}

pub fn sorted_percentiles(values: &mut [f64]) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    let median = values[values.len() / 2];
    let p90 = values[(values.len() * 9 / 10).min(values.len() - 1)];
    (median, p90)
}

pub fn duration_percentiles(values: &[Duration]) -> (f64, f64) {
    let mut micros: Vec<f64> = values
        .iter()
        .map(|duration| duration.as_secs_f64() * 1_000_000.0)
        .collect();
    sorted_percentiles(&mut micros)
}
