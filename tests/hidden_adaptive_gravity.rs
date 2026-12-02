#[path = "hidden_adaptive_gravity_support/mod.rs"]
mod support;

use std::sync::Arc;
use std::time::Instant;

use newtonwars_bot::gravity::GravityField;
use newtonwars_bot::protocol::Point;
use newtonwars_bot::strategy::{
    cached_hidden_grid_metadata_with_mode, sync_hidden_grid, sync_hidden_grid_with_mode,
    HiddenGridMode,
};
use support::{
    duration_percentiles, evaluate_rollout_gate, record_prediction, sorted_percentiles,
    ModeReport, PredictionInput, RolloutMetrics,
};

#[test]
fn runtime_grid_selection_defaults_to_fixed_without_opt_in() {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "runtime_grid_selection_probe", "--nocapture"])
        .env_remove("NW_HIDDEN_ADAPTIVE_GRID")
        .env("NW_HIDDEN_ADAPTIVE_GRID_PROBE", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "isolated runtime-default probe failed: {}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn runtime_grid_selection_probe() {
    if std::env::var_os("NW_HIDDEN_ADAPTIVE_GRID_PROBE").is_none() {
        return;
    }
    let _guard = support::HIDDEN_GRID_TEST_LOCK.lock().unwrap();
    let mut field = GravityField::new();
    let (_, grid) = sync_hidden_grid(&mut field);
    assert!(!grid.adaptive_enabled());
}

#[test]
fn hidden_grid_cache_tracks_generation_and_explicit_mode() {
    let _guard = support::HIDDEN_GRID_TEST_LOCK.lock().unwrap();
    let mut field = GravityField::new();
    assert!(cached_hidden_grid_metadata_with_mode(&field, HiddenGridMode::Fixed).is_none());
    let (_, fixed) = sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Fixed);
    let metadata = cached_hidden_grid_metadata_with_mode(&field, HiddenGridMode::Fixed);
    assert_eq!(
        metadata
            .as_ref()
            .map(|grid| (grid.x, grid.y, grid.step, grid.columns, grid.rows)),
        Some((-490.0, -490.0, 20.0, 145, 104))
    );
    let (_, fixed_cached) = sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Fixed);
    assert!(Arc::ptr_eq(&fixed, &fixed_cached));

    let (_, adaptive) = sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Adaptive);
    assert!(!Arc::ptr_eq(&fixed, &adaptive));
    assert!(adaptive.adaptive_enabled());
    let metadata = cached_hidden_grid_metadata_with_mode(&field, HiddenGridMode::Adaptive)
        .expect("adaptive cache metadata should match the requested mode");
    assert_eq!(metadata.tiles.len(), adaptive.adaptive_tile_bounds().len());

    field.observe_path(
        &[
            Point::new(200.0, 400.0),
            Point::new(220.0, 400.0),
            Point::new(240.0, 400.0),
        ],
        &[],
        Some(0.0),
        Some(20.0),
        false,
    );
    let (_, updated) = sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Fixed);
    assert!(!Arc::ptr_eq(&fixed, &updated));

    field.planet_version += 1;
    let (_, round_updated) = sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Fixed);
    assert!(!Arc::ptr_eq(&updated, &round_updated));

    let mut other_generation = GravityField::new();
    let (_, other) = sync_hidden_grid_with_mode(&mut other_generation, HiddenGridMode::Fixed);
    assert!(!Arc::ptr_eq(&round_updated, &other));
}

#[test]
fn held_out_whole_shots_report_frame_error_agreement_censoring_and_timing() {
    let _guard = support::HIDDEN_GRID_TEST_LOCK.lock().unwrap();
    let mut fixed_report = ModeReport::default();
    let mut adaptive_report = ModeReport::default();
    let mut fixed_cold = Vec::new();
    let mut adaptive_cold = Vec::new();
    let mut hit_pair_agreements = 0usize;
    let mut planet_pair_agreements = 0usize;
    let mut shots = 0usize;
    let mut active_tiles = 0usize;

    for layout in support::oracle::launch_sets() {
        let mut field = GravityField::new();
        for launch in &layout.training {
            let trace = support::oracle::simulate(&layout, launch);
            let mut observed_path = trace.points;
            if observed_path.last() != Some(&trace.terminal.point) {
                observed_path.push(trace.terminal.point);
            }
            field.observe_path(
                &observed_path,
                &[],
                Some(launch.angle_degrees),
                Some(launch.speed),
                true,
            );
        }

        let started = Instant::now();
        let (planets, fixed_grid) =
            sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Fixed);
        fixed_cold.push(started.elapsed());
        let started = Instant::now();
        let (_, adaptive_grid) =
            sync_hidden_grid_with_mode(&mut field, HiddenGridMode::Adaptive);
        adaptive_cold.push(started.elapsed());
        active_tiles += adaptive_grid.adaptive_tile_bounds().len();

        for launch in &layout.holdout {
            shots += 1;
            let reference = support::oracle::simulate(&layout, launch);
            let expected_hit = reference.terminal.cause == support::oracle::Terminal::Player(1);
            let expected_planet = matches!(
                reference.terminal.cause,
                support::oracle::Terminal::Planet(_)
            );
            let fixed = support::predict(&PredictionInput {
                grid: &fixed_grid,
                planets: &planets,
                source: layout.source,
                target: layout.target,
                launch,
            });
            let adaptive = support::predict(&PredictionInput {
                grid: &adaptive_grid,
                planets: &planets,
                source: layout.source,
                target: layout.target,
                launch,
            });
            let fixed_outcomes = record_prediction(
                &mut fixed_report,
                &fixed,
                &reference,
                expected_hit,
                expected_planet,
            );
            let adaptive_outcomes = record_prediction(
                &mut adaptive_report,
                &adaptive,
                &reference,
                expected_hit,
                expected_planet,
            );
            hit_pair_agreements += usize::from(fixed_outcomes.0 == adaptive_outcomes.0);
            planet_pair_agreements += usize::from(fixed_outcomes.1 == adaptive_outcomes.1);
        }
    }

    let (fixed_median, fixed_p90) = sorted_percentiles(&mut fixed_report.frame_errors);
    let (adaptive_median, adaptive_p90) = sorted_percentiles(&mut adaptive_report.frame_errors);
    let (fixed_cold_median, fixed_cold_p90) = duration_percentiles(&fixed_cold);
    let (adaptive_cold_median, adaptive_cold_p90) = duration_percentiles(&adaptive_cold);
    let (fixed_warm_median, fixed_warm_p90) = duration_percentiles(&fixed_report.warm_runtime);
    let (adaptive_warm_median, adaptive_warm_p90) =
        duration_percentiles(&adaptive_report.warm_runtime);

    println!(
        "held-out matched-frame A/B: shots={shots} active_tiles={active_tiles} fixed_frame_n={} adaptive_frame_n={} fixed_position_error_median={fixed_median:.6} p90={fixed_p90:.6} adaptive_position_error_median={adaptive_median:.6} p90={adaptive_p90:.6}",
        fixed_report.frame_errors.len(),
        adaptive_report.frame_errors.len(),
    );
    println!(
        "censoring_frames: fixed_prediction_early={} adaptive_prediction_early={} fixed_oracle_early={} adaptive_oracle_early={}",
        fixed_report.censored_prediction_frames,
        adaptive_report.censored_prediction_frames,
        fixed_report.censored_oracle_frames,
        adaptive_report.censored_oracle_frames,
    );
    println!(
        "paired outcomes: hit_correct_fixed={}/{} hit_correct_adaptive={}/{} hit_pair_agreement={}/{} planet_correct_fixed={}/{} planet_correct_adaptive={}/{} planet_pair_agreement={}/{}",
        fixed_report.hit_correct,
        shots,
        adaptive_report.hit_correct,
        shots,
        hit_pair_agreements,
        shots,
        fixed_report.planet_correct,
        shots,
        adaptive_report.planet_correct,
        shots,
        planet_pair_agreements,
        shots,
    );
    println!(
        "timing_us: cold_build_n={} fixed_median={fixed_cold_median:.1} p90={fixed_cold_p90:.1} adaptive_median={adaptive_cold_median:.1} p90={adaptive_cold_p90:.1}; warm_eval_n={} fixed_median={fixed_warm_median:.1} p90={fixed_warm_p90:.1} adaptive_median={adaptive_warm_median:.1} p90={adaptive_warm_p90:.1}",
        fixed_cold.len(),
        fixed_report.warm_runtime.len(),
    );

    let gate = evaluate_rollout_gate(RolloutMetrics {
        fixed_median_error: fixed_median,
        adaptive_median_error: adaptive_median,
        fixed_p90_error: fixed_p90,
        adaptive_p90_error: adaptive_p90,
        fixed_hit_correct: fixed_report.hit_correct,
        adaptive_hit_correct: adaptive_report.hit_correct,
        fixed_planet_correct: fixed_report.planet_correct,
        adaptive_planet_correct: adaptive_report.planet_correct,
        fixed_warm_median_us: fixed_warm_median,
        adaptive_warm_median_us: adaptive_warm_median,
        fixed_cold_median_us: fixed_cold_median,
        adaptive_cold_median_us: adaptive_cold_median,
    });
    println!(
        "rollout_gate: median_improvement={:.4}% pass={} p90_nonregression={} hit_nonregression={} planet_nonregression={} warm_ratio={:.4} pass={} cold_ratio={:.4} pass={} adaptive_approved={} runtime_default=fixed",
        gate.median_improvement * 100.0,
        gate.median_improvement_pass,
        gate.p90_nonregression_pass,
        gate.hit_nonregression_pass,
        gate.planet_nonregression_pass,
        gate.warm_runtime_ratio,
        gate.warm_runtime_pass,
        gate.cold_runtime_ratio,
        gate.cold_runtime_pass,
        gate.adaptive_approved,
    );
    assert!(!gate.median_improvement_pass);
    assert!(gate.hit_nonregression_pass); // The wider residual field preserves held-out hit agreement.
    assert!(!gate.adaptive_approved && gate.fixed_default);
    assert!(fixed_median.is_finite() && adaptive_median.is_finite());
}
