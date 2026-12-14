use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use newtonwars_bot::gravity::{GravityField, GravitySnapshotError, WorkerGravityCache};
use newtonwars_bot::protocol::{Planet, Point};
use newtonwars_bot::strategy::{
    eval_hidden_batch_par, eval_hidden_single_trace, sync_hidden_grid_snapshot,
    sync_hidden_grid_with_mode, HiddenGridMode,
};

fn batch_checksum(results: &[newtonwars_bot::strategy::SimEvalResult]) -> u64 {
    let mut checksum = 0u64;
    for result in results {
        for bits in [
            result.miss.to_bits(),
            result.signed_miss.to_bits(),
            result.confidence.to_bits(),
            result.flight_frames.to_bits(),
            result.min_planet_clearance.to_bits(),
            u64::from(result.target_index.unsigned_abs()),
        ] {
            checksum = u64::rotate_left(checksum, 11) ^ bits;
        }
    }
    checksum
}

#[test]
fn fine_trajectory_reports_clearance_at_the_collision_step() {
    let mut gravity = GravityField::new();
    let (_, grid) = sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
    let (result, _, collided) = eval_hidden_single_trace(
        100.0, 100.0, &[(110.0, 100.0, 25.0, 0.0)], &grid, &[],
        &[(300.0, 100.0)], &[10.0], 0.0, 25.0, 0.04, 100, 0, false,
    );
    assert!(collided);
    assert_eq!(result.min_planet_clearance, 0.0);
}

#[test]
fn immutable_gravity_snapshot_trajectory_matches_mutable_field_and_rejects_stale_reuse() {
    let mut gravity = GravityField::new();
    let planets: Vec<_> = (0..6)
        .map(|index| {
            Planet::new(
                240.0 + f64::from(index) * 185.0,
                260.0 + f64::from(index % 3) * 190.0,
                22.0 + f64::from(index % 3),
                1200.0 + f64::from(index) * 90.0,
            )
        })
        .collect();
    gravity.observe_path(
        &[
            Point::new(105.0, 115.0),
            Point::new(125.0, 118.0),
            Point::new(145.0, 122.0),
            Point::new(165.0, 127.0),
        ],
        &[],
        Some(-8.0),
        Some(20.0),
        false,
    );
    gravity.seed_known_planets(&planets);

    let snapshot = gravity.snapshot();
    let mut worker_cache = WorkerGravityCache::with_caching(true);
    let angles: Vec<f64> = (0..72).map(|i| f64::from(i) * 5.0).collect();

    let (snap_planets, snap_grid) = sync_hidden_grid_snapshot(&snapshot, &mut worker_cache);
    let (snap_planets_2, snap_grid_2) = sync_hidden_grid_snapshot(&snapshot, &mut worker_cache);
    assert!(Arc::ptr_eq(&snap_grid, &snap_grid_2));
    assert_eq!(snap_planets, snap_planets_2);
    assert!(worker_cache.telemetry().snapshot_hits > 0);
    assert!(worker_cache.telemetry().cache_hits > 0);

    let (field_planets, field_grid) =
        sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
    assert_eq!(snap_planets, field_planets);
    assert!(Arc::ptr_eq(&snap_grid, &field_grid));

    let snap_results = eval_hidden_batch_par(
        105.0,
        115.0,
        &snap_planets,
        snap_grid,
        &[],
        &[(1100.0, 230.0), (850.0, 850.0)],
        &[310.0; 2],
        &angles,
        16.0,
        0.5,
        400,
        0,
        true,
    );
    let field_results = eval_hidden_batch_par(
        105.0,
        115.0,
        &field_planets,
        field_grid,
        &[],
        &[(1100.0, 230.0), (850.0, 850.0)],
        &[310.0; 2],
        &angles,
        16.0,
        0.5,
        400,
        0,
        true,
    );
    assert_eq!(
        batch_checksum(&snap_results),
        batch_checksum(&field_results)
    );

    // Failure check: bumping planet_version invalidates the snapshot and blocks stale reuse.
    gravity.planet_version += 1;
    assert!(!snapshot.is_current_for(&gravity));
    assert!(matches!(
        worker_cache.try_validate_for_field(&snapshot, &gravity),
        Err(GravitySnapshotError::StaleSnapshot { .. })
    ));
}

#[test]
#[ignore = "fixed-input trajectory throughput benchmark"]
fn benchmark_hidden_trajectory_sweep() {
    let angles: Vec<_> = (0..360).map(f64::from).collect();
    for planet_count in [12, 24] {
        let mut gravity = GravityField::new();
        let planets: Vec<_> = (0..planet_count)
            .map(|index| {
                Planet::new(
                    200.0 + f64::from(index % 8) * 215.0,
                    220.0 + f64::from(index / 8) * 265.0,
                    18.0 + f64::from(index % 4),
                    900.0 + f64::from(index) * 75.0,
                )
            })
            .collect();
        gravity.seed_known_planets(&planets);
        let (planets, grid) = sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
        assert_eq!(planets.len(), usize::try_from(planet_count).expect("planet count"));
        for (dt, steps) in [(0.5, 600), (0.04, 7500)] {
            let run = || {
                eval_hidden_batch_par(
                    105.0, 115.0, &planets, grid.clone(), &[],
                    &[(1100.0, 230.0), (850.0, 850.0)], &[310.0; 2],
                    &angles, 16.0, dt, steps, 0, true,
                )
            };
            let mut checksum = 0;
            for result in run() {
                for bits in [result.miss.to_bits(), result.signed_miss.to_bits(),
                    result.confidence.to_bits(), result.flight_frames.to_bits(),
                    result.min_planet_clearance.to_bits(), u64::from(result.target_index.unsigned_abs())] {
                    checksum = u64::rotate_left(checksum, 11) ^ bits;
                }
            }
            let mut timings = [std::time::Duration::ZERO; 11];
            for timing in &mut timings {
                let start = Instant::now();
                black_box(run());
                *timing = start.elapsed();
            }
            timings.sort_unstable();
            eprintln!("hidden sweep: planets={planet_count}, dt={dt}, median={:?}, checksum={checksum:016x}", timings[timings.len() / 2]);
        }
    }
}
