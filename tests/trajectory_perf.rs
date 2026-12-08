use std::hint::black_box;
use std::time::Instant;

use newtonwars_bot::gravity::GravityField;
use newtonwars_bot::protocol::Planet;
use newtonwars_bot::strategy::{
    eval_hidden_batch_par, eval_hidden_single_trace, sync_hidden_grid_with_mode, HiddenGridMode,
};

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
