use super::{
    avoids_crashed_angle, early_enabled, midgame_enabled, signed_miss_root, Search,
    MIDGAME_MIN_CONFIDENCE, MIDGAME_SPEED_LIMIT, MIDGAME_TARGET_LIMIT,
};
use crate::gravity::GravityField;
use crate::protocol::{Planet, Point};
use crate::strategy::{
    choose_hidden_quick_opener, hidden_flight_penalty, hidden_speed_allowed,
    hidden_speed_selection_cost, should_keep_fast_opener, speed_cost_weight,
    sync_hidden_grid_with_mode, AimContext, HiddenGridMode, ShotPlan,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct SearchFixture {
    context: AimContext,
    planets: Vec<(f64, f64, f64, f64)>,
    grid: Arc<super::super::HiddenGrid>,
    speeds: Vec<f64>,
}

impl SearchFixture {
    fn new() -> Self {
        let mut gravity = GravityField::new();
        let confidence_planets: Vec<Planet> = (0..13)
            .map(|index| Planet::new(1_000.0 + index as f64 * 30.0, 800.0, 5.0, 0.0))
            .collect();
        gravity.seed_known_planets(&confidence_planets);
        let (planets, grid) = sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
        Self {
            context: AimContext::new(
                Point::new(100.0, 100.0),
                vec![Point::new(400.0, 100.0), Point::new(450.0, 300.0)],
                0,
                0,
            ),
            planets,
            grid,
            speeds: vec![20.0, 15.0],
        }
    }

    fn search(&self, allow_parallel: bool, clean_miss: f64) -> Option<ShotPlan> {
        Search {
            context: &self.context,
            planets: &self.planets,
            grid: Arc::clone(&self.grid),
            obstacle_data: &[],
            crashed_angles: &[],
            speeds: &self.speeds,
            clean_miss,
            clean_flight: 1_000.0,
            energy: 100.0,
            fast_multishot: false,
        }
        .run_with_limits(usize::MAX, usize::MAX, 0.30, false, allow_parallel)
    }
}

#[test]
fn signed_miss_root_finds_bracketed_same_target_route() {
    // Given finite, monotone samples bracketing the target's signed miss
    let samples = [(-2.0, -4.0, 3), (0.0, 0.0, 3), (2.0, 4.0, 3)];

    // When the continuation solver refines the bracket
    let root = signed_miss_root(&samples, 3, |angle| Some((angle * 2.0, 3)));

    // Then it returns an angle on the target's zero-miss crossing
    assert!(root.is_some_and(|angle| angle.abs() < 0.01));
}

#[test]
fn fixed_input_serial_and_parallel_search_return_identical_first_shot() {
    // Given identical fixed physics inputs with multiple viable candidates
    let fixture = SearchFixture::new();

    // When the same search is scheduled serially and in bounded parallel batches
    let serial = fixture.search(false, 20.0).expect("serial candidate");
    let parallel = fixture.search(true, 20.0).expect("parallel candidate");

    // Then both return the exact first-priority ShotPlan
    assert_eq!(serial, parallel);
    assert_eq!(serial.target, fixture.context.enemies[0]);
    assert_eq!(serial.speed, fixture.speeds[0]);
}

#[test]
fn same_speed_prefers_the_quicker_clean_hit_over_input_order() {
    let mut fixture = SearchFixture::new();
    fixture.context.enemies.reverse();

    let serial = fixture.search(false, 20.0).expect("serial candidate");
    let parallel = fixture.search(true, 20.0).expect("parallel candidate");

    assert_eq!(serial.target, Point::new(400.0, 100.0));
    assert_eq!(serial.speed, fixture.speeds[0]);
    assert_eq!(serial, parallel);
}

#[test]
fn direct_root_saves_energy_on_a_close_uncontested_opener() {
    let mut fixture = SearchFixture::new();
    fixture.context.enemies = vec![Point::new(250.0, 100.0), Point::new(500.0, 100.0)];
    fixture.context.enemy_weights = vec![20.0, -100.0];
    let search = Search {
        context: &fixture.context,
        planets: &fixture.planets,
        grid: Arc::clone(&fixture.grid),
        obstacle_data: &[],
        crashed_angles: &[],
        speeds: &[20.0, 12.0],
        clean_miss: 1.2,
        clean_flight: 1_000.0,
        energy: 23.0,
        fast_multishot: false,
    };

    let plan = search.run().expect("direct-root close opener");

    assert_eq!(plan.target, fixture.context.enemies[0]);
    assert_eq!(plan.speed, 12.0);
    assert!(plan.flight_frames <= 28.0);
}

#[test]
fn direct_root_keeps_speed_twenty_for_a_racing_or_surplus_energy_opener() {
    for (energy, competitive_pressure) in [(23.0, true), (60.0, false)] {
        let mut fixture = SearchFixture::new();
        fixture.context.enemies = vec![Point::new(250.0, 100.0)];
        fixture.context.competitive_pressure = competitive_pressure;
        let plan = Search {
            context: &fixture.context,
            planets: &fixture.planets,
            grid: Arc::clone(&fixture.grid),
            obstacle_data: &[],
            crashed_angles: &[],
            speeds: &[20.0, 12.0],
            clean_miss: 1.2,
            clean_flight: 1_000.0,
            energy,
            fast_multishot: false,
        }
        .run()
        .expect("verified opener");

        assert_eq!(plan.speed, 20.0);
    }
}

#[test]
fn direct_root_prefers_uncontested_target_over_high_certainty_incoming_race() {
    let mut fixture = SearchFixture::new();
    let contested_target = fixture.context.enemies[0];
    fixture.context.enemy_incoming = vec![Some((0.0, 0.9)), None];

    let plan = fixture
        .search(true, 20.0)
        .expect("available direct-root target");

    assert_ne!(plan.target, contested_target);
    assert_eq!(plan.target, fixture.context.enemies[1]);
}

#[test]
fn direct_root_still_fires_at_the_only_target_with_uncertain_incoming_prediction() {
    let mut fixture = SearchFixture::new();
    let only_target = fixture.context.enemies[0];
    fixture.context.enemies.truncate(1);
    fixture.context.enemy_incoming = vec![Some((0.0, 0.25))];

    let plan = fixture
        .search(true, 20.0)
        .expect("uncertainty must not exclude the sole target");

    assert_eq!(plan.target, only_target);
}

#[test]
fn hidden_flight_ranking_strongly_prefers_subsecond_shots() {
    let fast_penalty = hidden_flight_penalty(59.0);
    let long_penalty = hidden_flight_penalty(120.0);

    assert!(long_penalty - fast_penalty >= 20.0);
}

#[test]
fn hidden_speed_floor_allows_only_fast_wire_verified_cheap_hits() {
    assert!(hidden_speed_allowed(8.0, true, true, 42.0, true));
    assert!(hidden_speed_allowed(9.5, true, true, 30.0, true));
    assert!(!hidden_speed_allowed(7.9, true, true, 30.0, true));
    assert!(!hidden_speed_allowed(8.0, true, false, 30.0, true));
    assert!(!hidden_speed_allowed(8.0, false, true, 30.0, true));
    assert!(!hidden_speed_allowed(9.0, true, true, 42.01, true));
    assert!(!hidden_speed_allowed(8.0, true, true, f64::INFINITY, true));
    assert!(hidden_speed_allowed(5.0, false, false, f64::NAN, false));
    assert!(!hidden_speed_allowed(4.99, false, false, 1.0, false));
}

#[test]
fn adaptive_energy_policy_keeps_fast_openers_under_pressure_or_slow_arrivals() {
    assert_eq!(speed_cost_weight(60.0, 3, false), 0.04);
    assert_eq!(speed_cost_weight(23.0, 2, false), 0.22);
    assert_eq!(speed_cost_weight(23.0, 2, true), 0.38);
    assert!(should_keep_fast_opener(23.0, true, 24.0, 18.0));
    assert!(should_keep_fast_opener(60.0, false, 24.0, 18.0));
    assert!(should_keep_fast_opener(23.0, false, 31.0, 24.0));
    assert!(should_keep_fast_opener(23.0, false, 28.1, 20.0));
    assert!(!should_keep_fast_opener(23.0, false, 26.0, 20.0));
}

#[test]
fn tight_energy_prefers_a_close_fast_arriving_cheaper_opener() {
    let energy = 23.0;
    let live_enemies = 2;
    let cheap_cost = hidden_speed_selection_cost(12.0, 22.0, energy, live_enemies, false);
    let fast_cost = hidden_speed_selection_cost(20.0, 16.0, energy, live_enemies, false);

    assert!(22.0 <= 28.0);
    assert!(22.0 - 16.0 <= 8.0);
    assert!(cheap_cost < fast_cost);
    assert_eq!(speed_cost_weight(60.0, live_enemies, false), 0.04);
}

#[test]
fn hidden_speed_orders_preserve_fast_openers_and_cheap_followups() {
    let origin = Point::new(0.0, 0.0);
    let target = Point::new(300.0, 0.0);
    let mut context = AimContext::new(origin, vec![target], 0, 0);

    assert_eq!(
        super::super::hidden_speed_order(&context, 70.0, false),
        [20.0, 15.0, 25.0, 12.0, 30.0, 10.0, 40.0, 50.0]
    );
    context.competitive_pressure = true;
    assert_eq!(
        super::super::hidden_speed_order(&context, 40.0, false),
        [20.0, 15.0, 25.0, 12.0, 10.0, 8.0, 30.0]
    );
    assert_eq!(
        super::super::hidden_speed_order(&context, 23.0, true),
        [10.0, 8.0, 12.0, 15.0, 20.0]
    );
}

#[test]
fn fixed_input_serial_and_parallel_search_both_fall_back_without_accepted_plan() {
    // Given identical fixed inputs and a miss threshold no candidate can satisfy
    let fixture = SearchFixture::new();

    // When serial and parallel candidate scheduling apply that threshold
    let serial = fixture.search(false, -1.0);
    let parallel = fixture.search(true, -1.0);

    // Then both reject the direct-root fast path for caller fallback
    assert_eq!(serial, None);
    assert_eq!(parallel, None);
}

#[test]
#[ignore = "repeatable optimized direct-root scheduling benchmark"]
fn benchmark_fixed_input_serial_vs_parallel_direct_root() {
    // Given one cached fixed search fixture for both scheduling modes
    let fixture = SearchFixture::new();
    const ROUNDS: usize = 5;
    let worker_count = crate::thread_pool::global_pool().num_threads();
    let mut serial = Vec::with_capacity(ROUNDS);
    let mut parallel = Vec::with_capacity(ROUNDS);
    let mut serial_fallback = Vec::with_capacity(ROUNDS);
    let mut parallel_fallback = Vec::with_capacity(ROUNDS);
    assert_eq!(fixture.search(false, 20.0), fixture.search(true, 20.0));
    assert_eq!(fixture.search(false, -1.0), fixture.search(true, -1.0));

    // When the same fixture is run repeatedly under one- and multi-worker scheduling
    for _ in 0..ROUNDS {
        let started = Instant::now();
        let serial_plan = fixture.search(false, 20.0);
        serial.push(started.elapsed());
        let started = Instant::now();
        let parallel_plan = fixture.search(true, 20.0);
        parallel.push(started.elapsed());
        assert_eq!(serial_plan, parallel_plan);

        let started = Instant::now();
        let serial_plan = fixture.search(false, -1.0);
        serial_fallback.push(started.elapsed());
        let started = Instant::now();
        let parallel_plan = fixture.search(true, -1.0);
        parallel_fallback.push(started.elapsed());
        assert_eq!(serial_plan, parallel_plan);
    }

    // Then report medians and total times without asserting a machine-dependent speedup
    let median = |samples: &mut [Duration]| {
        samples.sort_unstable();
        samples[samples.len() / 2]
    };
    let serial_median = median(&mut serial);
    let parallel_median = median(&mut parallel);
    let serial_fallback_median = median(&mut serial_fallback);
    let parallel_fallback_median = median(&mut parallel_fallback);
    eprintln!(
        "direct_root fixed-input benchmark: pool_threads={worker_count}, rounds={ROUNDS}, winner_serial_median={serial_median:?}, winner_parallel_median={parallel_median:?}, winner_ratio={:.3}x, fallback_serial_median={serial_fallback_median:?}, fallback_parallel_median={parallel_fallback_median:?}, fallback_ratio={:.3}x, winner_totals=({:?},{:?}), fallback_totals=({:?},{:?})",
        serial_median.as_secs_f64() / parallel_median.as_secs_f64(),
        serial_fallback_median.as_secs_f64() / parallel_fallback_median.as_secs_f64(),
        serial.iter().sum::<Duration>(),
        parallel.iter().sum::<Duration>(),
        serial_fallback.iter().sum::<Duration>(),
        parallel_fallback.iter().sum::<Duration>(),
    );
}

#[test]
fn early_direct_root_is_on_for_immature_unconstrained_hidden_state() {
    // Given early and mature learning states
    let states = [(0, 0), (1, 0), (3, 0), (4, 0), (2, 1)];

    // When early direct-root eligibility is evaluated
    let eligible =
        states.map(|(paths_seen, min_slingshots)| early_enabled(true, paths_seen, min_slingshots));

    // Then only learned, unconstrained, pre-maturity states are eligible
    assert_eq!(eligible, [false, true, true, false, false]);
    assert!(!early_enabled(false, 2, 0));
}

#[test]
fn midgame_direct_root_is_on_for_partial_learning_and_hidden_unconstrained_mode() {
    // Given immature, mature, and constrained strategy states
    let states = [
        (3, 0, false),
        (4, 0, false),
        (4, 0, true),
        (4, 1, false),
        (8, 0, true),
    ];

    // When mid-game opt-in eligibility is checked
    let eligible = states.map(|(paths_seen, min_slingshots, mature)| {
        midgame_enabled(paths_seen, min_slingshots, mature)
    });

    // Then only partial-field, immature, unconstrained hidden states qualify
    assert_eq!(eligible, [false, true, false, false, false]);
}

#[test]
fn midgame_retains_each_target_and_considers_a_better_later_speed() {
    let fixture = SearchFixture::new();
    let mut gravity = GravityField::new();
    let field: Vec<_> = (0..20)
        .map(|index| Planet::new(1_000.0 + f64::from(index) * 30.0, 800.0, 5.0, 0.0))
        .collect();
    gravity.seed_known_planets(&field);
    let (planets, grid) = sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
    let search = Search {
        context: &fixture.context,
        planets: &planets,
        grid,
        obstacle_data: &[],
        crashed_angles: &[],
        speeds: &[15.0, 20.0],
        clean_miss: 1.2,
        clean_flight: 45.0,
        energy: 100.0,
        fast_multishot: false,
    };

    let winners = search.run_midgame(&std::collections::HashSet::new());

    assert_eq!(winners.len(), 2);
    assert_eq!(winners[0].target, fixture.context.enemies[0]);
    assert_eq!(winners[1].target, fixture.context.enemies[1]);
    assert!(winners.iter().all(|plan| plan.speed == 20.0));
}

#[test]
fn midgame_applies_the_same_close_energy_saving_and_competitive_guard() {
    for (competitive_pressure, expected_speed) in [(false, 12.0), (true, 20.0)] {
        let mut fixture = SearchFixture::new();
        fixture.context.enemies = vec![Point::new(250.0, 100.0)];
        fixture.context.competitive_pressure = competitive_pressure;
        let mut gravity = GravityField::new();
        let field: Vec<_> = (0..20)
            .map(|index| Planet::new(1_000.0 + f64::from(index) * 30.0, 800.0, 5.0, 0.0))
            .collect();
        gravity.seed_known_planets(&field);
        let (planets, grid) = sync_hidden_grid_with_mode(&mut gravity, HiddenGridMode::Fixed);
        let winners = Search {
            context: &fixture.context,
            planets: &planets,
            grid,
            obstacle_data: &[],
            crashed_angles: &[],
            speeds: &[20.0, 12.0],
            clean_miss: 1.2,
            clean_flight: 45.0,
            energy: 23.0,
            fast_multishot: false,
        }
        .run_midgame(&std::collections::HashSet::new());

        assert_eq!(winners.first().map(|plan| plan.speed), Some(expected_speed));
    }
}

#[test]
fn midgame_search_has_fixed_candidate_and_confidence_caps() {
    // Given the bounded mid-game solver settings
    let limits = (
        MIDGAME_SPEED_LIMIT,
        MIDGAME_TARGET_LIMIT,
        MIDGAME_MIN_CONFIDENCE,
    );

    // When the solver budget is inspected
    let within_budget = limits.0 == 6 && limits.1 == 8 && limits.2 >= 0.45;

    // Then work remains bounded and low-confidence shots are excluded
    assert!(within_budget);
}

#[test]
fn quick_opener_prices_energy_per_target_but_still_wins_a_known_race() {
    let mut gravity = GravityField::new();
    let planets: Vec<_> = (0..24)
        .map(|i| Planet::new(1_000.0 + f64::from(i) * 30.0, 800.0, 5.0, 0.0))
        .collect();
    gravity.seed_known_planets(&planets);
    gravity.paths_seen = 20;
    let target = Point::new(400.0, 100.0);
    let distant = Point::new(1_200.0, 500.0);
    let mut ctx = AimContext::new(Point::new(100.0, 100.0), vec![target, distant], 4, 0);
    ctx.competitive_pressure = true;
    let mut choose = |ctx: &AimContext| {
        choose_hidden_quick_opener(ctx, &mut gravity, 20.0, &[], &Default::default(), &[])
            .expect("clear lane")
    };

    ctx.enemy_incoming = vec![None, Some((22.0, 0.9))];
    let cheap = choose(&ctx);
    assert_eq!(cheap.target, target);
    assert!(cheap.speed <= 12.0 && cheap.flight_frames <= 42.0);

    ctx.enemy_incoming.swap(0, 1);
    let fast = choose(&ctx);
    assert_eq!(fast.target, target);
    assert_eq!(fast.speed, 20.0);
    assert!(fast.flight_frames + 6.0 < 22.0);
}

#[test]
fn direct_root_ignores_off_axis_distractors_but_checks_the_first_actual_hit() {
    let mut fixture = SearchFixture::new();
    let target = fixture.context.enemies[0];
    fixture.context.enemies[1] = Point::new(650.0, 22.7);
    let probe = |fixture: &SearchFixture| {
        let search = Search {
            context: &fixture.context,
            planets: &fixture.planets,
            grid: Arc::clone(&fixture.grid),
            obstacle_data: &[],
            crashed_angles: &[],
            speeds: &[20.0],
            clean_miss: 1.2,
            clean_flight: 55.0,
            energy: 20.0,
            fast_multishot: false,
        };
        search.run_with_limits(1, 1, 0.30, false, false)
    };
    assert_eq!(probe(&fixture).unwrap().target, target);
    fixture.context.enemies[1] = Point::new(250.0, 100.0);
    assert!(probe(&fixture).is_none());
}

#[test]
fn quick_opener_verifies_clear_direct_lane_beyond_550_units() {
    let mut gravity = GravityField::new();
    let field: Vec<Planet> = (0..20)
        .map(|index| Planet::new(-300.0 + f64::from(index) * 30.0, 700.0, 5.0, 0.0))
        .collect();
    gravity.seed_known_planets(&field);
    gravity.paths_seen = 4;
    let origin = Point::new(100.0, 100.0);
    let target = Point::new(820.0, 100.0);
    let mut context = AimContext::new(origin, vec![target], 0, 0);
    context.enemy_weights = vec![2.0];
    let obstacles = gravity.obstacles(&[], &[]);

    let plan = choose_hidden_quick_opener(
        &context,
        &mut gravity,
        20.0,
        &obstacles,
        &std::collections::HashSet::new(),
        &[],
    )
    .expect("verified direct opener on a clear 720-unit lane");

    assert_eq!(plan.target, target);
    assert_eq!(plan.speed, 20.0);
    assert!(plan.learned_field);
    assert!(plan.flight_frames <= 55.0);
}

#[test]
fn early_candidate_is_rejected_when_its_speed_angle_crashed() {
    // Given a candidate matching a previously crashed speed and angle
    let crashes = [(20.0, 12.0), (15.0, 90.0)];

    // When the candidate is checked against crash feedback
    let accepted = avoids_crashed_angle(20.0, 12.8, &crashes);

    // Then it is rejected within the established 1.4 degree exclusion radius
    assert!(!accepted);
    assert!(avoids_crashed_angle(20.0, 14.0, &crashes));
    assert!(avoids_crashed_angle(19.0, 12.8, &crashes));
}

#[test]
fn signed_miss_root_uses_one_probe_on_linear_branch() {
    let samples = [(-4.0, -5.5, 0), (0.0, -1.5, 0), (4.0, 2.5, 0)];
    let mut probes = 0;
    let root = signed_miss_root(&samples, 0, |angle| {
        probes += 1;
        Some((angle - 1.5, 0))
    });
    assert_eq!(root, Some(1.5));
    assert_eq!(probes, 1);
}

#[test]
fn signed_miss_root_falls_back_for_invalid_target_and_nonmonotone_branch() {
    // Given samples from a nonmonotone or mismatched route
    let nonmonotone = [(-2.0, -1.0, 3), (0.0, 2.0, 3), (2.0, -1.0, 3)];
    let wrong_target = [(-2.0, -1.0, 3), (2.0, 1.0, 4)];

    // When the continuation solver attempts to refine either branch
    let nonmonotone_root = signed_miss_root(&nonmonotone, 3, |angle| Some((angle, 3)));
    let wrong_target_root = signed_miss_root(&wrong_target, 3, |angle| Some((angle, 3)));
    let invalid_result = signed_miss_root(&[(-2.0, -1.0, 3), (2.0, 1.0, 3)], 3, |_| {
        Some((f64::NAN, 3))
    });

    // Then neither branch is eligible for the fast path
    assert!(nonmonotone_root.is_none());
    assert!(wrong_target_root.is_none());
    assert!(invalid_result.is_none());
}
