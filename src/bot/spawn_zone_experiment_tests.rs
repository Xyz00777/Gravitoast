use super::{SelfKillMode, SpawnZoneExperiment, SpawnZoneMap, MAX_SELF_KILL_DEFERRALS};
use crate::protocol::Point;
use crate::spawn_zones::{SpawnBand, SpawnZone, SpawnZoneCell, ZoneQuality};
use crate::strategy::ShotPlan;

fn single_cell_map(zone: SpawnZone, score: f64) -> SpawnZoneMap {
    let quality = ZoneQuality {
        zone,
        score,
        mean_distance: 1000.0,
        visibility: 0.3,
        potential: 110.0,
    };
    SpawnZoneMap {
        band: SpawnBand {
            pmin: 0.0,
            pmax: 200.0,
        },
        step: 40.0,
        cols: 1,
        rows: 1,
        cells: vec![SpawnZoneCell {
            in_spawn_band: true,
            clear_of_planets: true,
            quality: Some(quality),
        }],
        eligible_cells: 1,
        kill_self_cells: usize::from(zone == SpawnZone::KillSelf),
        okay_cells: usize::from(zone == SpawnZone::Okay),
        golden_cells: usize::from(zone == SpawnZone::Golden),
        target_samples: 1,
        mean_score: score,
        min_score: score,
        max_score: score,
        kill_self_max_score: (zone == SpawnZone::KillSelf).then_some(score),
        golden_min_score: (zone == SpawnZone::Golden).then_some(score),
    }
}

#[test]
fn epoch_zero_map_classifies_spawn_and_enables_immediate_tail_self_kill() {
    let mut experiment = SpawnZoneExperiment::new(true, SelfKillMode::Immediate);
    experiment.map = Some(single_cell_map(SpawnZone::KillSelf, 0.50));

    experiment.on_spawn(0, 1, Point::new(20.0, 20.0), 0.0);

    let life = experiment
        .life
        .as_ref()
        .expect("spawn should create a life");
    assert!(life.classified);
    assert_eq!(life.zone, Some(SpawnZone::KillSelf));
    // Blocked when an enemy is point-blank or debris would evict a live primary shot.
    assert!(!experiment.self_kill_eligible(300.0, false));
    assert!(!experiment.self_kill_eligible(800.0, true));
    assert!(experiment.self_kill_eligible(800.0, false));
}

#[test]
fn immediate_mode_skips_mild_kill_self_cells_above_score_cutoff() {
    let mut experiment = SpawnZoneExperiment::new(true, SelfKillMode::Immediate);
    experiment.map = Some(single_cell_map(SpawnZone::KillSelf, 0.75));
    experiment.on_spawn(0, 1, Point::new(20.0, 20.0), 0.0);

    assert!(!experiment.self_kill_eligible(900.0, false));
}

#[test]
fn after_shot_mode_waits_for_first_shot_then_enables_self_kill() {
    let mut experiment = SpawnZoneExperiment::new(true, SelfKillMode::AfterShot);
    experiment.map = Some(single_cell_map(SpawnZone::KillSelf, 0.78));
    experiment.on_spawn(0, 1, Point::new(20.0, 20.0), 0.0);

    assert!(!experiment.self_kill_eligible(900.0, false));
    experiment.note_shot_sent();
    assert!(experiment.self_kill_eligible(300.0, false));
    assert!(!experiment.self_kill_eligible(300.0, true));

    experiment.mark_self_kill_launched(1.0, 123.4567, 1.85, 11.2);
    assert!(experiment.is_active_self_kill(123.4567, 1.85));
    assert!(!experiment.self_kill_eligible(900.0, false));
}

#[test]
fn self_kill_plan_is_cached_and_deferrals_are_bounded() {
    let mut experiment = SpawnZoneExperiment::new(true, SelfKillMode::Immediate);
    experiment.map = Some(single_cell_map(SpawnZone::KillSelf, 0.45));
    experiment.on_spawn(0, 1, Point::new(20.0, 20.0), 0.0);

    let mut calls = 0usize;
    let first = experiment.get_or_compute_self_kill_plan(|| {
        calls += 1;
        let mut p = ShotPlan::new(90.0, 2.1, false, Point::new(20.0, 20.0));
        p.flight_frames = 12.0;
        Some(p)
    });
    let second = experiment.get_or_compute_self_kill_plan(|| {
        calls += 1;
        None
    });
    assert_eq!(calls, 1);
    assert_eq!(first, second);

    for _ in 0..MAX_SELF_KILL_DEFERRALS {
        assert!(experiment.try_defer_self_kill());
    }
    assert!(!experiment.try_defer_self_kill());
}

#[test]
fn round_id_after_layout_change_preserves_fresh_spawn_life() {
    let mut experiment = SpawnZoneExperiment::new(true, SelfKillMode::Immediate);
    experiment.map = Some(single_cell_map(SpawnZone::KillSelf, 0.45));
    let pos = Point::new(20.0, 20.0);
    experiment.on_round_reset(1.0, "layout_change", true, 1, 1, Some(pos));
    assert!(experiment.self_kill_eligible(800.0, false));

    experiment.on_round_reset(1.01, "round_id", true, 2, 2, Some(pos));
    let life = experiment
        .life
        .as_ref()
        .expect("fresh life should remain active");
    assert_eq!(life.round_epoch, 2);
    assert_eq!(life.round_id, 2);
    assert!(experiment.self_kill_eligible(800.0, false));
}
