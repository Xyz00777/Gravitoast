use newtonwars_bot::gravity::GravityField;
use newtonwars_bot::protocol::Point;

fn recorded_path_ids(field: &GravityField) -> Vec<usize> {
    field
        .cells
        .values()
        .flat_map(|cell| cell.raw_path_ids.iter().copied())
        .collect()
}

#[test]
fn short_path_when_baseline_can_sample_launch_acceleration_is_adaptive_ineligible() {
    // Given a short trace that the baseline model can still sample.
    let mut field = GravityField::new();
    let short_path = [
        Point::new(200.0, 400.0),
        Point::new(220.0, 400.0),
        Point::new(240.0, 400.0),
    ];

    // When the path is observed.
    field.observe_path(&short_path, &[], Some(0.0), Some(20.0), false);

    // Then baseline learning remains, but no raw sample is eligible for adaptive support.
    assert!(field.samples > 0);
    assert!(recorded_path_ids(&field)
        .iter()
        .all(|path_id| *path_id == usize::MAX));
}

#[test]
fn nonfinite_path_when_baseline_sampling_runs_cannot_supply_adaptive_shot_support() {
    // Given a trace containing a malformed interior point.
    let mut field = GravityField::new();
    let malformed_path = [
        Point::new(300.0, 400.0),
        Point::new(320.0, 400.0),
        Point::new(f64::NAN, 400.0),
        Point::new(360.0, 400.0),
    ];

    // When the path is observed.
    field.observe_path(&malformed_path, &[], Some(0.0), Some(20.0), false);

    // Then the malformed path is rejected before any learning state is changed.
    assert_eq!(field.samples, 0);
    assert_eq!(field.paths_seen, 0);
    assert!(field.cells.is_empty());
    assert!(field.trajectory_observations().is_empty());
    assert!(recorded_path_ids(&field).is_empty());
}

#[test]
fn valid_interior_path_when_drop_probe_is_also_recorded_keeps_only_valid_shot_eligible() {
    // Given a valid interior trajectory and a separately recorded drop probe.
    let mut field = GravityField::new();
    let valid_path = [
        Point::new(200.0, 400.0),
        Point::new(220.0, 400.0),
        Point::new(240.0, 400.0),
        Point::new(260.0, 400.0),
    ];
    field.observe_path(&valid_path, &[], Some(0.0), Some(20.0), false);
    field.observe_drop_acceleration(Point::new(500.0, 500.0), Point::new(1.0, 0.0));

    // When the retained sample labels are checked.
    let path_ids = recorded_path_ids(&field);

    // Then the valid interior path contributes while the drop probe keeps its sentinel.
    assert!(path_ids.contains(&0));
    assert!(path_ids.contains(&usize::MAX));
    assert_eq!(path_ids.iter().filter(|&&id| id == 0).count(), 2);
}
