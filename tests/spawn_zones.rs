use newtonwars_bot::protocol::{Planet, Point};
use newtonwars_bot::spawn_zones::{
    SpawnBand, SpawnZone, SpawnZoneHit, SpawnZoneMap, ZONE_GOLDEN_FRACTION, ZONE_GRID_STEP,
    ZONE_KILL_SELF_FRACTION,
};

const FIXTURE: [Planet; 24] = [
    Planet::new(629.22, 724.65, 20.67, 883.05),
    Planet::new(405.65, 279.52, 28.45, 2302.69),
    Planet::new(1604.66, 332.94, 32.73, 3506.59),
    Planet::new(693.77, 800.93, 20.50, 861.32),
    Planet::new(275.13, 133.95, 26.36, 1831.04),
    Planet::new(183.46, 580.79, 35.21, 4366.42),
    Planet::new(1386.30, 1011.16, 31.29, 3064.38),
    Planet::new(859.04, 549.21, 24.38, 1448.57),
    Planet::new(1043.48, 758.35, 31.48, 3118.70),
    Planet::new(1481.90, 613.67, 32.58, 3457.42),
    Planet::new(1547.50, 948.01, 25.50, 1657.23),
    Planet::new(494.83, 157.10, 39.31, 6073.57),
    Planet::new(1656.75, 1019.72, 24.31, 1436.77),
    Planet::new(1697.54, 378.89, 30.34, 2793.87),
    Planet::new(450.16, 514.47, 25.65, 1687.84),
    Planet::new(1843.37, 596.63, 27.79, 2145.31),
    Planet::new(1045.42, 342.80, 38.81, 5843.53),
    Planet::new(1441.30, 789.68, 38.44, 5680.28),
    Planet::new(667.59, 348.64, 28.81, 2392.19),
    Planet::new(1822.36, 139.97, 23.38, 1278.76),
    Planet::new(494.53, 970.71, 35.06, 4309.18),
    Planet::new(823.10, 120.12, 35.73, 4561.95),
    Planet::new(1761.66, 1024.15, 35.40, 4437.22),
    Planet::new(452.71, 256.35, 22.37, 1120.03),
];

fn fixture_map() -> SpawnZoneMap {
    SpawnZoneMap::build(&FIXTURE).expect("fixture planets should produce a spawn-zone map")
}

#[test]
fn server_band_matches_extended_grid_formula() {
    // Given: a real 24-planet round and no-planet fallback.
    // When: the server spawn band is computed.
    let band = SpawnBand::from_server_grid(&FIXTURE)
        .expect("fixture should have eligible potential cells");

    // Then: pmin matches the server's offset extended-grid mean and pmax adds the 40-point band.
    assert!((band.pmin - 98.67817766132977).abs() < 1e-9);
    assert!((band.pmax - (band.pmin + 40.0)).abs() < 1e-12);
    assert!(band.contains(band.pmin));
    assert!(band.contains(band.pmax));
    assert!(!band.contains(band.pmin - 1e-6));
    assert!(!band.contains(band.pmax + 1e-6));
    assert!(SpawnBand::from_server_grid(&[]).is_none());
}

#[test]
fn map_rasterizes_eligible_region_and_zone_counts() {
    // Given: the fixture planets and a 40-unit grid.
    // When: the zone map is built.
    let map = fixture_map();

    // Then: every cell is classified consistently with the server band, planet clearance, and zone quotas.
    assert_eq!(map.step, ZONE_GRID_STEP);
    assert_eq!((map.cols, map.rows), (47, 26));
    assert_eq!(map.eligible_cells, 465);
    let expected_kill = (465.0 * ZONE_KILL_SELF_FRACTION).round() as usize;
    let expected_golden = (465.0 * ZONE_GOLDEN_FRACTION).round() as usize;
    assert_eq!(map.kill_self_cells, expected_kill);
    assert_eq!(map.golden_cells, expected_golden);
    assert_eq!(map.okay_cells, 465 - expected_kill - expected_golden);
    assert_eq!(map.cells.len(), map.cols * map.rows);
    for (idx, cell) in map.cells.iter().enumerate() {
        match cell.quality {
            Some(quality) => {
                assert!(
                    cell.in_spawn_band,
                    "eligible cell {idx} must satisfy spawn band"
                );
                assert!(
                    cell.clear_of_planets,
                    "eligible cell {idx} must clear planets"
                );
                assert!(quality.zone != SpawnZone::KillSelf || map.kill_self_cells > 0);
                assert!(quality.score.is_finite() && quality.score > 0.0);
                assert!(quality.mean_distance.is_finite() && quality.mean_distance > 0.0);
                assert!((0.0..=1.0).contains(&quality.visibility));
                assert!(map.band.contains(quality.potential));
            }
            None => {
                assert!(
                    !(cell.in_spawn_band && cell.clear_of_planets),
                    "cell {idx} should be eligible"
                );
            }
        }
    }
    assert!(map.mean_score.is_finite() && map.mean_score > 0.0);
    assert!(map.min_score <= map.mean_score && map.mean_score <= map.max_score);
}

#[test]
fn classification_is_ordered_from_kill_self_to_golden() {
    // Given: the built fixture map with ranked cell qualities.
    // When: scores are grouped by assigned zone.
    let map = fixture_map();
    let mut kill_scores: Vec<f64> = Vec::new();
    let mut okay_scores: Vec<f64> = Vec::new();
    let mut golden_scores: Vec<f64> = Vec::new();
    for cell in &map.cells {
        if let Some(quality) = cell.quality {
            match quality.zone {
                SpawnZone::KillSelf => kill_scores.push(quality.score),
                SpawnZone::Okay => okay_scores.push(quality.score),
                SpawnZone::Golden => golden_scores.push(quality.score),
            }
        }
    }

    // Then: kill-self cells are the worst-ranked, golden cells are the best-ranked, and cutoffs agree.
    let kill_max = kill_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let okay_min = okay_scores.iter().copied().fold(f64::INFINITY, f64::min);
    let okay_max = okay_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let golden_min = golden_scores.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(kill_max <= okay_min);
    assert!(okay_max <= golden_min);
    assert_eq!(map.kill_self_max_score, Some(kill_max));
    assert_eq!(map.golden_min_score, Some(golden_min));
    assert_eq!(kill_scores.len(), map.kill_self_cells);
    assert_eq!(okay_scores.len(), map.okay_cells);
    assert_eq!(golden_scores.len(), map.golden_cells);
}

#[test]
fn classify_point_retrieves_cell_quality_and_serializes() {
    // Given: a map and a point at the center of a golden cell.
    // When: the point is queried and converted to telemetry.
    let map = fixture_map();
    let (col, row, expected) = map
        .cells
        .iter()
        .enumerate()
        .find_map(|(idx, cell)| {
            let quality = cell.quality?;
            (quality.zone == SpawnZone::Golden).then_some((
                (idx % map.cols),
                (idx / map.cols),
                quality,
            ))
        })
        .expect("fixture should have golden cells");
    let point: Point = map.cell_center(col, row);
    let hit: SpawnZoneHit = map
        .classify_point(point)
        .expect("golden cell center should classify");

    // Then: the query returns that cell's quality and JSON exposes the zone and metrics.
    assert_eq!(hit.zone, expected.zone);
    assert_eq!(hit.score, expected.score);
    assert_eq!(hit.mean_distance, expected.mean_distance);
    assert_eq!(hit.visibility, expected.visibility);
    assert_eq!(hit.potential, expected.potential);
    assert_eq!(hit.cell_center, point);
    assert_eq!(hit.distance_to_cell_center, 0.0);
    let json = hit.to_json().to_compact_string();
    assert!(json.contains("\"zone\":\"golden\""));
    assert!(json.contains("\"score\":"));
    let map_json = map.to_json().to_compact_string();
    assert!(map_json.contains("\"eligible_cells\":465"));
    assert!(map_json.contains("\"kill_self_cells\":116"));
    assert!(map_json.contains("\"golden_cells\":93"));
    assert!(map.classify_point(Point::new(-1000.0, -1000.0)).is_none());
    assert!(map.classify_point(Point::new(99999.0, 99999.0)).is_none());
}

#[test]
fn spawn_zone_cli_flags_are_opt_in_and_self_kill_implies_telemetry() {
    let base = vec!["newtonwars_bot".to_string(), "127.0.0.1".to_string()];
    let default_opts = newtonwars_bot::bot::parse_cli_args(&base, false).expect("default args");
    assert!(!default_opts.spawn_zones);
    assert!(!default_opts.spawn_zone_self_kill);

    let telemetry_args = vec![
        "newtonwars_bot".to_string(),
        "127.0.0.1".to_string(),
        "--spawn-zones".to_string(),
    ];
    let telemetry_opts =
        newtonwars_bot::bot::parse_cli_args(&telemetry_args, false).expect("telemetry args");
    assert!(telemetry_opts.spawn_zones);
    assert!(!telemetry_opts.spawn_zone_self_kill);

    let self_kill_args = vec![
        "newtonwars_bot".to_string(),
        "127.0.0.1".to_string(),
        "--spawn-zone-self-kill".to_string(),
    ];
    let self_kill_opts =
        newtonwars_bot::bot::parse_cli_args(&self_kill_args, false).expect("self-kill args");
    assert!(self_kill_opts.spawn_zones);
    assert!(self_kill_opts.spawn_zone_self_kill);
    assert_eq!(
        self_kill_opts.spawn_zone_self_kill_mode,
        newtonwars_bot::bot::SelfKillMode::AfterShot
    );

    let immediate_args = vec![
        "newtonwars_bot".to_string(),
        "127.0.0.1".to_string(),
        "--spawn-zone-self-kill-mode".to_string(),
        "immediate".to_string(),
    ];
    let immediate_opts =
        newtonwars_bot::bot::parse_cli_args(&immediate_args, false).expect("immediate args");
    assert!(immediate_opts.spawn_zones);
    assert!(immediate_opts.spawn_zone_self_kill);
    assert_eq!(
        immediate_opts.spawn_zone_self_kill_mode,
        newtonwars_bot::bot::SelfKillMode::Immediate
    );
}
