use newtonwars_bot::gravity::{GravityField, ImpactCluster};
use newtonwars_bot::planet_eval::compare_planets;
use newtonwars_bot::protocol::{Planet, Point};
use newtonwars_bot::visualizer::{
    classify_visual_planet_contact, CrashEvidence, VisualPlanetGeometry,
};
use std::time::Instant;

#[path = "hidden_gravity_oracle.rs"]
mod oracle;

#[test]
fn ambiguous_early_end_when_no_planet_contact_evidence_stays_neutral() {
    // Given an in-bounds early endpoint with no checked planet geometry.
    let endpoint = Point::new(700.0, 500.0);

    // When visualization classifies its collision evidence.
    let evidence = classify_visual_planet_contact(endpoint, VisualPlanetGeometry::Hidden(&[]));

    // Then no planet-crash label is asserted.
    assert_eq!(evidence, None);
}

#[test]
fn known_planet_endpoint_when_contact_is_inside_radius_is_confirmed() {
    // Given authoritative visible geometry and a terminal endpoint inside the disc.
    let endpoint = Point::new(500.0, 400.0);
    let planets = [Planet::new(500.0, 400.0, 24.0, 1_382.4)];

    // When visualization classifies its collision evidence.
    let evidence =
        classify_visual_planet_contact(endpoint, VisualPlanetGeometry::Visible(&planets));

    // Then the terminal is marked confirmed from authoritative geometry.
    assert_eq!(evidence, Some(CrashEvidence::Confirmed));
}

#[test]
fn contact_supported_hidden_estimate_when_endpoint_hits_is_suspected() {
    // Given a contact-supported hidden region with an endpoint inside its inferred disc.
    let endpoint = Point::new(500.0, 400.0);
    let regions = [newtonwars_bot::gravity::PlanetRegion {
        x: 500.0,
        y: 400.0,
        supporting_paths: 3,
        ray_intersections: 6,
        near_spawn: false,
        mass: 1_382.4,
        radius: 24.0,
        contacts: vec![Point::new(500.0, 376.0)],
        hits: 1,
    }];

    // When visualization classifies its collision evidence.
    let evidence = classify_visual_planet_contact(endpoint, VisualPlanetGeometry::Hidden(&regions));

    // Then the hidden collision is labeled as suspected, not authoritative.
    assert_eq!(evidence, Some(CrashEvidence::Suspected));
}

fn cluster(x: f64, y: f64, hits: usize, contact: bool) -> ImpactCluster {
    ImpactCluster {
        center_x: x,
        center_y: y,
        radius: 24.0,
        mass: 24.0f64.powi(3) / 10.0,
        contacts: if contact {
            vec![
                Point::new(x, y - 24.0),
                Point::new(x + 24.0, y),
                Point::new(x, y + 24.0),
            ]
        } else {
            Vec::new()
        },
        pre_points: Vec::new(),
        normals: Vec::new(),
        hits,
    }
}

#[test]
fn accepted_planet_estimates_when_contacts_conflict_do_not_overlap() {
    // Given two contact-supported estimates that claim intersecting planet discs.
    let mut field = GravityField::new();
    field.impact_clusters.push(cluster(500.0, 400.0, 3, true));
    field.impact_clusters.push(cluster(540.0, 400.0, 1, true));

    // When the inferred regions are requested.
    let regions = field.planet_regions(&[], &[]);

    // Then only a non-overlapping supported estimate is accepted.
    assert_eq!(regions.len(), 1);
    assert!(regions[0].x == 500.0 || regions[0].x == 540.0);
}

#[test]
fn accepted_estimate_when_reliable_interior_flight_conflicts_is_rejected() {
    // Given reliable preterminal points inside a contact-supported disc.
    let mut field = GravityField::new();
    field
        .free_space
        .entry((25, 20))
        .or_default()
        .push((519.8, 400.0));
    field.impact_clusters.push(cluster(500.0, 400.0, 1, true));

    // When the inferred regions are requested.
    assert!(field.max_clear_radius(500.0, 400.0) < 24.0);
    let regions = field.planet_regions(&[], &[]);

    // Then reliable free-flight evidence excludes the conflicting interior.
    assert!(regions.is_empty());
}

#[test]
fn simulator_reports_planet_interception_for_an_obstructed_shot() {
    // Given the deterministic simulator layout containing an obstructing planet.
    let layout = &oracle::launch_sets()[0];

    // When its designated shot is simulated.
    let trace = oracle::simulate(layout, &layout.training[0]);

    // Then the simulator reports planet contact, not merely an unexplained trace end.
    let planet_index = match trace.terminal.cause {
        oracle::Terminal::Planet(index) => index,
        oracle::Terminal::Player(_) | oracle::Terminal::Bounds | oracle::Terminal::FrameCap => {
            panic!("the obstructed shot did not contact a planet")
        }
    };
    let planet = layout.planets[planet_index];
    let inferred = [newtonwars_bot::gravity::PlanetRegion {
        x: planet.x,
        y: planet.y,
        supporting_paths: 4,
        ray_intersections: 6,
        near_spawn: false,
        mass: planet.mass,
        radius: planet.radius,
        contacts: vec![trace.terminal.point],
        hits: 1,
    }];
    assert_eq!(
        classify_visual_planet_contact(
            trace.terminal.point,
            VisualPlanetGeometry::Hidden(&inferred)
        ),
        Some(CrashEvidence::Suspected)
    );
}

#[test]
fn multi_planet_discovery_and_debris_traces_recover_twelve_planets() {
    let planets: Vec<Planet> = (0..12)
        .map(|index| {
            let column = index % 4;
            let row = index / 4;
            let radius = 24.0;
            Planet::new(
                250.0 + column as f64 * 460.0,
                190.0 + row as f64 * 340.0,
                radius,
                radius.powi(3) / 10.0,
            )
        })
        .collect();
    for (index, a) in planets.iter().enumerate() {
        for b in &planets[index + 1..] {
            assert!(Point::new(a.x, a.y).dist(Point::new(b.x, b.y)) >= a.radius + b.radius + 8.0);
        }
    }

    let mut field = GravityField::new();
    let mut launch_id = 1;
    let secondary_targets = [8usize, 9, 10, 11, 0, 4];
    let fit_started = Instant::now();
    for planet_index in 0..18 {
        let target_index = if planet_index < planets.len() {
            planet_index
        } else {
            secondary_targets[planet_index - planets.len()]
        };
        let target = planets[target_index];
        let from_above = planet_index >= planets.len();
        let source = if from_above {
            Point::new(target.x, target.y - 150.0)
        } else {
            Point::new(target.x - 150.0, target.y)
        };
        let angle = if from_above { 270.0 } else { 0.0 };
        let launch = oracle::Launch {
            id: launch_id,
            angle_degrees: angle,
            speed: 18.0,
        };
        launch_id += 1;
        let layout = oracle::Layout {
            name: "twelve-planet-discovery",
            planets: planets.clone(),
            source,
            target: Point::new(1_800.0, 1_000.0),
            training: vec![launch],
            holdout: Vec::new(),
        };
        let trace = oracle::simulate(&layout, &launch);
        assert_eq!(trace.terminal.cause, oracle::Terminal::Planet(target_index));
        let mut path = trace.points;
        if path.last() != Some(&trace.terminal.point) {
            path.push(trace.terminal.point);
        }
        field.observe_path(&path, &[], Some(angle), Some(18.0), false);
        if path.len() > 2 {
            field.observe_path(&path[1..], &[], None, None, false);
        }
        if (planet_index + 1) % 3 == 0 {
            let regions = field.planet_regions(&[], &[]);
            let report = compare_planets(&regions, &planets, 35.0);
            println!(
                "NW_MAP_BENCH checkpoint={} matched={}/{} inferred={} fp={} missed={} pos_err={:.6} radius_err={:.6} mass_rel_err={:.6} elapsed_ms={:.3}",
                planet_index + 1,
                report.matched,
                report.true_count,
                report.inferred_count,
                report.false_positives,
                report.missed,
                report.mean_pos_err,
                report.mean_radius_err,
                report.mean_mass_rel_err,
                fit_started.elapsed().as_secs_f64() * 1_000.0,
            );
        }
    }

    let regions = field.planet_regions(&[], &[]);
    let report = compare_planets(&regions, &planets, 35.0);
    println!(
        "NW_MAP_BENCH whole matched={}/{} inferred={} fp={} missed={} pos_err={:.6} radius_err={:.6} mass_rel_err={:.6} elapsed_ms={:.3} flag={}",
        report.matched,
        report.true_count,
        report.inferred_count,
        report.false_positives,
        report.missed,
        report.mean_pos_err,
        report.mean_radius_err,
        report.mean_mass_rel_err,
        fit_started.elapsed().as_secs_f64() * 1_000.0,
        std::env::var("NW_GRAVITY_SUBCELL_DISCOVERY").unwrap_or_else(|_| "unset".to_string()),
    );
    assert!(
        report.matched >= 10,
        "expected >=10 matches, got {report:?}"
    );
    assert_eq!(
        report.false_positives, 0,
        "unexpected false positives: {report:?}"
    );
    assert!(
        report.mean_pos_err < 1.5,
        "position error too high: {report:?}"
    );
    assert!(
        report.mean_mass_rel_err < 0.06,
        "mass error too high: {report:?}"
    );
}
