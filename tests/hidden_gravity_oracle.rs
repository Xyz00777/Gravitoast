// allow: SIZE_OK — the reusable oracle and its executable tests are constrained to this one file.
use newtonwars_bot::protocol::{Planet, Point};

pub const DT: f64 = 1.0 / 25.0;
pub const SUBSTEPS_PER_FRAME: usize = 25;
pub const MAX_FRAMES: usize = 1_998;
const PLAYER_RADIUS: f64 = 4.0;
const PLAYER_CLEARANCE: f64 = PLAYER_RADIUS + 1.0;
const MARGIN: f64 = 500.0;
const WIDTH: f64 = 1_885.618_083_164_126_7;
const HEIGHT: f64 = 1_060.660_171_779_821_2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Launch {
    pub id: u32,
    pub angle_degrees: f64,
    pub speed: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    pub name: &'static str,
    pub planets: Vec<Planet>,
    pub source: Point,
    pub target: Point,
    pub training: Vec<Launch>,
    pub holdout: Vec<Launch>,
}

fn launches(first_id: u32, speed: f64, angles: &[f64]) -> Vec<Launch> {
    let mut id = first_id;
    angles
        .iter()
        .map(|angle_degrees| {
            let launch = Launch {
                id,
                angle_degrees: *angle_degrees,
                speed,
            };
            id += 1;
            launch
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminal {
    Planet(usize),
    Player(usize),
    Bounds,
    FrameCap,
}

fn endpoint_terminal(layout: &Layout, point: Point, left_source: bool) -> (bool, Option<Terminal>) {
    let planet_hit = layout
        .planets
        .iter()
        .enumerate()
        .find(|(_, planet)| point.dist(Point::new(planet.x, planet.y)) <= planet.radius);
    if let Some((index, _)) = planet_hit {
        return (left_source, Some(Terminal::Planet(index)));
    }
    let source_distance = point.dist(layout.source);
    if left_source && source_distance <= PLAYER_RADIUS {
        return (left_source, Some(Terminal::Player(0)));
    }
    let left_source = left_source || source_distance > PLAYER_CLEARANCE;
    if left_source && point.dist(layout.target) <= PLAYER_RADIUS {
        return (left_source, Some(Terminal::Player(1)));
    }
    if point.x < -MARGIN
        || point.x > WIDTH + MARGIN
        || point.y < -MARGIN
        || point.y > HEIGHT + MARGIN
    {
        return (left_source, Some(Terminal::Bounds));
    }
    (left_source, None)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalEvent {
    pub cause: Terminal,
    pub frame: usize,
    pub substep: usize,
    pub time_seconds: f64,
    pub point: Point,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSample {
    pub frame: usize,
    pub point: Point,
    pub acceleration: Point,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    pub points: Vec<Point>,
    pub samples: Vec<FrameSample>,
    pub terminal: TerminalEvent,
}

/// Independent unsoftened NewtonWars gravity sum.
pub fn reference_acceleration(point: Point, planets: &[Planet]) -> Point {
    planets.iter().fold(Point::new(0.0, 0.0), |sum, planet| {
        let dx = planet.x - point.x;
        let dy = planet.y - point.y;
        let distance_sq = dx * dx + dy * dy;
        let factor = planet.mass / (distance_sq * distance_sq.sqrt());
        Point::new(sum.x + dx * factor, sum.y + dy * factor)
    })
}

/// Return fixed ordered launches; each layout keeps whole shot IDs disjoint across splits.
pub fn launch_sets() -> Vec<Layout> {
    vec![
        Layout {
            name: "single-planet-crossing",
            planets: vec![Planet::new(510.0, 410.0, 30.0, 2_700.0)],
            source: Point::new(200.0, 400.0),
            target: Point::new(350.0, 446.0),
            training: launches(
                1,
                20.0,
                &[0.0, -4.0, -8.0, -12.0, -16.0, -20.0, -24.0, -28.0],
            ),
            holdout: launches(
                101,
                20.0,
                &[
                    -3.0, -5.0, -7.0, -9.0, -11.0, -13.0, -15.0, -17.0, -19.0, -21.0,
                ],
            ),
        },
        Layout {
            name: "offset-two-planet",
            planets: vec![
                Planet::new(620.0, 520.0, 25.0, 2_700.0),
                Planet::new(930.0, 650.0, 32.0, 3_200.0),
            ],
            source: Point::new(250.0, 500.0),
            target: Point::new(400.0, 547.0),
            training: launches(
                11,
                20.0,
                &[-3.0, -8.0, -12.0, -16.0, -20.0, -24.0, -28.0, -32.0],
            ),
            holdout: launches(
                111,
                20.0,
                &[
                    -2.0, -5.0, -10.0, -14.0, -17.0, -19.0, -22.0, -26.0, -30.0, -34.0,
                ],
            ),
        },
    ]
}

/// Integrate one whole launch and retain full-frame reference samples.
pub fn simulate(layout: &Layout, launch: &Launch) -> Trace {
    let mut position = layout.source;
    let radians = launch.angle_degrees.to_radians();
    let mut velocity = Point::new(launch.speed * radians.cos(), -launch.speed * radians.sin());
    let mut acceleration = reference_acceleration(position, &layout.planets);
    let mut points = vec![position];
    let mut samples = Vec::with_capacity(MAX_FRAMES);
    let mut left_source = false;
    let mut time_seconds = 0.0;
    let mut ended = false;
    let mut terminal = TerminalEvent {
        cause: Terminal::FrameCap,
        frame: MAX_FRAMES,
        substep: SUBSTEPS_PER_FRAME,
        time_seconds: 1_998.0,
        point: position,
    };

    for frame in 1..=MAX_FRAMES {
        for substep in 1..=SUBSTEPS_PER_FRAME {
            let next = Point::new(
                position.x + velocity.x * DT + acceleration.x * 0.5 * DT * DT,
                position.y + velocity.y * DT + acceleration.y * 0.5 * DT * DT,
            );
            let next_acceleration = reference_acceleration(next, &layout.planets);
            velocity = Point::new(
                velocity.x + (acceleration.x + next_acceleration.x) * 0.5 * DT,
                velocity.y + (acceleration.y + next_acceleration.y) * 0.5 * DT,
            );
            position = next;
            acceleration = next_acceleration;
            time_seconds += DT;

            let (next_left_source, cause) = endpoint_terminal(layout, position, left_source);
            left_source = next_left_source;
            if let Some(cause) = cause {
                terminal = TerminalEvent {
                    cause,
                    frame,
                    substep,
                    time_seconds,
                    point: position,
                };
                ended = true;
                break;
            }
        }

        if ended {
            break;
        }
        points.push(position);
        samples.push(FrameSample {
            frame,
            point: position,
            acceleration,
        });
        if points.len() == 1 + MAX_FRAMES {
            terminal = TerminalEvent {
                cause: Terminal::FrameCap,
                frame,
                substep: SUBSTEPS_PER_FRAME,
                time_seconds,
                point: position,
            };
            break;
        }
    }
    Trace {
        points,
        samples,
        terminal,
    }
}

#[test]
fn analytic_reference_matches_inverse_square_components() {
    let planets = [Planet::new(10.0, 0.0, 2.0, 100.0)];

    let acceleration = reference_acceleration(Point::new(0.0, 0.0), &planets);

    assert!((acceleration.x - 1.0).abs() < 1e-12);
    assert!(acceleration.y.abs() < 1e-12);
}

#[test]
fn fixtures_are_ordered_disjoint_and_cover_two_layouts() {
    let sets = launch_sets();

    assert_eq!(sets.len(), 2);
    for set in &sets {
        assert!(!set.training.is_empty());
        assert!(!set.holdout.is_empty());
        assert!(set.training.windows(2).all(|pair| pair[0].id < pair[1].id));
        assert!(set.holdout.windows(2).all(|pair| pair[0].id < pair[1].id));
        assert!(set
            .training
            .iter()
            .all(|train| set.holdout.iter().all(|holdout| train.id != holdout.id)));
    }
}

#[test]
fn reference_trace_has_frame_cadence_deflection_and_separate_terminal() {
    let sets = launch_sets();
    let layout = &sets[0];
    let launch = &layout.training[0];

    let trace = simulate(layout, launch);

    assert_eq!(trace.points[0], layout.source);
    assert_eq!(trace.points.len(), trace.samples.len() + 1);
    assert!(trace
        .points
        .windows(2)
        .any(|pair| (pair[1].y - pair[0].y).abs() > 1e-8));
    assert!(trace.points.iter().all(|point| point.is_finite()));
    assert!(trace.terminal.point.is_finite());
}

#[test]
fn reference_reports_planet_terminal_separately() {
    let layout = &launch_sets()[0];

    let trace = simulate(layout, &layout.training[0]);

    assert_eq!(trace.terminal.cause, Terminal::Planet(0));
    assert_eq!(trace.points.len(), trace.samples.len() + 1);
    assert!((1..=SUBSTEPS_PER_FRAME).contains(&trace.terminal.substep));
}

#[test]
fn empty_field_speed_ten_advances_ten_units_in_first_frame() {
    let mut layout = launch_sets().remove(0);
    layout.planets.clear();
    let launch = Launch {
        id: 998,
        angle_degrees: 0.0,
        speed: 10.0,
    };

    let trace = simulate(&layout, &launch);

    assert!((trace.points[1].x - (layout.source.x + 10.0)).abs() < 1e-10);
    assert!((trace.points[1].y - layout.source.y).abs() < 1e-10);
}

#[test]
fn returning_to_source_after_exit_is_a_self_hit() {
    let mut layout = launch_sets().remove(0);
    layout.planets = vec![Planet::new(220.0, 400.0, 1.0, 2_700.0)];
    layout.target = Point::new(1_200.0, 800.0);
    let speed = (2_700.0_f64 / 20.0).sqrt();
    let launch = Launch {
        id: 997,
        angle_degrees: 90.0,
        speed,
    };

    let trace = simulate(&layout, &launch);

    assert_eq!(trace.terminal.cause, Terminal::Player(0));
    let expected_contact_time = (std::f64::consts::TAU - 2.0 * (4.0_f64 / 40.0).asin())
        * (20.0_f64.powi(3) / 2_700.0).sqrt();
    assert!((trace.terminal.time_seconds - expected_contact_time).abs() < 0.12);
}

#[test]
fn source_gating_allows_player_terminal_only_after_exit() {
    let mut layout = launch_sets().remove(0);
    layout.target = Point::new(203.0, 400.0);

    let trace = simulate(&layout, &layout.training[0]);

    assert_eq!(trace.terminal.cause, Terminal::Player(1));
    assert!(trace.terminal.point.dist(layout.source) > PLAYER_CLEARANCE);
}

#[test]
fn stationary_launch_ends_at_finite_frame_horizon() {
    let mut layout = launch_sets().remove(0);
    layout.planets.clear();
    let launch = Launch {
        id: 999,
        angle_degrees: 0.0,
        speed: 0.0,
    };

    let trace = simulate(&layout, &launch);

    assert_eq!(trace.terminal.cause, Terminal::FrameCap);
    assert_eq!(trace.terminal.frame, 1_998);
    assert_eq!(trace.terminal.substep, SUBSTEPS_PER_FRAME);
    assert!((trace.terminal.time_seconds - 1_998.0).abs() < 1e-8);
    assert_eq!(trace.points.len(), MAX_FRAMES + 1);
}

#[test]
fn endpoint_outside_arena_margin_reports_bounds_terminal() {
    let mut layout = launch_sets().remove(0);
    layout.planets.clear();
    let launch = Launch {
        id: 1_000,
        angle_degrees: 180.0,
        speed: 20.0,
    };

    let trace = simulate(&layout, &launch);

    assert_eq!(trace.terminal.cause, Terminal::Bounds);
    assert!(trace.terminal.point.x < -MARGIN);
}

#[test]
fn held_out_launches_cover_planet_player_and_noncontact_outcomes() {
    let layouts = launch_sets();

    for layout in &layouts {
        assert!(layout.holdout.len() >= 8);
        let outcomes: Vec<_> = layout
            .holdout
            .iter()
            .map(|launch| simulate(layout, launch).terminal.cause)
            .collect();
        assert!(outcomes
            .iter()
            .any(|cause| matches!(cause, Terminal::Planet(_))));
        assert!(outcomes.iter().any(|cause| *cause == Terminal::Player(1)));
        assert!(outcomes
            .iter()
            .any(|cause| matches!(cause, Terminal::Bounds | Terminal::FrameCap)));
    }
}
