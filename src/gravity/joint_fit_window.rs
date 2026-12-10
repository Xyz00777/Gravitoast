use crate::protocol::Point;

pub(super) const POSITION_STEP_LIMIT: f64 = 4.0;
pub(super) const FIT_ITERATIONS: usize = 3;
const MAX_VISIT_MOVEMENT: f64 = POSITION_STEP_LIMIT * FIT_ITERATIONS as f64;
const WINDOW_ROUNDING_MARGIN: f64 = 1.0;
pub(super) const SAMPLE_RADIUS: f64 = 210.0;
pub(super) const FREE_POINT_RADIUS: f64 = 42.0;

#[derive(Default)]
pub(super) struct JointFitWindow {
    pub samples: Vec<usize>,
    pub free_points: Vec<(f64, f64)>,
}

impl JointFitWindow {
    pub fn refresh(&mut self, origin: Point, samples: &[(f64, f64, f64, f64)], free: &[(f64, f64)]) {
        let within = |x: f64, y: f64, radius: f64| {
            let extent = radius + MAX_VISIT_MOVEMENT + WINDOW_ROUNDING_MARGIN;
            (x - origin.x).abs() <= extent && (y - origin.y).abs() <= extent
        };
        self.samples.clear();
        self.samples.extend(samples.iter().enumerate().filter_map(|(index, &(x, y, _, _))| {
            within(x, y, SAMPLE_RADIUS).then_some(index)
        }));
        self.free_points.clear();
        self.free_points.extend(free.iter().copied().filter(|&(x, y)| within(x, y, FREE_POINT_RADIUS)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::eval_planet_obj;

    #[test]
    fn retains_points_reachable_at_the_end_of_a_visit_in_original_order() {
        let origin = Point::new(0.0, 0.0);
        let samples = [(222.0, 0.0, 0.0, 0.0), (224.0, 0.0, 0.0, 0.0), (-222.0, 0.0, 0.0, 0.0)];
        let free = [(54.0, 0.0), (0.0, 56.0), (0.0, -54.0)];
        let mut window = JointFitWindow::default();

        window.refresh(origin, &samples, &free);

        assert_eq!(window.samples, [0, 2]);
        assert_eq!(window.free_points, [free[0], free[2]]);
    }

    #[test]
    fn windowed_objective_matches_full_objective_throughout_the_visit() {
        let origin = Point::new(500.0, 500.0);
        let samples: Vec<_> = (250..=750).map(|x| (f64::from(x), 500.0, 0.1, 0.01)).collect();
        let free = [(446.0, 500.0), (500.0, 528.0), (554.0, 500.0), (556.0, 500.0)];
        let indices: Vec<_> = (0..samples.len()).collect();
        let other_ax: Vec<_> = (0..=500).map(|i| f64::from(i) * 0.0001).collect();
        let other_ay = vec![0.0; samples.len()];
        let mut window = JointFitWindow::default();
        window.refresh(origin, &samples, &free);

        for x in [488.0, 500.0, 512.0] {
            let evaluate = |indices: &[usize], free: &[(f64, f64)]| {
                eval_planet_obj(0, x, 500.0, 30.0, &[500.0], &[500.0], &[30.0],
                    &samples, indices, &other_ax, &other_ay, &[], &[], free, &[])
            };
            assert_eq!(evaluate(&indices, &free).to_bits(),
                evaluate(&window.samples, &window.free_points).to_bits());
        }
    }
}
