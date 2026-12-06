use super::{make_planet, FitWindow, PlanetFit, PreparedWindow};
use crate::protocol::Point;

const MAX_COUPLED_PLANETS: usize = 8;
const MAX_COUPLED_WINDOWS: usize = 6;
const MAX_COUPLED_SAMPLES: usize = 32;
const DT: f64 = 1.0 / 25.0;

fn residuals(windows: &[PreparedWindow], planets: &[PlanetFit], contacts: &[Vec<Point>]) -> Vec<f64> {
    let mut result = Vec::new();
    let selected_windows = &windows[..windows.len().min(MAX_COUPLED_WINDOWS)];
    for prepared in selected_windows {
        let window: &FitWindow = &prepared.fit;
        let path = &window.path;
        if path.len() < 2 {
            continue;
        }
        let stride = path.len().div_ceil(MAX_COUPLED_SAMPLES).max(1);
        let mut x = path[0].x;
        let mut y = path[0].y;
        let mut vx = window.velocity.x;
        let mut vy = window.velocity.y;
        let (mut ax, mut ay) = acceleration(x, y, planets);
        let scale = (selected_windows.len() * path.len().saturating_sub(1)).max(1) as f64;
        for (sample_idx, observed) in path.iter().enumerate().skip(1) {
            let mut collided = false;
            for _ in 0..25 {
                let nx = x + vx * DT + ax * 0.5 * DT * DT;
                let ny = y + vy * DT + ay * 0.5 * DT * DT;
                let (nax, nay) = acceleration(nx, ny, planets);
                vx += (ax + nax) * 0.5 * DT;
                vy += (ay + nay) * 0.5 * DT;
                (x, y, ax, ay) = (nx, ny, nax, nay);
                if planets.iter().any(|p| (x - p.x).hypot(y - p.y) <= p.radius) {
                    collided = true;
                    break;
                }
            }
            if sample_idx % stride == 0 || sample_idx + 1 == path.len() {
                result.push(((x - observed.x).clamp(-20.0, 20.0) / scale.sqrt()).clamp(-20.0, 20.0));
                result.push(((y - observed.y).clamp(-20.0, 20.0) / scale.sqrt()).clamp(-20.0, 20.0));
            }
            if collided {
                break;
            }
        }
    }
    for (idx, points) in contacts.iter().enumerate().take(planets.len()) {
        if points.is_empty() {
            continue;
        }
        let anchor_scale = (super::contact_anchor_weight(points.len()) / points.len() as f64).sqrt();
        let bound_scale = (3.0 / points.len() as f64).sqrt();
        for point in points {
            let d = (planets[idx].x - point.x).hypot(planets[idx].y - point.y);
            result.push(anchor_scale * (d - super::CONTACT_SURFACE_SCALE * planets[idx].radius));
            result.push(bound_scale * super::contact_penetration_residual(d, planets[idx].radius));
        }
    }
    for i in 0..planets.len() {
        for j in (i + 1)..planets.len() {
            let overlap = planets[i].radius + planets[j].radius
                - (planets[i].x - planets[j].x).hypot(planets[i].y - planets[j].y) - 0.5;
            if overlap > 0.0 {
                result.push(50.0 * overlap);
            }
        }
    }
    result
}

fn acceleration(x: f64, y: f64, planets: &[PlanetFit]) -> (f64, f64) {
    planets.iter().fold((0.0, 0.0), |(ax, ay), p| {
        let dx = p.x - x;
        let dy = p.y - y;
        let distance_sq = dx * dx + dy * dy;
        if distance_sq < 1e-12 {
            (ax, ay)
        } else {
            let factor = p.mass / (distance_sq * distance_sq.sqrt());
            (ax + dx * factor, ay + dy * factor)
        }
    })
}

fn perturb(planets: &[PlanetFit], indices: &[usize], column: usize, delta: f64) -> Vec<PlanetFit> {
    let mut result = planets.to_vec();
    let idx = indices[column / 3];
    let mut values = [result[idx].x, result[idx].y, result[idx].radius];
    values[column % 3] += delta;
    result[idx] = make_planet(values[0], values[1], values[2]);
    result
}

fn solve(mut matrix: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Option<Vec<f64>> {
    let size = rhs.len();
    for col in 0..size {
        let pivot = (col..size).max_by(|&a, &b| matrix[a][col].abs().total_cmp(&matrix[b][col].abs()))?;
        if matrix[pivot][col].abs() < 1e-14 {
            return None;
        }
        matrix.swap(col, pivot);
        rhs.swap(col, pivot);
        let divisor = matrix[col][col];
        for entry in col..size {
            matrix[col][entry] /= divisor;
        }
        rhs[col] /= divisor;
        for row in 0..size {
            if row == col { continue; }
            let factor = matrix[row][col];
            for entry in col..size {
                matrix[row][entry] -= factor * matrix[col][entry];
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    rhs.iter().all(|value| value.is_finite()).then_some(rhs)
}

pub(super) fn propose(
    windows: &[PreparedWindow],
    planets: &[PlanetFit],
    indices: &[usize],
    contacts: &[Vec<Point>],
) -> Option<Vec<PlanetFit>> {
    if indices.is_empty() || indices.len() > MAX_COUPLED_PLANETS || windows.is_empty() {
        return None;
    }
    let base = residuals(windows, planets, contacts);
    if base.is_empty() {
        return None;
    }
    let columns = indices.len() * 3;
    let mut jacobian = vec![vec![0.0; columns]; base.len()];
    for col in 0..columns {
        let step = if col % 3 == 2 { 0.05 } else { 0.25 };
        let shifted = residuals(windows, &perturb(planets, indices, col, step), contacts);
        if shifted.len() != base.len() { return None; }
        for row in 0..base.len() {
            jacobian[row][col] = (shifted[row] - base[row]) / step;
        }
    }
    let mut h = vec![vec![0.0; columns]; columns];
    let mut g = vec![0.0; columns];
    for row in 0..base.len() {
        for i in 0..columns {
            g[i] += jacobian[row][i] * base[row];
            for j in 0..columns {
                h[i][j] += jacobian[row][i] * jacobian[row][j];
            }
        }
    }
    let damping = (0..columns).map(|i| h[i][i].abs()).fold(0.0, f64::max) * 1e-6 + 1e-8;
    for (i, row) in h.iter_mut().enumerate() { row[i] += damping; }
    let delta = solve(h, g.into_iter().map(|value| -value).collect())?;
    let mut result = planets.to_vec();
    for (slot, &idx) in indices.iter().enumerate() {
        result[idx] = make_planet(
            planets[idx].x + delta[slot * 3].clamp(-6.0, 6.0),
            planets[idx].y + delta[slot * 3 + 1].clamp(-6.0, 6.0),
            planets[idx].radius + delta[slot * 3 + 2].clamp(-2.0, 2.0),
        );
    }
    result.iter().all(|p| [p.x, p.y, p.radius, p.mass].iter().all(|v| v.is_finite()))
        .then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_step_when_planets_share_trajectory_evidence_is_finite_and_deterministic() {
        // Given two fitted planets jointly influencing a deterministic synthetic path.
        let planets = [
            make_planet(250.0, 180.0, 28.0),
            make_planet(410.0, 210.0, 30.0),
        ];
        let window = PreparedWindow::new(FitWindow {
            path: (0..20).map(|i| Point::new(120.0 + i as f64 * 8.0, 120.0 + i as f64 * 1.5)).collect(),
            velocity: Point::new(8.0, 1.5),
            focus: Point::new(200.0, 135.0),
        });
        let indices = [0, 1];

        // When the coupled proposal is assembled twice from identical inputs.
        let first = propose(std::slice::from_ref(&window), &planets, &indices, &[]);
        let second = propose(std::slice::from_ref(&window), &planets, &indices, &[]);

        // Then the coupled result is deterministic and finite.
        assert_eq!(first, second);
        let candidate = first.expect("bounded joint solve should produce a candidate");
        assert!(candidate.iter().all(|p| p.x.is_finite() && p.y.is_finite()));
        let initial_loss = residuals(std::slice::from_ref(&window), &planets, &[])
            .iter()
            .map(|r| r * r)
            .sum::<f64>();
        let candidate_loss = residuals(std::slice::from_ref(&window), &candidate, &[])
            .iter()
            .map(|r| r * r)
            .sum::<f64>();
        assert!(candidate_loss < initial_loss, "{candidate_loss} >= {initial_loss}");
    }
}
