use std::collections::HashMap;

use crate::protocol::Point;

use super::{AccelerationCell, ImpactCluster, RAW_SAMPLES_PER_CELL};

const SUBCELL_SIZE: f64 = 50.0;

pub(super) fn cell_residual_samples(
    cells: &HashMap<(i32, i32), AccelerationCell>,
    clusters: &[ImpactCluster],
    keys: &[(i32, i32)],
) -> Vec<(f64, f64, f64, f64)> {
    let mut samples = Vec::new();
    for key in keys {
        let cell = &cells[key];
        if cell.count < 2 || cell.cached_consistency < 0.55 {
            continue;
        }
        let (sx, sy, rax, ray) = residual(
            Point::new(cell.center_x, cell.center_y),
            Point::new(cell.mean_ax, cell.mean_ay),
            clusters,
        );
        if rax * rax + ray * ray >= 0.0064 {
            samples.push((sx, sy, rax, ray));
        }
    }
    samples
}

pub(super) fn subcell_residual_samples(
    cells: &HashMap<(i32, i32), AccelerationCell>,
    clusters: &[ImpactCluster],
) -> Vec<(f64, f64, f64, f64)> {
    let mut bins: HashMap<(i32, i32), (f64, f64, f64, f64, usize)> = HashMap::new();
    for cell in cells.values() {
        if cell.count < 2 {
            continue;
        }
        for &(x, y, ax, ay) in cell.raw.iter().take(RAW_SAMPLES_PER_CELL) {
            let (x, y, ax, ay) = residual(Point::new(x, y), Point::new(ax, ay), clusters);
            if ax * ax + ay * ay < 0.0064 {
                continue;
            }
            let key = (
                (x / SUBCELL_SIZE).floor() as i32,
                (y / SUBCELL_SIZE).floor() as i32,
            );
            let entry = bins.entry(key).or_default();
            entry.0 += x;
            entry.1 += y;
            entry.2 += ax;
            entry.3 += ay;
            entry.4 += 1;
        }
    }
    bins.into_values()
        .filter_map(|(x, y, ax, ay, count)| {
            (count >= 2).then(|| {
                let inv_count = 1.0 / count as f64;
                (x * inv_count, y * inv_count, ax * inv_count, ay * inv_count)
            })
        })
        .collect()
}

fn residual(
    position: Point,
    acceleration: Point,
    clusters: &[ImpactCluster],
) -> (f64, f64, f64, f64) {
    let (x, y) = (position.x, position.y);
    let (mut ax, mut ay) = (acceleration.x, acceleration.y);
    for cluster in clusters {
        let dx = cluster.center_x - x;
        let dy = cluster.center_y - y;
        let distance_sq = dx * dx + dy * dy;
        if distance_sq <= cluster.radius * cluster.radius * 0.90 {
            return (x, y, 0.0, 0.0);
        }
        let distance = distance_sq.max(cluster.radius * cluster.radius).sqrt();
        let force = cluster.mass / (distance * distance * distance);
        ax -= dx * force;
        ay -= dy * force;
    }
    (x, y, ax, ay)
}

#[cfg(test)]
mod tests {
    use super::{cell_residual_samples, subcell_residual_samples};
    use crate::gravity::AccelerationCell;
    use crate::protocol::Point;
    use std::collections::HashMap;

    #[test]
    fn subcell_evidence_preserves_opposite_sides_of_small_source() {
        // Given opposing source evidence that cancels inside one 100-unit cell.
        let mut cells = HashMap::new();
        let mut cell = AccelerationCell::default();
        for position in [
            Point::new(420.0, 490.0),
            Point::new(430.0, 490.0),
            Point::new(470.0, 490.0),
            Point::new(480.0, 490.0),
        ] {
            let dx = 450.0 - position.x;
            let distance_sq = dx * dx + 100.0;
            let force = 600.0 / (distance_sq * distance_sq.sqrt());
            cell.add(position, Point::new(dx * force, 10.0 * force), 1);
        }
        cells.insert((4, 9), cell);

        // When residual evidence is pooled at 50-unit resolution.
        let legacy_samples = cell_residual_samples(&cells, &[], &[(4, 9)]);
        let samples = subcell_residual_samples(&cells, &[]);

        // Then the coarse mean is rejected while both subcells retain inward residuals.
        assert!(legacy_samples.is_empty());
        assert_eq!(samples.len(), 2);
        assert!(samples.iter().all(|(x, _, ax, _)| (450.0 - x) * ax > 0.0));
    }
}
