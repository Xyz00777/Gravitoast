#[cfg(test)]
mod tests {
    use super::{AdaptiveTiles, Observation, MAX_ACTIVE_TILES};

    fn observation(x: f64, y: f64, dx: f64, dy: f64, shot: u64) -> Observation {
        Observation { x, y, dx, dy, shot }
    }

    fn supported_samples() -> Vec<Observation> {
        vec![
            observation(-498.0, -498.0, 2.0, -1.0, 1),
            observation(-496.0, -496.0, 2.0, -1.0, 2),
            observation(-492.0, -492.0, 2.0, -1.0, 3),
            observation(-482.0, -482.0, 2.0, -1.0, 4),
        ]
    }

    #[test]
    fn empty_and_single_shot_fall_back_to_zero() {
        let empty = AdaptiveTiles::build(&[]);
        let single = AdaptiveTiles::build(&[
            observation(-490.0, -490.0, 9.0, 4.0, 1),
            observation(-488.0, -488.0, 9.0, 4.0, 1),
        ]);

        assert_eq!(empty.correction(-490.0, -490.0), (0.0, 0.0));
        assert_eq!(single.correction(-490.0, -490.0), (0.0, 0.0));
    }

    #[test]
    fn disabled_tiles_have_no_lookup_allocation() {
        let empty = AdaptiveTiles::empty();
        assert!(empty.lookup.is_none());
        assert_eq!(empty.correction(12.0, 34.0), (0.0, 0.0));
    }

    #[test]
    fn supported_region_predicts_held_out_residual() {
        let tiles = AdaptiveTiles::build(&supported_samples());
        let (dx, dy) = tiles.correction(-490.0, -490.0);

        assert!(dx > 0.5, "expected positive x residual, got {dx}");
        assert!(dy < -0.25, "expected negative y residual, got {dy}");
    }

    #[test]
    fn correction_fades_continuously_at_tile_boundary() {
        let tiles = AdaptiveTiles::build(&supported_samples());
        let left = tiles.correction(-460.1, -490.0).0;
        let right = tiles.correction(-459.9, -490.0).0;

        assert!(
            (left - right).abs() < 0.1,
            "boundary jump: {left} vs {right}"
        );
    }

    #[test]
    fn unrelated_tiles_and_repeated_shot_ids_do_not_qualify() {
        let isolated = [
            observation(-498.0, -498.0, 3.0, 1.0, 1),
            observation(-458.0, -498.0, 3.0, 1.0, 2),
            observation(-418.0, -498.0, 3.0, 1.0, 3),
        ];
        let repeated = [
            observation(-498.0, -498.0, 3.0, 1.0, 7),
            observation(-492.0, -492.0, 3.0, 1.0, 7),
            observation(-488.0, -488.0, 3.0, 1.0, 7),
        ];
        let clumped = [
            observation(-498.0, -498.0, 3.0, 1.0, 10),
            observation(-497.0, -497.0, 3.0, 1.0, 11),
            observation(-496.0, -496.0, 3.0, 1.0, 12),
        ];
        let isolated_tiles = AdaptiveTiles::build(&isolated);
        let repeated_tiles = AdaptiveTiles::build(&repeated);
        let clumped_tiles = AdaptiveTiles::build(&clumped);

        assert_eq!(isolated_tiles.active_tile_count(), 0);
        assert_eq!(repeated_tiles.active_tile_count(), 0);
        assert_eq!(clumped_tiles.active_tile_count(), 0);
    }

    #[test]
    fn interpolation_is_continuous_across_node_boundaries() {
        let tiles = AdaptiveTiles::build(&[
            observation(-498.0, -498.0, 0.0, 0.0, 1),
            observation(-496.0, -496.0, 4.0, 4.0, 2),
            observation(-492.0, -492.0, 8.0, 8.0, 3),
        ]);
        let left = tiles.correction(-490.0001, -490.0).0;
        let right = tiles.correction(-489.9999, -490.0).0;

        assert!((left - right).abs() < 0.001, "node jump: {left} vs {right}");
    }

    #[test]
    fn malformed_samples_and_queries_never_produce_nonfinite_correction() {
        let mut samples = supported_samples();
        samples.push(observation(f64::NAN, 1.0, 8.0, 8.0, 5));
        samples.push(observation(1000.0, 1000.0, f64::INFINITY, 8.0, 6));
        let tiles = AdaptiveTiles::build(&samples);
        let (dx, dy) = tiles.correction(f64::NAN, f64::INFINITY);

        assert_eq!((dx, dy), (0.0, 0.0));
    }

    #[test]
    fn tile_cap_selects_256_qualified_tiles_in_order_independent_of_samples() {
        let mut samples = Vec::new();
        for tile in 0..(73 * 52) {
            let x = -500.0 + f64::from(tile % 73) * 40.0;
            let y = -500.0 + f64::from(tile / 73) * 40.0;
            samples.push(observation(x + 2.0, y + 2.0, 1.0, -1.0, 1));
            samples.push(observation(x + 4.0, y + 4.0, 2.0, -2.0, 2));
            samples.push(observation(x + 8.0, y + 8.0, 3.0, -3.0, 3));
        }
        let first = AdaptiveTiles::build(&samples);
        samples.reverse();
        let shuffled = AdaptiveTiles::build(&samples);

        assert_eq!(first.active_tile_count(), MAX_ACTIVE_TILES);
        assert_eq!(first, shuffled);
    }
}
use std::collections::BTreeMap;

const TILE_SIZE: f64 = 40.0;
const TILE_ORIGIN: f64 = -500.0;
const TILE_WIDTH: usize = 73;
const TILE_HEIGHT: usize = 52;
const LOOKUP_SIZE: usize = TILE_WIDTH * TILE_HEIGHT;
const NODES_PER_AXIS: usize = 4;
const NODE_COUNT: usize = NODES_PER_AXIS * NODES_PER_AXIS;
const NODE_SPACING: f64 = TILE_SIZE / NODES_PER_AXIS as f64;
const MAX_ACTIVE_TILES: usize = 256;
const MIN_SHOTS: usize = 3;
const MIN_LOCAL_SPREAD: f64 = 8.0;
const OUTER_FADE: f64 = NODE_SPACING * 0.5;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Node {
    dx: f64,
    dy: f64,
    samples: usize,
}

impl Node {
    const EMPTY: Self = Self {
        dx: 0.0,
        dy: 0.0,
        samples: 0,
    };

    fn add(&mut self, dx: f64, dy: f64) {
        let Some(next_samples) = self.samples.checked_add(1) else {
            return;
        };
        let weight = 1.0 / next_samples as f64;
        self.dx = self.dx * (1.0 - weight) + dx * weight;
        self.dy = self.dy * (1.0 - weight) + dy * weight;
        self.samples = next_samples;
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Tile {
    x: usize,
    y: usize,
    nodes: [Node; NODE_COUNT],
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Observation {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) dx: f64,
    pub(crate) dy: f64,
    pub(crate) shot: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AdaptiveTiles {
    lookup: Option<Box<[u16; LOOKUP_SIZE]>>,
    tiles: Vec<Tile>,
}

impl AdaptiveTiles {
    pub(crate) fn empty() -> Self {
        Self {
            lookup: None,
            tiles: Vec::new(),
        }
    }

    pub(crate) fn build(observations: &[Observation]) -> Self {
        let mut grouped: BTreeMap<usize, Vec<Observation>> = BTreeMap::new();
        let mut ordered: Vec<Observation> = observations
            .iter()
            .copied()
            .filter(valid_observation)
            .filter(|observation| tile_coordinates(observation.x, observation.y).is_some())
            .collect();
        ordered.sort_by(|left, right| {
            let left_tile = tile_coordinates(left.x, left.y).map(tile_index);
            let right_tile = tile_coordinates(right.x, right.y).map(tile_index);
            left_tile
                .cmp(&right_tile)
                .then_with(|| left.shot.cmp(&right.shot))
                .then_with(|| left.x.total_cmp(&right.x))
                .then_with(|| left.y.total_cmp(&right.y))
                .then_with(|| left.dx.total_cmp(&right.dx))
                .then_with(|| left.dy.total_cmp(&right.dy))
        });
        for observation in ordered {
            if let Some((tile_x, tile_y)) = tile_coordinates(observation.x, observation.y) {
                grouped
                    .entry(tile_index((tile_x, tile_y)))
                    .or_default()
                    .push(observation);
            }
        }

        let mut tiles = Vec::with_capacity(MAX_ACTIVE_TILES);
        for (index, samples) in grouped {
            if !qualifies(&samples) || tiles.len() == MAX_ACTIVE_TILES {
                continue;
            }
            let x = index % TILE_WIDTH;
            let y = index / TILE_WIDTH;
            let mut tile = Tile {
                x,
                y,
                nodes: [Node::EMPTY; NODE_COUNT],
            };
            for sample in samples {
                let local_x = sample.x - tile_left(x);
                let local_y = sample.y - tile_left(y);
                let node_x = nearest_node(local_x);
                let node_y = nearest_node(local_y);
                tile.nodes[node_y * NODES_PER_AXIS + node_x].add(sample.dx, sample.dy);
            }
            tiles.push(tile);
        }

        let mut lookup = Box::new([u16::MAX; LOOKUP_SIZE]);
        for (slot, tile) in tiles.iter().enumerate() {
            lookup[tile_index((tile.x, tile.y))] = slot as u16;
        }
        Self {
            lookup: Some(lookup),
            tiles,
        }
    }

    pub(crate) fn correction(&self, x: f64, y: f64) -> (f64, f64) {
        let Some(lookup) = self.lookup.as_deref() else {
            return (0.0, 0.0);
        };
        let Some((tile_x, tile_y)) = tile_coordinates(x, y) else {
            return (0.0, 0.0);
        };
        let slot = lookup[tile_index((tile_x, tile_y))];
        if slot == u16::MAX {
            return (0.0, 0.0);
        }
        let tile = &self.tiles[usize::from(slot)];
        let local_x = x - tile_left(tile_x);
        let local_y = y - tile_left(tile_y);
        let (dx, dy) = interpolate(tile, local_x, local_y);
        let fade_x = (local_x.min(TILE_SIZE - local_x) / OUTER_FADE).clamp(0.0, 1.0);
        let fade_y = (local_y.min(TILE_SIZE - local_y) / OUTER_FADE).clamp(0.0, 1.0);
        let fade = fade_x.min(fade_y);
        let result = (dx * fade, dy * fade);
        if result.0.is_finite() && result.1.is_finite() {
            result
        } else {
            (0.0, 0.0)
        }
    }

    pub(crate) fn active_bounds(&self) -> Vec<(f64, f64, f64)> {
        self.tiles
            .iter()
            .map(|tile| (tile_left(tile.x), tile_left(tile.y), TILE_SIZE))
            .collect()
    }

    pub(crate) fn active_metadata(&self) -> Vec<(f64, f64, f64, f64, f64)> {
        self.tiles
            .iter()
            .map(|tile| {
                (
                    tile_left(tile.x),
                    tile_left(tile.y),
                    TILE_SIZE,
                    NODE_SPACING,
                    NODE_SPACING * 0.5,
                )
            })
            .collect()
    }

    #[cfg(test)]
    fn active_tile_count(&self) -> usize {
        self.tiles.len()
    }
}

fn valid_observation(observation: &Observation) -> bool {
    observation.x.is_finite()
        && observation.y.is_finite()
        && observation.dx.is_finite()
        && observation.dy.is_finite()
}

fn tile_coordinates(x: f64, y: f64) -> Option<(usize, usize)> {
    let max_x = TILE_ORIGIN + TILE_WIDTH as f64 * TILE_SIZE;
    let max_y = TILE_ORIGIN + TILE_HEIGHT as f64 * TILE_SIZE;
    if !x.is_finite()
        || !y.is_finite()
        || !(TILE_ORIGIN..max_x).contains(&x)
        || !(TILE_ORIGIN..max_y).contains(&y)
    {
        return None;
    }
    Some((
        ((x - TILE_ORIGIN) / TILE_SIZE) as usize,
        ((y - TILE_ORIGIN) / TILE_SIZE) as usize,
    ))
}

fn tile_index((x, y): (usize, usize)) -> usize {
    y * TILE_WIDTH + x
}

fn tile_left(index: usize) -> f64 {
    TILE_ORIGIN + index as f64 * TILE_SIZE
}

fn nearest_node(local: f64) -> usize {
    (((local - NODE_SPACING * 0.5) / NODE_SPACING).round() as isize)
        .clamp(0, NODES_PER_AXIS as isize - 1) as usize
}

fn qualifies(samples: &[Observation]) -> bool {
    let mut shots = Vec::with_capacity(MIN_SHOTS);
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for sample in samples {
        if !shots.contains(&sample.shot) && shots.len() < MIN_SHOTS {
            shots.push(sample.shot);
        }
        min_x = min_x.min(sample.x);
        max_x = max_x.max(sample.x);
        min_y = min_y.min(sample.y);
        max_y = max_y.max(sample.y);
    }
    shots.len() >= MIN_SHOTS && (max_x - min_x).hypot(max_y - min_y) >= MIN_LOCAL_SPREAD
}

fn interpolate(tile: &Tile, local_x: f64, local_y: f64) -> (f64, f64) {
    let grid_x = (local_x - NODE_SPACING * 0.5) / NODE_SPACING;
    let grid_y = (local_y - NODE_SPACING * 0.5) / NODE_SPACING;
    let x0 = grid_x.floor() as isize;
    let y0 = grid_y.floor() as isize;
    let tx = grid_x - x0 as f64;
    let ty = grid_y - y0 as f64;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for (offset_y, weight_y) in [(0, 1.0 - ty), (1, ty)] {
        for (offset_x, weight_x) in [(0, 1.0 - tx), (1, tx)] {
            let node_x = x0 + offset_x;
            let node_y = y0 + offset_y;
            if (0..NODES_PER_AXIS as isize).contains(&node_x)
                && (0..NODES_PER_AXIS as isize).contains(&node_y)
            {
                let weight = weight_x * weight_y;
                let node = tile.nodes[node_y as usize * NODES_PER_AXIS + node_x as usize];
                if node.samples > 0 {
                    dx += node.dx * weight;
                    dy += node.dy * weight;
                }
            }
        }
    }
    (dx, dy)
}
