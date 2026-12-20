//! Server-exact spawn band reproduction and grid-based spawn-zone classification.
//!
//! The server picks spawns uniformly from the region where planet potential is
//! inside a per-round `[pmin, pmax]` band and clear of planet surfaces. This
//! module reproduces that band from the broadcast planet list, samples the
//! eligible spawn pool, and ranks cells by spread and line of sight so callers
//! can distinguish reroll-worthy spawns from favourable ones.

use crate::gravity::{spawn_potential, PLANET_PLAYER_CLEARANCE, SPAWN_POTENTIAL_BAND};
use crate::json::JsonValue;
use crate::protocol::{Planet, Point, BATTLEFIELD_H, BATTLEFIELD_W};

pub const ZONE_GRID_STEP: f64 = 40.0;
pub const ZONE_TARGET_SAMPLE_LIMIT: usize = 96;
pub const ZONE_KILL_SELF_FRACTION: f64 = 0.25;
pub const ZONE_GOLDEN_FRACTION: f64 = 0.20;
const BAND_COLS: usize = 160;
const BAND_ROWS: usize = 120;
const BAND_OFFSET: f64 = 20.0;
const BAND_X_DIV: f64 = 120.0;
const BAND_Y_DIV: f64 = 80.0;
const BAND_MIN_POTENTIAL: f64 = 0.1;
const BAND_MEAN_SCALE: f64 = 0.9;
const LOS_PADDING: f64 = 2.0;
const QUERY_FALLBACK_CELLS: isize = 2;
const QUERY_FALLBACK_DISTANCE_CELLS: f64 = 2.5;
const EPS: f64 = 1e-9;

/// Server spawn-potential window for one round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnBand {
    pub pmin: f64,
    pub pmax: f64,
}

impl SpawnBand {
    /// Reproduce `potentialEvaluation` from the server's sentinel cell grid.
    pub fn from_server_grid(planets: &[Planet]) -> Option<Self> {
        if planets.is_empty() {
            return None;
        }
        let geometry = planet_tuples(planets);
        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..BAND_COLS {
            let x = (i as f64 - BAND_OFFSET) * BATTLEFIELD_W / BAND_X_DIV;
            for j in 0..BAND_ROWS {
                let y = (j as f64 - BAND_OFFSET) * BATTLEFIELD_H / BAND_Y_DIV;
                let potential = spawn_potential(&geometry, Point::new(x, y));
                if potential > BAND_MIN_POTENTIAL {
                    sum += potential;
                    count += 1;
                }
            }
        }
        if count == 0 || !sum.is_finite() {
            return None;
        }
        let pmin = BAND_MEAN_SCALE * sum / count as f64;
        pmin.is_finite().then_some(Self {
            pmin,
            pmax: pmin + SPAWN_POTENTIAL_BAND,
        })
    }

    #[inline]
    pub fn contains(self, potential: f64) -> bool {
        potential >= self.pmin && potential <= self.pmax
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpawnZone {
    KillSelf,
    Okay,
    Golden,
}

impl SpawnZone {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KillSelf => "kill_self",
            Self::Okay => "okay",
            Self::Golden => "golden",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneQuality {
    pub zone: SpawnZone,
    pub score: f64,
    pub mean_distance: f64,
    pub visibility: f64,
    pub potential: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnZoneCell {
    pub in_spawn_band: bool,
    pub clear_of_planets: bool,
    pub quality: Option<ZoneQuality>,
}

/// Query result for a point, mapped to its grid cell or nearest eligible cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpawnZoneHit {
    pub zone: SpawnZone,
    pub score: f64,
    pub mean_distance: f64,
    pub visibility: f64,
    pub potential: f64,
    pub cell_center: Point,
    pub distance_to_cell_center: f64,
}

impl SpawnZoneHit {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            (
                "zone".to_string(),
                JsonValue::Str(self.zone.as_str().to_string()),
            ),
            ("score".to_string(), JsonValue::Float(self.score)),
            (
                "mean_distance".to_string(),
                JsonValue::Float(self.mean_distance),
            ),
            ("visibility".to_string(), JsonValue::Float(self.visibility)),
            ("potential".to_string(), JsonValue::Float(self.potential)),
            (
                "cell_center".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Float(self.cell_center.x),
                    JsonValue::Float(self.cell_center.y),
                ]),
            ),
            (
                "cell_distance".to_string(),
                JsonValue::Float(self.distance_to_cell_center),
            ),
        ])
    }
}

/// Rasterized spawn-zone map for one planet configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct SpawnZoneMap {
    pub band: SpawnBand,
    pub step: f64,
    pub cols: usize,
    pub rows: usize,
    pub cells: Vec<SpawnZoneCell>,
    pub eligible_cells: usize,
    pub kill_self_cells: usize,
    pub okay_cells: usize,
    pub golden_cells: usize,
    pub target_samples: usize,
    pub mean_score: f64,
    pub min_score: f64,
    pub max_score: f64,
    pub kill_self_max_score: Option<f64>,
    pub golden_min_score: Option<f64>,
}

impl SpawnZoneMap {
    pub fn build(planets: &[Planet]) -> Option<Self> {
        let band = SpawnBand::from_server_grid(planets)?;
        let geometry = planet_tuples(planets);
        let step = ZONE_GRID_STEP;
        let cols = (BATTLEFIELD_W / step).floor() as usize;
        let rows = (BATTLEFIELD_H / step).floor() as usize;
        if cols == 0 || rows == 0 {
            return None;
        }
        let mut cells = Vec::with_capacity(cols * rows);
        let mut eligible: Vec<(usize, Point, f64)> = Vec::new();
        for row in 0..rows {
            for col in 0..cols {
                let center = grid_center(col, row, step);
                let potential = spawn_potential(&geometry, center);
                let in_spawn_band = band.contains(potential);
                let clear_of_planets = planets.iter().all(|p| {
                    center.dist(Point::new(p.x, p.y)) > p.radius + PLANET_PLAYER_CLEARANCE
                });
                let idx = cells.len();
                cells.push(SpawnZoneCell {
                    in_spawn_band,
                    clear_of_planets,
                    quality: None,
                });
                if in_spawn_band && clear_of_planets {
                    eligible.push((idx, center, potential));
                }
            }
        }
        let mut map = Self {
            band,
            step,
            cols,
            rows,
            cells,
            eligible_cells: 0,
            kill_self_cells: 0,
            okay_cells: 0,
            golden_cells: 0,
            target_samples: 0,
            mean_score: 0.0,
            min_score: 0.0,
            max_score: 0.0,
            kill_self_max_score: None,
            golden_min_score: None,
        };
        if eligible.is_empty() {
            return Some(map);
        }
        let sample_indices = sample_target_indices(eligible.len());
        let targets: Vec<Point> = sample_indices.iter().map(|&idx| eligible[idx].1).collect();
        let components: Vec<(f64, f64)> = eligible
            .iter()
            .map(|(_, center, _)| quality_components(*center, &targets, planets))
            .collect();
        let mean_distance: f64 =
            components.iter().map(|c| c.0).sum::<f64>() / components.len() as f64;
        let mean_visibility: f64 =
            components.iter().map(|c| c.1).sum::<f64>() / components.len() as f64;
        let scores: Vec<f64> = components
            .iter()
            .map(|&(distance, visibility)| {
                ratio(mean_distance, distance) * ratio(visibility, mean_visibility)
            })
            .collect();
        let mut order: Vec<usize> = (0..eligible.len()).collect();
        order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));
        let (kill_count, golden_count) = zone_counts(eligible.len());
        let mut zones = vec![SpawnZone::Okay; eligible.len()];
        for &idx in order.iter().take(kill_count) {
            zones[idx] = SpawnZone::KillSelf;
        }
        for &idx in order.iter().skip(eligible.len() - golden_count) {
            zones[idx] = SpawnZone::Golden;
        }
        map.target_samples = targets.len();
        map.eligible_cells = eligible.len();
        map.kill_self_cells = kill_count;
        map.golden_cells = golden_count;
        map.okay_cells = eligible.len() - kill_count - golden_count;
        map.kill_self_max_score = kill_count.checked_sub(1).map(|idx| scores[order[idx]]);
        map.golden_min_score =
            (golden_count > 0).then(|| scores[order[eligible.len() - golden_count]]);
        map.min_score = scores[order[0]];
        map.max_score = scores[order[eligible.len() - 1]];
        map.mean_score = scores.iter().sum::<f64>() / scores.len() as f64;
        for (eligible_idx, (cell_idx, _, potential)) in eligible.into_iter().enumerate() {
            let (distance, visibility) = components[eligible_idx];
            map.cells[cell_idx].quality = Some(ZoneQuality {
                zone: zones[eligible_idx],
                score: scores[eligible_idx],
                mean_distance: distance,
                visibility,
                potential,
            });
        }
        Some(map)
    }

    pub fn cell_center(&self, col: usize, row: usize) -> Point {
        grid_center(col, row, self.step)
    }

    /// Classify the nearest eligible cell to `point` within a small fallback radius.
    pub fn classify_point(&self, point: Point) -> Option<SpawnZoneHit> {
        if !point.is_finite()
            || point.x < 0.0
            || point.y < 0.0
            || point.x > BATTLEFIELD_W
            || point.y > BATTLEFIELD_H
        {
            return None;
        }
        let base_col = (point.x / self.step).floor() as isize;
        let base_row = (point.y / self.step).floor() as isize;
        let direct = self.cell_quality(base_col, base_row);
        if let Some((quality, center)) = direct {
            return Some(hit_from_cell(quality, center, point));
        }
        let max_distance = self.step * QUERY_FALLBACK_DISTANCE_CELLS;
        let mut best: Option<(f64, Point, ZoneQuality)> = None;
        for dr in -QUERY_FALLBACK_CELLS..=QUERY_FALLBACK_CELLS {
            for dc in -QUERY_FALLBACK_CELLS..=QUERY_FALLBACK_CELLS {
                let col = base_col + dc;
                let row = base_row + dr;
                let Some((quality, center)) = self.cell_quality(col, row) else {
                    continue;
                };
                let distance = point.dist(center);
                if distance > max_distance {
                    continue;
                }
                if best.is_none_or(|(best_distance, _, _)| distance < best_distance) {
                    best = Some((distance, center, quality));
                }
            }
        }
        best.map(|(_, center, quality)| hit_from_cell(quality, center, point))
    }

    fn cell_quality(&self, col: isize, row: isize) -> Option<(ZoneQuality, Point)> {
        if col < 0 || row < 0 || col >= self.cols as isize || row >= self.rows as isize {
            return None;
        }
        let col = col as usize;
        let row = row as usize;
        self.cells[row * self.cols + col]
            .quality
            .map(|quality| (quality, grid_center(col, row, self.step)))
    }

    pub fn to_json(&self) -> JsonValue {
        let fraction = |count: usize| {
            if self.eligible_cells == 0 {
                0.0
            } else {
                count as f64 / self.eligible_cells as f64
            }
        };
        JsonValue::Object(vec![
            ("pmin".to_string(), JsonValue::Float(self.band.pmin)),
            ("pmax".to_string(), JsonValue::Float(self.band.pmax)),
            ("grid_step".to_string(), JsonValue::Float(self.step)),
            ("cols".to_string(), JsonValue::Int(self.cols as i64)),
            ("rows".to_string(), JsonValue::Int(self.rows as i64)),
            (
                "eligible_cells".to_string(),
                JsonValue::Int(self.eligible_cells as i64),
            ),
            (
                "kill_self_cells".to_string(),
                JsonValue::Int(self.kill_self_cells as i64),
            ),
            (
                "okay_cells".to_string(),
                JsonValue::Int(self.okay_cells as i64),
            ),
            (
                "golden_cells".to_string(),
                JsonValue::Int(self.golden_cells as i64),
            ),
            (
                "target_samples".to_string(),
                JsonValue::Int(self.target_samples as i64),
            ),
            ("mean_score".to_string(), JsonValue::Float(self.mean_score)),
            ("min_score".to_string(), JsonValue::Float(self.min_score)),
            ("max_score".to_string(), JsonValue::Float(self.max_score)),
            (
                "kill_self_max_score".to_string(),
                self.kill_self_max_score
                    .map(JsonValue::Float)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "golden_min_score".to_string(),
                self.golden_min_score
                    .map(JsonValue::Float)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "kill_self_area_fraction".to_string(),
                JsonValue::Float(fraction(self.kill_self_cells)),
            ),
            (
                "golden_area_fraction".to_string(),
                JsonValue::Float(fraction(self.golden_cells)),
            ),
        ])
    }
}

fn planet_tuples(planets: &[Planet]) -> Vec<(f64, f64, f64, f64)> {
    planets
        .iter()
        .map(|p| (p.x, p.y, p.radius, p.mass))
        .collect()
}

fn grid_center(col: usize, row: usize, step: f64) -> Point {
    Point::new((col as f64 + 0.5) * step, (row as f64 + 0.5) * step)
}

fn sample_target_indices(len: usize) -> Vec<usize> {
    let limit = ZONE_TARGET_SAMPLE_LIMIT.min(len);
    if len <= ZONE_TARGET_SAMPLE_LIMIT {
        return (0..len).collect();
    }
    if limit <= 1 {
        return vec![0];
    }
    (0..limit)
        .map(|sample| sample * (len - 1) / (limit - 1))
        .collect()
}

fn quality_components(center: Point, targets: &[Point], planets: &[Planet]) -> (f64, f64) {
    if targets.is_empty() {
        return (0.0, 0.0);
    }
    let mut distance_sum = 0.0;
    let mut visible = 0usize;
    for &target in targets {
        distance_sum += center.dist(target);
        if segment_clear(center, target, planets) {
            visible += 1;
        }
    }
    (
        distance_sum / targets.len() as f64,
        visible as f64 / targets.len() as f64,
    )
}

fn segment_clear(a: Point, b: Point, planets: &[Planet]) -> bool {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    for planet in planets {
        let t = if len_sq > 1e-12 {
            (((planet.x - a.x) * dx + (planet.y - a.y) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = Point::new(a.x + t * dx, a.y + t * dy);
        if closest.dist(Point::new(planet.x, planet.y)) <= planet.radius + LOS_PADDING {
            return false;
        }
    }
    true
}

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if numerator.is_finite() && denominator.is_finite() && numerator > EPS && denominator > EPS {
        numerator / denominator
    } else {
        1.0
    }
}

fn zone_counts(eligible: usize) -> (usize, usize) {
    if eligible < 3 {
        return (0, 0);
    }
    let kill = ((eligible as f64 * ZONE_KILL_SELF_FRACTION).round() as usize)
        .max(1)
        .min(eligible - 2);
    let golden = ((eligible as f64 * ZONE_GOLDEN_FRACTION).round() as usize)
        .max(1)
        .min(eligible - 1 - kill);
    (kill, golden)
}

fn hit_from_cell(quality: ZoneQuality, center: Point, point: Point) -> SpawnZoneHit {
    SpawnZoneHit {
        zone: quality.zone,
        score: quality.score,
        mean_distance: quality.mean_distance,
        visibility: quality.visibility,
        potential: quality.potential,
        cell_center: center,
        distance_to_cell_center: point.dist(center),
    }
}
