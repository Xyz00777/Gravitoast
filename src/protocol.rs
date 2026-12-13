//! Binary protocol structs, arena constants, and wire message parsing for NewtonWars.

use std::hash::{Hash, Hasher};
mod read;
pub use read::{f32_le, f64_le, read_exact_bytes, read_server_message, u32_le, u64_le};

pub const PROTOCOL_VERSION: u32 = 9;

pub const ARENA_AREA: f64 = 2_000_000.0;
pub const ARENA_ASPECT: f64 = 16.0 / 9.0;
/// `sqrt(2_000_000 * 16 / 9)`
pub const BATTLEFIELD_W: f64 = 1885.6180831641267;
/// `sqrt(2_000_000 * 9 / 16)`
pub const BATTLEFIELD_H: f64 = 1060.6601717798212;
pub const ARENA_MARGIN: f64 = 500.0;
pub const PLAYER_RADIUS: f64 = 4.0;
pub const PLAYER_RADIUS_SQ: f64 = 16.0;
pub const EARLY_HIT_RADIUS_SQ: f64 = 23.04; // 4.8 * 4.8
pub const ENERGY_RESERVE: f64 = 0.0;

#[inline]
pub fn canon_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn dist(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }

    #[inline]
    pub fn dist_sq(self, other: Self) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

impl PartialEq for Point {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x && self.y == other.y
    }
}

impl Eq for Point {}

impl Hash for Point {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        canon_f64_bits(self.x).hash(state);
        canon_f64_bits(self.y).hash(state);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Planet {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub mass: f64,
}

impl Planet {
    #[inline]
    pub const fn new(x: f64, y: f64, radius: f64, mass: f64) -> Self {
        Self { x, y, radius, mass }
    }
}

impl PartialEq for Planet {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.x == other.x
            && self.y == other.y
            && self.radius == other.radius
            && self.mass == other.mass
    }
}

impl Eq for Planet {}

impl Hash for Planet {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        canon_f64_bits(self.x).hash(state);
        canon_f64_bits(self.y).hash(state);
        canon_f64_bits(self.radius).hash(state);
        canon_f64_bits(self.mass).hash(state);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ServerConfig {
    pub battlefield_width: f64,
    pub battlefield_height: f64,
    pub player_radius: f64,
    pub margin: u32,
    pub segment_steps: u32,
    pub max_segments: u32,
    pub shot_slots: u32,
    pub planet_count: u32,
    pub debris_speed: f64,
}

impl ServerConfig {
    pub fn supports_exact_planning(&self) -> bool {
        (self.battlefield_width - BATTLEFIELD_W).abs() <= 1e-6
            && (self.battlefield_height - BATTLEFIELD_H).abs() <= 1e-6
            && self.player_radius == 4.0
            && self.margin == 500
            && self.segment_steps == 25
            && self.max_segments == 2000
            && self.shot_slots == 16
            && (1..=64).contains(&self.planet_count)
            && self.debris_speed.is_finite()
            && self.debris_speed >= 0.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ServerMessage {
    OwnId(u32),
    PlayerLeave(u32),
    PlayerPos {
        player_id: u32,
        pos: Point,
    },
    ShotBegin {
        player_id: u32,
        angle: f64,
        speed: f64,
        shot_id: Option<u64>,
        round_id: Option<u32>,
    },
    ShotFin {
        player_id: u32,
        angle: f64,
        speed: f64,
        shot_id: Option<u64>,
        round_id: Option<u32>,
        path: Vec<Point>,
    },
    GameMode(u32),
    OwnEnergy {
        player_id: u32,
        energy: f64,
    },
    Planets(Vec<Planet>),
    RoundId(u32),
    BotConfig(ServerConfig),
    Ignored,
}

#[inline]
pub fn angle_delta_deg(angle: f64, other: f64) -> f64 {
    (angle - other + 180.0).rem_euclid(360.0) - 180.0
}

#[inline]
pub fn wire_angle_4dp(angle: f64) -> f64 {
    let wrapped = angle.rem_euclid(360.0);
    let rounded = (wrapped * 10000.0).round() / 10000.0;
    if rounded >= 360.0 {
        0.0
    } else {
        rounded
    }
}

#[inline]
pub fn format_speed_value(speed: f64) -> (String, f64) {
    let text = if (speed - speed.round()).abs() < 1e-6 {
        format!("{}", speed.round() as i64)
    } else {
        format!("{speed:.2}")
    };
    let parsed = text.parse::<f64>().unwrap_or(speed);
    (text, parsed)
}
