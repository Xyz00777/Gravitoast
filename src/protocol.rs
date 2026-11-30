//! Binary protocol structs, arena constants, and wire message parsing for NewtonWars.

use std::hash::{Hash, Hasher};
use std::io::{self, Read};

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
pub fn read_exact_bytes<R: Read>(reader: &mut R, size: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; size];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

#[inline]
pub fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
pub fn u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
pub fn f32_le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
pub fn f64_le(b: &[u8]) -> f64 {
    f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub fn read_server_message<R: Read>(
    reader: &mut R,
    protocol_version: u32,
) -> io::Result<ServerMessage> {
    let hdr = read_exact_bytes(reader, 8)?;
    let msg_type = u32_le(&hdr[0..4]);
    let player_id = u32_le(&hdr[4..8]);
    match msg_type {
        1 => Ok(ServerMessage::OwnId(player_id)),
        2 => Ok(ServerMessage::PlayerLeave(player_id)),
        3 => {
            let b = read_exact_bytes(reader, 8)?;
            let x = f32_le(&b[0..4]) as f64;
            let y = f32_le(&b[4..8]) as f64;
            Ok(ServerMessage::PlayerPos {
                player_id,
                pos: Point::new(x, y),
            })
        }
        5 => {
            if protocol_version >= 10 {
                let b = read_exact_bytes(reader, 28)?;
                Ok(ServerMessage::ShotBegin {
                    player_id,
                    angle: f64_le(&b[0..8]),
                    speed: f64_le(&b[8..16]),
                    shot_id: Some(u64_le(&b[16..24])),
                    round_id: Some(u32_le(&b[24..28])),
                })
            } else {
                let b = read_exact_bytes(reader, 16)?;
                Ok(ServerMessage::ShotBegin {
                    player_id,
                    angle: f64_le(&b[0..8]),
                    speed: f64_le(&b[8..16]),
                    shot_id: None,
                    round_id: None,
                })
            }
        }
        6 => {
            let (angle, speed, count, shot_id, round_id) = if protocol_version >= 10 {
                let b = read_exact_bytes(reader, 32)?;
                (
                    f64_le(&b[0..8]),
                    f64_le(&b[8..16]),
                    u32_le(&b[16..20]) as usize,
                    Some(u64_le(&b[20..28])),
                    Some(u32_le(&b[28..32])),
                )
            } else {
                let b = read_exact_bytes(reader, 20)?;
                (
                    f64_le(&b[0..8]),
                    f64_le(&b[8..16]),
                    u32_le(&b[16..20]) as usize,
                    None,
                    None,
                )
            };
            let raw = read_exact_bytes(reader, count * 8)?;
            let mut path = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(8) {
                path.push(Point::new(
                    f32_le(&chunk[0..4]) as f64,
                    f32_le(&chunk[4..8]) as f64,
                ));
            }
            Ok(ServerMessage::ShotFin {
                player_id,
                angle,
                speed,
                shot_id,
                round_id,
                path,
            })
        }
        7 => {
            let b = read_exact_bytes(reader, 4)?;
            Ok(ServerMessage::GameMode(u32_le(&b[0..4])))
        }
        8 => {
            let b = read_exact_bytes(reader, 8)?;
            Ok(ServerMessage::OwnEnergy {
                player_id,
                energy: f64_le(&b[0..8]),
            })
        }
        9 => {
            let count = player_id as usize;
            let sz_b = read_exact_bytes(reader, 4)?;
            let record_size = u32_le(&sz_b[0..4]) as usize;
            if record_size != 32 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported planet record size: {record_size}"),
                ));
            }
            let raw = read_exact_bytes(reader, count * 32)?;
            let mut planets = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(32) {
                planets.push(Planet::new(
                    f64_le(&chunk[0..8]),
                    f64_le(&chunk[8..16]),
                    f64_le(&chunk[16..24]),
                    f64_le(&chunk[24..32]),
                ));
            }
            Ok(ServerMessage::Planets(planets))
        }
        12 => {
            let b = read_exact_bytes(reader, 4)?;
            Ok(ServerMessage::RoundId(u32_le(&b[0..4])))
        }
        13 => {
            let b = read_exact_bytes(reader, 52)?;
            Ok(ServerMessage::BotConfig(ServerConfig {
                battlefield_width: f64_le(&b[0..8]),
                battlefield_height: f64_le(&b[8..16]),
                player_radius: f64_le(&b[16..24]),
                margin: u32_le(&b[24..28]),
                segment_steps: u32_le(&b[28..32]),
                max_segments: u32_le(&b[32..36]),
                shot_slots: u32_le(&b[36..40]),
                planet_count: u32_le(&b[40..44]),
                debris_speed: f64_le(&b[44..52]),
            }))
        }
        168632382 | 1701736294 | 0x0A0D223E | 73790 | 1634300500 => Ok(ServerMessage::Ignored),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown server message type {other}"),
        )),
    }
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
