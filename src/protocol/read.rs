use super::{Planet, Point, ServerConfig, ServerMessage};
use std::io::{self, Read};

/// Maximum combined temporary wire bytes and decoded points for one shot path.
pub const MAX_SHOT_PATH_ALLOC_BYTES: usize = 64 * 1024 * 1024;
/// Maximum combined temporary wire bytes and decoded records for one planet message.
pub const MAX_PLANET_ALLOC_BYTES: usize = 64 * 1024 * 1024;

#[inline]
pub fn read_exact_bytes<R: Read>(reader: &mut R, size: usize) -> io::Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(size)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    buf.resize(size, 0);
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

#[inline]
fn read_exact_array<R: Read, const N: usize>(reader: &mut R) -> io::Result<[u8; N]> {
    let mut buf = [0; N];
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

fn checked_record_bytes(count: usize, record_size: usize, max_count: usize) -> io::Result<usize> {
    if count > max_count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("record count {count} exceeds limit {max_count}"),
        ));
    }
    count.checked_mul(record_size).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "record byte size overflows usize",
        )
    })
}

fn checked_shot_path_bytes(count: usize) -> io::Result<usize> {
    let bytes_per_point = 8 + std::mem::size_of::<Point>();
    let max_count = MAX_SHOT_PATH_ALLOC_BYTES / bytes_per_point;
    checked_record_bytes(count, 8, max_count)
}

fn checked_planet_record_bytes(count: usize) -> io::Result<usize> {
    let bytes_per_planet = 32 + std::mem::size_of::<Planet>();
    let max_count = MAX_PLANET_ALLOC_BYTES / bytes_per_planet;
    checked_record_bytes(count, 32, max_count)
}

fn reserve_records<T>(count: usize) -> io::Result<Vec<T>> {
    let mut records = Vec::new();
    records
        .try_reserve_exact(count)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    Ok(records)
}

pub fn read_server_message<R: Read>(
    reader: &mut R,
    protocol_version: u32,
) -> io::Result<ServerMessage> {
    let hdr = read_exact_array::<_, 8>(reader)?;
    let msg_type = u32_le(&hdr[0..4]);
    let player_id = u32_le(&hdr[4..8]);
    match msg_type {
        1 => Ok(ServerMessage::OwnId(player_id)),
        2 => Ok(ServerMessage::PlayerLeave(player_id)),
        3 => {
            let b = read_exact_array::<_, 8>(reader)?;
            let x = f32_le(&b[0..4]) as f64;
            let y = f32_le(&b[4..8]) as f64;
            Ok(ServerMessage::PlayerPos {
                player_id,
                pos: Point::new(x, y),
            })
        }
        5 => {
            if protocol_version >= 10 {
                let b = read_exact_array::<_, 28>(reader)?;
                Ok(ServerMessage::ShotBegin {
                    player_id,
                    angle: f64_le(&b[0..8]),
                    speed: f64_le(&b[8..16]),
                    shot_id: Some(u64_le(&b[16..24])),
                    round_id: Some(u32_le(&b[24..28])),
                })
            } else {
                let b = read_exact_array::<_, 16>(reader)?;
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
                let b = read_exact_array::<_, 32>(reader)?;
                (
                    f64_le(&b[0..8]),
                    f64_le(&b[8..16]),
                    u32_le(&b[16..20]) as usize,
                    Some(u64_le(&b[20..28])),
                    Some(u32_le(&b[28..32])),
                )
            } else {
                let b = read_exact_array::<_, 20>(reader)?;
                (
                    f64_le(&b[0..8]),
                    f64_le(&b[8..16]),
                    u32_le(&b[16..20]) as usize,
                    None,
                    None,
                )
            };
            let _ = checked_shot_path_bytes(count)?;
            let mut path = reserve_records(count)?;
            for _ in 0..count {
                let chunk = read_exact_array::<_, 8>(reader)?;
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
            let b = read_exact_array::<_, 4>(reader)?;
            Ok(ServerMessage::GameMode(u32_le(&b[0..4])))
        }
        8 => {
            let b = read_exact_array::<_, 8>(reader)?;
            Ok(ServerMessage::OwnEnergy {
                player_id,
                energy: f64_le(&b[0..8]),
            })
        }
        9 => {
            let count = player_id as usize;
            let sz_b = read_exact_array::<_, 4>(reader)?;
            let record_size = u32_le(&sz_b[0..4]) as usize;
            if record_size != 32 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsupported planet record size: {record_size}"),
                ));
            }
            let _ = checked_planet_record_bytes(count)?;
            let mut planets = reserve_records(count)?;
            for _ in 0..count {
                let chunk = read_exact_array::<_, 32>(reader)?;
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
            let b = read_exact_array::<_, 4>(reader)?;
            Ok(ServerMessage::RoundId(u32_le(&b[0..4])))
        }
        13 => {
            let b = read_exact_array::<_, 52>(reader)?;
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

#[cfg(test)]
#[path = "read_tests.rs"]
mod tests;
