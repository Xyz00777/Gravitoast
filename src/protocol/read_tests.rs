use super::{
    checked_planet_record_bytes, checked_record_bytes, checked_shot_path_bytes,
    read_server_message, ServerMessage,
};
use std::io::{self, Read};

struct Fragmented<'a> {
    remaining: &'a [u8],
}

impl Read for Fragmented<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let copied = buffer.len().min(self.remaining.len()).min(3);
        buffer[..copied].copy_from_slice(&self.remaining[..copied]);
        self.remaining = &self.remaining[copied..];
        Ok(copied)
    }
}

fn message_header(message_type: u32, player_id: u32) -> Vec<u8> {
    [message_type.to_le_bytes(), player_id.to_le_bytes()].concat()
}

#[test]
fn record_size_arithmetic_accepts_stock_limits_and_checked_custom_sizes() {
    // Given stock and custom-server record sizes, When calculating byte sizes,
    // Then valid sizes fit and multiplication overflow is checked.
    assert_eq!(
        checked_record_bytes(2_000, 8, 2_000).expect("stock path fits"),
        16_000
    );
    assert_eq!(
        checked_record_bytes(64, 32, 64).expect("stock planets fit"),
        2_048
    );
    assert_eq!(
        checked_record_bytes(2_001, 8, usize::MAX).expect("custom path fits"),
        16_008
    );
    assert_eq!(
        checked_record_bytes(65, 32, 64).map_err(|error| error.kind()),
        Err(io::ErrorKind::InvalidData)
    );
}

#[test]
fn record_size_arithmetic_rejects_overflow() {
    // Given a count and record size that overflow usize, When checked,
    // Then the computation returns InvalidData without allocating.
    assert_eq!(
        checked_record_bytes(usize::MAX, 2, usize::MAX).map_err(|error| error.kind()),
        Err(io::ErrorKind::InvalidData)
    );
}

#[test]
fn shot_path_budget_accepts_exact_limit_and_rejects_next_record() {
    // Given a decoded path allocation budget, When checking its boundaries,
    // Then the exact limit is accepted and one additional point is rejected.
    let bytes_per_point = 8 + std::mem::size_of::<super::Point>();
    let max_points = super::MAX_SHOT_PATH_ALLOC_BYTES / bytes_per_point;
    assert_eq!(
        checked_shot_path_bytes(max_points).expect("budget boundary fits"),
        max_points * 8
    );
    assert_eq!(
        checked_shot_path_bytes(max_points + 1).map_err(|error| error.kind()),
        Err(io::ErrorKind::InvalidData)
    );
}

#[test]
fn planet_budget_accepts_exact_limit_and_rejects_next_record() {
    // Given a decoded planet allocation budget, When checking its boundaries,
    // Then the exact limit is accepted and one additional record is rejected.
    let bytes_per_planet = 32 + std::mem::size_of::<super::Planet>();
    let max_planets = super::MAX_PLANET_ALLOC_BYTES / bytes_per_planet;
    assert_eq!(
        checked_planet_record_bytes(max_planets).expect("budget boundary fits"),
        max_planets * 32
    );
    assert_eq!(
        checked_planet_record_bytes(max_planets + 1).map_err(|error| error.kind()),
        Err(io::ErrorKind::InvalidData)
    );
}

#[test]
fn fragmented_stock_shot_path_is_accepted() {
    // Given an ordinary valid shot-fin message delivered in small reads,
    // When parsed, Then its stock path points and coordinates are preserved.
    let mut bytes = message_header(6, 7);
    bytes.extend(90.0_f64.to_le_bytes());
    bytes.extend(12.5_f64.to_le_bytes());
    bytes.extend(2_u32.to_le_bytes());
    for coordinate in [1.25_f32, 2.5, 3.75, 4.5] {
        bytes.extend(coordinate.to_le_bytes());
    }
    let mut reader = Fragmented { remaining: &bytes };

    let parsed = read_server_message(&mut reader, 9);

    let Ok(ServerMessage::ShotFin {
        player_id, path, ..
    }) = parsed
    else {
        panic!("expected a valid shot-fin message");
    };
    assert_eq!(player_id, 7);
    assert_eq!(path.len(), 2);
    assert_eq!(path[0].x, 1.25);
    assert_eq!(path[0].y, 2.5);
    assert_eq!(path[1].x, 3.75);
    assert_eq!(path[1].y, 4.5);
}

#[test]
fn custom_server_shot_path_above_stock_default_is_accepted() {
    // Given a complete custom-server shot-fin frame above the stock default,
    // When parsed, Then all path points are retained.
    let mut bytes = message_header(6, 7);
    bytes.extend(90.0_f64.to_le_bytes());
    bytes.extend(12.5_f64.to_le_bytes());
    bytes.extend(2_001_u32.to_le_bytes());
    for point in 0..2_001_u32 {
        bytes.extend((point as f32).to_le_bytes());
        bytes.extend((point as f32 + 0.5).to_le_bytes());
    }
    let mut reader = Fragmented { remaining: &bytes };

    let result = read_server_message(&mut reader, 9);

    let Ok(ServerMessage::ShotFin { path, .. }) = result else {
        panic!("expected a valid custom-server shot-fin message");
    };
    assert_eq!(path.len(), 2_001);
    assert_eq!(path[2_000].x, 2_000.0);
    assert_eq!(path[2_000].y, 2_000.5);
}

#[test]
fn custom_server_planet_count_above_stock_default_is_accepted() {
    // Given a complete custom-server planet frame above the stock default,
    // When parsed, Then every valid record is retained.
    let mut bytes = message_header(9, 65);
    bytes.extend(32_u32.to_le_bytes());
    for planet_index in 0..65_u32 {
        for value in [planet_index as f64, 2.0, 3.0, 4.0] {
            bytes.extend(value.to_le_bytes());
        }
    }
    let mut reader = bytes.as_slice();

    let result = read_server_message(&mut reader, 9);

    let Ok(ServerMessage::Planets(planets)) = result else {
        panic!("expected a valid custom-server planets message");
    };
    assert_eq!(planets.len(), 65);
    assert_eq!(planets[64].x, 64.0);
}

#[test]
fn stock_maximum_planet_message_is_accepted() {
    // Given 64 stock 32-byte planet records, When parsed,
    // Then every planet record is retained.
    let mut bytes = message_header(9, 64);
    bytes.extend(32_u32.to_le_bytes());
    for planet_index in 0..64_u32 {
        for value in [planet_index as f64, 2.0, 3.0, 4.0] {
            bytes.extend(value.to_le_bytes());
        }
    }
    let mut reader = bytes.as_slice();

    let parsed = read_server_message(&mut reader, 9);

    let Ok(ServerMessage::Planets(planets)) = parsed else {
        panic!("expected a valid planets message");
    };
    assert_eq!(planets.len(), 64);
    assert_eq!(planets[63].x, 63.0);
}
