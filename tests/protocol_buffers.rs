use newtonwars_bot::protocol::{read_server_message, Planet, Point, ServerMessage};
use std::io::{self, Read};

struct FragmentedReader<'a> {
    bytes: &'a [u8],
    max_chunk: usize,
}

impl Read for FragmentedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let chunk_len = buf.len().min(self.max_chunk).min(self.bytes.len());
        buf[..chunk_len].copy_from_slice(&self.bytes[..chunk_len]);
        self.bytes = &self.bytes[chunk_len..];
        Ok(chunk_len)
    }
}

fn own_id_message(player_id: u32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&1u32.to_le_bytes());
    bytes[4..].copy_from_slice(&player_id.to_le_bytes());
    bytes
}

fn player_pos_message(player_id: u32, x: f32, y: f32) -> [u8; 16] {
    let mut bytes = [0; 16];
    bytes[..4].copy_from_slice(&3u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&player_id.to_le_bytes());
    bytes[8..12].copy_from_slice(&x.to_le_bytes());
    bytes[12..].copy_from_slice(&y.to_le_bytes());
    bytes
}

fn append_header(bytes: &mut Vec<u8>, message_type: u32, player_id: u32) {
    bytes.extend_from_slice(&message_type.to_le_bytes());
    bytes.extend_from_slice(&player_id.to_le_bytes());
}

#[test]
fn reads_complete_protocol_message() {
    let mut reader = &own_id_message(42)[..];

    let message = read_server_message(&mut reader, 9).expect("complete message decodes");

    assert_eq!(message, ServerMessage::OwnId(42));
}

#[test]
fn reads_fragmented_protocol_message() {
    let bytes = player_pos_message(7, 12.5, -4.25);
    let mut reader = FragmentedReader {
        bytes: &bytes,
        max_chunk: 3,
    };

    let message = read_server_message(&mut reader, 9).expect("fragmented message decodes");

    assert_eq!(
        message,
        ServerMessage::PlayerPos {
            player_id: 7,
            pos: Point::new(12.5, -4.25),
        }
    );
}

#[test]
fn returns_unexpected_eof_for_fragmented_message() {
    let bytes = player_pos_message(7, 12.5, -4.25);
    let mut reader = FragmentedReader {
        bytes: &bytes[..13],
        max_chunk: 2,
    };

    let error = read_server_message(&mut reader, 9).expect_err("payload is truncated");

    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn decodes_shot_path_records_without_truncation() {
    let mut bytes = Vec::new();
    append_header(&mut bytes, 6, 3);
    bytes.extend_from_slice(&1.25f64.to_le_bytes());
    bytes.extend_from_slice(&2.5f64.to_le_bytes());
    bytes.extend_from_slice(&2u32.to_le_bytes());
    for (x, y) in [(3.5f32, 4.5f32), (-5.5, 6.5)] {
        bytes.extend_from_slice(&x.to_le_bytes());
        bytes.extend_from_slice(&y.to_le_bytes());
    }
    let mut reader = &bytes[..];

    let message = read_server_message(&mut reader, 9).expect("complete shot path decodes");

    assert_eq!(
        message,
        ServerMessage::ShotFin {
            player_id: 3,
            angle: 1.25,
            speed: 2.5,
            shot_id: None,
            round_id: None,
            path: vec![Point::new(3.5, 4.5), Point::new(-5.5, 6.5)],
        }
    );
}

#[test]
fn decodes_planet_records_without_truncation() {
    let mut bytes = Vec::new();
    append_header(&mut bytes, 9, 1);
    bytes.extend_from_slice(&32u32.to_le_bytes());
    for value in [10.0f64, 20.0, 30.0, 40.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut reader = &bytes[..];

    let message = read_server_message(&mut reader, 9).expect("complete planet record decodes");

    assert_eq!(
        message,
        ServerMessage::Planets(vec![Planet::new(10.0, 20.0, 30.0, 40.0)])
    );
}
