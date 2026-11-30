//! Quick server capability probe checking whether planet layout broadcasting is enabled.

use std::env;
use std::io::{self, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use newtonwars_bot::protocol::{read_exact_bytes, u32_le};

fn main() {
    let args: Vec<String> = env::args().collect();
    let host = args.get(1).map(String::as_str).unwrap_or("192.168.8.8");
    let port: u16 = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(3490);

    let result: io::Result<()> = (|| {
        let addr = (host, port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::AddrNotAvailable, "no address"))?;
        let mut sock = TcpStream::connect_timeout(&addr, Duration::from_secs(10))?;
        sock.set_read_timeout(Some(Duration::from_secs(10)))?;
        println!("Connected to {host}:{port}");

        let mut welcome = Vec::new();
        while !welcome.ends_with(b"> ") {
            let b = read_exact_bytes(&mut sock, 1)?;
            welcome.extend_from_slice(&b);
            if welcome.len() > 4096 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unexpected welcome message",
                ));
            }
        }

        sock.write_all(b"b 9\n")?;
        sock.flush()?;

        let header = read_exact_bytes(&mut sock, 8)?;
        let msg_type = u32_le(&header[0..4]);
        let player_id = u32_le(&header[4..8]);
        if msg_type != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unexpected initial message: {msg_type}"),
            ));
        }
        println!("Bot registered, player ID: {player_id}");

        let next_bytes = read_exact_bytes(&mut sock, 4)?;
        let next_type = u32_le(&next_bytes);
        if next_type == 9 {
            let meta = read_exact_bytes(&mut sock, 8)?;
            let count = u32_le(&meta[0..4]);
            let record_size = u32_le(&meta[4..8]);
            println!("PLANET INFORMATION: ENABLED");
            println!("Number of planets: {count}");
            println!("Bytes per planet: {record_size}");
        } else if next_type == 3 {
            println!("PLANET INFORMATION: DISABLED");
            println!("Server is sending player positions instead.");
        } else {
            println!("Unexpected message type: {next_type}");
            println!("Could not determine server setting.");
        }
        Ok(())
    })();

    if let Err(err) = result {
        println!("Test failed: {err}");
    }
}
