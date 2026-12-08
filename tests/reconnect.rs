use std::io::{self, BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn accept_before(listener: &TcpListener, deadline: Instant) -> io::Result<TcpStream> {
    loop {
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
            }
            Err(err) => return Err(err),
        }
    }
}

fn handshake(stream: &mut TcpStream) -> io::Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut command = String::new();
    stream.write_all(b"> ")?;
    reader.read_line(&mut command)?;
    assert!(command.starts_with("n "));
    command.clear();
    stream.write_all(b"> ")?;
    reader.read_line(&mut command)?;
    assert!(command.starts_with("b "));
    stream.write_all(&[1, 0, 0, 0, 1, 0, 0, 0])
}

#[test]
fn cli_reconnects_at_the_configured_rate_after_eof() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let mut child = Command::new(env!("CARGO_BIN_EXE_newtonwars_bot"))
        .args(["127.0.0.1", "--port", &port, "--action-byte-rate", "13.5"])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();

    let played = (|| -> io::Result<()> {
        for attempt in 0..2 {
            let mut stream = accept_before(&listener, Instant::now() + Duration::from_secs(3))?;
            handshake(&mut stream)?;
            thread::sleep(Duration::from_millis(1100));
            stream.write_all(&[7, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 0])?;
            if attempt == 1 {
                stream.write_all(&[255; 8])?;
            }
        }
        Ok(())
    })();
    if played.is_err() {
        let _ = child.kill();
    }
    let output = child.wait_with_output().unwrap();
    played.expect("client must open and handshake on a second connection");
    assert!(!output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.matches("refill_rate=13.5 B/s").count(), 2, "{stdout}");
    assert_eq!(stdout.matches("refill_cap=13.5 B/s").count(), 2, "{stdout}");
}
