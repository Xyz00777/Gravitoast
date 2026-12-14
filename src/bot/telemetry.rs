use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn periodic_telemetry_enabled(setting: Option<&str>) -> bool {
    setting != Some("0")
}

#[derive(Debug)]
pub(super) enum FlushOutcome {
    NotNeeded,
    Flushed,
    Failed(io::ErrorKind),
}

pub(super) fn write_periodic<W: Write>(
    writer: &mut W,
    telemetry_line: Option<&str>,
    fire_report: Option<&str>,
) -> io::Result<FlushOutcome> {
    let mut batch = String::new();
    for line in [telemetry_line, fire_report].into_iter().flatten() {
        batch.push_str(line);
        batch.push('\n');
    }
    if batch.is_empty() {
        return Ok(FlushOutcome::NotNeeded);
    }
    writer.write_all(batch.as_bytes())?;
    Ok(match writer.flush() {
        Ok(()) => FlushOutcome::Flushed,
        Err(error) => FlushOutcome::Failed(error.kind()),
    })
}

#[derive(Default)]
pub(super) struct SendWindow {
    bytes: AtomicU64,
    writes: AtomicU64,
    command_lines: AtomicU64,
}

impl SendWindow {
    pub(super) fn record(&self, payload: &[u8]) {
        self.bytes
            .fetch_add(payload.len() as u64, Ordering::Relaxed);
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.command_lines.fetch_add(
            payload.iter().filter(|&&byte| byte == b'\n').count() as u64,
            Ordering::Relaxed,
        );
    }

    pub(super) fn take(&self) -> (u64, u64, u64) {
        (
            self.bytes.swap(0, Ordering::Relaxed),
            self.writes.swap(0, Ordering::Relaxed),
            self.command_lines.swap(0, Ordering::Relaxed),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, Write};

    use super::{periodic_telemetry_enabled, write_periodic, FlushOutcome, SendWindow};

    #[derive(Default)]
    struct TestWriter {
        bytes: Vec<u8>,
        writes: usize,
        flushes: usize,
        fail_write: bool,
        fail_flush: bool,
    }

    impl Write for TestWriter {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.writes += 1;
            if self.fail_write {
                return Err(io::Error::other("forced write failure"));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            if self.fail_flush {
                Err(io::Error::other("forced flush failure"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn periodic_telemetry_switch_defaults_on_and_can_be_disabled() {
        // Given unset, enabled, and disabled settings, When parsed,
        // Then reporting stays on by default and only an explicit zero disables it.
        assert!(periodic_telemetry_enabled(None));
        assert!(periodic_telemetry_enabled(Some("1")));
        assert!(!periodic_telemetry_enabled(Some("0")));
    }

    #[test]
    fn periodic_reports_batch_into_one_write_and_flush() {
        // Given both periodic reports, When written, Then their lines share one write and flush.
        let mut writer = TestWriter::default();

        let outcome = write_periodic(&mut writer, Some("bot telemetry"), Some("fire debug"))
            .expect("writer accepts periodic reports");

        assert_eq!(writer.bytes, b"bot telemetry\nfire debug\n");
        assert_eq!(writer.writes, 1);
        assert_eq!(writer.flushes, 1);
        assert!(matches!(outcome, FlushOutcome::Flushed));
    }

    #[test]
    fn disabled_periodic_telemetry_does_not_write_or_flush() {
        // Given telemetry is disabled and no fire report is due, When written,
        // Then the writer is untouched.
        let mut writer = TestWriter::default();
        let window = SendWindow::default();
        window.record(b"command\n");

        let outcome = write_periodic(&mut writer, None, None).expect("empty batch succeeds");

        assert!(writer.bytes.is_empty());
        assert_eq!(writer.writes, 0);
        assert_eq!(writer.flushes, 0);
        assert_eq!(window.take(), (8, 1, 1));
        assert!(matches!(outcome, FlushOutcome::NotNeeded));
    }

    #[test]
    fn fire_report_remains_independent_of_periodic_telemetry() {
        // Given periodic telemetry is disabled but a fire report is due,
        // When written, Then the fire report is still emitted and flushed.
        let mut writer = TestWriter::default();

        let outcome = write_periodic(&mut writer, None, Some("fire debug"))
            .expect("fire report is independent of telemetry switch");

        assert_eq!(writer.bytes, b"fire debug\n");
        assert_eq!(writer.writes, 1);
        assert_eq!(writer.flushes, 1);
        assert!(matches!(outcome, FlushOutcome::Flushed));
    }

    #[test]
    fn periodic_flush_failure_is_returned_after_writing_the_batch() {
        // Given a writer whose flush fails, When a periodic report is written,
        // Then the failure reaches the caller instead of being discarded.
        let mut writer = TestWriter {
            fail_flush: true,
            ..TestWriter::default()
        };

        let outcome = write_periodic(&mut writer, Some("bot telemetry"), None)
            .expect("flush failure must not become a write failure");

        assert!(matches!(
            outcome,
            FlushOutcome::Failed(io::ErrorKind::Other)
        ));
        assert_eq!(writer.bytes, b"bot telemetry\n");
        assert_eq!(writer.writes, 1);
        assert_eq!(writer.flushes, 1);
    }

    #[test]
    fn periodic_write_failure_remains_an_io_error() {
        // Given a writer whose write fails, When a periodic report is written,
        // Then the write error propagates unchanged from the helper.
        let mut writer = TestWriter {
            fail_write: true,
            ..TestWriter::default()
        };

        let error = write_periodic(&mut writer, Some("bot telemetry"), None)
            .expect_err("write failure must propagate");

        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert_eq!(writer.writes, 1);
        assert_eq!(writer.flushes, 0);
    }

    #[test]
    fn send_window_counts_only_recorded_successful_sends() {
        // Given an empty window, When sends of varying payload sizes succeed,
        // Then take returns their byte and command totals and resets the window.
        let window = SendWindow::default();
        window.record(b"first\n");
        window.record(b"v 20\nangle\n");

        assert_eq!(window.take(), (17, 2, 3));
        assert_eq!(window.take(), (0, 0, 0));
    }
}
