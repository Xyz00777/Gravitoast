use std::sync::atomic::{AtomicU64, Ordering};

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
    use super::SendWindow;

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
