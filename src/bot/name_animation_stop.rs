use std::sync::{Condvar, Mutex};
use std::time::Duration;

#[derive(Default)]
pub(super) struct NameAnimationStop {
    stopped: Mutex<bool>,
    wake: Condvar,
}

impl NameAnimationStop {
    pub(super) fn stop(&self) {
        *self.stopped.lock().unwrap() = true;
        self.wake.notify_all();
    }

    pub(super) fn wait(&self, interval: Duration) -> bool {
        let stopped = self.stopped.lock().unwrap();
        let (stopped, _) = self
            .wake
            .wait_timeout_while(stopped, interval, |stopped| !*stopped)
            .unwrap();
        *stopped
    }
}

#[cfg(test)]
mod tests {
    use super::NameAnimationStop;
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn stop_before_wait_skips_the_next_frame() {
        // Given: the worker has not started its next interval wait.
        let stop = Arc::new(NameAnimationStop::default());
        // When: shutdown is requested before that wait begins.
        stop.stop();
        // Then: the worker observes stop immediately and emits no next frame.
        assert!(stop.wait(Duration::from_secs(60)));
    }

    #[test]
    fn stop_during_wait_entry_wakes_and_joins_worker() {
        // Given: a worker is preparing to wait for its next animation frame.
        let stop = Arc::new(NameAnimationStop::default());
        let worker_stop = Arc::clone(&stop);
        let (waiting_tx, waiting_rx) = std::sync::mpsc::channel();
        let worker = thread::spawn(move || {
            waiting_tx.send(()).expect("test receiver remains open");
            worker_stop.wait(Duration::from_secs(60))
        });
        waiting_rx.recv().expect("worker announces wait");

        // When: shutdown is requested while the worker is entering its interval wait.
        stop.stop();

        // Then: stop wakes or preempts the wait and the worker joins without a time threshold.
        assert!(worker.join().expect("animation worker joins"));
        // Repeated shutdown is harmless and remains stopped.
        stop.stop();
        assert!(stop.wait(Duration::ZERO));
    }
}
