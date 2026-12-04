use std::time::Instant;

pub(super) struct FireDebug {
    enabled: bool,
    reason: &'static str,
    changed_at: Instant,
}

impl FireDebug {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            reason: "starting",
            changed_at: Instant::now(),
        }
    }

    pub(super) fn note(&mut self, reason: &'static str) {
        if !self.enabled || self.reason == reason {
            return;
        }
        self.reason = reason;
        self.changed_at = Instant::now();
    }

    pub(super) fn report(&self, now_s: f64, energy: f64, live_shots: usize, cap: usize, waiting: bool, ack: bool, round_pending: bool, intermission: bool, deferred: bool, budget: &str) -> String {
        format!(
            "fire debug: t={now_s:.1}s reason={} reason_age={:.1}s energy={energy:.2} live_shots={live_shots}/{cap} waiting={waiting} await_ack={ack} round_pending={round_pending} intermission={intermission} deferred={deferred} byte_budget={budget}",
            self.reason,
            self.changed_at.elapsed().as_secs_f64(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::FireDebug;

    #[test]
    fn note_tracks_most_recent_reason_and_age() {
        let mut debug = FireDebug::new(true);
        debug.note("no_plan");
        assert_eq!(debug.reason, "no_plan");
        debug.note("no_plan");
        assert_eq!(debug.reason, "no_plan");
        debug.note("wire_unverified");
        assert_eq!(debug.reason, "wire_unverified");
        assert!(debug.changed_at.elapsed().as_secs_f64() < 1.0);
    }

    #[test]
    fn disabled_debug_ignores_notes() {
        let mut debug = FireDebug::new(false);
        debug.note("no_plan");
        assert_eq!(debug.reason, "starting");
    }
}
