use crate::runtime_config::StartupDebugLevel;
use std::io::Write;
use std::time::Duration;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DebugLevel {
    Off,
    Info,
    Debug,
    Trace,
}

impl DebugLevel {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "off" => Some(Self::Off),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            "trace" => Some(Self::Trace),
            _ => None,
        }
    }

    pub const fn from_startup_level(level: StartupDebugLevel) -> Self {
        match level {
            StartupDebugLevel::Off => Self::Off,
            StartupDebugLevel::Info => Self::Info,
            StartupDebugLevel::Debug => Self::Debug,
            StartupDebugLevel::Trace => Self::Trace,
        }
    }

    pub const fn to_startup_level(self) -> StartupDebugLevel {
        match self {
            Self::Off => StartupDebugLevel::Off,
            Self::Info => StartupDebugLevel::Info,
            Self::Debug => StartupDebugLevel::Debug,
            Self::Trace => StartupDebugLevel::Trace,
        }
    }

    pub fn from_env() -> Self {
        Self::from_startup_level(crate::runtime_config::RuntimeConfig::from_env().debug_level)
    }

    pub fn fire_report(self) -> bool {
        self >= Self::Info
    }

    pub fn verbose_log(self) -> bool {
        self >= Self::Debug
    }

    pub fn gate_trace(self) -> bool {
        self >= Self::Trace
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GateSnapshot {
    pub reason: &'static str,
    pub history: usize,
    pub ring: bool,
    pub unengaged: usize,
    pub locks: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct FireReport<'a> {
    pub now_s: f64,
    pub energy: f64,
    pub live_shots: usize,
    pub cap: usize,
    pub waiting: bool,
    pub ack: bool,
    pub round_pending: bool,
    pub intermission: bool,
    pub deferred: bool,
    pub budget: &'a str,
    pub energy_reply_pending: bool,
    pub retry_in: Option<Duration>,
    pub search_jobs: usize,
    pub search_ready: usize,
}

pub struct FireDebug {
    level: DebugLevel,
    reason: &'static str,
    changed_at: Instant,
    gate: Option<GateSnapshot>,
    last_trace_at: Option<Instant>,
}

impl FireDebug {
    pub fn new(level: DebugLevel) -> Self {
        Self {
            level,
            reason: "starting",
            changed_at: Instant::now(),
            gate: None,
            last_trace_at: None,
        }
    }

    pub fn note(&mut self, reason: &'static str) {
        if !self.level.fire_report() || self.reason == reason {
            return;
        }
        self.reason = reason;
        self.changed_at = Instant::now();
        self.gate = None;
    }

    pub fn note_gate(&mut self, gate: GateSnapshot) {
        if !self.level.fire_report() {
            return;
        }
        let changed = self.reason != gate.reason;
        self.reason = gate.reason;
        if changed {
            self.changed_at = Instant::now();
        }
        self.gate = Some(gate);
        if changed && self.level.gate_trace() {
            self.print_gate(gate);
        }
    }

    pub fn trace_gate(&mut self, gate: GateSnapshot) {
        if !self.level.gate_trace() {
            return;
        }
        let due = self
            .last_trace_at
            .is_none_or(|at| at.elapsed() >= Duration::from_secs(1));
        if due {
            self.print_gate(gate);
        }
    }

    fn print_gate(&mut self, gate: GateSnapshot) {
        println!(
            "fire gate: reason={} hist={} ring={} unengaged={} locks={}",
            gate.reason, gate.history, gate.ring, gate.unengaged, gate.locks
        );
        let _ = std::io::stdout().flush();
        self.last_trace_at = Some(Instant::now());
    }

    pub fn report(&self, report: &FireReport<'_>) -> String {
        let phase = if report.intermission {
            "intermission"
        } else if report.round_pending {
            "round_transition"
        } else if report.ack {
            "launch_ack"
        } else if report.deferred {
            "holding_validated_shot"
        } else if report.energy_reply_pending {
            "energy_reply"
        } else if report.retry_in.is_some() && report.waiting {
            "retry_timer"
        } else {
            "ready_for_events"
        };
        let retry = report.retry_in.map_or_else(
            || "none".into(),
            |delay| format!("{}ms", delay.as_millis()),
        );
        let gate = self.gate.map_or_else(String::new, |gate| {
            format!(
                " hist={}/{} ring={} unengaged={} locks={}",
                gate.history, report.cap, gate.ring, gate.unengaged, gate.locks
            )
        });
        format!(
            "fire debug: t={:.1}s reason={} reason_age={:.1}s energy={:.2} live_shots={}/{} waiting={} await_ack={} round_pending={} intermission={} deferred={} byte_budget={} phase={phase} retry_in={retry} search_running={} search_ready={}{gate}",
            report.now_s,
            self.reason,
            self.changed_at.elapsed().as_secs_f64(),
            report.energy,
            report.live_shots,
            report.cap,
            report.waiting,
            report.ack,
            report.round_pending,
            report.intermission,
            report.deferred,
            report.budget,
            report.search_jobs,
            report.search_ready,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{DebugLevel, FireDebug, FireReport, GateSnapshot};

    #[test]
    fn debug_levels_order_by_verbosity() {
        assert!(DebugLevel::Info < DebugLevel::Debug);
        assert!(DebugLevel::Debug < DebugLevel::Trace);
        assert_eq!(DebugLevel::parse("trace"), Some(DebugLevel::Trace));
        assert_eq!(DebugLevel::parse("verbose"), None);
    }

    #[test]
    fn info_level_records_firing_reasons() {
        let mut debug = FireDebug::new(DebugLevel::Info);
        debug.note("planner_no_candidate");
        assert_eq!(debug.reason, "planner_no_candidate");
    }

    #[test]
    fn note_tracks_most_recent_reason_and_age() {
        let mut debug = FireDebug::new(DebugLevel::Debug);
        debug.note("planner_no_candidate");
        assert_eq!(debug.reason, "planner_no_candidate");
        debug.note("planner_no_candidate");
        assert_eq!(debug.reason, "planner_no_candidate");
        debug.note("wire_unverified");
        assert_eq!(debug.reason, "wire_unverified");
        assert!(debug.changed_at.elapsed().as_secs_f64() < 1.0);
    }

    #[test]
    fn off_level_ignores_notes() {
        let mut debug = FireDebug::new(DebugLevel::Off);
        debug.note("planner_no_candidate");
        assert_eq!(debug.reason, "starting");
    }

    #[test]
    fn gate_snapshot_records_stall_state() {
        let mut debug = FireDebug::new(DebugLevel::Debug);
        debug.note_gate(GateSnapshot {
            reason: "history_guard",
            history: 4,
            ring: false,
            unengaged: 1,
            locks: 0,
        });
        let report = debug.report(&FireReport {
            now_s: 1.0,
            energy: 20.0,
            live_shots: 0,
            cap: 4,
            waiting: false,
            ack: false,
            round_pending: false,
            intermission: false,
            deferred: false,
            budget: "10 B",
            energy_reply_pending: false,
            retry_in: None,
            search_jobs: 0,
            search_ready: 0,
        });
        assert!(report.contains("reason=history_guard"));
        assert!(report.contains("hist=4/4 ring=false unengaged=1 locks=0"));
    }
}
