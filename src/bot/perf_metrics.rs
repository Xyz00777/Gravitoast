use std::env;
use std::fs;

pub(super) const BOUNDED_SAMPLE_CAPACITY: usize = 512;

struct PlanningWindow {
    samples: Vec<f64>,
    overflowed: bool,
}

impl PlanningWindow {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            samples: Vec::with_capacity(capacity),
            overflowed: false,
        }
    }
}

impl PlanningWindow {
    fn record(&mut self, sample_ms: f64) {
        if self.samples.len() == BOUNDED_SAMPLE_CAPACITY {
            self.overflowed = true;
        } else {
            self.samples.push(sample_ms);
        }
    }

    fn take(&mut self) -> Option<(f64, f64, f64)> {
        let result = if self.overflowed {
            None
        } else {
            percentiles(&self.samples)
        };
        self.samples.clear();
        self.overflowed = false;
        result
    }
}

pub(super) struct PerfMetrics {
    planning: bool,
    gravity: bool,
    resources: bool,
    planning_window: PlanningWindow,
}

impl PerfMetrics {
    pub(super) fn from_env() -> Self {
        let planning = env::var("NW_METRICS_PLANNING").ok().as_deref() == Some("1");
        Self {
            planning,
            gravity: env::var("NW_METRICS_GRAVITY").ok().as_deref() == Some("1"),
            resources: env::var("NW_METRICS_RESOURCES").ok().as_deref() == Some("1"),
            planning_window: PlanningWindow::with_capacity(if planning {
                BOUNDED_SAMPLE_CAPACITY
            } else {
                0
            }),
        }
    }

    pub(super) fn gravity_enabled(&self) -> bool {
        self.gravity
    }

    pub(super) fn record_planning(&mut self, elapsed_ms: f64) {
        if self.planning {
            self.planning_window.record(elapsed_ms);
        }
    }

    pub(super) fn report(
        &mut self,
        gravity_counts: (u64, u64),
        cache_entries: (usize, usize),
    ) -> Option<String> {
        let mut fields = Vec::new();
        if self.planning {
            let percentile_fields = match self.planning_window.take() {
                Some((p50, p95, p99)) => {
                    format!("planning_p50_ms={p50:.3} planning_p95_ms={p95:.3} planning_p99_ms={p99:.3}")
                }
                None => "planning_p50_ms=unavailable planning_p95_ms=unavailable planning_p99_ms=unavailable".to_string(),
            };
            fields.push(percentile_fields);
        }
        if self.gravity {
            let (hits, misses) = gravity_counts;
            let hit_rate = (hits + misses > 0)
                .then(|| format!("{:.6}", hits as f64 / (hits + misses) as f64))
                .unwrap_or_else(|| "unavailable".to_string());
            fields.push(format!("residual_cache_hits={hits} residual_cache_misses={misses} residual_cache_hit_rate={hit_rate}"));
        }
        if self.resources {
            fields.push(format!(
                "allocation_count=unavailable rss_kib={} acceleration_cache_entries={} residual_cache_entries={}",
                resident_kib().map_or_else(|| "unavailable".to_string(), |value| value.to_string()),
                cache_entries.0,
                cache_entries.1
            ));
        }
        (!fields.is_empty()).then(|| format!("bot campaign metrics: {}", fields.join(" ")))
    }
}

fn resident_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        let value = line.strip_prefix("VmRSS:")?.split_whitespace().next()?;
        value.parse().ok()
    })
}

fn percentiles(samples: &[f64]) -> Option<(f64, f64, f64)> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = |percent: usize| sorted[(sorted.len() * percent).div_ceil(100) - 1];
    Some((rank(50), rank(95), rank(99)))
}

#[cfg(test)]
mod tests {
    use super::{percentiles, PlanningWindow, BOUNDED_SAMPLE_CAPACITY};

    #[test]
    fn percentiles_are_exact_for_known_fixture() {
        // Given a fixed planning sample window, When percentiles are computed,
        // Then nearest-rank p50, p95, and p99 are reported deterministically.
        let samples: Vec<f64> = (1..=100).map(f64::from).collect();

        assert_eq!(percentiles(&samples), Some((50.0, 95.0, 99.0)));
    }

    #[test]
    fn empty_or_overflowed_windows_are_unavailable() {
        // Given an empty or over-capacity sample window, When summarized,
        // Then the result is unavailable instead of a fabricated zero.
        assert_eq!(percentiles(&[]), None);
        assert!(BOUNDED_SAMPLE_CAPACITY > 0);
    }

    #[test]
    fn planning_overflow_is_unavailable_and_resets_window() {
        // Given a full planning window, When one more sample is recorded,
        // Then the window reports unavailable and starts a fresh window.
        let mut window = PlanningWindow::with_capacity(BOUNDED_SAMPLE_CAPACITY);
        for sample in 0..=BOUNDED_SAMPLE_CAPACITY {
            window.record(sample as f64);
        }

        assert_eq!(window.take(), None);
        window.record(12.0);
        assert_eq!(window.take(), Some((12.0, 12.0, 12.0)));
    }

    #[test]
    fn enabled_groups_report_named_unavailable_values() {
        // Given enabled planning and gravity groups with no samples,
        // When a telemetry window is rendered,
        // Then each unavailable metric is named without substituting zero.
        let mut metrics = super::PerfMetrics {
            planning: true,
            gravity: true,
            resources: false,
            planning_window: PlanningWindow::with_capacity(BOUNDED_SAMPLE_CAPACITY),
        };

        assert_eq!(
            metrics.report((0, 0), (0, 0)),
            Some("bot campaign metrics: planning_p50_ms=unavailable planning_p95_ms=unavailable planning_p99_ms=unavailable residual_cache_hits=0 residual_cache_misses=0 residual_cache_hit_rate=unavailable".to_string())
        );
    }

    #[test]
    fn disabled_metrics_emit_nothing() {
        // Given all metric groups are disabled, When a window is rendered,
        // Then no campaign telemetry output is produced.
        let mut metrics = super::PerfMetrics {
            planning: false,
            gravity: false,
            resources: false,
            planning_window: PlanningWindow::with_capacity(0),
        };

        assert_eq!(metrics.report((0, 0), (0, 0)), None);
    }

    #[test]
    fn resource_metrics_do_not_fabricate_an_allocation_count() {
        // Given resource metrics are enabled without allocator instrumentation,
        // When a telemetry window is rendered, Then allocation count stays unavailable.
        let mut metrics = super::PerfMetrics {
            planning: false,
            gravity: false,
            resources: true,
            planning_window: PlanningWindow::with_capacity(0),
        };

        let report = metrics.report((0, 0), (3, 5));

        assert!(report.is_some_and(|line| line.contains("allocation_count=unavailable")));
    }
}
