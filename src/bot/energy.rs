use std::time::Instant;

const ENERGY_LIMIT: f64 = 200.0;
const MIN_RATE: f64 = 0.5;
const MAX_RATE: f64 = 25.0;

pub struct EnergyEstimator {
    baseline: f64,
    baseline_at: Instant,
    rate: f64,
    rate_observed: bool,
}

impl EnergyEstimator {
    pub fn new(initial: f64, rate: f64, now: Instant) -> Self {
        Self {
            baseline: initial.min(ENERGY_LIMIT),
            baseline_at: now,
            rate: rate.clamp(MIN_RATE, MAX_RATE),
            rate_observed: false,
        }
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    pub fn observed_rate(&self) -> Option<f64> {
        self.rate_observed.then_some(self.rate)
    }

    pub fn estimate(&self, now: Instant) -> f64 {
        let elapsed = now
            .saturating_duration_since(self.baseline_at)
            .as_secs_f64();
        (self.baseline + self.rate * elapsed)
            .min(ENERGY_LIMIT)
            .max(0.0)
    }

    pub fn conservative_estimate(&self, now: Instant) -> f64 {
        let energy = if self.rate_observed {
            let elapsed = now
                .saturating_duration_since(self.baseline_at)
                .as_secs_f64();
            self.baseline + 0.85 * self.rate * elapsed
        } else {
            self.baseline
        };
        energy.min(ENERGY_LIMIT).max(0.0)
    }

    pub fn observe(&mut self, value: f64, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.baseline_at)
            .as_secs_f64();
        let expected = self.estimate(now);
        if elapsed >= 0.15 && value > self.baseline && value <= expected + 6.0 {
            let measured = ((value - self.baseline) / elapsed).clamp(MIN_RATE, MAX_RATE);
            self.rate = (self.rate * 0.6 + measured * 0.4).clamp(MIN_RATE, MAX_RATE);
            self.rate_observed = true;
        }
        self.baseline = value.min(ENERGY_LIMIT);
        self.baseline_at = now;
    }

    pub fn record_spend(&mut self, amount: f64, now: Instant) {
        self.baseline = (self.estimate(now) - amount).max(0.0);
        self.baseline_at = now;
    }

    pub fn reset(&mut self, value: f64, now: Instant) {
        self.baseline = value.min(ENERGY_LIMIT);
        self.baseline_at = now;
    }
}

#[cfg(test)]
mod tests {
    use super::EnergyEstimator;
    use std::time::{Duration, Instant};

    #[test]
    fn estimate_extrapolates_regen_from_last_observation() {
        // Given energy 20 at 10 units/s, When estimating two seconds later, Then energy is 40.
        let now = Instant::now();
        let estimator = EnergyEstimator::new(20.0, 10.0, now);
        assert_eq!(estimator.estimate(now + Duration::from_secs(2)), 40.0);
    }

    #[test]
    fn record_spend_reduces_estimate_immediately() {
        // Given energy 20 at 10 units/s, When a 20-speed shot is launched after 1s,
        // Then the estimate drops by 20 and resumes regenerating.
        let now = Instant::now();
        let mut estimator = EnergyEstimator::new(20.0, 10.0, now);
        let launch_at = now + Duration::from_secs(1);
        estimator.record_spend(20.0, launch_at);
        assert_eq!(estimator.estimate(launch_at), 10.0);
        assert_eq!(estimator.estimate(launch_at + Duration::from_secs(1)), 20.0);
    }

    #[test]
    fn anomalous_gain_resyncs_baseline_without_changing_rate() {
        // Given a steady 10 units/s estimate, When a hit grants energy far above regen,
        // Then the baseline resyncs but the learned rate stays unchanged.
        let now = Instant::now();
        let mut estimator = EnergyEstimator::new(20.0, 10.0, now);
        estimator.observe(180.0, now + Duration::from_secs(2));
        assert_eq!(estimator.rate(), 10.0);
        assert_eq!(estimator.estimate(now + Duration::from_secs(2)), 180.0);
    }

    #[test]
    fn estimate_is_capped_at_energy_limit() {
        // Given a long idle period, When estimating, Then energy never exceeds the cap.
        let now = Instant::now();
        let estimator = EnergyEstimator::new(190.0, 10.0, now);
        assert_eq!(estimator.estimate(now + Duration::from_secs(30)), 200.0);
    }

    #[test]
    fn steady_poll_learns_rate() {
        // Given two steady observations two seconds apart, When observed, Then the rate is learned.
        let now = Instant::now();
        let mut estimator = EnergyEstimator::new(20.0, 8.0, now);
        estimator.observe(40.0, now + Duration::from_secs(2));
        assert!((estimator.rate() - 8.8).abs() < 0.01);
        estimator.observe(60.0, now + Duration::from_secs(4));
        assert!((estimator.rate() - 9.28).abs() < 0.01);
    }

    #[test]
    fn conservative_estimate_does_not_speculate_before_rate_observation() {
        let now = Instant::now();
        let mut estimator = EnergyEstimator::new(60.0, 10.0, now);
        estimator.record_spend(15.0, now);

        assert_eq!(
            estimator.conservative_estimate(now + Duration::from_secs(5)),
            45.0
        );
    }

    #[test]
    fn conservative_estimate_uses_discounted_measured_regen() {
        let now = Instant::now();
        let mut estimator = EnergyEstimator::new(20.0, 10.0, now);
        estimator.observe(30.0, now + Duration::from_secs(1));

        assert!(
            (estimator.conservative_estimate(now + Duration::from_secs(3)) - 47.0).abs() < 0.01
        );
    }
}
