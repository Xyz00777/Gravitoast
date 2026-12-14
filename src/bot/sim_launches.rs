use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const MAX_SIM_LAUNCH_KEYS: usize = 128;
const MAX_SIM_LAUNCHES_PER_KEY: usize = 4;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct SimLaunchKey {
    generation: usize,
    player_id: u32,
    angle: i64,
    speed: i64,
}

impl SimLaunchKey {
    pub(super) const fn new(generation: usize, player_id: u32, angle: i64, speed: i64) -> Self {
        Self {
            generation,
            player_id,
            angle,
            speed,
        }
    }
}

#[derive(Default)]
pub(super) struct SimLaunches {
    launches: HashMap<SimLaunchKey, VecDeque<Instant>>,
    launch_order: VecDeque<SimLaunchKey>,
}

impl SimLaunches {
    pub(super) fn record_launch(&mut self, key: SimLaunchKey, launched_at: Instant) {
        let is_new = !self.launches.contains_key(&key);
        let queue = self
            .launches
            .entry(key)
            .or_insert_with(|| VecDeque::with_capacity(MAX_SIM_LAUNCHES_PER_KEY));
        if queue.len() == MAX_SIM_LAUNCHES_PER_KEY {
            queue.pop_front();
        }
        queue.push_back(launched_at);
        if is_new {
            self.launch_order.push_back(key);
            while self.launches.len() > MAX_SIM_LAUNCH_KEYS {
                if let Some(oldest) = self.launch_order.pop_front() {
                    if self.launches.remove(&oldest).is_some() {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
    }

    pub(super) fn record_finish(
        &mut self,
        key: SimLaunchKey,
        finished_at: Instant,
    ) -> Option<Duration> {
        let queue = self.launches.get_mut(&key)?;
        let launched_at = queue.pop_front()?;
        if queue.is_empty() {
            self.launches.remove(&key);
            self.launch_order.retain(|ordered| *ordered != key);
        }
        Some(finished_at.saturating_duration_since(launched_at))
    }

    pub(super) fn clear(&mut self) {
        self.launches.clear();
        self.launch_order.clear();
    }

    #[cfg(test)]
    fn lengths(&self) -> (usize, usize, usize) {
        (
            self.launches.len(),
            self.launch_order.len(),
            self.launches.values().map(VecDeque::len).sum(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{SimLaunchKey, SimLaunches, MAX_SIM_LAUNCH_KEYS};
    use std::time::{Duration, Instant};

    fn key(generation: usize, player_id: u32) -> SimLaunchKey {
        SimLaunchKey::new(generation, player_id, 12_345, 200_000)
    }

    #[test]
    fn completed_key_reuse_does_not_evict_new_live_launch() {
        let now = Instant::now();
        let mut launches = SimLaunches::default();
        launches.record_launch(key(0, 1), now);
        assert_eq!(
            launches.record_finish(key(0, 1), now + Duration::from_secs(1)),
            Some(Duration::from_secs(1))
        );
        for player_id in 2..=(MAX_SIM_LAUNCH_KEYS as u32 + 1) {
            launches.record_launch(key(0, player_id), now);
        }
        launches.record_launch(key(0, 1), now + Duration::from_secs(2));
        assert_eq!(
            launches.lengths(),
            (
                MAX_SIM_LAUNCH_KEYS,
                MAX_SIM_LAUNCH_KEYS,
                MAX_SIM_LAUNCH_KEYS
            )
        );
        assert_eq!(
            launches.record_finish(key(0, 1), now + Duration::from_secs(3)),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn completion_churn_keeps_live_launch_order_bounded() {
        let now = Instant::now();
        let mut launches = SimLaunches::default();
        for index in 0..1_000u32 {
            let launch_key = key(0, index % 8);
            launches.record_launch(launch_key, now);
            assert_eq!(
                launches.record_finish(launch_key, now + Duration::from_millis(1)),
                Some(Duration::from_millis(1))
            );
        }
        assert_eq!(launches.lengths(), (0, 0, 0));
    }

    #[test]
    fn same_key_finishes_retain_four_entry_fifo_and_generation_identity() {
        let now = Instant::now();
        let mut launches = SimLaunches::default();
        for offset in 0..5 {
            launches.record_launch(key(3, 7), now + Duration::from_secs(offset));
        }
        assert_eq!(launches.lengths(), (1, 1, 4));
        assert_eq!(
            launches.record_finish(key(4, 7), now + Duration::from_secs(10)),
            None
        );
        assert_eq!(
            launches.record_finish(key(3, 7), now + Duration::from_secs(10)),
            Some(Duration::from_secs(9))
        );
        assert_eq!(
            launches.record_finish(key(3, 7), now + Duration::from_secs(11)),
            Some(Duration::from_secs(9))
        );
    }

    #[test]
    fn distinct_live_keys_are_capped_and_reset_clears_all_state() {
        let now = Instant::now();
        let mut launches = SimLaunches::default();
        for player_id in 0..(MAX_SIM_LAUNCH_KEYS as u32 + 1) {
            launches.record_launch(key(0, player_id), now);
        }
        assert_eq!(
            launches.lengths(),
            (
                MAX_SIM_LAUNCH_KEYS,
                MAX_SIM_LAUNCH_KEYS,
                MAX_SIM_LAUNCH_KEYS
            )
        );
        launches.clear();
        assert_eq!(launches.lengths(), (0, 0, 0));
        assert_eq!(launches.record_finish(key(0, 0), now), None);
    }
}
