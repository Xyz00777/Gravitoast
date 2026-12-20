//! Best-player extrapoints mirror for kill-leader targeting.
//!
//! The stock server awards double kill credit for killing the current
//! `extrapoints best` leader (`simulation.c: stepExtrapoints`), but never
//! broadcasts scores to bots. This module reconstructs the leaderboard from
//! inferred hit events, mirroring the server's `kills`/`deaths` bookkeeping
//! as well as the 64-tick `stepExtrapoints` refresh and respawn clear.

use std::collections::{HashMap, HashSet};

const EXTRAPOINTS_REFRESH_TICKS: f64 = 64.0;
const EXTRAPOINTS_HALF_REFRESH_TICKS: f64 = 32.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlayerScore {
    pub kills: u32,
    pub deaths: u32,
}

#[derive(Debug, Clone, Default)]
pub struct LeaderTracker {
    scores: HashMap<u32, PlayerScore>,
    /// Timestamp when each player continuously entered the leader set without dying.
    /// Cleared on death/join to mirror `initPlayer` setting `player[p].extrapoints = 0`.
    crown_since: HashMap<u32, f64>,
}

impl LeaderTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a freshly joined player (server `initPlayer(p, 1)` resets scores).
    pub fn join(&mut self, player_id: u32) {
        self.scores.insert(player_id, PlayerScore::default());
        self.crown_since.remove(&player_id);
    }

    pub fn remove(&mut self, player_id: u32) {
        self.scores.remove(&player_id);
        self.crown_since.remove(&player_id);
    }

    /// Reset scores for a new round while keeping the active roster.
    pub fn reset_round(&mut self, active_players: impl IntoIterator<Item = u32>) {
        self.scores.clear();
        self.crown_since.clear();
        for player_id in active_players {
            self.scores.insert(player_id, PlayerScore::default());
        }
    }

    pub fn ensure(&mut self, player_id: u32) {
        self.scores.entry(player_id).or_default();
    }

    pub fn score(&self, player_id: u32) -> PlayerScore {
        self.scores.get(&player_id).copied().unwrap_or_default()
    }

    pub fn scores(&self) -> &HashMap<u32, PlayerScore> {
        &self.scores
    }

    pub fn scores_sorted(&self) -> Vec<(u32, PlayerScore)> {
        let mut entries: Vec<(u32, PlayerScore)> =
            self.scores.iter().map(|(&pid, &score)| (pid, score)).collect();
        entries.sort_by_key(|(pid, _)| *pid);
        entries
    }

    /// Current `extrapoints best` leader set: highest kills, ties broken by
    /// fewest deaths. Mirrors `stepExtrapoints` including the "no extrapoints
    /// on 0:0" guard.
    pub fn leaders(&self) -> HashSet<u32> {
        let mut max_kills: Option<u32> = None;
        let mut min_deaths = u32::MAX;
        for score in self.scores.values() {
            match max_kills {
                None => {
                    max_kills = Some(score.kills);
                    min_deaths = score.deaths;
                }
                Some(best) if score.kills > best => {
                    max_kills = Some(score.kills);
                    min_deaths = score.deaths;
                }
                Some(best) if score.kills == best && score.deaths < min_deaths => {
                    min_deaths = score.deaths;
                }
                _ => {}
            }
        }
        let Some(max_kills) = max_kills else {
            return HashSet::new();
        };
        if max_kills == 0 && min_deaths == 0 {
            return HashSet::new();
        }
        self.scores
            .iter()
            .filter(|(_, score)| score.kills == max_kills && score.deaths == min_deaths)
            .map(|(&pid, _)| pid)
            .collect()
    }

    pub fn is_leader(&self, player_id: u32) -> bool {
        self.leaders().contains(&player_id)
    }

    fn sync_crowns(&mut self, now: f64) {
        let current = self.leaders();
        self.crown_since.retain(|pid, _| current.contains(pid));
        for pid in current {
            self.crown_since.entry(pid).or_insert(now);
        }
    }

    /// Probability in `[0.0, 1.0]` that `player_id` will hold `extrapoints == 1`
    /// on the server at `at_time` (accounting for the 64-tick `stepExtrapoints`
    /// refresh cadence and respawn reset).
    pub fn crown_probability(&self, player_id: u32, at_time: f64, sim_hz: f64) -> f64 {
        let Some(&since) = self.crown_since.get(&player_id) else {
            return 0.0;
        };
        let hz = sim_hz.clamp(10.0, 120.0);
        let refresh_secs = EXTRAPOINTS_REFRESH_TICKS / hz;
        ((at_time - since) / refresh_secs).clamp(0.0, 1.0)
    }

    /// Apply an inferred kill immediately (legacy helper without cadence modeling).
    pub fn record_hit(&mut self, shooter: u32, victim: u32) {
        self.ensure(shooter);
        self.ensure(victim);
        if shooter == victim {
            self.scores.entry(shooter).or_default().deaths += 1;
            self.crown_since.remove(&victim);
            return;
        }
        let bonus = u32::from(self.is_leader(victim));
        self.scores.entry(victim).or_default().deaths += 1;
        self.scores.entry(shooter).or_default().kills += 1 + bonus;
        self.crown_since.remove(&victim);
    }

    /// Apply an inferred kill at timestamp `now` under observed server tick rate `sim_hz`.
    /// Mirrors `playerHit` + `initPlayer(victim, 0)` clearing `victim.extrapoints = 0`
    /// and the expected 64-tick `stepExtrapoints` refresh delay (half-window = 32 ticks).
    pub fn record_hit_at(&mut self, shooter: u32, victim: u32, now: f64, sim_hz: f64) {
        self.ensure(shooter);
        self.ensure(victim);
        if shooter == victim {
            self.scores.entry(shooter).or_default().deaths += 1;
            self.crown_since.remove(&victim);
            self.sync_crowns(now);
            return;
        }
        let hz = sim_hz.clamp(10.0, 120.0);
        let half_refresh_secs = EXTRAPOINTS_HALF_REFRESH_TICKS / hz;
        let victim_had_crown = self
            .crown_since
            .get(&victim)
            .is_some_and(|&since| now - since >= half_refresh_secs);
        let bonus = u32::from(victim_had_crown);
        self.scores.entry(victim).or_default().deaths += 1;
        self.scores.entry(shooter).or_default().kills += 1 + bonus;
        // Server `initPlayer(victim, 0)` clears `victim.extrapoints = 0` immediately.
        self.crown_since.remove(&victim);
        self.sync_crowns(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(kills: u32, deaths: u32) -> PlayerScore {
        PlayerScore { kills, deaths }
    }

    #[test]
    fn no_extrapoints_on_zero_zero() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        assert!(tracker.leaders().is_empty());
    }

    #[test]
    fn zero_kills_with_positive_min_deaths_still_gets_best() {
        // Mirrors `if(maxkills>0 || mindeaths>0)` in stepExtrapoints.
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        tracker.scores.insert(1, score(0, 2));
        tracker.scores.insert(2, score(0, 1));
        tracker.scores.insert(3, score(0, 3));
        assert_eq!(tracker.leaders(), HashSet::from([2]));
    }

    #[test]
    fn first_kill_makes_shooter_leader() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        tracker.record_hit(1, 2);
        assert_eq!(tracker.score(1), score(1, 0));
        assert_eq!(tracker.score(2), score(0, 1));
        assert_eq!(tracker.leaders(), HashSet::from([1]));
    }

    #[test]
    fn killing_leader_awards_two_kills() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2]);
        tracker.scores.insert(2, score(2, 0));
        assert_eq!(tracker.leaders(), HashSet::from([2]));
        tracker.record_hit(1, 2);
        assert_eq!(tracker.score(1), score(2, 0));
        assert_eq!(tracker.score(2), score(2, 1));
        // Tie on kills, player 1 has fewer deaths.
        assert_eq!(tracker.leaders(), HashSet::from([1]));
    }

    #[test]
    fn deaths_break_kill_tie() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        tracker.scores.insert(1, score(2, 1));
        tracker.scores.insert(2, score(2, 0));
        tracker.scores.insert(3, score(1, 0));
        assert_eq!(tracker.leaders(), HashSet::from([2]));
    }

    #[test]
    fn exact_tie_shares_leader_flag() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        tracker.scores.insert(1, score(2, 1));
        tracker.scores.insert(2, score(2, 1));
        tracker.scores.insert(3, score(0, 0));
        assert_eq!(tracker.leaders(), HashSet::from([1, 2]));
    }

    #[test]
    fn leader_death_hands_flag_to_next_best() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        tracker.scores.insert(1, score(2, 0));
        tracker.scores.insert(2, score(1, 0));
        tracker.record_hit(2, 1);
        // Victim was leader -> +2 for shooter.
        assert_eq!(tracker.score(2), score(3, 0));
        assert_eq!(tracker.score(1), score(2, 1));
        assert_eq!(tracker.leaders(), HashSet::from([2]));
    }

    #[test]
    fn self_kill_only_adds_death_and_no_double_credit() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2]);
        tracker.scores.insert(1, score(2, 0));
        tracker.scores.insert(2, score(0, 0));
        tracker.record_hit(1, 1);
        assert_eq!(tracker.score(1), score(2, 1));
        assert_eq!(tracker.score(2), score(0, 0));
        assert_eq!(tracker.leaders(), HashSet::from([1]));
    }

    #[test]
    fn join_leave_and_round_reset() {
        let mut tracker = LeaderTracker::new();
        tracker.join(1);
        tracker.record_hit(1, 2);
        assert_eq!(tracker.score(1), score(1, 0));
        assert_eq!(tracker.score(2), score(0, 1));

        tracker.remove(2);
        assert!(!tracker.scores().contains_key(&2));
        assert_eq!(tracker.leaders(), HashSet::from([1]));

        tracker.reset_round([1, 3]);
        assert_eq!(tracker.score(1), score(0, 0));
        assert_eq!(tracker.score(3), score(0, 0));
        assert!(!tracker.scores().contains_key(&2));
        assert!(tracker.leaders().is_empty());

        tracker.join(2);
        assert_eq!(tracker.score(2), score(0, 0));
    }

    #[test]
    fn scores_sorted_is_deterministic() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([3, 1, 2]);
        tracker.scores.insert(1, score(2, 1));
        assert_eq!(
            tracker.scores_sorted(),
            vec![
                (1, score(2, 1)),
                (2, score(0, 0)),
                (3, score(0, 0)),
            ]
        );
    }

    #[test]
    fn record_hit_at_models_refresh_delay_and_respawn_reset() {
        let mut tracker = LeaderTracker::new();
        tracker.reset_round([1, 2, 3]);
        let sim_hz = 32.0; // 64 ticks = 2.0s, half-refresh = 1.0s

        // Player 1 takes the lead at t=10.0.
        tracker.record_hit_at(1, 2, 10.0, sim_hz);
        assert_eq!(tracker.score(1), score(1, 0));
        assert!((tracker.crown_probability(1, 10.0, sim_hz) - 0.0).abs() < 1e-9);
        assert!((tracker.crown_probability(1, 11.0, sim_hz) - 0.5).abs() < 1e-9);
        assert!((tracker.crown_probability(1, 12.0, sim_hz) - 1.0).abs() < 1e-9);

        // Killed before half-refresh (t=10.5 < 11.0): only +1 credit, no bonus.
        tracker.record_hit_at(3, 1, 10.5, sim_hz);
        assert_eq!(tracker.score(3), score(1, 0));
        assert_eq!(tracker.score(1), score(1, 1));
        assert_eq!(tracker.leaders(), HashSet::from([3]));

        // Player 3 survives past half-refresh (t=12.0 >= 11.5): worth +2.
        tracker.record_hit_at(2, 3, 12.0, sim_hz);
        assert_eq!(tracker.score(2), score(2, 1));
        assert_eq!(tracker.score(3), score(1, 1));

        // Player 2 gets far ahead, then dies at t=15.0; still leads, but crown resets to t=15.0.
        tracker.scores.insert(2, score(10, 1));
        tracker.sync_crowns(12.0);
        assert!((tracker.crown_probability(2, 15.0, sim_hz) - 1.0).abs() < 1e-9);
        tracker.record_hit_at(1, 2, 15.0, sim_hz);
        assert_eq!(tracker.score(1), score(3, 1));
        assert_eq!(tracker.leaders(), HashSet::from([2]));
        assert!((tracker.crown_probability(2, 15.0, sim_hz) - 0.0).abs() < 1e-9);
        assert!((tracker.crown_probability(2, 16.0, sim_hz) - 0.5).abs() < 1e-9);
    }
}
