//! Active opponent shot tracking and contact position history.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::protocol::{angle_delta_deg, canon_f64_bits, Point};

const FLIGHT_TTL: f64 = 180.0;
const MAX_FLIGHTS: usize = 128;

#[derive(Debug, Clone, Copy)]
pub struct ShotSignal {
    pub shooter: u32,
    pub angle: f64,
    pub speed: f64,
    pub shot_id: Option<u64>,
    pub round_id: Option<u32>,
}

impl PartialEq for ShotSignal {
    fn eq(&self, other: &Self) -> bool {
        self.shooter == other.shooter
            && self.angle == other.angle
            && self.speed == other.speed
            && self.shot_id == other.shot_id
            && self.round_id == other.round_id
    }
}

impl Eq for ShotSignal {}

impl Hash for ShotSignal {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.shooter.hash(state);
        canon_f64_bits(self.angle).hash(state);
        canon_f64_bits(self.speed).hash(state);
        self.shot_id.hash(state);
        self.round_id.hash(state);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Flight {
    pub signal: ShotSignal,
    pub origin: Point,
    pub started: f64,
}

impl Flight {
    pub fn new(signal: ShotSignal, origin: Point, started: f64) -> Self {
        Self {
            signal,
            origin,
            started,
        }
    }

    /// Estimate a lower bound on elapsed frames with slack for packet timing and jitter.
    pub fn elapsed_frames(&self, now: f64, hz: f64) -> f64 {
        (now - self.started - 0.35).max(0.0) * hz * 0.8
    }
}

impl PartialEq for Flight {
    fn eq(&self, other: &Self) -> bool {
        self.signal == other.signal
            && self.origin == other.origin
            && self.started == other.started
    }
}

impl Eq for Flight {}

impl Hash for Flight {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.signal.hash(state);
        self.origin.hash(state);
        canon_f64_bits(self.started).hash(state);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetLock {
    pub player_id: u32,
    pub expires: f64,
}

#[derive(Debug, Default)]
pub struct FlightTracker {
    flights: Vec<(Flight, Option<TargetLock>)>,
    previous_positions: HashMap<u32, (Point, f64)>,
}

impl FlightTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn launch(&mut self, flight: Flight) {
        if let Some(entry) = self.flights.iter_mut().find(|(f, _)| *f == flight) {
            entry.1 = None;
        } else {
            self.flights.push((flight, None));
            if self.flights.len() > MAX_FLIGHTS {
                self.flights.remove(0);
            }
        }
    }

    pub fn finish(&mut self, signal: ShotSignal) -> Option<Flight> {
        let idx = self.flights.iter().position(|(flight, _)| {
            let launched = flight.signal;
            if launched.shooter != signal.shooter {
                return false;
            }
            if signal.shot_id.is_some() {
                launched.shot_id == signal.shot_id && launched.round_id == signal.round_id
            } else {
                launched.shot_id.is_none()
                    && angle_delta_deg(launched.angle, signal.angle).abs() <= 0.01
                    && (launched.speed - signal.speed).abs() <= 1e-4
            }
        })?;
        Some(self.flights.remove(idx).0)
    }

    pub fn active(&mut self, now: f64) -> Vec<Flight> {
        self.flights.retain(|(flight, _)| now - flight.started < FLIGHT_TTL);
        for (_, lock) in &mut self.flights {
            if let Some(l) = lock {
                if l.expires <= now {
                    *lock = None;
                }
            }
        }
        self.flights.iter().map(|(f, _)| *f).collect()
    }

    pub fn lock(&mut self, flight: Flight, target: TargetLock) {
        if let Some((_, lock)) = self.flights.iter_mut().find(|(f, _)| *f == flight) {
            let replace = match lock {
                None => true,
                Some(cur) => target.expires < cur.expires,
            };
            if replace {
                *lock = Some(target);
            }
        }
    }

    pub fn locks(&self, now: f64) -> Vec<TargetLock> {
        self.flights
            .iter()
            .filter_map(|(_, lock)| lock.filter(|l| l.expires > now))
            .collect()
    }

    pub fn player_moved(&mut self, player_id: u32, previous: Point, now: f64) {
        self.previous_positions.insert(player_id, (previous, now + 0.5));
        for (_, lock) in &mut self.flights {
            if let Some(l) = lock {
                if l.player_id == player_id {
                    *lock = None;
                }
            }
        }
    }

    pub fn contact_positions(&self, current: &[Point], now: f64) -> Vec<Point> {
        let mut out = current.to_vec();
        for (pt, expires) in self.previous_positions.values() {
            if *expires > now {
                out.push(*pt);
            }
        }
        out
    }

    pub fn clear(&mut self) {
        self.flights.clear();
        self.previous_positions.clear();
    }
}
