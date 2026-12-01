//! Active opponent shot tracking and contact position history.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use crate::protocol::{angle_delta_deg, canon_f64_bits, Point};

const FLIGHT_TTL: f64 = 180.0;
const MAX_FLIGHTS: usize = 512;
const SHOOTER_RING_SLOTS: usize = 16;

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
    pub initial_acc: Option<(f64, f64)>,
}

impl Flight {
    pub fn new(signal: ShotSignal, origin: Point, started: f64) -> Self {
        Self {
            signal,
            origin,
            started,
            initial_acc: None,
        }
    }

    /// Estimate a lower bound on elapsed frames with fixed slack for packet timing.
    pub fn elapsed_frames(&self, now: f64, hz: f64) -> f64 {
        ((now - self.started) * hz - 10.0).max(0.0)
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

#[derive(Debug, Clone, Copy)]
struct ShooterRing {
    cursor: usize,
    signals: [Option<ShotSignal>; SHOOTER_RING_SLOTS],
    slot_acc: [(f64, f64); SHOOTER_RING_SLOTS],
}

impl Default for ShooterRing {
    fn default() -> Self {
        Self {
            cursor: 0,
            signals: [None; SHOOTER_RING_SLOTS],
            slot_acc: [(0.0, 0.0); SHOOTER_RING_SLOTS],
        }
    }
}

fn signals_match(launched: ShotSignal, target: ShotSignal) -> bool {
    if launched.shooter != target.shooter {
        return false;
    }
    if target.shot_id.is_some() && target.shot_id != Some(0) {
        launched.shot_id == target.shot_id && launched.round_id == target.round_id
    } else {
        (launched.shot_id.is_none() || launched.shot_id == Some(0))
            && angle_delta_deg(launched.angle, target.angle).abs() <= 0.01
            && (launched.speed - target.speed).abs() <= 1e-4
    }
}

#[derive(Debug, Default)]
pub struct FlightTracker {
    flights: Vec<(Flight, Vec<TargetLock>)>,
    previous_positions: HashMap<u32, (Point, f64)>,
    shooter_rings: HashMap<u32, ShooterRing>,
}

impl FlightTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn launch(&mut self, flight: Flight) {
        let _ = self.launch_with_acc(flight, None);
    }

    pub fn launch_with_acc(&mut self, mut flight: Flight, launch_acc: Option<(f64, f64)>) -> Flight {
        if let Some(entry) = self.flights.iter_mut().find(|(f, _)| *f == flight) {
            entry.1.clear();
            return flight;
        }
        let ring = self
            .shooter_rings
            .entry(flight.signal.shooter)
            .or_default();
        ring.cursor = (ring.cursor + 1) % SHOOTER_RING_SLOTS;
        let slot = ring.cursor;
        let is_debris = flight.signal.shot_id == Some(0)
            || (flight.signal.shot_id.is_none()
                && flight.signal.speed > 0.0
                && flight.signal.speed < 4.5);
        let prev_sig = ring.signals[slot].replace(flight.signal);
        if is_debris {
            flight.initial_acc = if prev_sig.is_none() {
                Some(ring.slot_acc[slot])
            } else {
                None
            };
        } else {
            flight.initial_acc = None;
            if let Some(acc) = launch_acc {
                ring.slot_acc[slot] = acc;
            }
        }
        if let Some(evicted) = prev_sig {
            if let Some(pos) = self
                .flights
                .iter()
                .position(|(f, _)| signals_match(f.signal, evicted))
            {
                self.flights.remove(pos);
            }
        }
        self.flights.push((flight, Vec::new()));
        if self.flights.len() > MAX_FLIGHTS {
            self.flights.remove(0);
        }
        flight
    }

    pub fn finish(&mut self, signal: ShotSignal) -> Option<Flight> {
        self.finish_with_acc(signal, None)
    }

    pub fn finish_with_acc(
        &mut self,
        signal: ShotSignal,
        end_acc: Option<(f64, f64)>,
    ) -> Option<Flight> {
        if let Some(ring) = self.shooter_rings.get_mut(&signal.shooter) {
            for offset in 0..SHOOTER_RING_SLOTS {
                let slot = (ring.cursor + 1 + offset) % SHOOTER_RING_SLOTS;
                if let Some(launched) = ring.signals[slot] {
                    if signals_match(launched, signal) {
                        ring.signals[slot] = None;
                        if let Some(acc) = end_acc {
                            ring.slot_acc[slot] = acc;
                        }
                        break;
                    }
                }
            }
        }
        let idx = self
            .flights
            .iter()
            .position(|(flight, _)| signals_match(flight.signal, signal))?;
        Some(self.flights.remove(idx).0)
    }

    pub fn active(&mut self, now: f64) -> Vec<Flight> {
        self.flights.retain(|(flight, _)| now - flight.started < FLIGHT_TTL);
        for (_, locks) in &mut self.flights {
            locks.retain(|l| l.expires > now);
        }
        self.flights.iter().map(|(f, _)| *f).collect()
    }

    pub fn lock(&mut self, flight: Flight, target: TargetLock) {
        if let Some((_, locks)) = self.flights.iter_mut().find(|(f, _)| *f == flight) {
            if let Some(cur) = locks.iter_mut().find(|l| l.player_id == target.player_id) {
                if target.expires < cur.expires {
                    *cur = target;
                }
            } else {
                locks.push(target);
            }
        }
    }

    pub fn locks(&self, now: f64) -> Vec<TargetLock> {
        self.flights
            .iter()
            .flat_map(|(_, locks)| locks.iter().copied())
            .filter(|l| l.expires > now)
            .collect()
    }

    pub fn player_moved(&mut self, player_id: u32, previous: Point, now: f64) {
        self.previous_positions.insert(player_id, (previous, now + 0.5));
        for (_, locks) in &mut self.flights {
            locks.retain(|l| l.player_id != player_id);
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
        for ring in self.shooter_rings.values_mut() {
            ring.cursor = 0;
            ring.signals = [None; SHOOTER_RING_SLOTS];
        }
    }
}
