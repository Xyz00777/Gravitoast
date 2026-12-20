//! Opt-in spawn-zone classification telemetry and self-kill experiment state.

use crate::json::JsonValue;
use crate::protocol::{Planet, Point};
use crate::spawn_zones::{SpawnZone, SpawnZoneHit, SpawnZoneMap};
use crate::strategy::ShotPlan;

mod telemetry;
use telemetry::print_event;

/// Maximum score cutoff for immediate (pre-shot) tail self-kill.
/// Below ~0.60 (~worst 10% of spawns), expected kill/min drops enough for a ~12-frame
/// uphill self-kill to beat playing out the spawn.
pub const IMMEDIATE_SELF_KILL_MAX_SCORE: f64 = 0.60;
/// Do not throw away an easy point-blank kill with an immediate self-kill.
pub const IMMEDIATE_SELF_KILL_MIN_ENEMY_DIST: f64 = 450.0;
/// Maximum acceptable self-kill flight time (server frames) for immediate rerolls.
pub const IMMEDIATE_SELF_KILL_MAX_FLIGHT_FRAMES: f64 = 20.0;
/// Maximum acceptable self-kill flight time (server frames) for post-shot rerolls.
pub const AFTER_SHOT_SELF_KILL_MAX_FLIGHT_FRAMES: f64 = 24.0;
/// Upper bound on socket-readiness deferrals for a cached self-kill plan (prevents livelock).
pub const MAX_SELF_KILL_DEFERRALS: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfKillMode {
    Off,
    Immediate,
    AfterShot,
}

impl SelfKillMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "off" => Some(Self::Off),
            "immediate" => Some(Self::Immediate),
            "after-shot" | "after_shot" => Some(Self::AfterShot),
            _ => None,
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

#[derive(Debug, Clone)]
struct SpawnLife {
    life_id: u64,
    round_epoch: usize,
    round_id: u32,
    origin: Point,
    started_at: f64,
    shots_fired: usize,
    self_kill_tried: bool,
    self_kill_launched: bool,
    launched_self_kill: Option<(f64, f64)>,
    cached_plan: Option<Option<ShotPlan>>,
    pending_deferrals: u8,
    classified: bool,
    zone: Option<SpawnZone>,
    hit: Option<SpawnZoneHit>,
}

#[derive(Debug)]
pub struct SpawnZoneExperiment {
    telemetry: bool,
    self_kill_mode: SelfKillMode,
    map: Option<SpawnZoneMap>,
    map_round_epoch: usize,
    map_planets: Vec<Planet>,
    life: Option<SpawnLife>,
    next_life_id: u64,
}

impl SpawnZoneExperiment {
    pub fn new(telemetry: bool, self_kill_mode: SelfKillMode) -> Self {
        Self {
            telemetry: telemetry || self_kill_mode.is_enabled(),
            self_kill_mode,
            map: None,
            map_round_epoch: 0,
            map_planets: Vec::new(),
            life: None,
            next_life_id: 1,
        }
    }

    pub fn on_round_reset(
        &mut self,
        now: f64,
        reason: &str,
        planets_unchanged: bool,
        new_round_epoch: usize,
        new_round_id: u32,
        current_own_pos: Option<Point>,
    ) {
        if !self.telemetry {
            return;
        }
        // In reinitialize(), server sends PlayerPos -> Planets -> RoundId.
        // If RoundId arrives right after Planets with identical layout and an untouched
        // fresh life at the same position, just rebind the epoch/round metadata.
        if planets_unchanged && self.map.is_some() {
            self.map_round_epoch = new_round_epoch;
            if let Some(life) = self.life.as_mut() {
                if life.shots_fired == 0
                    && !life.self_kill_tried
                    && current_own_pos.is_some_and(|p| p.dist(life.origin) <= 1.0)
                {
                    life.round_epoch = new_round_epoch;
                    life.round_id = new_round_id;
                    self.classify_active_life(now);
                    return;
                }
            }
        }
        self.finish_life(now, reason);
        if !planets_unchanged {
            self.map = None;
            self.map_round_epoch = 0;
            self.map_planets.clear();
        } else {
            self.map_round_epoch = new_round_epoch;
        }
        if let Some(pos) = current_own_pos {
            self.start_life(new_round_epoch, new_round_id, pos, now);
        }
    }

    pub fn on_planets(&mut self, planets: &[Planet], round_epoch: usize, round_id: u32, now: f64) {
        if !self.telemetry {
            return;
        }
        if self.map.is_some() && self.map_planets == planets {
            self.map_round_epoch = round_epoch;
            self.classify_active_life(now);
            return;
        }
        self.map = SpawnZoneMap::build(planets);
        if let Some(map) = self.map.as_ref() {
            self.map_round_epoch = round_epoch;
            self.map_planets = planets.to_vec();
            let mut fields = vec![
                ("timestamp".to_string(), JsonValue::Float(now)),
                ("round_id".to_string(), JsonValue::Int(round_id as i64)),
                (
                    "round_epoch".to_string(),
                    JsonValue::Int(round_epoch as i64),
                ),
                (
                    "planet_count".to_string(),
                    JsonValue::Int(planets.len() as i64),
                ),
                ("step".to_string(), JsonValue::Float(map.step)),
            ];
            if let JsonValue::Object(inner) = map.to_json() {
                fields.extend(inner);
            }
            print_event("NW_SPAWN_ZONES", &fields);
        } else {
            self.map_round_epoch = 0;
            self.map_planets.clear();
        }
        self.classify_active_life(now);
    }

    pub fn on_spawn(&mut self, round_epoch: usize, round_id: u32, origin: Point, now: f64) {
        if !self.telemetry {
            return;
        }
        self.finish_life(now, "respawn");
        self.start_life(round_epoch, round_id, origin, now);
    }

    fn start_life(&mut self, round_epoch: usize, round_id: u32, origin: Point, now: f64) {
        let life_id = self.next_life_id;
        self.next_life_id = self.next_life_id.wrapping_add(1).max(1);
        self.life = Some(SpawnLife {
            life_id,
            round_epoch,
            round_id,
            origin,
            started_at: now,
            shots_fired: 0,
            self_kill_tried: false,
            self_kill_launched: false,
            launched_self_kill: None,
            cached_plan: None,
            pending_deferrals: 0,
            classified: false,
            zone: None,
            hit: None,
        });
        self.classify_active_life(now);
    }

    pub fn note_shot_sent(&mut self) {
        if let Some(life) = self.life.as_mut() {
            life.shots_fired = life.shots_fired.saturating_add(1);
        }
    }

    /// True if the active life is currently eligible to attempt a self-kill shot
    /// (used to allow local energy estimation to trigger even when all enemies are locked).
    pub fn wants_self_kill_now(&self) -> bool {
        self.eligible_ignoring_context()
    }

    fn eligible_ignoring_context(&self) -> bool {
        let Some(life) = self.life.as_ref() else {
            return false;
        };
        if !life.classified
            || life.zone != Some(SpawnZone::KillSelf)
            || life.self_kill_tried
            || life.self_kill_launched
        {
            return false;
        }
        match self.self_kill_mode {
            SelfKillMode::Off => false,
            SelfKillMode::Immediate => {
                life.shots_fired == 0
                    && life
                        .hit
                        .is_some_and(|hit| hit.score <= IMMEDIATE_SELF_KILL_MAX_SCORE)
            }
            SelfKillMode::AfterShot => life.shots_fired >= 1,
        }
    }

    pub fn self_kill_eligible(
        &self,
        nearest_enemy_dist: f64,
        debris_would_evict_primary: bool,
    ) -> bool {
        if !self.eligible_ignoring_context() || debris_would_evict_primary {
            return false;
        }
        match self.self_kill_mode {
            SelfKillMode::Off => false,
            SelfKillMode::Immediate => nearest_enemy_dist > IMMEDIATE_SELF_KILL_MIN_ENEMY_DIST,
            SelfKillMode::AfterShot => true,
        }
    }

    pub fn max_self_kill_flight_frames(&self) -> f64 {
        match self.self_kill_mode {
            SelfKillMode::Immediate => IMMEDIATE_SELF_KILL_MAX_FLIGHT_FRAMES,
            SelfKillMode::AfterShot | SelfKillMode::Off => AFTER_SHOT_SELF_KILL_MAX_FLIGHT_FRAMES,
        }
    }

    /// Return the cached self-kill plan for this life, computing it at most once.
    pub fn get_or_compute_self_kill_plan<F>(&mut self, compute: F) -> Option<ShotPlan>
    where
        F: FnOnce() -> Option<ShotPlan>,
    {
        let max_ff = self.max_self_kill_flight_frames();
        let life = self.life.as_mut()?;
        if let Some(ref cached) = life.cached_plan {
            return cached.clone();
        }
        let plan = compute().filter(|p| p.flight_frames <= max_ff);
        life.cached_plan = Some(plan.clone());
        plan
    }

    /// Record a socket-readiness deferral. Returns `true` if the caller may defer once more,
    /// or `false` if the deferral cap has been reached (caller should send immediately).
    pub fn try_defer_self_kill(&mut self) -> bool {
        let Some(life) = self.life.as_mut() else {
            return false;
        };
        if life.pending_deferrals < MAX_SELF_KILL_DEFERRALS {
            life.pending_deferrals += 1;
            true
        } else {
            false
        }
    }

    /// Check whether a `ShotBegin`/`ShotFin` `(angle, speed)` matches our launched self-kill shot.
    pub fn is_active_self_kill(&self, angle: f64, speed: f64) -> bool {
        self.life.as_ref().is_some_and(|life| {
            life.launched_self_kill
                .is_some_and(|(a, s)| (a - angle).abs() <= 1e-2 && (s - speed).abs() <= 1e-4)
        })
    }

    pub fn mark_self_kill_no_plan(&mut self, now: f64, reason: &str) {
        let Some(life) = self.life.as_mut() else {
            return;
        };
        if life.self_kill_tried {
            return;
        }
        life.self_kill_tried = true;
        let fields = vec![
            ("timestamp".to_string(), JsonValue::Float(now)),
            ("round_id".to_string(), JsonValue::Int(life.round_id as i64)),
            (
                "round_epoch".to_string(),
                JsonValue::Int(life.round_epoch as i64),
            ),
            ("life_id".to_string(), JsonValue::Int(life.life_id as i64)),
            ("x".to_string(), JsonValue::Float(life.origin.x)),
            ("y".to_string(), JsonValue::Float(life.origin.y)),
            ("result".to_string(), JsonValue::Str("no_plan".to_string())),
            ("reason".to_string(), JsonValue::Str(reason.to_string())),
        ];
        print_event("NW_SELF_KILL", &fields);
    }

    pub fn mark_self_kill_launched(
        &mut self,
        now: f64,
        angle: f64,
        speed: f64,
        flight_frames: f64,
    ) {
        let Some(life) = self.life.as_mut() else {
            return;
        };
        life.self_kill_tried = true;
        life.self_kill_launched = true;
        life.launched_self_kill = Some((angle, speed));
        let fields = vec![
            ("timestamp".to_string(), JsonValue::Float(now)),
            ("round_id".to_string(), JsonValue::Int(life.round_id as i64)),
            (
                "round_epoch".to_string(),
                JsonValue::Int(life.round_epoch as i64),
            ),
            ("life_id".to_string(), JsonValue::Int(life.life_id as i64)),
            ("x".to_string(), JsonValue::Float(life.origin.x)),
            ("y".to_string(), JsonValue::Float(life.origin.y)),
            ("result".to_string(), JsonValue::Str("launched".to_string())),
            ("angle".to_string(), JsonValue::Float(angle)),
            ("speed".to_string(), JsonValue::Float(speed)),
            ("flight_frames".to_string(), JsonValue::Float(flight_frames)),
        ];
        print_event("NW_SELF_KILL", &fields);
    }
}

#[cfg(test)]
#[path = "spawn_zone_experiment_tests.rs"]
mod tests;
