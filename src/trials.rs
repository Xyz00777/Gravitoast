//! Instrumented trial server preparation, process supervision, shot-lifecycle
//! telemetry parsing/validation, intended-target accuracy, and handout scorecards.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::json::JsonValue;
use crate::planet_eval::compare_planet_tuples;
use crate::protocol::{angle_delta_deg, Planet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrialError {
    AnchorError(String),
    ShotArtifactError(String),
    ScorecardError(String),
    ProcessError(String),
}

impl fmt::Display for TrialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AnchorError(msg) => write!(f, "TestServerAnchorError: {msg}"),
            Self::ShotArtifactError(msg) => write!(f, "ShotArtifactError: {msg}"),
            Self::ScorecardError(msg) => write!(f, "ScorecardError: {msg}"),
            Self::ProcessError(msg) => write!(f, "ProcessError: {msg}"),
        }
    }
}

impl std::error::Error for TrialError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScoreKind {
    Primary,
    Debris,
}

impl ScoreKind {
    pub fn from_str_val(s: &str) -> Result<Self, TrialError> {
        match s {
            "primary" => Ok(Self::Primary),
            "debris" => Ok(Self::Debris),
            other => Err(TrialError::ShotArtifactError(format!(
                "unknown score kind: {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotLaunch {
    pub shot_id: u64,
    pub player: i64,
    pub slot: i64,
    pub round_id: u64,
    pub tick: u64,
    pub angle: f64,
    pub speed: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub name: String,
    pub kind: String,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotTerminal {
    pub reason: String,
    pub tick: u64,
    pub round_id: u64,
    pub path_points: usize,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotHit {
    pub shot_id: u64,
    pub tick: u64,
    pub round_id: u64,
    pub shooter: i64,
    pub victim: i64,
    pub self_hit: bool,
    pub hit_prefix_length: usize,
    pub victim_x: f64,
    pub victim_y: f64,
    pub substep: i64,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebrisHit {
    pub debris_id: u64,
    pub tick: u64,
    pub round_id: u64,
    pub shooter: i64,
    pub victim: i64,
    pub self_hit: bool,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreAward {
    pub tick: u64,
    pub round_id: u64,
    pub kind: ScoreKind,
    pub shot_id: Option<u64>,
    pub debris_id: Option<u64>,
    pub shooter: i64,
    pub victim: i64,
    pub points: i64,
    pub shooter_name: String,
    pub victim_name: String,
    pub sequence: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotRecord {
    pub shot_id: u64,
    pub player: i64,
    pub slot: i64,
    pub round_id: u64,
    pub tick: u64,
    pub angle: f64,
    pub speed: f64,
    pub origin_x: f64,
    pub origin_y: f64,
    pub name: String,
    pub status: String,
    pub first_terminal: Option<String>,
    pub path_points: usize,
    pub actual_hit_target_ids: Vec<i64>,
    pub opponent_hit: bool,
    pub self_hit: bool,
    pub hit_prefix_length: Option<usize>,
    pub victim_x: Option<f64>,
    pub victim_y: Option<f64>,
    pub hit_substep: Option<i64>,
    pub path: Option<Vec<(f64, f64)>>,
    pub hit_events: Vec<ShotHit>,
    pub score_awards: usize,
}

impl ShotRecord {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("shot_id".to_string(), JsonValue::Int(self.shot_id as i64)),
            ("player".to_string(), JsonValue::Int(self.player)),
            ("slot".to_string(), JsonValue::Int(self.slot)),
            ("round_id".to_string(), JsonValue::Int(self.round_id as i64)),
            ("tick".to_string(), JsonValue::Int(self.tick as i64)),
            ("angle".to_string(), JsonValue::Float(self.angle)),
            ("speed".to_string(), JsonValue::Float(self.speed)),
            ("origin_x".to_string(), JsonValue::Float(self.origin_x)),
            ("origin_y".to_string(), JsonValue::Float(self.origin_y)),
            ("name".to_string(), JsonValue::Str(self.name.clone())),
            ("status".to_string(), JsonValue::Str(self.status.clone())),
            (
                "first_terminal".to_string(),
                match &self.first_terminal {
                    Some(t) => JsonValue::Str(t.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "path_points".to_string(),
                JsonValue::Int(self.path_points as i64),
            ),
            (
                "actual_hit_target_ids".to_string(),
                JsonValue::Array(
                    self.actual_hit_target_ids
                        .iter()
                        .map(|&id| JsonValue::Int(id))
                        .collect(),
                ),
            ),
            (
                "opponent_hit".to_string(),
                JsonValue::Bool(self.opponent_hit),
            ),
            ("self_hit".to_string(), JsonValue::Bool(self.self_hit)),
            (
                "hit_prefix_length".to_string(),
                match self.hit_prefix_length {
                    Some(v) => JsonValue::Int(v as i64),
                    None => JsonValue::Null,
                },
            ),
            (
                "victim_x".to_string(),
                match self.victim_x {
                    Some(v) => JsonValue::Float(v),
                    None => JsonValue::Null,
                },
            ),
            (
                "victim_y".to_string(),
                match self.victim_y {
                    Some(v) => JsonValue::Float(v),
                    None => JsonValue::Null,
                },
            ),
            (
                "hit_substep".to_string(),
                match self.hit_substep {
                    Some(v) => JsonValue::Int(v),
                    None => JsonValue::Null,
                },
            ),
            (
                "path".to_string(),
                match &self.path {
                    Some(pts) => JsonValue::Array(
                        pts.iter()
                            .map(|&(x, y)| {
                                JsonValue::Array(vec![JsonValue::Float(x), JsonValue::Float(y)])
                            })
                            .collect(),
                    ),
                    None => JsonValue::Null,
                },
            ),
            (
                "score_awards".to_string(),
                JsonValue::Int(self.score_awards as i64),
            ),
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlanetRecord {
    pub round_id: u64,
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub mass: f64,
}

impl PlanetRecord {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("round_id".to_string(), JsonValue::Int(self.round_id as i64)),
            ("x".to_string(), JsonValue::Float(self.x)),
            ("y".to_string(), JsonValue::Float(self.y)),
            ("radius".to_string(), JsonValue::Float(self.radius)),
            ("mass".to_string(), JsonValue::Float(self.mass)),
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TerminalCounts {
    pub player: usize,
    pub planet: usize,
    pub bounds: usize,
    pub trace_cap: usize,
}

impl TerminalCounts {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("player".to_string(), JsonValue::Int(self.player as i64)),
            ("planet".to_string(), JsonValue::Int(self.planet as i64)),
            ("bounds".to_string(), JsonValue::Int(self.bounds as i64)),
            (
                "trace_cap".to_string(),
                JsonValue::Int(self.trace_cap as i64),
            ),
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatusCounts {
    pub resolved: usize,
    pub round_reset: usize,
    pub slot_reuse: usize,
    pub unresolved: usize,
}

impl StatusCounts {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            ("resolved".to_string(), JsonValue::Int(self.resolved as i64)),
            (
                "round_reset".to_string(),
                JsonValue::Int(self.round_reset as i64),
            ),
            (
                "slot_reuse".to_string(),
                JsonValue::Int(self.slot_reuse as i64),
            ),
            (
                "unresolved".to_string(),
                JsonValue::Int(self.unresolved as i64),
            ),
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShotSummary {
    pub server_launches: usize,
    pub resolved_launches: usize,
    pub censored_launches: usize,
    pub opponent_hit_shots: usize,
    pub self_hit_shots: usize,
    pub opponent_hit_rate: Option<f64>,
    pub terminal_counts: TerminalCounts,
    pub status_counts: StatusCounts,
    pub score_rows: usize,
    pub primary_score_rows: usize,
    pub debris_score_rows: usize,
    pub reconciled_score_rows: usize,
    pub debris_hit_events: usize,
}

#[derive(Debug, Clone, Default)]
pub struct RawShotEvents {
    pub launches: Vec<ShotLaunch>,
    pub terminals: Vec<(u64, ShotTerminal)>,
    pub hits: Vec<(u64, Vec<ShotHit>)>,
    pub paths: Vec<(u64, Vec<(f64, f64)>)>,
    pub censored: Vec<(u64, String)>,
    pub debris_hits: Vec<DebrisHit>,
    pub score_awards: Vec<ScoreAward>,
}

fn parse_u64(value: &str, field: &str) -> Result<u64, TrialError> {
    value
        .parse::<u64>()
        .map_err(|_| TrialError::ShotArtifactError(format!("invalid integer {field}: {value}")))
}

fn parse_i64(value: &str, field: &str) -> Result<i64, TrialError> {
    value
        .parse::<i64>()
        .map_err(|_| TrialError::ShotArtifactError(format!("invalid integer {field}: {value}")))
}

fn parse_usize(value: &str, field: &str) -> Result<usize, TrialError> {
    value
        .parse::<usize>()
        .map_err(|_| TrialError::ShotArtifactError(format!("invalid integer {field}: {value}")))
}

fn parse_finite(value: &str, field: &str) -> Result<f64, TrialError> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| TrialError::ShotArtifactError(format!("invalid number {field}: {value}")))?;
    if !parsed.is_finite() {
        return Err(TrialError::ShotArtifactError(format!("non-finite {field}")));
    }
    Ok(parsed)
}

pub fn normalize_shot_events(
    raw: &RawShotEvents,
    trace_enabled: bool,
) -> Result<(Vec<ShotRecord>, ShotSummary), TrialError> {
    let mut terminals: HashMap<u64, &ShotTerminal> = HashMap::new();
    for (sid, term) in &raw.terminals {
        terminals.insert(*sid, term);
    }
    let mut hits: HashMap<u64, &[ShotHit]> = HashMap::new();
    for (sid, list) in &raw.hits {
        hits.insert(*sid, list.as_slice());
    }
    let mut paths: HashMap<u64, &[(f64, f64)]> = HashMap::new();
    for (sid, pts) in &raw.paths {
        paths.insert(*sid, pts.as_slice());
    }
    let mut censored: HashMap<u64, &str> = HashMap::new();
    for (sid, reason) in &raw.censored {
        censored.insert(*sid, reason.as_str());
    }

    for (sid, term) in &terminals {
        if term.reason == "player" && hits.get(sid).is_none_or(|h| h.is_empty()) {
            return Err(TrialError::ShotArtifactError(
                "player terminal is missing hit attribution".to_string(),
            ));
        }
    }

    let mut primary_score_keys: HashMap<(Option<u64>, u64, u64, i64, i64), usize> = HashMap::new();
    let mut debris_score_keys: HashMap<(Option<u64>, u64, u64, i64, i64), usize> = HashMap::new();
    for score in &raw.score_awards {
        match score.kind {
            ScoreKind::Primary => {
                *primary_score_keys
                    .entry((
                        score.shot_id,
                        score.tick,
                        score.round_id,
                        score.shooter,
                        score.victim,
                    ))
                    .or_default() += 1;
            }
            ScoreKind::Debris => {
                *debris_score_keys
                    .entry((
                        score.debris_id,
                        score.tick,
                        score.round_id,
                        score.shooter,
                        score.victim,
                    ))
                    .or_default() += 1;
            }
        }
    }

    let mut primary_hit_keys: HashMap<(Option<u64>, u64, u64, i64, i64), usize> = HashMap::new();
    for rows in hits.values() {
        for h in *rows {
            if !h.self_hit {
                *primary_hit_keys
                    .entry((Some(h.shot_id), h.tick, h.round_id, h.shooter, h.victim))
                    .or_default() += 1;
            }
        }
    }
    if primary_score_keys != primary_hit_keys {
        return Err(TrialError::ShotArtifactError(
            "score award has no matching opponent hit".to_string(),
        ));
    }

    let mut debris_hit_keys: HashMap<(Option<u64>, u64, u64, i64, i64), usize> = HashMap::new();
    for h in &raw.debris_hits {
        if !h.self_hit {
            *debris_hit_keys
                .entry((Some(h.debris_id), h.tick, h.round_id, h.shooter, h.victim))
                .or_default() += 1;
        }
    }
    if debris_score_keys != debris_hit_keys {
        return Err(TrialError::ShotArtifactError(
            "debris score award has no matching debris hit".to_string(),
        ));
    }

    let mut records = Vec::with_capacity(raw.launches.len());
    for launch in &raw.launches {
        let sid = launch.shot_id;
        let terminal = terminals.get(&sid).copied();
        let shot_hits = hits.get(&sid).copied().unwrap_or(&[]);
        if !shot_hits.is_empty() {
            let Some(term) = terminal else {
                return Err(TrialError::ShotArtifactError(
                    "hit must coincide with player/planet terminal".to_string(),
                ));
            };
            if term.reason != "player" && term.reason != "planet" {
                return Err(TrialError::ShotArtifactError(
                    "hit must coincide with player/planet terminal".to_string(),
                ));
            }
            if shot_hits.iter().any(|h| h.tick != term.tick) {
                return Err(TrialError::ShotArtifactError(
                    "hit must coincide with player/planet terminal".to_string(),
                ));
            }
            if shot_hits.iter().any(|h| h.sequence < term.sequence) {
                return Err(TrialError::ShotArtifactError(
                    "hit event precedes the first terminal".to_string(),
                ));
            }
            if shot_hits.iter().any(|h| {
                h.hit_prefix_length < 1
                    || h.hit_prefix_length > term.path_points
                    || !(0..25).contains(&h.substep)
            }) {
                return Err(TrialError::ShotArtifactError(
                    "hit prefix or substep outside bounds".to_string(),
                ));
            }
            if shot_hits.iter().any(|h| h.shooter != launch.player) {
                return Err(TrialError::ShotArtifactError(
                    "hit shooter differs from launch owner".to_string(),
                ));
            }
        }
        if let Some(term) = terminal {
            if term.reason == "player" && shot_hits.is_empty() {
                return Err(TrialError::ShotArtifactError(
                    "player terminal is missing hit attribution".to_string(),
                ));
            }
            if censored.contains_key(&sid) {
                return Err(TrialError::ShotArtifactError(
                    "resolved shot cannot also be censored".to_string(),
                ));
            }
        }
        let shot_path = paths.get(&sid).copied().unwrap_or(&[]);
        if trace_enabled && terminal.is_some_and(|t| shot_path.len() != t.path_points) {
            return Err(TrialError::ShotArtifactError(
                "trace point count differs from terminal".to_string(),
            ));
        }
        if !trace_enabled && !shot_path.is_empty() {
            return Err(TrialError::ShotArtifactError(
                "ordinary artifact unexpectedly contains trace".to_string(),
            ));
        }

        let mut opponent_targets: Vec<i64> = shot_hits
            .iter()
            .filter(|h| !h.self_hit)
            .map(|h| h.victim)
            .collect();
        opponent_targets.sort_unstable();
        opponent_targets.dedup();
        let first_hit = shot_hits.first();
        let score_count = raw
            .score_awards
            .iter()
            .filter(|s| s.kind == ScoreKind::Primary && s.shot_id == Some(sid))
            .count();

        let status = if terminal.is_some() {
            "resolved".to_string()
        } else {
            censored
                .get(&sid)
                .copied()
                .unwrap_or("unresolved")
                .to_string()
        };
        let opponent_hit = !opponent_targets.is_empty();
        let self_hit = shot_hits.iter().any(|h| h.self_hit);
        records.push(ShotRecord {
            shot_id: sid,
            player: launch.player,
            slot: launch.slot,
            round_id: launch.round_id,
            tick: launch.tick,
            angle: launch.angle,
            speed: launch.speed,
            origin_x: launch.origin_x,
            origin_y: launch.origin_y,
            name: launch.name.clone(),
            status,
            first_terminal: terminal.map(|t| t.reason.clone()),
            path_points: terminal.map_or(shot_path.len(), |t| t.path_points),
            actual_hit_target_ids: opponent_targets,
            opponent_hit,
            self_hit,
            hit_prefix_length: first_hit.map(|h| h.hit_prefix_length),
            victim_x: first_hit.map(|h| h.victim_x),
            victim_y: first_hit.map(|h| h.victim_y),
            hit_substep: first_hit.map(|h| h.substep),
            path: if trace_enabled && terminal.is_some() {
                Some(shot_path.to_vec())
            } else {
                None
            },
            hit_events: shot_hits.to_vec(),
            score_awards: score_count,
        });
    }

    let terminal_counts = TerminalCounts {
        player: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("player"))
            .count(),
        planet: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("planet"))
            .count(),
        bounds: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("bounds"))
            .count(),
        trace_cap: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("trace_cap"))
            .count(),
    };
    let status_counts = StatusCounts {
        resolved: records.iter().filter(|r| r.status == "resolved").count(),
        round_reset: records.iter().filter(|r| r.status == "round_reset").count(),
        slot_reuse: records.iter().filter(|r| r.status == "slot_reuse").count(),
        unresolved: records.iter().filter(|r| r.status == "unresolved").count(),
    };
    let resolved = status_counts.resolved;
    let opponent_hits = records
        .iter()
        .filter(|r| r.status == "resolved" && r.opponent_hit)
        .count();
    let self_hit_shots = records.iter().filter(|r| r.self_hit).count();
    let primary_scores = raw
        .score_awards
        .iter()
        .filter(|s| s.kind == ScoreKind::Primary)
        .count();
    let debris_scores = raw
        .score_awards
        .iter()
        .filter(|s| s.kind == ScoreKind::Debris)
        .count();

    let summary = ShotSummary {
        server_launches: records.len(),
        resolved_launches: resolved,
        censored_launches: records.len() - resolved,
        opponent_hit_shots: opponent_hits,
        self_hit_shots,
        opponent_hit_rate: if resolved > 0 {
            Some(opponent_hits as f64 / resolved as f64)
        } else {
            None
        },
        terminal_counts,
        status_counts,
        score_rows: raw.score_awards.len(),
        primary_score_rows: primary_scores,
        debris_score_rows: debris_scores,
        reconciled_score_rows: raw.score_awards.len(),
        debris_hit_events: raw.debris_hits.iter().filter(|h| !h.self_hit).count(),
    };
    Ok((records, summary))
}

pub fn parse_shot_events(
    output: &str,
    trace_enabled: bool,
) -> Result<(Vec<ShotRecord>, ShotSummary), TrialError> {
    let mut events = Vec::new();
    for line in output.lines() {
        if !(line.starts_with("BOTTEST_SHOT_")
            || line.starts_with("BOTTEST_ROUND")
            || line.starts_with("BOTTEST_SCORE")
            || line.starts_with("BOTTEST_DEBRIS_"))
        {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 3 {
            return Err(TrialError::ShotArtifactError(
                "malformed telemetry row".to_string(),
            ));
        }
        let seq = parse_u64(fields[1], "sequence")?;
        let tick = parse_u64(fields[2], "tick")?;
        events.push((seq, tick, fields[0], fields[3..].to_vec()));
    }

    let mut launches: HashMap<u64, ShotLaunch> = HashMap::new();
    let mut terminals: HashMap<u64, ShotTerminal> = HashMap::new();
    let mut hits: HashMap<u64, Vec<ShotHit>> = HashMap::new();
    let mut paths: HashMap<u64, Vec<(f64, f64)>> = HashMap::new();
    let mut censored: HashMap<u64, String> = HashMap::new();
    let mut debris_launches: HashSet<u64> = HashSet::new();
    let mut debris_hits: Vec<DebrisHit> = Vec::new();
    let mut score_awards: Vec<ScoreAward> = Vec::new();
    let mut last_sequence = 0u64;
    let mut last_tick = 0u64;
    let mut round_id = 1u64;
    let mut last_launch_id = 0u64;

    for (seq, tick, event, fields) in events {
        if seq <= last_sequence || tick < last_tick {
            return Err(TrialError::ShotArtifactError(
                "event sequence or tick order regressed".to_string(),
            ));
        }
        last_sequence = seq;
        last_tick = tick;

        match event {
            "BOTTEST_ROUND" => {
                if fields.len() != 1 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed round event".to_string(),
                    ));
                }
                let next_round = parse_u64(fields[0], "round")?;
                if next_round <= round_id {
                    return Err(TrialError::ShotArtifactError(
                        "round id did not increase".to_string(),
                    ));
                }
                if next_round != round_id + 1 {
                    return Err(TrialError::ShotArtifactError(
                        "round id skipped a round".to_string(),
                    ));
                }
                let unresolved: Vec<u64> = launches
                    .keys()
                    .copied()
                    .filter(|sid| !terminals.contains_key(sid) && !censored.contains_key(sid))
                    .collect();
                for sid in unresolved {
                    censored.insert(sid, "round_reset".to_string());
                }
                round_id = next_round;
            }
            "BOTTEST_DEBRIS_LAUNCH" => {
                if fields.len() != 4 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed debris launch".to_string(),
                    ));
                }
                let debris_round = parse_u64(fields[0], "debris round")?;
                let debris_id = parse_u64(fields[1], "debris_id")?;
                if debris_id == 0
                    || debris_launches.contains(&debris_id)
                    || debris_round != round_id
                {
                    return Err(TrialError::ShotArtifactError(
                        "invalid or duplicate debris ID".to_string(),
                    ));
                }
                debris_launches.insert(debris_id);
            }
            "BOTTEST_DEBRIS_HIT" => {
                if fields.len() != 5 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed debris hit".to_string(),
                    ));
                }
                let debris_round = parse_u64(fields[0], "debris round")?;
                let debris_id = parse_u64(fields[1], "debris_id")?;
                let shooter = parse_i64(fields[2], "debris shooter")?;
                let victim = parse_i64(fields[3], "debris victim")?;
                if !matches!(fields[4], "0" | "1")
                    || !debris_launches.contains(&debris_id)
                    || debris_round != round_id
                    || (shooter == victim) != (fields[4] == "1")
                {
                    return Err(TrialError::ShotArtifactError(
                        "debris hit lacks a valid debris launch".to_string(),
                    ));
                }
                debris_hits.push(DebrisHit {
                    debris_id,
                    tick,
                    round_id: debris_round,
                    shooter,
                    victim,
                    self_hit: fields[4] == "1",
                    sequence: seq,
                });
            }
            "BOTTEST_SCORE" => {
                if fields.len() != 9 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed score award".to_string(),
                    ));
                }
                let score_round = parse_u64(fields[0], "score round")?;
                let kind = ScoreKind::from_str_val(fields[1])?;
                let raw_shot_id = parse_u64(fields[2], "score shot_id")?;
                let raw_debris_id = parse_u64(fields[3], "score debris_id")?;
                let shooter = parse_i64(fields[4], "score shooter")?;
                let victim = parse_i64(fields[5], "score victim")?;
                let points = parse_i64(fields[6], "score points")?;
                let (shot_id_opt, debris_id_opt) = match kind {
                    ScoreKind::Primary => {
                        let launch = launches.get(&raw_shot_id);
                        if raw_shot_id == 0
                            || raw_debris_id != 0
                            || launch
                                .is_none_or(|l| l.player != shooter || l.round_id != score_round)
                            || shooter == victim
                        {
                            return Err(TrialError::ShotArtifactError(
                                "primary score award has invalid shot identity".to_string(),
                            ));
                        }
                        (Some(raw_shot_id), None)
                    }
                    ScoreKind::Debris => {
                        if raw_shot_id != 0
                            || !debris_launches.contains(&raw_debris_id)
                            || shooter == victim
                        {
                            return Err(TrialError::ShotArtifactError(
                                "debris score award has invalid debris identity".to_string(),
                            ));
                        }
                        (None, Some(raw_debris_id))
                    }
                };
                if score_round != round_id || points < 1 {
                    return Err(TrialError::ShotArtifactError(
                        "score award has invalid round or points".to_string(),
                    ));
                }
                score_awards.push(ScoreAward {
                    tick,
                    round_id: score_round,
                    kind,
                    shot_id: shot_id_opt,
                    debris_id: debris_id_opt,
                    shooter,
                    victim,
                    points,
                    shooter_name: fields[7].to_string(),
                    victim_name: fields[8].to_string(),
                    sequence: seq,
                });
            }
            "BOTTEST_SHOT_LAUNCH" => {
                if fields.len() != 10 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed shot launch".to_string(),
                    ));
                }
                let sid = parse_u64(fields[0], "shot_id")?;
                let launch = ShotLaunch {
                    shot_id: sid,
                    player: parse_i64(fields[1], "player")?,
                    slot: parse_i64(fields[2], "slot")?,
                    round_id: parse_u64(fields[3], "round")?,
                    tick,
                    angle: parse_finite(fields[4], "angle")?,
                    speed: parse_finite(fields[5], "speed")?,
                    origin_x: parse_finite(fields[6], "origin_x")?,
                    origin_y: parse_finite(fields[7], "origin_y")?,
                    name: fields[8].to_string(),
                    kind: fields[9].to_string(),
                    sequence: seq,
                };
                if sid <= last_launch_id
                    || launches.contains_key(&sid)
                    || launch.round_id != round_id
                    || launch.slot < 0
                {
                    return Err(TrialError::ShotArtifactError(
                        "invalid or duplicate shot launch".to_string(),
                    ));
                }
                if launch.kind != "primary" {
                    return Err(TrialError::ShotArtifactError(
                        "non-primary launch must not enter shot artifacts".to_string(),
                    ));
                }
                if !(0.0..=50.0).contains(&launch.speed) || !(0.0..360.0).contains(&launch.angle) {
                    return Err(TrialError::ShotArtifactError(
                        "launch angle or speed outside bounds".to_string(),
                    ));
                }
                let reused: Vec<u64> = launches
                    .values()
                    .filter(|prior| {
                        prior.player == launch.player
                            && prior.slot == launch.slot
                            && !terminals.contains_key(&prior.shot_id)
                            && !censored.contains_key(&prior.shot_id)
                    })
                    .map(|p| p.shot_id)
                    .collect();
                for pid in reused {
                    censored.insert(pid, "slot_reuse".to_string());
                }
                launches.insert(sid, launch);
                last_launch_id = sid;
            }
            "BOTTEST_SHOT_END" => {
                if fields.len() != 4 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed shot terminal".to_string(),
                    ));
                }
                let sid = parse_u64(fields[0], "shot_id")?;
                let term = ShotTerminal {
                    reason: fields[2].to_string(),
                    tick,
                    round_id: parse_u64(fields[1], "round")?,
                    path_points: parse_usize(fields[3], "path_points")?,
                    sequence: seq,
                };
                let Some(launch) = launches.get(&sid) else {
                    return Err(TrialError::ShotArtifactError(
                        "terminal before launch or duplicate terminal".to_string(),
                    ));
                };
                if terminals.contains_key(&sid) || censored.contains_key(&sid) {
                    return Err(TrialError::ShotArtifactError(
                        "terminal before launch or duplicate terminal".to_string(),
                    ));
                }
                if !matches!(
                    term.reason.as_str(),
                    "player" | "planet" | "bounds" | "trace_cap"
                ) || !(2..=2000).contains(&term.path_points)
                {
                    return Err(TrialError::ShotArtifactError(
                        "invalid terminal reason or path length".to_string(),
                    ));
                }
                if term.round_id != round_id || term.round_id != launch.round_id {
                    return Err(TrialError::ShotArtifactError(
                        "terminal round does not match launch".to_string(),
                    ));
                }
                if term.reason == "trace_cap" && term.path_points != 2000 {
                    return Err(TrialError::ShotArtifactError(
                        "trace cap must end at 2000 dots".to_string(),
                    ));
                }
                terminals.insert(sid, term);
            }
            "BOTTEST_SHOT_HIT" => {
                if fields.len() != 9 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed shot hit".to_string(),
                    ));
                }
                let sid = parse_u64(fields[0], "shot_id")?;
                let hit = ShotHit {
                    shot_id: sid,
                    tick,
                    round_id: parse_u64(fields[1], "round")?,
                    shooter: parse_i64(fields[2], "shooter")?,
                    victim: parse_i64(fields[3], "victim")?,
                    self_hit: fields[4] == "1",
                    hit_prefix_length: parse_usize(fields[5], "hit_prefix_length")?,
                    victim_x: parse_finite(fields[6], "victim_x")?,
                    victim_y: parse_finite(fields[7], "victim_y")?,
                    substep: parse_i64(fields[8], "substep")?,
                    sequence: seq,
                };
                if !matches!(fields[4], "0" | "1")
                    || !launches.contains_key(&sid)
                    || hit.round_id != round_id
                {
                    return Err(TrialError::ShotArtifactError(
                        "hit before launch or with invalid round/self flag".to_string(),
                    ));
                }
                if (hit.shooter == hit.victim) != hit.self_hit {
                    return Err(TrialError::ShotArtifactError(
                        "self-hit flag differs from player identity".to_string(),
                    ));
                }
                hits.entry(sid).or_default().push(hit);
            }
            "BOTTEST_SHOT_CENSOR" => {
                if fields.len() != 3 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed censor event".to_string(),
                    ));
                }
                let sid = parse_u64(fields[0], "shot_id")?;
                if !launches.contains_key(&sid)
                    || terminals.contains_key(&sid)
                    || censored.contains_key(&sid)
                    || parse_u64(fields[1], "round")? != round_id
                    || fields[2] != "slot_reuse"
                {
                    return Err(TrialError::ShotArtifactError(
                        "invalid censor event".to_string(),
                    ));
                }
                censored.insert(sid, fields[2].to_string());
            }
            "BOTTEST_SHOT_DOT" => {
                if fields.len() != 4 {
                    return Err(TrialError::ShotArtifactError(
                        "malformed path dot".to_string(),
                    ));
                }
                let dot_round = parse_u64(fields[0], "round")?;
                let sid = parse_u64(fields[1], "shot_id")?;
                let Some(launch) = launches.get(&sid) else {
                    return Err(TrialError::ShotArtifactError(
                        "unexpected trace dot".to_string(),
                    ));
                };
                if !trace_enabled {
                    return Err(TrialError::ShotArtifactError(
                        "unexpected trace dot".to_string(),
                    ));
                }
                if !terminals.contains_key(&sid) {
                    return Err(TrialError::ShotArtifactError(
                        "trace dot precedes terminal".to_string(),
                    ));
                }
                if dot_round != round_id || dot_round != launch.round_id {
                    return Err(TrialError::ShotArtifactError(
                        "trace dot has an invalid round".to_string(),
                    ));
                }
                paths.entry(sid).or_default().push((
                    parse_finite(fields[2], "dot_x")?,
                    parse_finite(fields[3], "dot_y")?,
                ));
            }
            other => {
                return Err(TrialError::ShotArtifactError(format!(
                    "unsupported telemetry event: {other}"
                )));
            }
        }
    }

    let mut sorted_launches: Vec<ShotLaunch> = launches.into_values().collect();
    sorted_launches.sort_by_key(|l| l.shot_id);
    let raw = RawShotEvents {
        launches: sorted_launches,
        terminals: terminals.into_iter().collect(),
        hits: hits.into_iter().collect(),
        paths: paths.into_iter().collect(),
        censored: censored.into_iter().collect(),
        debris_hits,
        score_awards,
    };
    normalize_shot_events(&raw, trace_enabled)
}

pub fn parse_planet_events(
    output: &str,
    trace_enabled: bool,
) -> Result<Vec<PlanetRecord>, TrialError> {
    let mut planets = Vec::new();
    let mut current_round = 0u64;
    for line in output.lines() {
        if !line.starts_with("BOTTEST_PLANET") {
            continue;
        }
        if !trace_enabled {
            return Err(TrialError::ShotArtifactError(
                "ordinary trial contains ground-truth planet telemetry".to_string(),
            ));
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != 6 {
            return Err(TrialError::ShotArtifactError(
                "malformed planet telemetry row".to_string(),
            ));
        }
        let round_id = parse_u64(fields[1], "planet round")?;
        let planet = PlanetRecord {
            round_id,
            x: parse_finite(fields[2], "planet x")?,
            y: parse_finite(fields[3], "planet y")?,
            radius: parse_finite(fields[4], "planet radius")?,
            mass: parse_finite(fields[5], "planet mass")?,
        };
        if round_id < current_round || round_id < 1 || planet.radius <= 0.0 || planet.mass <= 0.0 {
            return Err(TrialError::ShotArtifactError(
                "invalid planet layout ordering or dimensions".to_string(),
            ));
        }
        current_round = round_id;
        planets.push(planet);
    }
    if trace_enabled {
        let mut counts_by_round: HashMap<u64, usize> = HashMap::new();
        for p in &planets {
            *counts_by_round.entry(p.round_id).or_default() += 1;
        }
        if counts_by_round.values().any(|&c| c != 24) {
            return Err(TrialError::ShotArtifactError(
                "planet layout does not contain 24 records".to_string(),
            ));
        }
    }
    Ok(planets)
}

pub fn validate_shot_artifacts<'a>(
    records: &'a [ShotRecord],
    summary: &ShotSummary,
    expected_resolved_launches: Option<usize>,
) -> Result<&'a [ShotRecord], TrialError> {
    let ids: HashSet<u64> = records.iter().map(|r| r.shot_id).collect();
    if ids.len() != records.len() {
        return Err(TrialError::ShotArtifactError(
            "duplicate normalized shot IDs".to_string(),
        ));
    }
    if records.windows(2).any(|w| w[0].shot_id >= w[1].shot_id) {
        return Err(TrialError::ShotArtifactError(
            "normalized shot IDs are not strictly increasing".to_string(),
        ));
    }
    for row in records {
        if !matches!(
            row.status.as_str(),
            "resolved" | "round_reset" | "slot_reuse" | "unresolved"
        ) {
            return Err(TrialError::ShotArtifactError(
                "unknown normalized shot status".to_string(),
            ));
        }
        let is_resolved = matches!(
            row.first_terminal.as_deref(),
            Some("player" | "planet" | "bounds" | "trace_cap")
        );
        if (row.status == "resolved") != is_resolved {
            return Err(TrialError::ShotArtifactError(
                "shot status contradicts first terminal".to_string(),
            ));
        }
        if let Some(ref ft) = row.first_terminal {
            if !matches!(ft.as_str(), "player" | "planet" | "bounds" | "trace_cap") {
                return Err(TrialError::ShotArtifactError(
                    "unknown first terminal reason".to_string(),
                ));
            }
        }
        if row.status == "resolved" && !(2..=2000).contains(&row.path_points) {
            return Err(TrialError::ShotArtifactError(
                "resolved path point count outside bounds".to_string(),
            ));
        }
        if row.status != "resolved"
            && (row.opponent_hit || row.self_hit || !row.actual_hit_target_ids.is_empty())
        {
            return Err(TrialError::ShotArtifactError(
                "censored shots cannot count hits".to_string(),
            ));
        }
        if row.opponent_hit != !row.actual_hit_target_ids.is_empty() || row.path_points > 2000 {
            return Err(TrialError::ShotArtifactError(
                "normalized hit or path-point fields are inconsistent".to_string(),
            ));
        }
        if row.first_terminal.as_deref() == Some("player") && row.hit_events.is_empty() {
            return Err(TrialError::ShotArtifactError(
                "player terminal is missing hit attribution".to_string(),
            ));
        }
        let non_self_hits = row.hit_events.iter().filter(|h| !h.self_hit).count();
        if row.score_awards != non_self_hits {
            return Err(TrialError::ShotArtifactError(
                "primary score awards do not reconcile with actual hit events".to_string(),
            ));
        }
    }

    let resolved = records.iter().filter(|r| r.status == "resolved").count();
    let opponent_hits = records
        .iter()
        .filter(|r| r.status == "resolved" && r.opponent_hit)
        .count();
    let tc = TerminalCounts {
        player: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("player"))
            .count(),
        planet: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("planet"))
            .count(),
        bounds: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("bounds"))
            .count(),
        trace_cap: records
            .iter()
            .filter(|r| r.first_terminal.as_deref() == Some("trace_cap"))
            .count(),
    };
    let sc = StatusCounts {
        resolved,
        round_reset: records.iter().filter(|r| r.status == "round_reset").count(),
        slot_reuse: records.iter().filter(|r| r.status == "slot_reuse").count(),
        unresolved: records.iter().filter(|r| r.status == "unresolved").count(),
    };
    let primary_score_awards: usize = records.iter().map(|r| r.score_awards).sum();
    let total_non_self_hits: usize = records
        .iter()
        .flat_map(|r| r.hit_events.iter())
        .filter(|h| !h.self_hit)
        .count();
    let expected_rate = if resolved > 0 {
        Some(opponent_hits as f64 / resolved as f64)
    } else {
        None
    };

    if summary.server_launches != records.len()
        || summary.resolved_launches != resolved
        || summary.censored_launches != records.len() - resolved
        || summary.opponent_hit_shots != opponent_hits
        || summary.self_hit_shots != records.iter().filter(|r| r.self_hit).count()
        || summary.terminal_counts != tc
        || summary.status_counts != sc
        || summary.primary_score_rows != primary_score_awards
        || summary.score_rows != summary.primary_score_rows + summary.debris_score_rows
        || summary.reconciled_score_rows != summary.score_rows
        || summary.primary_score_rows != total_non_self_hits
        || summary.debris_hit_events != summary.debris_score_rows
        || summary.opponent_hit_rate != expected_rate
    {
        return Err(TrialError::ShotArtifactError(
            "summary disagrees with normalized shot, score, or hit records".to_string(),
        ));
    }
    if let Some(expected) = expected_resolved_launches {
        if resolved != expected {
            return Err(TrialError::ShotArtifactError(
                "resolved-launch denominator mismatch".to_string(),
            ));
        }
    }
    Ok(records)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayerScore {
    pub name: String,
    pub points: i64,
    pub kills: i64,
    pub deaths: i64,
}

#[derive(Debug, Clone)]
pub struct ScoreTotals {
    pub players: Vec<PlayerScore>,
}

impl ScoreTotals {
    pub fn for_player(&self, name: &str) -> PlayerScore {
        self.players
            .iter()
            .find(|p| p.name == name)
            .cloned()
            .unwrap_or_else(|| PlayerScore {
                name: name.to_string(),
                points: 0,
                kills: 0,
                deaths: 0,
            })
    }
}

pub fn parse_score_totals(server_output: &str) -> ScoreTotals {
    let mut totals: BTreeMap<String, (i64, i64, i64)> = BTreeMap::new();
    for line in server_output.lines() {
        let Some(rest) = line.strip_prefix("BOTTEST_SCORE ") else {
            continue;
        };
        let fields: Vec<&str> = rest.split_whitespace().collect();
        if fields.len() != 11 {
            continue;
        }
        let Ok(award) = fields[8].parse::<i64>() else {
            continue;
        };
        let shooter = fields[9];
        let victim = fields[10];
        let s_entry = totals.entry(shooter.to_string()).or_insert((0, 0, 0));
        s_entry.0 += award;
        s_entry.1 += 1;
        let v_entry = totals.entry(victim.to_string()).or_insert((0, 0, 0));
        v_entry.2 += 1;
    }
    let players = totals
        .into_iter()
        .map(|(name, (points, kills, deaths))| PlayerScore {
            name,
            points,
            kills,
            deaths,
        })
        .collect();
    ScoreTotals { players }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LaunchIntent {
    pub shot_id: Option<u64>,
    pub round_id: Option<u64>,
    pub origin: Option<(f64, f64)>,
    pub target: (f64, f64),
    pub speed: Option<f64>,
    pub angle: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShotAccuracy {
    pub planned_shots: usize,
    pub resolved_shots: usize,
    pub intended_hits: usize,
    pub other_opponent_hits: usize,
}

impl ShotAccuracy {
    pub fn intended_hit_rate(&self) -> Option<f64> {
        if self.resolved_shots == 0 {
            None
        } else {
            Some(self.intended_hits as f64 / self.resolved_shots as f64)
        }
    }
}

pub fn parse_launch_intents(output: &str) -> Vec<LaunchIntent> {
    let mut intents = Vec::new();
    for line in output.lines() {
        if let Some(json_str) = line.strip_prefix("NW_LAUNCH_ACK ") {
            let Ok(val) = JsonValue::parse(json_str) else {
                continue;
            };
            let Some(shot_id) = val.get("shot_id").and_then(JsonValue::as_i64) else {
                continue;
            };
            let Some(round_id) = val.get("round_id").and_then(JsonValue::as_i64) else {
                continue;
            };
            let Some(target) = val.get("target").and_then(JsonValue::as_array) else {
                continue;
            };
            if target.len() != 2 || shot_id < 0 || round_id < 0 {
                continue;
            }
            let (Some(tx), Some(ty)) = (target[0].as_f64(), target[1].as_f64()) else {
                continue;
            };
            intents.push(LaunchIntent {
                shot_id: Some(shot_id as u64),
                round_id: Some(round_id as u64),
                origin: None,
                target: (tx, ty),
                speed: None,
                angle: None,
            });
        } else if let Some(json_str) = line.strip_prefix("NW_LAUNCH ") {
            let Ok(val) = JsonValue::parse(json_str) else {
                continue;
            };
            let Some(origin) = val.get("origin").and_then(JsonValue::as_array) else {
                continue;
            };
            let Some(target) = val.get("target").and_then(JsonValue::as_array) else {
                continue;
            };
            let Some(speed) = val.get("speed").and_then(JsonValue::as_f64) else {
                continue;
            };
            let Some(angle) = val.get("angle").and_then(JsonValue::as_f64) else {
                continue;
            };
            if origin.len() != 2 || target.len() != 2 {
                continue;
            }
            let (Some(ox), Some(oy), Some(tx), Some(ty)) = (
                origin[0].as_f64(),
                origin[1].as_f64(),
                target[0].as_f64(),
                target[1].as_f64(),
            ) else {
                continue;
            };
            intents.push(LaunchIntent {
                shot_id: None,
                round_id: None,
                origin: Some((ox, oy)),
                target: (tx, ty),
                speed: Some(speed),
                angle: Some(angle),
            });
        }
    }
    intents
}

#[derive(Debug, Clone)]
struct PlanetSnapshot {
    round_id: Option<u32>,
    planets: Vec<(f64, f64, f64, f64)>,
}

fn parse_gravity_planets(value: &JsonValue) -> Option<Vec<(f64, f64, f64, f64)>> {
    value
        .get("gravity_planets")?
        .as_array()?
        .iter()
        .map(|tuple| {
            let values = tuple.as_array()?;
            if values.len() != 4 {
                return None;
            }
            let (x, y, radius, mass) = (
                values[0].as_f64()?,
                values[1].as_f64()?,
                values[2].as_f64()?,
                values[3].as_f64()?,
            );
            (x.is_finite() && y.is_finite() && radius.is_finite() && mass.is_finite())
                .then_some((x, y, radius, mass))
        })
        .collect()
}

fn parse_planet_snapshots(output: &str) -> Vec<PlanetSnapshot> {
    let mut active_round = None;
    let mut server_round_seen = false;
    let mut v9_resets_seen = 0u32;
    let mut snapshots = Vec::new();
    for line in output.lines() {
        if let Some((_, after_marker)) = line.split_once("server announced round ") {
            server_round_seen = true;
            if let Some(round) = after_marker.split_whitespace().next().and_then(|value| {
                value
                    .trim_end_matches(|ch: char| !ch.is_ascii_digit())
                    .parse::<u32>()
                    .ok()
            }) {
                active_round = Some(active_round.map_or(round, |active: u32| active.max(round)));
            }
        } else if !server_round_seen
            && (line.contains("reset learned data")
                || line.contains("reset learned planet map")
                || line.contains("planet layout changed"))
        {
            v9_resets_seen = v9_resets_seen.saturating_add(1);
        }
        let Some(json_line) = line
            .strip_prefix("NW_LAUNCH ")
            .or_else(|| line.strip_prefix("NW_PLANET_COMPARE "))
        else {
            continue;
        };
        let Ok(value) = JsonValue::parse(json_line) else {
            continue;
        };
        let explicit_round = value
            .get("round_id")
            .and_then(JsonValue::as_i64)
            .filter(|&round| round > 0)
            .and_then(|round| u32::try_from(round).ok());
        let epoch_round = value
            .get("round_epoch")
            .and_then(JsonValue::as_i64)
            .and_then(|epoch| u32::try_from(epoch).ok())
            .and_then(|epoch| epoch.checked_add(1));
        if let Some(round) = explicit_round {
            active_round = Some(active_round.map_or(round, |active: u32| active.max(round)));
        } else if !server_round_seen {
            let round = epoch_round.unwrap_or_else(|| 1u32.saturating_add(v9_resets_seen));
            active_round = Some(active_round.map_or(round, |active| active.max(round)));
        }
        if line.starts_with("NW_LAUNCH ") {
            if let Some(planets) = parse_gravity_planets(&value) {
                snapshots.push(PlanetSnapshot {
                    round_id: explicit_round
                        .or(active_round)
                        .or(epoch_round)
                        .or_else(|| Some(1u32.saturating_add(v9_resets_seen))),
                    planets,
                });
            }
        }
    }
    snapshots
}

fn intent_matches_record(record: &ShotRecord, intent: &LaunchIntent) -> bool {
    if let Some(sid) = intent.shot_id {
        return Some(sid) == Some(record.shot_id) && intent.round_id == Some(record.round_id);
    }
    let (Some(orig), Some(spd), Some(ang)) = (intent.origin, intent.speed, intent.angle) else {
        return false;
    };
    (record.origin_x - orig.0).hypot(record.origin_y - orig.1) <= 0.02
        && (record.speed - spd).abs() <= 1e-4
        && angle_delta_deg(record.angle, ang).abs() <= 1e-4
}

pub fn accuracy_for_player(
    records: &[ShotRecord],
    output: &str,
    player_name: &str,
) -> ShotAccuracy {
    let mut intents = parse_launch_intents(output);
    let mut planned = 0usize;
    let mut resolved = 0usize;
    let mut intended = 0usize;
    let mut other = 0usize;
    for record in records {
        if record.name != player_name {
            continue;
        }
        let Some(pos) = intents
            .iter()
            .position(|intent| intent_matches_record(record, intent))
        else {
            continue;
        };
        let intent = intents.remove(pos);
        planned += 1;
        if record.status != "resolved" {
            continue;
        }
        resolved += 1;
        let intended_hit = record.hit_events.iter().any(|hit| {
            !hit.self_hit
                && (hit.victim_x - intent.target.0).hypot(hit.victim_y - intent.target.1) <= 4.0
        });
        if intended_hit {
            intended += 1;
        } else if record.opponent_hit {
            other += 1;
        }
    }
    ShotAccuracy {
        planned_shots: planned,
        resolved_shots: resolved,
        intended_hits: intended,
        other_opponent_hits: other,
    }
}

fn copy_dir_filtered(src: &Path, dst: &Path) -> Result<(), TrialError> {
    fs::create_dir_all(dst)
        .map_err(|e| TrialError::ProcessError(format!("mkdir {}: {e}", dst.display())))?;
    for entry in fs::read_dir(src)
        .map_err(|e| TrialError::ProcessError(format!("read_dir {}: {e}", src.display())))?
    {
        let entry = entry.map_err(|e| TrialError::ProcessError(format!("dir entry: {e}")))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git" | "nw" | ".codegraph" | ".omo" | "target"
        ) || name_str.ends_with(".o")
            || name_str.ends_with(".sock")
        {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let file_type = entry
            .file_type()
            .map_err(|e| TrialError::ProcessError(format!("file_type: {e}")))?;
        if file_type.is_dir() {
            copy_dir_filtered(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                TrialError::ProcessError(format!("copy {}: {e}", src_path.display()))
            })?;
        }
    }
    Ok(())
}

/// Copy NewtonWars and add test-only score/planet telemetry and faster bonuses.
/// Compatible with reverted v9 upstream (no `s->shotId`/`s->roundId` required) as well as v10.
pub fn prepare_test_server(
    source: &Path,
    destination: &Path,
    bonus_frames: usize,
) -> Result<(), TrialError> {
    copy_dir_filtered(source, destination)?;

    let sim_path = destination.join("simulation.c");
    let raw_code = fs::read_to_string(&sim_path)
        .map_err(|e| TrialError::ProcessError(format!("read simulation.c: {e}")))?;
    let mut code = raw_code.replace("\r\n", "\n");

    let score_line = "player[p].kills+=player[p2].extrapoints + 1;";
    let score_probe = concat!(
        "int awarded = player[p2].extrapoints + 1;\n",
        "      player[p].kills += awarded;\n",
        "      bottest_event(); printf(\"BOTTEST_SCORE %llu %llu %llu %s %llu %llu %d %d %d %s %s\\n\", ",
        "bottest_sequence, bottest_tick, (unsigned long long)bottest_round, ",
        "s->bottest_kind ? \"primary\" : \"debris\", (unsigned long long)s->bottest_id, ",
        "(unsigned long long)s->bottest_debris_id, p, p2, awarded, player[p].name, player[p2].name);"
    );
    let bonus_line = "p->extrapoints = p->framesalive/1024;";
    let planet_line = r#"printf("pmin: %.2lf pmax: %.2lf (%d tries)\n", pmin, pmax, tries);"#;

    if code.matches(score_line).count() != 1
        || code.matches(bonus_line).count() != 1
        || code.matches(planet_line).count() != 1
    {
        return Err(TrialError::AnchorError(
            "upstream simulation.c did not match the expected test instrumentation points"
                .to_string(),
        ));
    }
    code = code.replace(score_line, score_probe);
    code = code.replace(
        bonus_line,
        &format!("p->extrapoints = p->framesalive/{bonus_frames};"),
    );
    code = code.replace(
        planet_line,
        &format!(
            "{planet_line}\n    if(getenv(\"BOTTEST_TRACE\") && atoi(getenv(\"BOTTEST_TRACE\")) == 1) for(int i = 0; i < conf.numPlanets; ++i) \
             printf(\"BOTTEST_PLANET %d %.2lf %.2lf %.2lf %.2lf\\n\", bottest_round, planet[i].position.x, planet[i].position.y, planet[i].radius, planet[i].mass);"
        ),
    );

    let instrumentation = r#"
static unsigned long long bottest_next_id = 0, bottest_next_debris_id = 0, bottest_sequence = 0;
static unsigned long long bottest_tick = 0;
static int bottest_round = 1, bottest_substep = 0;
static const char* bottest_terminal_reason = "player";
static void bottest_event(void) { ++bottest_sequence; }
static void bottest_record_terminal(SimShot* s, const char* reason)
{
   if(s->bottest_id && !s->bottest_terminal)
   {
      s->bottest_terminal = 1; s->bottest_path_pending = 1; s->bottest_terminal_tick = bottest_tick;
      s->bottest_terminal_type = (strcmp(reason, "planet") == 0) ? 2 : ((strcmp(reason, "player") == 0) ? 1 : 3);
      bottest_event(); printf("BOTTEST_SHOT_END %llu %llu %llu %llu %s %d\n", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, (unsigned long long)bottest_round, reason, s->length + 1);
   }
}
"#;
    code = code.replacen(
        "static void initPlanets(void)",
        &format!("{instrumentation}\nstatic void initPlanets(void)"),
        1,
    );
    code = code.replacen(
        "static void playerHit(SimShot* s, int p, int p2)\n{",
        r#"static void playerHit(SimShot* s, int p, int p2)
{
   if(s->bottest_kind == 1 && s->bottest_id)
   {
      const unsigned long long hit_shot_id = s->bottest_id;
      const unsigned long long hit_round = (unsigned long long)bottest_round;
      const int hit_prefix = s->bottest_prefix;
      const double victim_x = player[p2].position.x, victim_y = player[p2].position.y;
      bottest_record_terminal(s, "player");
      bottest_event(); printf("BOTTEST_SHOT_HIT %llu %llu %llu %llu %d %d %d %d %.9g %.9g %d\n", bottest_sequence, bottest_tick, hit_shot_id, hit_round, p, p2, p == p2, hit_prefix, victim_x, victim_y, bottest_substep);
   }
   else if(s->bottest_kind == 0 && s->bottest_debris_id)
   {
      bottest_event(); printf("BOTTEST_DEBRIS_HIT %llu %llu %llu %llu %d %d %d\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, s->bottest_debris_id, p, p2, p == p2);
   }"#,
        1,
    );
    code = code.replacen(
        "   m->position = p->position;",
        r#"   if(s->bottest_id && m->live && !s->bottest_terminal)
   {
      bottest_event(); printf("BOTTEST_SHOT_CENSOR %llu %llu %llu %llu slot_reuse\n", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, (unsigned long long)bottest_round);
   }
   s->bottest_id = ++bottest_next_id; s->bottest_debris_id = 0; s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_kind = 1;
   s->bottest_prefix = 1;
   m->position = p->position;"#,
        1,
    );
    code = code.replacen(
        "   s->velocity = p->velocity;",
        "   s->velocity = p->velocity;\n   bottest_event(); printf(\"BOTTEST_SHOT_LAUNCH %llu %llu %llu %d %d %d %.9g %.9g %.9g %.9g %s primary\\n\", bottest_sequence, bottest_tick, (unsigned long long)s->bottest_id, pl, p->currentShot, bottest_round, s->angle, s->velocity, m->position.x, m->position.y, p->name);",
        1,
    );
    if code.matches("s->velocity = conf.debrisSpeed;").count() != 1 {
        return Err(TrialError::AnchorError(
            "unsupported upstream debris velocity initialization".to_string(),
        ));
    }
    code = code.replacen(
        "s->velocity = conf.debrisSpeed;",
        r#"s->velocity = conf.debrisSpeed;
       s->bottest_id = 0; s->bottest_kind = 0; s->bottest_debris_id = ++bottest_next_debris_id;
       s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_terminal_tick = 0; s->bottest_terminal_type = 0; s->bottest_prefix = 0;
       bottest_event(); printf("BOTTEST_DEBRIS_LAUNCH %llu %llu %llu %llu %d %d\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, s->bottest_debris_id, pl, p->currentShot);"#,
        1,
    );
    code = code.replacen(
        "         s->missile.live = 0;\n         s->length = 0;",
        "         s->missile.live = 0;\n         s->bottest_id = 0; s->bottest_debris_id = 0; s->bottest_terminal = 0; s->bottest_path_pending = 0; s->bottest_kind = 0; s->bottest_prefix = 0; s->bottest_terminal_tick = 0; s->bottest_terminal_type = 0;\n         s->length = 0;",
        1,
    );
    code = code.replacen(
        "static void missileEnd(SimShot* s)\n{\n   s->missile.live = 0;",
        "static void missileEnd(SimShot* s)\n{\n   bottest_record_terminal(s, bottest_terminal_reason);\n   s->missile.live = 0;",
        1,
    );
    code = code.replacen(
        "      for(sh = 0; sh < conf.numShots; ++sh)\n      {\n         SimShot* s = &(p->shot[sh]);\n         SimMissile* m = &(s->missile);",
        "      for(sh = 0; sh < conf.numShots; ++sh)\n      {\n         SimShot* s = &(p->shot[sh]);\n         SimMissile* m = &(s->missile);\n         if(m->live && s->bottest_id) s->bottest_prefix = s->length;\n",
        1,
    );
    code = code.replacen(
        "            for(j = 0; j < conf.numPlanets; ++j)",
        "            bottest_substep = i;\n            for(j = 0; j < conf.numPlanets; ++j)",
        1,
    );
    let terminal_parts: Vec<&str> = code.split("missileEnd(s);").collect();
    if terminal_parts.len() != 5 {
        return Err(TrialError::AnchorError(
            "unsupported upstream missile terminal call count".to_string(),
        ));
    }
    let terminal_reasons = ["player", "planet", "bounds", "trace_cap"];
    let mut rebuilt = String::with_capacity(code.len() + 256);
    rebuilt.push_str(terminal_parts[0]);
    for (reason, tail) in terminal_reasons.iter().zip(&terminal_parts[1..]) {
        rebuilt.push_str(&format!(
            "bottest_terminal_reason = \"{reason}\"; missileEnd(s);"
        ));
        rebuilt.push_str(tail);
    }
    code = rebuilt;
    code = code.replacen(
        "   s->dot[s->length++] = d2f(s->missile.position);",
        r#"   s->dot[s->length++] = d2f(s->missile.position);
     if(s->bottest_path_pending)
     {
        if(s->bottest_id && getenv("BOTTEST_TRACE") && atoi(getenv("BOTTEST_TRACE")) == 1)
           for(int k = 0; k < s->length; ++k) { bottest_event(); printf("BOTTEST_SHOT_DOT %llu %llu %llu %llu %.9g %.9g\n", bottest_sequence, bottest_tick, (unsigned long long)bottest_round, (unsigned long long)s->bottest_id, s->dot[k].x, s->dot[k].y); }
        s->bottest_path_pending = 0;
     }"#,
        1,
    );
    code = code.replacen(
        "void stepSimulation(void)\n{\n   int pl;",
        "void stepSimulation(void)\n{\n   ++bottest_tick;\n   int pl;",
        1,
    );
    code = code.replacen(
        "         reinitialize();",
        "         bottest_round++; bottest_event(); printf(\"BOTTEST_ROUND %llu %llu %d\\n\", bottest_sequence, bottest_tick, bottest_round);\n         reinitialize();",
        1,
    );
    fs::write(&sim_path, &code)
        .map_err(|e| TrialError::ProcessError(format!("write simulation.c: {e}")))?;

    let header_path = destination.join("simulation.h");
    let raw_header = fs::read_to_string(&header_path)
        .map_err(|e| TrialError::ProcessError(format!("read simulation.h: {e}")))?;
    let norm_header = raw_header.replace("\r\n", "\n");
    let added_fields = concat!(
        "   unsigned long long bottest_id;\n",
        "   unsigned long long bottest_debris_id;\n",
        "   unsigned long long bottest_terminal_tick;\n",
        "   int bottest_terminal;\n",
        "   int bottest_path_pending;\n",
        "   int bottest_terminal_type;\n",
        "   int bottest_kind;\n",
        "   int bottest_prefix;\n",
        "} SimShot;"
    );
    let updated_header = if norm_header.contains("   uint32_t roundId;\n} SimShot;") {
        norm_header.replacen(
            "   uint32_t roundId;\n} SimShot;",
            &format!("   uint32_t roundId;\n{added_fields}"),
            1,
        )
    } else if norm_header.contains("   double velocity;\n} SimShot;") {
        norm_header.replacen(
            "   double velocity;\n} SimShot;",
            &format!("   double velocity;\n{added_fields}"),
            1,
        )
    } else {
        return Err(TrialError::AnchorError(
            "unsupported upstream SimShot definition in simulation.h".to_string(),
        ));
    };

    let telemetry_anchors = [
        "BOTTEST_SHOT_LAUNCH",
        "BOTTEST_SHOT_END",
        "BOTTEST_SHOT_HIT",
        "BOTTEST_SHOT_CENSOR",
        "BOTTEST_SHOT_DOT",
        "BOTTEST_DEBRIS_LAUNCH",
        "BOTTEST_DEBRIS_HIT",
        "BOTTEST_SCORE",
        "BOTTEST_ROUND",
    ];
    if telemetry_anchors
        .iter()
        .any(|a| code.matches(a).count() != 1)
        || updated_header.matches("bottest_terminal_tick").count() != 1
    {
        return Err(TrialError::AnchorError(
            "upstream simulation lifecycle instrumentation anchors are unsupported".to_string(),
        ));
    }
    fs::write(&header_path, &updated_header)
        .map_err(|e| TrialError::ProcessError(format!("write simulation.h: {e}")))?;

    let main_path = destination.join("main.c");
    let main_code = fs::read_to_string(&main_path)
        .map_err(|e| TrialError::ProcessError(format!("read main.c: {e}")))?
        .replace("\r\n", "\n");
    if main_code.matches("srand(time(0));").count() != 1 {
        return Err(TrialError::AnchorError(
            "unsupported upstream random-seed initialization".to_string(),
        ));
    }
    fs::write(
        &main_path,
        main_code.replace("srand(time(0));", r#"srand(atoi(getenv("BOTTEST_SEED")));"#),
    )
    .map_err(|e| TrialError::ProcessError(format!("write main.c: {e}")))?;

    let net_path = destination.join("network.c");
    let net_code = fs::read_to_string(&net_path)
        .map_err(|e| TrialError::ProcessError(format!("read network.c: {e}")))?
        .replace("\r\n", "\n");
    if net_code.matches(r#"#define PORT "3490""#).count() != 1 {
        return Err(TrialError::AnchorError(
            "unsupported upstream listening-port definition".to_string(),
        ));
    }
    fs::write(
        &net_path,
        net_code.replace(
            r#"#define PORT "3490""#,
            r#"#define PORT getenv("BOTTEST_PORT")"#,
        ),
    )
    .map_err(|e| TrialError::ProcessError(format!("write network.c: {e}")))?;

    Ok(())
}

pub fn build_test_server(source: &Path) -> Result<(), TrialError> {
    let build = "gcc -O2 -Wall -Wextra -o nw -DTARGET_GLUT color.c config.c display.c main.c network.c simulation.c vector.c -lGL -lGLU -lglut -lm";
    let status = Command::new("nix-shell")
        .args(["-p", "gcc", "freeglut", "libGL", "libGLU", "--run", build])
        .current_dir(source)
        .status()
        .map_err(|e| TrialError::ProcessError(format!("nix-shell build: {e}")))?;
    if !status.success() {
        return Err(TrialError::ProcessError(format!(
            "test server build failed with {status}"
        )));
    }
    Ok(())
}

pub struct LoggedProcess {
    pub child: Child,
    pub log_path: PathBuf,
    stopped: bool,
}

impl LoggedProcess {
    pub fn text(&self) -> String {
        fs::read(&self.log_path)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default()
    }

    pub fn stop(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if matches!(self.child.try_wait(), Ok(None)) {
            let pid = self.child.id();
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                if !matches!(self.child.try_wait(), Ok(None)) {
                    return;
                }
                thread::sleep(Duration::from_millis(20));
            }
            let _ = self.child.kill();
            let _ = self.child.wait();
        } else {
            let _ = self.child.wait();
        }
    }

    pub fn wait_ready(&mut self, marker: &str) -> Result<(), TrialError> {
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if self.text().contains(marker) {
                return Ok(());
            }
            if let Ok(Some(_)) = self.child.try_wait() {
                return Err(TrialError::ProcessError(format!(
                    "child exited before readiness; see {}",
                    self.log_path.display()
                )));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Err(TrialError::ProcessError(format!(
            "child readiness timed out; see {}",
            self.log_path.display()
        )))
    }
}

impl Drop for LoggedProcess {
    fn drop(&mut self) {
        self.stop();
    }
}

fn launch_logged(
    program: &str,
    args: &[String],
    log_path: &Path,
    env_vars: &[(String, String)],
    cwd: Option<&Path>,
) -> Result<LoggedProcess, TrialError> {
    let log = File::create(log_path)
        .map_err(|e| TrialError::ProcessError(format!("create {}: {e}", log_path.display())))?;
    let log_err = log
        .try_clone()
        .map_err(|e| TrialError::ProcessError(format!("clone log fd: {e}")))?;
    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err));
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    let child = cmd
        .spawn()
        .map_err(|e| TrialError::ProcessError(format!("spawn {program}: {e}")))?;
    Ok(LoggedProcess {
        child,
        log_path: log_path.to_path_buf(),
        stopped: false,
    })
}

fn monitor(children: &mut [&mut LoggedProcess], duration: f64) -> Vec<String> {
    let deadline = Instant::now() + Duration::from_secs_f64(duration);
    let mut next_progress = Instant::now();
    while Instant::now() < deadline {
        let exited: Vec<String> = children
            .iter_mut()
            .filter_map(|child| match child.child.try_wait() {
                Ok(Some(_)) => child
                    .log_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect();
        if !exited.is_empty() {
            println!("trial failed: early exits {}", exited.join(", "));
            let _ = std::io::stdout().flush();
            return exited;
        }
        if Instant::now() >= next_progress {
            let remaining = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            let confirmed: usize = children
                .iter()
                .map(|c| c.text().matches("shot accepted:").count())
                .sum();
            println!(
                "  running: {remaining:.0}s remaining; {} processes alive; {confirmed} confirmed shots",
                children.len()
            );
            let _ = std::io::stdout().flush();
            next_progress = Instant::now() + Duration::from_secs(10);
        }
        let step =
            Duration::from_millis(250).min(deadline.saturating_duration_since(Instant::now()));
        if !step.is_zero() {
            thread::sleep(step);
        }
    }
    children
        .iter_mut()
        .filter_map(|child| match child.child.try_wait() {
            Ok(Some(_)) => child
                .log_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Hidden,
    Informed,
}

impl Variant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hidden => "hidden",
            Self::Informed => "informed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrialConfig {
    pub server_source: PathBuf,
    pub bot_script: PathBuf,
    pub variant: Variant,
    pub bot_count: usize,
    pub duration: f64,
    pub round_time: usize,
    pub throttle_ms: usize,
    pub bonus_frames: usize,
    pub seed: u64,
    pub output_directory: PathBuf,
    pub min_slingshots: usize,
    pub compare_real_planets: bool,
    pub rate: f64,
    pub energy_limit: f64,
    pub active_bot_count: Option<usize>,
    pub extrapoints: String,
}

#[derive(Debug, Clone)]
pub struct BotOutcome {
    pub name: String,
    pub points: i64,
    pub kills: i64,
    pub deaths: i64,
    pub aims: usize,
    pub speed_min: f64,
    pub speed_max: f64,
    pub angle_min: f64,
    pub angle_max: f64,
    pub paths: usize,
    pub planet_regions: usize,
    pub failures: usize,
    pub resets: usize,
    pub accepted_shots: usize,
    pub feedback_corrections: usize,
    pub planned_shots: usize,
    pub resolved_target_shots: usize,
    pub intended_hits: usize,
    pub other_opponent_hits: usize,
    pub intended_hit_rate: Option<f64>,
    pub kills_per_shot: Option<f64>,
    pub kills_per_minute: f64,
    pub energy_spent: f64,
    pub energy_per_kill: Option<f64>,
    pub mean_planning_ms: Option<f64>,
    pub max_planning_ms: Option<f64>,
    pub mean_total_aim_ms: Option<f64>,
    pub max_total_aim_ms: Option<f64>,
}

impl BotOutcome {
    pub fn to_json(&self) -> JsonValue {
        let opt_f = |v: Option<f64>| match v {
            Some(x) => JsonValue::Float(x),
            None => JsonValue::Null,
        };
        JsonValue::Object(vec![
            ("name".to_string(), JsonValue::Str(self.name.clone())),
            ("points".to_string(), JsonValue::Int(self.points)),
            ("kills".to_string(), JsonValue::Int(self.kills)),
            ("deaths".to_string(), JsonValue::Int(self.deaths)),
            ("aims".to_string(), JsonValue::Int(self.aims as i64)),
            ("speed_min".to_string(), JsonValue::Float(self.speed_min)),
            ("speed_max".to_string(), JsonValue::Float(self.speed_max)),
            ("angle_min".to_string(), JsonValue::Float(self.angle_min)),
            ("angle_max".to_string(), JsonValue::Float(self.angle_max)),
            ("paths".to_string(), JsonValue::Int(self.paths as i64)),
            (
                "planet_regions".to_string(),
                JsonValue::Int(self.planet_regions as i64),
            ),
            ("failures".to_string(), JsonValue::Int(self.failures as i64)),
            ("resets".to_string(), JsonValue::Int(self.resets as i64)),
            (
                "accepted_shots".to_string(),
                JsonValue::Int(self.accepted_shots as i64),
            ),
            (
                "feedback_corrections".to_string(),
                JsonValue::Int(self.feedback_corrections as i64),
            ),
            (
                "planned_shots".to_string(),
                JsonValue::Int(self.planned_shots as i64),
            ),
            (
                "resolved_target_shots".to_string(),
                JsonValue::Int(self.resolved_target_shots as i64),
            ),
            (
                "intended_hits".to_string(),
                JsonValue::Int(self.intended_hits as i64),
            ),
            (
                "other_opponent_hits".to_string(),
                JsonValue::Int(self.other_opponent_hits as i64),
            ),
            (
                "intended_hit_rate".to_string(),
                opt_f(self.intended_hit_rate),
            ),
            ("kills_per_shot".to_string(), opt_f(self.kills_per_shot)),
            (
                "kills_per_minute".to_string(),
                JsonValue::Float(self.kills_per_minute),
            ),
            (
                "energy_spent".to_string(),
                JsonValue::Float(self.energy_spent),
            ),
            ("energy_per_kill".to_string(), opt_f(self.energy_per_kill)),
            ("mean_planning_ms".to_string(), opt_f(self.mean_planning_ms)),
            ("max_planning_ms".to_string(), opt_f(self.max_planning_ms)),
            (
                "mean_total_aim_ms".to_string(),
                opt_f(self.mean_total_aim_ms),
            ),
            ("max_total_aim_ms".to_string(), opt_f(self.max_total_aim_ms)),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct TrialOutcome {
    pub variant: Variant,
    pub bots: Vec<BotOutcome>,
    pub planet_layouts: usize,
    pub early_exits: Vec<String>,
    pub shots: ShotSummary,
    pub planet_accuracy: Option<TrialPlanetAccuracy>,
}

#[derive(Debug, Clone)]
pub struct TrialPlanetAccuracy {
    pub bots_evaluated: usize,
    pub round_id: u64,
    pub mean_matched: f64,
    pub true_planets: usize,
    pub mean_false_positives: f64,
    pub mean_pos_err: f64,
    pub max_pos_err: f64,
    pub mean_radius_err: f64,
    pub mean_mass_rel_err: f64,
}

impl TrialPlanetAccuracy {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::Object(vec![
            (
                "bots_evaluated".to_string(),
                JsonValue::Int(self.bots_evaluated as i64),
            ),
            ("round_id".to_string(), JsonValue::Int(self.round_id as i64)),
            (
                "mean_matched".to_string(),
                JsonValue::Float(self.mean_matched),
            ),
            (
                "true_planets".to_string(),
                JsonValue::Int(self.true_planets as i64),
            ),
            (
                "mean_false_positives".to_string(),
                JsonValue::Float(self.mean_false_positives),
            ),
            (
                "mean_pos_err".to_string(),
                JsonValue::Float(self.mean_pos_err),
            ),
            (
                "max_pos_err".to_string(),
                JsonValue::Float(self.max_pos_err),
            ),
            (
                "mean_radius_err".to_string(),
                JsonValue::Float(self.mean_radius_err),
            ),
            (
                "mean_mass_rel_err".to_string(),
                JsonValue::Float(self.mean_mass_rel_err),
            ),
        ])
    }
}

impl TrialOutcome {
    pub fn to_json(&self) -> JsonValue {
        let shots = &self.shots;
        JsonValue::Object(vec![
            (
                "variant".to_string(),
                JsonValue::Str(self.variant.as_str().to_string()),
            ),
            (
                "bots".to_string(),
                JsonValue::Array(self.bots.iter().map(BotOutcome::to_json).collect()),
            ),
            (
                "planet_layouts".to_string(),
                JsonValue::Int(self.planet_layouts as i64),
            ),
            (
                "planet_accuracy".to_string(),
                self.planet_accuracy
                    .as_ref()
                    .map(TrialPlanetAccuracy::to_json)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "early_exits".to_string(),
                JsonValue::Array(
                    self.early_exits
                        .iter()
                        .map(|exit| JsonValue::Str(exit.clone()))
                        .collect(),
                ),
            ),
            (
                "server_launches".to_string(),
                JsonValue::Int(shots.server_launches as i64),
            ),
            (
                "resolved_launches".to_string(),
                JsonValue::Int(shots.resolved_launches as i64),
            ),
            (
                "censored_launches".to_string(),
                JsonValue::Int(shots.censored_launches as i64),
            ),
            (
                "opponent_hit_shots".to_string(),
                JsonValue::Int(shots.opponent_hit_shots as i64),
            ),
            (
                "self_hit_shots".to_string(),
                JsonValue::Int(shots.self_hit_shots as i64),
            ),
            (
                "opponent_hit_rate".to_string(),
                shots
                    .opponent_hit_rate
                    .map(JsonValue::Float)
                    .unwrap_or(JsonValue::Null),
            ),
            (
                "terminal_counts".to_string(),
                shots.terminal_counts.to_json(),
            ),
            ("status_counts".to_string(), shots.status_counts.to_json()),
            (
                "score_rows".to_string(),
                JsonValue::Int(shots.score_rows as i64),
            ),
            (
                "primary_score_rows".to_string(),
                JsonValue::Int(shots.primary_score_rows as i64),
            ),
            (
                "debris_score_rows".to_string(),
                JsonValue::Int(shots.debris_score_rows as i64),
            ),
            (
                "reconciled_score_rows".to_string(),
                JsonValue::Int(shots.reconciled_score_rows as i64),
            ),
            (
                "debris_hit_events".to_string(),
                JsonValue::Int(shots.debris_hit_events as i64),
            ),
        ])
    }
}

fn extract_key_f64(line: &str, key: &str) -> Option<f64> {
    let idx = line.find(key)?;
    let tail = &line[idx + key.len()..];
    let end = tail
        .find(|c: char| !matches!(c, '0'..='9' | '.' | '-' | '+' | 'e' | 'E'))
        .unwrap_or(tail.len());
    tail[..end].parse::<f64>().ok()
}

fn parse_aim_speed_angles(output: &str) -> (Vec<f64>, Vec<f64>) {
    let mut speeds = Vec::new();
    let mut angles = Vec::new();
    for line in output.lines() {
        if !line.contains("aiming with ") {
            continue;
        }
        if let (Some(spd), Some(ang)) = (
            extract_key_f64(line, "speed="),
            extract_key_f64(line, "angle="),
        ) {
            speeds.push(spd);
            angles.push(ang);
        }
    }
    (speeds, angles)
}

fn accepted_shot_energy(output: &str) -> f64 {
    output
        .lines()
        .filter(|line| line.starts_with("shot accepted:"))
        .filter_map(|line| extract_key_f64(line, "speed="))
        .filter(|speed| speed.is_finite() && *speed > 0.0)
        .sum()
}

fn energy_per_kill(energy_spent: f64, kills: i64) -> Option<f64> {
    if kills > 0 {
        Some(energy_spent / kills as f64)
    } else {
        None
    }
}

fn kills_per_minute(kills: i64, duration_seconds: f64) -> f64 {
    kills as f64 * 60.0 / duration_seconds
}

fn parse_learning_progress(output: &str) -> Option<(usize, usize)> {
    let mut last = None;
    for line in output.lines() {
        let Some(rest) = line.strip_prefix("learning progress: ") else {
            continue;
        };
        let parts: Vec<&str> = rest.split_whitespace().collect();
        if parts.len() >= 8 {
            if let (Ok(paths), Ok(regions)) = (parts[0].parse::<usize>(), parts[6].parse::<usize>())
            {
                last = Some((paths, regions));
            }
        }
    }
    last
}

pub fn run_trial(config: &TrialConfig, test_server: &Path) -> Result<TrialOutcome, TrialError> {
    let abs_out = fs::canonicalize(&config.output_directory)
        .unwrap_or_else(|_| config.output_directory.clone());
    let log_directory = abs_out.join(config.variant.as_str());
    fs::create_dir_all(&log_directory)
        .map_err(|e| TrialError::ProcessError(format!("mkdir {}: {e}", log_directory.display())))?;

    let port = {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .map_err(|e| TrialError::ProcessError(format!("reserve port: {e}")))?;
        listener
            .local_addr()
            .map_err(|e| TrialError::ProcessError(format!("local_addr: {e}")))?
            .port()
    };

    let capture = config.variant == Variant::Hidden
        || config.min_slingshots > 0
        || env::var("NW_REPLAY_CAPTURE").ok().as_deref() == Some("1");
    let display_path = log_directory.join("display.txt");
    let display_file = File::create(&display_path)
        .map_err(|e| TrialError::ProcessError(format!("create display.txt: {e}")))?;
    let xvfb_child = Command::new("Xvfb")
        .args([
            "-displayfd",
            "1",
            "-screen",
            "0",
            "1024x768x24",
            "-nolisten",
            "tcp",
        ])
        .stdout(Stdio::from(display_file))
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| TrialError::ProcessError(format!("spawn Xvfb: {e}")))?;
    let mut display_proc = LoggedProcess {
        child: xvfb_child,
        log_path: display_path.clone(),
        stopped: false,
    };
    display_proc.wait_ready("\n")?;
    let display_num = fs::read_to_string(&display_path)
        .map_err(|e| TrialError::ProcessError(format!("read display.txt: {e}")))?;
    let display_env = format!(":{}", display_num.trim());

    let mut env_vars: Vec<(String, String)> = vec![
        ("BOTTEST_SEED".to_string(), config.seed.to_string()),
        ("BOTTEST_PORT".to_string(), port.to_string()),
        (
            "BOTTEST_CWD".to_string(),
            test_server.to_string_lossy().into_owned(),
        ),
        (
            "BOTTEST_TRACE".to_string(),
            if capture { "1" } else { "0" }.to_string(),
        ),
        ("DISPLAY".to_string(), display_env),
        // Enable NW_LAUNCH telemetry so intended-target accuracy matches on v9 servers without shot_id.
        ("NW_REPLAY_CAPTURE".to_string(), "1".to_string()),
    ];
    for (k, v) in env::vars() {
        if k.starts_with("NW_") && k != "NW_REPLAY_CAPTURE" {
            env_vars.push((k, v));
        }
    }

    let send_planets = if config.variant == Variant::Informed
        || (config.variant == Variant::Hidden && config.compare_real_planets)
    {
        "1"
    } else {
        "0"
    };
    let mut server_args = vec![
        "-oL".to_string(),
        test_server.join("nw").to_string_lossy().into_owned(),
        "players".to_string(),
        config.bot_count.to_string(),
        "roundtime".to_string(),
        config.round_time.to_string(),
    ];
    if (config.rate - 100.0).abs() >= 1e-9 {
        server_args.push("rate".to_string());
        server_args.push(format!("{}", config.rate));
    }
    server_args.extend([
        "limit".to_string(),
        format!("{}", config.energy_limit),
        "sendplanets".to_string(),
        send_planets.to_string(),
        "fastmode".to_string(),
        "0".to_string(),
        "throttle".to_string(),
        config.throttle_ms.to_string(),
        "extrapoints".to_string(),
        config.extrapoints.clone(),
    ]);

    let mut server = launch_logged(
        "stdbuf",
        &server_args,
        &log_directory.join("server.log"),
        &env_vars,
        Some(test_server),
    )?;
    server.wait_ready("waiting for connections")?;

    println!(
        "{}: {} isolated bots, seed={}; logs={}",
        config.variant.as_str(),
        config.bot_count,
        config.seed,
        log_directory.display()
    );
    let _ = std::io::stdout().flush();

    let bot_prog = config.bot_script.to_string_lossy().into_owned();
    let mut bots: Vec<(String, LoggedProcess)> = Vec::with_capacity(config.bot_count);
    for index in 0..config.bot_count {
        let name = format!("TrialBot{:02}", index + 1);
        let mut bot_args = vec![
            "127.0.0.1".to_string(),
            "--port".to_string(),
            port.to_string(),
            "--name".to_string(),
            name.clone(),
        ];
        if config.active_bot_count.is_some_and(|n| index >= n) {
            bot_args.push("--dummy".to_string());
        }
        if !config.active_bot_count.is_some_and(|n| index >= n) {}
        if config.variant == Variant::Hidden
            && config.compare_real_planets
            && !config.active_bot_count.is_some_and(|n| index >= n)
        {
            bot_args.push("--compare-real-planets".to_string());
        }
        if config.min_slingshots > 0 {
            bot_args.push("--min-slingshots".to_string());
            bot_args.push(config.min_slingshots.to_string());
        }
        let child = launch_logged(
            &bot_prog,
            &bot_args,
            &log_directory.join(format!("{name}.log")),
            &env_vars,
            Some(test_server),
        )?;
        bots.push((name, child));
    }

    let early_exits = {
        let mut procs: Vec<&mut LoggedProcess> = Vec::with_capacity(1 + bots.len());
        procs.push(&mut server);
        for (_, child) in &mut bots {
            procs.push(child);
        }
        monitor(&mut procs, config.duration)
    };

    for (_, child) in &mut bots {
        child.stop();
    }
    server.stop();
    display_proc.stop();

    let outputs: Vec<(String, String)> = bots
        .iter()
        .map(|(name, child)| (name.clone(), child.text()))
        .collect();
    let server_output = server.text();
    let (shots, shot_summary) = parse_shot_events(&server_output, capture)?;
    validate_shot_artifacts(&shots, &shot_summary, None)?;
    let planets = parse_planet_events(&server_output, capture)?;
    let planet_accuracy = if config.variant == Variant::Hidden && !planets.is_empty() {
        let latest_snapshots: Vec<(Option<u32>, Vec<(f64, f64, f64, f64)>)> = outputs
            .iter()
            .enumerate()
            .filter(|(index, _)| !config.active_bot_count.is_some_and(|count| *index >= count))
            .filter_map(|(_, (_, output))| {
                parse_planet_snapshots(output)
                    .pop()
                    .map(|snapshot| (snapshot.round_id, snapshot.planets))
            })
            .collect();
        let target_round = latest_snapshots
            .iter()
            .filter_map(|(round_id, _)| *round_id)
            .max();
        let truth = target_round.map(|round_id| {
            planets
                .iter()
                .filter(|planet| planet.round_id == u64::from(round_id))
                .map(|planet| Planet::new(planet.x, planet.y, planet.radius, planet.mass))
                .collect::<Vec<_>>()
        });
        let mut evaluated = Vec::new();
        if let (Some(round_id), Some(truth)) = (target_round, truth.as_ref()) {
            if !truth.is_empty() {
                for (snapshot_round, inferred) in latest_snapshots {
                    if snapshot_round != Some(round_id) {
                        continue;
                    }
                    let report = compare_planet_tuples(&inferred, truth, 35.0);
                    evaluated.push((u64::from(round_id), truth.len(), report));
                }
            }
        }
        if evaluated.is_empty() {
            None
        } else {
            let count = evaluated.len();
            let latest = evaluated
                .iter()
                .max_by_key(|(round_id, _, _)| *round_id)
                .expect("non-empty evaluated reports");
            let mean = |value: fn(&crate::planet_eval::PlanetComparisonReport) -> f64| {
                evaluated
                    .iter()
                    .map(|(_, _, report)| value(report))
                    .sum::<f64>()
                    / count as f64
            };
            Some(TrialPlanetAccuracy {
                bots_evaluated: count,
                round_id: latest.0,
                mean_matched: mean(|report| report.matched as f64),
                true_planets: latest.1,
                mean_false_positives: mean(|report| report.false_positives as f64),
                mean_pos_err: mean(|report| report.mean_pos_err),
                max_pos_err: evaluated
                    .iter()
                    .map(|(_, _, report)| report.max_pos_err)
                    .fold(0.0, f64::max),
                mean_radius_err: mean(|report| report.mean_radius_err),
                mean_mass_rel_err: mean(|report| report.mean_mass_rel_err),
            })
        }
    } else {
        None
    };

    if capture {
        let mut planet_buf = String::new();
        for p in &planets {
            planet_buf.push_str(&p.to_json().to_compact_string());
            planet_buf.push('\n');
        }
        fs::write(log_directory.join("planets.jsonl"), planet_buf)
            .map_err(|e| TrialError::ProcessError(format!("write planets.jsonl: {e}")))?;
    }
    let mut shot_buf = String::new();
    for s in &shots {
        shot_buf.push_str(&s.to_json().to_compact_string());
        shot_buf.push('\n');
    }
    fs::write(log_directory.join("shots.jsonl"), shot_buf)
        .map_err(|e| TrialError::ProcessError(format!("write shots.jsonl: {e}")))?;

    let score_totals = parse_score_totals(&server_output);
    let mut bot_outcomes = Vec::with_capacity(outputs.len());
    for (name, output) in outputs {
        let score = score_totals.for_player(&name);
        let accuracy = accuracy_for_player(&shots, &output, &name);
        let (speeds, angles) = parse_aim_speed_angles(&output);
        let accepted_shots = output.matches("shot accepted:").count();
        let energy_spent = accepted_shot_energy(&output);
        let planning_ms: Vec<f64> = output
            .lines()
            .filter_map(|l| extract_key_f64(l, "planning_ms="))
            .collect();
        let total_aim_ms: Vec<f64> = output
            .lines()
            .filter_map(|l| extract_key_f64(l, "total_aim_ms="))
            .collect();
        let (paths, planet_regions) = parse_learning_progress(&output).unwrap_or_else(|| {
            (
                output.matches("observed player").count(),
                output.matches("possible planet region").count(),
            )
        });
        let failures = output.matches("Traceback").count()
            + output.matches("panicked at").count()
            + output.matches("round state leakage").count();
        let speed_min = speeds.iter().copied().fold(f64::INFINITY, f64::min);
        let speed_max = speeds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let angle_min = angles.iter().copied().fold(f64::INFINITY, f64::min);
        let angle_max = angles.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean = |xs: &[f64]| {
            if xs.is_empty() {
                None
            } else {
                Some(xs.iter().sum::<f64>() / xs.len() as f64)
            }
        };
        let max_v = |xs: &[f64]| {
            if xs.is_empty() {
                None
            } else {
                Some(xs.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            }
        };

        bot_outcomes.push(BotOutcome {
            name,
            points: score.points,
            kills: score.kills,
            deaths: score.deaths,
            aims: output.matches("aiming with").count(),
            speed_min: if speed_min.is_finite() {
                speed_min
            } else {
                0.0
            },
            speed_max: if speed_max.is_finite() {
                speed_max
            } else {
                0.0
            },
            angle_min: if angle_min.is_finite() {
                angle_min
            } else {
                0.0
            },
            angle_max: if angle_max.is_finite() {
                angle_max
            } else {
                0.0
            },
            paths,
            planet_regions,
            failures,
            resets: output.matches("reset learned").count(),
            accepted_shots,
            feedback_corrections: output.matches("feedback correction:").count(),
            planned_shots: accuracy.planned_shots,
            resolved_target_shots: accuracy.resolved_shots,
            intended_hits: accuracy.intended_hits,
            other_opponent_hits: accuracy.other_opponent_hits,
            intended_hit_rate: accuracy.intended_hit_rate(),
            kills_per_shot: if accepted_shots > 0 {
                Some(score.kills as f64 / accepted_shots as f64)
            } else {
                None
            },
            kills_per_minute: kills_per_minute(score.kills, config.duration),
            energy_spent,
            energy_per_kill: energy_per_kill(energy_spent, score.kills),
            mean_planning_ms: mean(&planning_ms),
            max_planning_ms: max_v(&planning_ms),
            mean_total_aim_ms: mean(&total_aim_ms),
            max_total_aim_ms: max_v(&total_aim_ms),
        });
    }

    let layout_count = if config.min_slingshots > 0 && capture {
        server_output.matches("BOTTEST_PLANET").count() / 24
    } else {
        server_output.matches("pmin:").count()
    };

    Ok(TrialOutcome {
        variant: config.variant,
        bots: bot_outcomes,
        planet_layouts: layout_count,
        early_exits,
        shots: shot_summary,
        planet_accuracy,
    })
}

fn find_in_path(exe: &str) -> bool {
    let Some(path_env) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path_env).any(|dir| dir.join(exe).is_file())
}

fn default_timestamp_dir() -> PathBuf {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    PathBuf::from("trial-results").join(format!("{}T{}Z", dur.as_secs(), dur.subsec_micros()))
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, TrialError> {
        let mut base = env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        base.push(format!("{prefix}{pid}-{nanos}"));
        fs::create_dir_all(&base)
            .map_err(|e| TrialError::ProcessError(format!("create temp dir: {e}")))?;
        Ok(Self { path: base })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn run_bot_trials_cli() -> i32 {
    let args: Vec<String> = env::args().collect();
    let program = args.first().map(String::as_str).unwrap_or("run_bot_trials");
    let mut server_source: Option<PathBuf> = None;
    let mut variant_str = "both".to_string();
    let mut bots: usize = 8;
    let mut active_bots: Option<usize> = None;
    let mut duration: f64 = 30.0;
    let mut round_time: usize = 30;
    let mut rate: f64 = 100.0;
    let mut energy_limit: f64 = 200.0;
    let mut extrapoints = "oldest".to_string();
    let mut throttle_ms: usize = 5;
    let mut bonus_frames: usize = 64;
    let mut seed: u64 = 42;
    let mut min_slingshots: usize = 0;
    let mut compare_real_planets = false;
    let mut output_dir: Option<PathBuf> = None;
    let mut bot_script: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: {program} SERVER_SOURCE [--variant both|hidden|informed] [--bots N]\n\
                     [--active-bots N] [--duration S] [--round-time S] [--rate R] [--limit L]\n\
                     [--extrapoints off|random|oldest|best]\n\
                     [--throttle-ms MS] [--bonus-frames F] [--seed S] [--min-slingshots X]\n\
                     [--compare-real-planets] [--output-dir DIR] [--bot-script PATH]"
                );
                return 0;
            }
            "--variant" => {
                i += 1;
                variant_str = args.get(i).cloned().unwrap_or_default();
                if !matches!(variant_str.as_str(), "both" | "hidden" | "informed") {
                    eprintln!("error: --variant must be one of: both, hidden, informed");
                    return 2;
                }
            }
            "--bots" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --bots requires an integer");
                    return 2;
                };
                if !(2..=12).contains(&v) {
                    eprintln!("error: --bots must be between 2 and 12");
                    return 2;
                }
                bots = v;
            }
            "--active-bots" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --active-bots requires an integer");
                    return 2;
                };
                active_bots = Some(v);
            }
            "--duration" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --duration requires a number");
                    return 2;
                };
                duration = v;
            }
            "--round-time" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --round-time requires an integer");
                    return 2;
                };
                round_time = v;
            }
            "--rate" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --rate requires a number");
                    return 2;
                };
                rate = v;
            }
            "--limit" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<f64>() else {
                    eprintln!("error: --limit requires a number");
                    return 2;
                };
                energy_limit = v;
            }
            "--extrapoints" => {
                i += 1;
                extrapoints = args.get(i).cloned().unwrap_or_default();
                if !matches!(extrapoints.as_str(), "off" | "random" | "oldest" | "best") {
                    eprintln!("error: --extrapoints must be one of: off, random, oldest, best");
                    return 2;
                }
            }
            "--throttle-ms" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --throttle-ms requires an integer");
                    return 2;
                };
                throttle_ms = v;
            }
            "--bonus-frames" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --bonus-frames requires an integer");
                    return 2;
                };
                bonus_frames = v;
            }
            "--seed" => {
                i += 1;
                let Ok(v) = args.get(i).map(String::as_str).unwrap_or("").parse::<u64>() else {
                    eprintln!("error: --seed requires an integer");
                    return 2;
                };
                seed = v;
            }
            "--min-slingshots" | "--slingshots" => {
                i += 1;
                let Ok(v) = args
                    .get(i)
                    .map(String::as_str)
                    .unwrap_or("")
                    .parse::<usize>()
                else {
                    eprintln!("error: --min-slingshots requires an integer");
                    return 2;
                };
                min_slingshots = v;
            }
            "--compare-real-planets" => compare_real_planets = true,
            "--output-dir" => {
                i += 1;
                output_dir = args.get(i).map(PathBuf::from);
            }
            "--bot-script" => {
                i += 1;
                bot_script = args.get(i).map(PathBuf::from);
            }
            other if other.starts_with('-') => {
                eprintln!("error: unrecognized argument: {other}");
                return 2;
            }
            positional => {
                if server_source.is_some() {
                    eprintln!("error: unexpected positional argument: {positional}");
                    return 2;
                }
                server_source = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    let Some(server_source) = server_source else {
        eprintln!("error: the following arguments are required: server_source");
        return 2;
    };
    if !duration.is_finite() || duration <= 0.0 || round_time == 0 || bonus_frames == 0 {
        eprintln!("error: duration and round/bonus frames must be positive");
        return 2;
    }
    if let Some(ab) = active_bots {
        if ab == 0 || ab > bots {
            eprintln!("error: active-bots must be between 1 and bots");
            return 2;
        }
    }
    if !((rate - 100.0).abs() < 1e-9 || (0.1..=10.0).contains(&rate)) {
        eprintln!("error: rate must be within 0.1..10.0, or 100 for default");
        return 2;
    }
    if !(10.0..=10000.0).contains(&energy_limit) {
        eprintln!("error: limit must be within 10.0..10000.0");
        return 2;
    }
    for exe in ["nix-shell", "Xvfb", "stdbuf"] {
        if !find_in_path(exe) {
            eprintln!("error: required tool not found: {exe}");
            return 2;
        }
    }

    let resolved_bot = if let Some(custom) = bot_script {
        fs::canonicalize(&custom).unwrap_or(custom)
    } else {
        let exe =
            env::current_exe().unwrap_or_else(|_| PathBuf::from("target/release/newtonwars_bot"));
        exe.with_file_name("newtonwars_bot")
    };
    if !resolved_bot.is_file() {
        eprintln!(
            "error: bot binary does not exist: {}",
            resolved_bot.display()
        );
        return 2;
    }

    let output_directory = output_dir.unwrap_or_else(default_timestamp_dir);
    if output_directory.exists() {
        eprintln!(
            "error: output directory already exists: {}",
            output_directory.display()
        );
        return 2;
    }
    if let Err(e) = fs::create_dir_all(&output_directory) {
        eprintln!("error: cannot create output directory: {e}");
        return 2;
    }

    let variants: Vec<Variant> = match variant_str.as_str() {
        "both" => vec![Variant::Hidden, Variant::Informed],
        "hidden" => vec![Variant::Hidden],
        _ => vec![Variant::Informed],
    };

    let tmp = match TempDirGuard::new("newtonwars-bot-trial-") {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    let test_server = tmp.path.join("NewtonWars");
    let abs_src = fs::canonicalize(&server_source).unwrap_or(server_source);
    if let Err(e) = prepare_test_server(&abs_src, &test_server, bonus_frames) {
        eprintln!("{e}");
        return 1;
    }
    if let Err(e) = build_test_server(&test_server) {
        eprintln!("{e}");
        return 1;
    }

    let mut outcomes = Vec::new();
    for variant in variants {
        let cfg = TrialConfig {
            server_source: test_server.clone(),
            bot_script: resolved_bot.clone(),
            variant,
            bot_count: bots,
            duration,
            round_time,
            throttle_ms,
            bonus_frames,
            seed,
            output_directory: output_directory.clone(),
            min_slingshots,
            compare_real_planets,
            rate,
            energy_limit,
            active_bot_count: active_bots,
            extrapoints: extrapoints.clone(),
        };
        match run_trial(&cfg, &test_server) {
            Ok(outcome) => outcomes.push(outcome),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }

    let mut failed = false;
    let mut variant_json = Vec::new();
    for result in &outcomes {
        println!(
            "{}: {} isolated bots; observed {} layouts",
            result.variant.as_str(),
            result.bots.len(),
            result.planet_layouts
        );
        println!("  bot             points  kills deaths shots  intended/resolved rate     k/m  e/kill  aims errors resets");
        for bot in &result.bots {
            let intended_rate = match bot.intended_hit_rate {
                None => "-".to_string(),
                Some(r) => format!("{:.1}%", r * 100.0),
            };
            let energy_per_kill = bot
                .energy_per_kill
                .map_or_else(|| "-".to_string(), |value| format!("{value:.1}"));
            println!(
                "  {:<15} {:>6} {:>6} {:>6} {:>5} {:>3}/{:<3} {:>8} {:>7.1} {:>7} {:>5} {:>6} {:>6}",
                bot.name,
                bot.points,
                bot.kills,
                bot.deaths,
                bot.planned_shots,
                bot.intended_hits,
                bot.resolved_target_shots,
                intended_rate,
                bot.kills_per_minute,
                energy_per_kill,
                bot.aims,
                bot.failures,
                bot.resets
            );
        }
        let opp_rate = match result.shots.opponent_hit_rate {
            None => "None".to_string(),
            Some(r) => format!("{r:.4}"),
        };
        println!(
            "  telemetry launches={} resolved={} opponent_hits={} self_hits={} scores={} primary_scores={} debris_scores={} reconciled_scores={} opponent_hit_rate={} terminals={:?} statuses={:?}",
            result.shots.server_launches,
            result.shots.resolved_launches,
            result.shots.opponent_hit_shots,
            result.shots.self_hit_shots,
            result.shots.score_rows,
            result.shots.primary_score_rows,
            result.shots.debris_score_rows,
            result.shots.reconciled_score_rows,
            opp_rate,
            result.shots.terminal_counts,
            result.shots.status_counts
        );
        if let Some(accuracy) = &result.planet_accuracy {
            println!(
                "  planet_accuracy round={} bots={} matched={:.2}/{} fp={:.2} pos_err={:.1} max_pos_err={:.1} radius_err={:.1} mass_err={:.1}%",
                accuracy.round_id,
                accuracy.bots_evaluated,
                accuracy.mean_matched,
                accuracy.true_planets,
                accuracy.mean_false_positives,
                accuracy.mean_pos_err,
                accuracy.max_pos_err,
                accuracy.mean_radius_err,
                accuracy.mean_mass_rel_err * 100.0
            );
        }
        let any_accepted = result.bots.iter().any(|b| b.accepted_shots > 0);
        let any_failure = result.bots.iter().any(|b| b.failures > 0);
        failed |= !result.early_exits.is_empty() || !any_accepted || any_failure;

        variant_json.push(result.to_json());
    }

    let report = JsonValue::Object(vec![
        ("seed".to_string(), JsonValue::Int(seed as i64)),
        ("duration".to_string(), JsonValue::Float(duration)),
        ("extrapoints".to_string(), JsonValue::Str(extrapoints.clone())),
        (
            "active_bots".to_string(),
            match active_bots {
                Some(n) => JsonValue::Int(n as i64),
                None => JsonValue::Null,
            },
        ),
        ("round_time".to_string(), JsonValue::Int(round_time as i64)),
        ("rate".to_string(), JsonValue::Float(rate)),
        ("energy_limit".to_string(), JsonValue::Float(energy_limit)),
        (
            "throttle_ms".to_string(),
            JsonValue::Int(throttle_ms as i64),
        ),
        (
            "bonus_frames".to_string(),
            JsonValue::Int(bonus_frames as i64),
        ),
        (
            "bot_script".to_string(),
            JsonValue::Str(resolved_bot.to_string_lossy().into_owned()),
        ),
        ("passed".to_string(), JsonValue::Bool(!failed)),
        ("variants".to_string(), JsonValue::Array(variant_json)),
    ]);
    let summary_text = format!("{}\n", report.to_pretty_string());
    if let Err(e) = fs::write(output_directory.join("summary.json"), summary_text) {
        eprintln!("error writing summary.json: {e}");
        return 1;
    }
    println!("Saved logs and report: {}", output_directory.display());
    if failed {
        1
    } else {
        0
    }
}

// ---------- Handout Comparison Matrix Runner ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlgorithmMode {
    Current,
    Handout,
    Combined,
}

impl AlgorithmMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Current => "current",
            Self::Handout => "handout",
            Self::Combined => "combined",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScorecardConfig {
    Visible,
    Hidden,
    Slingshot1,
    Slingshot2,
    Slingshot3,
}

impl ScorecardConfig {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Visible => "visible",
            Self::Hidden => "hidden",
            Self::Slingshot1 => "slingshot-1",
            Self::Slingshot2 => "slingshot-2",
            Self::Slingshot3 => "slingshot-3",
        }
    }
}

pub fn run_handout_comparison_cli() -> i32 {
    let args: Vec<String> = env::args().collect();
    let program = args
        .first()
        .map(String::as_str)
        .unwrap_or("run_handout_comparison");
    let mut server: Option<PathBuf> = None;
    let mut root: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: {program} --server SERVER_DIR --root OUTPUT_ROOT");
                return 0;
            }
            "--server" => {
                i += 1;
                server = args.get(i).map(PathBuf::from);
            }
            "--root" => {
                i += 1;
                root = args.get(i).map(PathBuf::from);
            }
            other => {
                eprintln!("error: unknown argument: {other}");
                return 2;
            }
        }
        i += 1;
    }
    let (Some(server), Some(root)) = (server, root) else {
        eprintln!("error: --server and --root are required");
        return 2;
    };
    let abs_server = fs::canonicalize(&server).unwrap_or(server);
    if !abs_server.is_dir() {
        eprintln!(
            "error: server source directory does not exist: {}",
            abs_server.display()
        );
        return 2;
    }
    if let Err(e) = fs::create_dir_all(&root) {
        eprintln!("error: mkdir {}: {e}", root.display());
        return 2;
    }
    let abs_root = fs::canonicalize(&root).unwrap_or(root);
    let exe = env::current_exe()
        .unwrap_or_else(|_| PathBuf::from("target/release/run_handout_comparison"));
    let runner_bin = exe.with_file_name("run_bot_trials");
    let trial_bot_bin = exe.with_file_name("handout_trial_bot");

    let specs = [
        (
            AlgorithmMode::Current,
            ScorecardConfig::Visible,
            "informed",
            0usize,
        ),
        (AlgorithmMode::Current, ScorecardConfig::Hidden, "hidden", 0),
        (
            AlgorithmMode::Current,
            ScorecardConfig::Slingshot1,
            "informed",
            1,
        ),
        (
            AlgorithmMode::Current,
            ScorecardConfig::Slingshot2,
            "informed",
            2,
        ),
        (
            AlgorithmMode::Current,
            ScorecardConfig::Slingshot3,
            "informed",
            3,
        ),
        (
            AlgorithmMode::Handout,
            ScorecardConfig::Visible,
            "informed",
            0,
        ),
        (AlgorithmMode::Handout, ScorecardConfig::Hidden, "hidden", 0),
        (
            AlgorithmMode::Handout,
            ScorecardConfig::Slingshot1,
            "informed",
            1,
        ),
        (
            AlgorithmMode::Handout,
            ScorecardConfig::Slingshot2,
            "informed",
            2,
        ),
        (
            AlgorithmMode::Handout,
            ScorecardConfig::Slingshot3,
            "informed",
            3,
        ),
        (
            AlgorithmMode::Combined,
            ScorecardConfig::Visible,
            "informed",
            0,
        ),
        (
            AlgorithmMode::Combined,
            ScorecardConfig::Hidden,
            "hidden",
            0,
        ),
        (
            AlgorithmMode::Combined,
            ScorecardConfig::Slingshot1,
            "informed",
            1,
        ),
        (
            AlgorithmMode::Combined,
            ScorecardConfig::Slingshot2,
            "informed",
            2,
        ),
        (
            AlgorithmMode::Combined,
            ScorecardConfig::Slingshot3,
            "informed",
            3,
        ),
    ];

    let mut failures = Vec::new();
    for (idx, &(mode, cfg, variant, slingshots)) in specs.iter().enumerate() {
        let key = format!("{}-{}", mode.as_str(), cfg.as_str());
        let output = abs_root.join(&key);
        if output.exists() {
            println!(
                "[{:02}/{:02}] SKIP existing {} {}",
                idx + 1,
                specs.len(),
                mode.as_str(),
                cfg.as_str()
            );
            continue;
        }
        println!(
            "[{:02}/{:02}] {} {}",
            idx + 1,
            specs.len(),
            mode.as_str(),
            cfg.as_str()
        );
        let mut cmd = Command::new(&runner_bin);
        cmd.args([
            abs_server.to_string_lossy().as_ref(),
            "--variant",
            variant,
            "--bot-script",
            trial_bot_bin.to_string_lossy().as_ref(),
            "--bots",
            "8",
            "--duration",
            "300",
            "--round-time",
            "30",
            "--rate",
            "100",
            "--limit",
            "200",
            "--throttle-ms",
            "5",
            "--bonus-frames",
            "64",
            "--seed",
            "42",
            "--min-slingshots",
            &slingshots.to_string(),
            "--output-dir",
            output.to_string_lossy().as_ref(),
        ]);
        match mode {
            AlgorithmMode::Current => {
                cmd.env("NW_HANDOUT_MODE", "off");
            }
            AlgorithmMode::Handout => {
                cmd.env("NW_HANDOUT_MODE", "handout")
                    .env("NW_HANDOUT_SPAWN", "1");
            }
            AlgorithmMode::Combined => {
                cmd.env("NW_HANDOUT_MODE", "combined")
                    .env("NW_HANDOUT_SPAWN", "1");
            }
        }
        match cmd.status() {
            Ok(st) if st.success() => {}
            Ok(st) => {
                let msg = format!("{key} (exit {:?})", st.code());
                println!("FAILED but continuing: {msg}");
                failures.push(msg);
            }
            Err(e) => {
                let msg = format!("{key} ({e})");
                println!("FAILED but continuing: {msg}");
                failures.push(msg);
            }
        }
    }
    println!("processed all {} runs: {}", specs.len(), abs_root.display());
    if !failures.is_empty() {
        println!("failed runs: {}", failures.join(", "));
    }
    0
}

// ---------- Handout Scorecard Aggregator ----------

pub const SCORECARD_DURATION: i64 = 300;
pub const SCORECARD_SEED: i64 = 42;

#[derive(Debug, Clone)]
pub struct ScoreRow {
    pub mode: AlgorithmMode,
    pub config: ScorecardConfig,
    pub bots: usize,
    pub points: i64,
    pub kills: i64,
    pub kill_min: i64,
    pub kill_max: i64,
    pub deaths: i64,
    pub accepted_shots: i64,
    pub feedback_corrections: i64,
    pub kills_per_shot: Option<f64>,
    pub kills_per_minute: Option<f64>,
    pub opponent_hit_shots: i64,
    pub self_hit_shots: i64,
    pub opponent_hit_rate: Option<f64>,
    pub mean_planning_ms: Option<f64>,
    pub max_planning_ms: Option<f64>,
    pub mean_total_aim_ms: Option<f64>,
    pub max_total_aim_ms: Option<f64>,
    pub failures: i64,
    pub resets: i64,
    pub planet_layouts: i64,
}

fn parse_scorecard_key(name: &str) -> Result<(AlgorithmMode, ScorecardConfig), TrialError> {
    let Some((m, c)) = name.split_once('-') else {
        return Err(TrialError::ScorecardError(format!(
            "unexpected run directory name: {name}"
        )));
    };
    let mode = match m {
        "current" => AlgorithmMode::Current,
        "handout" => AlgorithmMode::Handout,
        "combined" => AlgorithmMode::Combined,
        _ => {
            return Err(TrialError::ScorecardError(format!(
                "unexpected mode in {name}"
            )))
        }
    };
    let config = match c {
        "visible" => ScorecardConfig::Visible,
        "hidden" => ScorecardConfig::Hidden,
        "slingshot-1" => ScorecardConfig::Slingshot1,
        "slingshot-2" => ScorecardConfig::Slingshot2,
        "slingshot-3" => ScorecardConfig::Slingshot3,
        _ => {
            return Err(TrialError::ScorecardError(format!(
                "unexpected config in {name}"
            )))
        }
    };
    Ok((mode, config))
}

fn collect_runs_recursive(
    dir: &Path,
    expected: &HashSet<String>,
    found: &mut BTreeMap<String, PathBuf>,
) -> Result<(), TrialError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| TrialError::ScorecardError(format!("read {}: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| TrialError::ScorecardError(format!("entry: {e}")))?;
        let p = entry.path();
        if p.is_dir() {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if expected.contains(name) {
                    if let Some(prev) = found.insert(name.to_string(), p.clone()) {
                        return Err(TrialError::ScorecardError(format!(
                            "duplicate run key {name}: {} and {}",
                            prev.display(),
                            p.display()
                        )));
                    }
                    continue;
                }
            }
            collect_runs_recursive(&p, expected, found)?;
        }
    }
    Ok(())
}

pub fn build_scorecard(
    root: &Path,
    output: &Path,
    real_bot: Option<&str>,
) -> Result<Vec<ScoreRow>, TrialError> {
    let modes = [
        AlgorithmMode::Current,
        AlgorithmMode::Handout,
        AlgorithmMode::Combined,
    ];
    let configs = [
        ScorecardConfig::Visible,
        ScorecardConfig::Hidden,
        ScorecardConfig::Slingshot1,
        ScorecardConfig::Slingshot2,
        ScorecardConfig::Slingshot3,
    ];
    let expected: HashSet<String> = modes
        .iter()
        .flat_map(|m| {
            configs
                .iter()
                .map(move |c| format!("{}-{}", m.as_str(), c.as_str()))
        })
        .collect();
    let mut found = BTreeMap::new();
    collect_runs_recursive(root, &expected, &mut found)?;
    let missing: Vec<String> = expected
        .iter()
        .filter(|k| !found.contains_key(*k))
        .cloned()
        .collect();
    if !missing.is_empty() {
        let mut sorted = missing;
        sorted.sort();
        return Err(TrialError::ScorecardError(format!(
            "missing run directories: {}",
            sorted.join(", ")
        )));
    }

    let mut rows = Vec::new();
    for (key, dir) in &found {
        let (mode, config) = parse_scorecard_key(key)?;
        let summary_path = dir.join("summary.json");
        let raw = fs::read_to_string(&summary_path).map_err(|e| {
            TrialError::ScorecardError(format!("cannot read {}: {e}", summary_path.display()))
        })?;
        let doc = JsonValue::parse(&raw).map_err(|e| {
            TrialError::ScorecardError(format!("cannot parse {}: {e}", summary_path.display()))
        })?;
        let duration_ok = doc
            .get("duration")
            .and_then(JsonValue::as_f64)
            .is_some_and(|d| (d - SCORECARD_DURATION as f64).abs() < 1e-9);
        let seed_ok = doc
            .get("seed")
            .and_then(JsonValue::as_i64)
            .is_some_and(|s| s == SCORECARD_SEED);
        if !duration_ok || !seed_ok {
            return Err(TrialError::ScorecardError(format!(
                "{} must have duration={} and seed={}",
                summary_path.display(),
                SCORECARD_DURATION,
                SCORECARD_SEED
            )));
        }
        let Some(variants) = doc.get("variants").and_then(JsonValue::as_array) else {
            return Err(TrialError::ScorecardError(format!(
                "{} must contain a variants list",
                summary_path.display()
            )));
        };
        if variants.is_empty() {
            return Err(TrialError::ScorecardError(format!(
                "{} has no variants",
                summary_path.display()
            )));
        }

        let mut selected_bots = Vec::new();
        let mut opp_hits = 0i64;
        let mut self_hits = 0i64;
        let mut resolved_launches = 0i64;
        let mut planet_layouts = 0i64;

        for v in variants {
            opp_hits += v
                .get("opponent_hit_shots")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            self_hits += v
                .get("self_hit_shots")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            resolved_launches += v
                .get("resolved_launches")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            planet_layouts += v
                .get("planet_layouts")
                .and_then(JsonValue::as_i64)
                .unwrap_or(0);
            if let Some(blist) = v.get("bots").and_then(JsonValue::as_array) {
                for b in blist {
                    if let Some(target_name) = real_bot {
                        if b.get("name").and_then(JsonValue::as_str) != Some(target_name) {
                            continue;
                        }
                    }
                    selected_bots.push(b);
                }
            }
        }
        if selected_bots.is_empty() {
            return Err(TrialError::ScorecardError(format!(
                "{} has no bot outcomes",
                dir.display()
            )));
        }

        let points: i64 = selected_bots
            .iter()
            .map(|b| b.get("points").and_then(JsonValue::as_i64).unwrap_or(0))
            .sum();
        let kills: i64 = selected_bots
            .iter()
            .map(|b| b.get("kills").and_then(JsonValue::as_i64).unwrap_or(0))
            .sum();
        let kill_min = selected_bots
            .iter()
            .map(|b| b.get("kills").and_then(JsonValue::as_i64).unwrap_or(0))
            .min()
            .unwrap_or(0);
        let kill_max = selected_bots
            .iter()
            .map(|b| b.get("kills").and_then(JsonValue::as_i64).unwrap_or(0))
            .max()
            .unwrap_or(0);
        let deaths: i64 = selected_bots
            .iter()
            .map(|b| b.get("deaths").and_then(JsonValue::as_i64).unwrap_or(0))
            .sum();
        let shots: i64 = selected_bots
            .iter()
            .map(|b| {
                b.get("accepted_shots")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0)
            })
            .sum();
        let corrections: i64 = selected_bots
            .iter()
            .map(|b| {
                b.get("feedback_corrections")
                    .and_then(JsonValue::as_i64)
                    .unwrap_or(0)
            })
            .sum();
        let failures: i64 = selected_bots
            .iter()
            .map(|b| b.get("failures").and_then(JsonValue::as_i64).unwrap_or(0))
            .sum();
        let resets: i64 = selected_bots
            .iter()
            .map(|b| b.get("resets").and_then(JsonValue::as_i64).unwrap_or(0))
            .sum();

        let pooled_mean = |field: &str| -> Option<f64> {
            let vals: Vec<f64> = selected_bots
                .iter()
                .filter_map(|b| b.get(field).and_then(JsonValue::as_f64))
                .collect();
            if vals.is_empty() {
                None
            } else {
                Some(vals.iter().sum::<f64>() / vals.len() as f64)
            }
        };
        let pooled_max = |field: &str| -> Option<f64> {
            selected_bots
                .iter()
                .filter_map(|b| b.get(field).and_then(JsonValue::as_f64))
                .reduce(f64::max)
        };

        rows.push(ScoreRow {
            mode,
            config,
            bots: selected_bots.len(),
            points,
            kills,
            kill_min,
            kill_max,
            deaths,
            accepted_shots: shots,
            feedback_corrections: corrections,
            kills_per_shot: if shots > 0 {
                Some(kills as f64 / shots as f64)
            } else {
                None
            },
            kills_per_minute: Some(
                kills as f64 / (selected_bots.len() as f64 * (SCORECARD_DURATION as f64 / 60.0)),
            ),
            opponent_hit_shots: opp_hits,
            self_hit_shots: self_hits,
            opponent_hit_rate: if resolved_launches > 0 {
                Some(opp_hits as f64 / resolved_launches as f64)
            } else {
                None
            },
            mean_planning_ms: pooled_mean("mean_planning_ms"),
            max_planning_ms: pooled_max("max_planning_ms"),
            mean_total_aim_ms: pooled_mean("mean_total_aim_ms"),
            max_total_aim_ms: pooled_max("max_total_aim_ms"),
            failures,
            resets,
            planet_layouts,
        });
    }

    fs::create_dir_all(output)
        .map_err(|e| TrialError::ScorecardError(format!("mkdir {}: {e}", output.display())))?;
    let columns = [
        "mode",
        "config",
        "bots",
        "points",
        "kills",
        "kill_min",
        "kill_max",
        "deaths",
        "accepted_shots",
        "feedback_corrections",
        "kills_per_shot",
        "kills_per_minute",
        "opponent_hit_shots",
        "self_hit_shots",
        "opponent_hit_rate",
        "mean_planning_ms",
        "max_planning_ms",
        "mean_total_aim_ms",
        "max_total_aim_ms",
        "failures",
        "resets",
        "planet_layouts",
    ];
    let opt_str = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => format!("{x}"),
        _ => String::new(),
    };
    let mut csv_out = format!("{}\n", columns.join(","));
    let mut md_lines = vec![
        "# Handout scorecard".to_string(),
        String::new(),
        format!("| {} |", columns.join(" | ")),
        format!("| {} |", vec!["---"; columns.len()].join(" | ")),
    ];
    for r in &rows {
        let vals = [
            r.mode.as_str().to_string(),
            r.config.as_str().to_string(),
            r.bots.to_string(),
            r.points.to_string(),
            r.kills.to_string(),
            r.kill_min.to_string(),
            r.kill_max.to_string(),
            r.deaths.to_string(),
            r.accepted_shots.to_string(),
            r.feedback_corrections.to_string(),
            opt_str(r.kills_per_shot),
            opt_str(r.kills_per_minute),
            r.opponent_hit_shots.to_string(),
            r.self_hit_shots.to_string(),
            opt_str(r.opponent_hit_rate),
            opt_str(r.mean_planning_ms),
            opt_str(r.max_planning_ms),
            opt_str(r.mean_total_aim_ms),
            opt_str(r.max_total_aim_ms),
            r.failures.to_string(),
            r.resets.to_string(),
            r.planet_layouts.to_string(),
        ];
        csv_out.push_str(&format!("{}\n", vals.join(",")));
        md_lines.push(format!("| {} |", vals.join(" | ")));
    }
    fs::write(output.join("comparison.csv"), csv_out)
        .map_err(|e| TrialError::ScorecardError(format!("write comparison.csv: {e}")))?;
    fs::write(
        output.join("comparison.md"),
        format!("{}\n", md_lines.join("\n")),
    )
    .map_err(|e| TrialError::ScorecardError(format!("write comparison.md: {e}")))?;

    Ok(rows)
}

pub fn run_handout_scorecard_cli() -> i32 {
    let args: Vec<String> = env::args().collect();
    let mut root: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut real_bot: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: handout_scorecard --root ROOT --output DIR [--real-bot NAME]");
                return 0;
            }
            "--root" => {
                i += 1;
                root = args.get(i).map(PathBuf::from);
            }
            "--output" => {
                i += 1;
                output = args.get(i).map(PathBuf::from);
            }
            "--real-bot" => {
                i += 1;
                real_bot = args.get(i).cloned();
            }
            other => {
                eprintln!("error: unknown argument: {other}");
                return 2;
            }
        }
        i += 1;
    }
    let (Some(root), Some(output)) = (root, output) else {
        eprintln!("error: --root and --output are required");
        return 2;
    };
    if let Err(e) = build_scorecard(&root, &output, real_bot.as_deref()) {
        eprintln!("scorecard error: {e}");
        return 1;
    }
    0
}

#[cfg(test)]
mod planet_snapshot_tests {
    use super::parse_planet_snapshots;

    #[test]
    fn planet_snapshots_follow_round_attribution_in_log_order() {
        let output = concat!(
            "server announced round 4; reset learned data\n",
            "NW_LAUNCH {\"round_id\":null,\"gravity_planets\":[[100,200,20,8000]]}\n",
            "NW_PLANET_COMPARE {\"round_id\":5,\"round_epoch\":2}\n",
            "NW_LAUNCH {\"round_id\":5,\"gravity_planets\":[[300,400,30,9000]]}\n",
        );

        let snapshots = parse_planet_snapshots(output);

        assert_eq!(snapshots.len(), 2);
        assert_eq!(snapshots[0].round_id, Some(4));
        assert_eq!(snapshots[1].round_id, Some(5));
        assert_eq!(snapshots[0].planets[0].0, 100.0);
        assert_eq!(snapshots[1].planets[0].0, 300.0);

        let v9_output = concat!(
            "NW_LAUNCH {\"round_id\":null,\"round_epoch\":0,\"gravity_planets\":[[100,200,20,8000]]}\n",
            "multiple players repositioned; reset learned planet map for the new round\n",
        );
        let v9_snapshots = parse_planet_snapshots(v9_output);
        assert_eq!(v9_snapshots.len(), 1);
        assert_eq!(v9_snapshots[0].round_id, Some(1));

        let v10_output = concat!(
            "server announced round 1; reset learned data\n",
            "NW_LAUNCH {\"round_id\":1,\"round_epoch\":0,\"gravity_planets\":[[100,200,20,8000]]}\n",
            "server announced round 2; reset learned data\n",
            "NW_LAUNCH {\"round_id\":2,\"round_epoch\":1,\"gravity_planets\":[[300,400,30,9000]]}\n",
        );
        let v10_snapshots = parse_planet_snapshots(v10_output);
        assert_eq!(
            v10_snapshots
                .iter()
                .map(|snapshot| snapshot.round_id)
                .collect::<Vec<_>>(),
            vec![Some(1), Some(2)]
        );
    }
}

#[cfg(test)]
mod bot_energy_metrics_tests {
    use super::{
        accepted_shot_energy, energy_per_kill, kills_per_minute, BotOutcome, ShotAccuracy,
    };

    #[test]
    fn accepted_shot_energy_and_efficiency_match_trial_accuracy_metrics() {
        let output = concat!(
            "shot accepted: speed=15.0, angle=2.00°\n",
            "shot accepted: speed=8.0, angle=3.00°\n",
            "shot accepted: speed=12.5, angle=4.00°\n",
            "debug: shot accepted: speed=99.0\n",
        );
        let energy_spent = accepted_shot_energy(output);
        let accuracy = ShotAccuracy {
            planned_shots: 3,
            resolved_shots: 2,
            intended_hits: 1,
            other_opponent_hits: 0,
        };

        assert_eq!(energy_spent, 35.5);
        assert_eq!(energy_per_kill(energy_spent, 5), Some(7.1));
        assert_eq!(energy_per_kill(energy_spent, 0), None);
        assert_eq!(kills_per_minute(7, 120.0), 3.5);
        assert_eq!(accuracy.intended_hit_rate(), Some(0.5));

        let outcome = BotOutcome {
            name: "Gravitoast".to_string(),
            points: 7,
            kills: 5,
            deaths: 1,
            aims: 3,
            speed_min: 8.0,
            speed_max: 15.0,
            angle_min: 2.0,
            angle_max: 4.0,
            paths: 4,
            planet_regions: 20,
            failures: 0,
            resets: 0,
            accepted_shots: 3,
            feedback_corrections: 0,
            planned_shots: accuracy.planned_shots,
            resolved_target_shots: accuracy.resolved_shots,
            intended_hits: accuracy.intended_hits,
            other_opponent_hits: accuracy.other_opponent_hits,
            intended_hit_rate: accuracy.intended_hit_rate(),
            kills_per_shot: Some(5.0 / 3.0),
            kills_per_minute: kills_per_minute(5, 120.0),
            energy_spent,
            energy_per_kill: energy_per_kill(energy_spent, 5),
            mean_planning_ms: None,
            max_planning_ms: None,
            mean_total_aim_ms: None,
            max_total_aim_ms: None,
        };
        let json = outcome.to_json().to_compact_string();
        assert!(json.contains("\"energy_spent\":35.5"));
        assert!(json.contains("\"energy_per_kill\":7.1"));
        assert!(json.contains("\"kills_per_minute\":2.5"));
        assert!(json.contains("\"intended_hit_rate\":0.5"));
    }
}
