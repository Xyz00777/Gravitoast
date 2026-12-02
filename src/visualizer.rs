//! Live HTTP tactical visualizer and self-contained HTML exporter.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::gravity::{GravityField, PlanetRegion};
use crate::json::JsonValue;
use crate::planet_eval::PlanetComparisonReport;
use crate::protocol::{Planet, Point};
use crate::strategy::{cached_hidden_grid_metadata, AimContext, PlannerGridMetadata, ShotPlan};

const HTML_TEMPLATE: &str = include_str!("visualizer_template.html");

fn unix_timestamp_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[derive(Debug)]
enum VizEvent {
    Shot(JsonValue),
    OppShot(JsonValue),
    Death(JsonValue),
    Players {
        plist: Vec<JsonValue>,
        own_id: Option<u32>,
    },
    Field {
        cells: Vec<JsonValue>,
        planet_dicts: Vec<JsonValue>,
        impacts: Vec<JsonValue>,
    },
    TruthPlanets(Vec<JsonValue>),
    PlanetComparison(JsonValue),
    Clear,
    FlushNow,
    Stop,
}

#[derive(Default)]
struct CachedBuffers {
    json_bytes: Vec<u8>,
    html_bytes: Vec<u8>,
}

struct VizStateBuilder {
    round_id: usize,
    own_id: Option<u32>,
    players: Vec<JsonValue>,
    planet_dicts: Vec<JsonValue>,
    truth_planets: Vec<JsonValue>,
    planet_comparison: Option<JsonValue>,
    impacts: Vec<JsonValue>,
    gravity_cells: Vec<JsonValue>,
    planner_grid: Option<JsonValue>,
    shot_dicts: Vec<JsonValue>,
    opp_shot_dicts: Vec<JsonValue>,
    death_dicts: Vec<JsonValue>,
    kills: usize,
}

impl VizStateBuilder {
    fn new() -> Self {
        Self {
            round_id: 1,
            own_id: None,
            players: Vec::new(),
            planet_dicts: Vec::new(),
            truth_planets: Vec::new(),
            planet_comparison: None,
            impacts: Vec::new(),
            gravity_cells: Vec::new(),
            planner_grid: None,
            shot_dicts: Vec::new(),
            opp_shot_dicts: Vec::new(),
            death_dicts: Vec::new(),
            kills: 0,
        }
    }

    fn apply(&mut self, event: VizEvent, has_planets_flag: &AtomicBool) -> bool {
        match event {
            VizEvent::Shot(val) => {
                if val.get("hit").and_then(JsonValue::as_bool) == Some(true) {
                    self.kills += 1;
                }
                self.shot_dicts.push(val);
                if self.shot_dicts.len() > 50 {
                    let excess = self.shot_dicts.len() - 50;
                    self.shot_dicts.drain(..excess);
                }
                false
            }
            VizEvent::OppShot(val) => {
                self.opp_shot_dicts.push(val);
                if self.opp_shot_dicts.len() > 30 {
                    let excess = self.opp_shot_dicts.len() - 30;
                    self.opp_shot_dicts.drain(..excess);
                }
                false
            }
            VizEvent::Death(val) => {
                self.death_dicts.push(val);
                if self.death_dicts.len() > 20 {
                    let excess = self.death_dicts.len() - 20;
                    self.death_dicts.drain(..excess);
                }
                false
            }
            VizEvent::Players { plist, own_id } => {
                self.players = plist;
                self.own_id = own_id;
                false
            }
            VizEvent::Field {
                cells,
                planet_dicts,
                impacts,
            } => {
                has_planets_flag.store(!planet_dicts.is_empty(), Ordering::Relaxed);
                self.gravity_cells = cells;
                self.planet_dicts = planet_dicts;
                self.impacts = impacts;
                false
            }
            VizEvent::TruthPlanets(planets) => {
                self.truth_planets = planets;
                false
            }
            VizEvent::PlanetComparison(report) => {
                self.planet_comparison = Some(report);
                false
            }
            VizEvent::Clear => {
                self.round_id += 1;
                self.planet_dicts.clear();
                self.truth_planets.clear();
                self.planet_comparison = None;
                self.impacts.clear();
                self.gravity_cells.clear();
                self.planner_grid = None;
                self.shot_dicts.clear();
                self.opp_shot_dicts.clear();
                self.death_dicts.clear();
                self.kills = 0;
                has_planets_flag.store(false, Ordering::Relaxed);
                false
            }
            VizEvent::FlushNow => true,
            VizEvent::Stop => false,
        }
    }

    fn build_buffers(&self) -> CachedBuffers {
        let stats = if self.kills > 0 {
            JsonValue::Object(vec![("kills".to_string(), JsonValue::Int(self.kills as i64))])
        } else {
            JsonValue::Object(Vec::new())
        };
        let data = JsonValue::Object(vec![
            ("round_id".to_string(), JsonValue::Int(self.round_id as i64)),
            ("timestamp".to_string(), JsonValue::Float(unix_timestamp_secs())),
            (
                "own_id".to_string(),
                match self.own_id {
                    Some(id) => JsonValue::Int(id as i64),
                    None => JsonValue::Null,
                },
            ),
            ("players".to_string(), JsonValue::Array(self.players.clone())),
            ("planets".to_string(), JsonValue::Array(self.planet_dicts.clone())),
            (
                "truth_planets".to_string(),
                JsonValue::Array(self.truth_planets.clone()),
            ),
            (
                "planet_comparison".to_string(),
                self.planet_comparison.clone().unwrap_or(JsonValue::Null),
            ),
            ("impacts".to_string(), JsonValue::Array(self.impacts.clone())),
            (
                "gravity_cells".to_string(),
                JsonValue::Array(self.gravity_cells.clone()),
            ),
            (
                "planner_grid".to_string(),
                self.planner_grid.clone().unwrap_or(JsonValue::Null),
            ),
            ("shots".to_string(), JsonValue::Array(self.shot_dicts.clone())),
            (
                "opponent_shots".to_string(),
                JsonValue::Array(self.opp_shot_dicts.clone()),
            ),
            ("deaths".to_string(), JsonValue::Array(self.death_dicts.clone())),
            ("stats".to_string(), stats),
        ]);
        let json_str = data.to_compact_string();
        let html_str = HTML_TEMPLATE.replace("__STATE_JSON__", &json_str);
        CachedBuffers {
            json_bytes: json_str.into_bytes(),
            html_bytes: html_str.into_bytes(),
        }
    }
}

fn spawn_http_server(
    host: &str,
    port: u16,
    buffers: Arc<Mutex<CachedBuffers>>,
    stop_flag: Arc<AtomicBool>,
) -> Option<(u16, JoinHandle<()>)> {
    let mut listener_opt = None;
    let mut active_port = port;
    for offset in 0..20u16 {
        let try_port = port.saturating_add(offset);
        if let Ok(listener) = TcpListener::bind((host, try_port)) {
            active_port = listener.local_addr().map(|a| a.port()).unwrap_or(try_port);
            listener_opt = Some(listener);
            break;
        }
    }
    if listener_opt.is_none() {
        if let Ok(listener) = TcpListener::bind((host, 0)) {
            active_port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
            listener_opt = Some(listener);
        }
    }
    let listener = listener_opt?;
    let _ = listener.set_nonblocking(true);

    let handle = thread::Builder::new()
        .name("visualizer-http".to_string())
        .spawn(move || {
            while !stop_flag.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _addr)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let bufs = Arc::clone(&buffers);
                        let _ = thread::spawn(move || {
                            let mut reader = BufReader::new(&stream);
                            let mut request_line = String::new();
                            if reader.read_line(&mut request_line).is_err() {
                                return;
                            }
                            let path = request_line
                                .split_whitespace()
                                .nth(1)
                                .unwrap_or("/");
                            let (status, content_type, cors, body) = match path {
                                "/" | "/index.html" => {
                                    let guard = bufs.lock().unwrap();
                                    (
                                        "200 OK",
                                        "text/html; charset=utf-8",
                                        false,
                                        guard.html_bytes.clone(),
                                    )
                                }
                                "/api/state" => {
                                    let guard = bufs.lock().unwrap();
                                    (
                                        "200 OK",
                                        "application/json; charset=utf-8",
                                        true,
                                        guard.json_bytes.clone(),
                                    )
                                }
                                _ => ("404 Not Found", "text/plain; charset=utf-8", false, Vec::new()),
                            };
                            let mut hdr = format!(
                                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n",
                                body.len()
                            );
                            if cors {
                                hdr.push_str("Access-Control-Allow-Origin: *\r\n");
                            }
                            hdr.push_str("Connection: close\r\n\r\n");
                            if stream.write_all(hdr.as_bytes()).is_ok() && !body.is_empty() {
                                let _ = stream.write_all(&body);
                            }
                            let _ = stream.flush();
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(50));
                    }
                    Err(_) => break,
                }
            }
        })
        .ok()?;
    Some((active_port, handle))
}

pub struct BotVisualizer {
    export_path: Option<PathBuf>,
    sender: Sender<VizEvent>,
    buffers: Arc<Mutex<CachedBuffers>>,
    stop_flag: Arc<AtomicBool>,
    has_planets: Arc<AtomicBool>,
    planner_grid: Arc<Mutex<Option<(u64, PlannerGridMetadata)>>>,
    planner_generation: Arc<AtomicU64>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
    http_handle: Mutex<Option<JoinHandle<()>>>,
    pub active_port: Option<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashEvidence {
    Confirmed,
    Suspected,
}

pub enum VisualPlanetGeometry<'a> {
    Visible(&'a [Planet]),
    Hidden(&'a [PlanetRegion]),
}

pub fn classify_visual_planet_contact(
    endpoint: Point,
    geometry: VisualPlanetGeometry<'_>,
) -> Option<CrashEvidence> {
    match geometry {
        VisualPlanetGeometry::Visible(planets) => planets
            .iter()
            .any(|planet| endpoint.dist(Point::new(planet.x, planet.y)) <= planet.radius)
            .then_some(CrashEvidence::Confirmed),
        VisualPlanetGeometry::Hidden(regions) => regions
            .iter()
            .any(|region| {
                region.hits > 0
                    && endpoint.dist(Point::new(region.x, region.y)) <= region.radius
            })
            .then_some(CrashEvidence::Suspected),
    }
}

impl BotVisualizer {
    pub fn new(export_path: Option<PathBuf>, live_server: bool, port: u16) -> Self {
        let (tx, rx) = mpsc::channel::<VizEvent>();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let has_planets = Arc::new(AtomicBool::new(false));
        let planner_grid = Arc::new(Mutex::new(None));
        let planner_generation = Arc::new(AtomicU64::new(0));
        let builder = VizStateBuilder::new();
        let initial_buffers = builder.build_buffers();
        let buffers = Arc::new(Mutex::new(initial_buffers));

        let worker_buffers = Arc::clone(&buffers);
        let worker_stop = Arc::clone(&stop_flag);
        let worker_has_planets = Arc::clone(&has_planets);
        let worker_planner_grid = Arc::clone(&planner_grid);
        let worker_planner_generation = Arc::clone(&planner_generation);
        let worker_export = export_path.clone();

        let worker_handle = thread::Builder::new()
            .name("visualizer-worker".to_string())
            .spawn(move || {
                let mut state = builder;
                let mut last_cache_time = Instant::now() - Duration::from_secs(1);
                let mut last_flush_time = Instant::now() - Duration::from_secs(5);
                let mut dirty = false;

                while !worker_stop.load(Ordering::Relaxed) {
                    let mut force_flush = false;
                    match rx.recv_timeout(Duration::from_millis(100)) {
                        Ok(VizEvent::Stop) => break,
                        Ok(ev) => {
                            if state.apply(ev, &worker_has_planets) {
                                force_flush = true;
                            }
                            dirty = true;
                            while let Ok(next_ev) = rx.try_recv() {
                                match next_ev {
                                    VizEvent::Stop => {
                                        worker_stop.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                    other => {
                                        if state.apply(other, &worker_has_planets) {
                                            force_flush = true;
                                        }
                                        dirty = true;
                                    }
                                }
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }

                    let now = Instant::now();
                    let generation = worker_planner_generation.load(Ordering::Acquire);
                    if let Ok(mut snapshot) = worker_planner_grid.lock() {
                        if let Some((snapshot_generation, metadata)) = snapshot.take() {
                            if snapshot_generation == generation {
                                state.planner_grid = Some(planner_grid_json(metadata));
                            }
                            dirty = true;
                        }
                    }
                    if force_flush || (dirty && now.duration_since(last_cache_time) >= Duration::from_millis(200))
                    {
                        let updated = state.build_buffers();
                        let export_bytes = updated.html_bytes.clone();
                        {
                            let mut guard = worker_buffers.lock().unwrap();
                            *guard = updated;
                        }
                        last_cache_time = now;
                        dirty = false;

                        if let Some(ref path) = worker_export {
                            if force_flush || now.duration_since(last_flush_time) >= Duration::from_secs(2)
                            {
                                last_flush_time = now;
                                let _ = std::fs::write(path, &export_bytes);
                            }
                        }
                    }
                }

                // Final flush on shutdown
                let updated = state.build_buffers();
                if let Some(ref path) = worker_export {
                    let _ = std::fs::write(path, &updated.html_bytes);
                }
                let mut guard = worker_buffers.lock().unwrap();
                *guard = updated;
            })
            .ok();

        let (active_port, http_handle) = if live_server {
            match spawn_http_server("127.0.0.1", port, Arc::clone(&buffers), Arc::clone(&stop_flag)) {
                Some((bound_port, h)) => {
                    println!("Tactical visualizer active at http://localhost:{bound_port}/");
                    (Some(bound_port), Some(h))
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };

        Self {
            export_path,
            sender: tx,
            buffers,
            stop_flag,
            has_planets,
            planner_grid,
            planner_generation,
            worker_handle: Mutex::new(worker_handle),
            http_handle: Mutex::new(http_handle),
            active_port,
        }
    }

    pub fn get_json_state(&self) -> String {
        let guard = self.buffers.lock().unwrap();
        String::from_utf8_lossy(&guard.json_bytes).into_owned()
    }

    pub fn generate_html(&self) -> String {
        let guard = self.buffers.lock().unwrap();
        String::from_utf8_lossy(&guard.html_bytes).into_owned()
    }

    pub fn flush(&self, _force: bool) {
        let _ = self.sender.send(VizEvent::FlushNow);
        if let Some(ref path) = self.export_path {
            let bytes = self.buffers.lock().unwrap().html_bytes.clone();
            let _ = std::fs::write(path, &bytes);
        }
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        let _ = self.sender.send(VizEvent::Stop);
        if let Some(h) = self.worker_handle.lock().unwrap().take() {
            let _ = h.join();
        }
        if let Some(h) = self.http_handle.lock().unwrap().take() {
            let _ = h.join();
        }
        if let Some(ref path) = self.export_path {
            let bytes = self.buffers.lock().unwrap().html_bytes.clone();
            let _ = std::fs::write(path, &bytes);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_shot(
        &self,
        shot_index: usize,
        context: &AimContext,
        plan: &ShotPlan,
        path: &[Point],
        miss: Option<f64>,
        hit: bool,
        crashed: bool,
        correction: Option<&str>,
    ) {
        self.record_shot_with_evidence(
            shot_index,
            context,
            plan,
            path,
            miss,
            hit,
            crashed.then_some(CrashEvidence::Suspected),
            correction,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_shot_with_evidence(
        &self,
        shot_index: usize,
        context: &AimContext,
        plan: &ShotPlan,
        path: &[Point],
        miss: Option<f64>,
        hit: bool,
        crash_evidence: Option<CrashEvidence>,
        correction: Option<&str>,
    ) {
        let step = (path.len() / 60).max(1);
        let mut sampled_path: Vec<JsonValue> = path
            .iter()
            .step_by(step)
            .map(|p| JsonValue::Array(vec![JsonValue::Float(p.x), JsonValue::Float(p.y)]))
            .collect();
        if let Some(last) = path.last() {
            let last_step_same = path
                .iter()
                .step_by(step)
                .last()
                .is_some_and(|p| p.x == last.x && p.y == last.y);
            if !last_step_same {
                sampled_path.push(JsonValue::Array(vec![
                    JsonValue::Float(last.x),
                    JsonValue::Float(last.y),
                ]));
            }
        }
        let shot_obj = JsonValue::Object(vec![
            ("index".to_string(), JsonValue::Int(shot_index as i64)),
            ("speed".to_string(), JsonValue::Float(plan.speed)),
            ("angle".to_string(), JsonValue::Float(plan.angle)),
            (
                "mode".to_string(),
                JsonValue::Str(if plan.learned_field {
                    "learned-field".to_string()
                } else {
                    "exploration".to_string()
                }),
            ),
            ("origin_x".to_string(), JsonValue::Float(context.origin.x)),
            ("origin_y".to_string(), JsonValue::Float(context.origin.y)),
            ("target_x".to_string(), JsonValue::Float(plan.target.x)),
            ("target_y".to_string(), JsonValue::Float(plan.target.y)),
            ("path".to_string(), JsonValue::Array(sampled_path)),
            (
                "miss".to_string(),
                match miss {
                    Some(m) => JsonValue::Float(m),
                    None => JsonValue::Null,
                },
            ),
            ("hit".to_string(), JsonValue::Bool(hit)),
            (
                "crashed".to_string(),
                JsonValue::Bool(crash_evidence.is_some()),
            ),
            (
                "crash_evidence".to_string(),
                match crash_evidence {
                    Some(CrashEvidence::Confirmed) => JsonValue::Str("confirmed".to_string()),
                    Some(CrashEvidence::Suspected) => JsonValue::Str("suspected".to_string()),
                    None => JsonValue::Null,
                },
            ),
            (
                "correction".to_string(),
                match correction {
                    Some(c) => JsonValue::Str(c.to_string()),
                    None => JsonValue::Null,
                },
            ),
            (
                "slingshots".to_string(),
                JsonValue::Int(plan.slingshots as i64),
            ),
        ]);
        let _ = self.sender.send(VizEvent::Shot(shot_obj));
    }

    pub fn record_opponent_shot(&self, player_id: u32, speed: f64, angle: f64, path: &[Point]) {
        let step = (path.len() / 50).max(1);
        let mut sampled_path: Vec<JsonValue> = path
            .iter()
            .step_by(step)
            .map(|p| JsonValue::Array(vec![JsonValue::Float(p.x), JsonValue::Float(p.y)]))
            .collect();
        if let Some(last) = path.last() {
            let last_step_same = path
                .iter()
                .step_by(step)
                .last()
                .is_some_and(|p| p.x == last.x && p.y == last.y);
            if !last_step_same {
                sampled_path.push(JsonValue::Array(vec![
                    JsonValue::Float(last.x),
                    JsonValue::Float(last.y),
                ]));
            }
        }
        let opp_obj = JsonValue::Object(vec![
            ("player_id".to_string(), JsonValue::Int(player_id as i64)),
            ("speed".to_string(), JsonValue::Float(speed)),
            ("angle".to_string(), JsonValue::Float(angle)),
            ("path".to_string(), JsonValue::Array(sampled_path)),
        ]);
        let _ = self.sender.send(VizEvent::OppShot(opp_obj));
    }

    pub fn record_death(&self, player_id: u32, old_pos: Point, new_pos: Point) {
        let death_obj = JsonValue::Object(vec![
            ("player_id".to_string(), JsonValue::Int(player_id as i64)),
            ("old_x".to_string(), JsonValue::Float(old_pos.x)),
            ("old_y".to_string(), JsonValue::Float(old_pos.y)),
            ("new_x".to_string(), JsonValue::Float(new_pos.x)),
            ("new_y".to_string(), JsonValue::Float(new_pos.y)),
            ("timestamp".to_string(), JsonValue::Float(unix_timestamp_secs())),
        ]);
        let _ = self.sender.send(VizEvent::Death(death_obj));
    }

    pub fn update_field(&self, gravity: &mut GravityField, player_positions: &[Point]) {
        if gravity.cached_planets.is_none()
            && !gravity.paths_seen.is_multiple_of(10)
            && self.has_planets.load(Ordering::Relaxed)
        {
            return;
        }
        let regions = gravity.planet_regions(player_positions, &[]);
        let mut planet_dicts = Vec::with_capacity(regions.len());
        let mut all_contacts = Vec::new();
        for r in regions {
            let contact_tuples: Vec<JsonValue> = r
                .contacts
                .iter()
                .map(|c| {
                    let pt = JsonValue::Array(vec![JsonValue::Float(c.x), JsonValue::Float(c.y)]);
                    all_contacts.push(pt.clone());
                    pt
                })
                .collect();
            planet_dicts.push(JsonValue::Object(vec![
                ("x".to_string(), JsonValue::Float(r.x)),
                ("y".to_string(), JsonValue::Float(r.y)),
                ("mass".to_string(), JsonValue::Float(r.mass)),
                ("radius".to_string(), JsonValue::Float(r.radius)),
                ("paths".to_string(), JsonValue::Int(r.supporting_paths as i64)),
                (
                    "intersections".to_string(),
                    JsonValue::Int(r.ray_intersections as i64),
                ),
                ("hits".to_string(), JsonValue::Int(r.hits as i64)),
                ("contacts".to_string(), JsonValue::Array(contact_tuples)),
            ]));
        }
        let cells: Vec<JsonValue> = gravity
            .cells
            .values()
            .filter(|s| s.count >= 2)
            .map(|s| {
                JsonValue::Array(vec![
                    JsonValue::Float(s.center_x),
                    JsonValue::Float(s.center_y),
                    JsonValue::Float(s.mean_ax),
                    JsonValue::Float(s.mean_ay),
                    JsonValue::Float(s.cached_consistency),
                ])
            })
            .collect();
        let _ = self.sender.send(VizEvent::Field {
            cells,
            planet_dicts,
            impacts: all_contacts,
        });
    }

    pub fn publish_planner_grid(&self, gravity: &GravityField) {
        let Some(metadata) = cached_hidden_grid_metadata(gravity) else {
            return;
        };
        let generation = self.planner_generation.load(Ordering::Acquire);
        if let Ok(mut snapshot) = self.planner_grid.try_lock() {
            *snapshot = Some((generation, metadata));
        }
    }

    pub fn update_players(
        &self,
        players: &HashMap<u32, Point>,
        own_id: Option<u32>,
        player_names: Option<&HashMap<u32, String>>,
    ) {
        let mut sorted: Vec<(&u32, &Point)> = players.iter().collect();
        sorted.sort_by_key(|(pid, _)| *pid);
        let plist: Vec<JsonValue> = sorted
            .into_iter()
            .map(|(&pid, &pt)| {
                let name = player_names
                    .and_then(|m| m.get(&pid).cloned())
                    .unwrap_or_else(|| format!("P{pid}"));
                JsonValue::Object(vec![
                    ("id".to_string(), JsonValue::Int(pid as i64)),
                    ("name".to_string(), JsonValue::Str(name)),
                    ("x".to_string(), JsonValue::Float(pt.x)),
                    ("y".to_string(), JsonValue::Float(pt.y)),
                    ("is_own".to_string(), JsonValue::Bool(Some(pid) == own_id)),
                ])
            })
            .collect();
        let _ = self.sender.send(VizEvent::Players { plist, own_id });
    }

    pub fn set_truth_planets(&self, planets: &[Planet]) {
        let truth_planets = planets
            .iter()
            .map(|planet| {
                JsonValue::Object(vec![
                    ("x".to_string(), JsonValue::Float(planet.x)),
                    ("y".to_string(), JsonValue::Float(planet.y)),
                    ("radius".to_string(), JsonValue::Float(planet.radius)),
                    ("mass".to_string(), JsonValue::Float(planet.mass)),
                ])
            })
            .collect();
        let _ = self.sender.send(VizEvent::TruthPlanets(truth_planets));
    }

    pub fn update_planet_comparison(
        &self,
        report: &PlanetComparisonReport,
        inferred: &[PlanetRegion],
    ) {
        let mut comparison = report.to_json();
        if let JsonValue::Object(ref mut fields) = comparison {
            fields.push((
                "inferred".to_string(),
                JsonValue::Array(
                    inferred
                        .iter()
                        .map(|region| {
                            JsonValue::Object(vec![
                                ("x".to_string(), JsonValue::Float(region.x)),
                                ("y".to_string(), JsonValue::Float(region.y)),
                                ("radius".to_string(), JsonValue::Float(region.radius)),
                                ("mass".to_string(), JsonValue::Float(region.mass)),
                            ])
                        })
                        .collect(),
                ),
            ));
        }
        let _ = self
            .sender
            .send(VizEvent::PlanetComparison(comparison));
    }

    pub fn clear(&self) {
        self.planner_generation.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut snapshot) = self.planner_grid.try_lock() {
            *snapshot = None;
        }
        let _ = self.sender.send(VizEvent::Clear);
    }
}

fn planner_grid_json(metadata: PlannerGridMetadata) -> JsonValue {
    JsonValue::Object(vec![
        ("x".to_string(), JsonValue::Float(metadata.x)),
        ("y".to_string(), JsonValue::Float(metadata.y)),
        ("step".to_string(), JsonValue::Float(metadata.step)),
        (
            "columns".to_string(),
            JsonValue::Int(metadata.columns as i64),
        ),
        ("rows".to_string(), JsonValue::Int(metadata.rows as i64)),
        (
            "tiles".to_string(),
            JsonValue::Array(
                metadata
                    .tiles
                    .into_iter()
                    .map(|tile| {
                        JsonValue::Array(tile.into_iter().map(JsonValue::Float).collect())
                    })
                    .collect(),
            ),
        ),
    ])
}

impl Drop for BotVisualizer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{BotVisualizer, VizEvent, VizStateBuilder};
    use crate::gravity::GravityField;
    use crate::json::JsonValue;
    use crate::protocol::Planet;
    use crate::strategy::sync_hidden_grid;
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    #[test]
    fn planner_grid_is_optional_and_round_clear_removes_it() {
        let has_planets = AtomicBool::new(false);
        let mut state = VizStateBuilder::new();
        assert!(state
            .build_buffers()
            .json_bytes
            .windows(19)
            .any(|bytes| bytes == b"\"planner_grid\":null"));

        state.planner_grid = Some(crate::json::JsonValue::Object(vec![(
            "columns".to_string(),
            crate::json::JsonValue::Int(145),
        )]));
        assert!(state
            .build_buffers()
            .json_bytes
            .windows(13)
            .any(|bytes| bytes == b"\"columns\":145"));
        assert!(!state.apply(VizEvent::Clear, &has_planets));
        assert!(state.planner_grid.is_none());
        assert!(state
            .build_buffers()
            .json_bytes
            .windows(19)
            .any(|bytes| bytes == b"\"planner_grid\":null"));
    }

    #[test]
    fn truth_planets_and_comparison_serialize_and_clear_with_the_round() {
        let has_planets = AtomicBool::new(false);
        let mut state = VizStateBuilder::new();
        let truth = vec![JsonValue::Object(vec![
            ("x".to_string(), JsonValue::Float(500.0)),
            ("y".to_string(), JsonValue::Float(400.0)),
            ("radius".to_string(), JsonValue::Float(28.0)),
            ("mass".to_string(), JsonValue::Float(2195.2)),
        ])];
        let report = crate::planet_eval::compare_planet_tuples(
            &[(500.0, 400.0, 28.0, 2195.2)],
            &[Planet::new(500.0, 400.0, 28.0, 2195.2)],
            35.0,
        );
        state.apply(VizEvent::TruthPlanets(truth), &has_planets);
        state.apply(
            VizEvent::PlanetComparison(report.to_json()),
            &has_planets,
        );
        let serialized = String::from_utf8(state.build_buffers().json_bytes).unwrap();
        assert!(serialized.contains("\"truth_planets\":[{\"x\":500.0"));
        assert!(serialized.contains("\"planet_comparison\":{\"true_count\":1"));

        state.apply(VizEvent::Clear, &has_planets);
        let serialized = String::from_utf8(state.build_buffers().json_bytes).unwrap();
        assert!(serialized.contains("\"truth_planets\":[]"));
        assert!(serialized.contains("\"planet_comparison\":null"));
    }

    #[test]
    fn planner_publication_uses_grid_built_after_learning_invalidation() {
        let mut gravity = GravityField::new();
        gravity.observe_path(
            &[
                crate::protocol::Point::new(200.0, 400.0),
                crate::protocol::Point::new(220.0, 400.0),
                crate::protocol::Point::new(240.0, 400.0),
            ],
            &[],
            Some(0.0),
            Some(20.0),
            false,
        );
        let visualizer = BotVisualizer::new(None, true, 0);
        visualizer.publish_planner_grid(&gravity);
        assert!(visualizer.planner_grid.lock().unwrap().is_none());

        let _ = sync_hidden_grid(&mut gravity);
        let held = visualizer.planner_grid.lock().unwrap();
        visualizer.publish_planner_grid(&gravity);
        drop(held);
        visualizer.publish_planner_grid(&gravity);

        let port = visualizer.active_port.expect("disposable visualizer server");
        visualizer.flush(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        let response = loop {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .write_all(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            if response.contains("\"planner_grid\":{\"x\":-490") {
                break response;
            }
            assert!(Instant::now() < deadline, "planner grid JSON was not published");
            std::thread::yield_now();
        };
        assert!(response.contains("\"step\":20"));
        assert!(response.contains("\"columns\":145"));
        assert!(response.contains("\"rows\":104"));

        let samples_before_learning = gravity.samples;
        gravity.observe_path(
            &[
                crate::protocol::Point::new(300.0, 400.0),
                crate::protocol::Point::new(320.0, 400.0),
                crate::protocol::Point::new(340.0, 400.0),
            ],
            &[],
            Some(0.0),
            Some(20.0),
            false,
        );
        assert_ne!(gravity.samples, samples_before_learning);
        visualizer.publish_planner_grid(&gravity);
        visualizer.update_field(&mut gravity, &[]);
        visualizer.flush(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .write_all(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            if response.contains("\"planner_grid\":{\"x\":-490") {
                break;
            }
            assert!(Instant::now() < deadline, "learning invalidation hid last-used planner grid");
            std::thread::yield_now();
        }
        visualizer.clear();
        visualizer.flush(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        let response = loop {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .write_all(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\n\r\n")
                .unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            if response.contains("\"planner_grid\":null") {
                break response;
            }
            assert!(Instant::now() < deadline, "round clear left planner grid JSON visible");
            std::thread::yield_now();
        };
        assert!(response.contains("\"round_id\":2"));
        visualizer.stop();
    }
}
