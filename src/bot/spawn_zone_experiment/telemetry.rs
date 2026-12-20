use std::io::{self, Write};

use super::SpawnZoneExperiment;
use crate::json::JsonValue;

impl SpawnZoneExperiment {
    pub(super) fn classify_active_life(&mut self, now: f64) {
        let Some(map) = self.map.as_ref() else {
            return;
        };
        let Some(life) = self.life.as_mut() else {
            return;
        };
        if life.classified || life.round_epoch != self.map_round_epoch {
            return;
        }
        let Some(hit) = map.classify_point(life.origin) else {
            return;
        };
        life.classified = true;
        life.zone = Some(hit.zone);
        life.hit = Some(hit);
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
            (
                "zone".to_string(),
                JsonValue::Str(hit.zone.as_str().to_string()),
            ),
            ("score".to_string(), JsonValue::Float(hit.score)),
            (
                "mean_distance".to_string(),
                JsonValue::Float(hit.mean_distance),
            ),
            ("visibility".to_string(), JsonValue::Float(hit.visibility)),
            ("potential".to_string(), JsonValue::Float(hit.potential)),
            (
                "cell_center".to_string(),
                JsonValue::Array(vec![
                    JsonValue::Float(hit.cell_center.x),
                    JsonValue::Float(hit.cell_center.y),
                ]),
            ),
            (
                "cell_distance".to_string(),
                JsonValue::Float(hit.distance_to_cell_center),
            ),
        ];
        print_event("NW_SPAWN_ZONE", &fields);
    }

    pub(super) fn finish_life(&mut self, now: f64, reason: &str) {
        let Some(life) = self.life.take() else {
            return;
        };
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
            (
                "duration".to_string(),
                JsonValue::Float((now - life.started_at).max(0.0)),
            ),
            (
                "shots_fired".to_string(),
                JsonValue::Int(life.shots_fired as i64),
            ),
            (
                "self_kill_tried".to_string(),
                JsonValue::Bool(life.self_kill_tried),
            ),
            (
                "self_kill_launched".to_string(),
                JsonValue::Bool(life.self_kill_launched),
            ),
            (
                "zone".to_string(),
                life.zone.map_or(JsonValue::Null, |zone| {
                    JsonValue::Str(zone.as_str().to_string())
                }),
            ),
            ("end_reason".to_string(), JsonValue::Str(reason.to_string())),
        ];
        print_event("NW_SPAWN_ZONE_LIFE", &fields);
    }
}

pub(super) fn print_event(prefix: &str, fields: &[(String, JsonValue)]) {
    println!(
        "{prefix} {}",
        JsonValue::Object(fields.to_vec()).to_compact_string()
    );
    let _ = io::stdout().flush();
}
