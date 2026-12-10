use crate::flight_tracking::ShotSignal;
use crate::gravity::GravityField;
use crate::protocol::{Point, PLAYER_RADIUS};
use crate::strategy::{eval_hidden_single, sync_hidden_grid};

pub fn incoming_race_penalty(race_hint: Option<(f64, f64)>, own_flight_frames: f64) -> f64 {
    crate::strategy::incoming_race_penalty(race_hint, own_flight_frames)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiddenIncomingThreat {
    pub signal: ShotSignal,
    pub target_pid: u32,
    pub started_s: f64,
    pub hit_frames: f64,
    pub miss: f64,
    pub confidence: f64,
}

pub fn predict_hidden_incoming_threat(
    origin: Point,
    signal: ShotSignal,
    started_s: f64,
    gravity: &mut GravityField,
    obstacles: &[(f64, f64, f64)],
    candidates: &[(u32, Point)],
) -> Option<HiddenIncomingThreat> {
    if candidates.is_empty() || !signal.angle.is_finite() || !signal.speed.is_finite() {
        return None;
    }

    let planets = gravity.planet_tuple();
    let (_, grid) = sync_hidden_grid(gravity);
    let obstacle_data: Vec<(f64, f64, f64, f64)> = obstacles
        .iter()
        .map(|&(x, y, radius)| (x, y, radius, radius * radius))
        .collect();
    let enemy_points: Vec<(f64, f64)> = candidates.iter().map(|(_, pt)| (pt.x, pt.y)).collect();
    let max_enemy_frames = vec![150.0; enemy_points.len()];
    let result = eval_hidden_single(
        origin.x,
        origin.y,
        &planets,
        &grid,
        &obstacle_data,
        &enemy_points,
        &max_enemy_frames,
        signal.angle,
        signal.speed,
        0.25,
        600,
        0,
        true,
    );
    let target_index = usize::try_from(result.target_index).ok()?;
    let (target_pid, _) = *candidates.get(target_index)?;
    if result.miss.is_finite()
        && result.miss <= PLAYER_RADIUS + 2.5
        && result.flight_frames.is_finite()
        && result.flight_frames <= 150.0
        && result.confidence >= 0.25
    {
        Some(HiddenIncomingThreat {
            signal,
            target_pid,
            started_s,
            hit_frames: result.flight_frames,
            miss: result.miss,
            confidence: result.confidence,
        })
    } else {
        None
    }
}

pub fn best_target_race_hint(
    threats: &[HiddenIncomingThreat],
    target_pid: u32,
    now_s: f64,
    sim_hz: f64,
    high_support_planets: usize,
) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64, f64)> = None;
    for threat in threats
        .iter()
        .filter(|threat| threat.target_pid == target_pid)
    {
        let elapsed = ((now_s - threat.started_s) * sim_hz).max(0.0);
        let remaining = threat.hit_frames - elapsed;
        if !remaining.is_finite() || remaining < -12.0 {
            continue;
        }
        let eta_frames = remaining.max(0.0);
        let miss_factor =
            ((PLAYER_RADIUS + 2.5 - threat.miss) / (PLAYER_RADIUS + 2.5)).clamp(0.0, 1.0);
        let flight_factor = (1.0 - threat.hit_frames / 165.0).clamp(0.2, 1.0);
        let field_factor = 0.35 + 0.65 * (high_support_planets as f64 / 18.0).min(1.0);
        let certainty =
            (threat.confidence.clamp(0.0, 1.0) * miss_factor * flight_factor * field_factor)
                .clamp(0.0, 1.0);
        if certainty < 0.15 {
            continue;
        }
        let urgency = certainty / (eta_frames + 10.0);
        if best.is_none_or(|(_, _, best_urgency)| urgency > best_urgency) {
            best = Some((eta_frames, certainty, urgency));
        }
    }
    best.map(|(eta_frames, certainty, _)| (eta_frames, certainty))
}

pub fn prune_hidden_threats(threats: &mut Vec<HiddenIncomingThreat>, now_s: f64, sim_hz: f64) {
    threats.retain(|threat| {
        let elapsed_s = now_s - threat.started_s;
        elapsed_s <= 12.0 && threat.hit_frames - elapsed_s * sim_hz >= -12.0
    });
}

#[cfg(test)]
mod tests {
    use super::{
        best_target_race_hint, incoming_race_penalty, predict_hidden_incoming_threat,
        prune_hidden_threats, HiddenIncomingThreat,
    };
    use crate::flight_tracking::ShotSignal;
    use crate::gravity::GravityField;
    use crate::protocol::{Planet, Point};

    fn threat(
        target_pid: u32,
        started_s: f64,
        hit_frames: f64,
        miss: f64,
        confidence: f64,
    ) -> HiddenIncomingThreat {
        HiddenIncomingThreat {
            signal: ShotSignal {
                shooter: 7,
                angle: 0.0,
                speed: 10.0,
                shot_id: Some(1),
                round_id: Some(1),
            },
            target_pid,
            started_s,
            hit_frames,
            miss,
            confidence,
        }
    }

    #[test]
    fn incoming_race_penalty_rewards_winning_and_softly_ranks_uncertain_losses() {
        assert_eq!(incoming_race_penalty(Some((40.0, 0.9)), 33.9), 0.0);

        let low_certainty = incoming_race_penalty(Some((10.0, 0.25)), 100.0);
        let medium_certainty = incoming_race_penalty(Some((10.0, 0.5)), 100.0);
        let high_certainty = incoming_race_penalty(Some((10.0, 0.9)), 100.0);
        assert!(low_certainty > 0.0 && low_certainty < 10.0);
        assert!(medium_certainty > low_certainty);
        assert!(high_certainty > medium_certainty);
        assert!(high_certainty >= 20.0);
        assert_eq!(incoming_race_penalty(None, 100.0), 0.0);
    }

    #[test]
    fn race_hint_uses_blind_prediction_quality_and_prunes_stale_threats() {
        let mut threats = vec![
            threat(9, 1.0, 80.0, 0.0, 0.9),
            threat(9, 1.0, 120.0, 7.0, 1.0),
        ];
        let hint = best_target_race_hint(&threats, 9, 2.0, 20.0, 18).expect("active threat");
        assert_eq!(hint.0, 60.0);
        assert!(hint.1 > 0.4);
        prune_hidden_threats(&mut threats, 14.0, 20.0);
        assert!(threats.is_empty());
    }

    #[test]
    fn predictor_simulates_only_the_supplied_blind_gravity_field() {
        let mut gravity = GravityField::new();
        let blind_planets: Vec<Planet> = (0..20)
            .map(|index| Planet::new(-300.0 + f64::from(index) * 30.0, 700.0, 5.0, 0.0))
            .collect();
        gravity.seed_known_planets(&blind_planets);
        let signal = ShotSignal {
            shooter: 3,
            angle: 0.0,
            speed: 10.0,
            shot_id: Some(4),
            round_id: Some(1),
        };
        let predicted = predict_hidden_incoming_threat(
            Point::new(100.0, 100.0),
            signal,
            12.0,
            &mut gravity,
            &[],
            &[(8, Point::new(200.0, 100.0))],
        )
        .expect("the supplied blind gravity predicts the direct hit");

        assert_eq!(predicted.target_pid, 8);
        assert_eq!(predicted.signal, signal);
        assert!(predicted.hit_frames.is_finite() && predicted.hit_frames <= 150.0);
    }
}
