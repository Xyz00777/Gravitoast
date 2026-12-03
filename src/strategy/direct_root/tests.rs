use super::{
    avoids_crashed_angle, early_enabled, enabled, midgame_enabled, signed_miss_root,
    MIDGAME_MIN_CONFIDENCE, MIDGAME_SPEED_LIMIT, MIDGAME_TARGET_LIMIT,
};

#[test]
fn signed_miss_root_finds_bracketed_same_target_route() {
    // Given finite, monotone samples bracketing the target's signed miss
    let samples = [(-2.0, -4.0, 3), (0.0, 0.0, 3), (2.0, 4.0, 3)];

    // When the continuation solver refines the bracket
    let root = signed_miss_root(&samples, 3, |angle| Some((angle * 2.0, 3)));

    // Then it returns an angle on the target's zero-miss crossing
    assert!(root.is_some_and(|angle| angle.abs() < 0.01));
}

#[test]
fn direct_root_toggle_requires_exact_opt_in_value() {
    // Given absent or alternate toggle values
    let values = [None, Some("0"), Some("true"), Some("")];

    // When each value is checked
    let results = values.map(enabled);

    // Then none enables the experimental solver
    assert_eq!(results, [false; 4]);
    assert!(enabled(Some("1")));
}

#[test]
fn early_direct_root_requires_opt_in_and_immature_unconstrained_hidden_state() {
    // Given early and mature learning states
    let states = [
        (0, 0, true),
        (1, 0, true),
        (3, 0, true),
        (4, 0, true),
        (2, 1, true),
    ];

    // When early direct-root eligibility is evaluated
    let eligible = states.map(|(paths_seen, min_slingshots, enabled)| {
        early_enabled(enabled, paths_seen, min_slingshots)
    });

    // Then only learned, unconstrained, pre-maturity states are eligible
    assert_eq!(eligible, [false, true, true, false, false]);
    assert!(!early_enabled(false, 2, 0));
}

#[test]
fn midgame_direct_root_requires_partial_learning_and_hidden_unconstrained_mode() {
    // Given immature, mature, and constrained strategy states
    let states = [
        (false, 3, 0, false),
        (false, 4, 0, false),
        (true, 4, 0, false),
        (false, 4, 1, false),
        (false, 8, 0, true),
    ];

    // When mid-game opt-in eligibility is checked
    let eligible = states.map(|(enabled, paths_seen, min_slingshots, mature)| {
        midgame_enabled(enabled, paths_seen, min_slingshots, mature)
    });

    // Then only opted-in partial-field hidden states qualify
    assert_eq!(eligible, [false, false, true, false, false]);
}

#[test]
fn midgame_search_has_fixed_candidate_and_confidence_caps() {
    // Given the bounded mid-game solver settings
    let limits = (
        MIDGAME_SPEED_LIMIT,
        MIDGAME_TARGET_LIMIT,
        MIDGAME_MIN_CONFIDENCE,
    );

    // When the solver budget is inspected
    let within_budget = limits.0 <= 3 && limits.1 <= 4 && limits.2 >= 0.45;

    // Then work remains bounded and low-confidence shots are excluded
    assert!(within_budget);
}

#[test]
fn early_candidate_is_rejected_when_its_speed_angle_crashed() {
    // Given a candidate matching a previously crashed speed and angle
    let crashes = [(20.0, 12.0), (15.0, 90.0)];

    // When the candidate is checked against crash feedback
    let accepted = avoids_crashed_angle(20.0, 12.8, &crashes);

    // Then it is rejected within the established 1.4 degree exclusion radius
    assert!(!accepted);
    assert!(avoids_crashed_angle(20.0, 14.0, &crashes));
    assert!(avoids_crashed_angle(19.0, 12.8, &crashes));
}

#[test]
fn signed_miss_root_falls_back_for_invalid_target_and_nonmonotone_branch() {
    // Given samples from a nonmonotone or mismatched route
    let nonmonotone = [(-2.0, -1.0, 3), (0.0, 2.0, 3), (2.0, -1.0, 3)];
    let wrong_target = [(-2.0, -1.0, 3), (2.0, 1.0, 4)];

    // When the continuation solver attempts to refine either branch
    let nonmonotone_root = signed_miss_root(&nonmonotone, 3, |angle| Some((angle, 3)));
    let wrong_target_root = signed_miss_root(&wrong_target, 3, |angle| Some((angle, 3)));
    let invalid_result = signed_miss_root(&[(-2.0, -1.0, 3), (2.0, 1.0, 3)], 3, |_| {
        Some((f64::NAN, 3))
    });

    // Then neither branch is eligible for the fast path
    assert!(nonmonotone_root.is_none());
    assert!(wrong_target_root.is_none());
    assert!(invalid_result.is_none());
}
