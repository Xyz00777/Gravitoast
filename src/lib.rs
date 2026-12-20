//! Pure-Rust multithreaded NewtonWars bot and trial/evaluation suite.

pub mod adaptive_gravity;
pub mod aim_feedback;
pub mod bot;
pub mod flight_tracking;
pub mod gravity;
pub mod handout;
pub mod hidden_wire;
pub mod json;
pub mod planet_eval;
pub mod protocol;
pub mod runtime_config;
pub mod self_kill;
pub mod simd_gravity;
pub mod spawn_zones;
pub mod strategy;
pub mod thread_pool;
pub mod trajectory_fit;
#[cfg(feature = "trials")]
pub mod trials;
pub mod visible_refinement;
pub mod visualizer;
