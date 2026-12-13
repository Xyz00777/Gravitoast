use std::env;

/// Handout aiming policy resolved once at bot startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupHandoutMode {
    Off,
    Handout,
    Combined,
}

impl StartupHandoutMode {
    pub fn parse(value: Option<&str>) -> Self {
        match value {
            Some("handout") => Self::Handout,
            Some("combined") => Self::Combined,
            _ => Self::Off,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Handout => "handout",
            Self::Combined => "combined",
        }
    }
}

/// Verbosity level resolved from startup CLI flags and environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StartupDebugLevel {
    Off = 0,
    Info = 1,
    Debug = 2,
    Trace = 3,
}

impl StartupDebugLevel {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "off" => Some(Self::Off),
            "info" => Some(Self::Info),
            "debug" => Some(Self::Debug),
            "trace" => Some(Self::Trace),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }
}

/// Immutable runtime configuration resolved once at startup instead of repeated `env::var` lookups.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfig {
    pub replay_capture: bool,
    pub hidden_pipeline: bool,
    pub hidden_accuracy: bool,
    pub hidden_adaptive_grid: bool,
    pub hidden_clearance_rank: bool,
    pub experiment_direct_root: bool,
    pub hidden_hit_robust: bool,
    pub hidden_mass_robust: bool,
    pub experiment_early_direct_root: bool,
    pub hidden_clearance: Option<f64>,
    pub handout_mode: StartupHandoutMode,
    pub handout_spawn: bool,
    pub gravity_subcell_discovery: bool,
    pub experiment_coupled_fit: bool,
    pub hidden_route_retry: bool,
    pub debug_level: StartupDebugLevel,
    pub threads: Option<usize>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self::from_lookup(|_| None)
    }
}

impl RuntimeConfig {
    /// Resolve all runtime flags once from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| env::var(key).ok())
    }

    /// Resolve all runtime flags using a deterministic lookup callback (1 query per key).
    pub fn from_lookup<F>(mut lookup: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut get = |key: &str| lookup(key);
        let debug_from_level = get("NW_DEBUG_LEVEL")
            .as_deref()
            .and_then(StartupDebugLevel::parse)
            .unwrap_or(StartupDebugLevel::Off);
        let debug_legacy_fire = if get("NW_DEBUG_FIRE").as_deref() == Some("1") {
            StartupDebugLevel::Info
        } else {
            StartupDebugLevel::Off
        };
        let debug_legacy = if get("NW_DEBUG").as_deref() == Some("1") {
            StartupDebugLevel::Debug
        } else {
            StartupDebugLevel::Off
        };
        let debug_level = debug_from_level.max(debug_legacy_fire).max(debug_legacy);

        let threads = get("NW_THREADS")
            .as_deref()
            .and_then(|val| val.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1);

        Self {
            replay_capture: get("NW_REPLAY_CAPTURE").as_deref() == Some("1"),
            hidden_pipeline: get("NW_HIDDEN_PIPELINE").as_deref() != Some("0"),
            hidden_accuracy: get("NW_HIDDEN_ACCURACY").as_deref() != Some("0"),
            hidden_adaptive_grid: get("NW_HIDDEN_ADAPTIVE_GRID").as_deref() == Some("1"),
            hidden_clearance_rank: get("NW_HIDDEN_CLEARANCE_RANK").as_deref() != Some("0"),
            experiment_direct_root: get("NW_EXPERIMENT_DIRECT_ROOT").as_deref() != Some("0"),
            hidden_hit_robust: get("NW_HIDDEN_HIT_ROBUST").as_deref() != Some("0"),
            hidden_mass_robust: get("NW_HIDDEN_MASS_ROBUST").as_deref() == Some("1"),
            experiment_early_direct_root: get("NW_EXPERIMENT_EARLY_DIRECT_ROOT").as_deref()
                == Some("1"),
            hidden_clearance: get("NW_HIDDEN_CLEARANCE")
                .as_deref()
                .and_then(|v| v.parse::<f64>().ok()),
            handout_mode: StartupHandoutMode::parse(get("NW_HANDOUT_MODE").as_deref()),
            handout_spawn: get("NW_HANDOUT_SPAWN").as_deref() == Some("1"),
            gravity_subcell_discovery: get("NW_GRAVITY_SUBCELL_DISCOVERY").as_deref() != Some("0"),
            experiment_coupled_fit: get("NW_EXPERIMENT_COUPLED_FIT").as_deref() != Some("0"),
            hidden_route_retry: get("NW_HIDDEN_ROUTE_RETRY").as_deref() == Some("1"),
            debug_level,
            threads,
        }
    }

    pub const fn handout_spawn_filter_enabled(self) -> bool {
        matches!(
            self.handout_mode,
            StartupHandoutMode::Handout | StartupHandoutMode::Combined
        ) && self.handout_spawn
    }

    pub fn with_cli_overrides(
        mut self,
        cli_debug_level: StartupDebugLevel,
        cli_threads: Option<usize>,
    ) -> Self {
        self.debug_level = self.debug_level.max(cli_debug_level);
        if cli_threads.is_some() {
            self.threads = cli_threads;
        }
        self
    }

    /// Deterministic FNV-1a 64-bit digest of all resolved effective configuration fields.
    pub fn digest(self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&[
            u8::from(self.replay_capture),
            u8::from(self.hidden_pipeline),
            u8::from(self.hidden_accuracy),
            u8::from(self.hidden_adaptive_grid),
            u8::from(self.hidden_clearance_rank),
            u8::from(self.experiment_direct_root),
            u8::from(self.hidden_hit_robust),
            u8::from(self.hidden_mass_robust),
            u8::from(self.experiment_early_direct_root),
            u8::from(self.handout_spawn),
            u8::from(self.gravity_subcell_discovery),
            u8::from(self.experiment_coupled_fit),
            u8::from(self.hidden_route_retry),
            match self.handout_mode {
                StartupHandoutMode::Off => 0,
                StartupHandoutMode::Handout => 1,
                StartupHandoutMode::Combined => 2,
            },
            self.debug_level as u8,
        ]);
        match self.hidden_clearance {
            Some(v) => {
                mix(&[1]);
                mix(&v.to_bits().to_le_bytes());
            }
            None => mix(&[0]),
        }
        match self.threads {
            Some(t) => {
                mix(&[1]);
                mix(&(t as u64).to_le_bytes());
            }
            None => mix(&[0]),
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::{RuntimeConfig, StartupDebugLevel, StartupHandoutMode};
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, HashSet};

    #[test]
    fn from_lookup_queries_each_env_key_once_and_matches_defaults() {
        let lookups = Cell::new(0usize);
        let seen = RefCell::new(HashSet::new());
        let cfg = RuntimeConfig::from_lookup(|key| {
            lookups.set(lookups.get() + 1);
            seen.borrow_mut().insert(key.to_string());
            None
        });
        assert_eq!(lookups.get(), 19);
        assert_eq!(seen.borrow().len(), 19);
        assert!(!cfg.replay_capture);
        assert!(cfg.hidden_pipeline);
        assert!(cfg.hidden_accuracy);
        assert!(!cfg.hidden_adaptive_grid);
        assert!(cfg.hidden_clearance_rank);
        assert!(cfg.experiment_direct_root);
        assert!(cfg.hidden_hit_robust);
        assert!(!cfg.hidden_mass_robust);
        assert!(!cfg.experiment_early_direct_root);
        assert_eq!(cfg.hidden_clearance, None);
        assert_eq!(cfg.handout_mode, StartupHandoutMode::Off);
        assert!(!cfg.handout_spawn);
        assert!(cfg.gravity_subcell_discovery);
        assert!(cfg.experiment_coupled_fit);
        assert!(!cfg.hidden_route_retry);
        assert_eq!(cfg.debug_level, StartupDebugLevel::Off);
        assert_eq!(cfg.threads, None);
    }

    #[test]
    fn cli_overrides_and_malformed_values_preserve_existing_contract() {
        let env_map = HashMap::from([
            ("NW_HIDDEN_CLEARANCE", "not-a-number"),
            ("NW_DEBUG_LEVEL", "invalid-level"),
            ("NW_DEBUG_FIRE", "1"),
            ("NW_THREADS", "0"),
            ("NW_HANDOUT_MODE", "combined"),
            ("NW_HANDOUT_SPAWN", "1"),
            ("NW_HIDDEN_ADAPTIVE_GRID", "1"),
            ("NW_EXPERIMENT_COUPLED_FIT", "0"),
        ]);
        let cfg = RuntimeConfig::from_lookup(|k| env_map.get(k).map(|v| (*v).to_string()));
        assert_eq!(cfg.hidden_clearance, None);
        assert_eq!(cfg.debug_level, StartupDebugLevel::Info);
        assert_eq!(cfg.threads, None);
        assert_eq!(cfg.handout_mode, StartupHandoutMode::Combined);
        assert!(cfg.handout_spawn_filter_enabled());
        assert!(cfg.hidden_adaptive_grid);
        assert!(!cfg.experiment_coupled_fit);

        let merged = cfg.with_cli_overrides(StartupDebugLevel::Debug, Some(4));
        assert_eq!(merged.debug_level, StartupDebugLevel::Debug);
        assert_eq!(merged.threads, Some(4));

        // Parity check: explicit equivalent env produces identical digest.
        let env_explicit = HashMap::from([
            ("NW_DEBUG", "1"),
            ("NW_THREADS", "4"),
            ("NW_HANDOUT_MODE", "combined"),
            ("NW_HANDOUT_SPAWN", "1"),
            ("NW_HIDDEN_ADAPTIVE_GRID", "1"),
            ("NW_EXPERIMENT_COUPLED_FIT", "0"),
        ]);
        let cfg_explicit =
            RuntimeConfig::from_lookup(|k| env_explicit.get(k).map(|v| (*v).to_string()));
        assert_eq!(merged.digest(), cfg_explicit.digest());
    }
}
