//! Central parser for boolean `TENSORHIVE_*` environment switches.
//!
//! Presence alone means nothing: `TENSORHIVE_X=0` must turn a feature OFF,
//! and historically several flags (`TENSORHIVE_Q4_DEVRES`, `TENSORHIVE_MOE_ZC`,
//! `TENSORHIVE_M5_DEVFULL`) checked `var_os().is_some()`, so setting them to
//! `0` enabled the very thing the user tried to disable. All boolean reads
//! in the engine go through this one function.

/// Parse a boolean environment variable.
///
/// true:  `1`, `true`, `on`, `yes` (case-insensitive)
/// false: `0`, `false`, `off`, `no`
/// unset: `default`
/// anything else: one stderr warning per process per variable, then `default`.
pub fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name) {
        Err(_) => default,
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => {
                warn_once(
                    name,
                    format_args!("unparseable boolean value {v:?}; using default {default}"),
                );
                default
            }
        },
    }
}

/// Non-boolean string value of a switch, when set and non-empty.
pub fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn warn_once(name: &str, args: std::fmt::Arguments) {
    use std::sync::Mutex;
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    if let Ok(mut guard) = SEEN.lock() {
        let set = guard.get_or_insert_with(std::collections::HashSet::new);
        if set.insert(name.to_string()) {
            eprintln!("[env] {name}: {args}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boolean_matrix() {
        // serial env mutation: tests run in one process, so use unique names
        for (i, (val, expect)) in [
            ("1", true),
            ("true", true),
            ("ON", true),
            ("yes", true),
            ("0", false),
            ("false", false),
            ("Off", false),
            ("no", false),
        ]
        .iter()
        .enumerate()
        {
            let name = format!("TENSORHIVE_TEST_ENVBOOL_{i}");
            std::env::set_var(&name, val);
            assert_eq!(env_bool(&name, !expect), *expect, "value {val:?}");
        }
        // unset falls to default both ways
        assert!(env_bool("TENSORHIVE_TEST_ENVBOOL_UNSET", true));
        assert!(!env_bool("TENSORHIVE_TEST_ENVBOOL_UNSET", false));
        // garbage falls to default too
        std::env::set_var("TENSORHIVE_TEST_ENVBOOL_GARBAGE", "perhaps");
        assert!(env_bool("TENSORHIVE_TEST_ENVBOOL_GARBAGE", true));
        assert!(!env_bool("TENSORHIVE_TEST_ENVBOOL_GARBAGE", false));
    }
}
