//! Central parser and compatibility resolver for branded environment switches.
//!
//! Naming contract (T7-09): the canonical prefix is `ONYXINE_`; the legacy
//! `TENSORHIVE_` prefix keeps working as a fallback so existing user scripts,
//! parent processes and documentation do not break at the cutover. Resolution
//! rules for a canonical suffix `FOO`:
//!   1. `ONYXINE_FOO` set      -> wins (even if the legacy name is also set;
//!      a single stderr warning per process reports the conflict when the
//!      values differ);
//!   2. only `TENSORHIVE_FOO`  -> honored, with a single deprecation warning
//!      per key per process;
//!   3. neither set            -> the caller's default.
//!
//! Presence alone means nothing: `X=0` must turn a feature OFF, and
//! historically several flags (`Q4_DEVRES`, `MOE_ZC`, `M5_DEVFULL`) checked
//! `var_os().is_some()`, so setting them to `0` enabled the very thing the
//! user tried to disable. All boolean reads in the engine go through
//! `env_bool`; all string reads through `var`/`var_os`/`env_str` here.
//!
//! HOT PATHS: `std::env::var_os` takes the process-wide environment lock on
//! Windows (measured 12-470x slowdown in hot loops). Callers in hot paths
//! must keep the existing `OnceLock` caching pattern — resolve through this
//! module ONCE and cache the result; never call it per token/layer.

use std::ffi::{OsStr, OsString};

pub const NEW_PREFIX: &str = "ONYXINE_";
pub const LEGACY_PREFIX: &str = "TENSORHIVE_";

/// Error mirror of `std::env::VarError` so call sites written against
/// `std::env::var` (`match`, `.ok()`, `.unwrap_or(..)`, `?` never constructed
/// by callers) keep compiling unchanged after the mechanical rewrite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VarError {
    NotPresent,
    NotUnicode,
}

impl std::fmt::Display for VarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VarError::NotPresent => write!(f, "environment variable not present"),
            VarError::NotUnicode => write!(f, "environment variable value is not valid unicode"),
        }
    }
}

impl std::error::Error for VarError {}

/// Normalize a caller-supplied name to the canonical suffix: accepts the bare
/// suffix (`Q4_DEVRES`), the legacy full name (`TENSORHIVE_Q4_DEVRES`) or the
/// new full name (`ONYXINE_Q4_DEVRES`). Non-branded names pass through
/// unchanged (they resolve without any compat fallback).
pub fn suffix_of(name: &str) -> &str {
    if let Some(s) = name.strip_prefix(LEGACY_PREFIX) {
        s
    } else if let Some(s) = name.strip_prefix(NEW_PREFIX) {
        s
    } else {
        name
    }
}

/// What the resolution decided — exposed for the pure-logic tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    Unset,
    New,
    Legacy,
    /// Both set with differing values — the new one wins.
    ConflictWinsNew,
    /// Both set with the SAME value — no ambiguity, no warning needed.
    BothSame,
}

/// Pure resolution core: given the already-fetched values of the new and
/// legacy names, decide the outcome. Tested without any env mutation.
pub fn resolve_pair(
    new: Option<&OsStr>,
    legacy: Option<&OsStr>,
) -> (Resolution, Option<OsString>) {
    match (new, legacy) {
        (Some(n), Some(l)) => {
            if n == l {
                (Resolution::BothSame, Some(n.to_os_string()))
            } else {
                (Resolution::ConflictWinsNew, Some(n.to_os_string()))
            }
        }
        (Some(n), None) => (Resolution::New, Some(n.to_os_string())),
        (None, Some(l)) => (Resolution::Legacy, Some(l.to_os_string())),
        (None, None) => (Resolution::Unset, None),
    }
}

/// Compat-aware read mirroring `std::env::var_os`. `name` may be the bare
/// suffix or either full branded form. Everything passed here is a branded
/// switch participant — non-branded variables (`CUDA_HOME`, `NVCC`, ...) are
/// read through `std::env` directly and never come through this module.
pub fn var_os(name: &str) -> Option<OsString> {
    let suffix = suffix_of(name);
    let new_name = format!("{NEW_PREFIX}{suffix}");
    let legacy_name = format!("{LEGACY_PREFIX}{suffix}");
    let new_val = std::env::var_os(&new_name);
    let leg_val = std::env::var_os(&legacy_name);
    let (resolution, value) = resolve_pair(new_val.as_deref(), leg_val.as_deref());
    match resolution {
        Resolution::Legacy => warn_once(
            &legacy_name,
            format_args!("legacy name is deprecated; set {new_name} instead"),
        ),
        Resolution::ConflictWinsNew => warn_once(
            &new_name,
            format_args!("both {new_name} and {legacy_name} set with different values; {new_name} wins, legacy ignored"),
        ),
        _ => {}
    }
    value
}

/// Compat-aware read mirroring `std::env::var`. Drop-in for the mechanical
/// rewrite: the `Result` combinators used at call sites (`.ok()`, `match`,
/// `.unwrap_or(..)`, `.map(..)`) are insensitive to the error type.
pub fn var(name: &str) -> Result<String, VarError> {
    match var_os(name) {
        Some(os) => os.into_string().map_err(|_| VarError::NotUnicode),
        None => Err(VarError::NotPresent),
    }
}

/// Parse a boolean value already resolved from the environment.
///
/// true:  `1`, `true`, `on`, `yes` (case-insensitive)
/// false: `0`, `false`, `off`, `no`
/// anything else: `None` (caller applies default + warning).
pub fn parse_env_bool(v: &OsStr) -> Option<bool> {
    match v.to_str()?.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

/// Parse a boolean branded switch. Accepts the bare suffix or either full
/// branded name — all historical call sites keep working and gain the
/// ONYXINE-first resolution transparently.
///
/// unset: `default`; unparseable: one stderr warning per process, then `default`.
pub fn env_bool(name: &str, default: bool) -> bool {
    match var_os(name) {
        None => default,
        Some(v) => match parse_env_bool(&v) {
            Some(b) => b,
            None => {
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
    var(name).ok().filter(|v| !v.is_empty())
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
            let name = format!("ONYXINE_TEST_ENVBOOL_{i}");
            std::env::set_var(&name, val);
            assert_eq!(env_bool(&name, !expect), *expect, "value {val:?}");
        }
        // unset falls to default both ways
        assert!(env_bool("ONYXINE_TEST_ENVBOOL_UNSET", true));
        assert!(!env_bool("ONYXINE_TEST_ENVBOOL_UNSET", false));
        // garbage falls to default too
        std::env::set_var("ONYXINE_TEST_ENVBOOL_GARBAGE", "perhaps");
        assert!(env_bool("ONYXINE_TEST_ENVBOOL_GARBAGE", true));
        assert!(!env_bool("ONYXINE_TEST_ENVBOOL_GARBAGE", false));
    }

    #[test]
    fn suffix_normalization() {
        assert_eq!(suffix_of("Q4_DEVRES"), "Q4_DEVRES");
        assert_eq!(suffix_of("TENSORHIVE_Q4_DEVRES"), "Q4_DEVRES");
        assert_eq!(suffix_of("ONYXINE_Q4_DEVRES"), "Q4_DEVRES");
        assert_eq!(suffix_of("CUDA_HOME"), "CUDA_HOME");
    }

    #[test]
    fn resolve_pair_matrix() {
        let new = OsString::from("newval");
        let leg = OsString::from("legval");
        // unset
        assert_eq!(resolve_pair(None, None), (Resolution::Unset, None));
        // only new
        assert_eq!(
            resolve_pair(Some(&new), None),
            (Resolution::New, Some(new.clone()))
        );
        // only legacy -> fallback honored
        assert_eq!(
            resolve_pair(None, Some(&leg)),
            (Resolution::Legacy, Some(leg.clone()))
        );
        // conflict: new wins
        assert_eq!(
            resolve_pair(Some(&new), Some(&leg)),
            (Resolution::ConflictWinsNew, Some(new.clone()))
        );
        // same value both: no conflict reported
        assert_eq!(
            resolve_pair(Some(&new), Some(&new)),
            (Resolution::BothSame, Some(new.clone()))
        );
    }

    #[test]
    fn legacy_fallback_end_to_end() {
        // unique names per test binary run; legacy-only must resolve
        std::env::remove_var("ONYXINE_TEST_COMPAT_E2E");
        std::env::set_var("TENSORHIVE_TEST_COMPAT_E2E", "legacy-v");
        assert_eq!(var("TEST_COMPAT_E2E").unwrap(), "legacy-v");
        // also reachable via the full legacy spelling
        assert_eq!(var("TENSORHIVE_TEST_COMPAT_E2E").unwrap(), "legacy-v");
        // new name beats legacy
        std::env::set_var("ONYXINE_TEST_COMPAT_E2E", "new-v");
        assert_eq!(var("TEST_COMPAT_E2E").unwrap(), "new-v");
        std::env::remove_var("ONYXINE_TEST_COMPAT_E2E");
        std::env::remove_var("TENSORHIVE_TEST_COMPAT_E2E");
    }

    #[test]
    fn bool_parse_contract() {
        assert_eq!(parse_env_bool(OsStr::new("1")), Some(true));
        assert_eq!(parse_env_bool(OsStr::new("YES")), Some(true));
        assert_eq!(parse_env_bool(OsStr::new("0")), Some(false));
        assert_eq!(parse_env_bool(OsStr::new("off")), Some(false));
        assert_eq!(parse_env_bool(OsStr::new("perhaps")), None);
    }
}
