// SPDX-License-Identifier: MIT

//! Structured `tracing` logging setup for `atome-cli` with `service_a` CLI/env parity.
//!
//! Supports `--log-level <trace|debug|info|warn|error|off>`, `--log-format <text|json>`,
//! `--log-no-time`, `ATOME_LOG` (`level=...,format=...` or bare tokens), and `RUST_LOG`.
//! Output always targets `stderr` so structured `stdout` tables/reports remain clean.

use tracing_subscriber::EnvFilter;

// - enumerations section                                                             - //

/// Output encoding for structured `tracing` events written to `stderr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogFormat {
    /// Human-readable single-line console format (default).
    Text,
    /// Machine-readable JSON lines format.
    Json,
}

// - structures section                                                               - //

/// Resolved logging configuration derived from CLI flags and environment variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogConfig {
    /// Filter directive passed to `tracing_subscriber::EnvFilter` (e.g. `"info"`).
    pub filter: String,
    /// Wire format for `stderr` log events.
    pub format: LogFormat,
    /// Whether wall-clock timestamps are included in emitted events.
    pub show_time: bool,
}

impl Default for LogConfig {
    // required functions
    fn default() -> Self {
        Self {
            filter: "info".to_owned(),
            format: LogFormat::Text,
            show_time: true,
        }
    }
}

// - functions section                                                                - //

/// Normalizes a case-insensitive log level token matching `service_a` conventions.
fn parse_level_token(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "trace" => Some("trace"),
        "debug" => Some("debug"),
        "info" => Some("info"),
        "warn" | "warning" => Some("warn"),
        "error" => Some("error"),
        "off" | "none" | "quiet" => Some("off"),
        _ => None,
    }
}

/// Parses a case-insensitive log format token (`text` or `json`).
fn parse_format_token(raw: &str) -> Option<LogFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "text" => Some(LogFormat::Text),
        "json" => Some(LogFormat::Json),
        _ => None,
    }
}

/// Applies an `ATOME_LOG` spec (`level=...,format=...` or bare tokens) onto `cfg`.
fn apply_atome_log_env(spec: &str, cfg: &mut LogConfig) {
    for raw_tok in spec.split(',') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((k, v)) = tok.split_once('=') {
            match k.trim().to_ascii_lowercase().as_str() {
                "level" => {
                    if let Some(lvl) = parse_level_token(v) {
                        lvl.clone_into(&mut cfg.filter);
                    } else if !v.trim().is_empty() {
                        v.trim().clone_into(&mut cfg.filter);
                    }
                }
                "format" => {
                    if let Some(fmt) = parse_format_token(v) {
                        cfg.format = fmt;
                    }
                }
                "time" | "timestamps" => match v.trim().to_ascii_lowercase().as_str() {
                    "0" | "false" | "no" | "off" => cfg.show_time = false,
                    "1" | "true" | "yes" | "on" => cfg.show_time = true,
                    _ => {}
                },
                _ => {}
            }
        } else if let Some(lvl) = parse_level_token(tok) {
            lvl.clone_into(&mut cfg.filter);
        } else if let Some(fmt) = parse_format_token(tok) {
            cfg.format = fmt;
        }
    }
}

/// Extracts global `--log-level`, `--log-format`, and `--log-no-time` flags from `args`,
/// layering them over `ATOME_LOG` and `RUST_LOG` defaults.
///
/// Returns `(config, remaining_args)` with recognized global logging flags stripped.
///
/// # Errors
///
/// Returns an error message when a logging flag is missing its value or carries an
/// unrecognized level/format token.
pub fn parse_global_log_args(
    args: &[String],
) -> Result<(LogConfig, Vec<String>), String> {
    let atome_env = std::env::var("ATOME_LOG").ok();
    let rust_log_env = std::env::var("RUST_LOG").ok();
    parse_global_log_args_with_env(args, atome_env.as_deref(), rust_log_env.as_deref())
}

/// Pure env-injected variant of [`parse_global_log_args`] for deterministic testing.
fn parse_global_log_args_with_env(
    args: &[String],
    atome_log: Option<&str>,
    rust_log: Option<&str>,
) -> Result<(LogConfig, Vec<String>), String> {
    let mut cfg = LogConfig::default();
    if let Some(spec) = atome_log {
        apply_atome_log_env(spec, &mut cfg);
    } else if let Some(spec) = rust_log.filter(|s| !s.trim().is_empty()) {
        spec.trim().clone_into(&mut cfg.filter);
    }

    let mut rest = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--log-level" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after --log-level".to_owned())?;
            let lvl = parse_level_token(val).ok_or_else(|| {
                format!(
                    "invalid --log-level `{val}` (expected trace|debug|info|warn|error|off)"
                )
            })?;
            lvl.clone_into(&mut cfg.filter);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--log-level=") {
            let lvl = parse_level_token(val).ok_or_else(|| {
                format!(
                    "invalid --log-level `{val}` (expected trace|debug|info|warn|error|off)"
                )
            })?;
            lvl.clone_into(&mut cfg.filter);
            i += 1;
        } else if arg == "--log-format" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing value after --log-format".to_owned())?;
            cfg.format = parse_format_token(val).ok_or_else(|| {
                format!("invalid --log-format `{val}` (expected text|json)")
            })?;
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--log-format=") {
            cfg.format = parse_format_token(val).ok_or_else(|| {
                format!("invalid --log-format `{val}` (expected text|json)")
            })?;
            i += 1;
        } else if arg == "--log-no-time" {
            cfg.show_time = false;
            i += 1;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((cfg, rest))
}

/// Initializes the global `tracing_subscriber` writing to `stderr`.
///
/// Uses `try_init()` so repeated invocations (e.g., across unit tests) are harmless.
pub fn init_logging(cfg: &LogConfig) {
    let filter =
        EnvFilter::try_new(&cfg.filter).unwrap_or_else(|_| EnvFilter::new("info"));
    match (cfg.format, cfg.show_time) {
        (LogFormat::Text, true) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(true)
                .try_init();
        }
        (LogFormat::Text, false) => {
            let _ = tracing_subscriber::fmt()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(true)
                .without_time()
                .try_init();
        }
        (LogFormat::Json, true) => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(true)
                .try_init();
        }
        (LogFormat::Json, false) => {
            let _ = tracing_subscriber::fmt()
                .json()
                .with_writer(std::io::stderr)
                .with_env_filter(filter)
                .with_target(true)
                .without_time()
                .try_init();
        }
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_owned()).collect()
    }

    #[test]
    fn defaults_and_env_precedence() {
        let (cfg, rest) = parse_global_log_args_with_env(&s(&["spx"]), None, None)
            .expect("default parse");
        assert_eq!(cfg, LogConfig::default());
        assert_eq!(rest, s(&["spx"]));

        let (cfg_rust, _) =
            parse_global_log_args_with_env(&s(&[]), None, Some("debug,atome_io=trace"))
                .expect("RUST_LOG parse");
        assert_eq!(cfg_rust.filter, "debug,atome_io=trace");

        let (cfg_atome, _) = parse_global_log_args_with_env(
            &s(&[]),
            Some("level=warn,format=json,time=false"),
            Some("debug"),
        )
        .expect("ATOME_LOG overrides RUST_LOG");
        assert_eq!(cfg_atome.filter, "warn");
        assert_eq!(cfg_atome.format, LogFormat::Json);
        assert!(!cfg_atome.show_time);
    }

    #[test]
    fn cli_flags_override_env_and_strip_cleanly() {
        let args = s(&[
            "--log-level",
            "warning",
            "subcmd",
            "--log-format=json",
            "--log-no-time",
            "--flag",
        ]);
        let (cfg, rest) = parse_global_log_args_with_env(&args, Some("error,text"), None)
            .expect("CLI overrides env");
        assert_eq!(cfg.filter, "warn");
        assert_eq!(cfg.format, LogFormat::Json);
        assert!(!cfg.show_time);
        assert_eq!(rest, s(&["subcmd", "--flag"]));
    }

    #[test]
    fn bare_atome_log_tokens_and_invalid_flags() {
        let (cfg, _) = parse_global_log_args_with_env(&s(&[]), Some("quiet,json"), None)
            .expect("bare tokens");
        assert_eq!(cfg.filter, "off");
        assert_eq!(cfg.format, LogFormat::Json);

        assert!(
            parse_global_log_args_with_env(&s(&["--log-level"]), None, None).is_err()
        );
        assert!(
            parse_global_log_args_with_env(&s(&["--log-level=bogus"]), None, None)
                .is_err()
        );
        assert!(
            parse_global_log_args_with_env(&s(&["--log-format=yaml"]), None, None)
                .is_err()
        );
    }
}
