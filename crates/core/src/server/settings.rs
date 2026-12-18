//! The settings Armillary starts `ollama serve` with, saved in
//! `~/.config/armillary/server.toml`.
//!
//! Every setting is optional: a missing one leaves the `OLLAMA_*` variable
//! unset, so Ollama's own default applies and follows Ollama if that
//! default changes.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::estimate::CacheType;

/// `OLLAMA_FLASH_ATTENTION`. Ollama reads any value that is not a boolean
/// as "on", and an unset variable as "let llama.cpp decide".
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FlashAttention {
    #[default]
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerSettings {
    /// The `ollama` executable; `None` means the first one on PATH.
    pub binary: Option<PathBuf>,
    pub flash_attention: FlashAttention,
    /// "f16", "q8_0" or "q4_0".
    pub kv_cache_type: Option<String>,
    /// A Go duration ("5m", "1h30m", "-1" for forever) or whole seconds.
    pub keep_alive: Option<String>,
    pub context_length: Option<u64>,
    pub num_parallel: Option<u32>,
    pub max_loaded_models: Option<u32>,
    pub debug: bool,
    /// VRAM to leave free on each GPU, in bytes.
    pub gpu_overhead: Option<u64>,
    pub models: Option<PathBuf>,
    pub no_cloud: bool,
}

/// The variables Armillary manages. Any of them inherited from the app's
/// own environment is removed before starting the server, so the page
/// shows everything that is in effect.
pub const MANAGED_VARS: [&str; 10] = [
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_DEBUG",
    "OLLAMA_GPU_OVERHEAD",
    "OLLAMA_MODELS",
    "OLLAMA_NO_CLOUD",
];

/// Ollama's own keep-alive when none is set.
pub const DEFAULT_KEEP_ALIVE: &str = "5m";

#[derive(Debug, thiserror::Error)]
pub enum SettingsError {
    #[error("cannot read {path}: {source}")]
    Read { path: PathBuf, source: io::Error },
    #[error("{path} is not valid: {message}")]
    Parse { path: PathBuf, message: String },
    #[error("cannot save {path}: {source}")]
    Write { path: PathBuf, source: io::Error },
}

/// `$XDG_CONFIG_HOME/armillary/server.toml`, falling back to
/// `~/.config/armillary/server.toml`.
pub fn config_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".config")))?;
    Some(base.join("armillary").join("server.toml"))
}

impl ServerSettings {
    /// Reads the settings, or the defaults if the file does not exist yet.
    pub fn load(path: &Path) -> Result<Self, SettingsError> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(source) => {
                return Err(SettingsError::Read {
                    path: path.to_owned(),
                    source,
                });
            }
        };
        toml::from_str(&text).map_err(|e| SettingsError::Parse {
            path: path.to_owned(),
            message: e.message().to_owned(),
        })
    }

    /// Writes to a temporary file and renames it over the old one, so a
    /// crash never leaves half a file behind.
    pub fn save(&self, path: &Path) -> Result<(), SettingsError> {
        let write_err = |source| SettingsError::Write {
            path: path.to_owned(),
            source,
        };
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(write_err)?;
        }
        let text = toml::to_string(self).map_err(|e| write_err(io::Error::other(e)))?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, text).map_err(write_err)?;
        fs::rename(&tmp, path).map_err(write_err)
    }

    /// Problems by field name (the TOML key). Empty when all is well.
    pub fn validate(&self) -> Vec<(&'static str, String)> {
        let mut errors = Vec::new();
        if let Some(cache) = &self.kv_cache_type {
            match CacheType::parse(cache) {
                None => errors.push(("kv_cache_type", "Use f16, q8_0 or q4_0".to_owned())),
                Some(CacheType::F16) => {}
                Some(_) if self.flash_attention == FlashAttention::Off => errors.push((
                    "kv_cache_type",
                    "A quantized cache needs flash attention. Set flash attention to auto or on, or use f16.".to_owned(),
                )),
                Some(_) => {}
            }
        }
        if let Some(keep_alive) = &self.keep_alive
            && !is_keep_alive(keep_alive)
        {
            errors.push((
                "keep_alive",
                "Use a duration such as 5m, 1h or 30s, a number of seconds, or -1 to keep models loaded".to_owned(),
            ));
        }
        if let Some(n) = self.context_length
            && !(256..=4 << 20).contains(&n)
        {
            errors.push((
                "context_length",
                "Use between 256 and 4,194,304 tokens".to_owned(),
            ));
        }
        if let Some(n) = self.num_parallel
            && !(1..=64).contains(&n)
        {
            errors.push(("num_parallel", "Use between 1 and 64".to_owned()));
        }
        if let Some(n) = self.max_loaded_models
            && !(1..=64).contains(&n)
        {
            errors.push(("max_loaded_models", "Use between 1 and 64".to_owned()));
        }
        if let Some(models) = &self.models {
            if !models.is_absolute() {
                errors.push(("models", "Use a full path, starting with /".to_owned()));
            } else if models.exists() && !models.is_dir() {
                errors.push(("models", "This is a file, not a folder".to_owned()));
            }
        }
        if let Some(binary) = &self.binary
            && !binary.is_file()
        {
            errors.push(("binary", "This file does not exist".to_owned()));
        }
        errors
    }

    /// The environment variables these settings set. Unset settings are
    /// left out, so Ollama's defaults apply.
    pub fn env(&self) -> Vec<(&'static str, String)> {
        let mut env = Vec::new();
        match self.flash_attention {
            FlashAttention::Auto => {}
            FlashAttention::On => env.push(("OLLAMA_FLASH_ATTENTION", "1".to_owned())),
            FlashAttention::Off => env.push(("OLLAMA_FLASH_ATTENTION", "0".to_owned())),
        }
        if let Some(v) = &self.kv_cache_type {
            env.push(("OLLAMA_KV_CACHE_TYPE", v.to_ascii_lowercase()));
        }
        if let Some(v) = &self.keep_alive {
            env.push(("OLLAMA_KEEP_ALIVE", v.clone()));
        }
        if let Some(v) = self.context_length {
            env.push(("OLLAMA_CONTEXT_LENGTH", v.to_string()));
        }
        if let Some(v) = self.num_parallel {
            env.push(("OLLAMA_NUM_PARALLEL", v.to_string()));
        }
        if let Some(v) = self.max_loaded_models {
            env.push(("OLLAMA_MAX_LOADED_MODELS", v.to_string()));
        }
        if self.debug {
            env.push(("OLLAMA_DEBUG", "1".to_owned()));
        }
        if let Some(v) = self.gpu_overhead {
            env.push(("OLLAMA_GPU_OVERHEAD", v.to_string()));
        }
        if let Some(v) = &self.models {
            env.push(("OLLAMA_MODELS", v.display().to_string()));
        }
        if self.no_cloud {
            env.push(("OLLAMA_NO_CLOUD", "1".to_owned()));
        }
        env
    }

    /// Reads the settings back from a running server's environment, for a
    /// server Armillary did not start. Values Ollama would ignore are
    /// treated as unset, as Ollama treats them.
    pub fn from_env(env: &HashMap<String, String>) -> Self {
        let get = |k: &str| env.get(k).map(|v| v.trim()).filter(|v| !v.is_empty());
        // Ollama's strconv.ParseBool, where anything else counts as true.
        let truthy =
            |k: &str| get(k).map(|v| !matches!(v, "0" | "f" | "F" | "false" | "FALSE" | "False"));
        ServerSettings {
            binary: None,
            flash_attention: match truthy("OLLAMA_FLASH_ATTENTION") {
                None => FlashAttention::Auto,
                Some(true) => FlashAttention::On,
                Some(false) => FlashAttention::Off,
            },
            kv_cache_type: get("OLLAMA_KV_CACHE_TYPE").map(str::to_ascii_lowercase),
            keep_alive: get("OLLAMA_KEEP_ALIVE")
                .filter(|v| is_keep_alive(v))
                .map(str::to_owned),
            context_length: get("OLLAMA_CONTEXT_LENGTH").and_then(|v| v.parse().ok()),
            num_parallel: get("OLLAMA_NUM_PARALLEL")
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0),
            max_loaded_models: get("OLLAMA_MAX_LOADED_MODELS")
                .and_then(|v| v.parse().ok())
                .filter(|&n| n > 0),
            // OLLAMA_DEBUG is a level: 0 or false is off.
            debug: truthy("OLLAMA_DEBUG").unwrap_or(false),
            gpu_overhead: get("OLLAMA_GPU_OVERHEAD").and_then(|v| v.parse().ok()),
            models: get("OLLAMA_MODELS")
                .map(|v| v.trim_matches(['"', '\'']))
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            no_cloud: truthy("OLLAMA_NO_CLOUD").unwrap_or(false),
        }
    }

    /// The cache type in effect, `f16` when unset or not one we know.
    pub fn cache_type(&self) -> CacheType {
        self.kv_cache_type
            .as_deref()
            .and_then(CacheType::parse)
            .unwrap_or(CacheType::F16)
    }

    /// Parallel requests in effect; llama-server's default is 1.
    pub fn parallel(&self) -> u32 {
        self.num_parallel.unwrap_or(1)
    }
}

/// What Ollama's `OLLAMA_KEEP_ALIVE` accepts: a Go duration (`time.ParseDuration`)
/// or whole seconds.
fn is_keep_alive(s: &str) -> bool {
    s.parse::<i64>().is_ok() || is_go_duration(s)
}

/// Go's duration syntax: an optional sign, then one or more number+unit
/// pairs such as `1h30m` or `1.5h`. A bare `0` is also valid.
fn is_go_duration(s: &str) -> bool {
    let s = s.strip_prefix(['-', '+']).unwrap_or(s);
    if s == "0" {
        return true;
    }
    let mut rest = s;
    if rest.is_empty() {
        return false;
    }
    while !rest.is_empty() {
        let digits = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        let number = &rest[..digits];
        if number.is_empty() || number == "." || number.matches('.').count() > 1 {
            return false;
        }
        rest = &rest[digits..];
        let unit = ["ns", "us", "µs", "μs", "ms", "s", "m", "h"]
            .into_iter()
            .find(|u| rest.starts_with(u));
        let Some(unit) = unit else {
            return false;
        };
        rest = &rest[unit.len()..];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn defaults_set_no_variables() {
        assert!(ServerSettings::default().env().is_empty());
        assert!(ServerSettings::default().validate().is_empty());
    }

    #[test]
    fn maps_settings_to_variables() {
        let s = ServerSettings {
            flash_attention: FlashAttention::Off,
            kv_cache_type: Some("F16".into()),
            keep_alive: Some("1h".into()),
            context_length: Some(16384),
            num_parallel: Some(1),
            debug: true,
            gpu_overhead: Some(536870912),
            models: Some("/data/models".into()),
            no_cloud: true,
            ..Default::default()
        };
        let env: HashMap<_, _> = s.env().into_iter().collect();
        assert_eq!(env["OLLAMA_FLASH_ATTENTION"], "0");
        assert_eq!(env["OLLAMA_KV_CACHE_TYPE"], "f16");
        assert_eq!(env["OLLAMA_KEEP_ALIVE"], "1h");
        assert_eq!(env["OLLAMA_CONTEXT_LENGTH"], "16384");
        assert_eq!(env["OLLAMA_DEBUG"], "1");
        assert_eq!(env["OLLAMA_GPU_OVERHEAD"], "536870912");
        assert_eq!(env["OLLAMA_MODELS"], "/data/models");
        assert_eq!(env["OLLAMA_NO_CLOUD"], "1");
        assert!(!env.contains_key("OLLAMA_MAX_LOADED_MODELS"));
        assert!(env.keys().all(|k| MANAGED_VARS.contains(k)));
    }

    #[test]
    fn quantized_cache_needs_flash_attention() {
        let mut s = ServerSettings {
            kv_cache_type: Some("q8_0".into()),
            flash_attention: FlashAttention::Off,
            ..Default::default()
        };
        assert_eq!(s.validate()[0].0, "kv_cache_type");
        s.flash_attention = FlashAttention::Auto;
        assert!(s.validate().is_empty());
        s.kv_cache_type = Some("q5_1".into());
        assert_eq!(s.validate()[0].0, "kv_cache_type");
    }

    #[test]
    fn checks_ranges_and_paths() {
        let s = ServerSettings {
            context_length: Some(100),
            num_parallel: Some(0),
            max_loaded_models: Some(65),
            models: Some("models".into()),
            binary: Some("/nonexistent/ollama".into()),
            keep_alive: Some("5 minutes".into()),
            ..Default::default()
        };
        let fields: Vec<_> = s.validate().into_iter().map(|(f, _)| f).collect();
        assert_eq!(
            fields,
            [
                "keep_alive",
                "context_length",
                "num_parallel",
                "max_loaded_models",
                "models",
                "binary"
            ]
        );
    }

    #[test]
    fn accepts_what_ollama_accepts_for_keep_alive() {
        for ok in [
            "5m",
            "1h30m",
            "1.5h",
            "-1",
            "0",
            "300",
            "-1m",
            "500ms",
            "2h45m0.5s",
        ] {
            assert!(is_keep_alive(ok), "{ok}");
        }
        for bad in ["", "m", "5 m", "five", "1.2.3h", "5d", "-"] {
            assert!(!is_keep_alive(bad), "{bad}");
        }
    }

    #[test]
    fn reads_settings_back_from_an_environment() {
        let s = ServerSettings::from_env(&env(&[
            ("OLLAMA_FLASH_ATTENTION", "true"),
            ("OLLAMA_KV_CACHE_TYPE", "Q8_0"),
            ("OLLAMA_NUM_PARALLEL", "0"),
            ("OLLAMA_KEEP_ALIVE", "nonsense"),
            ("OLLAMA_MODELS", "\"/srv/models\""),
            ("OLLAMA_DEBUG", "0"),
            ("PATH", "/usr/bin"),
        ]));
        assert_eq!(s.flash_attention, FlashAttention::On);
        assert_eq!(s.cache_type(), CacheType::Q8_0);
        assert_eq!(s.parallel(), 1);
        assert_eq!(s.keep_alive, None);
        assert_eq!(s.models, Some("/srv/models".into()));
        assert!(!s.debug);

        // Ollama reads a value that is not a boolean as "on".
        let s = ServerSettings::from_env(&env(&[("OLLAMA_FLASH_ATTENTION", "yes")]));
        assert_eq!(s.flash_attention, FlashAttention::On);
        assert_eq!(
            ServerSettings::from_env(&HashMap::new()),
            ServerSettings::default()
        );
    }

    #[test]
    fn saves_and_loads() {
        let dir = std::env::temp_dir().join(format!("armillary-settings-{}", std::process::id()));
        let path = dir.join("armillary/server.toml");
        assert_eq!(
            ServerSettings::load(&path).unwrap(),
            ServerSettings::default()
        );

        let s = ServerSettings {
            kv_cache_type: Some("q8_0".into()),
            flash_attention: FlashAttention::On,
            context_length: Some(8192),
            ..Default::default()
        };
        s.save(&path).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("kv_cache_type = \"q8_0\""), "{text}");
        assert_eq!(ServerSettings::load(&path).unwrap(), s);

        fs::write(&path, "kv_cache = \"q8_0\"\n").unwrap();
        assert!(matches!(
            ServerSettings::load(&path),
            Err(SettingsError::Parse { .. })
        ));
        fs::remove_dir_all(&dir).unwrap();
    }
}
