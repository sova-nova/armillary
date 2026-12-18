//! Where Armillary keeps its files, following the XDG base directory
//! spec: settings in `~/.config/armillary`, data in
//! `~/.local/share/armillary`, unless `XDG_CONFIG_HOME` or
//! `XDG_DATA_HOME` point elsewhere.

use std::path::{Path, PathBuf};

/// `$XDG_CONFIG_HOME/armillary`, or `~/.config/armillary`.
pub fn config_dir() -> Option<PathBuf> {
    xdg_dir("XDG_CONFIG_HOME", ".config")
}

/// `$XDG_DATA_HOME/armillary`, or `~/.local/share/armillary`.
pub fn data_dir() -> Option<PathBuf> {
    xdg_dir("XDG_DATA_HOME", ".local/share")
}

fn xdg_dir(var: &str, fallback: &str) -> Option<PathBuf> {
    // The spec says to ignore a relative path.
    let base = std::env::var_os(var)
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(fallback)))?;
    Some(base.join("armillary"))
}
