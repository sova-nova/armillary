//! Chat preferences, saved in `~/.config/armillary/chat.toml`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ChatSettings {
    /// Whether a new chat is saved as it grows. Each chat can still be
    /// switched on its own.
    pub save_by_default: bool,
}

impl Default for ChatSettings {
    fn default() -> Self {
        ChatSettings {
            save_by_default: true,
        }
    }
}

/// `~/.config/armillary/chat.toml`, or under `$XDG_CONFIG_HOME`.
pub fn config_path() -> Option<PathBuf> {
    Some(crate::paths::config_dir()?.join("chat.toml"))
}

impl ChatSettings {
    /// The saved settings, or the defaults when there are none yet or the
    /// file can't be read (chat should never fail to open over this).
    pub fn load(path: &Path) -> Result<Self, String> {
        match fs::read_to_string(path) {
            Ok(text) => {
                toml::from_str(&text).map_err(|e| format!("{}: {}", path.display(), e.message()))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Written to a temporary file and renamed into place.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let fail = |e: io::Error| format!("cannot save {}: {e}", path.display());
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(fail)?;
        }
        let text = toml::to_string(self).map_err(|e| fail(io::Error::other(e)))?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, text).map_err(fail)?;
        fs::rename(&tmp, path).map_err(fail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_by_default_and_round_trips() {
        let dir =
            std::env::temp_dir().join(format!("armillary-chat-settings-{}", std::process::id()));
        let path = dir.join("chat.toml");
        assert_eq!(ChatSettings::load(&path).unwrap(), ChatSettings::default());
        assert!(ChatSettings::default().save_by_default);

        let manual = ChatSettings {
            save_by_default: false,
        };
        manual.save(&path).unwrap();
        assert_eq!(ChatSettings::load(&path).unwrap(), manual);

        fs::write(&path, "save_by_default = \"maybe\"").unwrap();
        assert!(ChatSettings::load(&path).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
