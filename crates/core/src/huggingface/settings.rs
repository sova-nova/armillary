//! Hugging Face preferences, saved in `~/.config/armillary/huggingface.toml`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HubSettings {
    /// Where downloads go; `None` means [`default_download_dir`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub download_dir: Option<PathBuf>,
}

/// `~/Models`: visible, easy to clean up, one folder per repo inside.
pub fn default_download_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    home.is_absolute().then(|| home.join("Models"))
}

/// `~/.config/armillary/huggingface.toml`, or under `$XDG_CONFIG_HOME`.
pub fn config_path() -> Option<PathBuf> {
    Some(crate::paths::config_dir()?.join("huggingface.toml"))
}

impl HubSettings {
    /// The folder downloads go to.
    pub fn download_dir(&self) -> Option<PathBuf> {
        self.download_dir
            .clone()
            .filter(|p| p.is_absolute())
            .or_else(default_download_dir)
    }

    /// The saved settings, or the defaults when there are none yet.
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
    fn defaults_to_models_in_home_and_round_trips() {
        let dir =
            std::env::temp_dir().join(format!("armillary-hub-settings-{}", std::process::id()));
        let path = dir.join("huggingface.toml");
        let defaults = HubSettings::load(&path).unwrap();
        assert_eq!(defaults, HubSettings::default());
        assert_eq!(defaults.download_dir(), default_download_dir());

        let chosen = HubSettings {
            download_dir: Some(PathBuf::from("/data/models")),
        };
        chosen.save(&path).unwrap();
        assert_eq!(HubSettings::load(&path).unwrap(), chosen);
        assert_eq!(chosen.download_dir(), Some(PathBuf::from("/data/models")));

        // A relative folder would depend on where the app was started.
        let relative = HubSettings {
            download_dir: Some(PathBuf::from("models")),
        };
        assert_eq!(relative.download_dir(), default_download_dir());
        fs::remove_dir_all(&dir).unwrap();
    }
}
