//! The Ollama server Armillary starts itself (ADR 0005): its saved
//! settings, the process, and reading its log.

use reqwest::Url;

use crate::doctor::{self, ServerOwner};
use crate::system;

pub mod log;
pub mod process;
pub mod settings;

pub use process::{OwnServer, describe_exit};
pub use settings::{FlashAttention, ServerSettings, SettingsError, config_path};

/// A server that answers but that Armillary did not start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outside {
    /// Who started it, in words: "you, in a terminal (pid 61877)".
    pub who: String,
    /// Its settings, when its environment is readable (only your own
    /// processes' are, and the systemd unit's).
    pub settings: Option<ServerSettings>,
}

/// Works out who runs the server at `url`. Reads /proc and asks systemd,
/// so call it when the answer may have changed, not on every poll.
pub async fn outside(url: &Url) -> Outside {
    let service = system::ollama_service().await;
    let users = system::users();
    let owner = doctor::server_owner(url, service.as_ref(), system::current_uid(), &users);
    match owner {
        ServerOwner::You { pid: Some(pid) } => Outside {
            who: format!("you, outside Armillary (pid {pid})"),
            settings: system::process_environment(pid).map(|env| ServerSettings::from_env(&env)),
        },
        ServerOwner::You { pid: None } => Outside {
            who: "you, outside Armillary".to_owned(),
            settings: None,
        },
        ServerOwner::Service { .. } => Outside {
            who: "the systemd service ollama.service".to_owned(),
            settings: service.map(|s| ServerSettings::from_env(&s.environment)),
        },
        ServerOwner::OtherUser { name } => Outside {
            who: format!("the user {name}"),
            settings: None,
        },
        ServerOwner::Remote => Outside {
            who: "another machine".to_owned(),
            settings: None,
        },
        ServerOwner::NotListening | ServerOwner::Unknown => Outside {
            who: "something outside Armillary".to_owned(),
            settings: None,
        },
    }
}
