//! `doctor`: works out which Ollama server is answering, who runs it and
//! where its models live, and points out mix-ups.
//!
//! Split in two so the rules can be tested without a real system:
//! - [`probe`] does all the I/O and returns plain [`Facts`];
//! - [`diagnose`] is a pure function from [`Facts`] to [`Finding`]s.

use std::path::{Path, PathBuf};

use reqwest::Url;

use crate::display;
use crate::ollama::{Client, LocalModel, OllamaError, RunningModel};
use crate::system::{self, Binary, ServiceInfo, StoreContents, User};

/// Everything `doctor` learned. Plain data, so tests can build it by hand.
#[derive(Debug, Clone)]
pub struct Facts {
    pub server_url: Url,
    pub server: ServerStatus,
    /// Distinct `ollama` binaries in PATH order.
    pub binaries: Vec<Binary>,
    /// `None` when there is no `ollama.service` unit.
    pub service: Option<ServiceInfo>,
    pub owner: ServerOwner,
    pub stores: Vec<Store>,
}

#[derive(Debug, Clone)]
pub enum ServerStatus {
    Answering {
        version: String,
        models: Vec<LocalModel>,
        running: Vec<RunningModel>,
    },
    Unreachable(String),
    NotOllama(String),
}

/// Who runs the process listening on the server port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServerOwner {
    /// The server address is not this machine, so there is nothing to inspect.
    Remote,
    /// Nothing listens on the port.
    NotListening,
    /// A process of the current user, such as a manual `ollama serve`.
    You { pid: Option<u32> },
    /// `ollama.service`.
    Service { pid: Option<u32>, user: String },
    /// Another account, which is not the service's.
    OtherUser { name: String },
    /// Something listens, but its owner could not be determined (for
    /// example a container with its own network namespace).
    Unknown,
}

/// A model store and what we know about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Store {
    pub path: PathBuf,
    /// Who uses this store. One path can play several roles.
    pub roles: Vec<StoreRole>,
    /// The path was inferred rather than read from the process.
    pub guessed: bool,
    pub contents: StoreContents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreRole {
    /// The store of the server that is answering.
    Answering,
    /// Where your own `ollama serve` keeps models.
    Yours,
    /// Where `ollama.service` keeps models.
    Service,
}

impl Store {
    pub fn is(&self, role: StoreRole) -> bool {
        self.roles.contains(&role)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Ok,
    Info,
    Warn,
    Fail,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub level: Level,
    pub message: String,
    /// What to run or do about it.
    pub fix: Option<String>,
}

impl Finding {
    fn new(level: Level, message: impl Into<String>) -> Self {
        Finding {
            level,
            message: message.into(),
            fix: None,
        }
    }

    fn fix(mut self, fix: impl Into<String>) -> Self {
        self.fix = Some(fix.into());
        self
    }
}

/// Gathers the facts. Never changes anything on the system.
pub async fn probe(client: &Client) -> Facts {
    let server_url = client.base_url().clone();
    let path_var = std::env::var_os("PATH").unwrap_or_default();

    let (server, binaries, service) = tokio::join!(
        server_status(client),
        system::ollama_binaries(&path_var),
        system::ollama_service()
    );

    let users = system::users();
    let my_uid = system::current_uid();
    let owner = server_owner(&server_url, service.as_ref(), my_uid, &users);
    let stores = model_stores(&owner, service.as_ref(), &users);

    Facts {
        server_url,
        server,
        binaries,
        service,
        owner,
        stores,
    }
}

async fn server_status(client: &Client) -> ServerStatus {
    let (version, models, running) = tokio::join!(
        client.version(),
        client.local_models(),
        client.running_models()
    );
    match version {
        Ok(version) => ServerStatus::Answering {
            version,
            models: models.unwrap_or_default(),
            running: running.unwrap_or_default(),
        },
        Err(e @ OllamaError::NotOllama { .. }) => ServerStatus::NotOllama(e.to_string()),
        Err(e) => ServerStatus::Unreachable(e.to_string()),
    }
}

/// Only an address on this machine can be traced to a process.
fn is_local(url: &Url) -> bool {
    match url.host_str() {
        Some("localhost") => true,
        Some(host) => host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback() || ip.is_unspecified()),
        None => false,
    }
}

pub(crate) fn server_owner(
    url: &Url,
    service: Option<&ServiceInfo>,
    my_uid: Option<u32>,
    users: &[User],
) -> ServerOwner {
    if !is_local(url) {
        return ServerOwner::Remote;
    }
    let Some(port) = url.port_or_known_default() else {
        return ServerOwner::Unknown;
    };
    let sockets = system::listening_sockets(port);
    let Some(socket) = sockets.first() else {
        return ServerOwner::NotListening;
    };

    if Some(socket.uid) == my_uid {
        return ServerOwner::You {
            pid: system::pid_holding_socket(&sockets),
        };
    }

    let name = users
        .iter()
        .find(|u| u.uid == socket.uid)
        .map(|u| u.name.clone())
        .unwrap_or_else(|| format!("uid {}", socket.uid));
    if let Some(service) = service {
        // An empty User= means the service runs as root.
        let service_user = if service.user.is_empty() {
            "root"
        } else {
            &service.user
        };
        if name == service_user {
            return ServerOwner::Service {
                pid: service.main_pid,
                user: name,
            };
        }
    }
    if socket.uid == 0
        && sockets.iter().all(|s| s.uid == 0)
        && system::ollama_serve_processes().is_empty()
    {
        // Root-owned with no visible `ollama serve`: typically a container's
        // port forwarder.
        return ServerOwner::Unknown;
    }
    ServerOwner::OtherUser { name }
}

/// Default store for a home directory, as Ollama computes it.
fn default_store(home: &Path) -> PathBuf {
    home.join(".ollama").join("models")
}

/// Ollama strips spaces and quotes from `OLLAMA_MODELS` before using it.
fn models_var(value: Option<&String>) -> Option<PathBuf> {
    let v = value?.trim().trim_matches(['"', '\'']);
    (!v.is_empty()).then(|| PathBuf::from(v))
}

fn model_stores(owner: &ServerOwner, service: Option<&ServiceInfo>, users: &[User]) -> Vec<Store> {
    let home_of = |name: &str| {
        users
            .iter()
            .find(|u| u.name == name)
            .map(|u| u.home.clone())
    };

    // Your own store, from this shell's environment.
    let yours = models_var(std::env::var("OLLAMA_MODELS").ok().as_ref())
        .or_else(|| std::env::var_os("HOME").map(|h| default_store(Path::new(&h))));

    let service_store = service.and_then(|s| {
        let user = if s.user.is_empty() { "root" } else { &s.user };
        models_var(s.environment.get("OLLAMA_MODELS"))
            .or_else(|| home_of(user).map(|h| default_store(&h)))
    });

    // The answering server's store, and whether we had to guess it.
    let answering: Option<(PathBuf, bool)> = match owner {
        ServerOwner::You { pid: Some(pid) } => match system::process_environment(*pid) {
            Some(env) => models_var(env.get("OLLAMA_MODELS"))
                .or_else(|| env.get("HOME").map(|h| default_store(Path::new(h))))
                .map(|p| (p, false)),
            None => yours.clone().map(|p| (p, true)),
        },
        ServerOwner::You { pid: None } => yours.clone().map(|p| (p, true)),
        ServerOwner::Service { .. } => service_store.clone().map(|p| (p, false)),
        ServerOwner::OtherUser { name } => home_of(name).map(|h| (default_store(&h), true)),
        _ => None,
    };

    let mut stores: Vec<Store> = Vec::new();
    let mut add = |path: PathBuf, role: StoreRole, guessed: bool| {
        if let Some(store) = stores.iter_mut().find(|s| s.path == path) {
            store.roles.push(role);
            store.guessed &= guessed;
        } else {
            let contents = system::store_contents(&path);
            stores.push(Store {
                path,
                roles: vec![role],
                guessed,
                contents,
            });
        }
    };
    if let Some((path, guessed)) = answering {
        add(path, StoreRole::Answering, guessed);
    }
    if let Some(path) = yours {
        add(path, StoreRole::Yours, false);
    }
    if let Some(path) = service_store {
        add(path, StoreRole::Service, false);
    }
    stores
}

/// Turns facts into findings, most important first within each topic.
pub fn diagnose(facts: &Facts) -> Vec<Finding> {
    let mut out = Vec::new();
    let url = facts.server_url.as_str().trim_end_matches('/');

    // The server itself.
    let server_version = match &facts.server {
        ServerStatus::Answering { version, .. } => {
            out.push(Finding::new(
                Level::Ok,
                format!("Ollama {version} is answering at {url}"),
            ));
            Some(version.as_str())
        }
        ServerStatus::Unreachable(reason) => {
            let mut fix = "Start it with `ollama serve`".to_owned();
            // Only point at the service if someone actually uses it.
            if facts.service.as_ref().is_some_and(|s| s.is_enabled()) {
                fix.push_str(", or the systemd service with `sudo systemctl start ollama`");
            }
            out.push(Finding::new(Level::Fail, reason.clone()).fix(fix));
            None
        }
        ServerStatus::NotOllama(reason) => {
            out.push(
                Finding::new(Level::Fail, reason.clone())
                    .fix("Stop the program using that port, or point OLLAMA_HOST or --host at your Ollama server"),
            );
            None
        }
    };

    // Who runs it.
    match &facts.owner {
        ServerOwner::You { pid } => out.push(Finding::new(
            Level::Info,
            format!("Server: your own `ollama serve`{}", pid.map(|p| format!(" (pid {p})")).unwrap_or_default()),
        )),
        ServerOwner::Service { pid, user } => out.push(Finding::new(
            Level::Info,
            format!(
                "Server: the systemd service ollama.service, running as user `{user}`{}",
                pid.map(|p| format!(" (pid {p})")).unwrap_or_default()
            ),
        )),
        ServerOwner::OtherUser { name } => out.push(Finding::new(
            Level::Info,
            format!("Server: a process of user `{name}`, which is neither you nor ollama.service"),
        )),
        ServerOwner::Unknown => out.push(Finding::new(
            Level::Info,
            "Server: could not tell which process listens on the port (a container or another network namespace?)",
        )),
        ServerOwner::Remote => out.push(Finding::new(
            Level::Info,
            "Server is on another machine; process and model store checks are skipped",
        )),
        ServerOwner::NotListening => {}
    }

    // Model stores.
    let answering = facts.stores.iter().find(|s| s.is(StoreRole::Answering));
    if let Some(store) = answering {
        let mut message = format!("Model store: {}", describe_store(store));
        if store.guessed {
            message.push_str(" (inferred, could not read the server's environment)");
        }
        out.push(Finding::new(Level::Info, message));

        if let (StoreContents::Models(on_disk), ServerStatus::Answering { models, .. }) =
            (store.contents, &facts.server)
            && on_disk != models.len()
        {
            out.push(Finding::new(
                Level::Info,
                format!(
                    "The store holds {on_disk} model(s) but the server lists {}; the store location may be wrong",
                    models.len()
                ),
            ));
        }

        for other in facts.stores.iter().filter(|s| s.path != store.path) {
            let StoreContents::Models(n) = other.contents else {
                continue;
            };
            if n == 0 {
                continue;
            }
            let whose = if other.is(StoreRole::Yours) {
                "your store"
            } else {
                "the service's store"
            };
            let fix = match (&facts.owner, other.is(StoreRole::Yours)) {
                (ServerOwner::Service { .. }, true) => {
                    "The systemd service is answering instead of your own server. Stop it with \
                     `sudo systemctl disable --now ollama`, then start `ollama serve`"
                }
                (ServerOwner::You { .. }, false) => {
                    "These models belong to the systemd service. Pull them again with your server \
                     (`ollama pull <name>`), or start yours with OLLAMA_MODELS pointing at that store"
                }
                _ => "Start the server that uses this store, or set OLLAMA_MODELS to it",
            };
            out.push(
                Finding::new(
                    Level::Warn,
                    format!(
                        "{n} model(s) in {whose} {} are not visible to the answering server",
                        display::path(&other.path)
                    ),
                )
                .fix(fix),
            );
        }
    } else if let Some(yours) = facts.stores.iter().find(|s| s.is(StoreRole::Yours)) {
        out.push(Finding::new(
            Level::Info,
            format!("Your model store: {}", describe_store(yours)),
        ));
    }

    // Binaries and versions.
    match facts.binaries.first() {
        None => out.push(
            Finding::new(Level::Warn, "No `ollama` command found on PATH")
                .fix("Install Ollama, or add its directory to PATH"),
        ),
        Some(cli) => {
            let cli_version = cli.version.as_deref().unwrap_or("unknown version");
            out.push(Finding::new(
                Level::Info,
                format!(
                    "`ollama` command: {} ({cli_version})",
                    display::path(&cli.path)
                ),
            ));
            if let (Some(server), Some(client)) = (server_version, cli.version.as_deref())
                && server != client
            {
                let restart = match facts.owner {
                    ServerOwner::Service { .. } => {
                        "Restart it with `sudo systemctl restart ollama`"
                    }
                    _ => "Stop the running `ollama serve` and start it again",
                };
                out.push(
                    Finding::new(
                        Level::Warn,
                        format!(
                            "The server runs Ollama {server}, but the `ollama` command is {client}; \
                             the server was probably started before an update"
                        ),
                    )
                    .fix(restart),
                );
            }
        }
    }
    if facts.binaries.len() > 1 {
        let versions: Vec<&str> = facts
            .binaries
            .iter()
            .filter_map(|b| b.version.as_deref())
            .collect();
        let list = facts
            .binaries
            .iter()
            .map(|b| {
                format!(
                    "{} ({})",
                    display::path(&b.path),
                    b.version.as_deref().unwrap_or("unknown")
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        if versions.windows(2).any(|w| w[0] != w[1]) {
            out.push(
                Finding::new(
                    Level::Warn,
                    format!("Several different `ollama` binaries are on PATH: {list}"),
                )
                .fix("Remove the outdated copies so `ollama` always means the same version"),
            );
        } else {
            out.push(Finding::new(
                Level::Info,
                format!("Copies of `ollama` on PATH, all the same version: {list}"),
            ));
        }
    }

    // The systemd service.
    if let Some(service) = &facts.service {
        let enabled = if service.is_enabled() {
            "enabled (starts at boot)"
        } else {
            "disabled"
        };
        out.push(Finding::new(
            Level::Info,
            format!("ollama.service is {enabled} and {}", service.active_state),
        ));
        if service.is_enabled() && matches!(facts.owner, ServerOwner::You { .. }) {
            out.push(
                Finding::new(
                    Level::Warn,
                    "ollama.service is enabled, so after a reboot it takes the port before your own \
                     `ollama serve` can, and uses a different model store",
                )
                .fix("Disable it with `sudo systemctl disable ollama`"),
            );
        }
    }

    // Loaded models.
    if let ServerStatus::Answering { running, .. } = &facts.server {
        for m in running {
            let gpu = (m.size_vram * 100).checked_div(m.size).unwrap_or(0);
            let mut message = format!("Loaded: {} ({:.1} GiB, {gpu}% on GPU", m.name, gib(m.size));
            if m.context_length > 0 {
                message.push_str(&format!(", context {}", m.context_length));
            }
            message.push(')');
            out.push(Finding::new(Level::Info, message));
        }
    }

    out
}

fn describe_store(store: &Store) -> String {
    let contents = match store.contents {
        StoreContents::Models(1) => "1 model".to_owned(),
        StoreContents::Models(n) => format!("{n} models"),
        StoreContents::Missing => "does not exist yet".to_owned(),
        StoreContents::Unreadable => "not readable by you".to_owned(),
    };
    format!("{} ({contents})", display::path(&store.path))
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary(path: &str, version: &str) -> Binary {
        Binary {
            path: path.into(),
            version: Some(version.into()),
        }
    }

    fn service(enabled: bool, active: &str) -> ServiceInfo {
        ServiceInfo {
            unit_file_state: if enabled { "enabled" } else { "disabled" }.into(),
            active_state: active.into(),
            user: "ollama".into(),
            ..Default::default()
        }
    }

    fn store(path: &str, roles: &[StoreRole], contents: StoreContents) -> Store {
        Store {
            path: path.into(),
            roles: roles.to_vec(),
            guessed: false,
            contents,
        }
    }

    fn answering(version: &str, model_count: usize) -> ServerStatus {
        ServerStatus::Answering {
            version: version.into(),
            models: vec![LocalModel::default(); model_count],
            running: vec![],
        }
    }

    /// A healthy setup: your own server, service disabled, one binary.
    fn healthy() -> Facts {
        Facts {
            server_url: crate::ollama::resolve_host("").unwrap(),
            server: answering("0.40.22", 2),
            binaries: vec![binary("/usr/local/bin/ollama", "0.40.22")],
            service: Some(service(false, "inactive")),
            owner: ServerOwner::You { pid: Some(4242) },
            stores: vec![
                store(
                    "/home/me/.ollama/models",
                    &[StoreRole::Answering, StoreRole::Yours],
                    StoreContents::Models(2),
                ),
                store(
                    "/usr/share/ollama/.ollama/models",
                    &[StoreRole::Service],
                    StoreContents::Unreadable,
                ),
            ],
        }
    }

    fn at(findings: &[Finding], level: Level) -> Vec<&Finding> {
        findings.iter().filter(|f| f.level == level).collect()
    }

    #[test]
    fn healthy_setup_has_no_warnings() {
        let findings = diagnose(&healthy());
        assert!(at(&findings, Level::Warn).is_empty(), "{findings:#?}");
        assert!(at(&findings, Level::Fail).is_empty());
        assert_eq!(at(&findings, Level::Ok).len(), 1);
        assert!(
            findings
                .iter()
                .any(|f| f.message.contains("your own `ollama serve` (pid 4242)"))
        );
    }

    #[test]
    fn service_answering_while_your_models_are_elsewhere() {
        // Problem #4 in CLAUDE.md: a reinstall re-enabled the service, which
        // uses a different store, so your imported model seems to vanish.
        let facts = Facts {
            server: answering("0.40.22", 0),
            service: Some(service(true, "active")),
            owner: ServerOwner::Service {
                pid: Some(900),
                user: "ollama".into(),
            },
            stores: vec![
                store(
                    "/usr/share/ollama/.ollama/models",
                    &[StoreRole::Answering, StoreRole::Service],
                    StoreContents::Unreadable,
                ),
                store(
                    "/home/me/.ollama/models",
                    &[StoreRole::Yours],
                    StoreContents::Models(3),
                ),
            ],
            ..healthy()
        };
        let findings = diagnose(&facts);
        let warns = at(&findings, Level::Warn);
        assert_eq!(warns.len(), 1, "{findings:#?}");
        assert!(
            warns[0]
                .message
                .contains("3 model(s) in your store /home/me/.ollama/models")
        );
        assert!(
            warns[0]
                .fix
                .as_deref()
                .unwrap()
                .contains("sudo systemctl disable --now ollama")
        );
    }

    #[test]
    fn your_server_cannot_see_service_models() {
        let mut facts = healthy();
        facts.stores[1].contents = StoreContents::Models(1);
        let warns: Vec<_> = diagnose(&facts)
            .into_iter()
            .filter(|f| f.level == Level::Warn)
            .collect();
        assert_eq!(warns.len(), 1);
        assert!(warns[0].message.contains("the service's store"));
        assert!(warns[0].fix.as_deref().unwrap().contains("ollama pull"));
    }

    #[test]
    fn unreachable_server_fails_with_a_fix() {
        let facts = Facts {
            server: ServerStatus::Unreachable("no server is answering".into()),
            owner: ServerOwner::NotListening,
            ..healthy()
        };
        let findings = diagnose(&facts);
        let fails = at(&findings, Level::Fail);
        assert_eq!(fails.len(), 1);
        let fix = fails[0].fix.as_deref().unwrap();
        assert_eq!(fix, "Start it with `ollama serve`");

        // Users who run the service are pointed at it too.
        let with_service = Facts {
            service: Some(service(true, "inactive")),
            ..facts
        };
        let findings = diagnose(&with_service);
        let fix = at(&findings, Level::Fail)[0].fix.clone().unwrap();
        assert!(fix.contains("ollama serve") && fix.contains("sudo systemctl start ollama"));
    }

    #[test]
    fn something_else_on_the_port_fails() {
        let facts = Facts {
            server: ServerStatus::NotOllama("not like Ollama".into()),
            ..healthy()
        };
        assert_eq!(at(&diagnose(&facts), Level::Fail).len(), 1);
    }

    #[test]
    fn server_older_than_cli_needs_restart() {
        let facts = Facts {
            server: answering("0.12.10", 2),
            ..healthy()
        };
        let findings = diagnose(&facts);
        let warns = at(&findings, Level::Warn);
        assert_eq!(warns.len(), 1);
        assert!(
            warns[0].message.contains("Ollama 0.12.10") && warns[0].message.contains("0.40.22")
        );
        assert!(warns[0].fix.as_deref().unwrap().contains("start it again"));

        let as_service = Facts {
            owner: ServerOwner::Service {
                pid: None,
                user: "ollama".into(),
            },
            stores: vec![],
            ..facts
        };
        let findings = diagnose(&as_service);
        assert!(
            findings.iter().any(
                |f| f.fix.as_deref() == Some("Restart it with `sudo systemctl restart ollama`")
            )
        );
    }

    #[test]
    fn differing_binaries_warn_and_identical_ones_do_not() {
        let mut facts = healthy();
        facts
            .binaries
            .push(binary("/usr/local/sbin/ollama", "0.40.22"));
        assert!(at(&diagnose(&facts), Level::Warn).is_empty());

        facts.binaries[1].version = Some("0.12.10".into());
        let findings = diagnose(&facts);
        let warns = at(&findings, Level::Warn);
        assert_eq!(warns.len(), 1);
        assert!(
            warns[0]
                .message
                .contains("/usr/local/sbin/ollama (0.12.10)")
        );
    }

    #[test]
    fn enabled_service_next_to_your_server_warns() {
        let facts = Facts {
            service: Some(service(true, "inactive")),
            ..healthy()
        };
        let findings = diagnose(&facts);
        let warns = at(&findings, Level::Warn);
        assert_eq!(warns.len(), 1);
        assert_eq!(
            warns[0].fix.as_deref(),
            Some("Disable it with `sudo systemctl disable ollama`")
        );
    }

    #[test]
    fn store_count_mismatch_is_reported() {
        let facts = Facts {
            server: answering("0.40.22", 5),
            ..healthy()
        };
        assert!(diagnose(&facts).iter().any(|f| {
            f.message
                .contains("holds 2 model(s) but the server lists 5")
        }));
    }

    #[test]
    fn missing_cli_warns() {
        let facts = Facts {
            binaries: vec![],
            ..healthy()
        };
        assert!(
            at(&diagnose(&facts), Level::Warn)[0]
                .message
                .contains("No `ollama` command")
        );
    }

    #[test]
    fn remote_server_skips_store_checks() {
        let facts = Facts {
            server_url: crate::ollama::resolve_host("gpu-box:11434").unwrap(),
            owner: ServerOwner::Remote,
            stores: vec![store(
                "/home/me/.ollama/models",
                &[StoreRole::Yours],
                StoreContents::Models(4),
            )],
            ..healthy()
        };
        let findings = diagnose(&facts);
        assert!(at(&findings, Level::Warn).is_empty(), "{findings:#?}");
        assert!(
            findings
                .iter()
                .any(|f| f.message.contains("another machine"))
        );
    }

    #[test]
    fn loaded_models_show_gpu_share() {
        let running = vec![RunningModel {
            name: "gemma4:latest".into(),
            size: 8 << 30,
            size_vram: 6 << 30,
            context_length: 8192,
            ..Default::default()
        }];
        let facts = Facts {
            server: ServerStatus::Answering {
                version: "0.40.22".into(),
                models: vec![LocalModel::default(); 2],
                running,
            },
            ..healthy()
        };
        assert!(
            diagnose(&facts)
                .iter()
                .any(|f| f.message == "Loaded: gemma4:latest (8.0 GiB, 75% on GPU, context 8192)")
        );
    }

    #[test]
    fn recognises_local_addresses() {
        let local = |s: &str| is_local(&crate::ollama::resolve_host(s).unwrap());
        assert!(local("") && local("localhost:11434") && local("0.0.0.0") && local("[::1]:11434"));
        assert!(!local("gpu-box") && !local("192.168.1.20"));
    }
}
