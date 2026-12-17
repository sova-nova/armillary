//! Read-only facts about the local Linux system: listening sockets,
//! processes, users, the `ollama.service` unit and `ollama` binaries.
//!
//! Nothing here needs root (see ADR 0002). Linux lets any user see who owns
//! a socket or a process, but a process's environment and open files only
//! to its owner. Functions return `None` or skip entries when permissions hide
//! something, and callers say so in the report instead of guessing silently.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio::process::Command;

/// How long `ollama --version` or `systemctl` may take before we give up.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(5);

/// TCP state code for a listening socket in `/proc/net/tcp`.
const TCP_LISTEN: &str = "0A";

/// A TCP socket listening on the port we care about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ListeningSocket {
    pub inode: u64,
    /// The socket owner. Visible to every user, unlike the owning process.
    pub uid: u32,
}

/// Finds sockets listening on `port` (IPv4 and IPv6).
pub fn listening_sockets(port: u16) -> Vec<ListeningSocket> {
    ["/proc/net/tcp", "/proc/net/tcp6"]
        .iter()
        .filter_map(|path| fs::read_to_string(path).ok())
        .flat_map(|text| parse_proc_net_tcp(&text, port))
        .collect()
}

fn parse_proc_net_tcp(text: &str, port: u16) -> Vec<ListeningSocket> {
    text.lines()
        .skip(1)
        .filter_map(|line| {
            let fields: Vec<&str> = line.split_whitespace().collect();
            // Fields: sl, local_address, rem_address, st, tx:rx, tr:when,
            // retrnsmt, uid, timeout, inode, ...
            let (local, state, uid, inode) = (
                fields.get(1)?,
                fields.get(3)?,
                fields.get(7)?,
                fields.get(9)?,
            );
            let (_, port_hex) = local.rsplit_once(':')?;
            let listening = *state == TCP_LISTEN && u16::from_str_radix(port_hex, 16).ok()? == port;
            listening.then_some(ListeningSocket {
                inode: inode.parse().ok()?,
                uid: uid.parse().ok()?,
            })
        })
        .collect()
}

/// Finds the process holding one of these sockets. Only processes owned by
/// the current user can be checked, so this returns `None` for anyone else's.
pub fn pid_holding_socket(sockets: &[ListeningSocket]) -> Option<u32> {
    let wanted: HashSet<String> = sockets
        .iter()
        .map(|s| format!("socket:[{}]", s.inode))
        .collect();
    pids().into_iter().find(|pid| {
        let Ok(fds) = fs::read_dir(format!("/proc/{pid}/fd")) else {
            return false;
        };
        fds.flatten().any(|fd| {
            fs::read_link(fd.path())
                .is_ok_and(|target| wanted.contains(target.to_string_lossy().as_ref()))
        })
    })
}

fn pids() -> Vec<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse().ok())
        .collect()
}

/// A running `ollama serve` process. Command lines and owners are visible
/// to every user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServeProcess {
    pub pid: u32,
    pub uid: u32,
}

pub fn ollama_serve_processes() -> Vec<ServeProcess> {
    pids()
        .into_iter()
        .filter_map(|pid| {
            let cmdline = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
            let args: Vec<&[u8]> = cmdline
                .split(|&b| b == 0)
                .filter(|a| !a.is_empty())
                .collect();
            if !is_ollama_serve(&args) {
                return None;
            }
            Some(ServeProcess {
                pid,
                uid: process_uid(pid)?,
            })
        })
        .collect()
}

fn is_ollama_serve(args: &[&[u8]]) -> bool {
    let Some(program) = args.first() else {
        return false;
    };
    let name = program.rsplit(|&b| b == b'/').next().unwrap_or(program);
    name == b"ollama" && args.iter().skip(1).any(|a| *a == b"serve")
}

pub fn process_uid(pid: u32) -> Option<u32> {
    parse_status_uid(&fs::read_to_string(format!("/proc/{pid}/status")).ok()?)
}

pub fn current_uid() -> Option<u32> {
    parse_status_uid(&fs::read_to_string("/proc/self/status").ok()?)
}

/// The real UID from a `/proc/<pid>/status` file ("Uid: real effective ...").
fn parse_status_uid(status: &str) -> Option<u32> {
    let line = status.lines().find(|l| l.starts_with("Uid:"))?;
    line.split_whitespace().nth(1)?.parse().ok()
}

/// A process's environment, or `None` if it belongs to another user.
pub fn process_environment(pid: u32) -> Option<HashMap<String, String>> {
    fs::read(format!("/proc/{pid}/environ"))
        .ok()
        .map(|bytes| parse_environ(&bytes))
}

fn parse_environ(bytes: &[u8]) -> HashMap<String, String> {
    bytes
        .split(|&b| b == 0)
        .filter_map(|entry| {
            let entry = String::from_utf8_lossy(entry);
            let (k, v) = entry.split_once('=')?;
            Some((k.to_owned(), v.to_owned()))
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct User {
    pub name: String,
    pub uid: u32,
    pub home: PathBuf,
}

/// Local users from `/etc/passwd`. Users from a directory service (LDAP,
/// SSSD) are missing; callers fall back to showing the numeric UID.
pub fn users() -> Vec<User> {
    fs::read_to_string("/etc/passwd")
        .map(|t| parse_passwd(&t))
        .unwrap_or_default()
}

fn parse_passwd(text: &str) -> Vec<User> {
    text.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(':').collect();
            Some(User {
                name: f.first()?.to_string(),
                uid: f.get(2)?.parse().ok()?,
                home: f.get(5)?.into(),
            })
        })
        .collect()
}

/// State of `ollama.service`, as `systemctl show` reports it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServiceInfo {
    /// `enabled`, `disabled`, `masked`, ...
    pub unit_file_state: String,
    /// `active`, `inactive`, `failed`, ...
    pub active_state: String,
    /// The account it runs as; an empty `User=` means root.
    pub user: String,
    pub main_pid: Option<u32>,
    pub environment: HashMap<String, String>,
}

impl ServiceInfo {
    pub fn is_enabled(&self) -> bool {
        self.unit_file_state.starts_with("enabled")
    }
}

/// Reads `ollama.service`. Returns `None` if systemd is not available or no
/// such unit exists.
pub async fn ollama_service() -> Option<ServiceInfo> {
    let output = run(
        "systemctl",
        &[
            "show",
            "ollama.service",
            "-p",
            "LoadState,UnitFileState,ActiveState,User,MainPID,Environment",
        ],
    )
    .await?;
    parse_systemctl_show(&output)
}

fn parse_systemctl_show(text: &str) -> Option<ServiceInfo> {
    let props: HashMap<&str, &str> = text.lines().filter_map(|l| l.split_once('=')).collect();
    if props.get("LoadState").is_none_or(|s| *s == "not-found") {
        return None;
    }
    let get = |k: &str| props.get(k).copied().unwrap_or_default().to_owned();
    Some(ServiceInfo {
        unit_file_state: get("UnitFileState"),
        active_state: get("ActiveState"),
        user: get("User"),
        main_pid: props
            .get("MainPID")
            .and_then(|p| p.parse().ok())
            .filter(|&p| p != 0),
        environment: parse_environment_property(
            props.get("Environment").copied().unwrap_or_default(),
        ),
    })
}

/// Parses systemd's `Environment=` property: space-separated `KEY=value`
/// pairs, where a pair containing spaces is wrapped in double quotes.
fn parse_environment_property(value: &str) -> HashMap<String, String> {
    let mut pairs = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    for c in value.chars() {
        match c {
            '"' => quoted = !quoted,
            ' ' if !quoted => pairs.push(std::mem::take(&mut current)),
            _ => current.push(c),
        }
    }
    pairs.push(current);
    pairs
        .iter()
        .filter_map(|p| p.split_once('='))
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect()
}

/// An `ollama` executable found on PATH.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Binary {
    pub path: PathBuf,
    /// Client version from `ollama --version`, if it could be read.
    pub version: Option<String>,
}

/// Every distinct `ollama` executable on `path_var`, in PATH order. The
/// first one is what typing `ollama` runs.
pub async fn ollama_binaries(path_var: &OsStr) -> Vec<Binary> {
    let mut seen = HashSet::new();
    let mut paths = Vec::new();
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join("ollama");
        let Ok(meta) = fs::metadata(&candidate) else {
            continue;
        };
        let executable = meta.is_file() && meta.permissions().mode() & 0o111 != 0;
        // Hard links and symlinks to the same file count once.
        if executable && seen.insert((meta.dev(), meta.ino())) {
            paths.push(candidate);
        }
    }

    let mut binaries = Vec::new();
    for path in paths {
        let version = run(path.as_os_str(), &["--version"])
            .await
            .and_then(|out| parse_ollama_version(&out));
        binaries.push(Binary { path, version });
    }
    binaries
}

/// Extracts the client version from `ollama --version` output, which is
/// "ollama version is X" when client and server match, and adds
/// "Warning: client version is Y" when they differ or no server runs.
fn parse_ollama_version(output: &str) -> Option<String> {
    let find = |marker: &str| {
        output
            .lines()
            .find_map(|l| l.split_once(marker).map(|(_, v)| v.trim().to_owned()))
    };
    find("client version is ")
        .or_else(|| find("ollama version is "))
        .filter(|v| !v.is_empty())
}

/// What a model store directory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreContents {
    /// Number of model manifests (one per name:tag).
    Models(usize),
    Missing,
    /// Exists, but the current user may not read it.
    Unreadable,
}

/// Counts the models in an Ollama store.
///
/// Each model has a manifest at `<dir>/<registry>/<namespace>/<model>/<tag>`.
/// Ollama 0.40 added `manifests-v2/`, where manifests are symlinks into
/// `blobs/`, next to the older `manifests/` of plain files; a store can hold
/// both. Neither layout is documented, so this count is a best-effort
/// cross-check, not something to fail on.
pub fn store_contents(store: &Path) -> StoreContents {
    match fs::metadata(store) {
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => return StoreContents::Unreadable,
        Err(_) => return StoreContents::Missing,
        Ok(_) => {}
    }
    // Keyed by namespace/model/tag, so a model in both layouts counts once.
    let mut models = HashSet::new();
    for dir in ["manifests", "manifests-v2"] {
        match collect_manifests(&store.join(dir), &mut Vec::new(), &mut models) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return StoreContents::Unreadable,
        }
    }
    StoreContents::Models(models.len())
}

fn collect_manifests(
    dir: &Path,
    parts: &mut Vec<String>,
    out: &mut HashSet<Vec<String>>,
) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        parts.push(entry.file_name().to_string_lossy().into_owned());
        if kind.is_dir() {
            collect_manifests(&entry.path(), parts, out)?;
        } else if (kind.is_file() || kind.is_symlink()) && parts.len() == 4 {
            // Drop the registry host, which differs between the layouts.
            out.insert(parts[1..].to_vec());
        }
        parts.pop();
    }
    Ok(())
}

/// Runs a command and returns stdout and stderr together, or `None` if it
/// could not start or took too long.
async fn run(program: impl AsRef<OsStr>, args: &[&str]) -> Option<String> {
    let child = Command::new(program).args(args).kill_on_drop(true).output();
    let output = tokio::time::timeout(COMMAND_TIMEOUT, child)
        .await
        .ok()?
        .ok()?;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_listening_socket_and_owner() {
        let text = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:2CAA 00000000:0000 0A 00000000:00000000 00:00000000 00000000   969        0 4242 1 0 100 0 0 10 0
   1: 0100007F:2CAA 0100007F:D3F0 01 00000000:00000000 00:00000000 00000000   969        0 4343 1 0 100 0 0 10 0
   2: 0100007F:B493 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 93399 1 0 100 0 0 10 0";
        // 0x2CAA = 11434. Line 1 is an established connection, not a listener.
        assert_eq!(
            parse_proc_net_tcp(text, 11434),
            vec![ListeningSocket {
                inode: 4242,
                uid: 969
            }]
        );
        assert!(parse_proc_net_tcp(text, 80).is_empty());
    }

    #[test]
    fn recognises_ollama_serve() {
        let args = |s: &[&'static str]| s.iter().map(|a| a.as_bytes()).collect::<Vec<_>>();
        assert!(is_ollama_serve(&args(&["/usr/local/bin/ollama", "serve"])));
        assert!(is_ollama_serve(&args(&["ollama", "serve"])));
        assert!(!is_ollama_serve(&args(&["ollama", "run", "gemma4"])));
        assert!(!is_ollama_serve(&args(&[
            "/usr/bin/python3",
            "ollama",
            "serve"
        ])));
        assert!(!is_ollama_serve(&args(&[])));
    }

    #[test]
    fn reads_real_uid_from_status() {
        assert_eq!(
            parse_status_uid("Name:\tollama\nUid:\t969\t969\t969\t969\n"),
            Some(969)
        );
        assert_eq!(parse_status_uid("Name:\tx\n"), None);
    }

    #[test]
    fn parses_environ() {
        let env = parse_environ(b"HOME=/home/me\0OLLAMA_MODELS=/data/models\0EMPTY=\0");
        assert_eq!(env["HOME"], "/home/me");
        assert_eq!(env["OLLAMA_MODELS"], "/data/models");
        assert_eq!(env["EMPTY"], "");
    }

    #[test]
    fn parses_passwd() {
        let users = parse_passwd(
            "root:x:0:0:root:/root:/bin/bash\nollama:x:969:964::/usr/share/ollama:/bin/false\n",
        );
        assert_eq!(
            users[1],
            User {
                name: "ollama".into(),
                uid: 969,
                home: "/usr/share/ollama".into()
            }
        );
    }

    #[test]
    fn parses_systemctl_show() {
        let text = "LoadState=loaded\nActiveState=active\nUnitFileState=enabled\nMainPID=1234\n\
                    Environment=PATH=/usr/bin \"OLLAMA_MODELS=/srv/my models\"\nUser=ollama\n";
        let s = parse_systemctl_show(text).unwrap();
        assert!(s.is_enabled());
        assert_eq!(s.active_state, "active");
        assert_eq!(s.user, "ollama");
        assert_eq!(s.main_pid, Some(1234));
        assert_eq!(s.environment["OLLAMA_MODELS"], "/srv/my models");
        assert_eq!(s.environment["PATH"], "/usr/bin");

        let stopped =
            parse_systemctl_show("LoadState=loaded\nUnitFileState=disabled\nMainPID=0\n").unwrap();
        assert!(!stopped.is_enabled());
        assert_eq!(stopped.main_pid, None);

        assert_eq!(parse_systemctl_show("LoadState=not-found\n"), None);
        assert_eq!(parse_systemctl_show(""), None);
    }

    #[test]
    fn parses_ollama_version_output() {
        assert_eq!(
            parse_ollama_version("ollama version is 0.40.22\n").as_deref(),
            Some("0.40.22")
        );
        let mismatch = "ollama version is 0.12.10\nWarning: client version is 0.40.22\n";
        assert_eq!(parse_ollama_version(mismatch).as_deref(), Some("0.40.22"));
        let no_server = "Warning: could not connect to a running Ollama instance\nWarning: client version is 0.40.22\n";
        assert_eq!(parse_ollama_version(no_server).as_deref(), Some("0.40.22"));
        assert_eq!(parse_ollama_version("garbage"), None);
    }

    #[test]
    fn counts_models_in_both_manifest_layouts() {
        let dir = std::env::temp_dir().join(format!("ldc-store-test-{}", std::process::id()));
        let v1 = dir.join("manifests/registry.ollama.ai/library/gemma4");
        let v2 = dir.join("manifests-v2/ollama.com/library");
        fs::create_dir_all(&v1).unwrap();
        fs::create_dir_all(v2.join("DS-Q5")).unwrap();
        fs::create_dir_all(v2.join("gemma4")).unwrap();
        fs::create_dir_all(dir.join("blobs")).unwrap();
        fs::write(dir.join("blobs/sha256-abc"), "{}").unwrap();
        fs::write(v1.join("latest"), "{}").unwrap();
        fs::write(v1.join("12b"), "{}").unwrap();
        // v2 manifests are symlinks into blobs/; gemma4:latest is in both layouts.
        std::os::unix::fs::symlink(dir.join("blobs/sha256-abc"), v2.join("DS-Q5/latest")).unwrap();
        std::os::unix::fs::symlink(dir.join("blobs/sha256-abc"), v2.join("gemma4/latest")).unwrap();

        assert_eq!(store_contents(&dir), StoreContents::Models(3));
        assert_eq!(store_contents(&dir.join("nope")), StoreContents::Missing);
        fs::remove_dir_all(&dir).unwrap();
    }
}
