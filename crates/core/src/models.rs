//! The models a server has installed, grouped by the weights they share,
//! and what deleting one of them would really do.
//!
//! Ollama deletes a model's manifest and then every blob no other model
//! uses. A tuned variant shares its weights with the model it came from,
//! so deleting either one frees almost nothing while the other remains.
//! Deleting does not unload a model that is in memory, so [`delete`]
//! unloads it first.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::blob;
use crate::chat::store::{ConversationStore, JsonStore};
use crate::doctor::{self, ServerOwner, ServerStatus, StoreRole};
use crate::huggingface::settings::{self as hub_settings, HubSettings};
use crate::ollama::{Client, ModelDetails, OllamaError};
use crate::tune;

/// How deep [`find_source`] looks below the download folder.
const MAX_SOURCE_DEPTH: usize = 8;
/// How many directory entries [`find_source`] reads at most.
const MAX_SOURCE_ENTRIES: usize = 20_000;

/// One installed model.
#[derive(Debug, Clone, PartialEq)]
pub struct Installed {
    pub name: String,
    /// Bytes of all its layers, shared ones included (`/api/tags`).
    pub size: u64,
    /// When it was created or last changed, as Ollama reports it (RFC 3339).
    pub modified_at: String,
    pub details: ModelDetails,
    /// `sha256:<hex>` digests of its weights (FROM) and adapters. Empty
    /// when Ollama's Modelfile for it names no blobs.
    pub weights: Vec<String>,
    /// Whether it is in memory now.
    pub loaded: bool,
}

/// Models with the same weights. The first is the oldest, the one the
/// others were most likely tuned from.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub models: Vec<Installed>,
}

/// Everything installed on the answering server.
#[derive(Debug, Clone)]
pub struct Library {
    pub server_url: String,
    pub owner: ServerOwner,
    /// The answering server's model store, when it could be found.
    pub store: Option<PathBuf>,
    /// Sorted by the name of each group's first model.
    pub groups: Vec<Group>,
    /// Sizes of weight blobs that could be read from this machine.
    blob_sizes: HashMap<String, u64>,
}

/// What deleting a model frees and leaves behind.
#[derive(Debug, Clone, PartialEq)]
pub struct DeletePlan {
    pub name: String,
    /// Bytes freed; an upper bound when `exact` is false.
    pub frees: u64,
    pub exact: bool,
    /// Other models that use some of its weights and keep working.
    pub sharing: Vec<String>,
    pub loaded: bool,
    /// Saved chats that used it. They stay.
    pub chats: usize,
    /// A downloaded GGUF with its weights, to import again later.
    pub source: Option<PathBuf>,
}

impl DeletePlan {
    /// What deleting the model does, one sentence or two per line, for
    /// the confirmation.
    pub fn describe(&self) -> Vec<String> {
        let mut lines = Vec::new();
        let others = self.sharing.join(", ");
        lines.push(match (self.exact, self.sharing.is_empty()) {
            (true, true) => format!("Frees {} GiB.", gib_text(self.frees)),
            (true, false) if self.frees < 1 << 20 => {
                format!(
                    "Frees almost nothing: its weights are also used by {others}, which keeps working."
                )
            }
            (true, false) => format!(
                "Frees {} GiB. Some of its weights are also used by {others}, which keeps working.",
                gib_text(self.frees)
            ),
            (false, _) => format!(
                "Frees at most {} GiB (the server's files can't be read from here).",
                gib_text(self.frees)
            ),
        });
        if self.loaded {
            lines.push("It is loaded in memory; it is unloaded first.".into());
        }
        match self.chats {
            0 => {}
            1 => lines.push(
                "1 saved chat used it. It stays; to go on with it, choose another model in it."
                    .into(),
            ),
            n => lines.push(format!(
                "{n} saved chats used it. They stay; to go on with one, choose another model in it."
            )),
        }
        lines.push(match &self.source {
            Some(file) => format!(
                "This can't be undone. To get it back, import {} again.",
                crate::display::path(file)
            ),
            None => format!(
                "This can't be undone. To get it back, import its GGUF again, or with \"ollama pull {}\" if it came from Ollama's library.",
                self.name
            ),
        });
        lines
    }
}

/// Bytes as GiB with two decimals.
fn gib_text(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / (1u64 << 30) as f64)
}

impl Library {
    pub fn models(&self) -> impl Iterator<Item = &Installed> {
        self.groups.iter().flat_map(|g| g.models.iter())
    }

    pub fn get(&self, name: &str) -> Option<&Installed> {
        let name = full_name(name);
        self.models().find(|m| full_name(&m.name) == name)
    }

    /// What deleting `name` would free, not counting chats or the source
    /// file (see [`plan_delete`]). `None` when it isn't installed.
    pub fn plan(&self, name: &str) -> Option<DeletePlan> {
        let model = self.get(name)?;
        let others: Vec<&Installed> = self.models().filter(|m| m.name != model.name).collect();
        let used_elsewhere: HashSet<&str> = others
            .iter()
            .flat_map(|m| m.weights.iter().map(String::as_str))
            .collect();

        let mut sharing: Vec<String> = others
            .iter()
            .filter(|m| m.weights.iter().any(|w| model.weights.contains(w)))
            .map(|m| m.name.clone())
            .collect();
        sharing.sort();

        let own: Vec<&String> = model
            .weights
            .iter()
            .filter(|w| !used_elsewhere.contains(w.as_str()))
            .collect();
        let known: Option<u64> = own.iter().map(|w| self.blob_sizes.get(*w)).sum();
        let (frees, exact) = match known {
            _ if model.weights.is_empty() => (model.size, false),
            Some(bytes) => (bytes, true),
            // Weights only this model uses, of unknown size (a server on
            // another machine): at most all of it.
            None => (model.size, false),
        };

        Some(DeletePlan {
            name: model.name.clone(),
            frees,
            exact,
            sharing,
            loaded: model.loaded,
            chats: 0,
            source: None,
        })
    }
}

/// Reads the installed models of the server `client` talks to, with
/// who runs it and where it stores them.
pub async fn library(client: &Client) -> Result<Library, OllamaError> {
    // Asked first so a server that isn't there gives the client's own,
    // plain error rather than the doctor's summary of it.
    client.version().await?;
    let facts = doctor::probe(client).await;
    let ServerStatus::Answering {
        models, running, ..
    } = facts.server
    else {
        return Err(OllamaError::Unreachable {
            url: facts.server_url.to_string(),
            reason: "it stopped answering".into(),
        });
    };
    let loaded: HashSet<String> = running.iter().map(|r| full_name(&r.name)).collect();

    let mut installed = Vec::with_capacity(models.len());
    let mut blob_sizes = HashMap::new();
    for model in models {
        // A model whose details can't be read still lists; it just isn't
        // grouped, and what deleting it frees is an upper bound.
        let blobs = match client.show(&model.name).await {
            Ok(show) => tune::parts(&show.modelfile)
                .map(|p| p.files.into_iter().chain(p.adapters).collect())
                .unwrap_or_default(),
            Err(_) => Vec::new(),
        };
        let mut weights = Vec::with_capacity(blobs.len());
        for (path, digest) in blobs {
            if let Some(size) = blob_size(Path::new(&path), model.size) {
                blob_sizes.insert(digest.clone(), size);
            }
            weights.push(digest);
        }
        installed.push(Installed {
            loaded: loaded.contains(&full_name(&model.name)),
            name: model.name,
            size: model.size,
            modified_at: model.modified_at,
            details: model.details,
            weights,
        });
    }

    let store = facts
        .stores
        .iter()
        .find(|s| s.is(StoreRole::Answering))
        .map(|s| s.path.clone());
    Ok(Library {
        server_url: facts.server_url.to_string(),
        owner: facts.owner,
        store,
        groups: group(installed),
        blob_sizes,
    })
}

/// The size of a blob the server named, if it lies on this machine. A
/// size larger than the whole model means the path is some other file
/// (a server elsewhere whose path happens to exist here).
fn blob_size(path: &Path, model_size: u64) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    if !name.starts_with("sha256-") {
        return None;
    }
    let len = fs::metadata(path).ok().filter(|m| m.is_file())?.len();
    (len <= model_size).then_some(len)
}

/// Groups models with identical weights; the oldest leads each group.
/// Models whose weights are unknown each stand alone.
pub fn group(models: Vec<Installed>) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    let mut index: HashMap<Vec<String>, usize> = HashMap::new();
    for model in models {
        let mut key = model.weights.clone();
        key.sort();
        if !key.is_empty()
            && let Some(&i) = index.get(&key)
        {
            groups[i].models.push(model);
            continue;
        }
        if !key.is_empty() {
            index.insert(key, groups.len());
        }
        groups.push(Group {
            models: vec![model],
        });
    }
    for group in &mut groups {
        group.models.sort_by(|a, b| {
            a.modified_at
                .cmp(&b.modified_at)
                .then_with(|| a.name.cmp(&b.name))
        });
        group.models[1..].sort_by_key(|m| m.name.to_lowercase());
    }
    groups.sort_by_key(|g| g.models[0].name.to_lowercase());
    groups
}

/// The full plan for deleting `name`: what it frees, how many saved chats
/// used it, and a downloaded GGUF to bring it back with.
pub async fn plan_delete(client: &Client, name: &str) -> Result<DeletePlan, PlanError> {
    let library = library(client).await?;
    let mut plan = library
        .plan(name)
        .ok_or_else(|| PlanError::NotInstalled(name.to_owned()))?;
    plan.chats = JsonStore::default_dir()
        .map(|dir| chats_using(&JsonStore::new(dir), &plan.name))
        .unwrap_or(0);
    let weights = &library
        .get(name)
        .map(|m| m.weights.clone())
        .unwrap_or_default();
    plan.source = download_dir().and_then(|dir| find_source(&dir, weights));
    Ok(plan)
}

#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error(transparent)]
    Server(#[from] OllamaError),
    #[error("{0} is not installed")]
    NotInstalled(String),
}

/// How many saved chats used `model`. Unreadable chats aren't counted.
pub fn chats_using(store: &impl ConversationStore, model: &str) -> usize {
    let model = full_name(model);
    store.list().map_or(0, |listing| {
        listing
            .conversations
            .iter()
            .filter(|c| c.model.as_deref().map(full_name).as_deref() == Some(model.as_str()))
            .count()
    })
}

fn download_dir() -> Option<PathBuf> {
    hub_settings::config_path()
        .and_then(|path| HubSettings::load(&path).ok())
        .unwrap_or_default()
        .download_dir()
}

/// A GGUF below `dir` whose verified checksum (remembered on the file
/// when it was downloaded) matches the model's first weight file.
pub fn find_source(dir: &Path, weights: &[String]) -> Option<PathBuf> {
    let wanted = weights.first()?.strip_prefix("sha256:")?;
    let mut budget = MAX_SOURCE_ENTRIES;
    search(dir, wanted, 0, &mut budget)
}

fn search(dir: &Path, hex: &str, depth: usize, budget: &mut usize) -> Option<PathBuf> {
    if depth > MAX_SOURCE_DEPTH {
        return None;
    }
    let mut subdirs = Vec::new();
    for entry in fs::read_dir(dir).ok()?.flatten() {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            subdirs.push(path);
        } else if kind.is_file()
            && path.extension().is_some_and(|e| e == "gguf")
            && blob::stamped_digest(&path).is_some_and(|d| d.hex() == hex)
        {
            return Some(path);
        }
    }
    subdirs
        .iter()
        .find_map(|sub| search(sub, hex, depth + 1, budget))
}

/// Unloads the model if it is in memory (deleting doesn't), then deletes
/// it. Its blobs go too, unless another model uses them.
pub async fn delete(client: &Client, name: &str) -> Result<(), OllamaError> {
    let running = client.running_models().await?;
    if running
        .iter()
        .any(|r| full_name(&r.name) == full_name(name))
    {
        client.unload(name).await?;
    }
    client.delete(name).await
}

/// `name` with Ollama's implied `:latest` tag.
pub fn full_name(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    if base.contains(':') {
        name.to_owned()
    } else {
        format!("{name}:latest")
    }
}

/// Who runs the server, for a sentence such as "Models of …".
pub fn describe_owner(owner: &ServerOwner) -> &'static str {
    match owner {
        ServerOwner::You { .. } => "your own ollama serve",
        ServerOwner::Service { .. } => "the systemd service (ollama.service)",
        ServerOwner::OtherUser { .. } => "a server run by another user",
        ServerOwner::Remote => "a server on another machine",
        ServerOwner::NotListening | ServerOwner::Unknown => "an Ollama server",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::Conversation;

    fn model(name: &str, at: &str, weights: &[&str]) -> Installed {
        Installed {
            name: name.into(),
            size: 1000,
            modified_at: at.into(),
            details: ModelDetails::default(),
            weights: weights.iter().map(|w| w.to_string()).collect(),
            loaded: false,
        }
    }

    fn library(models: Vec<Installed>, sizes: &[(&str, u64)]) -> Library {
        Library {
            server_url: "http://127.0.0.1:11434/".into(),
            owner: ServerOwner::You { pid: None },
            store: None,
            groups: group(models),
            blob_sizes: sizes.iter().map(|(d, s)| (d.to_string(), *s)).collect(),
        }
    }

    /// A fresh folder for one test, removed again when the test ends.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("armillary-models-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn names(groups: &[Group]) -> Vec<Vec<&str>> {
        groups
            .iter()
            .map(|g| g.models.iter().map(|m| m.name.as_str()).collect())
            .collect()
    }

    #[test]
    fn variants_join_the_oldest_model_with_their_weights() {
        let groups = group(vec![
            model("zeta:tuned", "2026-12-03", &["sha256:a"]),
            model("beta:x", "2026-12-02", &["sha256:b"]),
            model("Alpha:q4", "2026-12-01", &["sha256:a"]),
            model("alpha:long", "2026-12-04", &["sha256:a"]),
            model("unknown:1", "2026-12-01", &[]),
            model("unknown:2", "2026-12-01", &[]),
        ]);
        assert_eq!(
            names(&groups),
            [
                vec!["Alpha:q4", "alpha:long", "zeta:tuned"],
                vec!["beta:x"],
                vec!["unknown:1"],
                vec!["unknown:2"],
            ]
        );
    }

    #[test]
    fn shards_and_projector_must_all_match_to_group() {
        let groups = group(vec![
            model("vision", "1", &["sha256:w", "sha256:p"]),
            model("text", "2", &["sha256:w"]),
            model("vision:tuned", "3", &["sha256:p", "sha256:w"]),
        ]);
        assert_eq!(
            names(&groups),
            [vec!["text"], vec!["vision", "vision:tuned"]]
        );
    }

    #[test]
    fn deleting_a_model_alone_frees_its_weights() {
        let lib = library(
            vec![
                model("a", "1", &["sha256:a"]),
                model("b", "2", &["sha256:b"]),
            ],
            &[("sha256:a", 700), ("sha256:b", 900)],
        );
        let plan = lib.plan("a:latest").unwrap();
        assert_eq!((plan.frees, plan.exact), (700, true));
        assert!(plan.sharing.is_empty());
        assert!(lib.plan("missing").is_none());
    }

    #[test]
    fn shared_weights_are_not_freed() {
        let lib = library(
            vec![
                model("base", "1", &["sha256:w", "sha256:p"]),
                model("text", "2", &["sha256:w"]),
            ],
            &[("sha256:w", 700), ("sha256:p", 50)],
        );
        let plan = lib.plan("base").unwrap();
        assert_eq!((plan.frees, plan.exact), (50, true));
        assert_eq!(plan.sharing, ["text"]);
        let plan = lib.plan("text").unwrap();
        assert_eq!((plan.frees, plan.exact), (0, true));
        assert_eq!(plan.sharing, ["base"]);
    }

    #[test]
    fn unknown_sizes_give_an_upper_bound() {
        let lib = library(
            vec![
                model("remote", "1", &["sha256:r"]),
                model("opaque", "1", &[]),
                model("shared", "1", &["sha256:s"]),
                model("shared:2", "2", &["sha256:s"]),
            ],
            &[],
        );
        let plan = lib.plan("remote").unwrap();
        assert_eq!((plan.frees, plan.exact), (1000, false));
        let plan = lib.plan("opaque").unwrap();
        assert_eq!((plan.frees, plan.exact), (1000, false));
        // Nothing of its own, so nothing unknown: frees nothing.
        let plan = lib.plan("shared").unwrap();
        assert_eq!((plan.frees, plan.exact), (0, true));
    }

    async fn server(loaded: &[&str]) -> (wiremock::MockServer, Client) {
        use wiremock::matchers::{body_partial_json, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        let running: Vec<_> = loaded
            .iter()
            .map(|n| serde_json::json!({ "name": n }))
            .collect();
        Mock::given(method("GET"))
            .and(path("/api/ps"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "models": running })),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/generate"))
            .and(body_partial_json(
                serde_json::json!({ "model": "m", "keep_alive": 0 }),
            ))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "done": true })),
            )
            .expect(u64::from(loaded.contains(&"m:latest")))
            .mount(&server)
            .await;
        Mock::given(method("DELETE"))
            .and(path("/api/delete"))
            .and(body_partial_json(serde_json::json!({ "model": "m" })))
            .respond_with(ResponseTemplate::new(200))
            .expect(1)
            .mount(&server)
            .await;
        let client = Client::new(server.uri().parse().unwrap()).unwrap();
        (server, client)
    }

    #[tokio::test]
    async fn delete_unloads_a_loaded_model_first() {
        let (server, client) = server(&["m:latest"]).await;
        delete(&client, "m").await.unwrap();
        let order: Vec<String> = server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| r.url.path().to_owned())
            .collect();
        assert_eq!(order, ["/api/ps", "/api/generate", "/api/delete"]);
    }

    #[tokio::test]
    async fn delete_leaves_other_loaded_models_alone() {
        let (_server, client) = server(&["other:latest"]).await;
        delete(&client, "m").await.unwrap();
    }

    #[test]
    fn names_get_the_implied_latest_tag() {
        assert_eq!(full_name("gemma4"), "gemma4:latest");
        assert_eq!(full_name("gemma4:12b"), "gemma4:12b");
        assert_eq!(full_name("host:5000/ns/m"), "host:5000/ns/m:latest");
        assert_eq!(full_name("hf.co/u/r:Q4_K_M"), "hf.co/u/r:Q4_K_M");
    }

    #[test]
    fn counts_the_chats_that_used_a_model() {
        let dir = Scratch::new("chats");
        let store = JsonStore::new(&dir.0);
        for model in [Some("gemma4"), Some("gemma4:latest"), Some("qwen"), None] {
            let mut chat = Conversation::new(model.map(str::to_owned));
            chat.title = "t".into();
            store.save(&chat).unwrap();
        }
        assert_eq!(chats_using(&store, "gemma4:latest"), 2);
        assert_eq!(chats_using(&store, "llama"), 0);
    }

    #[test]
    fn finds_a_downloaded_gguf_by_its_stamped_checksum() {
        let dir = Scratch::new("source");
        let nested = dir.0.join("user/repo");
        fs::create_dir_all(&nested).unwrap();
        let file = nested.join("m.gguf");
        fs::write(&file, b"weights").unwrap();
        let other = dir.0.as_path().join("other.gguf");
        fs::write(&other, b"other").unwrap();
        let hex = "ab".repeat(32);
        if blob::stamp_digest(&file, &blob::BlobDigest::from_hex(&hex).unwrap()).is_err() {
            eprintln!("skipped: no user xattrs on this filesystem");
            return;
        }
        let weights = vec![format!("sha256:{hex}")];
        assert_eq!(find_source(dir.0.as_path(), &weights), Some(file.clone()));
        assert_eq!(find_source(dir.0.as_path(), &["sha256:cd".into()]), None);
        assert_eq!(find_source(dir.0.as_path(), &[]), None);
        // A changed file loses its stamp.
        fs::write(&file, b"edited").unwrap();
        assert_eq!(find_source(dir.0.as_path(), &weights), None);
    }
}
