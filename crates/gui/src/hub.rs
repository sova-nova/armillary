//! The "From Hugging Face" tab of the Import page: search GGUF repos,
//! open one, pick a quant, and review it before downloading.
//!
//! The review reads only the quant's header from the Hub (a few MiB) and
//! runs the import's own checks on it, so you see the architecture, your
//! Ollama's support and the memory estimate before fetching gigabytes.
//!
//! Searching, opening a repo and reviewing each run as a task on one
//! worker thread. A newer request of the same kind aborts the older one,
//! so clicking through quants doesn't queue up header downloads, and each
//! result carries a generation number so a late answer never overwrites a
//! newer one.

use std::pin::Pin;

use armillary_core::arch_support::ArchSupport;
use armillary_core::display;
use armillary_core::estimate::{self, CacheType, Fit};
use armillary_core::hardware;
use armillary_core::huggingface::catalog::rough_fit;
use armillary_core::huggingface::download::Download;
use armillary_core::huggingface::remote::HeaderError;
use armillary_core::huggingface::settings::{self as hub_settings, HubSettings};
use armillary_core::huggingface::{
    self, Catalog, Hub, Projector, Quant, Query, Repo, RepoId, SearchPage,
};
use armillary_core::import;
use armillary_core::model_info::format_parameter_count;
use armillary_core::ollama::{self, Client};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio::task::JoinHandle;

use crate::planner::check_json;

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    #[auto_cxx_name]
    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// Search results: `{}` before the first search, then `{query,
        /// repos: [{id, downloads, likes, updated, gated}], more}` or
        /// `{query, error}`.
        #[qproperty(QString, results)]
        /// The open repo: `{}` when none, `{id, loading: true}` while it
        /// loads, then `{id, url, commit, gated, quants: [{label, size,
        /// files, fit}], projectors: [{label, size}], recommended,
        /// gpuFree}` or `{id, error}`.
        #[qproperty(QString, repo)]
        /// The review of the chosen quant, see `review_json`; `{}` when
        /// there is nothing to review.
        #[qproperty(QString, review)]
        #[qproperty(bool, searching)]
        #[qproperty(bool, loading)]
        #[qproperty(bool, reviewing)]
        /// The chosen quant's label.
        #[qproperty(QString, quant)]
        /// The chosen image input's label; empty for none.
        #[qproperty(QString, projector)]
        /// The server's KV cache type and parallel count, for the memory
        /// estimate. Set by QML.
        #[qproperty(QString, cache)]
        #[qproperty(i32, parallel)]
        type HubBrowser = super::HubBrowserRust;

        /// Searches, or opens the repo when the text is a link or
        /// `user/repo`. Empty text lists the most downloaded GGUF repos.
        #[qinvokable]
        fn search(self: Pin<&mut Self>, text: &QString);
        /// Loads the next page of results.
        #[qinvokable]
        fn more(self: Pin<&mut Self>);
        #[qinvokable]
        fn open_repo(self: Pin<&mut Self>, id: &QString);
        /// Back to the search results.
        #[qinvokable]
        fn close_repo(self: Pin<&mut Self>);
        #[qinvokable]
        fn select_quant(self: Pin<&mut Self>, label: &QString);
        /// An image input to download with the model; empty for none.
        #[qinvokable]
        fn select_projector(self: Pin<&mut Self>, label: &QString);
        /// Reviews again, for when the server changed.
        #[qinvokable]
        fn refresh(self: Pin<&mut Self>);
    }

    impl cxx_qt::Threading for HubBrowser {}
    impl cxx_qt::Initialize for HubBrowser {}
}

pub struct HubBrowserRust {
    results: QString,
    repo: QString,
    review: QString,
    searching: bool,
    loading: bool,
    reviewing: bool,
    quant: QString,
    projector: QString,
    cache: QString,
    parallel: i32,
    state: State,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for HubBrowserRust {
    fn default() -> Self {
        HubBrowserRust {
            results: QString::from("{}"),
            repo: QString::from("{}"),
            review: QString::from("{}"),
            searching: false,
            loading: false,
            reviewing: false,
            quant: QString::default(),
            projector: QString::default(),
            cache: QString::from("f16"),
            parallel: 1,
            state: State::default(),
            commands: None,
        }
    }
}

/// What the Qt side remembers between answers.
#[derive(Default)]
struct State {
    query: String,
    /// The results shown so far, and where the next page starts.
    repos: Vec<Value>,
    next: Option<String>,
    opened: Option<Opened>,
    search_generation: u64,
    repo_generation: u64,
    review_generation: u64,
}

struct Opened {
    repo: Repo,
    catalog: Catalog,
}

enum Command {
    Search {
        generation: u64,
        text: String,
        cursor: Option<String>,
    },
    OpenRepo {
        generation: u64,
        id: RepoId,
        quant: Option<String>,
    },
    Review {
        generation: u64,
        request: ReviewRequest,
    },
}

#[derive(Clone)]
struct ReviewRequest {
    repo: RepoId,
    commit: String,
    quant: Quant,
    projector: Option<Projector>,
    cache: CacheType,
    parallel: u64,
}

impl qobject::HubBrowser {
    pub fn search(mut self: Pin<&mut Self>, text: &QString) {
        let text = text.to_string();
        let query = match huggingface::query::parse(&text) {
            Ok(query) => query,
            Err(e) => {
                let results = json!({ "query": text.trim(), "error": e }).to_string();
                self.as_mut().set_results(QString::from(&results));
                return;
            }
        };
        match query {
            Query::Repo { id, quant } => self.open(id, quant),
            Query::Search(words) => {
                self.as_mut().close_repo();
                let state = &mut self.as_mut().rust_mut().get_mut().state;
                state.search_generation += 1;
                state.query = words.clone();
                state.repos.clear();
                state.next = None;
                let generation = state.search_generation;
                self.as_mut().set_searching(true);
                self.send(Command::Search {
                    generation,
                    text: words,
                    cursor: None,
                });
            }
        }
    }

    pub fn more(mut self: Pin<&mut Self>) {
        let state = &self.rust().state;
        let Some(cursor) = state.next.clone() else {
            return;
        };
        let command = Command::Search {
            generation: state.search_generation,
            text: state.query.clone(),
            cursor: Some(cursor),
        };
        self.as_mut().set_searching(true);
        self.send(command);
    }

    pub fn open_repo(self: Pin<&mut Self>, id: &QString) {
        if let Some(id) = RepoId::parse(&id.to_string()) {
            self.open(id, None);
        }
    }

    pub fn close_repo(mut self: Pin<&mut Self>) {
        let state = &mut self.as_mut().rust_mut().get_mut().state;
        state.opened = None;
        // Answers still on their way are for a repo nobody looks at.
        state.repo_generation += 1;
        state.review_generation += 1;
        self.as_mut().set_repo(QString::from("{}"));
        self.as_mut().set_review(QString::from("{}"));
        self.as_mut().set_loading(false);
        self.as_mut().set_reviewing(false);
    }

    pub fn select_quant(mut self: Pin<&mut Self>, label: &QString) {
        self.as_mut().set_quant(label.clone());
        self.request_review();
    }

    pub fn select_projector(mut self: Pin<&mut Self>, label: &QString) {
        self.as_mut().set_projector(label.clone());
        self.request_review();
    }

    pub fn refresh(self: Pin<&mut Self>) {
        self.request_review();
    }

    fn open(mut self: Pin<&mut Self>, id: RepoId, quant: Option<String>) {
        self.as_mut().close_repo();
        let state = &mut self.as_mut().rust_mut().get_mut().state;
        state.repo_generation += 1;
        let generation = state.repo_generation;
        let loading = json!({ "id": id.to_string(), "loading": true }).to_string();
        self.as_mut().set_repo(QString::from(&loading));
        self.as_mut().set_loading(true);
        self.send(Command::OpenRepo {
            generation,
            id,
            quant,
        });
    }

    /// Shows a loaded repo and picks the quant and image input to offer.
    fn show_repo(mut self: Pin<&mut Self>, repo: Repo, wanted: Option<String>, free: (u64, u64)) {
        let catalog = repo.catalog();
        let recommended = catalog.recommended(free.0, free.1).map(|q| q.label.clone());
        let quant = wanted
            .and_then(|w| catalog.quant(&w).map(|q| q.label.clone()))
            .or_else(|| recommended.clone())
            .unwrap_or_default();
        let projector = catalog
            .default_projector()
            .map(|p| p.label.clone())
            .unwrap_or_default();
        let json = repo_json(&repo, &catalog, recommended, free);
        self.as_mut().set_repo(QString::from(&json.to_string()));
        self.as_mut().set_quant(QString::from(&quant));
        self.as_mut().set_projector(QString::from(&projector));
        self.as_mut().set_loading(false);
        self.as_mut().rust_mut().get_mut().state.opened = Some(Opened { repo, catalog });
        self.request_review();
    }

    fn request_review(mut self: Pin<&mut Self>) {
        let request = self.as_ref().review_request();
        let state = &mut self.as_mut().rust_mut().get_mut().state;
        state.review_generation += 1;
        let generation = state.review_generation;
        match request {
            Some(request) => {
                self.as_mut().set_reviewing(true);
                self.send(Command::Review {
                    generation,
                    request,
                });
            }
            None => {
                self.as_mut().set_review(QString::from("{}"));
                self.as_mut().set_reviewing(false);
            }
        }
    }

    /// What to review: the chosen quant of an open, public repo.
    fn review_request(self: Pin<&Self>) -> Option<ReviewRequest> {
        let opened = self.rust().state.opened.as_ref()?;
        if opened.repo.gated {
            return None;
        }
        let quant = opened.catalog.quant(&self.quant().to_string())?.clone();
        let projector_label = self.projector().to_string();
        let projector = opened
            .catalog
            .projectors
            .iter()
            .find(|p| p.label == projector_label)
            .cloned();
        Some(ReviewRequest {
            repo: opened.repo.id.clone(),
            commit: opened.repo.commit.clone(),
            quant,
            projector,
            cache: CacheType::parse(&self.cache().to_string()).unwrap_or(CacheType::F16),
            parallel: u64::try_from(*self.parallel()).unwrap_or(1).max(1),
        })
    }

    fn send(&self, command: Command) {
        if let Some(commands) = &self.rust().commands {
            let _ = commands.send(command);
        }
    }
}

impl cxx_qt::Initialize for qobject::HubBrowser {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        // A different cache type or parallel count changes the estimate.
        self.as_mut()
            .on_cache_changed(|b| b.request_review())
            .release();
        self.as_mut()
            .on_parallel_changed(|b| b.request_review())
            .release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
    }
}

fn worker(qt_thread: CxxQtThread<qobject::HubBrowser>, mut commands: UnboundedReceiver<Command>) {
    let fail = |message: String| {
        let results = json!({ "error": message }).to_string();
        let _ = qt_thread.queue(move |mut b| b.as_mut().set_results(QString::from(&results)));
    };
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return fail("Cannot start background work".into());
    };
    let hub = match Hub::new() {
        Ok(hub) => hub,
        Err(e) => return fail(e.to_string()),
    };
    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = match ollama::resolve_host(&raw_host).and_then(Client::new) {
        Ok(client) => client,
        Err(e) => return fail(e.to_string()),
    };

    runtime.block_on(async {
        let mut search: Option<JoinHandle<()>> = None;
        let mut open: Option<JoinHandle<()>> = None;
        let mut review: Option<JoinHandle<()>> = None;
        // A newer request replaces the running one of its kind.
        let replace = |slot: &mut Option<JoinHandle<()>>, task: JoinHandle<()>| {
            if let Some(old) = slot.replace(task) {
                old.abort();
            }
        };
        while let Some(command) = commands.recv().await {
            let (hub, client, qt_thread) = (hub.clone(), client.clone(), qt_thread.clone());
            match command {
                Command::Search {
                    generation,
                    text,
                    cursor,
                } => replace(
                    &mut search,
                    tokio::spawn(run_search(hub, qt_thread, generation, text, cursor)),
                ),
                Command::OpenRepo {
                    generation,
                    id,
                    quant,
                } => replace(
                    &mut open,
                    tokio::spawn(run_open(hub, qt_thread, generation, id, quant)),
                ),
                Command::Review {
                    generation,
                    request,
                } => replace(
                    &mut review,
                    tokio::spawn(run_review(hub, client, qt_thread, generation, request)),
                ),
            }
        }
    });
}

async fn run_search(
    hub: Hub,
    qt_thread: CxxQtThread<qobject::HubBrowser>,
    generation: u64,
    text: String,
    cursor: Option<String>,
) {
    let appending = cursor.is_some();
    let answer = hub.search(&text, cursor.as_deref()).await;
    let _ = qt_thread.queue(move |mut b| {
        let state = &mut b.as_mut().rust_mut().get_mut().state;
        if state.search_generation != generation {
            return;
        }
        let results = match answer {
            Ok(SearchPage { repos, next }) => {
                if !appending {
                    state.repos.clear();
                }
                state.repos.extend(repos.iter().map(|r| {
                    json!({
                        "id": r.id.to_string(),
                        "downloads": r.downloads,
                        "likes": r.likes,
                        "updated": r.last_modified.get(..10).unwrap_or(""),
                        "gated": r.gated,
                    })
                }));
                state.next = next;
                json!({
                    "query": state.query,
                    "repos": state.repos,
                    "more": state.next.is_some(),
                })
            }
            // A failed "more" keeps what is shown.
            Err(e) => json!({
                "query": state.query,
                "repos": state.repos,
                "more": state.next.is_some(),
                "error": e.to_string(),
            }),
        };
        b.as_mut().set_results(QString::from(&results.to_string()));
        b.as_mut().set_searching(false);
    });
}

async fn run_open(
    hub: Hub,
    qt_thread: CxxQtThread<qobject::HubBrowser>,
    generation: u64,
    id: RepoId,
    quant: Option<String>,
) {
    let (answer, free) = tokio::join!(hub.repo(&id), hardware::free_now());
    let _ = qt_thread.queue(move |mut b| {
        if b.rust().state.repo_generation != generation {
            return;
        }
        match answer {
            Ok(repo) => b.show_repo(repo, quant, free),
            Err(e) => {
                let repo = json!({ "id": id.to_string(), "error": e.to_string() }).to_string();
                b.as_mut().set_repo(QString::from(&repo));
                b.as_mut().set_loading(false);
            }
        }
    });
}

async fn run_review(
    hub: Hub,
    client: Client,
    qt_thread: CxxQtThread<qobject::HubBrowser>,
    generation: u64,
    request: ReviewRequest,
) {
    let review = review(&hub, &client, &request).await.to_string();
    let _ = qt_thread.queue(move |mut b| {
        if b.rust().state.review_generation != generation {
            return;
        }
        b.as_mut().set_review(QString::from(&review));
        b.as_mut().set_reviewing(false);
    });
}

/// Reads the quant's header from the Hub and reviews it like a local file.
async fn review(hub: &Hub, client: &Client, request: &ReviewRequest) -> Value {
    let first = &request.quant.files[0];
    let file_name = first.path.rsplit('/').next().unwrap_or(&first.path);
    let projector_size = request.projector.as_ref().map_or(0, |p| p.file.size);
    let total_size = request.quant.size() + projector_size;
    let destination = destination(request);

    let header = match hub.read_header(&request.repo, &request.commit, first).await {
        Ok(header) => header,
        Err(HeaderError::TooLarge) => {
            return json!({
                "label": request.quant.label,
                "totalSize": total_size,
                "headerTooLarge": true,
                "notes": [HeaderError::TooLarge.to_string()],
                "destination": destination,
            });
        }
        Err(e) => {
            return json!({ "label": request.quant.label, "error": e.to_string() });
        }
    };
    let review = import::review_header(&header, file_name, client).await;
    let estimate = if review.info.is_projector {
        Value::Null
    } else {
        match estimate::check_gguf(
            Some(client),
            &request.quant.label,
            review.metadata.clone(),
            total_size,
            None,
            request.cache,
            request.parallel,
        )
        .await
        {
            Ok(check) => check_json(&check, request.cache, request.parallel, None),
            Err(e) => json!({ "error": e.to_string() }),
        }
    };
    review_json(request, &review, total_size, estimate, destination)
}

/// Where the files would go, what is left to fetch and the free space.
fn destination(request: &ReviewRequest) -> Value {
    let root = hub_settings::config_path()
        .and_then(|path| HubSettings::load(&path).ok())
        .unwrap_or_default()
        .download_dir();
    let Some(root) = root else {
        return Value::Null;
    };
    let mut files = request.quant.files.clone();
    files.extend(request.projector.iter().map(|p| p.file.clone()));
    let job = Download {
        repo: request.repo.clone(),
        commit: request.commit.clone(),
        files,
        root,
    };
    json!({
        "folder": display::path(&job.folder()),
        "remaining": job.remaining(),
        "free": job.free_space(),
    })
}

/// What the page shows for a quant. Sizes are bytes; QML formats them.
fn review_json(
    request: &ReviewRequest,
    review: &import::HeaderReview,
    total_size: u64,
    estimate: Value,
    destination: Value,
) -> Value {
    let info = &review.info;
    let support = match review.architecture_support {
        ArchSupport::Mentioned => "mentioned",
        ArchSupport::NotMentioned { .. } => "notMentioned",
        ArchSupport::Unknown => "unknown",
    };
    json!({
        "label": request.quant.label,
        "model": {
            "architecture": info.architecture,
            "title": info.name,
            "parameters": (info.parameter_count > 0).then(|| format_parameter_count(info.parameter_count)),
            "quant": info.file_type.map(|t| t.to_string()),
            "trainedContext": info.context_length,
            "chatTemplate": info.has_chat_template,
            "isProjector": info.is_projector,
        },
        "parts": request.quant.files.len(),
        "totalSize": total_size,
        "serverVersion": review.server_version,
        "support": support,
        "blockers": review.blockers,
        "warnings": review.warnings,
        "notes": review.notes,
        "estimate": estimate,
        "destination": destination,
    })
}

fn repo_json(
    repo: &Repo,
    catalog: &Catalog,
    recommended: Option<String>,
    (gpu_free, ram_free): (u64, u64),
) -> Value {
    let quants: Vec<Value> = catalog
        .quants
        .iter()
        .map(|q| {
            let fit = match rough_fit(q.size(), gpu_free, ram_free) {
                Fit::Gpu => "gpu",
                Fit::Spills(_) => "spills",
                Fit::DoesNotFit => "none",
            };
            json!({
                "label": q.label,
                "size": q.size(),
                "files": q.files.len(),
                "fit": fit,
            })
        })
        .collect();
    let projectors: Vec<Value> = catalog
        .projectors
        .iter()
        .map(|p| json!({ "label": p.label, "size": p.file.size }))
        .collect();
    json!({
        "id": repo.id.to_string(),
        // Ids are checked against the Hub's naming rules, so safe in a URL.
        "url": format!("{}/{}", huggingface::HUB_URL, repo.id),
        "commit": repo.commit,
        "gated": repo.gated,
        "quants": quants,
        "projectors": projectors,
        "recommended": recommended,
        "gpuFree": gpu_free,
    })
}
