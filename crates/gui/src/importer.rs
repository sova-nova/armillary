//! The "Import a model" page: reviews a GGUF file, then imports it.
//!
//! QML sets the inputs (the file, a name, a projector and the options);
//! every change asks the worker to plan the import again with
//! `import::plan`, which changes nothing. The worker keeps only the newest
//! request, so typing a name doesn't queue up a backlog of plans. The
//! review also estimates whether the model will fit, from the file's own
//! metadata.
//!
//! Importing runs on the same worker, so it carries on while the page is
//! closed. Cancelling drops the import, which `import::execute` allows
//! until Ollama starts creating the model.

use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use armillary_core::arch_support::ArchSupport;
use armillary_core::estimate::{self, CacheType};
use armillary_core::import::{
    self, Done, Event, ImportOptions, ImportPlan, Method, Verification, plan::normalize_name,
};
use armillary_core::model_info::format_parameter_count;
use armillary_core::ollama::{self, Client};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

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
        /// The review of the chosen file as JSON, see `review_json`; `{}`
        /// when no file is chosen.
        #[qproperty(QString, review)]
        /// A review is being worked out.
        #[qproperty(bool, busy)]
        /// The import: `{}` before one starts, then
        /// `{state: "importing", stage, file, done, total, cancellable,
        /// name}`, and finally `{state: "done", name, verification,
        /// message, copied, deleted}`, `{state: "error", message}` or
        /// `{state: "cancelled"}`.
        #[qproperty(QString, progress)]
        #[qproperty(bool, importing)]
        /// The server's KV cache type and parallel count, for the memory
        /// estimate. Set by QML.
        #[qproperty(QString, cache)]
        #[qproperty(i32, parallel)]
        type Importer = super::ImporterRust;

        /// Reviews a model file (a local path); an empty path clears the
        /// page. A new file starts with the suggested name and no projector.
        #[qinvokable]
        fn choose(self: Pin<&mut Self>, path: &QString);
        /// Reviews a model just downloaded from Hugging Face, with its
        /// image input (empty for none). Offers to delete the download
        /// once it is imported.
        #[qinvokable]
        fn choose_downloaded(self: Pin<&mut Self>, path: &QString, projector: &QString);
        /// Delete a downloaded model's files after importing it.
        #[qinvokable]
        fn set_delete_after(self: Pin<&mut Self>, enabled: bool);
        /// The name to import as; empty means the suggested one.
        #[qinvokable]
        fn set_name(self: Pin<&mut Self>, name: &QString);
        /// A vision projector (mmproj) to import with the model; empty
        /// means none.
        #[qinvokable]
        fn set_projector(self: Pin<&mut Self>, path: &QString);
        /// Replace a model that has the same name.
        #[qinvokable]
        fn set_replace(self: Pin<&mut Self>, replace: bool);
        /// Allow hardlinks when reflinks are not available.
        #[qinvokable]
        fn set_hardlinks(self: Pin<&mut Self>, allow: bool);
        /// Reviews again, for when the server or its models changed.
        #[qinvokable]
        fn refresh(self: Pin<&mut Self>);
        /// Imports the reviewed file. `verify` loads it once afterwards.
        #[qinvokable]
        fn start_import(self: Pin<&mut Self>, verify: bool);
        /// Stops the import, if it hasn't reached the create step.
        #[qinvokable]
        fn cancel(self: Pin<&mut Self>);
    }

    impl cxx_qt::Threading for Importer {}
    impl cxx_qt::Initialize for Importer {}
}

pub struct ImporterRust {
    review: QString,
    busy: bool,
    progress: QString,
    importing: bool,
    cache: QString,
    parallel: i32,
    inputs: Inputs,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for ImporterRust {
    fn default() -> Self {
        ImporterRust {
            review: QString::from("{}"),
            busy: false,
            progress: QString::from("{}"),
            importing: false,
            cache: QString::from("f16"),
            parallel: 1,
            inputs: Inputs::default(),
            commands: None,
        }
    }
}

enum Command {
    Review(Inputs),
    Import { inputs: Inputs, verify: bool },
    Cancel,
}

/// Everything the review depends on.
#[derive(Clone, Default)]
struct Inputs {
    path: Option<PathBuf>,
    name: Option<String>,
    projector: Option<PathBuf>,
    replace: bool,
    hardlinks: bool,
    /// The file came from a download in the Hugging Face tab.
    downloaded: bool,
    /// Delete the downloaded files after importing; `None` means the
    /// default, see [`delete_after`].
    delete_after: Option<bool>,
    cache: Option<CacheType>,
    parallel: u64,
}

/// Whether to delete a downloaded model once imported: as chosen, or by
/// default only when the import copies it, since then the download is a
/// second full copy. With a reflink or hardlink keeping it costs nothing.
fn delete_after(inputs: &Inputs, plan: &ImportPlan) -> bool {
    inputs.downloaded
        && inputs.delete_after.unwrap_or_else(|| {
            plan.files
                .iter()
                .any(|f| matches!(f.method, Method::Upload | Method::ReflinkOrUpload))
        })
}

fn non_empty(text: &QString) -> Option<String> {
    let text = text.to_string();
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

impl qobject::Importer {
    pub fn choose(mut self: Pin<&mut Self>, path: &QString) {
        if *self.importing() {
            return;
        }
        // A new file closes the last import's result.
        self.as_mut().set_progress(QString::from("{}"));
        let path = non_empty(path).map(PathBuf::from);
        let inputs = &mut self.as_mut().rust_mut().get_mut().inputs;
        *inputs = Inputs {
            path,
            hardlinks: inputs.hardlinks,
            ..Inputs::default()
        };
        self.request();
    }
    pub fn choose_downloaded(mut self: Pin<&mut Self>, path: &QString, projector: &QString) {
        if *self.importing() {
            return;
        }
        self.as_mut().set_progress(QString::from("{}"));
        let inputs = &mut self.as_mut().rust_mut().get_mut().inputs;
        *inputs = Inputs {
            path: non_empty(path).map(PathBuf::from),
            projector: non_empty(projector).map(PathBuf::from),
            downloaded: true,
            hardlinks: inputs.hardlinks,
            ..Inputs::default()
        };
        self.request();
    }
    pub fn set_delete_after(mut self: Pin<&mut Self>, enabled: bool) {
        self.as_mut().rust_mut().get_mut().inputs.delete_after = Some(enabled);
        self.request();
    }
    pub fn set_name(mut self: Pin<&mut Self>, name: &QString) {
        self.as_mut().rust_mut().get_mut().inputs.name = non_empty(name);
        self.request();
    }
    pub fn set_projector(mut self: Pin<&mut Self>, path: &QString) {
        self.as_mut().rust_mut().get_mut().inputs.projector = non_empty(path).map(PathBuf::from);
        self.request();
    }
    pub fn set_replace(mut self: Pin<&mut Self>, replace: bool) {
        self.as_mut().rust_mut().get_mut().inputs.replace = replace;
        self.request();
    }
    pub fn set_hardlinks(mut self: Pin<&mut Self>, allow: bool) {
        self.as_mut().rust_mut().get_mut().inputs.hardlinks = allow;
        self.request();
    }
    pub fn refresh(self: Pin<&mut Self>) {
        self.request();
    }
    pub fn start_import(mut self: Pin<&mut Self>, verify: bool) {
        if *self.importing() || self.rust().inputs.path.is_none() {
            return;
        }
        let inputs = self.as_ref().current_inputs();
        if let Some(commands) = &self.rust().commands
            && commands.send(Command::Import { inputs, verify }).is_ok()
        {
            self.as_mut().set_importing(true);
        }
    }
    pub fn cancel(self: Pin<&mut Self>) {
        if let Some(commands) = &self.rust().commands {
            let _ = commands.send(Command::Cancel);
        }
    }

    fn current_inputs(self: Pin<&Self>) -> Inputs {
        let mut inputs = self.rust().inputs.clone();
        inputs.cache = CacheType::parse(&self.cache().to_string());
        inputs.parallel = u64::try_from(*self.parallel()).unwrap_or(1).max(1);
        inputs
    }

    fn request(mut self: Pin<&mut Self>) {
        let inputs = self.as_ref().current_inputs();
        if inputs.path.is_none() {
            self.as_mut().set_review(QString::from("{}"));
        }
        if let Some(commands) = &self.rust().commands
            && commands.send(Command::Review(inputs)).is_ok()
        {
            self.as_mut().set_busy(true);
        }
    }
}

impl cxx_qt::Initialize for qobject::Importer {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        // A different cache type or parallel count changes the estimate.
        self.as_mut().on_cache_changed(|i| i.request()).release();
        self.as_mut().on_parallel_changed(|i| i.request()).release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
    }
}

fn worker(qt_thread: CxxQtThread<qobject::Importer>, mut commands: UnboundedReceiver<Command>) {
    let publish = |review: String, busy: bool| {
        qt_thread
            .queue(move |mut importer| {
                importer.as_mut().set_review(QString::from(&review));
                importer.as_mut().set_busy(busy);
            })
            .is_ok()
    };
    let fail = |message: String| json!({ "error": message }).to_string();
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        publish(fail("Cannot start background work".into()), false);
        return;
    };
    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = match ollama::resolve_host(&raw_host).and_then(Client::new) {
        Ok(client) => client,
        Err(e) => {
            publish(fail(e.to_string()), false);
            return;
        }
    };

    runtime.block_on(async {
        // A review asked for while importing waits until it is done.
        let mut pending: Option<Inputs> = None;
        loop {
            let command = match pending.take() {
                Some(inputs) => Command::Review(inputs),
                None => match commands.recv().await {
                    Some(command) => command,
                    None => return, // The QML object is gone.
                },
            };
            match command {
                Command::Review(mut inputs) => {
                    // Only the newest inputs matter, but an import or a
                    // cancel in between still counts.
                    let mut next = None;
                    while let Ok(newer) = commands.try_recv() {
                        match newer {
                            Command::Review(newer) => inputs = newer,
                            other => {
                                next = Some(other);
                                break;
                            }
                        }
                    }
                    let review = match &inputs.path {
                        None => "{}".to_owned(),
                        Some(path) => review(&client, path, &inputs).await.to_string(),
                    };
                    let more_waiting = !commands.is_empty() || next.is_some();
                    // Inputs cleared meanwhile already emptied the page;
                    // don't bring back a review of the old file.
                    if !more_waiting && !publish(review, false) {
                        return;
                    }
                    // A cancel that arrived here has nothing to stop.
                    if let Some(Command::Import { inputs, verify }) = next
                        && !run_import(
                            &qt_thread,
                            &client,
                            &inputs,
                            verify,
                            &mut commands,
                            &mut pending,
                        )
                        .await
                    {
                        return;
                    }
                }
                Command::Import { inputs, verify } => {
                    if !run_import(
                        &qt_thread,
                        &client,
                        &inputs,
                        verify,
                        &mut commands,
                        &mut pending,
                    )
                    .await
                    {
                        return;
                    }
                }
                // Nothing to cancel.
                Command::Cancel => {}
            }
        }
    });
}

/// Imports what `inputs` describe, reporting progress, until it is done,
/// fails or is cancelled. Reviews asked for meanwhile end up in `pending`.
/// Returns false once the QML object is gone.
async fn run_import(
    qt_thread: &CxxQtThread<qobject::Importer>,
    client: &Client,
    inputs: &Inputs,
    verify: bool,
    commands: &mut UnboundedReceiver<Command>,
    pending: &mut Option<Inputs>,
) -> bool {
    let finish = |progress: Value| {
        // Once imported, the page starts over for the next file, keeping
        // the result on show.
        let reset = progress["state"] == "done";
        let text = progress.to_string();
        qt_thread
            .queue(move |mut importer| {
                if reset {
                    let hardlinks = importer.rust().inputs.hardlinks;
                    importer.as_mut().rust_mut().get_mut().inputs = Inputs {
                        hardlinks,
                        ..Inputs::default()
                    };
                    importer.as_mut().set_review(QString::from("{}"));
                }
                importer.as_mut().set_progress(QString::from(&text));
                importer.as_mut().set_importing(false);
            })
            .is_ok()
    };
    let Some(path) = &inputs.path else {
        return finish(json!({}));
    };
    let options = ImportOptions {
        name: inputs.name.clone(),
        mmproj: inputs.projector.clone(),
        allow_hardlink: inputs.hardlinks,
        force: inputs.replace,
        verify,
    };
    // Plan again: the server or the files may have changed since the
    // review. Warnings were already shown and accepted; blockers stop it.
    let plan = match import::plan(path, &options, client).await {
        Ok(plan) => plan,
        Err(e) => return finish(json!({ "state": "error", "message": e })),
    };
    if let Some(blocker) = plan.blockers.first() {
        return finish(json!({ "state": "error", "message": blocker }));
    }

    // Progress goes straight to the page; past the create step the
    // import can't be cancelled.
    let creating = Arc::new(AtomicBool::new(false));
    let report = {
        let qt_thread = qt_thread.clone();
        let creating = creating.clone();
        let name = plan.name.clone();
        move |event: Event| {
            let (stage, file, done, total) = match event {
                Event::Hashing { file, done, total } => ("hashing", file, done, total),
                Event::Placed { file, how } => {
                    let stage = match how {
                        Done::Uploaded => "uploaded",
                        _ => "placed",
                    };
                    (stage, file, 1, 1)
                }
                Event::Uploading { file, done, total } => ("uploading", file, done, total),
                Event::Creating(status) => {
                    creating.store(true, Ordering::Relaxed);
                    ("creating", status, 0, 0)
                }
                Event::Verifying => ("verifying", String::new(), 0, 0),
            };
            let progress = json!({
                "state": "importing",
                "name": name,
                "stage": stage,
                "file": file,
                "done": done,
                "total": total,
                "cancellable": !creating.load(Ordering::Relaxed),
            })
            .to_string();
            let _ = qt_thread.queue(move |mut importer| {
                importer.as_mut().set_progress(QString::from(&progress));
            });
        }
    };
    let run = import::execute(&plan, &options, client, &report);
    tokio::pin!(run);
    let outcome = loop {
        tokio::select! {
            outcome = &mut run => break Some(outcome),
            command = commands.recv() => match command {
                Some(Command::Cancel) if !creating.load(Ordering::Relaxed) => break None,
                Some(Command::Review(inputs)) => *pending = Some(inputs),
                Some(_) => {}
                None => return false,
            },
        }
    };
    let progress = match outcome {
        // Dropping the import cancels it.
        None => json!({ "state": "cancelled" }),
        Some(Err(e)) => json!({ "state": "error", "message": e }),
        Some(Ok(outcome)) => {
            // The page starts over, so a review of this file is stale.
            *pending = None;
            // Ollama has its own copy (or shares the data), so the
            // download can go. Kept if the model doesn't load, to look
            // into it.
            let loads = !matches!(outcome.verification, Verification::Failed(_));
            let deleted = (delete_after(inputs, &plan) && loads).then(|| {
                plan.files
                    .iter()
                    .filter(|f| std::fs::remove_file(&f.path).is_ok())
                    .map(|f| f.size)
                    .sum::<u64>()
            });
            let (verification, message) = match outcome.verification {
                Verification::Loaded => ("loaded", None),
                Verification::Skipped => ("skipped", None),
                Verification::Failed(why) => ("failed", Some(why)),
            };
            json!({
                "state": "done",
                "name": plan.name,
                "verification": verification,
                "message": message,
                "copied": outcome.copied_bytes,
                "deleted": deleted,
            })
        }
    };
    finish(progress)
}

/// Plans the import of `path`, and estimates its memory.
async fn review(client: &Client, path: &std::path::Path, inputs: &Inputs) -> Value {
    // A name that isn't valid is reported, and the plan uses the
    // suggested one meanwhile so the rest of the review still shows.
    let (name, name_error) = match &inputs.name {
        Some(name) => match normalize_name(name) {
            Ok(_) => (Some(name.clone()), None),
            Err(e) => (None, Some(e)),
        },
        None => (None, None),
    };
    let options = ImportOptions {
        name,
        mmproj: inputs.projector.clone(),
        allow_hardlink: inputs.hardlinks,
        force: inputs.replace,
        verify: true,
    };
    let plan = match import::plan(path, &options, client).await {
        Ok(plan) => plan,
        Err(e) => {
            return json!({
                "path": path.display().to_string(),
                "error": e,
            });
        }
    };
    let cache = inputs.cache.unwrap_or(CacheType::F16);
    let estimate = if plan.info.is_projector {
        Value::Null
    } else {
        let weights = plan.files.iter().map(|f| f.size).sum();
        match estimate::check_gguf(
            Some(client),
            &plan.name,
            plan.metadata.clone(),
            weights,
            None,
            cache,
            inputs.parallel,
        )
        .await
        {
            Ok(check) => check_json(&check, cache, inputs.parallel, None),
            Err(e) => json!({ "error": e.to_string() }),
        }
    };
    review_json(path, inputs, &plan, name_error, estimate)
}

fn method_name(method: Method) -> &'static str {
    match method {
        Method::Reflink => "reflink",
        Method::ReflinkOrUpload => "reflinkOrUpload",
        Method::Hardlink => "hardlink",
        Method::Upload => "upload",
    }
}

/// What the page shows. Sizes are bytes; QML formats them.
fn review_json(
    path: &std::path::Path,
    inputs: &Inputs,
    plan: &ImportPlan,
    name_error: Option<String>,
    estimate: Value,
) -> Value {
    let info = &plan.info;
    let support = match plan.architecture_support {
        ArchSupport::Mentioned => "mentioned",
        ArchSupport::NotMentioned { .. } => "notMentioned",
        ArchSupport::Unknown => "unknown",
    };
    let files: Vec<Value> = plan
        .files
        .iter()
        .map(|f| {
            json!({
                "name": f.file_name,
                "path": f.path.display().to_string(),
                "size": f.size,
                "projector": f.is_projector,
                "method": method_name(f.method),
                "methodText": f.method.describe(),
            })
        })
        .collect();
    let blockers_ok = plan.blockers.is_empty() && name_error.is_none();
    json!({
        "path": path.display().to_string(),
        "name": plan.name,
        "nameError": name_error,
        "nameTaken": plan.name_taken,
        "replace": inputs.replace,
        "hardlinks": inputs.hardlinks,
        "downloaded": inputs.downloaded,
        "deleteAfter": delete_after(inputs, plan),
        "projector": inputs.projector.as_ref().map(|p| p.display().to_string()),
        "projectorNearby": plan.projector_nearby.as_ref().map(|p| p.display().to_string()),
        "model": {
            "architecture": info.architecture,
            "title": info.name,
            "sizeLabel": info.size_label,
            "parameters": (info.parameter_count > 0).then(|| format_parameter_count(info.parameter_count)),
            "quant": info.file_type.map(|t| t.to_string()),
            "trainedContext": info.context_length,
            "chatTemplate": info.has_chat_template,
            "parts": info.split.map(|s| s.total),
            "isProjector": info.is_projector,
        },
        "files": files,
        "totalSize": plan.files.iter().map(|f| f.size).sum::<u64>(),
        "serverVersion": plan.server_version,
        "support": support,
        "space": plan.space.map(|(needed, free)| json!({ "needed": needed, "free": free })),
        "blockers": plan.blockers,
        "warnings": plan.warnings,
        "notes": plan.notes,
        "modelfile": plan.modelfile,
        "estimate": estimate,
        "canImport": blockers_ok,
    })
}
