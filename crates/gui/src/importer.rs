//! The "Import a model" page: reviews a GGUF file before it is imported.
//!
//! QML sets the inputs (the file, a name, a projector and the options);
//! every change asks the worker to plan the import again with
//! `import::plan`, which changes nothing. The worker keeps only the newest
//! request, so typing a name doesn't queue up a backlog of plans. The
//! review also estimates whether the model will fit, from the file's own
//! metadata.

use std::path::PathBuf;
use std::pin::Pin;

use armillary_core::arch_support::ArchSupport;
use armillary_core::estimate::{self, CacheType};
use armillary_core::import::{self, ImportOptions, ImportPlan, Method, plan::normalize_name};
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
        /// The server's KV cache type and parallel count, for the memory
        /// estimate. Set by QML.
        #[qproperty(QString, cache)]
        #[qproperty(i32, parallel)]
        type Importer = super::ImporterRust;

        /// Reviews a model file (a local path); an empty path clears the
        /// page. A new file starts with the suggested name and no projector.
        #[qinvokable]
        fn choose(self: Pin<&mut Self>, path: &QString);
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
    }

    impl cxx_qt::Threading for Importer {}
    impl cxx_qt::Initialize for Importer {}
}

pub struct ImporterRust {
    review: QString,
    busy: bool,
    cache: QString,
    parallel: i32,
    inputs: Inputs,
    requests: Option<UnboundedSender<Inputs>>,
}

impl Default for ImporterRust {
    fn default() -> Self {
        ImporterRust {
            review: QString::from("{}"),
            busy: false,
            cache: QString::from("f16"),
            parallel: 1,
            inputs: Inputs::default(),
            requests: None,
        }
    }
}

/// Everything the review depends on.
#[derive(Clone, Default)]
struct Inputs {
    path: Option<PathBuf>,
    name: Option<String>,
    projector: Option<PathBuf>,
    replace: bool,
    hardlinks: bool,
    cache: Option<CacheType>,
    parallel: u64,
}

fn non_empty(text: &QString) -> Option<String> {
    let text = text.to_string();
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

impl qobject::Importer {
    pub fn choose(mut self: Pin<&mut Self>, path: &QString) {
        let path = non_empty(path).map(PathBuf::from);
        let inputs = &mut self.as_mut().rust_mut().get_mut().inputs;
        *inputs = Inputs {
            path,
            hardlinks: inputs.hardlinks,
            ..Inputs::default()
        };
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

    fn request(mut self: Pin<&mut Self>) {
        let mut inputs = self.rust().inputs.clone();
        inputs.cache = CacheType::parse(&self.cache().to_string());
        inputs.parallel = u64::try_from(*self.parallel()).unwrap_or(1).max(1);
        if inputs.path.is_none() {
            self.as_mut().set_review(QString::from("{}"));
        }
        if let Some(requests) = &self.rust().requests
            && requests.send(inputs).is_ok()
        {
            self.as_mut().set_busy(true);
        }
    }
}

impl cxx_qt::Initialize for qobject::Importer {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().requests = Some(sender);
        // A different cache type or parallel count changes the estimate.
        self.as_mut().on_cache_changed(|i| i.request()).release();
        self.as_mut().on_parallel_changed(|i| i.request()).release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
    }
}

fn worker(qt_thread: CxxQtThread<qobject::Importer>, mut requests: UnboundedReceiver<Inputs>) {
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
        while let Some(mut inputs) = requests.recv().await {
            // Only the newest inputs matter.
            while let Ok(newer) = requests.try_recv() {
                inputs = newer;
            }
            let review = match &inputs.path {
                None => "{}".to_owned(),
                Some(path) => review(&client, path, &inputs).await.to_string(),
            };
            let more_waiting = !requests.is_empty();
            // Inputs cleared meanwhile already emptied the page; don't
            // bring back a review of the old file.
            if !more_waiting && !publish(review, false) {
                return; // The QML object is gone.
            }
        }
    });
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
