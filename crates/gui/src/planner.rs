//! The memory estimate on the "Tune a model" page: estimates memory for
//! an installed model at the context, cache type and parallel count the
//! user picks.
//!
//! QML sets the inputs; every change asks the worker for a new estimate.
//! The worker keeps only the newest request, so dragging the slider does
//! not queue up a backlog of stale ones.

use std::pin::Pin;

use armillary_core::estimate::{self, CacheType, Check, Fit, Settings};
use armillary_core::ollama::{self, Client};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// Installed model names as a JSON array.
        #[qproperty(QString, models)]
        /// Inputs, set by QML. A context of 0 means Ollama's default.
        #[qproperty(QString, model)]
        #[qproperty(i32, context)]
        #[qproperty(QString, cache)]
        #[qproperty(i32, parallel)]
        /// The latest estimate as JSON; see `check_json`.
        #[qproperty(QString, result)]
        #[qproperty(bool, busy)]
        type Planner = super::PlannerRust;

        /// Re-reads the installed models and estimates again, for when
        /// models were added or loaded elsewhere.
        #[qinvokable]
        fn reload(self: Pin<&mut Self>);
    }

    impl cxx_qt::Threading for Planner {}
    impl cxx_qt::Initialize for Planner {}
}

pub struct PlannerRust {
    models: QString,
    model: QString,
    context: i32,
    cache: QString,
    parallel: i32,
    result: QString,
    busy: bool,
    requests: Option<UnboundedSender<Request>>,
}

impl Default for PlannerRust {
    fn default() -> Self {
        PlannerRust {
            models: QString::from("[]"),
            model: QString::default(),
            context: 0,
            cache: QString::from("f16"),
            parallel: 1,
            result: QString::from("{}"),
            busy: false,
            requests: None,
        }
    }
}

#[derive(Clone)]
struct Request {
    reload_models: bool,
    model: String,
    context: Option<u64>,
    cache: CacheType,
    parallel: u64,
}

impl qobject::Planner {
    fn request(mut self: Pin<&mut Self>, reload_models: bool) {
        let request = Request {
            reload_models,
            model: self.model().to_string(),
            context: u64::try_from(*self.context()).ok().filter(|&c| c > 0),
            cache: CacheType::parse(&self.cache().to_string()).unwrap_or(CacheType::F16),
            parallel: u64::try_from(*self.parallel()).unwrap_or(1).max(1),
        };
        if let Some(requests) = &self.rust().requests
            && requests.send(request).is_ok()
        {
            self.as_mut().set_busy(true);
        }
    }

    pub fn reload(self: Pin<&mut Self>) {
        self.request(true);
    }
}

impl cxx_qt::Initialize for qobject::Planner {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().requests = Some(sender);
        self.as_mut()
            .on_model_changed(|p| p.request(false))
            .release();
        self.as_mut()
            .on_context_changed(|p| p.request(false))
            .release();
        self.as_mut()
            .on_cache_changed(|p| p.request(false))
            .release();
        self.as_mut()
            .on_parallel_changed(|p| p.request(false))
            .release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
        self.request(true);
    }
}

fn worker(qt_thread: CxxQtThread<qobject::Planner>, mut requests: UnboundedReceiver<Request>) {
    let publish = |models: Option<String>, result: String, busy: bool| {
        qt_thread
            .queue(move |mut planner| {
                if let Some(models) = models {
                    planner.as_mut().set_models(QString::from(&models));
                }
                planner.as_mut().set_result(QString::from(&result));
                planner.as_mut().set_busy(busy);
            })
            .is_ok()
    };
    let fail = |message: String| json!({ "error": message }).to_string();
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        publish(None, fail("Cannot start background work".into()), false);
        return;
    };
    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = match ollama::resolve_host(&raw_host).and_then(Client::new) {
        Ok(client) => client,
        Err(e) => {
            publish(None, fail(e.to_string()), false);
            return;
        }
    };

    runtime.block_on(async {
        while let Some(mut request) = requests.recv().await {
            // Only the newest request matters, but keep a reload asked
            // for by any of the skipped ones.
            while let Ok(newer) = requests.try_recv() {
                let reload = request.reload_models || newer.reload_models;
                request = Request {
                    reload_models: reload,
                    ..newer
                };
            }
            let models = if request.reload_models {
                match client.local_models().await {
                    Ok(list) => {
                        Some(json!(list.iter().map(|m| &m.name).collect::<Vec<_>>()).to_string())
                    }
                    Err(e) => {
                        if !publish(None, fail(e.to_string()), false) {
                            return;
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            let result = if request.model.is_empty() {
                "{}".to_owned()
            } else {
                match estimate::check(
                    &client,
                    &request.model,
                    request.context,
                    request.cache,
                    request.parallel,
                )
                .await
                {
                    Ok(check) => {
                        check_json(&check, request.cache, request.parallel, request.context)
                            .to_string()
                    }
                    Err(e) => fail(e.to_string()),
                }
            };
            let more_waiting = !requests.is_empty();
            if !publish(models, result, more_waiting) {
                return; // The QML object is gone.
            }
        }
    });
}

/// The estimate as the page's memory panel reads it. `requested` is the
/// context asked for, if any. Byte counts are numbers; QML formats them.
pub(crate) fn check_json(
    check: &Check,
    cache: CacheType,
    parallel: u64,
    requested: Option<u64>,
) -> Value {
    let e = &check.estimate;
    let settings = Settings {
        num_ctx: e.context,
        cache_type: cache,
        parallel,
    };
    // KV cache under other settings, for the hints next to each control.
    let kv_with = |s: Settings| {
        check
            .estimate_with(s)
            .ok()
            .map(|other| other.kv_cache + other.recurrent_state)
    };
    let doubled = (e.context < e.trained_context).then(|| {
        kv_with(Settings {
            num_ctx: e.context * 2,
            ..settings
        })
    });
    let halved = (e.context > 2048).then(|| {
        kv_with(Settings {
            num_ctx: e.context / 2,
            ..settings
        })
    });
    let by_cache: Value = CacheType::ALL
        .iter()
        .map(|&t| {
            (
                t.name().to_owned(),
                json!(kv_with(Settings {
                    cache_type: t,
                    ..settings
                })),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into();
    let (fit, spill) = match check.fit {
        Fit::Gpu => ("gpu", 0),
        Fit::Spills(bytes) => ("spills", bytes),
        Fit::DoesNotFit => ("none", 0),
    };
    json!({
        "model": check.model,
        "architecture": check.architecture,
        "weights": e.weights,
        "kvCache": e.kv_cache,
        "recurrentState": e.recurrent_state,
        "compute": e.compute_allowance,
        "total": e.total(),
        "context": e.context,
        "trainedContext": e.trained_context,
        "requestedContext": requested,
        "modelfileContext": check.modelfile_context,
        "serverDefaultContext": check.server_default_context,
        "layers": {
            "full": e.layers.full_attention,
            "sliding": e.layers.sliding_window,
            "recurrent": e.layers.recurrent,
            "shared": e.layers.shared,
            "window": e.layers.window,
        },
        "gpu": check.gpu.as_ref().map(|g| json!({ "name": g.name, "total": g.total, "used": g.used })),
        "gpuForModels": check.gpu_for_models,
        "headroom": estimate::HEADROOM,
        "ramAvailable": check.ram_available,
        "fit": fit,
        "spill": spill,
        "loaded": check.loaded.as_ref().map(|m| json!({ "context": m.context_length, "size": m.size, "sizeVram": m.size_vram })),
        "ollamaUndercounts": check.ollama_undercounts(),
        "hints": {
            "doubled": doubled.flatten(),
            "halved": halved.flatten(),
            "byCache": by_cache,
        },
    })
}
