//! The Models page: what the answering server has installed, grouped by
//! shared weights, and deleting a model after saying what that frees.
//!
//! QML asks; a worker thread talks to Ollama and publishes JSON. Requests
//! are handled one at a time, in order, so a delete always finishes
//! before the list that follows it is read.

use std::pin::Pin;

use armillary_core::models::{self, Library, PlanError};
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
        /// `{where, groups: [[model, ...], ...]}` or `{error}`; see
        /// `library_json`. The first model of a group is the one the
        /// others share weights with.
        #[qproperty(QString, library)]
        #[qproperty(bool, loading)]
        /// What deleting a model would do: `{name, lines}` or
        /// `{name, error}`; `{}` while none is asked for.
        #[qproperty(QString, plan)]
        #[qproperty(bool, planning)]
        /// The model being deleted, or empty.
        #[qproperty(QString, deleting)]
        /// The last delete: `{name, state: "done" | "failed", message?}`.
        #[qproperty(QString, result)]
        type ModelLibrary = super::ModelLibraryRust;

        /// Reads the installed models again.
        #[qinvokable]
        fn reload(self: Pin<&mut Self>);

        /// Works out what deleting `name` would do, for the confirmation.
        #[qinvokable]
        #[cxx_name = "planDelete"]
        fn plan_delete(self: Pin<&mut Self>, name: &QString);

        /// Deletes `name`, unloading it first if it is in memory.
        #[qinvokable]
        #[cxx_name = "deleteModel"]
        fn delete_model(self: Pin<&mut Self>, name: &QString);
    }

    impl cxx_qt::Threading for ModelLibrary {}
    impl cxx_qt::Initialize for ModelLibrary {}
}

pub struct ModelLibraryRust {
    library: QString,
    loading: bool,
    plan: QString,
    planning: bool,
    deleting: QString,
    result: QString,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for ModelLibraryRust {
    fn default() -> Self {
        ModelLibraryRust {
            library: QString::from("{}"),
            loading: false,
            plan: QString::from("{}"),
            planning: false,
            deleting: QString::default(),
            result: QString::from("{}"),
            commands: None,
        }
    }
}

/// A change to publish on the Qt thread.
type Update = Box<dyn FnOnce(Pin<&mut qobject::ModelLibrary>) + Send>;

enum Command {
    Reload,
    Plan(String),
    Delete(String),
}

impl qobject::ModelLibrary {
    fn send(&self, command: Command) -> bool {
        self.rust()
            .commands
            .as_ref()
            .is_some_and(|c| c.send(command).is_ok())
    }

    pub fn reload(mut self: Pin<&mut Self>) {
        if self.send(Command::Reload) {
            self.as_mut().set_loading(true);
        }
    }

    pub fn plan_delete(mut self: Pin<&mut Self>, name: &QString) {
        self.as_mut().set_plan(QString::from("{}"));
        if self.send(Command::Plan(name.to_string())) {
            self.as_mut().set_planning(true);
        }
    }

    pub fn delete_model(mut self: Pin<&mut Self>, name: &QString) {
        // One delete at a time; the page disables the buttons meanwhile.
        if !self.deleting().is_empty() {
            return;
        }
        if self.send(Command::Delete(name.to_string())) {
            self.as_mut().set_deleting(name.clone());
        }
    }
}

impl cxx_qt::Initialize for qobject::ModelLibrary {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
        self.reload();
    }
}

fn worker(qt_thread: CxxQtThread<qobject::ModelLibrary>, mut commands: UnboundedReceiver<Command>) {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return;
    };
    let queue = |f: Update| qt_thread.queue(f).is_ok();

    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = ollama::resolve_host(&raw_host).and_then(Client::new);

    runtime.block_on(async {
        while let Some(command) = commands.recv().await {
            let client = match &client {
                Ok(client) => client,
                Err(e) => {
                    let error = json!({ "error": e.to_string() }).to_string();
                    let sent = queue(Box::new(move |mut l| {
                        l.as_mut().set_library(QString::from(&error));
                        l.as_mut().set_loading(false);
                        l.as_mut().set_planning(false);
                        l.as_mut().set_deleting(QString::default());
                    }));
                    if !sent {
                        return;
                    }
                    continue;
                }
            };
            let sent = match command {
                Command::Reload => {
                    let json = library_json(models::library(client).await);
                    queue(Box::new(move |mut l| {
                        l.as_mut().set_library(QString::from(&json));
                        l.as_mut().set_loading(false);
                    }))
                }
                Command::Plan(name) => {
                    let plan = match models::plan_delete(client, &name).await {
                        Ok(plan) => json!({ "name": plan.name, "lines": plan.describe() }),
                        Err(PlanError::NotInstalled(_)) => json!({
                            "name": name,
                            "error": format!("{name} is no longer installed."),
                        }),
                        Err(e) => json!({ "name": name, "error": e.to_string() }),
                    }
                    .to_string();
                    queue(Box::new(move |mut l| {
                        l.as_mut().set_plan(QString::from(&plan));
                        l.as_mut().set_planning(false);
                    }))
                }
                Command::Delete(name) => {
                    let result = match models::delete(client, &name).await {
                        Ok(()) => json!({ "name": name, "state": "done" }),
                        Err(e) => {
                            json!({ "name": name, "state": "failed", "message": e.to_string() })
                        }
                    }
                    .to_string();
                    let json = library_json(models::library(client).await);
                    queue(Box::new(move |mut l| {
                        l.as_mut().set_library(QString::from(&json));
                        l.as_mut().set_deleting(QString::default());
                        l.as_mut().set_result(QString::from(&result));
                    }))
                }
            };
            if !sent {
                return;
            }
        }
    });
}

fn library_json(library: Result<Library, ollama::OllamaError>) -> String {
    let library = match library {
        Ok(library) => library,
        Err(e) => return json!({ "error": e.to_string() }).to_string(),
    };
    let owner = models::describe_owner(&library.owner);
    let place = match &library.store {
        Some(store) => format!(
            "Models of {owner}, in {}",
            armillary_core::display::path(store)
        ),
        None => format!("Models of {owner} at {}", library.server_url),
    };
    let groups: Vec<Vec<Value>> = library
        .groups
        .iter()
        .map(|group| {
            group
                .models
                .iter()
                .map(|m| {
                    let d = &m.details;
                    let kind: Vec<&str> =
                        [d.parameter_size.as_str(), d.quantization_level.as_str()]
                            .into_iter()
                            .filter(|s| !s.is_empty())
                            .collect();
                    json!({
                        "name": m.name,
                        "kind": kind.join(" · "),
                        "size": m.size,
                        "date": m.modified_at.get(..10).unwrap_or(""),
                        "loaded": m.loaded,
                    })
                })
                .collect()
        })
        .collect();
    json!({ "where": place, "groups": groups }).to_string()
}
