//! The parameter editor: shows a model's settings, previews the
//! Modelfile as you edit, and saves the result as a variant.
//!
//! Loading and saving talk to Ollama on a worker thread. Previewing and
//! validating are pure and fast, so they run directly when QML asks.

use std::pin::Pin;

use armillary_core::import::plan::normalize_name;
use armillary_core::ollama::{self, Client, ModelShow};
use armillary_core::tune::{self, Kind, Parts, SPECS, Settings};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Map, Value, json};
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
        /// The model being edited; setting it loads its settings.
        #[qproperty(QString, model)]
        /// Its settings and the parameter specs, as JSON; see `info_json`.
        #[qproperty(QString, info)]
        /// Progress of loading or saving, as JSON: `{state, message, ...}`.
        #[qproperty(QString, status)]
        type Tuner = super::TunerRust;

        /// Validates edits and renders the Modelfile they make. `edits` is
        /// `{"params": {name: value or null}, "system": "..."}`; returns
        /// `{"modelfile", "errors": {name: message}, "nameError", "nameExists"}`.
        #[qinvokable]
        fn preview(self: &Self, edits: &QString, name: &QString) -> QString;

        /// Creates the variant `name`; `overwrite` allows replacing an
        /// existing model, `verify` loads it once afterwards.
        #[qinvokable]
        fn save(
            self: Pin<&mut Self>,
            edits: &QString,
            name: &QString,
            overwrite: bool,
            verify: bool,
        );
    }

    impl cxx_qt::Threading for Tuner {}
    impl cxx_qt::Initialize for Tuner {}
}

pub struct TunerRust {
    model: QString,
    info: QString,
    status: QString,
    /// The loaded model's blobs, kept for previews and saving.
    loaded: Option<Loaded>,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for TunerRust {
    fn default() -> Self {
        TunerRust {
            model: QString::default(),
            info: QString::from("{}"),
            status: QString::from(r#"{"state":"idle"}"#),
            loaded: None,
            commands: None,
        }
    }
}

/// What the Qt side keeps about the loaded model.
#[derive(Clone)]
struct Loaded {
    show: ModelShow,
    parts: Result<Parts, String>,
    installed: Vec<String>,
}

enum Command {
    Load(String),
    Save {
        show: Box<ModelShow>,
        name: String,
        parameters: Map<String, Value>,
        system: String,
        verify: bool,
    },
}

impl qobject::Tuner {
    fn send(&self, command: Command) {
        if let Some(commands) = &self.rust().commands {
            let _ = commands.send(command);
        }
    }

    pub fn preview(&self, edits: &QString, name: &QString) -> QString {
        let Some(loaded) = &self.rust().loaded else {
            return QString::from("{}");
        };
        let (params, system) = parse_edits(&edits.to_string());
        let mut errors = Map::new();
        let clean = match tune::validate(&params) {
            Ok(mut clean) => {
                tune::keep_unlisted(&mut clean, &Settings::from_show(&loaded.show));
                clean
            }
            Err(list) => {
                for (name, message) in list {
                    errors.insert(name, message.into());
                }
                Map::new()
            }
        };
        let modelfile = match &loaded.parts {
            Ok(parts) => tune::render_modelfile(parts, &clean, &system),
            Err(e) => format!("# {e}"),
        };
        let (name_error, name_exists) = match normalize_name(name.to_string().trim()) {
            Ok(full) => (None, loaded.installed.contains(&full)),
            Err(e) => (Some(e), false),
        };
        let out = json!({
            "modelfile": modelfile,
            "errors": errors,
            "nameError": name_error,
            "nameExists": name_exists,
        });
        QString::from(&out.to_string())
    }

    pub fn save(
        mut self: Pin<&mut Self>,
        edits: &QString,
        name: &QString,
        overwrite: bool,
        verify: bool,
    ) {
        let fail = |message: String| {
            QString::from(&json!({ "state": "error", "message": message }).to_string())
        };
        let Some(loaded) = self.rust().loaded.clone() else {
            return;
        };
        let name = match normalize_name(name.to_string().trim()) {
            Ok(name) => name,
            Err(e) => return self.as_mut().set_status(fail(e)),
        };
        if loaded.installed.contains(&name) && !overwrite {
            return self
                .as_mut()
                .set_status(fail(format!("{name} already exists")));
        }
        let (params, system) = parse_edits(&edits.to_string());
        let parameters = match tune::validate(&params) {
            Ok(mut clean) => {
                tune::keep_unlisted(&mut clean, &Settings::from_show(&loaded.show));
                clean
            }
            Err(_) => {
                return self
                    .as_mut()
                    .set_status(fail("Fix the highlighted values first".into()));
            }
        };
        self.as_mut().set_status(QString::from(
            &json!({ "state": "saving", "message": "Creating the variant…" }).to_string(),
        ));
        self.send(Command::Save {
            show: Box::new(loaded.show),
            name,
            parameters,
            system,
            verify,
        });
    }
}

impl cxx_qt::Initialize for qobject::Tuner {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        self.as_mut()
            .on_model_changed(|mut tuner| {
                let model = tuner.model().to_string();
                tuner.as_mut().rust_mut().get_mut().loaded = None;
                tuner.as_mut().set_info(QString::from("{}"));
                if !model.is_empty() {
                    tuner.as_mut().set_status(QString::from(
                        r#"{"state":"loading","message":"Reading the model's settings…"}"#,
                    ));
                    tuner.send(Command::Load(model));
                }
            })
            .release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
    }
}

fn parse_edits(edits: &str) -> (Map<String, Value>, String) {
    let value: Value = serde_json::from_str(edits).unwrap_or_default();
    let params = value
        .get("params")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let system = value
        .get("system")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    (params, system)
}

fn worker(qt_thread: CxxQtThread<qobject::Tuner>, mut commands: UnboundedReceiver<Command>) {
    let status = |value: Value| {
        let text = value.to_string();
        qt_thread
            .queue(move |mut tuner| tuner.as_mut().set_status(QString::from(&text)))
            .is_ok()
    };
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        status(json!({ "state": "error", "message": "Cannot start background work" }));
        return;
    };
    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = match ollama::resolve_host(&raw_host).and_then(Client::new) {
        Ok(client) => client,
        Err(e) => {
            status(json!({ "state": "error", "message": e.to_string() }));
            return;
        }
    };

    runtime.block_on(async {
        while let Some(command) = commands.recv().await {
            let alive = match command {
                Command::Load(model) => load(&client, &qt_thread, &model).await,
                Command::Save {
                    show,
                    name,
                    parameters,
                    system,
                    verify,
                } => {
                    save(
                        &client, &qt_thread, &show, &name, parameters, &system, verify,
                    )
                    .await
                }
            };
            if !alive {
                return; // The QML object is gone.
            }
        }
    });
}

async fn load(client: &Client, qt_thread: &CxxQtThread<qobject::Tuner>, model: &str) -> bool {
    let result = tokio::try_join!(client.show(model), client.local_models());
    let model = model.to_owned();
    match result {
        Ok((show, installed)) => {
            let loaded = Loaded {
                parts: tune::parts(&show.modelfile),
                installed: installed.into_iter().map(|m| m.name).collect(),
                show,
            };
            let info = info_json(&model, &loaded).to_string();
            qt_thread
                .queue(move |mut tuner| {
                    // Ignore a slow answer for a model no longer selected.
                    if tuner.model().to_string() != model {
                        return;
                    }
                    tuner.as_mut().rust_mut().get_mut().loaded = Some(loaded);
                    tuner.as_mut().set_info(QString::from(&info));
                    tuner
                        .as_mut()
                        .set_status(QString::from(r#"{"state":"idle"}"#));
                })
                .is_ok()
        }
        Err(e) => {
            let text = json!({ "state": "error", "message": e.to_string() }).to_string();
            qt_thread
                .queue(move |mut tuner| tuner.as_mut().set_status(QString::from(&text)))
                .is_ok()
        }
    }
}

async fn save(
    client: &Client,
    qt_thread: &CxxQtThread<qobject::Tuner>,
    show: &ModelShow,
    name: &str,
    parameters: Map<String, Value>,
    system: &str,
    verify: bool,
) -> bool {
    let send = |value: Value| {
        let text = value.to_string();
        qt_thread
            .queue(move |mut tuner| tuner.as_mut().set_status(QString::from(&text)))
            .is_ok()
    };
    let template_change = match tune::save(client, show, name, parameters, system, |_| {}).await {
        Ok(change) => change,
        Err(e) => return send(json!({ "state": "error", "message": e.to_string() })),
    };
    let template_note = template_change.map(|c| {
        format!(
            "The variant uses {}; the original uses {}. Ollama picks the prompt format when a model is created, and yours is newer than when the original was imported.",
            tune::describe_template_source(&c.variant),
            tune::describe_template_source(&c.original)
        )
    });

    let mut verified = Value::Null;
    if verify {
        if !send(
            json!({ "state": "verifying", "message": format!("Loading {name} once to check it runs…") }),
        ) {
            return false;
        }
        verified = match client.load_and_unload(name).await {
            Ok(()) => json!({ "ok": true }),
            Err(e) => json!({ "ok": false, "message": e.to_string() }),
        };
    }
    // Refresh the installed list so the name check sees the new model.
    let installed: Vec<String> = client
        .local_models()
        .await
        .map(|list| list.into_iter().map(|m| m.name).collect())
        .unwrap_or_default();
    let done = json!({
        "state": "done",
        "message": format!("Saved {name}."),
        "name": name,
        "templateNote": template_note,
        "verified": verified,
    })
    .to_string();
    qt_thread
        .queue(move |mut tuner| {
            if let Some(loaded) = &mut tuner.as_mut().rust_mut().get_mut().loaded
                && !installed.is_empty()
            {
                loaded.installed = installed;
            }
            tuner.as_mut().set_status(QString::from(&done));
        })
        .is_ok()
}

/// Everything the page needs to draw the form.
fn info_json(model: &str, loaded: &Loaded) -> Value {
    let settings = Settings::from_show(&loaded.show);
    let specs: Vec<Value> = SPECS
        .iter()
        .map(|spec| {
            let (kind, min, max) = match spec.kind {
                Kind::Int { min, max } => ("int", json!(min), json!(max)),
                Kind::Float { min, max } => ("float", json!(min), json!(max)),
                Kind::Texts => ("texts", Value::Null, Value::Null),
            };
            let default = settings.default_for(spec);
            json!({
                "name": spec.name,
                "label": spec.label,
                "kind": kind,
                "min": min,
                "max": max,
                "advanced": spec.advanced,
                "help": spec.help,
                "value": settings.parameters.get(spec.name),
                "default": default.as_ref().map(|(v, _)| v),
                "defaultSource": default.map(|(_, source)| source),
            })
        })
        .collect();
    // Parameters the model sets that the editor doesn't offer are kept.
    let other: Map<String, Value> = settings
        .parameters
        .iter()
        .filter(|(name, _)| tune::spec(name).is_none())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    json!({
        "model": model,
        "specs": specs,
        "otherParams": other,
        "system": settings.system,
        "template": loaded.show.template,
        "templateSource": tune::describe_template_source(&loaded.show.template_source),
        "rebuildable": loaded.parts.is_ok(),
        "rebuildError": loaded.parts.as_ref().err(),
    })
}
