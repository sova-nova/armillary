//! The live view: loaded models, where their memory sits, and how full
//! the GPU and RAM are. Refreshed every two seconds while the window is
//! visible, paused while it is hidden or minimised.
//!
//! The whole snapshot crosses to QML as one JSON string. That keeps the
//! bridge to a single property while the view is still changing; a Qt
//! list model would be worth it once the lists need sorting or editing.

use std::collections::BTreeSet;
use std::pin::Pin;
use std::time::Duration;

use armillary_core::hardware::{self, GpuMemory, Ram};
use armillary_core::ollama::{self, Client, RunningModel};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

const INTERVAL: Duration = Duration::from_secs(2);

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// Set by QML: true while the window can be seen.
        #[qproperty(bool, active)]
        /// The latest snapshot as JSON; see `snapshot_json`.
        #[qproperty(QString, snapshot)]
        type LiveView = super::LiveViewRust;

        /// Asks Ollama to unload a model now.
        #[qinvokable]
        fn unload(self: Pin<&mut Self>, model: &QString);
    }

    impl cxx_qt::Threading for LiveView {}
    impl cxx_qt::Initialize for LiveView {}
}

pub struct LiveViewRust {
    active: bool,
    snapshot: QString,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for LiveViewRust {
    fn default() -> Self {
        LiveViewRust {
            active: false,
            snapshot: QString::from("{}"),
            commands: None,
        }
    }
}

enum Command {
    Active(bool),
    Unload(String),
}

impl qobject::LiveView {
    fn send(&self, command: Command) {
        if let Some(commands) = &self.rust().commands {
            // Fails only after the worker has stopped, when nobody is listening.
            let _ = commands.send(command);
        }
    }

    pub fn unload(self: Pin<&mut Self>, model: &QString) {
        self.send(Command::Unload(model.to_string()));
    }
}

impl cxx_qt::Initialize for qobject::LiveView {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        self.as_mut()
            .on_active_changed(|view| view.send(Command::Active(*view.active())))
            .release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || worker(qt_thread, receiver));
    }
}

/// What the worker knows between refreshes.
#[derive(Default)]
struct State {
    unloading: BTreeSet<String>,
    /// The last failed action, shown until the next action.
    error: Option<String>,
}

fn worker(qt_thread: CxxQtThread<qobject::LiveView>, mut commands: UnboundedReceiver<Command>) {
    let publish = |snapshot: String| {
        qt_thread
            .queue(move |view| view.set_snapshot(QString::from(&snapshot)))
            .is_ok()
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            publish(json!({ "error": format!("Cannot start background checks: {e}") }).to_string());
            return;
        }
    };
    let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
    let client = match ollama::resolve_host(&raw_host).and_then(Client::new) {
        Ok(client) => std::sync::Arc::new(client),
        Err(e) => {
            publish(json!({ "error": e.to_string() }).to_string());
            return;
        }
    };

    runtime.block_on(async {
        let (done_sender, mut done) = mpsc::unbounded_channel::<(String, Result<(), String>)>();
        let mut state = State::default();
        let mut active = false;
        loop {
            if active && !publish(refresh(&client, &state).await) {
                return; // The QML object is gone.
            }
            tokio::select! {
                command = commands.recv() => match command {
                    None => return,
                    Some(Command::Active(now)) => active = now,
                    Some(Command::Unload(model)) => {
                        state.error = None;
                        if state.unloading.insert(model.clone()) {
                            let client = client.clone();
                            let done = done_sender.clone();
                            tokio::spawn(async move {
                                let result = client.unload(&model).await.map_err(|e| e.to_string());
                                let _ = done.send((model, result));
                            });
                        }
                    }
                },
                Some((model, result)) = done.recv() => {
                    state.unloading.remove(&model);
                    if let Err(e) = result {
                        state.error = Some(format!("Could not unload {model}: {e}"));
                    }
                }
                _ = tokio::time::sleep(INTERVAL), if active => {}
            }
        }
    });
}

async fn refresh(client: &Client, state: &State) -> String {
    let (models, gpus) = tokio::join!(client.running_models(), hardware::gpus());
    let ram = hardware::ram();
    let (reachable, models) = match models {
        Ok(models) => (true, models),
        Err(_) => (false, Vec::new()),
    };
    snapshot_json(reachable, &models, &gpus, ram, state).to_string()
}

/// Byte counts are sent as numbers; QML formats them.
fn snapshot_json(
    reachable: bool,
    models: &[RunningModel],
    gpus: &[GpuMemory],
    ram: Option<Ram>,
    state: &State,
) -> Value {
    json!({
        "reachable": reachable,
        "models": models.iter().map(|m| json!({
            "name": m.name,
            "size": m.size,
            "sizeVram": m.size_vram.min(m.size),
            "context": m.context_length,
            "parameters": m.details.parameter_size,
            "quant": m.details.quantization_level,
            "unloading": state.unloading.contains(&m.name),
        })).collect::<Vec<_>>(),
        "gpus": gpus.iter().map(|g| json!({ "name": g.name, "total": g.total, "used": g.used })).collect::<Vec<_>>(),
        "ram": ram.map(|r| json!({ "total": r.total, "available": r.available })),
        "error": state.error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use armillary_core::ollama::ModelDetails;

    #[test]
    fn snapshot_has_what_the_qml_reads() {
        let model = RunningModel {
            name: "gemma4:12b".into(),
            size: 8 << 30,
            size_vram: 6 << 30,
            context_length: 8192,
            details: ModelDetails {
                quantization_level: "Q4_K_M".into(),
                ..Default::default()
            },
        };
        let mut state = State::default();
        state.unloading.insert("gemma4:12b".into());
        let gpu = GpuMemory {
            name: "GPU".into(),
            total: 12 << 30,
            used: 7 << 30,
        };
        let ram = Ram {
            total: 32 << 30,
            available: 20 << 30,
        };

        let v = snapshot_json(true, &[model], &[gpu], Some(ram), &state);
        assert_eq!(v["models"][0]["sizeVram"], 6u64 << 30);
        assert_eq!(v["models"][0]["quant"], "Q4_K_M");
        assert_eq!(v["models"][0]["unloading"], true);
        assert_eq!(v["gpus"][0]["total"], 12u64 << 30);
        assert_eq!(v["ram"]["available"], 20u64 << 30);
        assert!(v["error"].is_null());
    }
}
