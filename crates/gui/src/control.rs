//! The Server page: starts, stops and restarts an `ollama serve` that
//! Armillary owns, with the saved settings, and streams its log (ADR 0005).
//!
//! A worker thread owns the process. It is the thread that starts the
//! server, so Linux stops the server if the thread ends (see
//! `OwnServer::spawn`). The worker polls a few times a second instead of
//! waiting on many things at once: starting, stopping and exiting are rare
//! and a quarter of a second is quick enough to notice them.

use std::path::PathBuf;
use std::pin::Pin;
use std::time::{Duration, Instant};

use armillary_core::estimate::CacheType;
use armillary_core::ollama::{self, Client};
use armillary_core::server::{self, OwnServer, ServerSettings, describe_exit, log};
use armillary_core::system;
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

/// Lines kept for the log panel and "Copy all".
const LOG_LINES: usize = 5000;
/// How often new log lines are sent to the page, so a flood of output
/// arrives as a few large updates instead of thousands of small ones.
const FLUSH: Duration = Duration::from_millis(200);
const TICK: Duration = Duration::from_millis(250);
/// How often to look at the server (loaded models, outside servers).
const PROBE: Duration = Duration::from_secs(2);
/// How long the server gets to stop its runners before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    // QML sees camelCase names: loadedModels, logAppended, logText...
    #[auto_cxx_name]
    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// checking, stopped, starting, running, stopping, exited or external.
        #[qproperty(QString, state)]
        /// Everything about the state as JSON; see `Worker::publish`.
        #[qproperty(QString, detail)]
        /// The saved settings as JSON, with the TOML key names.
        #[qproperty(QString, settings)]
        /// `ollama` executables on PATH: `[{path, version}]`.
        #[qproperty(QString, binaries)]
        /// Settings of whatever server answers, for the planner and the
        /// chat meter: `{cacheType, parallel, contextLength, source}`.
        #[qproperty(QString, effective)]
        /// Models loaded in Armillary's own server.
        #[qproperty(i32, loaded_models)]
        #[qproperty(QString, config_path)]
        type ServerControl = super::ServerControlRust;

        /// New log lines: a JSON array of `{text, severity, explanation}`.
        #[qsignal]
        fn log_appended(self: Pin<&mut Self>, lines: QString);

        /// A new server started; forget the old log.
        #[qsignal]
        fn log_cleared(self: Pin<&mut Self>);

        /// Field errors for edited settings, as `{field: message}`.
        #[qinvokable]
        fn validate(self: &Self, settings: &QString) -> QString;

        /// Saves the settings. Starts Armillary's server, or restarts it if
        /// it runs. Only saves while a server started elsewhere answers.
        #[qinvokable]
        fn apply(self: Pin<&mut Self>, settings: &QString);

        /// Starts the server with the saved settings.
        #[qinvokable]
        fn start(self: Pin<&mut Self>);

        #[qinvokable]
        fn stop(self: Pin<&mut Self>);

        /// The whole log, for "Copy all".
        #[qinvokable]
        fn log_text(self: &Self) -> QString;

        /// The whole log in the form `log_appended` sends, for a page that
        /// opens while the server already runs.
        #[qinvokable]
        fn log_lines(self: &Self) -> QString;

        /// The explanation for the newest known failure in the recent log,
        /// or "" if there is none. Lets the chat say why a model failed.
        #[qinvokable]
        fn recent_explanation(self: &Self) -> QString;
    }

    impl cxx_qt::Threading for ServerControl {}
    impl cxx_qt::Initialize for ServerControl {}
}

pub struct ServerControlRust {
    state: QString,
    detail: QString,
    settings: QString,
    binaries: QString,
    effective: QString,
    loaded_models: i32,
    config_path: QString,
    log: log::LogRing,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for ServerControlRust {
    fn default() -> Self {
        ServerControlRust {
            state: QString::from("checking"),
            detail: QString::from("{}"),
            settings: QString::from("{}"),
            binaries: QString::from("[]"),
            effective: QString::from(r#"{"cacheType":"f16","parallel":1,"source":"default"}"#),
            loaded_models: 0,
            config_path: QString::default(),
            log: log::LogRing::new(LOG_LINES),
            commands: None,
        }
    }
}

enum Command {
    Apply(ServerSettings),
    Start,
    Stop,
}

/// Parses settings JSON from the page.
fn parse_settings(text: &str) -> Result<ServerSettings, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}

impl qobject::ServerControl {
    fn send(&self, command: Command) {
        if let Some(commands) = &self.rust().commands {
            let _ = commands.send(command);
        }
    }

    pub fn validate(&self, settings: &QString) -> QString {
        let errors: Map<String, Value> = match parse_settings(&settings.to_string()) {
            Ok(s) => s
                .validate()
                .into_iter()
                .map(|(field, message)| (field.to_owned(), message.into()))
                .collect(),
            Err(e) => [("_".to_owned(), e.into())].into_iter().collect(),
        };
        QString::from(&Value::Object(errors).to_string())
    }

    pub fn apply(self: Pin<&mut Self>, settings: &QString) {
        match parse_settings(&settings.to_string()) {
            Ok(s) => self.send(Command::Apply(s)),
            Err(e) => set_message(self, &e),
        }
    }

    pub fn start(self: Pin<&mut Self>) {
        self.send(Command::Start);
    }

    pub fn stop(self: Pin<&mut Self>) {
        self.send(Command::Stop);
    }

    pub fn log_text(&self) -> QString {
        QString::from(&self.rust().log.text())
    }

    pub fn recent_explanation(&self) -> QString {
        let explanation = self.rust().log.tail(300).filter_map(log::explain).last();
        QString::from(explanation.unwrap_or_default())
    }

    pub fn log_lines(&self) -> QString {
        let log = &self.rust().log;
        let lines: Vec<Value> = log
            .tail(log.len())
            .map(|l| line_json(l.to_owned()))
            .collect();
        QString::from(&Value::Array(lines).to_string())
    }
}

/// Shows an error next to the current state without changing it.
fn set_message(mut control: Pin<&mut qobject::ServerControl>, message: &str) {
    let mut detail: Value = serde_json::from_str(&control.detail().to_string()).unwrap_or_default();
    detail["error"] = message.into();
    control
        .as_mut()
        .set_detail(QString::from(&detail.to_string()));
}

impl cxx_qt::Initialize for qobject::ServerControl {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                let _ = qt_thread.queue(|c| set_message(c, "Cannot start background work"));
                return;
            };
            runtime.block_on(Worker::run(qt_thread, receiver));
        });
    }
}

/// One log line, ready for the page.
fn line_json(text: String) -> Value {
    json!({
        "severity": log::severity(&text).name(),
        "explanation": log::explain(&text),
        "text": text,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Checking,
    Stopped,
    Starting,
    Running,
    Stopping,
    Exited,
    External,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            State::Checking => "checking",
            State::Stopped => "stopped",
            State::Starting => "starting",
            State::Running => "running",
            State::Stopping => "stopping",
            State::Exited => "exited",
            State::External => "external",
        }
    }
}

struct Worker {
    qt_thread: CxxQtThread<qobject::ServerControl>,
    client: Option<Client>,
    config: Option<PathBuf>,
    /// The saved settings; what Armillary's server runs with.
    settings: ServerSettings,
    binaries: Vec<system::Binary>,
    server: Option<OwnServer>,
    state: State,
    /// Everything shown with the state; replaced on each change.
    detail: Map<String, Value>,
    /// The outside server's settings, when readable.
    outside_settings: Option<ServerSettings>,
    started_at: Option<Instant>,
    lines_in: UnboundedSender<String>,
    lines_out: UnboundedReceiver<String>,
}

impl Worker {
    async fn run(
        qt_thread: CxxQtThread<qobject::ServerControl>,
        mut commands: UnboundedReceiver<Command>,
    ) {
        let (lines_in, lines_out) = mpsc::unbounded_channel();
        let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
        let (client, client_error) = match ollama::resolve_host(&raw_host).and_then(Client::new) {
            Ok(client) => (Some(client), None),
            Err(e) => (None, Some(e.to_string())),
        };
        let config = server::config_path();
        let (settings, load_error) = match config.as_deref().map(ServerSettings::load) {
            Some(Ok(s)) => (s, None),
            Some(Err(e)) => (ServerSettings::default(), Some(e.to_string())),
            None => (
                ServerSettings::default(),
                Some("Cannot find your config folder: HOME is not set".to_owned()),
            ),
        };
        let path_var = std::env::var_os("PATH").unwrap_or_default();
        let binaries = system::ollama_binaries(&path_var).await;

        let mut worker = Worker {
            qt_thread,
            client,
            config,
            settings,
            binaries,
            server: None,
            state: State::Checking,
            detail: Map::new(),
            outside_settings: None,
            started_at: None,
            lines_in,
            lines_out,
        };
        if !worker.publish_settings() {
            return;
        }
        if let Some(e) = client_error {
            worker.detail.insert("error".into(), e.into());
        }
        if let Some(e) = load_error {
            worker.detail.insert("error".into(), e.into());
        }
        worker.probe().await;

        let mut tick = tokio::time::interval(TICK);
        let mut flush = tokio::time::interval(FLUSH);
        let mut probe = tokio::time::interval(PROBE);
        loop {
            let alive = tokio::select! {
                command = commands.recv() => match command {
                    Some(command) => worker.handle(command).await,
                    None => false,
                },
                _ = tick.tick() => worker.watch().await,
                _ = flush.tick() => worker.flush(),
                _ = probe.tick() => worker.probe().await,
            };
            if !alive {
                break; // The QML object is gone.
            }
        }
        if let Some(mut server) = worker.server.take() {
            let _ = server.stop(STOP_GRACE).await;
        }
    }

    async fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::Apply(settings) => {
                if !settings.validate().is_empty() {
                    return self.error("Fix the highlighted settings first");
                }
                if let Some(path) = &self.config
                    && let Err(e) = settings.save(path)
                {
                    return self.error(&e.to_string());
                }
                self.settings = settings;
                if !self.publish_settings() {
                    return false;
                }
                match self.state {
                    State::External => {
                        self.detail.insert(
                            "notice".into(),
                            "Saved. Armillary will use these settings when it starts the server."
                                .into(),
                        );
                        self.publish()
                    }
                    State::Running | State::Starting => {
                        self.stop_server().await && self.start_server().await
                    }
                    _ => self.start_server().await,
                }
            }
            Command::Start => {
                if self.server.is_some() {
                    return true;
                }
                self.start_server().await
            }
            Command::Stop => self.stop_server().await,
        }
    }

    async fn start_server(&mut self) -> bool {
        // An outside server holds the port; ours would fail to listen.
        if let Some(client) = &self.client
            && client.version().await.is_ok()
        {
            self.probe().await;
            return self.error("Ollama is already running outside Armillary. Stop it first.");
        }
        let errors = self.settings.validate();
        if let Some((_, message)) = errors.first() {
            return self.error(&format!("The saved settings are not valid: {message}"));
        }
        let Some(binary) = self.binary() else {
            return self.error("No ollama executable found on PATH. Install Ollama first.");
        };
        let mut server = match OwnServer::spawn(&binary, &self.settings) {
            Ok(server) => server,
            Err(e) => return self.error(&format!("Cannot start {}: {e}", binary.display())),
        };
        let (stdout, stderr) = server.take_output();
        if let Some(out) = stdout {
            tokio::spawn(read_lines(out, self.lines_in.clone()));
        }
        if let Some(err) = stderr {
            tokio::spawn(read_lines(err, self.lines_in.clone()));
        }
        let pid = server.pid();
        self.server = Some(server);
        self.started_at = Some(Instant::now());
        // Drop lines still queued from a previous server.
        while self.lines_out.try_recv().is_ok() {}
        if self
            .qt_thread
            .queue(|mut c| {
                c.as_mut().rust_mut().get_mut().log.clear();
                c.as_mut().log_cleared();
            })
            .is_err()
        {
            return false;
        }
        self.detail = Map::new();
        self.detail.insert("pid".into(), pid.into());
        self.detail
            .insert("binary".into(), binary.display().to_string().into());
        self.set_state(State::Starting)
    }

    async fn stop_server(&mut self) -> bool {
        let Some(mut server) = self.server.take() else {
            return true;
        };
        if !self.set_state(State::Stopping) {
            return false;
        }
        let result = server.stop(STOP_GRACE).await;
        self.flush();
        self.started_at = None;
        self.detail = Map::new();
        if let Err(e) = result {
            self.detail
                .insert("error".into(), format!("Stopping failed: {e}").into());
        }
        if !self.set_loaded(0) {
            return false;
        }
        self.set_state(State::Stopped)
    }

    /// The configured `ollama`, or the first on PATH.
    fn binary(&self) -> Option<PathBuf> {
        self.settings
            .binary
            .clone()
            .or_else(|| self.binaries.first().map(|b| b.path.clone()))
    }

    /// Notices our server becoming ready or exiting.
    async fn watch(&mut self) -> bool {
        let Some(server) = &mut self.server else {
            return true;
        };
        match server.try_wait() {
            Ok(Some(status)) => {
                self.server = None;
                self.started_at = None;
                self.flush();
                self.detail
                    .insert("exit".into(), describe_exit(status).into());
                self.set_loaded(0) && self.set_state(State::Exited)
            }
            Ok(None) if self.state == State::Starting => {
                let Some(client) = &self.client else {
                    return true;
                };
                match client.version().await {
                    Ok(version) => {
                        self.detail.insert("version".into(), version.into());
                        self.set_state(State::Running)
                    }
                    Err(_) => {
                        let slow = self
                            .started_at
                            .is_some_and(|t| t.elapsed() > Duration::from_secs(20));
                        if slow && !self.detail.contains_key("slow") {
                            self.detail.insert("slow".into(), true.into());
                            return self.publish();
                        }
                        true
                    }
                }
            }
            Ok(None) => true,
            Err(e) => self.error(&format!("Cannot check the server: {e}")),
        }
    }

    /// Loaded models in our server, or whether something else answers.
    async fn probe(&mut self) -> bool {
        let Some(client) = self.client.clone() else {
            return self.set_state(State::Stopped);
        };
        if self.server.is_some() {
            if self.state != State::Running {
                return true;
            }
            let count = client.running_models().await.map(|m| m.len()).unwrap_or(0);
            return self.set_loaded(i32::try_from(count).unwrap_or(i32::MAX));
        }
        match client.version().await {
            Ok(version) => {
                if self.state != State::External {
                    let outside = server::outside(client.base_url()).await;
                    self.outside_settings = outside.settings.clone();
                    self.detail = Map::new();
                    self.detail.insert("version".into(), version.into());
                    self.detail.insert("who".into(), outside.who.into());
                    self.detail.insert(
                        "outsideSettings".into(),
                        outside
                            .settings
                            .map(|s| serde_json::to_value(s).unwrap_or_default())
                            .unwrap_or_default(),
                    );
                    return self.set_state(State::External);
                }
                true
            }
            Err(_) => match self.state {
                // Keep showing why our server exited until it is restarted.
                State::Exited | State::Stopped => true,
                _ => {
                    self.outside_settings = None;
                    self.detail.remove("who");
                    self.detail.remove("outsideSettings");
                    self.set_state(State::Stopped)
                }
            },
        }
    }

    /// Sends queued log lines to the page.
    fn flush(&mut self) -> bool {
        let mut lines = Vec::new();
        while let Ok(line) = self.lines_out.try_recv() {
            lines.push(line);
        }
        if lines.is_empty() {
            return true;
        }
        if lines.len() > LOG_LINES {
            lines.drain(..lines.len() - LOG_LINES);
        }
        let batch = Value::Array(lines.iter().cloned().map(line_json).collect()).to_string();
        self.qt_thread
            .queue(move |mut c| {
                for line in lines {
                    c.as_mut().rust_mut().get_mut().log.push(line);
                }
                c.as_mut().log_appended(QString::from(&batch));
            })
            .is_ok()
    }

    fn set_state(&mut self, state: State) -> bool {
        self.state = state;
        self.publish()
    }

    fn error(&mut self, message: &str) -> bool {
        self.detail.insert("error".into(), message.into());
        self.publish()
    }

    fn set_loaded(&self, count: i32) -> bool {
        self.qt_thread
            .queue(move |mut c| {
                if *c.loaded_models() != count {
                    c.as_mut().set_loaded_models(count);
                }
            })
            .is_ok()
    }

    /// Sends the state, its detail and the effective settings to the page.
    /// The detail holds: `pid`, `binary`, `version`, `exit`, `slow`,
    /// `who` and `outsideSettings` (external server), `error`, `notice`.
    /// An exit also carries the last log lines and any explanation found
    /// in them, which the Qt side fills in from its log.
    fn publish(&mut self) -> bool {
        let state = self.state;
        let detail = Value::Object(std::mem::take(&mut self.detail));
        // Errors and notices are shown once; everything else stays.
        if let Value::Object(map) = &detail {
            self.detail = map.clone();
            self.detail.remove("error");
            self.detail.remove("notice");
        }
        let effective = self.effective().to_string();
        self.qt_thread
            .queue(move |mut c| {
                let mut detail = detail;
                if state == State::Exited {
                    let log = &c.rust().log;
                    let tail: Vec<&str> = log.tail(15).collect();
                    let explanation = log.tail(200).filter_map(log::explain).last();
                    detail["lastLines"] = json!(tail);
                    detail["explanation"] = json!(explanation);
                }
                c.as_mut().set_detail(QString::from(&detail.to_string()));
                c.as_mut().set_state(QString::from(state.name()));
                c.as_mut().set_effective(QString::from(&effective));
            })
            .is_ok()
    }

    fn publish_settings(&self) -> bool {
        let settings = serde_json::to_string(&self.settings).unwrap_or_default();
        let binaries = Value::Array(
            self.binaries
                .iter()
                .map(|b| json!({ "path": b.path.display().to_string(), "version": b.version }))
                .collect(),
        )
        .to_string();
        let config = self
            .config
            .as_deref()
            .map(armillary_core::display::path)
            .unwrap_or_default();
        self.qt_thread
            .queue(move |mut c| {
                c.as_mut().set_settings(QString::from(&settings));
                c.as_mut().set_binaries(QString::from(&binaries));
                c.as_mut().set_config_path(QString::from(&config));
            })
            .is_ok()
    }

    /// The settings of whichever server answers, for the planner.
    fn effective(&self) -> Value {
        let (settings, source) = match self.state {
            State::Starting | State::Running | State::Stopping => {
                (Some(&self.settings), "armillary")
            }
            State::External => (self.outside_settings.as_ref(), "outside"),
            _ => (None, "default"),
        };
        let (cache, parallel, context, source) = match settings {
            Some(s) => (s.cache_type(), s.parallel(), s.context_length, source),
            None => (CacheType::F16, 1, None, "default"),
        };
        json!({
            "cacheType": cache.name(),
            "parallel": parallel,
            "contextLength": context,
            "source": source,
        })
    }
}

async fn read_lines(pipe: impl AsyncRead + Unpin, lines: UnboundedSender<String>) {
    let mut reader = BufReader::new(pipe);
    let mut buf = Vec::new();
    // Read bytes, not str: a runner may print invalid UTF-8.
    while let Ok(n) = reader.read_until(b'\n', &mut buf).await {
        if n == 0 {
            break;
        }
        let text = String::from_utf8_lossy(&buf);
        let text = text.trim_end_matches(['\n', '\r']).to_owned();
        if lines.send(text).is_err() {
            break;
        }
        buf.clear();
    }
}
