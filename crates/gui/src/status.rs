//! Live server status for the UI: `doctor`'s findings, refreshed in the
//! background (ADR 0004). QML only reads these properties.

use std::pin::Pin;
use std::time::Duration;

use armillary_core::doctor::{self, Finding, Level};
use armillary_core::ollama::{self, Client};
use cxx_qt::{CxxQtThread, Threading};
use cxx_qt_lib::{QList, QString, QStringList};

/// `doctor` runs `ollama --version` and `systemctl`, so it is not cheap
/// enough to run every second. Fast-changing data (loaded models, VRAM)
/// will get its own, quicker poll.
const REFRESH: Duration = Duration::from_secs(5);

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
        include!("cxx-qt-lib/qstringlist.h");
        type QStringList = cxx_qt_lib::QStringList;
    }

    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// One-line summary for the top of the page.
        #[qproperty(QString, headline)]
        /// Worst level so far: -1 checking, 0 ok, 1 info, 2 warning, 3 failure.
        #[qproperty(i32, level)]
        /// One entry per finding, in the same order in all three lists.
        #[qproperty(QStringList, levels)]
        #[qproperty(QStringList, messages)]
        #[qproperty(QStringList, fixes)]
        type ServerStatus = super::ServerStatusRust;
    }

    impl cxx_qt::Threading for ServerStatus {}
    impl cxx_qt::Initialize for ServerStatus {}
}

pub struct ServerStatusRust {
    headline: QString,
    level: i32,
    levels: QStringList,
    messages: QStringList,
    fixes: QStringList,
}

impl Default for ServerStatusRust {
    fn default() -> Self {
        ServerStatusRust {
            headline: QString::from("Checking Ollama…"),
            level: -1,
            levels: QStringList::default(),
            messages: QStringList::default(),
            fixes: QStringList::default(),
        }
    }
}

impl cxx_qt::Initialize for qobject::ServerStatus {
    fn initialize(self: Pin<&mut Self>) {
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || poll(qt_thread));
    }
}

/// Plain Rust data, so it can cross from the worker thread to the Qt
/// thread. Qt types are only built on the Qt thread.
struct Snapshot {
    headline: String,
    level: i32,
    findings: Vec<Finding>,
}

impl Snapshot {
    fn from_findings(findings: Vec<Finding>) -> Self {
        let worst = findings.iter().map(|f| f.level).max().unwrap_or(Level::Ok);
        let headline = match worst {
            Level::Fail => findings
                .iter()
                .find(|f| f.level == Level::Fail)
                .map(|f| f.message.clone())
                .unwrap_or_default(),
            Level::Warn => "Ollama is running, with something to look at".to_owned(),
            Level::Ok | Level::Info => findings
                .iter()
                .find(|f| f.level == Level::Ok)
                .map(|f| f.message.clone())
                .unwrap_or_else(|| "Ollama is running".to_owned()),
        };
        Snapshot {
            headline,
            level: level_number(worst),
            findings,
        }
    }

    fn apply(self, mut status: Pin<&mut qobject::ServerStatus>) {
        let list = |f: &dyn Fn(&Finding) -> String| {
            let mut items = QList::<QString>::default();
            for finding in &self.findings {
                items.append(QString::from(&f(finding)));
            }
            QStringList::from(&items)
        };
        let levels = list(&|f| level_name(f.level).to_owned());
        let messages = list(&|f| f.message.clone());
        let fixes = list(&|f| f.fix.clone().unwrap_or_default());
        status.as_mut().set_levels(levels);
        status.as_mut().set_messages(messages);
        status.as_mut().set_fixes(fixes);
        status.as_mut().set_headline(QString::from(&self.headline));
        status.as_mut().set_level(self.level);
    }
}

fn level_number(level: Level) -> i32 {
    match level {
        Level::Ok => 0,
        Level::Info => 1,
        Level::Warn => 2,
        Level::Fail => 3,
    }
}

fn level_name(level: Level) -> &'static str {
    match level {
        Level::Ok => "ok",
        Level::Info => "info",
        Level::Warn => "warn",
        Level::Fail => "fail",
    }
}

/// Runs on its own thread for as long as the QML object exists.
fn poll(qt_thread: CxxQtThread<qobject::ServerStatus>) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            let snapshot = Snapshot {
                headline: format!("Cannot start background checks: {e}"),
                level: 3,
                findings: vec![],
            };
            let _ = qt_thread.queue(move |status| snapshot.apply(status));
            return;
        }
    };
    runtime.block_on(async {
        loop {
            let raw = std::env::var("OLLAMA_HOST").unwrap_or_default();
            let findings = match ollama::resolve_host(&raw).and_then(Client::new) {
                Ok(client) => doctor::diagnose(&doctor::probe(&client).await),
                Err(e) => vec![Finding {
                    level: Level::Fail,
                    message: e.to_string(),
                    fix: None,
                }],
            };
            let snapshot = Snapshot::from_findings(findings);
            // Fails once the window, and with it the QObject, is gone.
            if qt_thread
                .queue(move |status| snapshot.apply(status))
                .is_err()
            {
                break;
            }
            tokio::time::sleep(REFRESH).await;
        }
    });
}
