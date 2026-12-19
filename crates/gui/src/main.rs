//! Armillary's desktop app: QML and Kirigami on top of `armillary-core`
//! (ADR 0004).

mod app;
mod chat;
mod control;
mod hub;
mod importer;
mod library;
mod live;
mod planner;
mod status;
mod tuner;

use cxx_qt_lib::{QQmlApplicationEngine, QUrl};

const MAIN_QML: &str = "qrc:/qt/qml/io/github/sova_nova/armillary/qml/Main.qml";

fn main() {
    let mut app = app::ffi::armillary_new_application();
    let mut engine = QQmlApplicationEngine::new();
    if let Some(engine) = engine.as_mut() {
        engine.load(&QUrl::from(MAIN_QML));
    }
    let code = match app.as_mut() {
        Some(app) => app::ffi::armillary_exec(app),
        None => 1,
    };
    std::process::exit(code);
}
