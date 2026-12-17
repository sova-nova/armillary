use cxx_qt_build::{CxxQtBuilder, QmlModule};

fn main() {
    CxxQtBuilder::new_qml_module(
        QmlModule::new("io.github.sova_nova.armillary").qml_file("qml/Main.qml"),
    )
    // QApplication (Qt Widgets) is needed for KDE's desktop style, which
    // draws controls with QStyle so they match Breeze.
    .qt_module("Widgets")
    .cpp_file("cpp/app.cpp")
    .files(["src/app.rs", "src/status.rs"])
    .build();
}
