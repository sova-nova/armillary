use cxx_qt_build::{CxxQtBuilder, QmlModule};

fn main() {
    let builder =
        CxxQtBuilder::new_qml_module(QmlModule::new("io.github.sova_nova.armillary").qml_files([
            "qml/ChatPage.qml",
            "qml/HubPane.qml",
            "qml/ImportPage.qml",
            "qml/Main.qml",
            "qml/MemoryBar.qml",
            "qml/MemoryPanel.qml",
            "qml/ModelsPage.qml",
            "qml/SegmentBar.qml",
            "qml/ServerPage.qml",
            "qml/TunePage.qml",
        ]))
        // QApplication (Qt Widgets) is needed for KDE's desktop style, which
        // draws controls with QStyle so they match Breeze.
        .qt_module("Widgets")
        .cpp_file("cpp/app.cpp")
        .files([
            "src/app.rs",
            "src/chat.rs",
            "src/control.rs",
            "src/hub.rs",
            "src/importer.rs",
            "src/library.rs",
            "src/live.rs",
            "src/planner.rs",
            "src/status.rs",
            "src/tuner.rs",
        ]);

    // SAFETY: only adds a warning flag; nothing cxx-qt relies on changes.
    // GCC 16 warns about code inside Qt's own headers (-Wsfinae-incomplete),
    // which we cannot fix and which hides warnings about our own code.
    let builder = unsafe {
        builder.cc_builder(|cc| {
            cc.flag_if_supported("-Wno-sfinae-incomplete");
        })
    };
    builder.build();
}
