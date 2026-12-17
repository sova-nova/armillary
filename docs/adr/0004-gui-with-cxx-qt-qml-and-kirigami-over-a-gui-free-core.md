# GUI with cxx-qt, QML and Kirigami over a GUI-free core

The desktop app is written in QML with KDE's Kirigami components, backed by Rust through KDAB's cxx-qt. It targets KDE Plasma first, so it should look and behave like a KDE app: Breeze styling, system fonts and colours, and Kirigami's page and navigation patterns. Kirigami is a QML module, so the QML imports it at runtime and no Rust bindings for it are needed. Qt and Kirigami are linked dynamically from the system, which keeps the binary small, follows the user's theme, and suits RPM packaging. A Flatpak would use KDE's runtime.

The code is split into a Cargo workspace: `armillary-core` (all logic, with no GUI dependency), `armillary-cli` (the `armillary` command) and `armillary-gui`. The GUI is a thin layer: QML only displays properties and sends user actions, and all network and disk work runs on a tokio runtime off the UI thread, with results handed to Qt through cxx-qt's thread queue.

## Considered options

- **Slint:** pure Rust, a stable 1.x API, and a Qt style for a near-native look. It needs either GPLv3 or an "About Slint" notice in the app, and it is not Kirigami.
- **Tauri:** web technology rendered through WebKitGTK. Fast to make attractive, but never native.
- **egui:** the quickest to build with, but its own README rules out a native look, and its releases break APIs regularly.

## Consequences

- KDAB still describes cxx-qt's API as early and changing (its build API is stable). Keeping logic in `armillary-core` limits what a toolkit change would touch.
- cxx-qt builds do not link with GNU `ld.bfd`. The repo configures `lld`, which becomes a build requirement for the GUI.
- The CLI builds without Qt installed.
