import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

Kirigami.ApplicationWindow {
    id: root

    title: "Armillary"
    width: Kirigami.Units.gridUnit * 44
    height: Kirigami.Units.gridUnit * 36

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(1) + " GiB"
    }

    ServerStatus {
        id: status
    }

    LiveView {
        id: live
        // No polling while nobody can see the window, or while the
        // overview is not the page on screen.
        active: root.visible && root.visibility !== Window.Minimized && root.currentPage === "overview"
    }

    Planner {
        id: planner
    }

    Tuner {
        id: tuner
    }

    Importer {
        id: importer
        // Estimate with what the server really uses.
        cache: JSON.parse(server.effective).cacheType ?? "f16"
        parallel: JSON.parse(server.effective).parallel ?? 1
    }

    HubBrowser {
        id: hubBrowser
        cache: JSON.parse(server.effective).cacheType ?? "f16"
        parallel: JSON.parse(server.effective).parallel ?? 1
    }
    ModelLibrary {
        id: modelLibrary
    }

    // A deleted model disappears wherever models are listed.
    Connections {
        target: modelLibrary
        function onResultChanged() {
            const result = JSON.parse(modelLibrary.result)
            if (result.state !== "done")
                return
            chat.refresh()
            planner.reload()
            importer.refresh()
            root.showPassiveNotification("Deleted " + result.name + ".")
        }
    }

    // Which tab of the Import page was open last.
    property int importTab: 0

    // A finished download goes to the file review, unless an import is
    // running; then the Hugging Face tab offers it once that is done.
    Connections {
        target: hubBrowser
        function onDownloadChanged() {
            if (JSON.parse(hubBrowser.download).state === "done" && !importer.importing)
                root.reviewDownload()
        }
    }

    function reviewDownload() {
        const d = JSON.parse(hubBrowser.download)
        if (d.state !== "done" || importer.importing)
            return
        importer.chooseDownloaded(d.model, d.projector ?? "")
        importTab = 0
        if (currentPage === "import")
            pageStack.currentItem.tab = 0
        else
            showPassiveNotification("Downloaded " + d.label + ". Review it to import it.", "long",
                                    "Review", () => root.showImporter())
    }

    ServerControl {
        id: server
    }

    Chat {
        id: chat
        serverContext: JSON.parse(server.effective).contextLength ?? 0
    }

    // ── Quitting stops Armillary's own server (ADR 0005) ──
    readonly property bool ownServer: ["starting", "running", "stopping"].includes(server.state)
    property bool quitting: false

    function stopAndQuit() {
        quitting = true
        showPassiveNotification("Stopping the Ollama server…")
        server.stop()
    }

    // Unsaved chats are lost on quit, so ask once before anything else.
    property bool unsavedConfirmed: false
    // So is an import in progress.
    property bool importConfirmed: false
    // A download stops on quit (and resumes next time).
    property bool downloadConfirmed: false

    onClosing: close => {
        if (importer.importing && !importConfirmed) {
            close.accepted = false
            importDialog.open()
            return
        }
        if (hubBrowser.downloading && !downloadConfirmed) {
            close.accepted = false
            downloadDialog.open()
            return
        }
        if (chat.unsavedCount > 0 && !unsavedConfirmed) {
            close.accepted = false
            unsavedDialog.open()
            return
        }
        if (!ownServer)
            return
        close.accepted = false
        if (quitting)
            return
        if (server.loadedModels > 0)
            quitDialog.open()
        else
            stopAndQuit()
    }

    Connections {
        target: server
        function onStateChanged() {
            if (root.quitting && !root.ownServer)
                Qt.quit()
            // A server just started answering: fetch its models for chat,
            // and check the file being imported against it.
            if (server.state === "running" || server.state === "external") {
                chat.refresh()
                importer.refresh()
                hubBrowser.refresh()
                modelLibrary.reload()
            }
        }
    }

    Kirigami.PromptDialog {
        id: importDialog
        title: "Quit and cancel the import?"
        subtitle: "A model is being imported. Quitting stops it, and nothing is added to Ollama. If Ollama has already started creating the model, it finishes on its own."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Quit"
                icon.name: "application-exit"
                onTriggered: {
                    importDialog.close()
                    importer.cancel()
                    root.importConfirmed = true
                    root.close()
                }
            }
        ]
    }

    Kirigami.PromptDialog {
        id: downloadDialog
        title: "Quit and stop the download?"
        subtitle: "What has arrived so far is kept. Download the model again later and it carries on from there."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Quit"
                icon.name: "application-exit"
                onTriggered: {
                    downloadDialog.close()
                    hubBrowser.cancelDownload()
                    root.downloadConfirmed = true
                    root.close()
                }
            }
        ]
    }

    // A finished import adds a model: show it wherever models are listed.
    Connections {
        target: importer
        function onProgressChanged() {
            if (JSON.parse(importer.progress).state === "done") {
                chat.refresh()
                planner.reload()
                modelLibrary.reload()
            }
        }
    }

    Kirigami.PromptDialog {
        id: unsavedDialog
        title: "Quit without saving?"
        subtitle: chat.unsavedCount === 1
            ? "One chat isn't saved and will be lost. Switch on Save in it to keep it."
            : chat.unsavedCount + " chats aren't saved and will be lost. Switch on Save in them to keep them."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Quit"
                icon.name: "application-exit"
                onTriggered: {
                    unsavedDialog.close()
                    root.unsavedConfirmed = true
                    root.close()
                }
            }
        ]
    }

    Kirigami.PromptDialog {
        id: quitDialog
        title: "Quit and stop the server?"
        subtitle: "Armillary started this Ollama server, so it stops when Armillary quits. Loaded models will be unloaded, and an answer in progress will be cut off."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Quit"
                icon.name: "application-exit"
                onTriggered: {
                    quitDialog.close()
                    root.stopAndQuit()
                }
            }
        ]
    }

    // The planner starts from the cache type and parallel count of the
    // server that answers, since that is what a model will really get.
    function syncPlannerToServer() {
        const e = JSON.parse(server.effective)
        planner.cache = e.cacheType
        planner.parallel = e.parallel
    }

    property string currentPage: "chat"

    function showOverview() {
        currentPage = "overview"
        pageStack.clear()
        pageStack.push(overviewPage)
    }

    // `returnToChat`: opened from the chat's context popover, so a saved
    // variant goes straight back to the chat (see variantSaved).
    function showTuner(model, context, returnToChat) {
        currentPage = "tune"
        syncPlannerToServer()
        pageStack.clear()
        pageStack.push(tunePage, { tuner: tuner, planner: planner, pendingContext: context ?? 0,
                                   returnToChat: returnToChat ?? false })
        if (model)
            tuner.model = model
        planner.reload()
    }

    function showChat() {
        currentPage = "chat"
        syncPlannerToServer()
        pageStack.clear()
        pageStack.push(chatPage, { chat: chat, server: server, planner: planner })
        chat.refresh()
    }

    // A variant saved from the chat's context popover now carries the
    // context, so the chat moves to it and drops its own.
    function variantSaved(name) {
        showChat()
        chat.setModel(name)
        chat.setContext(0)
    }

    function showModels() {
        currentPage = "models"
        pageStack.clear()
        pageStack.push(modelsPage, { library: modelLibrary })
        modelLibrary.reload()
    }

    function showImporter() {
        currentPage = "import"
        pageStack.clear()
        pageStack.push(importPage, { importer: importer, server: server, hub: hubBrowser, tab: importTab })
        importer.refresh()
    }

    // From a finished import: a new chat with the imported model.
    function chatWith(model) {
        showChat()
        chat.newChat()
        chat.setModel(model)
    }

    function showServer() {
        currentPage = "server"
        pageStack.clear()
        pageStack.push(serverPage, { server: server })
    }

    globalDrawer: Kirigami.GlobalDrawer {
        isMenu: false
        modal: !root.wideScreen
        collapsible: true
        collapsed: !root.wideScreen
        showHeaderWhenCollapsed: true
        actions: [
            Kirigami.Action {
                text: "Chat"
                icon.name: "dialog-messages"
                checkable: true
                checked: root.currentPage === "chat"
                onTriggered: root.showChat()
            },
            Kirigami.Action {
                text: "Models"
                icon.name: "folder-library"
                checkable: true
                checked: root.currentPage === "models"
                onTriggered: root.showModels()
            },
            Kirigami.Action {
                text: "Overview"
                icon.name: "view-list-details"
                checkable: true
                checked: root.currentPage === "overview"
                onTriggered: root.showOverview()
            },
            Kirigami.Action {
                readonly property var progress: JSON.parse(importer.progress)
                readonly property var download: JSON.parse(hubBrowser.download)
                // Shows how far an import or a download has got, wherever
                // you are. An import is the one waiting on you.
                text: importer.importing
                        ? (progress.total > 0 && ["hashing", "uploading"].includes(progress.stage)
                            ? "Importing… " + Math.floor(progress.done * 100 / progress.total) + "%"
                            : "Importing…")
                    : hubBrowser.downloading
                        ? (download.allTotal > 0
                            ? "Downloading… " + Math.floor(download.allDone * 100 / download.allTotal) + "%"
                            : "Downloading…")
                    : "Import a model"
                icon.name: importer.importing ? "view-refresh" : hubBrowser.downloading ? "download" : "document-import"
                checkable: true
                checked: root.currentPage === "import"
                onTriggered: root.showImporter()
            },
            Kirigami.Action {
                text: "Tune a model"
                icon.name: "configure"
                checkable: true
                checked: root.currentPage === "tune"
                onTriggered: root.showTuner("")
            },
            Kirigami.Action {
                text: "Server"
                icon.name: "network-server"
                checkable: true
                checked: root.currentPage === "server"
                onTriggered: root.showServer()
            }
        ]
    }

    Component {
        id: modelsPage
        ModelsPage {}
    }

    Component {
        id: importPage
        ImportPage {}
    }

    Component {
        id: tunePage
        TunePage {}
    }

    Component {
        id: serverPage
        ServerPage {}
    }

    Component {
        id: chatPage
        ChatPage {}
    }

    readonly property var snap: JSON.parse(live.snapshot)
    readonly property var models: snap.models ?? []
    readonly property var gpus: snap.gpus ?? []
    readonly property real modelsInVram: models.reduce((sum, m) => sum + m.sizeVram, 0)
    readonly property real modelsInRam: models.reduce((sum, m) => sum + m.size - m.sizeVram, 0)

    // Chat opens first; the Overview is one click away.
    Component.onCompleted: showChat()

    Component {
        id: overviewPage

    Kirigami.ScrollablePage {
        title: "Overview"

        ColumnLayout {
            spacing: Kirigami.Units.largeSpacing

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: true
                text: status.headline
                type: status.level >= 3 ? Kirigami.MessageType.Error
                    : status.level === 2 ? Kirigami.MessageType.Warning
                    : status.level < 0 ? Kirigami.MessageType.Information
                    : Kirigami.MessageType.Positive
                actions: [
                    Kirigami.Action {
                        text: "Start server"
                        icon.name: "media-playback-start"
                        visible: server.state === "stopped" || server.state === "exited"
                        onTriggered: {
                            server.start()
                            root.showServer()
                        }
                    }
                ]
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: !!root.snap.error
                type: Kirigami.MessageType.Error
                text: root.snap.error ?? ""
            }

            // ── Memory ──────────────────────────────────────────────
            Kirigami.Heading {
                level: 2
                text: "Memory"
            }

            Repeater {
                model: root.gpus

                delegate: MemoryBar {
                    required property var modelData

                    Layout.fillWidth: true
                    title: modelData.name
                    total: modelData.total
                    // Ollama doesn't say which GPU holds a model, so the
                    // split is only shown when there is one GPU.
                    models: root.gpus.length === 1 ? Math.min(root.modelsInVram, modelData.used) : 0
                    other: modelData.used - models
                    modelsLabel: "Models"
                    otherLabel: root.gpus.length === 1 ? "Desktop and other apps" : "Used"
                }
            }

            QQC2.Label {
                Layout.fillWidth: true
                visible: root.gpus.length === 0
                wrapMode: Text.Wrap
                text: "No GPU memory to show. Armillary reads AMD cards through the kernel and NVIDIA cards through nvidia-smi."
            }

            MemoryBar {
                Layout.fillWidth: true
                visible: !!root.snap.ram
                title: "System RAM"
                total: root.snap.ram ? root.snap.ram.total : 0
                models: Math.min(root.modelsInRam, total)
                other: root.snap.ram ? Math.max(0, root.snap.ram.total - root.snap.ram.available - models) : 0
                modelsLabel: "Models (CPU part)"
                otherLabel: "Other"
            }

            // ── Loaded models ───────────────────────────────────────
            Kirigami.Heading {
                level: 2
                text: "Loaded models"
                Layout.topMargin: Kirigami.Units.largeSpacing
            }

            Kirigami.PlaceholderMessage {
                Layout.fillWidth: true
                visible: root.snap.reachable === true && root.models.length === 0
                icon.name: "dialog-information"
                text: "No models loaded"
                explanation: "Ollama loads a model when something talks to it, and unloads it after its keep-alive runs out (5 minutes by default)."
            }

            Repeater {
                model: root.models

                delegate: Kirigami.AbstractCard {
                    id: card

                    required property var modelData
                    readonly property real gpuShare: modelData.size > 0 ? modelData.sizeVram / modelData.size : 0
                    readonly property bool onCpu: modelData.sizeVram < modelData.size

                    Layout.fillWidth: true

                    contentItem: ColumnLayout {
                        spacing: Kirigami.Units.smallSpacing

                        RowLayout {
                            Layout.fillWidth: true

                            Kirigami.Heading {
                                level: 3
                                text: card.modelData.name
                                Layout.fillWidth: true
                                elide: Text.ElideRight
                            }

                            QQC2.Button {
                                text: "Tune"
                                icon.name: "configure"
                                QQC2.ToolTip.text: "See its memory at other context sizes, change its settings and save them as a variant"
                                QQC2.ToolTip.visible: hovered
                                onClicked: root.showTuner(card.modelData.name)
                            }

                            QQC2.Button {
                                text: card.modelData.unloading ? "Unloading…" : "Unload"
                                icon.name: "media-eject"
                                enabled: !card.modelData.unloading
                                onClicked: live.unload(card.modelData.name)
                            }
                        }

                        QQC2.Label {
                            text: [card.modelData.parameters, card.modelData.quant,
                                   "context " + card.modelData.context.toLocaleString(Qt.locale(), "f", 0),
                                   root.gib(card.modelData.size)].filter(s => s).join("  ·  ")
                            opacity: 0.8
                        }

                        QQC2.ProgressBar {
                            Layout.fillWidth: true
                            from: 0
                            to: 1
                            value: card.gpuShare
                        }

                        QQC2.Label {
                            Layout.fillWidth: true
                            wrapMode: Text.Wrap
                            color: card.onCpu ? Kirigami.Theme.neutralTextColor : Kirigami.Theme.textColor
                            text: !card.onCpu ? "100% on the GPU"
                                : card.modelData.sizeVram === 0 ? "Entirely on the CPU"
                                : Math.round(card.gpuShare * 100) + "% on the GPU, " + root.gib(card.modelData.size - card.modelData.sizeVram) + " on the CPU. Layers on the CPU run much slower; a smaller context or a smaller quant would fit more on the GPU."
                        }
                    }
                }
            }

            // ── Checks ──────────────────────────────────────────────
            Kirigami.Heading {
                level: 2
                text: "Checks"
                Layout.topMargin: Kirigami.Units.largeSpacing
                visible: status.messages.length > 1
            }

            Repeater {
                model: status.messages

                delegate: ColumnLayout {
                    id: finding

                    required property int index
                    required property string modelData
                    readonly property string level: status.levels[index] ?? ""
                    readonly property string fix: status.fixes[index] ?? ""

                    Layout.fillWidth: true
                    spacing: Kirigami.Units.smallSpacing
                    // The OK line is already the headline.
                    visible: level !== "ok"

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        visible: finding.level === "warn" || finding.level === "fail"
                        type: finding.level === "fail" ? Kirigami.MessageType.Error : Kirigami.MessageType.Warning
                        text: finding.fix ? finding.modelData + "\n→ " + finding.fix : finding.modelData
                    }

                    QQC2.Label {
                        Layout.fillWidth: true
                        visible: finding.level === "info"
                        text: finding.modelData
                        wrapMode: Text.Wrap
                    }
                }
            }
        }
    }
    }
}
