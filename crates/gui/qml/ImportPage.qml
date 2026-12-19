import QtCore
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import QtQuick.Dialogs
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Import a GGUF file into Ollama: one you already have, or one found on
// Hugging Face (HubPane). Choosing a file shows a review first: what the
// model is, whether your Ollama can run it, whether it fits, and how it
// gets into the store. Nothing changes until you import it.
Kirigami.ScrollablePage {
    id: page

    required property Importer importer
    required property ServerControl server
    required property HubBrowser hub
    // 0: from a file, 1: from Hugging Face. Remembered by the window.
    property int tab: 0
    onTabChanged: applicationWindow().importTab = tab
    readonly property var r: JSON.parse(importer.review)
    readonly property bool chosen: r.path !== undefined
    readonly property bool reviewed: r.name !== undefined
    readonly property var model: r.model ?? {}
    readonly property bool serverDown: server.state === "stopped" || server.state === "exited"
    readonly property var progress: JSON.parse(importer.progress)
    readonly property bool importing: importer.importing
    readonly property bool canImport: reviewed && !!r.canImport && !importer.busy && !importing
        && (!r.nameTaken || !!r.replace)

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(bytes < 1073741824 ? 2 : 1) + " GiB"
    }
    function tokens(n) {
        return Number(n).toLocaleString(Qt.locale(), "f", 0)
    }
    // A dropped or chosen file arrives as a file:// URL.
    function localPath(url) {
        const text = url.toString()
        return text.startsWith("file://") ? decodeURIComponent(text.slice(7)) : text
    }
    function choose(url) {
        page.importer.choose(localPath(url))
    }

    title: "Import a model"

    FileDialog {
        id: modelDialog
        title: "Choose a model file"
        nameFilters: ["GGUF models (*.gguf)", "All files (*)"]
        currentFolder: StandardPaths.writableLocation(StandardPaths.DownloadLocation)
        onAccepted: page.choose(selectedFile)
    }
    FileDialog {
        id: projectorDialog
        title: "Choose a vision projector (mmproj)"
        nameFilters: ["GGUF files (*.gguf)", "All files (*)"]
        currentFolder: page.chosen ? "file://" + page.r.path.slice(0, page.r.path.lastIndexOf("/")) : modelDialog.currentFolder
        onAccepted: page.importer.setProjector(page.localPath(selectedFile))
    }

    // Dropping a file anywhere on the page reviews it.
    DropArea {
        parent: page
        anchors.fill: parent
        enabled: !page.importing
        keys: ["text/uri-list"]
        onDropped: drop => {
            if (drop.hasUrls && drop.urls.length > 0) {
                page.tab = 0
                page.choose(drop.urls[0])
                drop.accept()
            }
        }
        Rectangle {
            anchors.fill: parent
            visible: parent.containsDrag
            color: Kirigami.ColorUtils.adjustColor(Kirigami.Theme.highlightColor, { alpha: -200 })
            border.color: Kirigami.Theme.highlightColor
            border.width: 2
        }
    }

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        QQC2.TabBar {
            id: tabs
            Layout.fillWidth: true
            currentIndex: page.tab
            onCurrentIndexChanged: page.tab = currentIndex
            QQC2.TabButton {
                text: "From a file"
                icon.name: "document-open"
            }
            QQC2.TabButton {
                text: "From Hugging Face"
                icon.name: "download"
            }
        }

        // ── From a file ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: tabs.currentIndex === 0
            spacing: Kirigami.Units.largeSpacing

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: page.serverDown
                type: Kirigami.MessageType.Warning
                text: "No Ollama server is running. Start one to import into it."
                actions: [
                    Kirigami.Action {
                        text: "Start server"
                        icon.name: "media-playback-start"
                        onTriggered: page.server.start()
                    }
                ]
            }

            // ── The last import ──
            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: ["done", "error", "cancelled"].includes(page.progress.state)
                type: page.progress.state === "done"
                    ? (page.progress.verification === "failed" ? Kirigami.MessageType.Warning : Kirigami.MessageType.Positive)
                    : page.progress.state === "cancelled" ? Kirigami.MessageType.Information
                    : Kirigami.MessageType.Error
                text: {
                    const p = page.progress
                    if (p.state === "cancelled") return "Import cancelled. Nothing was added to Ollama."
                    if (p.state === "error") return "The import failed: " + p.message
                    if (p.state !== "done") return ""
                    const copied = (p.copied > 0 ? " " + page.gib(p.copied) + " was copied." : " No disk space was used.")
                    + (p.deleted > 0 ? " The downloaded files were deleted (" + page.gib(p.deleted) + ")." : "")
                    return p.verification === "loaded" ? "Imported " + p.name + ". It loads and runs." + copied
                        : p.verification === "failed" ? "Imported " + p.name + ", but it doesn't load: " + p.message
                        : "Imported " + p.name + "." + copied
                }
                actions: [
                    Kirigami.Action {
                        text: "Chat with it"
                        icon.name: "dialog-messages"
                        visible: page.progress.state === "done" && page.progress.verification !== "failed"
                        onTriggered: applicationWindow().chatWith(page.progress.name)
                    },
                    Kirigami.Action {
                        text: "Tune it"
                        icon.name: "configure"
                        visible: page.progress.state === "done"
                        onTriggered: applicationWindow().showTuner(page.progress.name)
                    }
                ]
            }

            // ── Importing: at the top, where it's seen ──
            ColumnLayout {
                Layout.fillWidth: true
                visible: page.importing
                spacing: Kirigami.Units.smallSpacing

                RowLayout {
                    Layout.fillWidth: true
                    Kirigami.Heading {
                        level: 3
                        Layout.fillWidth: true
                        text: "Importing " + (page.progress.name ?? page.r.name ?? "") + "…"
                    }
                    QQC2.Button {
                        text: "Cancel"
                        icon.name: "dialog-cancel"
                        enabled: page.progress.cancellable !== false
                        QQC2.ToolTip.text: enabled ? "Stop; nothing is added to Ollama"
                            : "Ollama is creating the model now, which can't be stopped halfway"
                        QQC2.ToolTip.visible: hovered
                        onClicked: page.importer.cancel()
                    }
                }
                QQC2.ProgressBar {
                    Layout.fillWidth: true
                    from: 0
                    to: 1
                    indeterminate: !(page.progress.total > 0) || ["creating", "verifying"].includes(page.progress.stage)
                    value: page.progress.total > 0 ? page.progress.done / page.progress.total : 0
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    wrapMode: Text.Wrap
                    text: {
                        const p = page.progress
                        const pct = p.total > 0 ? " " + Math.floor(p.done * 100 / p.total) + "%" : ""
                        switch (p.stage) {
                        case "hashing": return "Checking " + p.file + " (a checksum, so Ollama can tell files apart)…" + pct
                        case "placed": return p.file + " is in the store."
                        case "uploading": return "Copying " + p.file + " to the server…" + pct
                        case "uploaded": return p.file + " is copied."
                        case "creating": return "Ollama is creating the model: " + p.file
                        case "verifying": return "Loading it once to check it runs…"
                        default: return "Starting…"
                        }
                    }
                }
            }

            // ── Nothing chosen yet ──
            Kirigami.PlaceholderMessage {
                Layout.fillWidth: true
                Layout.topMargin: Kirigami.Units.gridUnit * 3
                visible: !page.chosen
                icon.name: "document-import"
                text: "Drop a .gguf file here"
                explanation: "Or choose one you've downloaded. For a split model, any of its parts will do; Armillary finds the rest. You'll see what the model is and whether it fits before anything is imported."
                helpfulAction: Kirigami.Action {
                    text: "Choose a file…"
                    icon.name: "document-open"
                    onTriggered: modelDialog.open()
                }
            }

            // ── The chosen file ──
            RowLayout {
                Layout.fillWidth: true
                visible: page.chosen
                enabled: !page.importing
                Kirigami.Icon {
                    source: "application-octet-stream"
                    Layout.preferredWidth: Kirigami.Units.iconSizes.medium
                    Layout.preferredHeight: Kirigami.Units.iconSizes.medium
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    elide: Text.ElideMiddle
                    text: page.r.path ?? ""
                    QQC2.ToolTip.text: text
                    QQC2.ToolTip.visible: fileHover.hovered
                    HoverHandler { id: fileHover }
                }
                QQC2.BusyIndicator {
                    visible: page.importer.busy
                    running: visible
                    Layout.preferredHeight: Kirigami.Units.iconSizes.medium
                }
                QQC2.Button {
                    text: "Choose another…"
                    icon.name: "document-open"
                    onClicked: modelDialog.open()
                }
                QQC2.ToolButton {
                    icon.name: "edit-clear"
                    text: "Clear"
                    display: QQC2.AbstractButton.IconOnly
                    QQC2.ToolTip.text: text
                    QQC2.ToolTip.visible: hovered
                    onClicked: page.importer.choose("")
                }
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: !!page.r.error
                type: Kirigami.MessageType.Error
                text: page.r.error ?? ""
            }

            // ── What stops or needs a look ──
            Repeater {
                model: page.r.blockers ?? []
                Kirigami.InlineMessage {
                    required property string modelData
                    Layout.fillWidth: true
                    visible: true
                    type: Kirigami.MessageType.Error
                    text: modelData
                }
            }
            Repeater {
                model: page.r.warnings ?? []
                Kirigami.InlineMessage {
                    required property string modelData
                    Layout.fillWidth: true
                    visible: true
                    type: Kirigami.MessageType.Warning
                    text: modelData
                }
            }

            // ── The model ──
            Kirigami.FormLayout {
                Layout.fillWidth: true
                visible: page.reviewed
                enabled: !page.importing

                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Model"
                }
                QQC2.TextField {
                    id: nameField
                    Kirigami.FormData.label: "Import as:"
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 20
                    placeholderText: page.r.name ?? ""
                    onTextEdited: nameTimer.restart()
                    // A new file starts from its suggested name.
                    property string forPath: ""
                    Connections {
                        target: page.importer
                        function onReviewChanged() {
                            const path = page.r.path ?? ""
                            if (path !== nameField.forPath) {
                                nameField.text = ""
                                nameField.forPath = path
                            }
                        }
                    }
                    Timer {
                        id: nameTimer
                        interval: 300
                        onTriggered: page.importer.setName(nameField.text)
                    }
                }
                QQC2.Label {
                    visible: !!page.r.nameError
                    color: Kirigami.Theme.negativeTextColor
                    text: page.r.nameError ?? ""
                }
                Hint {
                    visible: !page.r.nameError
                    text: "Any local label you like; Ollama doesn't check it. Empty uses the suggestion, " + (page.r.name ?? "") + "."
                }
                QQC2.CheckBox {
                    visible: !!page.r.nameTaken
                    text: "Replace the existing model with this name"
                    checked: !!page.r.replace
                    onToggled: page.importer.setReplace(checked)
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Model:"
                    text: [page.model.title, page.model.architecture ? "(" + page.model.architecture + ")" : ""].filter(t => t).join(" ")
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Size:"
                    text: [page.model.parameters ? page.model.parameters + " parameters" : "",
                           page.model.quant,
                           page.gib(page.r.totalSize ?? 0) + " on disk",
                           page.model.parts ? "split in " + page.model.parts + " parts" : ""].filter(t => t).join(", ")
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Trained context:"
                    text: page.model.trainedContext ? page.tokens(page.model.trainedContext) + " tokens" : "unknown"
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Chat template:"
                    text: page.model.chatTemplate ? "included" : "missing; chat won't work properly"
                    color: page.model.chatTemplate ? Kirigami.Theme.textColor : Kirigami.Theme.neutralTextColor
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Your Ollama:"
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    wrapMode: Text.Wrap
                    color: page.r.support === "notMentioned" ? Kirigami.Theme.neutralTextColor : Kirigami.Theme.textColor
                    text: {
                        const v = page.r.serverVersion ? "Ollama " + page.r.serverVersion : "Ollama"
                        const arch = page.model.architecture ?? "this architecture"
                        if (!page.r.serverVersion) return "no server is answering"
                        return page.r.support === "mentioned" ? v + " knows " + arch + "."
                            : page.r.support === "notMentioned" ? v + " doesn't mention " + arch + ", so it most likely needs updating first."
                            : v + "; whether it knows " + arch + " couldn't be checked."
                    }
                }

                // ── Vision ──
                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Image input"
                    visible: !page.model.isProjector
                }
                RowLayout {
                    Kirigami.FormData.label: "Projector:"
                    visible: !page.model.isProjector
                    QQC2.Label {
                        Layout.fillWidth: true
                        Layout.maximumWidth: Kirigami.Units.gridUnit * 20
                        elide: Text.ElideMiddle
                        text: page.r.projector ? page.r.projector.slice(page.r.projector.lastIndexOf("/") + 1)
                            : page.r.projectorNearby ? "None; one is next to the model"
                            : "None (text only)"
                    }
                    QQC2.Button {
                        visible: !page.r.projector && !!page.r.projectorNearby
                        text: "Add it"
                        icon.name: "list-add"
                        QQC2.ToolTip.text: page.r.projectorNearby ?? ""
                        QQC2.ToolTip.visible: hovered
                        onClicked: page.importer.setProjector(page.r.projectorNearby)
                    }
                    QQC2.Button {
                        text: page.r.projector ? "Change…" : "Choose…"
                        icon.name: "document-open"
                        onClicked: projectorDialog.open()
                    }
                    QQC2.ToolButton {
                        visible: !!page.r.projector
                        icon.name: "list-remove"
                        text: "Remove"
                        display: QQC2.AbstractButton.IconOnly
                        QQC2.ToolTip.text: "Import without image input"
                        QQC2.ToolTip.visible: hovered
                        onClicked: page.importer.setProjector("")
                    }
                }
                Hint {
                    visible: !page.model.isProjector
                    text: "Vision models come with a separate mmproj file that lets them read images. Without it the model still works, for text only."
                }

                // ── Will it fit ──
                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Will it fit?"
                    visible: page.r.estimate !== null
                }
                Hint {
                    visible: !!page.r.estimate && page.r.estimate.context !== undefined
                    text: !page.r.estimate || page.r.estimate.context === undefined ? ""
                        : "At the context Ollama gives it by default on your GPU (" + page.tokens(page.r.estimate.context)
                          + " tokens). You can change that after importing, on the Tune page."
                }
                MemoryPanel {
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    visible: page.r.estimate !== null
                    compact: true
                    r: page.r.estimate ?? ({})
                }

                // ── Into the store ──
                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Into Ollama's store"
                }
                // Plain labels, not Repeaters: FormLayout warns when a
                // Repeater inside it removes items.
                QQC2.Label {
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    wrapMode: Text.Wrap
                    text: (page.r.files ?? []).map(f => f.name + (f.projector ? " (projector)" : "") + ", "
                        + page.gib(f.size) + ": " + f.methodText + ".").join("\n")
                }
                Hint {
                    visible: !!page.r.space
                    text: !page.r.space ? ""
                        : page.r.space.needed > 0
                            ? "Up to " + page.gib(page.r.space.needed) + " may be copied; " + page.gib(page.r.space.free) + " is free."
                            : "No copy needed: the store shares the file's data. " + page.gib(page.r.space.free) + " is free."
                }
                QQC2.CheckBox {
                    visible: !!page.r.downloaded
                    text: "Delete the downloaded files after importing"
                    checked: !!page.r.deleteAfter
                    onToggled: page.importer.setDeleteAfter(checked)
                }
                Hint {
                    visible: !!page.r.downloaded
                    text: (page.r.space?.needed ?? 0) > 0
                        ? "Ollama keeps its own copy, so the download is only worth keeping if you want the GGUF file for something else. Kept anyway if the model doesn't load."
                        : "Ollama shares the data with the download, so keeping it costs no space. Deleting it is safe too."
                }
                Hint {
                    visible: (page.r.notes ?? []).length > 0
                    text: (page.r.notes ?? []).map(n => "• " + n).join("\n")
                }
            }

            // ── Advanced ──
            QQC2.CheckBox {
                id: advanced
                visible: page.reviewed
                text: "Show advanced settings"
            }
            ColumnLayout {
                Layout.fillWidth: true
                visible: page.reviewed && advanced.checked
                enabled: !page.importing
                spacing: Kirigami.Units.smallSpacing

                QQC2.CheckBox {
                    text: "Allow hardlinks when reflinks aren't available"
                    checked: !!page.r.hardlinks
                    onToggled: page.importer.setHardlinks(checked)
                }
                Hint {
                    text: "A reflink shares the file's data with the store without risk. A hardlink makes the store's copy and your file the same file: no space is used, but editing or truncating your file would change the model too. Without either, the file is copied."
                }
                RowLayout {
                    Kirigami.Heading { level: 3; text: "Modelfile"; Layout.fillWidth: true }
                    QQC2.Button {
                        text: "Copy"
                        icon.name: "edit-copy"
                        onClicked: { modelfileText.selectAll(); modelfileText.copy(); modelfileText.deselect() }
                    }
                }
                Hint {
                    text: "What Armillary asks Ollama to create. Saved as a file, `ollama create <name> -f <file>` does the same import by hand."
                }
                QQC2.TextArea {
                    id: modelfileText
                    Layout.fillWidth: true
                    readOnly: true
                    selectByMouse: true
                    font.family: "monospace"
                    text: page.r.modelfile ?? ""
                }
            }

            // ── Import ──
            Kirigami.Separator {
                Layout.fillWidth: true
                visible: page.reviewed || page.importing
            }
            RowLayout {
                Layout.fillWidth: true
                visible: page.reviewed && !page.importing
                QQC2.CheckBox {
                    id: verify
                    checked: true
                    text: "Load it once afterwards to check it runs"
                }
                Item { Layout.fillWidth: true }
                QQC2.Button {
                    text: (page.r.warnings ?? []).length > 0 ? "Import anyway" : "Import"
                    icon.name: "document-import"
                    highlighted: true
                    enabled: page.canImport
                    QQC2.ToolTip.text: !page.r.canImport ? "Fix what's marked above first"
                        : page.r.nameTaken && !page.r.replace ? "Choose another name, or tick Replace"
                        : (page.r.warnings ?? []).length > 0 ? "Import despite the warnings above"
                        : "Import into Ollama"
                    QQC2.ToolTip.visible: hovered
                    onClicked: {
                        if (page.r.nameTaken)
                            confirmReplace.open()
                        else
                            page.importer.startImport(verify.checked)
                    }
                }
            }
        }

        // ── From Hugging Face ──
        HubPane {
            Layout.fillWidth: true
            visible: tabs.currentIndex === 1
            hub: page.hub
        }
    }

    Kirigami.PromptDialog {
        id: confirmReplace
        title: "Replace " + (page.r.name ?? "") + "?"
        subtitle: "The model with this name is replaced by the one in this file. Chats that used it will use the new one."
        standardButtons: Kirigami.Dialog.Ok | Kirigami.Dialog.Cancel
        onAccepted: page.importer.startImport(verify.checked)
    }

    component Hint: QQC2.Label {
        Layout.fillWidth: true
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        wrapMode: Text.Wrap
        opacity: 0.7
        font: Kirigami.Theme.smallFont
    }
}
