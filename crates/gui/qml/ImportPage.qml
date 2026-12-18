import QtCore
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import QtQuick.Dialogs
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Import a GGUF file you already have into Ollama. Choosing a file shows
// a review first: what the model is, whether your Ollama can run it,
// whether it fits, and how it gets into the store. Nothing changes until
// you import it.
Kirigami.ScrollablePage {
    id: page

    required property Importer importer
    required property ServerControl server
    readonly property var r: JSON.parse(importer.review)
    readonly property bool chosen: r.path !== undefined
    readonly property bool reviewed: r.name !== undefined
    readonly property var model: r.model ?? {}
    readonly property bool serverDown: server.state === "stopped" || server.state === "exited"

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
        keys: ["text/uri-list"]
        onDropped: drop => {
            if (drop.hasUrls && drop.urls.length > 0) {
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
    }

    component Hint: QQC2.Label {
        Layout.fillWidth: true
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        wrapMode: Text.Wrap
        opacity: 0.7
        font: Kirigami.Theme.smallFont
    }
}
