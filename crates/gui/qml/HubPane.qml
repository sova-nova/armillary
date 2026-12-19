import QtCore
import QtQuick
import QtQuick.Dialogs
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// The "From Hugging Face" tab of the Import page. Search public GGUF
// repos, open one, choose a quant, and see what it is and whether your
// Ollama can run it, read from the file's header on Hugging Face, before
// downloading anything. A download runs in the background; when it is
// done, the window hands the file to the "From a file" review.
ColumnLayout {
    id: pane

    required property HubBrowser hub
    readonly property var results: JSON.parse(hub.results)
    readonly property var repo: JSON.parse(hub.repo)
    readonly property var review: JSON.parse(hub.review)
    readonly property bool repoOpen: repo.id !== undefined
    readonly property bool repoLoaded: repo.quants !== undefined
    readonly property var model: review.model ?? {}
    readonly property var projectors: repo.projectors ?? []
    readonly property var progress: JSON.parse(hub.download)
    readonly property var unfinished: JSON.parse(hub.unfinished)
    readonly property var destination: review.destination ?? null
    readonly property bool enoughSpace: !destination || destination.free === null || destination.free === undefined
        || destination.free >= destination.remaining
    readonly property bool canDownload: !hub.downloading && !hub.reviewing && review.label !== undefined
        && !review.error && (review.blockers ?? []).length === 0 && !!destination && enoughSpace
    // The image input to bring back when the checkbox is ticked again.
    property string lastProjector: ""

    spacing: Kirigami.Units.largeSpacing

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(bytes < 1073741824 ? 2 : 1) + " GiB"
    }
    function tokens(n) {
        return Number(n).toLocaleString(Qt.locale(), "f", 0)
    }
    // 6185830 → "6.2M"
    function count(n) {
        return n >= 1e9 ? (n / 1e9).toFixed(1) + "B"
            : n >= 1e6 ? (n / 1e6).toFixed(1) + "M"
            : n >= 1e3 ? (n / 1e3).toFixed(1) + "k"
            : String(n)
    }

    // The first visit shows the most downloaded GGUF models.
    onVisibleChanged: {
        if (!visible)
            return
        hub.refreshUnfinished()
        if (hub.results === "{}" && !repoOpen)
            hub.search("")
    }

    FolderDialog {
        id: folderDialog
        title: "Where to save downloaded models"
        currentFolder: StandardPaths.writableLocation(StandardPaths.HomeLocation)
        onAccepted: {
            const text = selectedFolder.toString()
            pane.hub.setDownloadFolder(text.startsWith("file://") ? decodeURIComponent(text.slice(7)) : text)
        }
    }

    // ── Downloading: at the top, where it's seen ──
    ColumnLayout {
        Layout.fillWidth: true
        visible: pane.hub.downloading
        spacing: Kirigami.Units.smallSpacing

        RowLayout {
            Layout.fillWidth: true
            Kirigami.Heading {
                level: 3
                Layout.fillWidth: true
                elide: Text.ElideMiddle
                text: "Downloading " + (pane.progress.repo ?? "") + " " + (pane.progress.label ?? "") + "…"
            }
            QQC2.Button {
                text: "Stop"
                icon.name: "media-playback-stop"
                QQC2.ToolTip.text: "Stop for now; what has arrived is kept, and the download resumes from there"
                QQC2.ToolTip.visible: hovered
                onClicked: pane.hub.cancelDownload()
            }
        }
        QQC2.ProgressBar {
            Layout.fillWidth: true
            from: 0
            to: 1
            indeterminate: pane.progress.stage === "starting"
            value: pane.progress.stage === "checking" ? (pane.progress.total > 0 ? pane.progress.done / pane.progress.total : 0)
                : pane.progress.allTotal > 0 ? pane.progress.allDone / pane.progress.allTotal : 0
        }
        QQC2.Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            text: {
                const p = pane.progress
                switch (p.stage) {
                case "checking": return "Checking what was already downloaded of " + p.file + "… "
                    + Math.floor(p.done * 100 / Math.max(1, p.total)) + "%"
                case "downloading": return p.file + ": " + Math.floor(p.done * 100 / Math.max(1, p.total)) + "%, "
                    + pane.gib(p.allDone) + " of " + pane.gib(p.allTotal) + " in all"
                default: return "Starting…"
                }
            }
        }
    }

    // ── The last download ──
    Kirigami.InlineMessage {
        Layout.fillWidth: true
        visible: !pane.hub.downloading && ["done", "error", "cancelled"].includes(pane.progress.state)
        type: pane.progress.state === "done" ? Kirigami.MessageType.Positive
            : pane.progress.state === "cancelled" ? Kirigami.MessageType.Information
            : Kirigami.MessageType.Error
        text: {
            const p = pane.progress
            if (p.state === "done") return "Downloaded " + p.repo + " " + p.label + " and checked it against Hugging Face's checksums."
            if (p.state === "cancelled") return "Download stopped. What has arrived is kept; download it again to carry on from there."
            return "The download failed: " + (p.message ?? "")
        }
        actions: [
            Kirigami.Action {
                text: "Review and import"
                icon.name: "document-import"
                visible: pane.progress.state === "done"
                onTriggered: applicationWindow().reviewDownload()
            },
            Kirigami.Action {
                text: "Discard and start again"
                icon.name: "view-refresh"
                visible: pane.progress.state === "error" && !!pane.progress.changed
                onTriggered: pane.hub.restartDownload()
            }
        ]
    }

    // ── Search ──
    RowLayout {
        Layout.fillWidth: true
        Kirigami.SearchField {
            id: searchField
            Layout.fillWidth: true
            placeholderText: "Search Hugging Face, or paste a link to a model"
            // Search on Enter, not on every keystroke: the Hub limits
            // how often it may be asked.
            autoAccept: false
            onAccepted: pane.hub.search(text)
        }
        QQC2.Button {
            text: "Search"
            icon.name: "search"
            onClicked: pane.hub.search(searchField.text)
        }
    }

    // ── Results ──
    ColumnLayout {
        Layout.fillWidth: true
        visible: !pane.repoOpen
        spacing: 0

        // ── Unfinished downloads ──
        Kirigami.Heading {
            level: 3
            visible: pane.unfinished.length > 0
            text: "Unfinished downloads"
        }
        Repeater {
            model: pane.unfinished
            QQC2.ItemDelegate {
                required property var modelData
                Layout.fillWidth: true
                // Resuming opens the model, so it is checked first.
                onClicked: pane.hub.resume(modelData.part)
                contentItem: RowLayout {
                    spacing: Kirigami.Units.largeSpacing
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 0
                        QQC2.Label {
                            Layout.fillWidth: true
                            elide: Text.ElideMiddle
                            text: modelData.repo + " · " + modelData.path
                        }
                        QQC2.Label {
                            Layout.fillWidth: true
                            opacity: 0.7
                            font: Kirigami.Theme.smallFont
                            text: pane.gib(modelData.done) + " of " + pane.gib(modelData.size) + " downloaded"
                        }
                    }
                    QQC2.Button {
                        text: "Resume…"
                        icon.name: "media-playback-start"
                        onClicked: pane.hub.resume(modelData.part)
                    }
                    QQC2.ToolButton {
                        icon.name: "edit-delete"
                        text: "Discard"
                        display: QQC2.AbstractButton.IconOnly
                        QQC2.ToolTip.text: "Delete what was downloaded of this file"
                        QQC2.ToolTip.visible: hovered
                        onClicked: pane.hub.discard(modelData.part)
                    }
                }
            }
        }
        Item {
            visible: pane.unfinished.length > 0
            implicitHeight: Kirigami.Units.largeSpacing
        }

        Hint {
            Layout.bottomMargin: Kirigami.Units.smallSpacing
            text: pane.results.query ? "GGUF models matching \u201c" + pane.results.query + "\u201d, most downloaded first."
                : "The most downloaded GGUF models. Only public ones can be downloaded for now."
        }
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!pane.results.error
            type: Kirigami.MessageType.Error
            text: pane.results.error ?? ""
        }
        Kirigami.PlaceholderMessage {
            Layout.fillWidth: true
            Layout.topMargin: Kirigami.Units.gridUnit * 2
            visible: !pane.hub.searching && !pane.results.error && (pane.results.repos ?? []).length === 0
                && pane.results.query !== undefined
            icon.name: "search"
            text: "No GGUF models match"
            explanation: "Try fewer words, or paste the link of a model page on Hugging Face."
        }
        Repeater {
            model: pane.results.repos ?? []
            QQC2.ItemDelegate {
                required property var modelData
                Layout.fillWidth: true
                onClicked: pane.hub.openRepo(modelData.id)
                contentItem: RowLayout {
                    spacing: Kirigami.Units.largeSpacing
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 0
                        QQC2.Label {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            text: modelData.id
                        }
                        QQC2.Label {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            opacity: 0.7
                            font: Kirigami.Theme.smallFont
                            text: pane.count(modelData.downloads) + " downloads · " + pane.count(modelData.likes)
                                + " likes · updated " + modelData.updated
                        }
                    }
                    QQC2.Label {
                        visible: modelData.gated
                        text: "needs login"
                        color: Kirigami.Theme.neutralTextColor
                        font: Kirigami.Theme.smallFont
                    }
                    Kirigami.Icon {
                        source: "go-next"
                        Layout.preferredWidth: Kirigami.Units.iconSizes.small
                        Layout.preferredHeight: Kirigami.Units.iconSizes.small
                    }
                }
            }
        }
        QQC2.BusyIndicator {
            Layout.alignment: Qt.AlignHCenter
            visible: pane.hub.searching
            running: visible
        }
        QQC2.Button {
            Layout.alignment: Qt.AlignHCenter
            Layout.topMargin: Kirigami.Units.smallSpacing
            visible: !!pane.results.more && !pane.hub.searching
            text: "More results"
            onClicked: pane.hub.more()
        }
    }

    // ── A repo ──
    ColumnLayout {
        Layout.fillWidth: true
        visible: pane.repoOpen
        spacing: Kirigami.Units.largeSpacing

        RowLayout {
            Layout.fillWidth: true
            QQC2.ToolButton {
                icon.name: "go-previous"
                text: "Back to the results"
                display: QQC2.AbstractButton.IconOnly
                QQC2.ToolTip.text: text
                QQC2.ToolTip.visible: hovered
                onClicked: pane.hub.closeRepo()
            }
            Kirigami.Heading {
                level: 2
                Layout.fillWidth: true
                elide: Text.ElideMiddle
                text: pane.repo.id ?? ""
            }
            QQC2.BusyIndicator {
                visible: pane.hub.loading
                running: visible
                Layout.preferredHeight: Kirigami.Units.iconSizes.medium
            }
            QQC2.Button {
                visible: !!pane.repo.url
                text: "View on Hugging Face"
                icon.name: "internet-web-browser"
                onClicked: Qt.openUrlExternally(pane.repo.url)
            }
        }
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!pane.repo.error
            type: Kirigami.MessageType.Error
            text: pane.repo.error ?? ""
        }
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!pane.repo.gated
            type: Kirigami.MessageType.Warning
            text: "This model needs a Hugging Face login and an accepted license. Armillary only downloads public models for now; you can ask for access on its page."
        }
        Kirigami.PlaceholderMessage {
            Layout.fillWidth: true
            visible: pane.repoLoaded && pane.repo.quants.length === 0 && !pane.repo.gated
            icon.name: "dialog-information"
            text: "Nothing here Ollama can import"
            explanation: "This repo has no complete GGUF model files."
        }

        // ── Quants ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: pane.repoLoaded && pane.repo.quants.length > 0
            spacing: 0

            Kirigami.Heading {
                level: 3
                text: "Choose a quant"
            }
            Hint {
                Layout.bottomMargin: Kirigami.Units.smallSpacing
                text: "Smaller quants use less memory and run faster; larger ones stay closer to the original model. The badge is a rough guess from the file size and the "
                    + pane.gib(pane.repo.gpuFree ?? 0) + " of GPU memory free now; the check below is exact."
            }
            QQC2.ButtonGroup {
                id: quantGroup
            }
            // A list of its own, a dozen rows high, so the review below
            // stays in reach even for repos with 25 quants.
            ListView {
                id: quantList
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(contentHeight, Kirigami.Units.gridUnit * 18)
                clip: true
                model: pane.repo.quants ?? []
                QQC2.ScrollBar.vertical: QQC2.ScrollBar {
                    id: quantScroll
                }
                // Start with the chosen quant in view.
                onCountChanged: Qt.callLater(() => {
                    const i = (pane.repo.quants ?? []).findIndex(q => q.label === pane.hub.quant)
                    if (i >= 0)
                        positionViewAtIndex(i, ListView.Center)
                })
                delegate: QQC2.RadioDelegate {
                    required property var modelData
                    // Leave room for the scroll bar.
                    width: ListView.view.width - (quantScroll.visible ? quantScroll.width : 0)
                    enabled: !pane.repo.gated
                    checked: modelData.label === pane.hub.quant
                    QQC2.ButtonGroup.group: quantGroup
                    onClicked: pane.hub.selectQuant(modelData.label)
                    contentItem: RowLayout {
                        spacing: Kirigami.Units.largeSpacing
                        QQC2.Label {
                            text: modelData.label
                            font.weight: modelData.label === pane.repo.recommended ? Font.DemiBold : Font.Normal
                        }
                        QQC2.Label {
                            visible: modelData.label === pane.repo.recommended
                            text: "recommended"
                            opacity: 0.7
                            font: Kirigami.Theme.smallFont
                        }
                        Item { Layout.fillWidth: true }
                        QQC2.Label {
                            text: pane.gib(modelData.size) + (modelData.files > 1 ? ", " + modelData.files + " files" : "")
                            opacity: 0.8
                        }
                        QQC2.Label {
                            Layout.preferredWidth: Kirigami.Units.gridUnit * 6
                            horizontalAlignment: Text.AlignRight
                            font: Kirigami.Theme.smallFont
                            text: modelData.fit === "gpu" ? "fits on GPU"
                                : modelData.fit === "spills" ? "partly on CPU" : "too big"
                            color: modelData.fit === "gpu" ? Kirigami.Theme.positiveTextColor
                                : modelData.fit === "spills" ? Kirigami.Theme.neutralTextColor
                                : Kirigami.Theme.negativeTextColor
                        }
                    }
                }
            }
        }

        // ── Image input ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: pane.projectors.length > 0 && !pane.repo.gated
            spacing: Kirigami.Units.smallSpacing

            RowLayout {
                QQC2.CheckBox {
                    id: withProjector
                    text: "Also download image input"
                    checked: pane.hub.projector !== ""
                    onToggled: {
                        if (checked) {
                            const fallback = pane.projectors.find(p => p.label === "F16") ?? pane.projectors[0]
                            pane.hub.selectProjector(pane.lastProjector || fallback.label)
                        } else {
                            pane.lastProjector = pane.hub.projector
                            pane.hub.selectProjector("")
                        }
                    }
                }
                QQC2.ComboBox {
                    enabled: withProjector.checked
                    model: pane.projectors.map(p => p.label + " (" + pane.gib(p.size) + ")")
                    currentIndex: Math.max(0, pane.projectors.findIndex(p => p.label === pane.hub.projector))
                    onActivated: index => pane.hub.selectProjector(pane.projectors[index].label)
                }
            }
            Hint {
                text: "Vision models need this separate mmproj file to read images. Without it the model still works, for text only."
            }
        }

        // ── Before you download ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: pane.hub.reviewing || pane.review.label !== undefined
            spacing: Kirigami.Units.largeSpacing

            RowLayout {
                Kirigami.Heading {
                    level: 3
                    Layout.fillWidth: true
                    text: "Before you download " + (pane.hub.quant || "")
                }
                QQC2.BusyIndicator {
                    visible: pane.hub.reviewing
                    running: visible
                    Layout.preferredHeight: Kirigami.Units.iconSizes.medium
                }
            }
            Hint {
                visible: pane.hub.reviewing && pane.review.label === undefined
                text: "Reading the model's header from Hugging Face (a few MB, not the whole file)…"
            }
            Kirigami.InlineMessage {
                Layout.fillWidth: true
                visible: !!pane.review.error
                type: Kirigami.MessageType.Error
                text: "Couldn't check this file: " + (pane.review.error ?? "")
            }
            Repeater {
                model: pane.review.blockers ?? []
                Kirigami.InlineMessage {
                    required property string modelData
                    Layout.fillWidth: true
                    visible: true
                    type: Kirigami.MessageType.Error
                    text: modelData
                }
            }
            Repeater {
                model: pane.review.warnings ?? []
                Kirigami.InlineMessage {
                    required property string modelData
                    Layout.fillWidth: true
                    visible: true
                    type: Kirigami.MessageType.Warning
                    text: modelData
                }
            }

            Kirigami.FormLayout {
                Layout.fillWidth: true
                visible: pane.review.label !== undefined && !pane.review.error
                opacity: pane.hub.reviewing ? 0.5 : 1

                QQC2.Label {
                    Kirigami.FormData.label: "Model:"
                    visible: pane.model.architecture !== undefined
                    text: [pane.model.title, pane.model.architecture ? "(" + pane.model.architecture + ")" : ""].filter(t => t).join(" ")
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Size:"
                    text: [pane.model.parameters ? pane.model.parameters + " parameters" : "",
                           pane.model.quant,
                           pane.gib(pane.review.totalSize ?? 0) + " to download",
                           pane.review.parts > 1 ? "in " + pane.review.parts + " parts" : ""].filter(t => t).join(", ")
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Trained context:"
                    visible: pane.model.architecture !== undefined
                    text: pane.model.trainedContext ? pane.tokens(pane.model.trainedContext) + " tokens" : "unknown"
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Chat template:"
                    visible: pane.model.architecture !== undefined
                    text: pane.model.chatTemplate ? "included" : "missing; chat won't work properly"
                    color: pane.model.chatTemplate ? Kirigami.Theme.textColor : Kirigami.Theme.neutralTextColor
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Your Ollama:"
                    visible: pane.model.architecture !== undefined
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    wrapMode: Text.Wrap
                    color: pane.review.support === "notMentioned" ? Kirigami.Theme.neutralTextColor : Kirigami.Theme.textColor
                    text: {
                        const v = "Ollama " + (pane.review.serverVersion ?? "")
                        const arch = pane.model.architecture ?? "this architecture"
                        if (!pane.review.serverVersion) return "no server is answering, so this can't be checked yet"
                        return pane.review.support === "mentioned" ? v + " knows " + arch + "."
                            : pane.review.support === "notMentioned" ? v + " doesn't mention " + arch + ", so it most likely needs updating first."
                            : v + "; whether it knows " + arch + " couldn't be checked."
                    }
                }

                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Will it fit?"
                    visible: !!pane.review.estimate
                }
                Hint {
                    visible: !!pane.review.estimate && pane.review.estimate.context !== undefined
                    text: !pane.review.estimate || pane.review.estimate.context === undefined ? ""
                        : "At the context Ollama gives it by default on your GPU (" + pane.tokens(pane.review.estimate.context)
                          + " tokens). You can change that after importing, on the Tune page."
                }
                MemoryPanel {
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    visible: !!pane.review.estimate
                    compact: true
                    r: pane.review.estimate ?? ({})
                }

                Kirigami.Separator {
                    Kirigami.FormData.isSection: true
                    Kirigami.FormData.label: "Download"
                    visible: !!pane.review.destination
                }
                RowLayout {
                    Kirigami.FormData.label: "Saves to:"
                    visible: !!pane.review.destination
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    QQC2.Label {
                        Layout.fillWidth: true
                        elide: Text.ElideMiddle
                        text: pane.review.destination?.folder ?? ""
                    }
                    QQC2.Button {
                        text: "Change…"
                        icon.name: "folder-open"
                        enabled: !pane.hub.downloading
                        QQC2.ToolTip.text: "Choose where downloads go (now " + pane.hub.folder + "); each model gets a folder inside"
                        QQC2.ToolTip.visible: hovered
                        onClicked: folderDialog.open()
                    }
                }
                Hint {
                    visible: !!pane.review.destination
                    color: pane.enoughSpace ? Kirigami.Theme.textColor : Kirigami.Theme.negativeTextColor
                    text: {
                        const d = pane.review.destination
                        if (!d) return ""
                        const free = d.free !== null && d.free !== undefined ? "; " + pane.gib(d.free) + " is free" : ""
                        return d.remaining === 0 ? "Already downloaded and verified."
                            : d.remaining < d.total ? pane.gib(d.remaining) + " left to download" + free + "."
                            : pane.gib(d.remaining) + " to download" + free + "."
                    }
                }
            }
            Hint {
                visible: (pane.review.notes ?? []).length > 0
                text: (pane.review.notes ?? []).map(n => "• " + n).join("\n")
            }

            Kirigami.Separator {
                Layout.fillWidth: true
            }
            RowLayout {
                Layout.fillWidth: true
                Hint {
                    text: "Each file is checked against the checksum Hugging Face publishes. Afterwards you review it once more and import it."
                }
                QQC2.Button {
                    readonly property var d: pane.destination ?? {}
                    text: d.remaining === 0 ? "Review and import"
                        : d.remaining < d.total ? "Resume download"
                        : (pane.review.warnings ?? []).length > 0 ? "Download anyway" : "Download"
                    icon.name: d.remaining === 0 ? "document-import" : "download"
                    highlighted: true
                    enabled: pane.canDownload
                    QQC2.ToolTip.text: pane.hub.downloading ? "Another download is running; one at a time"
                        : (pane.review.blockers ?? []).length > 0 ? "This file isn't one to download; see above"
                        : !pane.enoughSpace ? "Not enough free space in the download folder"
                        : "Download " + pane.gib(d.remaining ?? 0) + " into " + (d.folder ?? "")
                    QQC2.ToolTip.visible: hovered
                    onClicked: pane.hub.startDownload()
                }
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
