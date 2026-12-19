import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// The "From Hugging Face" tab of the Import page. Search public GGUF
// repos, open one, choose a quant, and see what it is and whether your
// Ollama can run it, read from the file's header on Hugging Face, before
// downloading anything.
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
        if (visible && hub.results === "{}" && !repoOpen)
            hub.search("")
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
                QQC2.Label {
                    Kirigami.FormData.label: "Saves to:"
                    visible: !!pane.review.destination
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 30
                    elide: Text.ElideMiddle
                    text: pane.review.destination?.folder ?? ""
                }
                Hint {
                    visible: !!pane.review.destination
                    text: {
                        const d = pane.review.destination
                        if (!d) return ""
                        const free = d.free !== null && d.free !== undefined ? "; " + pane.gib(d.free) + " is free" : ""
                        return d.remaining === 0 ? "Already downloaded and verified."
                            : pane.gib(d.remaining) + " to download" + free + "."
                    }
                }
            }
            Hint {
                visible: (pane.review.notes ?? []).length > 0
                text: (pane.review.notes ?? []).map(n => "• " + n).join("\n")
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
