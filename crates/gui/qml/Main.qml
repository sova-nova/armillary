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

    property string currentPage: "overview"

    function showOverview() {
        currentPage = "overview"
        pageStack.clear()
        pageStack.push(overviewPage)
    }

    function showPlanner(model, context) {
        if (model) {
            planner.model = model
            planner.context = context ?? 0
        }
        currentPage = "plan"
        pageStack.clear()
        pageStack.push(planPage, { planner: planner })
        planner.reload()
    }

    function showTuner(model, context) {
        currentPage = "tune"
        pageStack.clear()
        pageStack.push(tunePage, { tuner: tuner, planner: planner, pendingContext: context ?? 0 })
        if (model)
            tuner.model = model
        planner.reload()
    }

    globalDrawer: Kirigami.GlobalDrawer {
        isMenu: false
        modal: !root.wideScreen
        collapsible: true
        collapsed: !root.wideScreen
        showHeaderWhenCollapsed: true
        actions: [
            Kirigami.Action {
                text: "Overview"
                icon.name: "view-list-details"
                checkable: true
                checked: root.currentPage === "overview"
                onTriggered: root.showOverview()
            },
            Kirigami.Action {
                text: "Plan a model"
                icon.name: "view-statistics"
                checkable: true
                checked: root.currentPage === "plan"
                onTriggered: root.showPlanner("")
            },
            Kirigami.Action {
                text: "Tune a model"
                icon.name: "configure"
                checkable: true
                checked: root.currentPage === "tune"
                onTriggered: root.showTuner("")
            }
        ]
    }

    Component {
        id: planPage
        PlanPage {}
    }

    Component {
        id: tunePage
        TunePage {}
    }

    readonly property var snap: JSON.parse(live.snapshot)
    readonly property var models: snap.models ?? []
    readonly property var gpus: snap.gpus ?? []
    readonly property real modelsInVram: models.reduce((sum, m) => sum + m.sizeVram, 0)
    readonly property real modelsInRam: models.reduce((sum, m) => sum + m.size - m.sizeVram, 0)

    pageStack.initialPage: overviewPage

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
                                text: "Plan"
                                icon.name: "view-statistics"
                                QQC2.ToolTip.text: "Estimate memory for this model at other context sizes"
                                QQC2.ToolTip.visible: hovered
                                onClicked: root.showPlanner(card.modelData.name)
                            }

                            QQC2.Button {
                                text: "Tune"
                                icon.name: "configure"
                                QQC2.ToolTip.text: "Change this model's settings and save them as a variant"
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
