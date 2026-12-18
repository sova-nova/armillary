import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

// Whether a model fits, and the planner's memory bar: the GPU split into
// the desktop, weights, KV cache, recurrent state and compute. `r` is the
// planner's result. `compact` drops the GPU name and uses a plain line
// for the verdict, for small spaces like the chat's context popover.
ColumnLayout {
    id: panel

    property var r: ({})
    property bool compact: false
    readonly property bool ready: r.total !== undefined

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(bytes < 1073741824 ? 2 : 1) + " GiB"
    }

    readonly property int fitType: !ready ? Kirigami.MessageType.Information
        : r.fit === "gpu" ? Kirigami.MessageType.Positive
        : r.fit === "spills" ? Kirigami.MessageType.Warning
        : Kirigami.MessageType.Error
    readonly property string fitText: !ready ? ""
        : r.fit === "gpu" ? "Fits on the GPU, with " + gib(r.headroom) + " kept free."
        : r.fit === "spills" ? "About " + gib(r.spill) + " won't fit on the GPU and would run on the CPU, so answers will be slower."
        : "Too big for GPU memory and RAM together."

    readonly property color weightsColor: Kirigami.Theme.highlightColor
    readonly property color kvColor: Kirigami.Theme.positiveTextColor
    readonly property color stateColor: Kirigami.Theme.linkColor
    readonly property color computeColor: Kirigami.Theme.neutralTextColor
    readonly property color otherColor: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.35)

    spacing: Kirigami.Units.smallSpacing

    Kirigami.InlineMessage {
        Layout.fillWidth: true
        visible: !!panel.r.error
        type: Kirigami.MessageType.Error
        text: panel.r.error ?? ""
    }

    Kirigami.InlineMessage {
        Layout.fillWidth: true
        visible: panel.ready && !panel.compact
        type: panel.fitType
        text: panel.fitText
    }
    QQC2.Label {
        Layout.fillWidth: true
        Layout.preferredWidth: 0
        visible: panel.ready && panel.compact
        wrapMode: Text.Wrap
        color: panel.r.fit === "gpu" ? Kirigami.Theme.positiveTextColor
            : panel.r.fit === "spills" ? Kirigami.Theme.neutralTextColor
            : Kirigami.Theme.negativeTextColor
        text: panel.fitText
    }

    SegmentBar {
        Layout.fillWidth: true
        visible: panel.ready
        title: panel.compact ? "" : (panel.ready && panel.r.gpu ? panel.r.gpu.name : "Estimated memory")
        total: !panel.ready ? 0 : panel.r.gpu ? panel.r.gpu.total : panel.r.total
        segments: !panel.ready ? [] : [
            { label: "Desktop and other apps", bytes: panel.r.gpu ? panel.r.gpu.total - panel.r.gpuForModels : 0, color: panel.otherColor },
            { label: "Weights", bytes: panel.r.weights, color: panel.weightsColor },
            { label: "KV cache", bytes: panel.r.kvCache, color: panel.kvColor },
            { label: "Recurrent state", bytes: panel.r.recurrentState, color: panel.stateColor },
            { label: "Compute (allowance)", bytes: panel.r.compute, color: panel.computeColor },
        ]
    }
}
