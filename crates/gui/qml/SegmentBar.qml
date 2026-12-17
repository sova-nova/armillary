import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

// A horizontal bar split into coloured segments, with a legend below.
// segments: [{ label, bytes, color }]; anything left of `total` is free.
ColumnLayout {
    id: bar

    property string title
    property real total
    property var segments: []
    property bool showFree: true

    readonly property real used: segments.reduce((sum, s) => sum + Math.max(0, s.bytes), 0)
    readonly property real free: Math.max(0, total - used)

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(1) + " GiB"
    }

    spacing: Kirigami.Units.smallSpacing

    QQC2.Label {
        visible: bar.title !== ""
        text: bar.title
        font.bold: true
    }

    Rectangle {
        Layout.fillWidth: true
        implicitHeight: Kirigami.Units.gridUnit
        radius: Kirigami.Units.cornerRadius
        color: Kirigami.Theme.alternateBackgroundColor
        border.color: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.2)
        clip: true

        Row {
            anchors.fill: parent
            anchors.margins: 1

            Repeater {
                model: bar.segments

                Rectangle {
                    required property var modelData
                    // Scale to the larger of capacity and use, so an
                    // overfull bar still shows every part.
                    width: parent.width * Math.max(0, modelData.bytes) / Math.max(bar.total, bar.used, 1)
                    height: parent.height
                    color: modelData.color
                }
            }
        }
    }

    Flow {
        Layout.fillWidth: true
        spacing: Kirigami.Units.largeSpacing

        Repeater {
            model: bar.segments.filter(s => s.bytes > 0)

            RowLayout {
                required property var modelData
                spacing: Kirigami.Units.smallSpacing

                Rectangle {
                    implicitWidth: Kirigami.Units.gridUnit * 0.6
                    implicitHeight: implicitWidth
                    radius: 2
                    color: modelData.color
                }
                QQC2.Label {
                    text: modelData.label + " " + bar.gib(modelData.bytes)
                    opacity: 0.85
                }
            }
        }

        QQC2.Label {
            visible: bar.showFree
            text: "Free " + bar.gib(bar.free) + " of " + bar.gib(bar.total)
            opacity: 0.85
        }
    }
}
