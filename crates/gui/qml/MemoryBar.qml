import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

// A stacked bar: memory used by models, by everything else, and free.
ColumnLayout {
    id: bar

    property string title
    property real total
    property real models
    property real other
    property string modelsLabel
    property string otherLabel
    readonly property real free: Math.max(0, total - models - other)

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(1) + " GiB"
    }

    spacing: Kirigami.Units.smallSpacing

    QQC2.Label {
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

            Rectangle {
                width: bar.total > 0 ? parent.width * bar.models / bar.total : 0
                height: parent.height
                color: Kirigami.Theme.highlightColor
            }
            Rectangle {
                width: bar.total > 0 ? parent.width * bar.other / bar.total : 0
                height: parent.height
                color: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.35)
            }
        }
    }

    QQC2.Label {
        Layout.fillWidth: true
        wrapMode: Text.Wrap
        opacity: 0.8
        text: (bar.models > 0 ? bar.modelsLabel + " " + bar.gib(bar.models) + "  ·  " : "")
            + bar.otherLabel + " " + bar.gib(bar.other)
            + "  ·  Free " + bar.gib(bar.free) + " of " + bar.gib(bar.total)
    }
}
