import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

Kirigami.ApplicationWindow {
    id: root

    title: "Armillary"
    width: Kirigami.Units.gridUnit * 40
    height: Kirigami.Units.gridUnit * 30

    ServerStatus {
        id: status
    }

    pageStack.initialPage: Kirigami.ScrollablePage {
        title: "Ollama server"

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
