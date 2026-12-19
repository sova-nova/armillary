import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Every installed model, with tuned variants under the model whose
// weights they share, and Chat, Tune and Delete for each.
Kirigami.ScrollablePage {
    id: page

    required property ModelLibrary library
    readonly property var info: JSON.parse(library.library)
    readonly property var groups: info.groups ?? []
    readonly property var plan: JSON.parse(library.plan)
    readonly property var result: JSON.parse(library.result)
    readonly property bool busy: library.deleting !== ""
    property string filter: ""
    // The model the confirmation is for.
    property string asking: ""

    title: "Models"

    actions: [
        Kirigami.Action {
            text: "Refresh"
            icon.name: "view-refresh"
            enabled: !page.library.loading && !page.busy
            onTriggered: page.library.reload()
        }
    ]

    // One row per model, the first of each group marked as the one the
    // rest share weights with. A filter keeps a whole group when any of
    // its models matches, so a variant never shows without its base.
    readonly property var rows: {
        const needle = filter.trim().toLowerCase()
        const out = []
        for (const group of groups) {
            if (needle && !group.some(m => m.name.toLowerCase().includes(needle)))
                continue
            group.forEach((m, i) => out.push(Object.assign({ variant: i > 0 }, m)))
        }
        return out
    }

    function askDelete(name) {
        asking = name
        library.planDelete(name)
        deleteDialog.open()
    }

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        QQC2.Label {
            Layout.fillWidth: true
            visible: !!page.info.where
            text: (page.info.where ?? "") + "."
            wrapMode: Text.Wrap
            opacity: 0.7
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!page.info.error
            type: Kirigami.MessageType.Error
            text: page.info.error ?? ""
            actions: [
                Kirigami.Action {
                    text: "Server…"
                    icon.name: "network-server"
                    onTriggered: applicationWindow().showServer()
                }
            ]
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: page.result.state === "failed"
            type: Kirigami.MessageType.Error
            text: "Could not delete " + (page.result.name ?? "") + ": " + (page.result.message ?? "")
        }

        Kirigami.SearchField {
            Layout.fillWidth: true
            visible: page.groups.length > 0
            placeholderText: "Filter models"
            autoAccept: true
            onAccepted: page.filter = text
        }

        Kirigami.PlaceholderMessage {
            Layout.fillWidth: true
            Layout.topMargin: Kirigami.Units.gridUnit * 3
            visible: page.info.groups !== undefined && page.groups.length === 0
            icon.name: "folder-library"
            text: "No models installed"
            explanation: "Import a GGUF file, or find one on Hugging Face."
            helpfulAction: Kirigami.Action {
                text: "Import a model…"
                icon.name: "document-import"
                onTriggered: applicationWindow().showImporter()
            }
        }

        QQC2.Label {
            Layout.fillWidth: true
            visible: page.groups.length > 0 && page.rows.length === 0
            text: "No model matches “" + page.filter + "”."
            opacity: 0.7
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 0

            Repeater {
                model: page.rows

                delegate: ColumnLayout {
                    id: row
                    required property var modelData
                    required property int index
                    readonly property bool deletingThis: page.library.deleting === modelData.name

                    Layout.fillWidth: true
                    spacing: 0

                    Kirigami.Separator {
                        Layout.fillWidth: true
                        // A line between groups; variants hang under their base.
                        visible: row.index > 0 && !row.modelData.variant
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Layout.topMargin: Kirigami.Units.smallSpacing
                        Layout.bottomMargin: Kirigami.Units.smallSpacing
                        Layout.leftMargin: row.modelData.variant ? Kirigami.Units.gridUnit * 1.5 : 0
                        spacing: Kirigami.Units.largeSpacing

                        Kirigami.Icon {
                            Layout.preferredWidth: Kirigami.Units.iconSizes.small
                            Layout.preferredHeight: Kirigami.Units.iconSizes.small
                            visible: row.modelData.variant
                            source: "go-next-symbolic"
                            opacity: 0.5
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 0

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: Kirigami.Units.smallSpacing
                                QQC2.Label {
                                    Layout.fillWidth: implicitWidth > parent.width - loadedLabel.width
                                    text: row.modelData.name
                                    font.bold: !row.modelData.variant
                                    elide: Text.ElideRight
                                }
                                QQC2.Label {
                                    id: loadedLabel
                                    visible: row.modelData.loaded
                                    text: "loaded"
                                    color: Kirigami.Theme.positiveTextColor
                                    font: Kirigami.Theme.smallFont
                                }
                                Item { Layout.fillWidth: true }
                            }
                            QQC2.Label {
                                Layout.fillWidth: true
                                text: [row.modelData.kind,
                                       row.modelData.variant ? "same weights"
                                                             : applicationWindow().gib(row.modelData.size),
                                       "added " + row.modelData.date]
                                    .filter(s => s).join(" · ")
                                font: Kirigami.Theme.smallFont
                                opacity: 0.7
                                elide: Text.ElideRight
                            }
                        }

                        QQC2.BusyIndicator {
                            Layout.preferredHeight: Kirigami.Units.iconSizes.medium
                            visible: row.deletingThis
                            running: visible
                        }
                        QQC2.Button {
                            text: "Chat"
                            icon.name: "dialog-messages"
                            enabled: !page.busy
                            onClicked: applicationWindow().chatWith(row.modelData.name)
                        }
                        QQC2.Button {
                            text: "Tune"
                            icon.name: "configure"
                            enabled: !page.busy
                            onClicked: applicationWindow().showTuner(row.modelData.name)
                        }
                        QQC2.Button {
                            text: "Delete…"
                            icon.name: "edit-delete"
                            enabled: !page.busy
                            onClicked: page.askDelete(row.modelData.name)
                        }
                    }
                }
            }
        }
    }

    // Deleting is permanent, so the dialog says what it really does and
    // Cancel keeps the focus: Enter never deletes.
    Kirigami.Dialog {
        id: deleteDialog
        title: "Delete " + page.asking + "?"
        width: Math.min(Kirigami.Units.gridUnit * 28, page.width)
        padding: Kirigami.Units.largeSpacing
        readonly property bool ready: page.plan.name === page.asking && !page.plan.error

        onOpened: cancelButton.forceActiveFocus()

        ColumnLayout {
            // A fixed width for the text to wrap in; otherwise its
            // unwrapped length sets the dialog's width.
            implicitWidth: Kirigami.Units.gridUnit * 24
            spacing: Kirigami.Units.largeSpacing

            RowLayout {
                visible: page.library.planning
                QQC2.BusyIndicator { running: parent.visible }
                QQC2.Label { text: "Checking what it shares…" }
            }
            QQC2.Label {
                Layout.fillWidth: true
                visible: !page.library.planning && !!page.plan.error
                text: page.plan.error ?? ""
                color: Kirigami.Theme.negativeTextColor
                wrapMode: Text.Wrap
            }
            Repeater {
                model: deleteDialog.ready ? page.plan.lines : []
                delegate: QQC2.Label {
                    required property string modelData
                    Layout.fillWidth: true
                    text: modelData
                    wrapMode: Text.Wrap
                }
            }
        }

        footer: QQC2.DialogButtonBox {
            QQC2.Button {
                id: cancelButton
                text: "Cancel"
                icon.name: "dialog-cancel"
                QQC2.DialogButtonBox.buttonRole: QQC2.DialogButtonBox.RejectRole
            }
            QQC2.Button {
                text: "Delete"
                icon.name: "edit-delete"
                enabled: deleteDialog.ready
                palette.buttonText: Kirigami.Theme.negativeTextColor
                QQC2.DialogButtonBox.buttonRole: QQC2.DialogButtonBox.DestructiveRole
                onClicked: {
                    page.library.deleteModel(page.asking)
                    deleteDialog.close()
                }
            }
            onRejected: deleteDialog.close()
        }
    }
}
