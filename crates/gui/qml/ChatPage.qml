import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Chat with one model at a time. Saved conversations on the left, the
// open one on the right. Answers stream in as the model writes them.
Kirigami.Page {
    id: page

    required property Chat chat
    required property ServerControl server
    readonly property var conversation: JSON.parse(chat.conversation)
    readonly property var messages: conversation.messages ?? []
    readonly property var conversations: JSON.parse(chat.conversations)
    readonly property var models: JSON.parse(chat.models)
    readonly property var live: JSON.parse(chat.live)
    readonly property var error: JSON.parse(chat.error)
    readonly property bool streaming: live.elapsedMs !== undefined
    readonly property var lastMessage: messages.length > 0 ? messages[messages.length - 1] : null
    // Your last message can be edited while it has no answer, or after
    // its answer was stopped.
    readonly property int editableIndex: {
        if (chat.busy || !lastMessage) return -1
        if (lastMessage.role === "user") return messages.length - 1
        if (lastMessage.stopped && messages.length >= 2) return messages.length - 2
        return -1
    }
    property bool editing: false
    // The time of the error the user closed; a newer one shows again.
    property real dismissedError: 0
    readonly property bool serverDown: server.state === "stopped" || server.state === "exited"

    function send() {
        const text = input.text
        if (text.trim() === "" || chat.busy) return
        if (editing)
            chat.editLast(text)
        else
            chat.send(text)
        input.text = ""
        editing = false
        messageView.follow = true
    }
    // Enter sends; Shift+Enter is a new line.
    function enterPressed(event) {
        if (event.modifiers & Qt.ShiftModifier)
            event.accepted = false
        else
            send()
    }
    function copy(text) {
        clipboardHelper.text = text
        clipboardHelper.selectAll()
        clipboardHelper.copy()
        clipboardHelper.text = ""
        applicationWindow().showPassiveNotification("Copied")
    }

    title: conversation.title ? conversation.title : "New chat"
    padding: 0

    actions: [
        Kirigami.Action {
            text: "New chat"
            icon.name: "list-add"
            enabled: !page.chat.busy
            shortcut: "Ctrl+N"
            onTriggered: {
                page.chat.newChat()
                page.editing = false
                input.forceActiveFocus()
            }
        },
        Kirigami.Action {
            text: "Tune"
            icon.name: "configure"
            tooltip: "Change this model's settings in the parameter editor"
            enabled: !!page.conversation.model
            onTriggered: applicationWindow().showTuner(page.conversation.model)
        }
    ]

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Conversations ──
        QQC2.ScrollView {
            Layout.preferredWidth: Kirigami.Units.gridUnit * 13
            Layout.fillHeight: true

            ListView {
                id: conversationList
                clip: true
                enabled: !page.chat.busy
                model: page.conversations

                delegate: QQC2.ItemDelegate {
                    id: entry
                    required property var modelData
                    width: ListView.view.width
                    highlighted: modelData.id === page.conversation.id
                    onClicked: {
                        page.chat.open(modelData.id)
                        page.editing = false
                    }

                    contentItem: RowLayout {
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 0
                            QQC2.Label {
                                Layout.fillWidth: true
                                text: entry.modelData.title || "Untitled"
                                elide: Text.ElideRight
                            }
                            QQC2.Label {
                                Layout.fillWidth: true
                                text: entry.modelData.model ?? ""
                                elide: Text.ElideRight
                                font: Kirigami.Theme.smallFont
                                opacity: 0.6
                            }
                        }
                        QQC2.ToolButton {
                            icon.name: "edit-rename"
                            visible: entry.hovered || entry.highlighted
                            QQC2.ToolTip.text: "Rename"
                            QQC2.ToolTip.visible: hovered
                            onClicked: {
                                renameDialog.conversationId = entry.modelData.id
                                renameField.text = entry.modelData.title
                                renameDialog.open()
                            }
                        }
                        QQC2.ToolButton {
                            icon.name: "edit-delete"
                            visible: entry.hovered || entry.highlighted
                            QQC2.ToolTip.text: "Delete"
                            QQC2.ToolTip.visible: hovered
                            onClicked: {
                                deleteDialog.conversationId = entry.modelData.id
                                deleteDialog.subtitle = "\"" + (entry.modelData.title || "Untitled") + "\" will be deleted for good."
                                deleteDialog.open()
                            }
                        }
                    }
                }

                Kirigami.PlaceholderMessage {
                    anchors.centerIn: parent
                    width: parent.width - Kirigami.Units.gridUnit * 2
                    visible: conversationList.count === 0
                    text: "No saved chats yet"
                }
            }
        }

        Kirigami.Separator {
            Layout.fillHeight: true
        }

        // ── The open conversation ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            RowLayout {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing

                QQC2.ComboBox {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 16
                    model: page.models
                    enabled: !page.chat.busy
                    currentIndex: page.models.indexOf(page.conversation.model ?? "")
                    displayText: currentIndex < 0 ? "Choose a model" : currentText
                    onActivated: index => page.chat.setModel(page.models[index])
                }
                QQC2.Switch {
                    text: "Think"
                    visible: page.chat.canThink
                    enabled: !page.chat.busy
                    checked: page.conversation.think ?? true
                    onToggled: page.chat.setThink(checked)
                    QQC2.ToolTip.text: "Let the model reason before it answers. Off is faster."
                    QQC2.ToolTip.visible: hovered
                }
                Item { Layout.fillWidth: true }
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing
                visible: page.serverDown
                type: Kirigami.MessageType.Warning
                text: "No Ollama server is running."
                actions: [
                    Kirigami.Action {
                        text: "Start server"
                        icon.name: "media-playback-start"
                        onTriggered: page.server.start()
                    }
                ]
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing
                visible: !!page.error.message && page.error.at !== page.dismissedError
                type: Kirigami.MessageType.Error
                text: page.error.message ?? ""
                actions: [
                    Kirigami.Action {
                        icon.name: "dialog-close"
                        text: "Dismiss"
                        displayHint: Kirigami.DisplayHint.IconOnly
                        onTriggered: page.dismissedError = page.error.at
                    }
                ]
            }

            QQC2.ScrollView {
                Layout.fillWidth: true
                Layout.fillHeight: true

                ListView {
                    id: messageView

                    // Follow new text until the user scrolls up.
                    property bool follow: true
                    property bool scrolling: false
                    function toEnd() {
                        if (!follow) return
                        scrolling = true
                        positionViewAtEnd()
                        scrolling = false
                    }

                    clip: true
                    spacing: Kirigami.Units.largeSpacing
                    topMargin: Kirigami.Units.largeSpacing
                    bottomMargin: Kirigami.Units.largeSpacing
                    model: page.messages
                    onCountChanged: Qt.callLater(toEnd)
                    onContentYChanged: if (!scrolling && (moving || dragging)) follow = atYEnd
                    onMovementEnded: follow = atYEnd

                    Connections {
                        target: page.chat
                        function onLiveChanged() { Qt.callLater(messageView.toEnd) }
                    }

                    delegate: MessageItem {
                        required property var modelData
                        required property int index
                        width: ListView.view.width
                        message: modelData
                        isLast: index === page.messages.length - 1
                        editable: index === page.editableIndex
                    }

                    // The answer being written.
                    footer: MessageItem {
                        width: ListView.view.width
                        visible: page.streaming
                        height: visible ? implicitHeight : 0
                        isLive: true
                        message: ({
                            role: "assistant",
                            content: page.live.content ?? "",
                            display: page.live.display ?? "",
                            thinking: page.live.thinking ?? "",
                            model: page.conversation.model,
                            stopped: false,
                            stats: null
                        })
                    }

                    Kirigami.PlaceholderMessage {
                        anchors.centerIn: parent
                        width: parent.width - Kirigami.Units.gridUnit * 4
                        visible: page.messages.length === 0 && !page.streaming
                        icon.name: "dialog-messages"
                        text: page.conversation.model ? "Ask " + page.conversation.model + " something" : "Choose a model to start"
                        explanation: "Conversations are saved on this computer only, in ~/.local/share/armillary."
                    }
                }
            }

            Kirigami.Separator {
                Layout.fillWidth: true
            }

            // ── Input ──
            RowLayout {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing

                QQC2.ScrollView {
                    Layout.fillWidth: true
                    Layout.maximumHeight: Kirigami.Units.gridUnit * 10
                    QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

                    QQC2.TextArea {
                        id: input
                        wrapMode: TextEdit.Wrap
                        placeholderText: page.editing ? "Edit your message…"
                            : page.conversation.model ? "Message " + page.conversation.model + "  (Enter sends, Shift+Enter for a new line)"
                            : "Choose a model first"
                        enabled: !!page.conversation.model
                        Keys.onReturnPressed: event => page.enterPressed(event)
                        Keys.onEnterPressed: event => page.enterPressed(event)
                        Component.onCompleted: forceActiveFocus()
                    }
                }
                QQC2.Button {
                    visible: page.editing
                    text: "Cancel"
                    onClicked: {
                        page.editing = false
                        input.text = ""
                    }
                }
                QQC2.Button {
                    text: page.chat.busy ? "Stop" : (page.editing ? "Resend" : "Send")
                    icon.name: page.chat.busy ? "media-playback-stop" : "document-send"
                    enabled: page.chat.busy || (input.text.trim() !== "" && !!page.conversation.model)
                    onClicked: page.chat.busy ? page.chat.stop() : page.send()
                }
            }
        }
    }

    // One message: yours on a tinted card, the model's in full width with
    // its Markdown rendered.
    component MessageItem: ColumnLayout {
        id: item
        property var message: ({})
        property bool isLast: false
        property bool isLive: false
        property bool editable: false
        readonly property bool mine: message.role === "user"

        spacing: Kirigami.Units.smallSpacing

        Rectangle {
            Layout.fillWidth: !item.mine
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            Layout.leftMargin: item.mine ? Kirigami.Units.gridUnit * 4 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.maximumWidth: item.width - Layout.leftMargin - Layout.rightMargin
            implicitWidth: body.implicitWidth + Kirigami.Units.largeSpacing * 2
            implicitHeight: body.implicitHeight + Kirigami.Units.largeSpacing * 2
            radius: Kirigami.Units.cornerRadius
            color: item.mine ? Kirigami.ColorUtils.tintWithAlpha(Kirigami.Theme.backgroundColor, Kirigami.Theme.highlightColor, 0.15) : "transparent"

            TextEdit {
                id: body
                anchors.fill: parent
                anchors.margins: Kirigami.Units.largeSpacing
                // Plain text for your own messages: what you typed is what you see.
                textFormat: item.mine ? TextEdit.PlainText : TextEdit.MarkdownText
                text: item.isLive && item.message.content === ""
                    ? (page.live.waiting ? "…" : "")
                    : item.mine ? item.message.content : (item.message.display ?? item.message.content)
                wrapMode: TextEdit.Wrap
                readOnly: true
                selectByMouse: true
                color: Kirigami.Theme.textColor
                selectionColor: Kirigami.Theme.highlightColor
                selectedTextColor: Kirigami.Theme.highlightedTextColor
                onLinkActivated: link => Qt.openUrlExternally(link)
            }
        }

        RowLayout {
            Layout.leftMargin: item.mine ? 0 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            visible: !item.isLive
            spacing: Kirigami.Units.smallSpacing

            QQC2.Label {
                visible: !item.mine
                font: Kirigami.Theme.smallFont
                opacity: 0.6
                text: [item.message.model ?? "", item.message.stopped ? "stopped" : ""].filter(s => s).join("  ·  ")
            }
            QQC2.ToolButton {
                icon.name: "edit-copy"
                display: QQC2.AbstractButton.IconOnly
                text: "Copy"
                QQC2.ToolTip.text: "Copy as text"
                QQC2.ToolTip.visible: hovered
                onClicked: page.copy(item.message.content)
            }
            QQC2.ToolButton {
                visible: item.editable
                icon.name: "document-edit"
                display: QQC2.AbstractButton.IconOnly
                text: "Edit"
                QQC2.ToolTip.text: "Edit and resend"
                QQC2.ToolTip.visible: hovered
                onClicked: {
                    page.editing = true
                    input.text = item.message.content
                    input.forceActiveFocus()
                }
            }
            QQC2.ToolButton {
                // Regenerate the last answer, or retry a message left
                // without one.
                visible: item.isLast && !page.chat.busy
                icon.name: "view-refresh"
                display: QQC2.AbstractButton.IconOnly
                text: item.mine ? "Retry" : "Regenerate"
                QQC2.ToolTip.text: item.mine ? "Ask for an answer again" : "Replace this answer with a new one"
                QQC2.ToolTip.visible: hovered
                onClicked: page.chat.regenerate()
            }
        }
    }

    TextEdit {
        id: clipboardHelper
        visible: false
    }

    Kirigami.PromptDialog {
        id: renameDialog
        property string conversationId: ""
        title: "Rename chat"
        standardButtons: Kirigami.Dialog.Ok | Kirigami.Dialog.Cancel
        onAccepted: page.chat.rename(conversationId, renameField.text)

        QQC2.TextField {
            id: renameField
            onAccepted: renameDialog.accept()
        }
    }

    Kirigami.PromptDialog {
        id: deleteDialog
        property string conversationId: ""
        title: "Delete this chat?"
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Delete"
                icon.name: "edit-delete"
                onTriggered: {
                    deleteDialog.close()
                    page.chat.remove(deleteDialog.conversationId)
                }
            }
        ]
    }
}
