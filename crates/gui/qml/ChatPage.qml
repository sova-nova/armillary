import QtCore
import QtQuick
import QtQuick.Dialogs
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Chat with one model at a time. Saved conversations on the left, the
// open one on the right. Answers stream in as the model writes them.
// With Tools on, the model can also look through one folder, and its
// calls show in the conversation as cards.
Kirigami.Page {
    id: page

    required property Chat chat
    required property ServerControl server
    /// Estimates memory for the context popover.
    required property Planner planner
    readonly property var conversation: JSON.parse(chat.conversation)
    readonly property var messages: conversation.messages ?? []
    readonly property var conversations: JSON.parse(chat.conversations)
    readonly property var models: JSON.parse(chat.models)
    readonly property var live: JSON.parse(chat.live)
    readonly property var error: JSON.parse(chat.error)
    readonly property var meter: JSON.parse(chat.meter)
    // `{workspace, display}` while the chat has tools on.
    readonly property var tools: conversation.tools ?? null
    // "Allow edits for this chat": a running turn knows best.
    readonly property bool editsAllowed: streaming && live.agent ? live.editsAllowed === true
        : conversation.editsAllowed === true
    readonly property bool ownServer: ["starting", "running", "stopping"].includes(server.state)
    // Why the last failure happened, if Armillary's server log knows.
    property string logExplanation: ""
    function tokens(n) {
        return Number(n).toLocaleString(Qt.locale(), "f", 0)
    }
    function seconds(ms) {
        return ms < 10000 ? (ms / 1000).toFixed(1) + " s" : Math.round(ms / 1000) + " s"
    }
    readonly property bool streaming: live.elapsedMs !== undefined
    readonly property var lastMessage: messages.length > 0 ? messages[messages.length - 1] : null
    // Your last message can be edited while it has no answer, or after
    // its answer was stopped.
    readonly property int editableIndex: {
        if (chat.busy || !lastMessage) return -1
        if (lastMessage.role === "user") return messages.length - 1
        if (lastMessage.stopped && messages.length >= 2 && messages[messages.length - 2].role === "user")
            return messages.length - 2
        return -1
    }
    property bool editing: false
    // The time of the error the user closed; a newer one shows again.
    property real dismissedError: 0
    readonly property bool serverDown: server.state === "stopped" || server.state === "exited"
    // A server should answer; until then the server banner speaks.
    readonly property bool serverUp: server.state === "running" || server.state === "external"

    // The live turn's blocks, by position. Updates arrive many times a
    // second as whole new lists; keeping one entry per block (instead of
    // handing the list to the Repeater) keeps each card alive between
    // updates, so nothing is rebuilt, nothing jumps, and a half-typed
    // decline reason survives.
    ListModel {
        id: liveBlocks
    }
    onLiveChanged: {
        const count = live.agent ? (live.blocks ?? []).length : 0
        if (count < liveBlocks.count)
            liveBlocks.clear()
        while (liveBlocks.count < count)
            liveBlocks.append({ blockIndex: liveBlocks.count })
    }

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
    // A chosen file or folder arrives as a file:// URL.
    function localPath(url) {
        const text = url.toString()
        return text.startsWith("file://") ? decodeURIComponent(text.slice(7)) : text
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
        },
        Kirigami.Action {
            text: "Save new chats automatically"
            icon.name: "document-save"
            displayHint: Kirigami.DisplayHint.AlwaysHide
            checkable: true
            checked: page.chat.saveByDefault
            tooltip: "When off, a new chat stays in memory until you switch on Save for it"
            onTriggered: page.chat.setDefaultSaving(checked)
        }
    ]

    RowLayout {
        anchors.fill: parent
        spacing: 0

        // ── Conversations ──
        QQC2.ScrollView {
            // Narrower on a narrow window, so the chat keeps its room.
            Layout.preferredWidth: Kirigami.Units.gridUnit * (page.width > Kirigami.Units.gridUnit * 45 ? 13 : 9)
            Layout.fillHeight: true
            QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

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
                                text: entry.modelData.saved ? (entry.modelData.model ?? "")
                                    : "not saved  ·  " + (entry.modelData.model ?? "")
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
            // Take the space that is left, however wide a message is.
            Layout.preferredWidth: 0
            Layout.minimumWidth: 0
            spacing: 0

            // Wraps onto more lines when the window is narrow. As one fixed
            // row it would push the whole chat past the window's edge.
            Flow {
                id: topBar
                Layout.fillWidth: true
                Layout.preferredWidth: 0
                Layout.margins: Kirigami.Units.smallSpacing
                spacing: Kirigami.Units.smallSpacing

                readonly property real lineHeight: Math.max(modelBox.implicitHeight, unloadButton.implicitHeight,
                                                            saveSwitch.implicitHeight, meterBox.implicitHeight)

                Item {
                    height: topBar.lineHeight
                    width: Math.max(Kirigami.Units.gridUnit * 6,
                                    Math.min(Kirigami.Units.gridUnit * 16,
                                             topBar.width - unloadButton.implicitWidth - topBar.spacing))

                    QQC2.ComboBox {
                        id: modelBox
                        anchors.verticalCenter: parent.verticalCenter
                        width: parent.width
                        model: page.models
                        enabled: !page.chat.busy
                        currentIndex: page.models.indexOf(page.conversation.model ?? "")
                        // A saved chat whose model was deleted says so.
                        displayText: currentIndex >= 0 ? currentText
                            : page.conversation.model && page.models.length > 0
                                ? page.conversation.model + " (not installed)"
                            : "Choose a model"
                        onActivated: index => page.chat.setModel(page.models[index])
                    }
                }
                QQC2.Button {
                    height: topBar.lineHeight
                    visible: page.models.length === 0
                    text: "Import a model…"
                    icon.name: "document-import"
                    QQC2.ToolTip.text: "No models are installed yet. Import a .gguf file you've downloaded."
                    QQC2.ToolTip.visible: hovered
                    onClicked: applicationWindow().showImporter()
                }
                QQC2.ToolButton {
                    id: unloadButton
                    height: topBar.lineHeight
                    text: "Unload"
                    icon.name: "media-eject"
                    // While an answer streams, Unload stops it first.
                    enabled: page.chat.modelLoaded || page.streaming
                    QQC2.ToolTip.text: enabled
                        ? "Free this model's memory. Other apps using it will load it again when they need it."
                        : "Not loaded"
                    QQC2.ToolTip.visible: hovered
                    onClicked: page.chat.unload()
                }
                QQC2.Switch {
                    id: saveSwitch
                    height: topBar.lineHeight
                    text: "Save"
                    enabled: !page.chat.busy
                    checked: page.chat.saved
                    QQC2.ToolTip.text: page.chat.saved
                        ? "This chat is saved on this computer as it grows"
                        : "This chat is only in memory and is gone when you quit"
                    QQC2.ToolTip.visible: hovered
                    onToggled: {
                        // The switch shows the real state; changing it goes
                        // through the chat, and switching off asks first.
                        const wanted = checked
                        checked = Qt.binding(() => page.chat.saved)
                        if (!wanted && page.messages.length > 0)
                            unsaveDialog.open()
                        else
                            page.chat.setSavedNow(wanted)
                    }
                }
                QQC2.Switch {
                    height: topBar.lineHeight
                    text: "Think"
                    visible: page.chat.canThink
                    enabled: !page.chat.busy
                    checked: page.conversation.think ?? true
                    onToggled: page.chat.setThink(checked)
                    QQC2.ToolTip.text: "Let the model reason before it answers. Off is faster."
                    QQC2.ToolTip.visible: hovered
                }
                QQC2.Switch {
                    height: topBar.lineHeight
                    text: "Tools"
                    // Also shown for a chat that has tools on with a model
                    // that can't use them, so they can be turned off.
                    visible: page.chat.canUseTools || !!page.tools
                    enabled: !page.chat.busy
                    checked: !!page.tools
                    QQC2.ToolTip.text: "Let the model look through a folder you choose. Changes to files need your approval."
                    QQC2.ToolTip.visible: hovered
                    onToggled: {
                        // The switch shows the real state; turning it on
                        // waits for a folder.
                        const wanted = checked
                        checked = Qt.binding(() => !!page.tools)
                        if (wanted)
                            workspaceDialog.open()
                        else
                            page.chat.setWorkspace("")
                    }
                }
                // ── Context meter: click to change this chat's context ──
                QQC2.ToolButton {
                    id: meterBox
                    height: topBar.lineHeight
                    visible: page.meter.limit !== undefined
                    enabled: !page.chat.busy
                    readonly property real share: page.meter.used ? page.meter.used / page.meter.limit : 0
                    readonly property bool high: share >= 0.8
                    onClicked: contextPopup.openFor()

                    contentItem: ColumnLayout {
                        spacing: 0
                        QQC2.Label {
                            Layout.alignment: Qt.AlignRight
                            font: Kirigami.Theme.smallFont
                            color: meterBox.high ? Kirigami.Theme.neutralTextColor : Kirigami.Theme.textColor
                            text: (page.meter.used ? page.tokens(page.meter.used) : "—") + " / " + page.tokens(page.meter.limit ?? 0) + " tokens"
                                + (page.meter.chatContext ? " ✎" : "")
                        }
                        QQC2.ProgressBar {
                            Layout.preferredWidth: Kirigami.Units.gridUnit * 7
                            from: 0
                            to: 1
                            value: Math.min(1, meterBox.share)
                        }
                    }
                    QQC2.ToolTip.visible: hovered
                    QQC2.ToolTip.text: {
                        const source = {
                            chat: "this chat's own context",
                            loaded: "the context the model is loaded with",
                            modelfile: "the model's own num_ctx",
                            server: "the server's default context (OLLAMA_CONTEXT_LENGTH)",
                            default: "Ollama's default for your GPU"
                        }[page.meter.source] ?? ""
                        return "How much of the model's context this conversation fills, after the last answer. The limit is " + source + ". "
                            + (page.tools ? "With tools, nothing is dropped: when it is full, the chat stops and says so. "
                                          : "When it is full, Ollama silently stops showing the model the oldest messages. ")
                            + "Click to change it for this chat."
                    }

                    ContextPopup {
                        id: contextPopup
                    }
                }
            }

            // ── The folder the tools work in ──
            RowLayout {
                id: folderRow
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.smallSpacing
                visible: !!page.tools
                Kirigami.Icon {
                    source: "folder-open"
                    implicitWidth: Kirigami.Units.iconSizes.small
                    implicitHeight: Kirigami.Units.iconSizes.small
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    elide: Text.ElideMiddle
                    text: "Tools  ·  " + (page.tools?.display ?? "")
                    QQC2.ToolTip.text: "The model can read anything in " + (page.tools?.workspace ?? "")
                        + " without asking, except files that look like they hold secrets. Changes to files need your approval. Nothing outside this folder can be reached."
                    QQC2.ToolTip.visible: folderHover.hovered
                    HoverHandler { id: folderHover }
                }
                Kirigami.Chip {
                    visible: page.editsAllowed
                    text: "Edits allowed"
                    icon.name: "document-edit"
                    checkable: false
                    closable: true
                    QQC2.ToolTip.text: "The model changes files in this folder without asking, until you close this chat. Files that look like they hold secrets are still asked about. Click ✕ to be asked again."
                    QQC2.ToolTip.visible: hovered
                    onRemoved: page.chat.revokeEdits()
                }
                QQC2.ToolButton {
                    text: "Change folder…"
                    icon.name: "folder-symbolic"
                    // Only the icon when there is little room for the path.
                    display: folderRow.width < Kirigami.Units.gridUnit * 22 ? QQC2.AbstractButton.IconOnly
                        : QQC2.AbstractButton.TextBesideIcon
                    QQC2.ToolTip.text: text
                    QQC2.ToolTip.visible: hovered && display === QQC2.AbstractButton.IconOnly
                    enabled: !page.chat.busy
                    onClicked: workspaceDialog.open()
                }
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing
                visible: page.serverDown || page.server.state === "starting"
                type: page.serverDown ? Kirigami.MessageType.Warning : Kirigami.MessageType.Information
                text: page.serverDown ? "No Ollama server is running." : "Starting the Ollama server…"
                actions: [
                    Kirigami.Action {
                        text: "Start server"
                        icon.name: "media-playback-start"
                        visible: page.serverDown
                        onTriggered: page.server.start()
                    }
                ]
            }

            Kirigami.InlineMessage {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing
                // While no server should answer, the banner above covers it.
                visible: !!page.error.message && page.error.at !== page.dismissedError
                    && !(page.error.kind === "noServer" && !page.serverUp)
                type: page.error.kind === "paused" ? Kirigami.MessageType.Information : Kirigami.MessageType.Error
                text: [page.error.message ?? "",
                       page.logExplanation || (page.error.hint ?? "")].filter(t => t).join("\n")
                actions: [
                    Kirigami.Action {
                        // After a pause, or an error following a tool call
                        // (the last message then has no Retry of its own).
                        text: page.error.kind === "paused" ? "Continue" : "Retry"
                        icon.name: page.error.kind === "paused" ? "media-playback-start" : "view-refresh"
                        visible: !page.chat.busy && !!page.tools && page.lastMessage?.role === "tool"
                            && page.error.kind !== "noServer" && page.error.kind !== "contextFull"
                        onTriggered: {
                            page.dismissedError = page.error.at
                            page.chat.regenerate()
                        }
                    },
                    Kirigami.Action {
                        text: "Change context…"
                        icon.name: "configure"
                        visible: page.error.kind === "contextFull" && !page.chat.busy
                        onTriggered: contextPopup.openFor()
                    },
                    Kirigami.Action {
                        text: "Show log"
                        icon.name: "text-x-log"
                        visible: page.ownServer && page.error.kind === "ollama"
                        onTriggered: applicationWindow().showServer()
                    },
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
                QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

                ListView {
                    id: messageView
                    contentWidth: width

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

                    // The built-in instructions a chat with tools starts with.
                    header: ColumnLayout {
                        id: instructionsCard
                        property bool open: false
                        width: ListView.view.width
                        visible: !!page.conversation.instructions
                        height: visible ? implicitHeight + Kirigami.Units.largeSpacing : 0
                        QQC2.ToolButton {
                            Layout.leftMargin: Kirigami.Units.largeSpacing
                            icon.name: instructionsCard.open ? "go-down-symbolic" : "go-next-symbolic"
                            text: "Instructions"
                            font: Kirigami.Theme.smallFont
                            QQC2.ToolTip.text: "What Armillary tells the model first in every chat with tools"
                            QQC2.ToolTip.visible: hovered
                            onClicked: instructionsCard.open = !instructionsCard.open
                        }
                        QQC2.Label {
                            Layout.fillWidth: true
                            Layout.leftMargin: Kirigami.Units.gridUnit * 2
                            Layout.rightMargin: Kirigami.Units.largeSpacing
                            visible: instructionsCard.open
                            text: page.conversation.instructions ?? ""
                            textFormat: Text.PlainText
                            wrapMode: Text.Wrap
                            font: Kirigami.Theme.smallFont
                            opacity: 0.7
                        }
                    }

                    delegate: Loader {
                        id: row
                        required property var modelData
                        required property int index
                        width: ListView.view.width
                        sourceComponent: modelData.role === "tool" ? toolRow
                            : modelData.notice ? noticeRow
                            : messageRow

                        Component {
                            id: messageRow
                            MessageItem {
                                message: row.modelData
                                isLast: row.index === page.messages.length - 1
                                editable: row.index === page.editableIndex
                                dropMarker: row.index > 0 && row.index === (page.meter.firstVisible ?? 0)
                            }
                        }
                        Component {
                            id: toolRow
                            ToolCard {
                                call: row.modelData.call ?? ({})
                            }
                        }
                        Component {
                            id: noticeRow
                            QQC2.Label {
                                leftPadding: Kirigami.Units.largeSpacing
                                rightPadding: Kirigami.Units.largeSpacing
                                horizontalAlignment: Text.AlignHCenter
                                wrapMode: Text.Wrap
                                font: Kirigami.Theme.smallFont
                                opacity: 0.6
                                text: row.modelData.content
                            }
                        }
                    }

                    // The answer being written; in a chat with tools, the
                    // turn so far: answers and calls in order.
                    footer: ColumnLayout {
                        width: ListView.view.width
                        visible: page.streaming
                        height: visible ? implicitHeight : 0
                        spacing: Kirigami.Units.largeSpacing

                        MessageItem {
                            Layout.fillWidth: true
                            visible: !page.live.agent
                            isLive: true
                            message: ({
                                role: "assistant",
                                content: page.live.content ?? "",
                                display: page.live.display ?? "",
                                thinking: page.live.thinking ?? "",
                                thinkingDisplay: page.live.thinkingDisplay ?? "",
                                model: page.conversation.model,
                                stopped: false,
                                stats: null
                            })
                        }
                        Repeater {
                            model: liveBlocks
                            delegate: Loader {
                                id: block
                                required property int blockIndex
                                // Read from the latest update, so the card
                                // itself stays and keeps its state.
                                readonly property var modelData: page.live.blocks?.[blockIndex] ?? ({})
                                Layout.fillWidth: true
                                sourceComponent: modelData.type === "call" ? liveCall : liveAnswer
                                Component {
                                    id: liveAnswer
                                    MessageItem {
                                        isLive: true
                                        liveState: ({
                                            thinkingNow: block.modelData.thinkingNow,
                                            thinkingMs: block.modelData.thinkingMs,
                                            waiting: false
                                        })
                                        message: ({
                                            role: "assistant",
                                            content: block.modelData.content,
                                            display: block.modelData.display,
                                            thinking: block.modelData.thinking,
                                            thinkingDisplay: block.modelData.thinkingDisplay,
                                            model: page.conversation.model,
                                            stopped: false,
                                            stats: null
                                        })
                                    }
                                }
                                Component {
                                    id: liveCall
                                    ToolCard {
                                        call: block.modelData
                                    }
                                }
                            }
                        }
                        QQC2.Label {
                            Layout.leftMargin: Kirigami.Units.largeSpacing
                            visible: page.live.agent === true && page.live.waiting === true
                            opacity: 0.7
                            text: (page.live.retry
                                    ? "A reply from the model got lost on the way; asking again ("
                                      + page.live.retry.attempt + " of " + page.live.retry.attempts + ")… "
                                    : page.live.loading
                                    ? "Loading " + (page.conversation.model ?? "the model") + " into memory… "
                                    : "Reading the conversation… ")
                                + page.seconds(page.live.elapsedMs ?? 0)
                        }
                    }

                    Kirigami.PlaceholderMessage {
                        anchors.centerIn: parent
                        width: parent.width - Kirigami.Units.gridUnit * 4
                        visible: page.messages.length === 0 && !page.streaming
                        icon.name: "dialog-messages"
                        text: page.conversation.model ? "Ask " + page.conversation.model + " something"
                            : page.models.length === 0 && !page.serverDown ? "No models installed yet"
                            : "Choose a model to start"
                        explanation: (page.tools ? "The model can look through " + page.tools.display + ". " : "")
                            + (page.chat.saved
                            ? "This chat will be saved on this computer only, in ~/.local/share/armillary."
                            : "This chat won't be saved: it stays in memory until you quit. Switch on Save to keep it.")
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
                    Layout.minimumWidth: Kirigami.Units.gridUnit * 6
                    Layout.maximumHeight: Kirigami.Units.gridUnit * 10
                    QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

                    QQC2.TextArea {
                        id: input
                        wrapMode: TextEdit.Wrap
                        placeholderText: page.editing ? "Edit your message…"
                            : page.conversation.model ? "Message " + page.conversation.model
                            : "Choose a model first"
                        QQC2.ToolTip.text: "Enter sends; Shift+Enter starts a new line"
                        QQC2.ToolTip.visible: hovered && text === ""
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
    // its Markdown rendered, its reasoning folded away above it and how it
    // went written small below it.
    component MessageItem: ColumnLayout {
        id: item
        property var message: ({})
        property bool isLast: false
        property bool isLive: false
        property bool editable: false
        // For a live answer: `{thinkingNow, thinkingMs, waiting, loading,
        // elapsedMs}`.
        property var liveState: page.live
        // Ollama no longer shows the model anything above this message.
        property bool dropMarker: false
        readonly property bool mine: message.role === "user"
        readonly property var stats: message.stats ?? null
        readonly property bool hasThinking: (message.thinking ?? "") !== ""
        // An answer that only called tools: its calls follow as cards.
        readonly property bool onlyCalls: (message.toolCalls ?? 0) > 0 && (message.content ?? "") === ""
        // A finished answer with no text and no call: say so instead of
        // showing a blank. (A stopped one already says "stopped".)
        readonly property bool empty: !mine && !isLive && !message.stopped
            && (message.content ?? "") === "" && (message.toolCalls ?? 0) === 0
        property bool thinkingOpen: false
        // Folded by default, also while the model thinks: unfolding and
        // folding on its own would make everything below jump.
        readonly property bool showThinking: thinkingOpen

        spacing: Kirigami.Units.smallSpacing

        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.bottomMargin: Kirigami.Units.largeSpacing
            visible: item.dropMarker
            Kirigami.Separator { Layout.fillWidth: true }
            QQC2.Label {
                Layout.maximumWidth: item.width - Kirigami.Units.gridUnit * 6
                wrapMode: Text.Wrap
                horizontalAlignment: Text.AlignHCenter
                text: "The model can no longer see the messages above (estimated)"
                font: Kirigami.Theme.smallFont
                color: Kirigami.Theme.neutralTextColor
                QQC2.ToolTip.text: "The conversation is longer than the model's context, so Ollama leaves out the oldest messages. A larger num_ctx (Tune) or a new chat helps."
                QQC2.ToolTip.visible: markerHover.hovered
                HoverHandler { id: markerHover }
            }
            Kirigami.Separator { Layout.fillWidth: true }
        }

        // ── Thinking ──
        QQC2.ToolButton {
            Layout.leftMargin: Kirigami.Units.largeSpacing
            visible: !item.mine && item.hasThinking
            icon.name: item.showThinking ? "go-down-symbolic" : "go-next-symbolic"
            font: Kirigami.Theme.smallFont
            text: {
                if (item.isLive && item.liveState.thinkingNow)
                    return "Thinking… " + page.seconds(item.liveState.thinkingMs ?? 0)
                const ms = item.isLive ? item.liveState.thinkingMs : item.stats?.thinkingMs
                return ms ? "Thought for " + page.seconds(ms) : "Reasoning"
            }
            onClicked: item.thinkingOpen = !item.thinkingOpen
        }
        QQC2.Label {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.gridUnit * 2
            Layout.rightMargin: Kirigami.Units.largeSpacing
            visible: !item.mine && item.hasThinking && item.showThinking
            // Models write their reasoning in Markdown too.
            text: item.message.thinkingDisplay ?? item.message.thinking ?? ""
            textFormat: Text.MarkdownText
            wrapMode: Text.Wrap
            font: Kirigami.Theme.smallFont
            opacity: 0.7
        }

        // While nothing has arrived yet: loading or reading.
        QQC2.Label {
            Layout.leftMargin: Kirigami.Units.largeSpacing
            visible: item.isLive && item.liveState.waiting === true
            opacity: 0.7
            text: (item.liveState.loading
                    ? "Loading " + (page.conversation.model ?? "the model") + " into memory… "
                    : "Reading the conversation… ")
                + page.seconds(item.liveState.elapsedMs ?? 0)
        }

        Rectangle {
            Layout.fillWidth: !item.mine
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            Layout.leftMargin: item.mine ? Kirigami.Units.gridUnit * 4 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.maximumWidth: item.width - Layout.leftMargin - Layout.rightMargin
            visible: (item.message.content ?? "") !== "" && !item.onlyCalls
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
                text: item.mine ? item.message.content : (item.message.display ?? item.message.content)
                wrapMode: TextEdit.Wrap
                readOnly: true
                selectByMouse: true
                color: Kirigami.Theme.textColor
                selectionColor: Kirigami.Theme.highlightColor
                selectedTextColor: Kirigami.Theme.highlightedTextColor
                onLinkActivated: link => Qt.openUrlExternally(link)
            }
        }

        QQC2.Label {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            visible: item.empty
            wrapMode: Text.Wrap
            color: Kirigami.Theme.neutralTextColor
            // Many generated tokens with nothing delivered means the server
            // dropped them: llama-server does this to gemma4 after a tool
            // result, when the reply opens with a stray "<channel|>".
            readonly property int written: item.message.stats?.outputTokens ?? 0
            text: written > 4
                ? "The model wrote " + page.tokens(written) + " tokens, but Ollama passed none of them on."
                  + " Some models' replies get lost like this; Regenerate asks again."
                : "The model ended without an answer" + (page.tools ? " or a tool call" : "")
                  + ". Models do this now and then; Regenerate asks again."
        }

        RowLayout {
            Layout.leftMargin: item.mine ? 0 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            visible: !item.isLive && !item.onlyCalls
            spacing: Kirigami.Units.smallSpacing

            QQC2.Label {
                visible: !item.mine
                Layout.maximumWidth: item.width - Kirigami.Units.gridUnit * 8
                wrapMode: Text.Wrap
                font: Kirigami.Theme.smallFont
                opacity: 0.6
                text: {
                    const s = item.stats
                    const parts = [item.message.model ?? ""]
                    if (s) {
                        parts.push(page.tokens(s.outputTokens) + " tokens")
                        if (s.tokensPerSecond) parts.push(s.tokensPerSecond.toFixed(1) + " tok/s")
                        parts.push(page.seconds(s.firstTokenMs) + " to first token")
                    }
                    if (item.message.stopped) parts.push("stopped")
                    if (s && s.doneReason === "length") parts.push("cut off at the length limit")
                    return parts.filter(t => t).join("  ·  ")
                }
                HoverHandler { id: statsHover }
                QQC2.ToolTip.visible: statsHover.hovered && !!item.stats
                QQC2.ToolTip.text: item.stats
                    ? "Tokens include any thinking. Time to first token includes loading the model and reading the conversation ("
                      + page.tokens(item.stats.promptTokens) + " tokens)."
                    : ""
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


    // One tool call on a line: what it did and how it went. A click
    // shows exactly what the model sent and what it got back, as plain
    // text: file contents are data, never formatted or followed.
    component ToolCard: ColumnLayout {
        id: card
        property var call: ({})
        property bool open: false
        readonly property string status: call.status ?? ""
        // Set while the call waits for your answer: `{secret, offerForChat}`.
        readonly property var ask: call.ask ?? null
        property bool declining: false
        spacing: Kirigami.Units.smallSpacing

        QQC2.ItemDelegate {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            onClicked: card.open = !card.open
            QQC2.ToolTip.text: card.open ? "Hide what the model sent and got back" : "Show what the model sent and got back"
            QQC2.ToolTip.visible: hovered
            QQC2.ToolTip.delay: Kirigami.Units.toolTipDelay

            contentItem: RowLayout {
                spacing: Kirigami.Units.smallSpacing
                QQC2.BusyIndicator {
                    visible: card.status === "running"
                    running: visible
                    Layout.preferredWidth: Kirigami.Units.iconSizes.small
                    Layout.preferredHeight: Kirigami.Units.iconSizes.small
                    padding: 0
                }
                Kirigami.Icon {
                    visible: card.status !== "running"
                    implicitWidth: Kirigami.Units.iconSizes.small
                    implicitHeight: Kirigami.Units.iconSizes.small
                    source: ({
                        waiting: "dialog-question",
                        completed: "dialog-ok-apply",
                        failed: "dialog-error",
                        declined: "dialog-cancel",
                        not_run: "media-playback-stop"
                    })[card.status] ?? "run-build"
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    text: card.call.title ?? ""
                    textFormat: Text.PlainText
                    elide: Text.ElideRight
                }
                QQC2.Label {
                    font: Kirigami.Theme.smallFont
                    opacity: 0.6
                    text: {
                        if (card.status === "completed" && card.call.approval === "for_chat")
                            return "allowed for this chat"
                        return ({
                            running: "running",
                            waiting: "waiting for you",
                            failed: "failed",
                            declined: "declined",
                            not_run: "not run"
                        })[card.status] ?? ""
                    }
                }
                Kirigami.Icon {
                    implicitWidth: Kirigami.Units.iconSizes.small
                    implicitHeight: Kirigami.Units.iconSizes.small
                    source: card.open ? "go-down-symbolic" : "go-next-symbolic"
                }
            }
        }

        // ── Waiting for you: what would change, and the choice ──
        ColumnLayout {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.gridUnit * 2
            Layout.rightMargin: Kirigami.Units.largeSpacing
            visible: !!card.ask
            spacing: Kirigami.Units.smallSpacing

            QQC2.Label {
                Layout.fillWidth: true
                visible: card.ask?.secret === true
                wrapMode: Text.Wrap
                color: Kirigami.Theme.negativeTextColor
                text: "This file looks like it may hold secrets, such as keys or passwords. "
                    + (card.call.kind === "edit" ? "Check the change carefully." : "If you allow it, the model sees its contents.")
            }
            DiffView {
                visible: !!card.call.diff
                text: card.call.diff ?? ""
            }
            // No button is the default: an approval is always a click.
            Flow {
                Layout.fillWidth: true
                Layout.preferredWidth: 0
                spacing: Kirigami.Units.smallSpacing
                visible: !card.declining
                QQC2.Button {
                    text: "Allow"
                    icon.name: "dialog-ok-apply"
                    onClicked: page.chat.allow(card.call.id)
                }
                QQC2.Button {
                    visible: card.ask?.offerForChat === true
                    text: "Allow edits for this chat"
                    QQC2.ToolTip.text: "Allow this change and every later edit in this folder without asking, until you close the chat. Files that look like they hold secrets are still asked about."
                    QQC2.ToolTip.visible: hovered
                    onClicked: page.chat.allowForChat(card.call.id)
                }
                QQC2.Button {
                    text: "Decline…"
                    icon.name: "dialog-cancel"
                    onClicked: {
                        card.declining = true
                        reasonField.forceActiveFocus()
                    }
                }
            }
            RowLayout {
                visible: card.declining
                QQC2.TextField {
                    id: reasonField
                    Layout.fillWidth: true
                    placeholderText: "Why, or what to do instead (optional; the model sees this)"
                    onAccepted: page.chat.decline(card.call.id, text)
                }
                QQC2.Button {
                    text: "Decline"
                    icon.name: "dialog-cancel"
                    onClicked: page.chat.decline(card.call.id, reasonField.text)
                }
                QQC2.Button {
                    text: "Back"
                    onClicked: {
                        card.declining = false
                        reasonField.text = ""
                    }
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.gridUnit * 2
            Layout.rightMargin: Kirigami.Units.largeSpacing
            visible: card.open && !card.ask
            spacing: Kirigami.Units.smallSpacing

            QQC2.Label {
                text: "The model sent"
                font: Kirigami.Theme.smallFont
                opacity: 0.7
            }
            CodeText {
                text: card.call.input ?? "{}"
            }
            QQC2.Label {
                visible: !!card.call.diff
                text: "The change"
                font: Kirigami.Theme.smallFont
                opacity: 0.7
            }
            DiffView {
                visible: !!card.call.diff
                text: card.call.diff ?? ""
            }
            QQC2.Label {
                visible: (card.call.output ?? "") !== ""
                text: "The model got back"
                font: Kirigami.Theme.smallFont
                opacity: 0.7
            }
            CodeText {
                visible: (card.call.output ?? "") !== ""
                text: card.call.output ?? ""
            }
        }
    }

    // A unified diff, added lines green and removed lines red. Each line
    // is plain text. Very long diffs show their start until asked.
    component DiffView: ColumnLayout {
        id: diff
        property string text: ""
        property bool showAll: false
        readonly property int limit: 400
        readonly property var lines: {
            const all = text.split("\n")
            if (all.length > 0 && all[all.length - 1] === "")
                all.pop()
            return all
        }
        Layout.fillWidth: true
        Layout.preferredWidth: 0
        spacing: Kirigami.Units.smallSpacing

        QQC2.ScrollView {
            id: diffScroll
            Layout.fillWidth: true
            Layout.maximumHeight: Kirigami.Units.gridUnit * 24
            Layout.preferredHeight: diffLines.implicitHeight
            QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

            Column {
                id: diffLines
                width: diffScroll.availableWidth
                Repeater {
                    model: diff.showAll ? diff.lines : diff.lines.slice(0, diff.limit)
                    delegate: Rectangle {
                        id: line
                        required property string modelData
                        // File headers start with --- and +++, not changes.
                        readonly property string mark: modelData.startsWith("+++") || modelData.startsWith("---")
                            ? "h" : modelData.charAt(0)
                        width: diffLines.width
                        height: lineText.implicitHeight
                        color: mark === "+" ? Kirigami.ColorUtils.tintWithAlpha(Kirigami.Theme.backgroundColor, Kirigami.Theme.positiveTextColor, 0.2)
                            : mark === "-" ? Kirigami.ColorUtils.tintWithAlpha(Kirigami.Theme.backgroundColor, Kirigami.Theme.negativeTextColor, 0.2)
                            : "transparent"
                        QQC2.Label {
                            id: lineText
                            width: parent.width
                            leftPadding: Kirigami.Units.smallSpacing
                            rightPadding: Kirigami.Units.smallSpacing
                            text: line.modelData
                            textFormat: Text.PlainText
                            wrapMode: Text.WrapAnywhere
                            font: Kirigami.Theme.fixedWidthFont
                            opacity: line.mark === "@" || line.mark === "h" || line.mark === "\\" ? 0.6 : 1
                        }
                    }
                }
            }
            background: Rectangle {
                color: Kirigami.Theme.alternateBackgroundColor
                radius: Kirigami.Units.cornerRadius
            }
        }
        QQC2.Button {
            visible: !diff.showAll && diff.lines.length > diff.limit
            flat: true
            text: "Show all " + diff.lines.length.toLocaleString(Qt.locale(), "f", 0) + " lines"
            onClicked: diff.showAll = true
        }
    }

    // Exact text in a fixed-width font, selectable, scrolling when long.
    component CodeText: QQC2.ScrollView {
        id: code
        property string text: ""
        Layout.fillWidth: true
        Layout.preferredWidth: 0
        Layout.maximumHeight: Kirigami.Units.gridUnit * 16
        Layout.preferredHeight: codeBody.implicitHeight
        QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff

        TextEdit {
            id: codeBody
            width: code.availableWidth
            text: code.text
            textFormat: TextEdit.PlainText
            wrapMode: TextEdit.WrapAnywhere
            readOnly: true
            selectByMouse: true
            font: Kirigami.Theme.fixedWidthFont
            color: Kirigami.Theme.textColor
            selectionColor: Kirigami.Theme.highlightColor
            selectedTextColor: Kirigami.Theme.highlightedTextColor
            padding: Kirigami.Units.smallSpacing
        }
        background: Rectangle {
            color: Kirigami.Theme.alternateBackgroundColor
            radius: Kirigami.Units.cornerRadius
        }
    }

    Connections {
        target: page.chat
        function onErrorChanged() {
            page.logExplanation = page.error.kind === "ollama" && page.ownServer ? page.server.recentExplanation() : ""
        }
    }
    Connections {
        // The log can arrive a moment after the failed request.
        target: page.server
        enabled: page.error.kind === "ollama" && page.ownServer && page.logExplanation === ""
        function onLogAppended() {
            page.logExplanation = page.server.recentExplanation()
        }
    }

    // Keep-alive can unload the model at any time; keep Unload honest.
    Timer {
        interval: 5000
        repeat: true
        running: true
        onTriggered: page.chat.checkLoaded()
    }

    TextEdit {
        id: clipboardHelper
        visible: false
    }

    FolderDialog {
        id: workspaceDialog
        title: page.tools ? "Choose another folder for the tools" : "Choose the folder the model may look through"
        currentFolder: page.tools ? "file://" + page.tools.workspace
            : StandardPaths.writableLocation(StandardPaths.HomeLocation)
        onAccepted: page.chat.setWorkspace(page.localPath(selectedFolder))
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
        id: unsaveDialog
        title: "Stop saving this chat?"
        subtitle: "Its saved copy will be deleted. The chat stays open until you quit Armillary, then it is gone."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Delete saved copy"
                icon.name: "edit-delete"
                onTriggered: {
                    unsaveDialog.close()
                    page.chat.setSavedNow(false)
                }
            }
        ]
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

    // Changes the open chat's context: a slider, whether it fits, and
    // a way to keep it as a variant of the model.
    component ContextPopup: QQC2.Popup {
        id: popup

        readonly property string model: page.conversation.model ?? ""
        readonly property int trained: page.meter.trained ?? 1048576
        readonly property int modelDefault: page.meter.modelDefault ?? 4096
        // What the slider shows; `useDefault` once reset to the default.
        property int chosen: 4096
        property bool useDefault: true
        readonly property int effective: Math.min(chosen, trained)
        readonly property bool changed: useDefault ? !!page.meter.chatContext
            : chosen !== (page.meter.chatContext ?? 0)
        readonly property var plan: JSON.parse(page.planner.result)
        readonly property bool planned: plan.total !== undefined && page.planner.model === model
        readonly property int minExp: 11
        readonly property int maxExp: Math.max(minExp, Math.ceil(Math.log2(trained)))

        function openFor() {
            useDefault = !page.meter.chatContext
            chosen = page.meter.chatContext ?? modelDefault
            open()
        }
        function choose(n) {
            chosen = Math.max(256, Math.min(Math.round(n), trained))
            useDefault = false
        }
        onEffectiveChanged: if (opened) estimate()
        onOpened: estimate()
        function estimate() {
            page.planner.model = model
            page.planner.context = effective
        }

        parent: meterBox
        x: parent.width - width
        y: parent.height + Kirigami.Units.smallSpacing
        // Kept inside the window, however narrow it is.
        margins: Kirigami.Units.smallSpacing
        width: Math.min(Kirigami.Units.gridUnit * 24, page.width - margins * 2)
        padding: Kirigami.Units.largeSpacing
        closePolicy: QQC2.Popup.CloseOnEscape | QQC2.Popup.CloseOnPressOutsideParent

        contentItem: ColumnLayout {
            spacing: Kirigami.Units.smallSpacing

            Kirigami.Heading {
                level: 4
                text: "Context for this chat"
            }
            QQC2.Label {
                Layout.fillWidth: true
                // Wrap at the popup's width, not the text's own.
                Layout.preferredWidth: 0
                wrapMode: Text.Wrap
                font: Kirigami.Theme.smallFont
                opacity: 0.8
                text: "How much of the conversation the model can see. Only this chat changes, and the model reloads once on your next message."
            }
            RowLayout {
                Layout.fillWidth: true
                QQC2.Slider {
                    Layout.fillWidth: true
                    from: popup.minExp
                    to: popup.maxExp
                    stepSize: 1
                    snapMode: QQC2.Slider.SnapAlways
                    value: Math.log2(Math.max(2048, popup.effective))
                    onMoved: popup.choose(Math.pow(2, value))
                }
                QQC2.SpinBox {
                    from: 256
                    to: popup.trained
                    stepSize: 1024
                    editable: true
                    value: popup.effective
                    onValueModified: popup.choose(value)
                }
            }
            RowLayout {
                Layout.fillWidth: true
                QQC2.Label {
                    Layout.fillWidth: true
                    Layout.preferredWidth: 0
                    wrapMode: Text.Wrap
                    font: Kirigami.Theme.smallFont
                    text: popup.useDefault
                        ? "Using the default for " + popup.model + ": " + page.tokens(popup.modelDefault) + " tokens."
                        : "Default for " + popup.model + ": " + page.tokens(popup.modelDefault) + " tokens."
                }
                QQC2.ToolButton {
                    visible: !popup.useDefault
                    icon.name: "edit-undo"
                    text: "Use default"
                    onClicked: {
                        popup.chosen = popup.modelDefault
                        popup.useDefault = true
                    }
                }
            }
            QQC2.Label {
                Layout.fillWidth: true
                Layout.preferredWidth: 0
                visible: !popup.useDefault && popup.chosen > popup.trained
                wrapMode: Text.Wrap
                font: Kirigami.Theme.smallFont
                color: Kirigami.Theme.neutralTextColor
                text: "This chat asked for " + page.tokens(popup.chosen) + " tokens, but " + popup.model
                    + " takes at most " + page.tokens(popup.trained) + ", so it gets that."
            }
            MemoryPanel {
                Layout.fillWidth: true
                compact: true
                r: popup.planned ? popup.plan : ({})
            }
            RowLayout {
                Layout.fillWidth: true
                QQC2.Button {
                    text: "Apply to this chat"
                    icon.name: "dialog-ok-apply"
                    enabled: popup.changed && !page.chat.busy
                    onClicked: {
                        page.chat.setContext(popup.useDefault ? 0 : popup.chosen)
                        popup.close()
                    }
                }
                Item { Layout.fillWidth: true }
                QQC2.Button {
                    flat: true
                    text: "Save as variant…"
                    icon.name: "document-save-as"
                    QQC2.ToolTip.text: "Keep this context for every chat and app, as a variant of " + popup.model
                    QQC2.ToolTip.visible: hovered
                    onClicked: {
                        popup.close()
                        applicationWindow().showTuner(popup.model, popup.effective, true)
                    }
                }
            }
        }
    }
}
