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
    /// Estimates memory for the context popover.
    required property Planner planner
    readonly property var conversation: JSON.parse(chat.conversation)
    readonly property var messages: conversation.messages ?? []
    readonly property var conversations: JSON.parse(chat.conversations)
    readonly property var models: JSON.parse(chat.models)
    readonly property var live: JSON.parse(chat.live)
    readonly property var error: JSON.parse(chat.error)
    readonly property var meter: JSON.parse(chat.meter)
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
        if (lastMessage.stopped && messages.length >= 2) return messages.length - 2
        return -1
    }
    property bool editing: false
    // The time of the error the user closed; a newer one shows again.
    property real dismissedError: 0
    readonly property bool serverDown: server.state === "stopped" || server.state === "exited"
    // A server should answer; until then the server banner speaks.
    readonly property bool serverUp: server.state === "running" || server.state === "external"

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

            RowLayout {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing

                QQC2.ComboBox {
                    Layout.fillWidth: true
                    Layout.minimumWidth: Kirigami.Units.gridUnit * 6
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 16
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
                QQC2.Button {
                    visible: page.models.length === 0
                    text: "Import a model…"
                    icon.name: "document-import"
                    QQC2.ToolTip.text: "No models are installed yet. Import a .gguf file you've downloaded."
                    QQC2.ToolTip.visible: hovered
                    onClicked: applicationWindow().showImporter()
                }
                QQC2.ToolButton {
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
                    text: "Think"
                    visible: page.chat.canThink
                    enabled: !page.chat.busy
                    checked: page.conversation.think ?? true
                    onToggled: page.chat.setThink(checked)
                    QQC2.ToolTip.text: "Let the model reason before it answers. Off is faster."
                    QQC2.ToolTip.visible: hovered
                }
                // ── Context meter: click to change this chat's context ──
                QQC2.ToolButton {
                    id: meterBox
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
                            + "When it is full, Ollama silently stops showing the model the oldest messages. Click to change it for this chat."
                    }

                    ContextPopup {
                        id: contextPopup
                    }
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
                type: Kirigami.MessageType.Error
                text: [page.error.message ?? "",
                       page.logExplanation || (page.error.hint ?? "")].filter(t => t).join("\n")
                actions: [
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

                    delegate: MessageItem {
                        required property var modelData
                        required property int index
                        width: ListView.view.width
                        message: modelData
                        isLast: index === page.messages.length - 1
                        editable: index === page.editableIndex
                        dropMarker: index > 0 && index === (page.meter.firstVisible ?? 0)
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
                            thinkingDisplay: page.live.thinkingDisplay ?? "",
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
                        text: page.conversation.model ? "Ask " + page.conversation.model + " something"
                            : page.models.length === 0 && !page.serverDown ? "No models installed yet"
                            : "Choose a model to start"
                        explanation: page.chat.saved
                            ? "This chat will be saved on this computer only, in ~/.local/share/armillary."
                            : "This chat won't be saved: it stays in memory until you quit. Switch on Save to keep it."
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
        // Ollama no longer shows the model anything above this message.
        property bool dropMarker: false
        readonly property bool mine: message.role === "user"
        readonly property var stats: message.stats ?? null
        readonly property bool hasThinking: (message.thinking ?? "") !== ""
        // While the model thinks, its reasoning is open; afterwards it folds
        // away, and a click opens it again.
        property bool thinkingOpen: false
        readonly property bool showThinking: isLive ? page.live.thinkingNow === true : thinkingOpen

        spacing: Kirigami.Units.smallSpacing

        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.bottomMargin: Kirigami.Units.largeSpacing
            visible: item.dropMarker
            Kirigami.Separator { Layout.fillWidth: true }
            QQC2.Label {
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
                if (item.isLive && page.live.thinkingNow)
                    return "Thinking… " + page.seconds(page.live.thinkingMs ?? 0)
                const ms = item.isLive ? page.live.thinkingMs : item.stats?.thinkingMs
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
            visible: item.isLive && page.live.waiting === true
            opacity: 0.7
            text: (page.live.loading
                    ? "Loading " + (page.conversation.model ?? "the model") + " into memory… "
                    : "Reading the conversation… ")
                + page.seconds(page.live.elapsedMs ?? 0)
        }

        Rectangle {
            Layout.fillWidth: !item.mine
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            Layout.leftMargin: item.mine ? Kirigami.Units.gridUnit * 4 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.maximumWidth: item.width - Layout.leftMargin - Layout.rightMargin
            visible: (item.message.content ?? "") !== "" || !item.isLive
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

        RowLayout {
            Layout.leftMargin: item.mine ? 0 : Kirigami.Units.largeSpacing
            Layout.rightMargin: Kirigami.Units.largeSpacing
            Layout.alignment: item.mine ? Qt.AlignRight : Qt.AlignLeft
            visible: !item.isLive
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
        width: Kirigami.Units.gridUnit * 24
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
