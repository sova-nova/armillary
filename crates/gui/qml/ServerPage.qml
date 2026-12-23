import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Starts, stops and restarts an `ollama serve` that Armillary owns, with
// the settings chosen here, and shows its log. A server started anywhere
// else is shown but never touched (ADR 0005).
Kirigami.ScrollablePage {
    id: page

    required property ServerControl server
    readonly property var detail: JSON.parse(server.detail)
    readonly property var saved: JSON.parse(server.settings)
    readonly property var binaries: JSON.parse(server.binaries)
    readonly property bool ours: ["starting", "running", "stopping"].includes(server.state)
    readonly property bool busy: ["checking", "stopping"].includes(server.state)

    // The settings being edited; null means "Ollama's default".
    property var edit: ({})
    // The saved settings the form was last filled from.
    property string filledFrom: ""
    readonly property var errors: JSON.parse(server.validate(JSON.stringify(edit)))
    readonly property bool dirty: JSON.stringify(edit) !== JSON.stringify(saved)

    function revert() {
        edit = JSON.parse(server.settings)
        filledFrom = JSON.stringify(edit)
    }
    function set(key, value) {
        const copy = Object.assign({}, edit)
        copy[key] = value
        edit = copy
    }
    // Empty text means unset.
    function setNumber(key, text) {
        const t = text.trim()
        set(key, t === "" ? null : Number(t))
    }
    function setText(key, text) {
        const t = text.trim()
        set(key, t === "" ? null : t)
    }
    function apply() {
        if (server.state === "running" && server.loadedModels > 0)
            restartDialog.open()
        else
            server.apply(JSON.stringify(edit))
    }

    Component.onCompleted: {
        revert()
        logConnections.onLogAppended(server.logLines())
    }
    Connections {
        target: page.server
        // New saved settings (first load, or after saving) refresh the
        // form, unless the user has unsaved edits.
        function onSettingsChanged() {
            const current = JSON.stringify(page.edit)
            if (current === page.filledFrom || current === JSON.stringify(page.saved))
                page.revert()
        }
    }

    title: "Server"
    actions: [
        Kirigami.Action {
            text: page.server.state === "running" ? "Save and restart"
                : page.server.state === "external" ? "Save"
                : "Save and start"
            icon.name: page.server.state === "running" ? "view-refresh" : "media-playback-start"
            enabled: !page.busy && page.server.state !== "starting" && Object.keys(page.errors).length === 0
                && (page.dirty || page.server.state !== "external")
            onTriggered: page.apply()
        },
        Kirigami.Action {
            text: "Stop"
            icon.name: "media-playback-stop"
            visible: page.ours
            enabled: page.server.state !== "stopping"
            onTriggered: page.server.loadedModels > 0 ? stopDialog.open() : page.server.stop()
        },
        Kirigami.Action {
            text: "Revert"
            icon.name: "edit-undo"
            enabled: page.dirty
            onTriggered: page.revert()
        }
    ]

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        // ── State ──
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: true
            type: {
                switch (page.server.state) {
                case "running": return Kirigami.MessageType.Positive
                case "exited": return Kirigami.MessageType.Error
                case "external": return Kirigami.MessageType.Warning
                default: return Kirigami.MessageType.Information
                }
            }
            text: {
                const d = page.detail
                switch (page.server.state) {
                case "checking": return "Looking for a running Ollama…"
                case "stopped": return "Armillary's server is not running. Save and start runs ollama serve with the settings below."
                case "starting": return "Starting ollama serve (pid " + d.pid + ")…"
                    + (d.slow ? " This is taking a while; the log below shows what it is doing." : "")
                case "running": return "Ollama " + (d.version ?? "") + " is running (pid " + d.pid + "), started by Armillary. It stops when you quit Armillary."
                case "stopping": return "Stopping the server and its models…"
                case "exited": return "The server stopped by itself (" + d.exit + ")."
                    + (d.explanation ? "\n" + d.explanation : " The last lines of its log are below.")
                case "external": return "Ollama " + (d.version ?? "") + " is already running, started by " + d.who + ". "
                    + "Armillary never stops or changes a server it didn't start. To let Armillary run it with the settings below, stop that one yourself "
                    + "(Ctrl+C in its terminal, or sudo systemctl stop ollama for the service), then come back here."
                default: return ""
                }
            }
            // Left out rather than hidden: even an invisible action makes
            // InlineMessage's height a binding loop when the text wraps.
            actions: ["stopped", "exited"].includes(page.server.state) ? [startAction] : []
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!page.detail.error
            type: Kirigami.MessageType.Error
            text: page.detail.error ?? ""
        }
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!page.detail.notice
            type: Kirigami.MessageType.Positive
            text: page.detail.notice ?? ""
        }

        // The outside server's settings, so they can be compared.
        QQC2.Label {
            Layout.fillWidth: true
            visible: page.server.state === "external"
            wrapMode: Text.Wrap
            opacity: 0.8
            text: {
                const s = page.detail.outsideSettings
                if (!s) return "Its settings can't be read (only your own processes' and the systemd unit's are visible)."
                const parts = []
                parts.push("flash attention " + s.flash_attention)
                parts.push("KV cache " + (s.kv_cache_type ?? "f16"))
                parts.push("keep-alive " + (s.keep_alive ?? "5m"))
                parts.push("context " + (s.context_length ?? "default"))
                parts.push("parallel " + (s.num_parallel ?? 1))
                if (s.debug) parts.push("debug log")
                if (s.models) parts.push("models in " + s.models)
                return "It runs with: " + parts.join(", ") + "."
            }
        }

        // ── Settings ──
        Kirigami.FormLayout {
            Layout.fillWidth: true

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Settings"
            }

            QQC2.Label {
                Kirigami.FormData.label: "Ollama:"
                visible: page.binaries.length <= 1
                text: page.binaries.length === 0 ? "No ollama found on PATH"
                    : page.binaries[0].path + (page.binaries[0].version ? "  (" + page.binaries[0].version + ")" : "")
            }
            QQC2.ComboBox {
                Kirigami.FormData.label: "Ollama:"
                visible: page.binaries.length > 1
                Layout.fillWidth: true
                model: page.binaries.map(b => b.path + (b.version ? "  (" + b.version + ")" : ""))
                currentIndex: {
                    const i = page.binaries.findIndex(b => b.path === page.edit.binary)
                    return i < 0 ? 0 : i
                }
                // The first on PATH is stored as "unset", so it follows PATH.
                onActivated: index => page.set("binary", index === 0 ? null : page.binaries[index].path)
            }
            Hint {
                visible: page.binaries.length > 1
                text: "You have more than one ollama installed. The first is what typing ollama in a terminal runs."
            }

            QQC2.ComboBox {
                Kirigami.FormData.label: "Flash attention:"
                model: ["Auto (llama.cpp decides)", "On", "Off"]
                readonly property var values: ["auto", "on", "off"]
                currentIndex: Math.max(0, values.indexOf(page.edit.flash_attention ?? "auto"))
                onActivated: index => page.set("flash_attention", values[index])
            }
            Hint {
                text: "A faster way to compute attention that also uses less memory. Auto turns it on where your GPU supports it, which is almost always right. (OLLAMA_FLASH_ATTENTION)"
            }

            QQC2.ComboBox {
                id: cacheBox
                Kirigami.FormData.label: "KV cache type:"
                model: ["f16 (default)", "q8_0", "q4_0"]
                readonly property var values: [null, "q8_0", "q4_0"]
                currentIndex: Math.max(0, values.indexOf(page.edit.kv_cache_type === "f16" ? null : page.edit.kv_cache_type ?? null))
                onActivated: index => page.set("kv_cache_type", values[index])
            }
            Hint {
                text: "How precisely the cache stores each value, for every model. q8_0 halves every model's cache with almost no quality loss, which leaves room for a longer context; q4_0 quarters it but can blur details in long conversations. A quantized cache needs flash attention. The planner shows what it saves for each model. (OLLAMA_KV_CACHE_TYPE)"
            }
            FieldError { field: "kv_cache_type" }

            QQC2.TextField {
                Kirigami.FormData.label: "Keep-alive:"
                placeholderText: "5m (default)"
                text: page.edit.keep_alive ?? ""
                onTextEdited: page.setText("keep_alive", text)
            }
            Hint {
                text: "How long a model stays loaded after its last request. Loading takes seconds; keeping it holds its memory. Use 30m or 1h to keep it ready, 0 to unload at once, or -1 to never unload. (OLLAMA_KEEP_ALIVE)"
            }
            FieldError { field: "keep_alive" }

            QQC2.TextField {
                Kirigami.FormData.label: "Default context:"
                placeholderText: "Ollama's default (depends on your VRAM)"
                validator: IntValidator { bottom: 0 }
                text: page.edit.context_length ?? ""
                onTextEdited: page.setNumber("context_length", text)
            }
            Hint {
                text: "The context, in tokens, for models that don't set their own num_ctx. Ollama picks 4096 below 24 GB of VRAM. A model's own setting, from the tuner, wins over this. (OLLAMA_CONTEXT_LENGTH)"
            }
            FieldError { field: "context_length" }

            QQC2.TextField {
                Kirigami.FormData.label: "Parallel requests:"
                placeholderText: "1 (default)"
                validator: IntValidator { bottom: 0 }
                text: page.edit.num_parallel ?? ""
                onTextEdited: page.setNumber("num_parallel", text)
            }
            Hint {
                text: "How many requests one model answers at the same time. Each gets its own full cache, so 2 doubles every model's cache. On a single-user desktop, 1 is usually right. (OLLAMA_NUM_PARALLEL)"
            }
            FieldError { field: "num_parallel" }

            QQC2.TextField {
                Kirigami.FormData.label: "Max loaded models:"
                placeholderText: "3 per GPU (default)"
                validator: IntValidator { bottom: 0 }
                text: page.edit.max_loaded_models ?? ""
                onTextEdited: page.setNumber("max_loaded_models", text)
            }
            Hint {
                text: "How many models may stay loaded at once. Ollama unloads the oldest when a new one doesn't fit anyway. (OLLAMA_MAX_LOADED_MODELS)"
            }
            FieldError { field: "max_loaded_models" }

            QQC2.CheckBox {
                id: advanced
                Kirigami.FormData.label: "Advanced:"
                text: "Show"
            }

            QQC2.CheckBox {
                Kirigami.FormData.label: "Debug log:"
                visible: advanced.checked
                text: "Log more detail"
                checked: page.edit.debug ?? false
                onToggled: page.set("debug", checked)
            }
            Hint {
                visible: advanced.checked
                text: "Adds detail to the log below, useful when a model fails to load. (OLLAMA_DEBUG)"
            }

            QQC2.TextField {
                Kirigami.FormData.label: "Reserved VRAM:"
                visible: advanced.checked
                placeholderText: "0 MiB (default)"
                validator: IntValidator { bottom: 0 }
                // Stored in bytes; edited in MiB.
                text: page.edit.gpu_overhead != null ? Math.round(page.edit.gpu_overhead / 1048576) : ""
                onTextEdited: page.set("gpu_overhead", text.trim() === "" ? null : Number(text) * 1048576)
            }
            Hint {
                visible: advanced.checked
                text: "MiB of each GPU's memory that Ollama leaves alone, for the desktop or a game. Ollama puts fewer layers on the GPU to stay under it. (OLLAMA_GPU_OVERHEAD)"
            }

            QQC2.TextField {
                Kirigami.FormData.label: "Model store:"
                visible: advanced.checked
                Layout.fillWidth: true
                placeholderText: "~/.ollama/models (default)"
                text: page.edit.models ?? ""
                onTextEdited: page.setText("models", text)
            }
            Hint {
                visible: advanced.checked
                text: "The folder Ollama keeps models in. A different folder shows a different set of models. (OLLAMA_MODELS)"
            }
            FieldError { field: "models" }

            QQC2.CheckBox {
                Kirigami.FormData.label: "Cloud:"
                visible: advanced.checked
                text: "Turn off Ollama's cloud features"
                checked: page.edit.no_cloud ?? false
                onToggled: page.set("no_cloud", checked)
            }
            Hint {
                visible: advanced.checked
                text: "Disables cloud models and web search, so nothing you type can leave this machine through Ollama. (OLLAMA_NO_CLOUD)"
            }

            QQC2.Label {
                Kirigami.FormData.label: "Saved in:"
                text: page.server.configPath
                opacity: 0.7
            }
        }

        // ── Log ──
        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: Kirigami.Units.largeSpacing

            Kirigami.Heading {
                level: 2
                text: "Log"
                Layout.fillWidth: true
            }
            Kirigami.SearchField {
                id: search
                Layout.preferredWidth: Kirigami.Units.gridUnit * 14
                placeholderText: "Search the log…"
                onTextChanged: logView.refilter()
            }
            QQC2.Button {
                text: "Copy all"
                icon.name: "edit-copy"
                enabled: logModel.count > 0
                onClicked: {
                    clipboardHelper.text = page.server.logText()
                    clipboardHelper.selectAll()
                    clipboardHelper.copy()
                    clipboardHelper.text = ""
                    applicationWindow().showPassiveNotification("Copied " + logModel.count + " lines")
                }
            }
        }

        QQC2.Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            opacity: 0.7
            font: Kirigami.Theme.smallFont
            text: "Only the log of a server Armillary started is shown. The last " + logView.limit.toLocaleString(Qt.locale(), "f", 0)
                + " lines are kept in memory, not saved to disk."
        }

        QQC2.Frame {
            Layout.fillWidth: true
            Layout.preferredHeight: Kirigami.Units.gridUnit * 20
            padding: 0

            Kirigami.PlaceholderMessage {
                anchors.centerIn: parent
                width: parent.width - Kirigami.Units.gridUnit * 4
                visible: logView.count === 0
                text: logModel.count === 0 ? "No log yet" : "No lines match"
            }

            QQC2.ScrollView {
                anchors.fill: parent

                ListView {
                    id: logView

                    readonly property int limit: 5000
                    // Follow new lines until the user scrolls up.
                    property bool follow: true
                    property bool scrolling: false

                    function matches(line) {
                        const q = search.text.trim().toLowerCase()
                        return q === "" || line.text.toLowerCase().includes(q)
                    }
                    function refilter() {
                        filtered.clear()
                        for (let i = 0; i < logModel.count; i++) {
                            const line = logModel.get(i)
                            if (matches(line))
                                filtered.append(line)
                        }
                        scrollToEnd()
                    }
                    function scrollToEnd() {
                        if (!follow) return
                        scrolling = true
                        positionViewAtEnd()
                        scrolling = false
                    }

                    clip: true
                    model: search.text.trim() === "" ? logModel : filtered
                    onContentYChanged: if (!scrolling && (moving || dragging)) follow = atYEnd
                    onMovementEnded: follow = atYEnd

                    delegate: ColumnLayout {
                        required property string text
                        required property string severity
                        required property string explanation

                        width: ListView.view.width
                        spacing: 0

                        QQC2.Label {
                            Layout.fillWidth: true
                            Layout.leftMargin: Kirigami.Units.smallSpacing
                            Layout.rightMargin: Kirigami.Units.smallSpacing
                            text: parent.text
                            wrapMode: Text.WrapAnywhere
                            font.family: "monospace"
                            font.pointSize: Kirigami.Theme.smallFont.pointSize
                            color: parent.severity === "error" ? Kirigami.Theme.negativeTextColor
                                : parent.severity === "warning" ? Kirigami.Theme.neutralTextColor
                                : Kirigami.Theme.textColor
                        }
                        QQC2.Label {
                            Layout.fillWidth: true
                            Layout.leftMargin: Kirigami.Units.gridUnit
                            Layout.bottomMargin: Kirigami.Units.smallSpacing
                            visible: parent.explanation !== ""
                            text: "→ " + parent.explanation
                            wrapMode: Text.Wrap
                            font.bold: true
                        }
                    }
                }
            }
        }

        QQC2.CheckBox {
            text: "Follow new lines"
            checked: logView.follow
            onToggled: {
                logView.follow = checked
                logView.scrollToEnd()
            }
        }
    }

    // The state banner's button.
    Kirigami.Action {
        id: startAction
        text: "Start"
        icon.name: "media-playback-start"
        onTriggered: page.server.start()
    }

    ListModel { id: logModel }
    ListModel { id: filtered }

    Connections {
        id: logConnections
        target: page.server
        function onLogAppended(lines) {
            const batch = JSON.parse(lines).map(l => ({ text: l.text, severity: l.severity, explanation: l.explanation ?? "" }))
            for (const line of batch) {
                logModel.append(line)
                if (search.text.trim() !== "" && logView.matches(line))
                    filtered.append(line)
            }
            const extra = logModel.count - logView.limit
            if (extra > 0)
                logModel.remove(0, extra)
            const extraFiltered = filtered.count - logView.limit
            if (extraFiltered > 0)
                filtered.remove(0, extraFiltered)
            logView.scrollToEnd()
        }
        function onLogCleared() {
            logModel.clear()
            filtered.clear()
            logView.follow = true
        }
    }

    // Copying goes through a text field, the simplest clipboard access in QML.
    TextEdit {
        id: clipboardHelper
        visible: false
    }

    Kirigami.PromptDialog {
        id: restartDialog
        title: "Restart the server?"
        subtitle: "Loaded models will be unloaded, and an answer in progress will be cut off."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Restart"
                icon.name: "view-refresh"
                onTriggered: {
                    restartDialog.close()
                    page.server.apply(JSON.stringify(page.edit))
                }
            }
        ]
    }

    Kirigami.PromptDialog {
        id: stopDialog
        title: "Stop the server?"
        subtitle: "Loaded models will be unloaded, and an answer in progress will be cut off."
        standardButtons: Kirigami.Dialog.Cancel
        customFooterActions: [
            Kirigami.Action {
                text: "Stop"
                icon.name: "media-playback-stop"
                onTriggered: {
                    stopDialog.close()
                    page.server.stop()
                }
            }
        ]
    }

    component Hint: QQC2.Label {
        Layout.fillWidth: true
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        wrapMode: Text.Wrap
        opacity: 0.7
        font: Kirigami.Theme.smallFont
    }

    component FieldError: QQC2.Label {
        required property string field
        Layout.fillWidth: true
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        visible: !!page.errors[field]
        text: page.errors[field] ?? ""
        wrapMode: Text.Wrap
        color: Kirigami.Theme.negativeTextColor
    }
}
