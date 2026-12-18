import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Edit a model's parameters and system prompt, and save the result as a
// variant. The variant is rebuilt from the original's weights with
// exactly what this page shows, so nothing is inherited by surprise.
// The planner's memory estimate stays at the top and follows the
// context as you change it.
Kirigami.ScrollablePage {
    id: page

    required property Tuner tuner
    required property Planner planner
    /// A context to fill in once the model has loaded (from chat).
    property int pendingContext: 0
    /// Opened from a chat: go back to it once the variant is saved.
    property bool returnToChat: false

    readonly property var info: JSON.parse(tuner.info)
    readonly property var status: JSON.parse(tuner.status)
    readonly property bool ready: info.specs !== undefined
    readonly property var models: JSON.parse(planner.models)
    readonly property bool busy: status.state === "saving" || status.state === "verifying" || status.state === "loading"
    // The planner's estimate, once it is for this model.
    readonly property var plan: JSON.parse(planner.result)
    readonly property bool planned: plan.total !== undefined && planner.model === tuner.model
    // The context the model will get: the one set here, or its default.
    readonly property int context: {
        const set = Number(edits.params.num_ctx)
        return set > 0 ? set : (planned ? plan.context : 4096)
    }
    readonly property int trained: planned ? plan.trainedContext : 1048576
    // Slider positions are powers of two from 2K to the trained context.
    readonly property int minExp: 11
    readonly property int maxExp: Math.max(minExp, Math.ceil(Math.log2(trained)))

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(bytes < 1073741824 ? 2 : 1) + " GiB"
    }
    function tokens(n) {
        return Number(n).toLocaleString(Qt.locale(), "f", 0)
    }
    function setContext(n) {
        setParam("num_ctx", Math.max(256, Math.min(Math.round(n), trained)))
    }

    // The edited state: every offered parameter (null = not set) and the
    // system prompt. Replaced, never mutated, so bindings notice.
    property var edits: ({ params: {}, system: "" })
    property bool nameEdited: false

    // Re-evaluated whenever the edits, the name or the loaded model change.
    readonly property var preview: (tuner.info, JSON.parse(tuner.preview(JSON.stringify(edits), nameField.text)))
    readonly property var errors: preview.errors ?? {}
    readonly property bool hasErrors: Object.keys(errors).length > 0

    function resetEdits() {
        const params = {}
        for (const spec of info.specs ?? [])
            params[spec.name] = spec.value
        edits = { params: params, system: info.system ?? "" }
        if (pendingContext > 0) {
            setParam("num_ctx", pendingContext)
            pendingContext = 0
        }
        nameEdited = false
        nameField.text = suggestedName()
        syncPlanner()
    }

    function setParam(name, value) {
        const params = Object.assign({}, edits.params)
        params[name] = value
        edits = { params: params, system: edits.system }
        if (!nameEdited)
            nameField.text = suggestedName()
        if (name === "num_ctx")
            syncPlanner()
    }

    // The planner estimates memory at the context shown here.
    function syncPlanner() {
        const ctx = Number(edits.params.num_ctx)
        planner.model = tuner.model
        planner.context = ctx > 0 && Number.isInteger(ctx) ? ctx : 0
    }

    function suggestedName() {
        const model = tuner.model
        const colon = model.lastIndexOf(":")
        const base = colon >= 0 ? model.slice(0, colon) : model
        const tag = colon >= 0 ? model.slice(colon + 1) : "latest"
        const ctx = Number(edits.params.num_ctx)
        const suffix = ctx > 0 && ctx !== Number(info.specs?.find(s => s.name === "num_ctx")?.value)
            ? Math.round(ctx / 1024) + "k" : "custom"
        return base + "-" + suffix + ":" + tag
    }

    function show(value) {
        return value === null || value === undefined ? "" : String(value)
    }

    title: "Tune a model"

    Connections {
        target: page.tuner
        function onInfoChanged() { page.resetEdits() }
        function onStatusChanged() {
            // A variant that failed its test load stays here, so the
            // warning can be read.
            const s = page.status
            if (page.returnToChat && s.state === "done" && (!s.verified || s.verified.ok))
                applicationWindow().variantSaved(s.name)
        }
    }
    Component.onCompleted: if (ready) resetEdits()

    // Fixed above the scrolling form: what is being tuned, and whether it
    // fits at the context chosen below.
    header: QQC2.Pane {
        padding: Kirigami.Units.largeSpacing
        bottomPadding: Kirigami.Units.smallSpacing
        background: Rectangle {
            color: Kirigami.Theme.backgroundColor
            Kirigami.Separator {
                anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
            }
        }

        ColumnLayout {
            anchors.fill: parent
            spacing: Kirigami.Units.smallSpacing

            RowLayout {
                Layout.fillWidth: true
                QQC2.Label { text: "Model:" }
                QQC2.ComboBox {
                    Layout.fillWidth: true
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 20
                    model: page.models
                    currentIndex: page.models.indexOf(page.tuner.model)
                    displayText: currentIndex < 0 ? (page.tuner.model || "Choose an installed model") : currentText
                    onActivated: index => page.tuner.model = page.models[index]
                }
                QQC2.ToolButton {
                    icon.name: "view-refresh"
                    text: "Reload"
                    display: QQC2.AbstractButton.IconOnly
                    QQC2.ToolTip.text: "Read the model list and memory again"
                    QQC2.ToolTip.visible: hovered
                    onClicked: page.planner.reload()
                }
            }
            MemoryPanel {
                Layout.fillWidth: true
                visible: page.ready && page.planned
                r: page.plan
            }
        }
    }

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: page.ready && !page.info.rebuildable
            type: Kirigami.MessageType.Error
            text: page.info.rebuildError ?? ""
        }

        Kirigami.PlaceholderMessage {
            Layout.fillWidth: true
            visible: !page.ready && page.status.state !== "loading"
            icon.name: "configure"
            text: "Choose a model to tune"
            explanation: "Change its context length, sampling and system prompt, and save the result as a variant. The original stays as it is, and the variant shares its weights, so it takes almost no disk space."
        }

        QQC2.BusyIndicator {
            Layout.alignment: Qt.AlignHCenter
            visible: page.status.state === "loading"
            running: visible
        }

        // ── Parameters ──
        Kirigami.FormLayout {
            id: form
            Layout.fillWidth: true
            visible: page.ready

            Repeater {
                model: (page.info.specs ?? []).filter(s => !s.advanced || advanced.checked)
                delegate: ParamRow {}
            }

            QQC2.TextArea {
                Kirigami.FormData.label: "System prompt:"
                Layout.fillWidth: true
                Layout.minimumHeight: Kirigami.Units.gridUnit * 5
                wrapMode: TextEdit.Wrap
                placeholderText: "None. Instructions here are sent at the start of every conversation, e.g. \"Answer briefly and cite sources.\""
                text: page.edits.system
                onTextChanged: if (text !== page.edits.system) page.edits = { params: page.edits.params, system: text }
            }

            QQC2.CheckBox {
                id: advanced
                Kirigami.FormData.label: "More:"
                text: "Show advanced settings"
            }
        }

        // ── Template (read-only) ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: page.ready && advanced.checked
            spacing: Kirigami.Units.smallSpacing

            Kirigami.Heading { level: 3; text: "Chat template" }
            QQC2.Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                opacity: 0.7
                text: "How Ollama lays out the conversation for the model. It uses " + (page.info.templateSource ?? "") + ". It is shown for reference and isn't edited here."
            }
            QQC2.ScrollView {
                Layout.fillWidth: true
                Layout.preferredHeight: Kirigami.Units.gridUnit * 8
                QQC2.TextArea {
                    readOnly: true
                    font.family: "monospace"
                    text: page.info.template ?? ""
                }
            }
        }

        // ── Server-wide what-ifs (estimate only) ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: page.ready && advanced.checked
            spacing: Kirigami.Units.smallSpacing

            Kirigami.Heading { level: 3; text: "Server settings (estimate only)" }
            Hint {
                text: "These are server settings, so they apply to every model and aren't saved in the variant. Changing them here only changes the estimate above; to change them for real, use the Server page. They start at what your server uses."
            }
            Kirigami.FormLayout {
                Layout.fillWidth: true

                QQC2.ComboBox {
                    id: cacheBox
                    Kirigami.FormData.label: "KV cache type:"
                    model: ["f16", "q8_0", "q4_0"]
                    currentIndex: Math.max(0, model.indexOf(page.planner.cache))
                    onActivated: index => page.planner.cache = model[index]
                }
                Hint {
                    text: "How precisely the cache stores each value. q8_0 halves the cache with almost no quality loss; q4_0 quarters it but can blur details in long conversations. (OLLAMA_KV_CACHE_TYPE)"
                }
                Hint {
                    visible: page.planned && page.planner.cache !== "q8_0" && page.plan.hints.byCache.q8_0 !== null
                    emphasis: true
                    text: !page.planned || page.plan.hints.byCache.q8_0 === null ? "" : page.planner.cache === "f16"
                        ? "q8_0 would save " + page.gib(page.plan.kvCache - page.plan.hints.byCache.q8_0 + page.plan.recurrentState) + " here."
                        : "q8_0 would use " + page.gib(page.plan.hints.byCache.q8_0 - page.plan.kvCache - page.plan.recurrentState) + " more, for better accuracy."
                }
                QQC2.SpinBox {
                    Kirigami.FormData.label: "Parallel requests:"
                    from: 1
                    to: 16
                    value: page.planner.parallel
                    onValueModified: page.planner.parallel = value
                }
                Hint {
                    text: "How many requests Ollama answers at the same time (OLLAMA_NUM_PARALLEL). Each one gets its own full cache, so 2 doubles the cache. On a single-user desktop, 1 is usually right."
                }
            }
        }

        // ── Memory breakdown ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: page.ready && page.planned && advanced.checked
            spacing: Kirigami.Units.smallSpacing

            Kirigami.Heading { level: 3; text: "Memory estimate" }
            Kirigami.FormLayout {
                Layout.fillWidth: true

                QQC2.Label {
                    Kirigami.FormData.label: "Weights:"
                    text: page.planned ? page.gib(page.plan.weights) + "  (the model file)" : ""
                }
                QQC2.Label {
                    Kirigami.FormData.label: "KV cache:"
                    text: !page.planned ? "" : page.gib(page.plan.kvCache) + "  ("
                        + [page.plan.layers.full > 0 ? page.plan.layers.full + " full-attention layers × " + page.tokens(page.plan.context) + " tokens" : "",
                           page.plan.layers.sliding > 0 ? page.plan.layers.sliding + " sliding-window layers × " + page.tokens(page.plan.layers.window) + "-token window" : ""]
                            .filter(s => s).join(", ") + ")"
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Recurrent state:"
                    visible: page.planned && page.plan.recurrentState > 0
                    text: page.planned ? page.gib(page.plan.recurrentState) + "  (" + page.plan.layers.recurrent + " layers, fixed size)" : ""
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Compute:"
                    text: page.planned ? page.gib(page.plan.compute) + "  (an allowance; llama.cpp sizes this when it loads)" : ""
                }
                QQC2.Label {
                    Kirigami.FormData.label: "Total:"
                    font.bold: true
                    text: page.planned ? page.gib(page.plan.total) : ""
                }
            }
            Hint {
                visible: page.planned && page.plan.loaded !== null
                text: !page.planned || page.plan.loaded === null ? ""
                    : "Loaded now at " + page.tokens(page.plan.loaded.context) + " tokens. Ollama reports " + page.gib(page.plan.loaded.size) + "."
                      + (page.plan.ollamaUndercounts ? " Ollama 0.40 leaves the full-attention part of this model's cache out of that figure, so the real use is higher." : "")
            }
        }

        // ── Modelfile preview ──
        ColumnLayout {
            Layout.fillWidth: true
            visible: page.ready
            spacing: Kirigami.Units.smallSpacing

            RowLayout {
                Kirigami.Heading { level: 3; text: "Modelfile"; Layout.fillWidth: true }
                QQC2.Button {
                    text: "Copy"
                    icon.name: "edit-copy"
                    onClicked: { modelfileText.selectAll(); modelfileText.copy(); modelfileText.deselect() }
                }
            }
            QQC2.Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                opacity: 0.7
                text: "The same variant written by hand. Save it as a file and run `ollama create <name> -f <file>` to get the same model."
            }
            QQC2.TextArea {
                id: modelfileText
                Layout.fillWidth: true
                readOnly: true
                selectByMouse: true
                font.family: "monospace"
                text: page.preview.modelfile ?? ""
            }
        }

        // ── Save ──
        Kirigami.FormLayout {
            Layout.fillWidth: true
            visible: page.ready && page.info.rebuildable

            QQC2.TextField {
                id: nameField
                Kirigami.FormData.label: "Save as:"
                Layout.fillWidth: true
                onTextEdited: page.nameEdited = true
            }
            QQC2.Label {
                visible: !!page.preview.nameError
                color: Kirigami.Theme.negativeTextColor
                text: page.preview.nameError ?? ""
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
            QQC2.CheckBox {
                id: overwrite
                visible: !!page.preview.nameExists
                text: nameField.text.trim() === page.tuner.model || nameField.text.trim() + ":latest" === page.tuner.model
                    ? "Replace the original model" : "Replace the existing model with this name"
            }
            QQC2.Label {
                visible: page.returnToChat
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: "Once it's saved, your chat switches to this variant."
            }
            QQC2.CheckBox {
                id: verify
                checked: true
                text: "Load it once afterwards to check it runs"
            }
            QQC2.Button {
                text: "Save variant"
                icon.name: "document-save"
                enabled: !page.busy && !page.hasErrors && !page.preview.nameError
                    && (!page.preview.nameExists || overwrite.checked)
                onClicked: {
                    if (page.preview.nameExists)
                        confirmReplace.open()
                    else
                        page.tuner.save(JSON.stringify(page.edits), nameField.text, false, verify.checked)
                }
            }
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: page.status.state !== "idle" && page.status.state !== "loading"
            type: page.status.state === "error" ? Kirigami.MessageType.Error
                : page.status.state === "done" ? (page.status.verified && page.status.verified.ok === false ? Kirigami.MessageType.Warning : Kirigami.MessageType.Positive)
                : Kirigami.MessageType.Information
            text: {
                const s = page.status
                let t = s.message ?? ""
                if (s.state === "done" && s.verified)
                    t += s.verified.ok ? " It loads and runs." : " But it failed to load: " + s.verified.message
                if (s.templateNote)
                    t += "\n" + s.templateNote
                return t
            }
        }
    }

    Kirigami.PromptDialog {
        id: confirmReplace
        title: "Replace " + nameField.text.trim() + "?"
        subtitle: "The current settings of this model are replaced. Its weights stay, so you can tune it again, but its old parameters and system prompt are gone."
        standardButtons: Kirigami.Dialog.Ok | Kirigami.Dialog.Cancel
        onAccepted: page.tuner.save(JSON.stringify(page.edits), nameField.text, true, verify.checked)
    }

    // One parameter: a field (or a list for stop sequences), a reset
    // button, what it does, and any validation error.
    component ParamRow: ColumnLayout {
        id: row
        required property var modelData
        readonly property var value: page.edits.params[modelData.name] ?? null
        readonly property string error: page.errors[modelData.name] ?? ""

        Kirigami.FormData.label: modelData.label + ":"
        Layout.fillWidth: true
        spacing: Kirigami.Units.smallSpacing

        readonly property bool isContext: modelData.name === "num_ctx"

        // The context: a slider over powers of two, and an exact number.
        RowLayout {
            visible: row.isContext
            Layout.fillWidth: true
            Layout.maximumWidth: Kirigami.Units.gridUnit * 30

            QQC2.Slider {
                Layout.fillWidth: true
                from: page.minExp
                to: page.maxExp
                stepSize: 1
                snapMode: QQC2.Slider.SnapAlways
                value: Math.log2(Math.max(2048, page.context))
                onMoved: page.setContext(Math.pow(2, value))
            }
            QQC2.SpinBox {
                from: 256
                to: page.trained
                stepSize: 1024
                editable: true
                value: page.context
                onValueModified: page.setContext(value)
            }
            QQC2.Label { text: "tokens" }
            QQC2.ToolButton {
                visible: row.value !== null
                icon.name: "edit-undo"
                text: "Use default"
                display: QQC2.AbstractButton.IconOnly
                QQC2.ToolTip.text: text
                QQC2.ToolTip.visible: hovered
                onClicked: page.setParam(row.modelData.name, null)
            }
        }

        RowLayout {
            visible: row.modelData.kind !== "texts" && !row.isContext
            Layout.fillWidth: true

            QQC2.TextField {
                id: field
                Layout.fillWidth: true
                Layout.maximumWidth: Kirigami.Units.gridUnit * 12
                QQC2.ToolTip.text: row.modelData.default !== null
                    ? "Empty means " + row.modelData.default + ", " + row.modelData.defaultSource + "."
                    : "Empty means Ollama's setting for your GPU."
                QQC2.ToolTip.visible: hovered && text === ""
                inputMethodHints: Qt.ImhFormattedNumbersOnly
                placeholderText: row.modelData.default !== null ? "Default: " + row.modelData.default : "Default"
                Component.onCompleted: text = page.show(row.value)
                onTextEdited: page.setParam(row.modelData.name, text.trim() === "" ? null : text.trim())
                Connections {
                    target: page
                    function onEditsChanged() {
                        // Follow outside changes (reset, the planner), not our own typing.
                        if (!field.activeFocus) field.text = page.show(row.value)
                    }
                }
            }
            QQC2.ToolButton {
                visible: row.value !== null
                icon.name: "edit-undo"
                text: "Use default"
                display: QQC2.AbstractButton.IconOnly
                QQC2.ToolTip.text: text
                QQC2.ToolTip.visible: hovered
                onClicked: { page.setParam(row.modelData.name, null); field.text = "" }
            }
        }

        // Stop sequences: the whole list is saved as shown.
        ColumnLayout {
            visible: row.modelData.kind === "texts"
            Layout.fillWidth: true

            Repeater {
                model: row.modelData.kind === "texts" ? (row.value ?? []) : []
                RowLayout {
                    required property int index
                    required property string modelData
                    QQC2.TextField {
                        Layout.maximumWidth: Kirigami.Units.gridUnit * 12
                        font.family: "monospace"
                        text: modelData
                        onTextEdited: {
                            const list = (row.value ?? []).slice()
                            list[index] = text
                            page.setParam(row.modelData.name, list)
                        }
                    }
                    QQC2.ToolButton {
                        icon.name: "list-remove"
                        text: "Remove"
                        display: QQC2.AbstractButton.IconOnly
                        onClicked: {
                            const list = (row.value ?? []).slice()
                            list.splice(index, 1)
                            page.setParam(row.modelData.name, list.length ? list : null)
                        }
                    }
                }
            }
            QQC2.Label {
                visible: row.modelData.kind === "texts" && (row.value ?? []).length === 0
                opacity: 0.7
                text: "None set; Ollama adds the end-of-turn marker for some models itself."
            }
            QQC2.Button {
                text: "Add stop sequence"
                icon.name: "list-add"
                onClicked: page.setParam(row.modelData.name, (row.value ?? []).concat([""]))
            }
        }

        QQC2.Label {
            visible: row.error !== ""
            color: Kirigami.Theme.negativeTextColor
            text: row.error
        }
        QQC2.Label {
            Layout.fillWidth: true
            Layout.maximumWidth: Kirigami.Units.gridUnit * 30
            wrapMode: Text.Wrap
            opacity: 0.7
            font: Kirigami.Theme.smallFont
            text: row.modelData.help + (row.modelData.default !== null
                ? " Empty means " + row.modelData.default + ", " + row.modelData.defaultSource + "." : "")
        }
        // What changing the context costs, and why it grows slowly for
        // some models.
        Hint {
            visible: row.isContext && page.planned && text !== ""
            emphasis: true
            text: {
                if (!row.isContext || !page.planned) return ""
                const r = page.plan
                const parts = []
                const now = r.kvCache + r.recurrentState
                if (r.hints.doubled !== null)
                    parts.push("Doubling to " + page.tokens(r.context * 2) + " adds " + page.gib(r.hints.doubled - now) + ".")
                if (r.hints.halved !== null)
                    parts.push("Halving saves " + page.gib(now - r.hints.halved) + ".")
                if (r.layers.sliding > 0)
                    parts.push(r.layers.sliding + " of this model's layers only remember the last " + page.tokens(r.layers.window) + " tokens, so its cache grows slowly.")
                if (r.layers.recurrent > 0)
                    parts.push(r.layers.recurrent + " of its layers keep a fixed-size state instead of a cache, which does not grow with context.")
                return parts.join(" ")
            }
        }
    }

    component Hint: QQC2.Label {
        property bool emphasis: false
        Layout.fillWidth: true
        Layout.maximumWidth: Kirigami.Units.gridUnit * 30
        wrapMode: Text.Wrap
        opacity: emphasis ? 1 : 0.7
        font: emphasis ? Kirigami.Theme.defaultFont : Kirigami.Theme.smallFont
    }
}
