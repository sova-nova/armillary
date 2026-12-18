import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// Edit a model's parameters and system prompt, and save the result as a
// variant. The variant is rebuilt from the original's weights with
// exactly what this page shows, so nothing is inherited by surprise.
Kirigami.ScrollablePage {
    id: page

    required property Tuner tuner
    required property Planner planner
    /// A context to fill in once the model has loaded (from the planner).
    property int pendingContext: 0

    readonly property var info: JSON.parse(tuner.info)
    readonly property var status: JSON.parse(tuner.status)
    readonly property bool ready: info.specs !== undefined
    readonly property var models: JSON.parse(planner.models)
    readonly property bool busy: status.state === "saving" || status.state === "verifying" || status.state === "loading"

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

    // The planner answers "does this context fit?" for the num_ctx row.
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
    }
    Component.onCompleted: if (ready) resetEdits()

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        Kirigami.FormLayout {
            Layout.fillWidth: true

            QQC2.ComboBox {
                Kirigami.FormData.label: "Model:"
                Layout.fillWidth: true
                model: page.models
                currentIndex: page.models.indexOf(page.tuner.model)
                displayText: currentIndex < 0 ? (page.tuner.model || "Choose an installed model") : currentText
                onActivated: index => page.tuner.model = page.models[index]
            }
        }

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

        RowLayout {
            visible: row.modelData.kind !== "texts"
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
            QQC2.Button {
                visible: row.modelData.name === "num_ctx"
                text: "Check fit"
                icon.name: "view-statistics"
                QQC2.ToolTip.text: "Open the planner with this context"
                QQC2.ToolTip.visible: hovered
                onClicked: applicationWindow().showPlanner(page.tuner.model, Number(row.value) || 0)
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
        QQC2.Label {
            Layout.fillWidth: true
            Layout.maximumWidth: Kirigami.Units.gridUnit * 30
            wrapMode: Text.Wrap
            visible: row.modelData.name === "num_ctx" && page.planner.model === page.tuner.model && JSON.parse(page.planner.result).fit !== undefined
            text: {
                const r = JSON.parse(page.planner.result)
                if (r.fit === undefined) return ""
                const g = n => (n / 1073741824).toFixed(1) + " GiB"
                const t = Number(r.context).toLocaleString(Qt.locale(), "f", 0)
                return r.fit === "gpu" ? "✓ At " + t + " tokens this fits on your GPU (" + g(r.total) + ")."
                    : r.fit === "spills" ? "⚠ At " + t + " tokens, " + g(r.spill) + " would run on the CPU."
                    : "✗ At " + t + " tokens this doesn't fit in GPU and RAM."
            }
        }
    }
}
