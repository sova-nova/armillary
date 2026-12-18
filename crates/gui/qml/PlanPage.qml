import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import io.github.sova_nova.armillary

// "Will this model fit?" Estimates memory for an installed model at the
// context, cache type and parallel count chosen here (read-only: nothing
// is changed on the server).
Kirigami.ScrollablePage {
    id: page

    required property Planner planner
    readonly property var r: JSON.parse(planner.result)
    readonly property var models: JSON.parse(planner.models)
    readonly property bool ready: r.total !== undefined
    // Slider positions are powers of two from 2K to the trained context.
    readonly property int minExp: 11
    readonly property int maxExp: ready ? Math.max(minExp, Math.ceil(Math.log2(r.trainedContext))) : 17

    function gib(bytes) {
        return (bytes / 1073741824).toFixed(bytes < 1073741824 ? 2 : 1) + " GiB"
    }
    function tokens(n) {
        return Number(n).toLocaleString(Qt.locale(), "f", 0)
    }
    function setContext(n) {
        planner.context = Math.max(256, Math.min(n, ready ? r.trainedContext : n))
    }

    title: "Plan a model"
    actions: [
        Kirigami.Action {
            text: "Use this context"
            icon.name: "configure"
            tooltip: "Open the parameter editor with this context length filled in"
            enabled: page.ready
            onTriggered: applicationWindow().showTuner(page.r.model, page.r.context)
        },
        Kirigami.Action {
            text: "Reload"
            icon.name: "view-refresh"
            onTriggered: page.planner.reload()
        }
    ]

    readonly property color weightsColor: Kirigami.Theme.highlightColor
    readonly property color kvColor: Kirigami.Theme.positiveTextColor
    readonly property color stateColor: Kirigami.Theme.linkColor
    readonly property color computeColor: Kirigami.Theme.neutralTextColor
    readonly property color otherColor: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.35)

    ColumnLayout {
        spacing: Kirigami.Units.largeSpacing

        Kirigami.FormLayout {
            Layout.fillWidth: true

            QQC2.ComboBox {
                id: modelBox
                Kirigami.FormData.label: "Model:"
                Layout.fillWidth: true
                model: page.models
                currentIndex: page.models.indexOf(page.planner.model)
                displayText: currentIndex < 0 ? "Choose an installed model" : currentText
                onActivated: index => {
                    page.planner.context = 0   // start from the model's own default
                    page.planner.model = page.models[index]
                }
            }

            // ── Context ──
            RowLayout {
                Kirigami.FormData.label: "Context:"
                Layout.fillWidth: true
                enabled: page.ready

                QQC2.Slider {
                    id: slider
                    Layout.fillWidth: true
                    from: page.minExp
                    to: page.maxExp
                    stepSize: 1
                    snapMode: QQC2.Slider.SnapAlways
                    value: page.ready ? Math.log2(Math.max(2048, page.r.context)) : page.minExp
                    onMoved: page.setContext(Math.pow(2, value))
                }
                QQC2.SpinBox {
                    from: 256
                    to: page.ready ? page.r.trainedContext : 1048576
                    stepSize: 1024
                    editable: true
                    value: page.ready ? page.r.context : 4096
                    onValueModified: page.setContext(value)
                }
                QQC2.Label {
                    text: "tokens"
                }
            }
            Hint {
                text: "How much text the model can see at once: your messages, its replies and any pasted documents. A token is about ¾ of a word. Each token of context needs room in the KV cache."
            }
            Hint {
                visible: page.ready
                emphasis: true
                text: {
                    if (!page.ready) return ""
                    const parts = []
                    const now = page.r.kvCache + page.r.recurrentState
                    if (page.r.hints.doubled !== null)
                        parts.push("Doubling to " + page.tokens(page.r.context * 2) + " adds " + page.gib(page.r.hints.doubled - now) + ".")
                    if (page.r.hints.halved !== null)
                        parts.push("Halving saves " + page.gib(now - page.r.hints.halved) + ".")
                    if (page.r.layers.sliding > 0)
                        parts.push(page.r.layers.sliding + " of this model's layers only remember the last " + page.tokens(page.r.layers.window) + " tokens, so its cache grows slowly.")
                    if (page.r.layers.recurrent > 0)
                        parts.push(page.r.layers.recurrent + " of its layers keep a fixed-size state instead of a cache, which does not grow with context.")
                    return parts.join(" ")
                }
            }
            QQC2.Label {
                visible: page.ready
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                opacity: 0.7
                text: !page.ready ? "" : page.r.requestedContext === null
                    ? (page.r.modelfileContext !== null
                        ? "Using the model's own num_ctx from its Modelfile."
                        : "Using Ollama's default for your GPU (" + page.tokens(page.r.serverDefaultContext) + "), since the model sets none.")
                    : "The model was trained for up to " + page.tokens(page.r.trainedContext) + " tokens."
            }

            // ── Cache type ──
            QQC2.ComboBox {
                id: cacheBox
                Kirigami.FormData.label: "KV cache type:"
                Kirigami.FormData.isSection: false
                model: ["f16", "q8_0", "q4_0"]
                currentIndex: Math.max(0, model.indexOf(page.planner.cache))
                onActivated: index => page.planner.cache = model[index]
            }
            Hint {
                text: "How precisely the cache stores each value. q8_0 halves the cache with almost no quality loss; q4_0 quarters it but can blur details in long conversations. It is a server setting (OLLAMA_KV_CACHE_TYPE), so it applies to every model; change it on the Server page."
            }
            Hint {
                visible: page.ready && page.planner.cache !== "q8_0" && page.r.hints.byCache.q8_0 !== null
                emphasis: true
                text: !page.ready ? "" : page.planner.cache === "f16"
                    ? "q8_0 would save " + page.gib(page.r.kvCache - page.r.hints.byCache.q8_0 + page.r.recurrentState) + " here."
                    : "q8_0 would use " + page.gib(page.r.hints.byCache.q8_0 - page.r.kvCache - page.r.recurrentState) + " more, for better accuracy."
            }
        }

        Kirigami.Separator {
            Layout.fillWidth: true
        }

        // ── Advanced ──
        QQC2.CheckBox {
            id: advanced
            text: "Advanced"
        }
        Kirigami.FormLayout {
            Layout.fillWidth: true
            visible: advanced.checked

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

        // ── Result ──
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: !!page.r.error
            type: Kirigami.MessageType.Error
            text: page.r.error ?? ""
        }

        Kirigami.PlaceholderMessage {
            Layout.fillWidth: true
            visible: !page.ready && !page.r.error
            icon.name: "view-statistics"
            text: page.models.length === 0 ? "No installed models found" : "Choose a model"
            explanation: "Armillary estimates the memory a model needs from its metadata, before you load it."
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: page.ready
            type: !page.ready ? Kirigami.MessageType.Information
                : page.r.fit === "gpu" ? Kirigami.MessageType.Positive
                : page.r.fit === "spills" ? Kirigami.MessageType.Warning
                : Kirigami.MessageType.Error
            text: !page.ready ? ""
                : page.r.fit === "gpu" ? "Fits on the GPU, with " + page.gib(page.r.headroom) + " kept free."
                : page.r.fit === "spills" ? page.gib(page.r.spill) + " would run on the CPU, which is much slower. A smaller context or a smaller cache type would keep it all on the GPU."
                : "Too big for GPU memory and RAM together."
        }

        SegmentBar {
            Layout.fillWidth: true
            visible: page.ready
            title: page.ready && page.r.gpu ? page.r.gpu.name : "Estimated memory"
            total: page.ready && page.r.gpu ? page.r.gpu.total : (page.ready ? page.r.total : 0)
            segments: !page.ready ? [] : [
                { label: "Desktop and other apps", bytes: page.r.gpu ? page.r.gpu.total - page.r.gpuForModels : 0, color: page.otherColor },
                { label: "Weights", bytes: page.r.weights, color: page.weightsColor },
                { label: "KV cache", bytes: page.r.kvCache, color: page.kvColor },
                { label: "Recurrent state", bytes: page.r.recurrentState, color: page.stateColor },
                { label: "Compute (allowance)", bytes: page.r.compute, color: page.computeColor },
            ]
        }

        Kirigami.FormLayout {
            Layout.fillWidth: true
            visible: page.ready

            QQC2.Label {
                Kirigami.FormData.label: "Weights:"
                text: page.ready ? page.gib(page.r.weights) + "  (the model file)" : ""
            }
            QQC2.Label {
                Kirigami.FormData.label: "KV cache:"
                text: !page.ready ? "" : page.gib(page.r.kvCache) + "  ("
                    + [page.r.layers.full > 0 ? page.r.layers.full + " full-attention layers × " + page.tokens(page.r.context) + " tokens" : "",
                       page.r.layers.sliding > 0 ? page.r.layers.sliding + " sliding-window layers × " + page.tokens(page.r.layers.window) + "-token window" : ""]
                        .filter(s => s).join(", ") + ")"
            }
            QQC2.Label {
                Kirigami.FormData.label: "Recurrent state:"
                visible: page.ready && page.r.recurrentState > 0
                text: page.ready ? page.gib(page.r.recurrentState) + "  (" + page.r.layers.recurrent + " layers, fixed size)" : ""
            }
            QQC2.Label {
                Kirigami.FormData.label: "Compute:"
                text: page.ready ? page.gib(page.r.compute) + "  (an allowance; llama.cpp sizes this when it loads)" : ""
            }
            QQC2.Label {
                Kirigami.FormData.label: "Total:"
                font.bold: true
                text: page.ready ? page.gib(page.r.total) : ""
            }
        }

        Kirigami.InlineMessage {
            Layout.fillWidth: true
            visible: page.ready && page.r.loaded !== null
            type: Kirigami.MessageType.Information
            text: !page.ready || page.r.loaded === null ? ""
                : "Loaded now at " + page.tokens(page.r.loaded.context) + " tokens. Ollama reports " + page.gib(page.r.loaded.size) + "."
                  + (page.r.ollamaUndercounts ? " Ollama 0.40 leaves the full-attention part of this model's cache out of that figure, so the real use is higher." : "")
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
