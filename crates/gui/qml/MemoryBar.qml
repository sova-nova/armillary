import QtQuick
import org.kde.kirigami as Kirigami

// Memory used by models, by everything else, and free.
SegmentBar {
    id: memory

    property real models
    property real other
    property string modelsLabel
    property string otherLabel

    segments: [
        { label: modelsLabel, bytes: models, color: Kirigami.Theme.highlightColor },
        { label: otherLabel, bytes: other, color: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.35) },
    ]
}
