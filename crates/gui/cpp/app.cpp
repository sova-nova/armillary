#include "armillary-gui/cpp/app.h"

#include <QtCore/QtEnvironmentVariables>
#include <QtQuickControls2/QQuickStyle>

std::unique_ptr<QApplication> armillary_new_application()
{
    // Qt keeps references to argc and argv for the application's lifetime.
    static int argc = 1;
    static char name[] = "armillary-gui";
    static char* argv[] = { name, nullptr };

    auto app = std::make_unique<QApplication>(argc, argv);
    QApplication::setApplicationName(QStringLiteral("Armillary"));
    // On Wayland this is the app ID that ties the window to its .desktop file.
    QApplication::setDesktopFileName(QStringLiteral("io.github.sova_nova.Armillary"));

    // Look like the rest of Plasma unless the user picked another style.
    if (qEnvironmentVariableIsEmpty("QT_QUICK_CONTROLS_STYLE")) {
        QQuickStyle::setStyle(QStringLiteral("org.kde.desktop"));
    }
    return app;
}

std::int32_t armillary_exec(QApplication& app)
{
    return app.exec();
}
