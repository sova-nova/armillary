#pragma once

#include <cstdint>
#include <memory>

#include <QtWidgets/QApplication>

// cxx-qt-lib only wraps QGuiApplication, but KDE's desktop style
// (org.kde.desktop) needs a QApplication. These two functions are the
// whole C++ side of the app.
std::unique_ptr<QApplication> armillary_new_application();
std::int32_t armillary_exec(QApplication& app);
