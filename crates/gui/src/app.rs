//! The application object, created in C++ (see `cpp/app.cpp`).

#[cxx_qt::bridge]
pub mod ffi {
    unsafe extern "C++" {
        include!("armillary-gui/cpp/app.h");

        type QApplication;

        fn armillary_new_application() -> UniquePtr<QApplication>;
        fn armillary_exec(app: Pin<&mut QApplication>) -> i32;
    }
}
