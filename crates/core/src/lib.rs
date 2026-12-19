//! Armillary's core: everything the CLI and the desktop app share.
//!
//! No GUI code lives here (ADR 0004), so the command-line tool builds
//! without Qt and the logic can be tested on its own.

pub mod agent;
pub mod arch_support;
pub mod blob;
pub mod chat;
pub mod display;
pub mod doctor;
pub mod estimate;
pub mod gguf;
pub mod hardware;
pub mod huggingface;
pub mod import;
pub mod model_info;
pub mod models;
pub mod ollama;
pub mod paths;
pub mod server;
pub mod system;
pub mod tune;
