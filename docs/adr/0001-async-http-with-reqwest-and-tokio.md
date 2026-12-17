# Async HTTP with reqwest and tokio

All communication with Ollama goes through one `ollama` client module built on reqwest (rustls, JSON) running on tokio. A blocking client such as ureq would be smaller and enough for the CLI, but the chat view and the GUI will need streaming responses, concurrent requests and a UI that never blocks on the network. Choosing async now means the CLI and the GUI share one client instead of being rewritten later.

## Considered options

- **ureq (blocking):** fewer dependencies and simpler code. It was rejected because streaming chat in a GUI would push us onto threads and callbacks, or force a rewrite.
- **native-tls instead of rustls:** depends on the system OpenSSL, which needs `openssl-devel` at build time and complicates RPM and Flatpak packaging. rustls is pure Rust.

## Consequences

- The CLI runs on tokio's single-threaded runtime (`current_thread`). It makes only a handful of requests, so a thread pool would only slow down startup.
- Code that only reads files, such as the GGUF reader, stays synchronous. Only network I/O is async.
