# The app controls only Ollama servers it started itself

Server settings such as flash attention and KV cache type only take effect when `ollama serve` starts. So the desktop app can start a server itself, with the settings the user picks, show that server's log in a panel, and stop or restart it. It never stops, restarts or reconfigures a server it did not start: not one launched in a terminal, and not the systemd service. When the app quits it stops the server it started, asking first if a model is loaded.

This is a deliberate exception to `doctor`'s rule of reporting without acting (ADR 0002). The exception is limited to processes the app owns, which it can identify for certain because it holds their handle, so it can never surprise someone who manages Ollama their own way.

## Considered options

- **Read-only, like `doctor`:** the app would print the command to restart with. It is safe, but it leaves the most common tuning step to a terminal.
- **Control any server:** managing a terminal server or the systemd service would mean killing processes and running sudo on the user's behalf. Rejected.

## Consequences

- The log panel turns load failures such as "unknown model architecture" into something visible, without restarting Ollama with `OLLAMA_DEBUG=1` in another terminal.
- A server started by the app stops when the app quits. People who want a server that outlives the app keep starting it in a terminal.
