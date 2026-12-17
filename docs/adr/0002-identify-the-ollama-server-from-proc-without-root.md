# Identify the Ollama server from /proc, without root

Ollama's HTTP API reports the server version and its models, but not which process is answering, which user runs it, or where its model store is. That gap caused a real failure: a reinstall re-enabled the systemd service, which uses a different model store, and `ollama run` silently downloaded a library model instead of using the imported one. `doctor` therefore identifies the server from the local system: it finds the listening socket in `/proc/net/tcp`, matches it to a process, reads that process's environment, and queries `ollama.service` through `systemctl`.

The tool never runs as root and never uses sudo. Linux only shows a process's environment and open files to the user who owns it. When permissions hide something, the tool reports what it inferred and labels it as inferred (for example "the server belongs to user `ollama`, so it is the systemd service") instead of asking for elevated rights.

## Considered options

- **Parsing `ss` and `ps` output:** the output format varies between versions and locales.
- **D-Bus via zbus:** a cleaner interface to systemd, but a large dependency for three questions. `systemctl` output for `is-enabled`, `is-active` and `show -p` is stable and designed to be read by scripts.

## Consequences

- This check works only on Linux. Other platforms get the API checks only.
- `doctor` only reports problems and suggests fixes. It never starts, stops or reconfigures services itself.
