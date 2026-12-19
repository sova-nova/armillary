# Armillary: project context

An open-source desktop tool for running local LLMs through Ollama on Fedora Linux (KDE Plasma). It is meant to make importing, tuning and chatting with local models easier, and later to serve as the front end for the owner's own agent harness. The project is called **Armillary** (repo `sova-nova/armillary`, command `armillary`, app ID `io.github.sova_nova.Armillary`). An armillary sphere is a medieval instrument made of rings that models the heavens; the app is a frame that holds and measures your local models. The local checkout folder is still named `local-dashchat` on purpose, because Claude's memory for this project is keyed to that path.

## Why this exists

The owner wants a nicer front end for local models than `ollama run` in a terminal, and found that importing GGUF files from Hugging Face into Ollama produces confusing failures. Existing chat clients (Open WebUI, LibreChat, AnythingLLM, Jan, Page Assist, and native ones like KAIChat, ChatQT, Alpaca) cover generic chat well. None of them help with the problems below, so the project should focus on those instead of being another generic chat client.

## Problems hit while setting up (the features should prevent these)

1. **Didn't know what to download from a Hugging Face repo.** A single `.gguf` is usually enough; cloning pulls every quant. Exceptions: vision models need a separate `mmproj` file, and split models (`-00001-of-0000N.gguf`) come as several files. Older Ollama versions needed them merged with `llama-gguf-split --merge` first; current Ollama imports all shards directly as long as they keep their original file names (`import` does this).
2. **Didn't know a Modelfile was needed.** Ollama can't use a bare `.gguf`. You write a Modelfile (`FROM ./file.gguf`), then run `ollama create <name> -f Modelfile`. The name is any local label; Ollama does not check that it matches the model.
3. **Opaque 500 error.** `ollama run gemma4` returned only `500 Internal Server Error: unable to load model: <blob path>`. The real cause was only visible in the server log (`OLLAMA_DEBUG=1 ollama serve`): `unknown model architecture: 'gemma4'`. Ollama 0.12.10 didn't support the architecture; updating Ollama fixed it. The GGUF itself was valid (Gemma4 coding merge, 12B, Q4_K_M, 6.86 GiB).
4. **Reinstalling silently changed which server answered.** The installer re-enabled the systemd service, which uses a different model store, so `ollama run gemma4` started "pulling manifest" (downloading the official library model) instead of using the imported one. Fix: disable the service and go back to the manual `ollama serve`.
5. **Context and VRAM trade-offs were unclear.** Bigger `num_ctx` grows the KV cache and can spill layers onto the CPU (visible in `ollama ps`). `OLLAMA_FLASH_ATTENTION=1` with `OLLAMA_KV_CACHE_TYPE=q8_0` shrinks the cache.
6. **Model sizing.** MoE models like Qwen4-35B-A3B are ~36 GB at Q4_K_M despite "3B active", so they don't fit in 12 GB without expert offload. 12B-class models at Q4 (e.g. Gemma 4 12B) fit comfortably.

## Planned features

Build in this order. Each stage should be useful on its own.

1. **GGUF import helper.** Done: CLI `inspect`, `doctor`, `import`, `search` and `download`, and the GUI Import page with two tabs: a local file (review, then import with progress and cancel) and Hugging Face (search, choose a quant, review it from its remote header, resumable verified download, then the file review).
   - Read GGUF metadata: architecture, parameter size, quant/file type, trained context length, whether a chat template is embedded.
   - Detect split files and multimodal models that need an `mmproj` file.
   - Check the installed Ollama version, and warn when the architecture may be unsupported (point the user to update instead of a bare 500).
   - Generate the Modelfile, suggest a sensible name (model + size + quant), and run `ollama create`.
   - Check which Ollama server is answering and where its model store is, to catch the systemd vs. manual-server mix-up.
2. **Resource and tuning dashboard.** Done in the GUI: Overview, Models (installed models grouped by shared weights, delete; CLI `models` and `rm`), Tune (with the memory estimate) and Server pages.
   - Show loaded models and the CPU/GPU split (`ollama ps` / API).
   - Estimate KV cache memory for a given `num_ctx` from model metadata, against available VRAM.
   - Edit Modelfile parameters visually (`num_ctx`, sampling, `num_gpu`, stop tokens, system prompt) and recreate the model.
   - Surface server env settings (flash attention, KV cache type, keep-alive).
3. **Chat and harness front end.** In progress: streaming chat with Unload, saved or in-memory chats, a context meter whose popover sets a per-chat context, and agent chats (`crates/core/src/agent/`): a Tools switch gives the model one workspace folder (jail in `workspace.rs`), five tools (list, read, search; write and edit with a diff and approval), and the `Agent` seam shaped after ACP that the GUI drives; `LocalAgent` is the built-in loop over `/api/chat`. Tool chats are saved as format version 2 and send `truncate: false` and `shift: false`.
   - A pleasant chat view over Ollama's HTTP API (`/api/chat`, streaming).
   - Later: the UI for the owner's own agent loop, showing tool calls, approval prompts, and a context-usage meter.
4. **Fedora packaging** (later): RPM spec or COPR repo, and possibly a Flatpak.

Finding and downloading GGUFs from Hugging Face is done (`crates/core/src/huggingface/`: public repos only, no login yet). Agent chats with file tools are done; shell commands, MCP and an external ACP agent are later slices, each to be designed with the owner first.

## Tech direction

- **Language: Rust** (decided). Cargo workspace: `crates/core` (`armillary-core`, all logic, no GUI dependency), `crates/cli` (`armillary-cli`, builds the `armillary` binary), and `crates/gui` (`armillary-gui`). Toolchain via rustup; run `cargo fmt`, `cargo clippy --all-targets` and `cargo test` before committing, and rebuild `target/release` after changes the owner will test.
- **License: Apache-2.0** (decided). Chosen for its patent grant and permissive terms; `license = "Apache-2.0"` in Cargo.toml, full text in `LICENSE`.
- **GUI: cxx-qt + QML + Kirigami** (decided, ADR 0004), dynamically linked against the system Qt. Needs the `lld` linker. The app may start/stop only Ollama servers it launched itself (ADR 0005); it starts `ollama serve` as the leader of a new process group and signals only that group. Its server settings are saved in `$XDG_CONFIG_HOME/armillary/server.toml` (`crates/core/src/server/`, `toml` crate). Importing runs through `import::plan` (changes nothing) then `import::execute`, which can be cancelled by dropping it until `Event::Creating`. Chat lives in `crates/core/src/chat/`: conversations go through the `ConversationStore` seam (JSON files in `$XDG_DATA_HOME/armillary/conversations`, owner-only permissions, format `version` 1) so SQLite can replace it later; chat preferences are in `chat.toml`. All paths come from `crates/core/src/paths.rs`.
- Talk to Ollama only through its HTTP API so the backend can be swapped later (Ollama also has an OpenAI-compatible endpoint at `/v1`).
- GGUF metadata is read directly from the file header (`crates/core/src/gguf.rs`); no need to load the model. Treat GGUF files as untrusted input: never allocate from a count or length the file claims without a limit.

## Working notes for Claude

- Verify Ollama API details and version-specific behavior against current docs before relying on them; Ollama changes quickly.
- Prefer small, reviewable steps and explain trade-offs.
- Never assume Ollama runs as a systemd service on this machine.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for sova-nova/armillary, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root, created lazily. See `docs/agents/domain.md`.
