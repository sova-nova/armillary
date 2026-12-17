# Place model files directly in your own Ollama store

Importing a GGUF normally uploads it through `POST /api/blobs/<digest>`, and the server writes a full copy into its store. For a multi-GB model that doubles the disk space used. When the answering server is your own `ollama serve`, its store is writable by you, and it is on the same filesystem as the GGUF, `import` instead places the file into the store's `blobs/` directory itself, as a reflink (btrfs, XFS) or, with `--link`, a hardlink. It then confirms the server can see the blob with `HEAD /api/blobs/<digest>` before calling `/api/create`. This deliberately breaks the rule of talking to Ollama only through its HTTP API (ADR 0001). Ollama's own CLI does the same thing when it shares a store with the server.

## Safeguards

- Only your own local store, as identified by `doctor` (ADR 0002). Never the systemd service's store.
- The blob is named `sha256-<hex>` after a hash we compute ourselves. It is written under a temporary name and renamed into place, so a partial file never carries a valid blob name.
- If the server does not see the placed blob, we remove it and upload over HTTP instead. Any other failure also falls back to HTTP.

## Considered options

- **Symlink to the original file:** rejected, because moving or deleting the original would silently break the model.
- **Hardlink by default:** a hardlink is one file with two names, which surprises people who expect a copy. Reflinks behave like independent copies, so they are automatic and hardlinks need `--link`.

## Consequences

- The import depends on Ollama's undocumented store layout (`blobs/sha256-<hex>`). If that layout changes, the `HEAD` check fails and the import falls back to uploading.
- If `/api/create` fails after the blob is placed, the blob stays in the store unused until Ollama prunes unused blobs at its next start.
