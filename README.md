# Armillary

**Import GGUF models into Ollama without the guesswork, and find out why they fail to load.**

`ollama run` gave me a bare `500 Internal Server Error: unable to load model`. The real cause was hidden in the server log: my Ollama was too old to know the model's architecture. Armillary checks for that before you import, and tells you in plain words: *your Ollama is too old for this model, update it*.

> **Status: early.** The command-line import helper works, and so does a KDE desktop app for finding, importing and managing models, tuning, running the server and chatting, including chats where a model can work in a folder you choose, with your approval for every change. Linux only for now; developed on Fedora KDE Plasma with Ollama 0.40.

*An armillary sphere is a medieval instrument of nested rings that models the heavens. Armillary is a frame around your local models: it shows what they are, measures what they need, and keeps them in order.*

## What it does

- **`search`** and **`download`** find GGUF models on Hugging Face and show only the files you need: one entry per quant (split files grouped), the matching image input file, and a rough "fits on your GPU" badge. Before downloading, it reads the model's header straight from Hugging Face to check your Ollama supports it and that it fits; downloads resume after an interruption and are verified against Hugging Face's checksums.
- **`inspect`** reads a GGUF file's header and shows what's inside (architecture, real parameter count, quantization, context length, chat template, split parts, vision projector) in milliseconds, without loading the model.
- **`doctor`** tells you which Ollama server is answering, who runs it (your own `ollama serve`, the systemd service or another user), where its models are stored, and points out mix-ups, such as models sitting in a store the running server can't see.
- **`estimate`** works out how much memory an installed model needs at a given context length and KV cache type, layer by layer as llama.cpp allocates it, and tells you whether it fits on your GPU or will spill onto the CPU.
- **`models`** and **`rm`** list what's installed, with tuned variants under the model whose weights they share, and delete a model after saying how much space that actually frees.
- **`import`** turns a GGUF into an Ollama model in one step: it suggests a name, checks that your Ollama supports the architecture, imports every shard of a split model, avoids duplicating multi-GB files when it can, and loads the model once to prove it runs.

## Why this exists

Generic chat front ends for Ollama are plentiful. Getting a model *into* Ollama is where the time goes:

- **Which file do I download?** A Hugging Face repo lists a dozen quantizations, split shards and a mysterious `mmproj` file.
- **A Modelfile is needed**, which nothing tells you until `ollama create` complains.
- **Errors are opaque.** An unsupported architecture surfaces as a bare HTTP 500; the real reason is only in the server log.
- **The wrong server can answer.** Reinstalling Ollama re-enabled its systemd service, which uses a different model store, so `ollama run` started downloading a library model instead of using the one just imported.
- **File names lie.** A file named "35B" can hold 56 billion parameters; the tensor shapes tell the truth.

Armillary handles each of these explicitly.

## Install

You need a Rust toolchain ([rustup](https://rustup.rs), or `sudo dnf install rustup && rustup-init` on Fedora) and Ollama.

```sh
cargo install --git https://github.com/sova-nova/armillary armillary-cli
```

Or build from a clone and run it in place:

```sh
git clone https://github.com/sova-nova/armillary
cd armillary
cargo build --release
./target/release/armillary --help
```

## Usage

### Find a model on Hugging Face

Search GGUF repos, most downloaded first:

```console
$ armillary search gemma --limit 3
unsloth/gemma-4-26B-A4B-it-GGUF           6.2M downloads    1.4k likes  updated 2026-07-17
turintech/gemma-4-E2B-it-Artemis-GGUF     2.8M downloads      24 likes  updated 2026-11-16
unsloth/gemma-4-12b-it-GGUF               2.3M downloads    1.0k likes  updated 2026-07-17
```

Give it a repo (`user/repo`, `hf.co/user/repo` or a link) to see which files you actually need. Each quant is one entry, even when it is split into several files, and files Ollama doesn't use (MTP draft heads, importance matrices) are left out. A rough badge says where each quant would run on your hardware:

```console
$ armillary search unsloth/gemma-4-26B-A4B-it-GGUF
unsloth/gemma-4-26B-A4B-it-GGUF  (https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF)
commit c099eb48e663

Quants (rough fit at a small context; GPU memory free now: 10.9 GiB):
  UD-IQ2_XXS     9.2 GiB  partly on CPU
  ...
  UD-Q4_K_M     15.8 GiB  partly on CPU           <- recommended
  ...
  BF16          47.0 GiB  too big, 2 files

Image input (mmproj):
  F16            1.1 GiB  (default)
  BF16           1.1 GiB
  F32            2.1 GiB

Download with: armillary download unsloth/gemma-4-26B-A4B-it-GGUF --quant UD-Q4_K_M
```

Only public repos for now; a gated repo (one that needs a login and an accepted license) is pointed out.

### Download a model

`download` reads the chosen quant's header straight from Hugging Face (a few MiB, not the whole file), so you learn whether your Ollama knows the architecture and whether it fits before fetching gigabytes:

```console
$ armillary download unsloth/gemma-3-270m-it-GGUF --quant Q8_0 --no-mmproj
...
Checking Q8_0 before downloading...
  Model:   gemma3, 268M parameters, Q8_0, trained context 32768
  Ollama:  0.40.22, which mentions `gemma3`
  Memory:  0.5 GiB at Ollama's default context (4,096 tokens): fits on the GPU

  Files:   Q8_0
  To:      ~/Models/unsloth/gemma-3-270m-it-GGUF
  Disk:    0.3 GiB to download, 208.2 GiB free

  gemma-3-270m-it-Q8_0.gguf: verified

  OK   Downloaded and verified against Hugging Face's checksums.
Import it with:
  armillary import ~/Models/unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q8_0.gguf
```

Without `--quant` it picks the largest quant that fits your GPU, up to Q8_0, and asks first. Files go to `~/Models/<user>/<repo>/` (change it with `--dir`), and a vision model's image input file (`mmproj`, F16 by default) comes along unless you pass `--no-mmproj`. An interrupted download resumes where it stopped, and each file is checked against the SHA-256 Hugging Face publishes. The verified checksum is remembered on the file, so `import` doesn't hash it a second time.

### Look inside a model file

```console
$ armillary inspect gemma4-coding-Q4_K_M.gguf
File:            gemma4-coding-Q4_K_M.gguf
File size:       6.87 GiB
GGUF version:    3
Name:            Gemma4 Coding Merged Fp16
Architecture:    gemma4
Parameters:      11.9B (labelled 12B)
Quantization:    Q4_K_M
Context length:  262144
Chat template:   embedded
Tensors:         667
```

### Check your Ollama setup

```console
$ armillary doctor
  OK   Ollama 0.40.22 is answering at http://127.0.0.1:11434
 INFO  Server: your own `ollama serve` (pid 45476)
 INFO  Model store: /home/you/.ollama/models (4 models)
 INFO  `ollama` command: /usr/local/bin/ollama (0.40.22)
 INFO  ollama.service is disabled and inactive
```

Problems come with the command that fixes them, for example when the systemd service answers instead of your own server:

```
 WARN  3 model(s) in your store /home/you/.ollama/models are not visible to the answering server
       -> The systemd service is answering instead of your own server. Stop it with
          `sudo systemctl disable --now ollama`, then start `ollama serve`
```

`doctor` only reports. It never starts, stops or changes anything, and it never needs root.

### Estimate memory before loading

```console
$ armillary estimate gemma4 --ctx 131072
gemma4:latest (gemma4; layers: 8 full attention, 40 sliding window (1024 tokens))
Context 131,072 tokens (trained up to 262,144), f16 cache, 1 parallel

  Weights                6.87 GiB
  KV cache               2.94 GiB
  Compute (allowance)    1.25 GiB
  Total                 11.06 GiB

Navi 32 [Radeon RX 7700 XT / 7800 XT]: 12.0 GiB, of which 10.5 GiB is free for models (1.0 GiB kept free as headroom)
 WARN 1.6 GiB would run on the CPU, which is much slower. Try a smaller context or --cache q8_0.
```

`--cache q8_0` or `q4_0` shows a quantized KV cache (`OLLAMA_KV_CACHE_TYPE`), and `--parallel N` one cache per parallel request (`OLLAMA_NUM_PARALLEL`). Without `--ctx` it uses the context Ollama would pick: the model's own `num_ctx`, or Ollama's default for your amount of VRAM.

### Import a model

Preview first: `--dry-run` shows the plan and the Modelfile you would otherwise write by hand, and changes nothing.

```console
$ armillary import gemma4-coding-Q4_K_M.gguf --dry-run
Import plan
  Name:          gemma4-coding-12b:q4_k_m
  Model:         gemma4, 11.9B parameters, Q4_K_M, trained context 262144
  Server:        Ollama 0.40.22
  Architecture:  `gemma4` appears in the Ollama install
  Files:
    gemma4-coding-Q4_K_M.gguf  6.87 GiB
      -> reflink into your store, or reuse it if already there (no extra space)
  Disk:          up to 0.0 GiB copied, 207.7 GiB free

Equivalent Modelfile:
    # Create with: ollama create gemma4-coding-12b:q4_k_m -f Modelfile
    FROM /home/you/models/gemma4-coding-Q4_K_M.gguf

Dry run: nothing was changed.
```

Drop `--dry-run` to import. The model is created and then loaded once to check that it really runs. If your Ollama doesn't know the architecture, you hear about it before anything is uploaded:

```
 WARN  Ollama 0.12.10 does not mention the `gemma4` architecture anywhere, so it most likely cannot
       run this model yet. Update Ollama first (re-run the install script, then restart `ollama serve`)
```

Useful options:

| Option | What it does |
|---|---|
| `--name NAME` | Use your own name instead of the suggested `<model>-<size>:<quant>` |
| `--mmproj FILE` | Import a vision projector with the model |
| `--modelfile PATH` | Save the equivalent Modelfile |
| `--force` | Replace a model with the same name |
| `--yes` | Continue past warnings without asking |
| `--link` | Allow hardlinks when the filesystem can't do reflinks |
| `--no-verify` | Skip the test load |
| `--host URL` | Talk to another server (otherwise `OLLAMA_HOST`, then `127.0.0.1:11434`) |

For a split model (`-00001-of-00003.gguf`), pass any shard; all of them are imported.

### List and delete models

```console
$ armillary models
Models of your own ollama serve, in ~/.ollama/models:

  gemma-3-270m-it:q8_0         268.10M · Q8_0      0.27 GiB  2026-12-18
    gemma-3-270m-it:long-ctx   268.10M · Q8_0  same weights  2026-12-18  loaded

Indented models are tuned variants: they use the weights of the model above them and take no extra space.

$ armillary rm gemma-3-270m-it:long-ctx
  Frees almost nothing: its weights are also used by gemma-3-270m-it:q8_0, which keeps working.
  It is loaded in memory; it is unloaded first.
  This can't be undone. To get it back, import ~/Models/unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q8_0.gguf again.
Delete gemma-3-270m-it:long-ctx? [y/N]
```

`rm` says how much space a delete really gives back: Ollama only removes weight files no other model uses, so deleting a tuned variant, or a model that still has variants, frees almost nothing. Ollama also leaves a deleted model in memory if it is loaded, so `rm` unloads it first. Saved chats that used the model are kept.

## How it works

- **Header-only GGUF parsing.** Metadata and tensor shapes sit at the start of the file, so a 30 GB model is inspected without reading its weights. Files are treated as untrusted input: no allocation is sized from a length the file claims.
- **Server identification without root.** The Ollama API can't say who is serving or where the models live. `doctor` reads `/proc` (the owner of the listening socket is visible to every user) and asks `systemctl` about `ollama.service`.
- **No duplicate model files.** Ollama normally stores its own copy of every imported file. When your own server uses a store on the same filesystem, `import` places the file there as a reflink (btrfs, XFS), which shares the disk blocks and takes no extra space, then confirms the server sees it before creating the model. Otherwise it uploads through the API as usual.
- **Layer-by-layer memory estimates.** Modern models don't keep a full cache in every layer. Gemma's sliding-window layers remember only the last 1,024 tokens, and hybrid models such as Qwen3.5 replace most attention layers with a small fixed-size recurrent state. `estimate` follows llama.cpp's allocation rules for each layer, which Ollama uses to run GGUF models, and its numbers match llama.cpp's own buffer sizes exactly. The one part llama.cpp only measures at load time, the compute buffer, is shown as a labelled allowance.
- **It only manages its own server.** Server settings such as the KV cache type only apply when `ollama serve` starts, so the desktop app can run one for you, with settings saved in `~/.config/armillary/server.toml`. It starts the server in its own process group and stops only that group, so the model runners stop with it and a server you started in a terminal, or the systemd service, is never touched.
- **Agent chats you stay in charge of.** With Tools on, a model can list, read and search one folder you choose, and propose changes, which you see as a diff and allow or decline (with a reason the model is told). Every path is resolved and checked to stay inside that folder, symlinks included; files that look like they hold secrets are asked about before reading; and a change is written only if the file is still exactly what the diff was made from, through a temporary file and a rename, so it never lands half-written. These chats ask Ollama not to drop or shift old messages, so a full context stops with a plain message instead of the model quietly losing the start of its task. The app drives the agent through a small interface shaped after the [Agent Client Protocol](https://agentclientprotocol.com), so another agent can later take the built-in one's place.
- **Architecture check.** Ollama doesn't publish which architectures it supports, but the names are compiled into its binary and libraries. A missing name is a strong hint that the version is too old.

The reasoning behind these choices is recorded in [`docs/adr/`](docs/adr).

## Roadmap

1. **Import helper**: done, on the command line and in the desktop app, which reviews a GGUF file (what it is, whether your Ollama knows it, whether it fits on your GPU) before importing it with progress you can cancel. Models can be found and downloaded from Hugging Face in the app too, checked before the download and verified after it. A Models page lists what is installed, with tuned variants under the model they share weights with, and deletes a model after saying how much space that really frees.
2. **Resource and tuning dashboard** (done, as a KDE desktop app): loaded models with their GPU/CPU split and memory gauges, a tuning page that shows the estimated memory as you change the context length and saves tuned variants of a model, and a server page that starts `ollama serve` with the settings you pick (flash attention, KV cache type, keep-alive and more) and shows its log.
3. **Chat and agent front end** (in progress): streaming chat with a stop button, the model's thinking, a context meter that shows when Ollama starts dropping old messages, speed figures, and conversations saved locally (or kept in memory only, per chat). Agent chats: a model can read, search and, with your approval, change files in one folder, with each tool call shown as it happens. Next: running commands, MCP tools, and plugging in an external agent over ACP.
4. **Fedora packaging**: COPR and possibly Flatpak.

## Contributing

This is an early project and contributions are welcome. Issues are the best place to start: bug reports with the output of `armillary doctor`, GGUF files that confuse it, or setups it doesn't handle. Before sending a pull request, please run:

```sh
cargo fmt && cargo clippy --all-targets && cargo test
```

## License

[Apache-2.0](LICENSE)
