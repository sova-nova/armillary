use std::fs::File;
use std::io::{BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use armillary_core::arch_support::ArchSupport;
use armillary_core::display;
use armillary_core::doctor::{self, Level};
use armillary_core::estimate::{self, CacheType, Fit};
use armillary_core::gguf::GgufHeader;
use armillary_core::hardware;
use armillary_core::huggingface::download::{self as hf_download, Download, DownloadError};
use armillary_core::huggingface::remote::HeaderError;
use armillary_core::huggingface::settings::{self as hf_settings, HubSettings};
use armillary_core::huggingface::{self, Catalog, Hub, Query, RepoId};
use armillary_core::import::{self, Done, Event, ImportOptions, ImportPlan, Verification};
use armillary_core::model_info::{ModelInfo, format_parameter_count};
use armillary_core::models::{self, DeletePlan, Installed, Library, PlanError};
use armillary_core::ollama::{self, Client};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what a GGUF file contains, without loading the model
    Inspect {
        /// Path to a .gguf file
        file: PathBuf,
    },
    /// Check which Ollama server is answering, who runs it and where its models are
    Doctor {
        /// Server address; overrides OLLAMA_HOST (default http://127.0.0.1:11434)
        #[arg(long)]
        host: Option<String>,
    },
    /// Estimate the memory an installed model needs at a context size
    Estimate {
        /// Installed model name, e.g. gemma4 or gemma4:12b
        model: String,
        /// Context length in tokens (default: what Ollama would use)
        #[arg(long, value_name = "TOKENS")]
        ctx: Option<u64>,
        /// KV cache type: f16, q8_0 or q4_0 (OLLAMA_KV_CACHE_TYPE)
        #[arg(long, default_value = "f16", value_parser = parse_cache_type)]
        cache: CacheType,
        /// Requests served at once; each gets its own cache (OLLAMA_NUM_PARALLEL)
        #[arg(long, default_value_t = 1)]
        parallel: u64,
        /// Server address; overrides OLLAMA_HOST (default http://127.0.0.1:11434)
        #[arg(long)]
        host: Option<String>,
    },
    /// Find GGUF models on Hugging Face, or list the files of one repo
    Search {
        /// Words to search for, or a repo: user/repo, hf.co/user/repo or a Hugging Face link
        #[arg(required = true)]
        query: Vec<String>,
        /// How many repos to list (most downloaded first)
        #[arg(long, default_value_t = huggingface::SEARCH_PAGE, value_parser = clap::value_parser!(u32).range(1..=300))]
        limit: u32,
    },
    /// Download a model from Hugging Face, checking it first
    Download {
        /// The repo: user/repo, hf.co/user/repo[:QUANT] or a Hugging Face link
        repo: String,
        /// Quant to download, e.g. Q4_K_M (default: the largest that fits your GPU)
        #[arg(long)]
        quant: Option<String>,
        /// Image input file (mmproj) to download with it, e.g. F16 (default: F16 when the repo has one)
        #[arg(long, value_name = "PRECISION", conflicts_with = "no_mmproj")]
        mmproj: Option<String>,
        /// Don't download an image input file
        #[arg(long)]
        no_mmproj: bool,
        /// Download folder (default: ~/Models, or the folder chosen in the app)
        #[arg(long, value_name = "DIR")]
        dir: Option<PathBuf>,
        /// Don't ask before downloading
        #[arg(long)]
        yes: bool,
        /// Ollama server to check the model against; overrides OLLAMA_HOST
        #[arg(long)]
        host: Option<String>,
    },
    /// List the installed models, with tuned variants under the model they share weights with
    Models {
        /// Server address; overrides OLLAMA_HOST (default http://127.0.0.1:11434)
        #[arg(long)]
        host: Option<String>,
    },
    /// Delete an installed model, unloading it first if it is in memory
    Rm {
        /// Installed model name, e.g. gemma4 or gemma4:12b
        model: String,
        /// Don't ask first
        #[arg(long)]
        yes: bool,
        /// Server address; overrides OLLAMA_HOST (default http://127.0.0.1:11434)
        #[arg(long)]
        host: Option<String>,
    },
    /// Import a GGUF file into Ollama
    Import {
        /// The .gguf file (any shard of a split model)
        file: PathBuf,
        /// Model name, e.g. mymodel:q4 (default: suggested from the file)
        #[arg(long)]
        name: Option<String>,
        /// Vision projector (mmproj) file to import with the model
        #[arg(long)]
        mmproj: Option<PathBuf>,
        /// Show the plan and the equivalent Modelfile, and change nothing
        #[arg(long)]
        dry_run: bool,
        /// Also save the equivalent Modelfile to this path
        #[arg(long, value_name = "PATH")]
        modelfile: Option<PathBuf>,
        /// Replace an existing model with the same name
        #[arg(long)]
        force: bool,
        /// Continue despite warnings without asking
        #[arg(long)]
        yes: bool,
        /// Allow hardlinks into your store when reflinks are not available
        #[arg(long)]
        link: bool,
        /// Skip loading the model once after creating it
        #[arg(long)]
        no_verify: bool,
        /// Server address; overrides OLLAMA_HOST (default http://127.0.0.1:11434)
        #[arg(long)]
        host: Option<String>,
    },
}

fn main() -> ExitCode {
    // Rust ignores SIGPIPE, so `armillary doctor | head -1` would panic
    // on the closed pipe. Restore the default: exit quietly, like other tools.
    // SAFETY: called before any other thread exists.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inspect { file } => inspect(&file).map(|()| ExitCode::SUCCESS),
        Command::Doctor { host } => run_doctor(host),
        Command::Estimate {
            model,
            ctx,
            cache,
            parallel,
            host,
        } => run_estimate(&model, ctx, cache, parallel, host),
        Command::Search { query, limit } => run_search(&query.join(" "), limit),
        Command::Download {
            repo,
            quant,
            mmproj,
            no_mmproj,
            dir,
            yes,
            host,
        } => run_download(DownloadArgs {
            repo,
            quant,
            mmproj,
            no_mmproj,
            dir,
            yes,
            host,
        }),
        Command::Models { host } => run_models(host),
        Command::Rm { model, yes, host } => run_rm(&model, yes, host),
        Command::Import {
            file,
            name,
            mmproj,
            dry_run,
            modelfile,
            force,
            yes,
            link,
            no_verify,
            host,
        } => {
            let options = ImportOptions {
                name,
                mmproj,
                allow_hardlink: link,
                force,
                verify: !no_verify,
            };
            run_import(&file, &options, dry_run, modelfile.as_deref(), yes, host)
        }
    };
    match result {
        Ok(code) => code,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn inspect(path: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", display::path(path)))?;
    let file_size = file.metadata().map(|m| m.len()).ok();
    let header = GgufHeader::read(BufReader::new(file))
        .map_err(|e| format!("cannot read {}: {e}", display::path(path)))?;
    let info = ModelInfo::from_header(&header, path);

    let unknown = || "unknown".to_owned();
    println!("File:            {}", display::path(path));
    if let Some(size) = file_size {
        println!(
            "File size:       {:.2} GiB",
            size as f64 / (1u64 << 30) as f64
        );
    }
    println!("GGUF version:    {}", header.version);
    println!(
        "Name:            {}",
        info.name.clone().unwrap_or_else(unknown)
    );
    println!(
        "Architecture:    {}",
        info.architecture.clone().unwrap_or_else(unknown)
    );
    let label = info
        .size_label
        .as_deref()
        .map(|l| format!(" (labelled {l})"))
        .unwrap_or_default();
    println!(
        "Parameters:      {}{label}",
        format_parameter_count(info.parameter_count)
    );
    println!(
        "Quantization:    {}",
        info.file_type
            .map(|t| t.to_string())
            .unwrap_or_else(unknown)
    );
    println!(
        "Context length:  {}",
        info.context_length
            .map(|c| c.to_string())
            .unwrap_or_else(unknown)
    );
    println!(
        "Chat template:   {}",
        if info.has_chat_template {
            "embedded"
        } else {
            "missing"
        }
    );
    println!("Tensors:         {}", header.tensors.len());

    if let Some(split) = info.split {
        println!();
        println!(
            "Note: this is part {} of {} of a split model. Ollama cannot import split",
            split.part, split.total
        );
        println!("files; merge them first with: llama-gguf-split --merge <first part> <output>");
    }
    if info.is_projector {
        println!();
        println!("Note: this is a multimodal projector (mmproj), not a language model.");
        println!("It is used together with the matching model file, not imported on its own.");
    }
    if !info.has_chat_template && !info.is_projector {
        println!();
        println!("Note: no chat template is embedded; the Modelfile will need a TEMPLATE.");
    }
    Ok(())
}

/// A client for the server chosen by `--host`, else `OLLAMA_HOST`, else the
/// default: the same precedence as the ollama CLI, plus the flag on top.
fn client(host: Option<String>) -> Result<Client, String> {
    let raw = host
        .or_else(|| std::env::var("OLLAMA_HOST").ok())
        .unwrap_or_default();
    Client::new(ollama::resolve_host(&raw).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

/// A CLI making a handful of requests needs no thread pool (ADR 0001).
fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start async runtime: {e}"))
}

fn color_enabled() -> bool {
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn label(level: Level) -> String {
    let (text, code) = match level {
        Level::Ok => ("  OK ", "32"),
        Level::Info => (" INFO", "2"),
        Level::Warn => (" WARN", "33"),
        Level::Fail => (" FAIL", "31"),
    };
    if color_enabled() {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

fn run_doctor(host: Option<String>) -> Result<ExitCode, String> {
    let client = client(host)?;
    let runtime = runtime()?;
    let facts = runtime.block_on(doctor::probe(&client));
    let findings = doctor::diagnose(&facts);

    for finding in &findings {
        println!("{}  {}", label(finding.level), finding.message);
        if let Some(fix) = &finding.fix {
            println!("       -> {fix}");
        }
    }

    let failed = findings.iter().any(|f| f.level == Level::Fail);
    Ok(if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

fn run_models(host: Option<String>) -> Result<ExitCode, String> {
    let client = client(host)?;
    let library = runtime()?
        .block_on(models::library(&client))
        .map_err(|e| e.to_string())?;
    println!("{}", where_models_are(&library));
    if library.groups.is_empty() {
        println!(
            "\nNo models installed. Find one with `armillary search`, or import a GGUF with `armillary import`."
        );
        return Ok(ExitCode::SUCCESS);
    }
    println!();
    let rows: Vec<[String; 4]> = library
        .groups
        .iter()
        .flat_map(|group| {
            group.models.iter().enumerate().map(|(i, m)| {
                let (name, size) = if i == 0 {
                    (m.name.clone(), format!("{:.2} GiB", gib(m.size)))
                } else {
                    (format!("  {}", m.name), "same weights".to_owned())
                };
                let date = m.modified_at.get(..10).unwrap_or("").to_owned();
                let loaded = if m.loaded { "  loaded" } else { "" };
                [name, kind(m), size, format!("{date}{loaded}")]
            })
        })
        .collect();
    let width = |c: usize| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0);
    let (w0, w1, w2) = (width(0), width(1), width(2));
    for [name, kind, size, rest] in &rows {
        println!("  {name:<w0$}  {kind:<w1$}  {size:>w2$}  {rest}");
    }
    let count = library.models().count();
    let variants = count - library.groups.len();
    if variants > 0 {
        println!(
            "\nIndented models are tuned variants: they use the weights of the model above them and take no extra space."
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// "Models of your own ollama serve, in ~/.ollama/models:"
fn where_models_are(library: &Library) -> String {
    let owner = models::describe_owner(&library.owner);
    match &library.store {
        Some(store) => format!("Models of {owner}, in {}:", display::path(store)),
        None => format!("Models of {owner} at {}:", library.server_url),
    }
}

/// "12B · Q4_K_M", or whichever part Ollama knows.
fn kind(model: &Installed) -> String {
    let d = &model.details;
    [d.parameter_size.as_str(), d.quantization_level.as_str()]
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" · ")
}

fn run_rm(name: &str, yes: bool, host: Option<String>) -> Result<ExitCode, String> {
    let client = client(host)?;
    let runtime = runtime()?;
    let plan = match runtime.block_on(models::plan_delete(&client, name)) {
        Ok(plan) => plan,
        Err(PlanError::NotInstalled(_)) => {
            return Err(format!(
                "{name} is not installed on this server (see `armillary models`)"
            ));
        }
        Err(e) => return Err(e.to_string()),
    };
    for line in describe_delete(&plan) {
        println!("  {line}");
    }
    if !yes
        && !ask(
            &format!("Delete {}?", plan.name),
            "re-run with --yes to delete",
        )?
    {
        println!("Nothing deleted.");
        return Ok(ExitCode::FAILURE);
    }
    runtime
        .block_on(models::delete(&client, &plan.name))
        .map_err(|e| format!("could not delete {}: {e}", plan.name))?;
    println!("{}  Deleted {}.", label(Level::Ok), plan.name);
    Ok(ExitCode::SUCCESS)
}

/// What deleting a model does, one sentence per line.
fn describe_delete(plan: &DeletePlan) -> Vec<String> {
    let mut lines = Vec::new();
    let others = plan.sharing.join(", ");
    lines.push(match (plan.exact, plan.sharing.is_empty()) {
        (true, true) => format!("Frees {:.2} GiB.", gib(plan.frees)),
        (true, false) if plan.frees < 1 << 20 => {
            format!(
                "Frees almost nothing: its weights are also used by {others}, which keeps working."
            )
        }
        (true, false) => format!(
            "Frees {:.2} GiB. Some of its weights are also used by {others}, which keeps working.",
            gib(plan.frees)
        ),
        (false, _) => format!(
            "Frees at most {:.2} GiB (the server's files can't be read from here).",
            gib(plan.frees)
        ),
    });
    if plan.loaded {
        lines.push("It is loaded in memory; it is unloaded first.".into());
    }
    match plan.chats {
        0 => {}
        1 => lines.push("1 saved chat used it. The chat stays, but can't go on until the model is installed again.".into()),
        n => lines.push(format!("{n} saved chats used it. They stay, but can't go on until the model is installed again.")),
    }
    lines.push(match &plan.source {
        Some(file) => format!(
            "This can't be undone. To get it back, import {} again.",
            display::path(file)
        ),
        None => format!(
            "This can't be undone. To get it back, import its GGUF again, or `ollama pull {}` if it came from Ollama's library.",
            plan.name
        ),
    });
    lines
}

fn run_import(
    path: &Path,
    options: &ImportOptions,
    dry_run: bool,
    modelfile_path: Option<&Path>,
    yes: bool,
    host: Option<String>,
) -> Result<ExitCode, String> {
    let client = client(host)?;
    let runtime = runtime()?;
    let plan = runtime.block_on(import::plan(path, options, &client))?;
    print_plan(&plan);

    if let Some(target) = modelfile_path {
        std::fs::write(target, &plan.modelfile)
            .map_err(|e| format!("cannot write {}: {e}", display::path(target)))?;
        println!("Saved the Modelfile to {}", display::path(target));
    }
    if dry_run {
        println!();
        println!("Equivalent Modelfile:");
        for line in plan.modelfile.lines() {
            println!("    {line}");
        }
        println!();
        println!("Dry run: nothing was changed.");
        return Ok(if plan.blockers.is_empty() {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        });
    }
    if !plan.blockers.is_empty() {
        return Err("the import cannot go ahead; see FAIL above".into());
    }
    if !plan.warnings.is_empty() && !yes && !confirm("Continue anyway?")? {
        println!("Nothing was changed.");
        return Ok(ExitCode::FAILURE);
    }

    println!();
    let outcome = runtime.block_on(import::execute(&plan, options, &client, &print_event))?;

    println!();
    println!("{}  Created {}", label(Level::Ok), plan.name);
    match &outcome.verification {
        Verification::Loaded => println!("{}  Verified: the model loads", label(Level::Ok)),
        Verification::Skipped => println!("{}  Not verified (--no-verify)", label(Level::Info)),
        Verification::Failed(why) => println!("{}  {why}", label(Level::Fail)),
    }
    if outcome.copied_bytes > 0 {
        println!(
            "       Ollama now holds its own {:.1} GiB copy. Your original file is no longer needed by",
            gib(outcome.copied_bytes)
        );
        println!("       Ollama, so you can delete it to get the space back.");
    } else if outcome
        .placed
        .iter()
        .all(|(_, how)| *how == Done::AlreadyThere)
    {
        println!("       No extra disk space used: the server already had this exact file.");
    } else {
        println!(
            "       No extra disk space used. Your original and the store share the same data, so deleting"
        );
        println!(
            "       the original frees nothing while the model exists, and removing the model is safe."
        );
    }
    println!("       Run it with: ollama run {}", plan.name);
    Ok(match outcome.verification {
        Verification::Failed(_) => ExitCode::FAILURE,
        _ => ExitCode::SUCCESS,
    })
}

/// "gemma4, 11.9B parameters, Q4_K_M, trained context 262144".
fn describe_model(info: &ModelInfo) -> String {
    let unknown = || "unknown".to_owned();
    format!(
        "{}, {} parameters, {}, trained context {}",
        info.architecture.clone().unwrap_or_else(unknown),
        if info.parameter_count > 0 {
            format_parameter_count(info.parameter_count)
        } else {
            unknown()
        },
        info.file_type
            .map(|t| t.to_string())
            .unwrap_or_else(unknown),
        info.context_length
            .map(|c| c.to_string())
            .unwrap_or_else(unknown),
    )
}

fn print_plan(plan: &ImportPlan) {
    let info = &plan.info;
    let unknown = "unknown".to_owned();
    println!("Import plan");
    println!("  Name:          {}", plan.name);
    println!("  Model:         {}", describe_model(info));
    println!(
        "  Server:        {}",
        plan.server_version
            .as_ref()
            .map(|v| format!("Ollama {v}"))
            .unwrap_or_else(|| "not answering".into())
    );
    match &plan.architecture_support {
        ArchSupport::Mentioned => println!(
            "  Architecture:  `{}` appears in the Ollama install",
            info.architecture.as_ref().unwrap_or(&unknown)
        ),
        ArchSupport::NotMentioned { .. } => println!(
            "  Architecture:  `{}` does NOT appear in the Ollama install",
            info.architecture.as_ref().unwrap_or(&unknown)
        ),
        ArchSupport::Unknown => println!("  Architecture:  could not check the Ollama install"),
    }
    println!("  Files:");
    for file in &plan.files {
        let kind = if file.is_projector {
            " (projector)"
        } else {
            ""
        };
        println!("    {}{kind}  {:.2} GiB", file.file_name, gib(file.size));
        println!("      -> {}", file.method.describe());
    }
    if let Some((needed, free)) = plan.space {
        println!(
            "  Disk:          up to {:.1} GiB copied, {:.1} GiB free",
            gib(needed),
            gib(free)
        );
    }
    for note in &plan.notes {
        println!("{}  {note}", label(Level::Info));
    }
    for warning in &plan.warnings {
        println!("{}  {warning}", label(Level::Warn));
    }
    for blocker in &plan.blockers {
        println!("{}  {blocker}", label(Level::Fail));
    }
    // The core words these for any front end; say how it's done here.
    if plan.name_taken && plan.blockers.iter().any(|b| b.contains("already exists")) {
        println!("       Pick another name with --name, or pass --force to replace it.");
    }
    if let Some(found) = &plan.projector_nearby {
        println!(
            "{}  {} is next to this model. If it belongs to it and you want image input, add --mmproj {}",
            label(Level::Info),
            display::path(found),
            display::path(found)
        );
    }
    if plan.info.is_projector {
        println!("       Import the model file and pass this one with --mmproj.");
    }
}

fn print_event(event: Event) {
    let tty = std::io::stderr().is_terminal();
    match event {
        Event::Hashing { file, done, total } => {
            let percent = (done * 100).checked_div(total).unwrap_or(100);
            if tty {
                eprint!("\r  Hashing {file}  {percent:3}%");
                if done >= total {
                    eprintln!();
                }
            } else if done >= total {
                eprintln!("  Hashed {file}");
            }
        }
        Event::Placed { file, how } => {
            let how = match how {
                Done::Reflinked => "reflinked into your store",
                Done::Hardlinked => "hardlinked into your store",
                Done::Uploaded => "uploaded",
                Done::AlreadyThere => "already on the server",
            };
            eprintln!("  {file}: {how}");
        }
        Event::Uploading { file, done, total } => {
            let percent = (done * 100).checked_div(total).unwrap_or(100);
            if tty {
                eprint!("\r  Uploading {file} ({:.1} GiB)  {percent:3}%", gib(total));
                if done >= total {
                    eprintln!();
                }
            } else if done == 0 {
                eprintln!("  Uploading {file} ({:.1} GiB)...", gib(total));
            }
        }
        Event::Creating(status) => eprintln!("  Ollama: {status}"),
        Event::Verifying => eprintln!("  Loading the model once to check it runs..."),
    }
}

/// Asks a yes/no question on the terminal; without one, the answer is no.
fn confirm(question: &str) -> Result<bool, String> {
    ask(question, "re-run with --yes to continue anyway")
}

fn parse_cache_type(value: &str) -> Result<CacheType, String> {
    CacheType::parse(value).ok_or_else(|| "expected f16, q8_0 or q4_0".to_owned())
}

fn run_estimate(
    model: &str,
    ctx: Option<u64>,
    cache: CacheType,
    parallel: u64,
    host: Option<String>,
) -> Result<ExitCode, String> {
    let client = client(host)?;
    let check = runtime()?
        .block_on(estimate::check(&client, model, ctx, cache, parallel))
        .map_err(|e| e.to_string())?;
    let e = &check.estimate;
    let l = &e.layers;

    let mut kinds = Vec::new();
    if l.full_attention > 0 {
        kinds.push(format!("{} full attention", l.full_attention));
    }
    if l.sliding_window > 0 {
        kinds.push(format!(
            "{} sliding window ({} tokens)",
            l.sliding_window,
            l.window.unwrap_or(0)
        ));
    }
    if l.recurrent > 0 {
        kinds.push(format!("{} recurrent", l.recurrent));
    }
    if l.shared > 0 {
        kinds.push(format!("{} sharing a cache", l.shared));
    }
    println!(
        "{} ({}; layers: {})",
        check.model,
        check.architecture,
        kinds.join(", ")
    );
    let source = match (ctx, check.modelfile_context) {
        (Some(_), _) => "",
        (None, Some(_)) => ", from the model's Modelfile",
        (None, None) => ", Ollama's default for this GPU",
    };
    println!(
        "Context {} tokens{source} (trained up to {}), {} cache, {} parallel",
        thousands(e.context),
        thousands(e.trained_context),
        cache.name(),
        parallel.max(1)
    );
    println!();
    println!("  Weights              {:>6.2} GiB", gib(e.weights));
    println!("  KV cache             {:>6.2} GiB", gib(e.kv_cache));
    if e.recurrent_state > 0 {
        println!("  Recurrent state      {:>6.2} GiB", gib(e.recurrent_state));
    }
    println!(
        "  Compute (allowance)  {:>6.2} GiB",
        gib(e.compute_allowance)
    );
    println!("  Total                {:>6.2} GiB", gib(e.total()));
    println!();

    match &check.gpu {
        Some(gpu) => println!(
            "{}: {:.1} GiB, of which {:.1} GiB is free for models ({:.1} GiB kept free as headroom)",
            gpu.name,
            gib(gpu.total),
            gib(check.gpu_for_models),
            gib(estimate::HEADROOM)
        ),
        None => println!("No GPU memory could be read; checking against RAM only."),
    }
    let verdict = match check.fit {
        Fit::Gpu => format!("{} Fits on the GPU.", label(Level::Ok)),
        Fit::Spills(bytes) => format!(
            "{} {:.1} GiB would run on the CPU, which is much slower. Try a smaller context{}.",
            label(Level::Warn),
            gib(bytes),
            if cache == CacheType::F16 {
                " or --cache q8_0"
            } else {
                ""
            }
        ),
        Fit::DoesNotFit => format!(
            "{} Does not fit in GPU memory and RAM together.",
            label(Level::Fail)
        ),
    };
    println!("{verdict}");

    if let Some(loaded) = &check.loaded {
        println!();
        println!(
            "Loaded now at {} tokens; Ollama reports {:.2} GiB.",
            thousands(loaded.context_length),
            gib(loaded.size)
        );
        if check.ollama_undercounts() {
            println!(
                "      Ollama 0.40 leaves the full-attention cache of sliding-window models out of that figure."
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn run_search(text: &str, limit: u32) -> Result<ExitCode, String> {
    let hub = Hub::new().map_err(|e| e.to_string())?;
    let runtime = runtime()?;
    match huggingface::query::parse(text)? {
        Query::Repo { id, quant } => {
            runtime.block_on(show_repo(&hub, &id, quant.as_deref()))?;
        }
        Query::Search(words) => runtime.block_on(search_repos(&hub, &words, limit))?,
    }
    Ok(ExitCode::SUCCESS)
}

async fn search_repos(hub: &Hub, words: &str, limit: u32) -> Result<(), String> {
    let mut repos = Vec::new();
    let mut cursor = None;
    let mut more;
    loop {
        let page = hub
            .search(words, cursor.as_deref())
            .await
            .map_err(|e| e.to_string())?;
        repos.extend(page.repos);
        more = page.next.is_some();
        if repos.len() >= limit as usize || !more {
            break;
        }
        cursor = page.next;
    }
    more |= repos.len() > limit as usize;
    repos.truncate(limit as usize);

    if repos.is_empty() {
        println!("No GGUF models on Hugging Face match {words:?}.");
        return Ok(());
    }
    let width = repos
        .iter()
        .map(|r| r.id.to_string().len())
        .max()
        .unwrap_or(0);
    for repo in &repos {
        let updated = repo.last_modified.get(..10).unwrap_or("");
        let gated = if repo.gated { "  needs login" } else { "" };
        println!(
            "{:<width$}  {:>7} downloads  {:>6} likes  updated {updated}{gated}",
            repo.id.to_string(),
            compact(repo.downloads),
            compact(repo.likes),
        );
    }
    println!();
    if more {
        println!("More results: add --limit {}.", (limit + 30).min(300));
    }
    println!("List a repo's files with: armillary search <user/repo>");
    Ok(())
}

async fn show_repo(hub: &Hub, id: &RepoId, wanted: Option<&str>) -> Result<(), String> {
    let repo = hub.repo(id).await.map_err(|e| e.to_string())?;
    println!("{id}  ({})", hub.repo_page(id));
    println!("commit {}", &repo.commit[..12]);
    if repo.gated {
        println!();
        println!(
            "{}  This repo needs a Hugging Face login and an accepted license.",
            label(Level::Warn)
        );
        println!(
            "       Armillary only downloads public models for now; open the link above to request access."
        );
    }

    let catalog = repo.catalog();
    if catalog.quants.is_empty() {
        println!();
        println!("No GGUF model files that Ollama can import.");
        return Ok(());
    }
    let memory = hardware::free_now().await;
    let recommended = catalog
        .recommended(memory.0, memory.1)
        .map(|q| q.label.clone());
    print_catalog(&catalog, wanted, recommended.as_deref(), memory);
    if !repo.gated {
        println!();
        println!(
            "Download with: armillary download {id} --quant {}",
            wanted
                .and_then(|w| catalog.quant(w))
                .map(|q| q.label.as_str())
                .or(recommended.as_deref())
                .unwrap_or("<QUANT>")
        );
    }
    Ok(())
}

fn print_catalog(
    catalog: &Catalog,
    wanted: Option<&str>,
    recommended: Option<&str>,
    (gpu_free, ram_free): (u64, u64),
) {
    println!();
    println!(
        "Quants (rough fit at a small context; GPU memory free now: {:.1} GiB):",
        gib(gpu_free)
    );
    let width = catalog
        .quants
        .iter()
        .map(|q| q.label.len())
        .chain(catalog.projectors.iter().map(|p| p.label.len()))
        .max()
        .unwrap_or(0);
    for quant in &catalog.quants {
        let fit = match huggingface::catalog::rough_fit(quant.size(), gpu_free, ram_free) {
            Fit::Gpu => "fits on GPU",
            Fit::Spills(_) => "partly on CPU",
            Fit::DoesNotFit => "too big",
        };
        let parts = match quant.files.len() {
            1 => String::new(),
            n => format!(", {n} files"),
        };
        let mark = match wanted {
            Some(w) if quant.label.eq_ignore_ascii_case(w) => "  <- requested",
            None if Some(quant.label.as_str()) == recommended => "  <- recommended",
            _ => "",
        };
        let fit = format!("{fit}{parts}");
        let line = format!(
            "  {:<width$}  {:>6.1} GiB  {fit:<22}{mark}",
            quant.label,
            gib(quant.size())
        );
        println!("{}", line.trim_end());
    }
    if let Some(w) = wanted.filter(|w| catalog.quant(w).is_none()) {
        println!();
        println!("{}  This repo has no quant named {w}.", label(Level::Warn));
    }
    if !catalog.projectors.is_empty() {
        let default = catalog.default_projector().map(|p| p.label.as_str());
        println!();
        println!("Image input (mmproj):");
        for projector in &catalog.projectors {
            let mark = if Some(projector.label.as_str()) == default {
                "  (default)"
            } else {
                ""
            };
            println!(
                "  {:<width$}  {:>6.1} GiB{mark}",
                projector.label,
                gib(projector.file.size)
            );
        }
    }
}

struct DownloadArgs {
    repo: String,
    quant: Option<String>,
    mmproj: Option<String>,
    no_mmproj: bool,
    dir: Option<PathBuf>,
    yes: bool,
    host: Option<String>,
}

fn run_download(args: DownloadArgs) -> Result<ExitCode, String> {
    let Query::Repo { id, quant: tag } = huggingface::query::parse(&args.repo)? else {
        return Err(format!(
            "{:?} is not a repo; give user/repo or a Hugging Face link (find one with `armillary search <words>`)",
            args.repo
        ));
    };
    let hub = Hub::new().map_err(|e| e.to_string())?;
    let client = client(args.host)?;
    let runtime = runtime()?;

    let repo = runtime.block_on(hub.repo(&id)).map_err(|e| e.to_string())?;
    if repo.gated {
        return Err(format!(
            "{id} needs a Hugging Face login and an accepted license. Armillary only downloads public models \
             for now; open {} to request access",
            hub.repo_page(&id)
        ));
    }
    let catalog = repo.catalog();
    if catalog.quants.is_empty() {
        return Err(format!(
            "{id} has no GGUF model files that Ollama can import"
        ));
    }
    let memory = runtime.block_on(hardware::free_now());
    let wanted = args.quant.or(tag);
    let recommended = catalog.recommended(memory.0, memory.1);
    println!("{id}  (commit {})", &repo.commit[..12]);
    print_catalog(
        &catalog,
        wanted.as_deref(),
        recommended.map(|q| q.label.as_str()),
        memory,
    );
    let quant = match &wanted {
        Some(w) => catalog.quant(w).ok_or_else(|| {
            format!("{id} has no quant named {w}; choose one from the list above")
        })?,
        None => recommended.ok_or("no quant to recommend")?,
    };
    let projector = if args.no_mmproj {
        None
    } else if let Some(want) = &args.mmproj {
        Some(
            catalog
                .projectors
                .iter()
                .find(|p| p.label.eq_ignore_ascii_case(want))
                .ok_or_else(|| format!("{id} has no image input file named {want}"))?,
        )
    } else {
        catalog.default_projector()
    };

    // Check the model before fetching gigabytes of it.
    println!();
    println!("Checking {} before downloading...", quant.label);
    let first = &quant.files[0];
    let mut warnings = Vec::new();
    match runtime.block_on(hub.read_header(&id, &repo.commit, first)) {
        Ok(header) => {
            let file_name = first.path.rsplit('/').next().unwrap_or(&first.path);
            let review = runtime.block_on(import::review_header(&header, file_name, &client));
            print_header_review(&review);
            let check = runtime.block_on(estimate::check_gguf(
                Some(&client),
                &quant.label,
                review.metadata.clone(),
                quant.size(),
                None,
                CacheType::F16,
                1,
            ));
            match check {
                Ok(check) => print_fit_line(&check),
                Err(e) => println!("{}  Could not estimate memory: {e}", label(Level::Info)),
            }
            for note in &review.notes {
                println!("{}  {note}", label(Level::Info));
            }
            for warning in &review.warnings {
                println!("{}  {warning}", label(Level::Warn));
            }
            for blocker in &review.blockers {
                println!("{}  {blocker}", label(Level::Fail));
            }
            if !review.blockers.is_empty() {
                return Err("this file is not one to download; see FAIL above".into());
            }
            warnings = review.warnings;
        }
        Err(HeaderError::TooLarge) => {
            println!("{}  {}", label(Level::Info), HeaderError::TooLarge);
        }
        Err(HeaderError::Invalid(e)) => {
            return Err(format!("{} is not a readable GGUF file: {e}", first.path));
        }
        Err(HeaderError::Hub(e)) => return Err(e.to_string()),
    }

    let root = match args.dir {
        Some(dir) => std::path::absolute(&dir).map_err(|e| e.to_string())?,
        None => HubSettings::load(&hf_settings::config_path().unwrap_or_default())?
            .download_dir()
            .ok_or("cannot tell where your home folder is; pass --dir")?,
    };
    let mut files = quant.files.clone();
    files.extend(projector.map(|p| p.file.clone()));
    let job = Download {
        repo: id.clone(),
        commit: repo.commit.clone(),
        files,
        root,
    };
    let remaining = job.remaining();
    println!();
    println!(
        "  Files:   {}{}",
        quant.label,
        projector
            .map(|p| format!(" + image input {}", p.label))
            .unwrap_or_default()
    );
    println!("  To:      {}", display::path(&job.folder()));
    match job.free_space() {
        Some(free) => println!(
            "  Disk:    {:.1} GiB to download, {:.1} GiB free",
            gib(remaining),
            gib(free)
        ),
        None => println!("  Disk:    {:.1} GiB to download", gib(remaining)),
    }

    let picked_for_you = wanted.is_none();
    if remaining > 0 && (picked_for_you || !warnings.is_empty()) && !args.yes {
        let question = if warnings.is_empty() {
            "Download it?"
        } else {
            "Download anyway?"
        };
        if !ask(question, "re-run with --yes to download")? {
            println!("Nothing was downloaded.");
            return Ok(ExitCode::FAILURE);
        }
    }

    println!();
    let paths = loop {
        match runtime.block_on(hf_download::download(&hub, &job, &print_download_event)) {
            Ok(paths) => break paths,
            Err(DownloadError::Changed { file, part }) => {
                println!(
                    "{}  {file} changed on Hugging Face since this download started.",
                    label(Level::Warn)
                );
                if !ask(
                    "Discard the partial download and start again?",
                    "delete the .part file to start again",
                )? {
                    return Ok(ExitCode::FAILURE);
                }
                std::fs::remove_file(&part)
                    .map_err(|e| format!("cannot delete {}: {e}", display::path(&part)))?;
            }
            Err(e) => return Err(e.to_string()),
        }
    };

    println!();
    if remaining == 0 {
        println!("{}  Already downloaded and verified.", label(Level::Ok));
    } else {
        println!(
            "{}  Downloaded and verified against Hugging Face's checksums.",
            label(Level::Ok)
        );
    }
    println!("Import it with:");
    let model = &paths[0];
    match projector.and(paths.last()) {
        Some(proj) => println!(
            "  armillary import {} --mmproj {}",
            shell_arg(model),
            shell_arg(proj)
        ),
        None => println!("  armillary import {}", shell_arg(model)),
    }
    Ok(ExitCode::SUCCESS)
}

fn print_header_review(review: &import::HeaderReview) {
    println!("  Model:   {}", describe_model(&review.info));
    let arch = review.info.architecture.as_deref().unwrap_or("unknown");
    match (&review.architecture_support, &review.server_version) {
        (ArchSupport::Mentioned, Some(v)) => {
            println!("  Ollama:  {v}, which mentions `{arch}`")
        }
        (ArchSupport::NotMentioned { .. }, Some(v)) => {
            println!("  Ollama:  {v}, which does NOT mention `{arch}`")
        }
        (_, Some(v)) => println!("  Ollama:  {v} (could not check its support for `{arch}`)"),
        (_, None) => println!("  Ollama:  not answering"),
    }
}

fn print_fit_line(check: &estimate::Check) {
    let ctx = check.server_default_context;
    let verdict = match check.fit {
        Fit::Gpu => "fits on the GPU".to_owned(),
        Fit::Spills(bytes) => format!("{:.1} GiB would run on the CPU", gib(bytes)),
        Fit::DoesNotFit => "does not fit in GPU memory and RAM together".to_owned(),
    };
    println!(
        "  Memory:  {:.1} GiB at Ollama's default context ({} tokens): {verdict}",
        gib(check.estimate.total()),
        thousands(ctx)
    );
}

fn print_download_event(event: hf_download::Event) {
    let tty = std::io::stderr().is_terminal();
    match event {
        hf_download::Event::Checking { file, done, total } => {
            let percent = (done * 100).checked_div(total).unwrap_or(100);
            if tty {
                eprint!("\r  Checking {file} on disk  {percent:3}%");
                if done >= total {
                    eprintln!();
                }
            }
        }
        hf_download::Event::Downloading {
            file,
            done,
            total,
            all_done,
            all_total,
        } => {
            if tty {
                let percent = (done * 100).checked_div(total).unwrap_or(100);
                eprint!(
                    "\r  Downloading {file}  {percent:3}%  ({:.1} of {:.1} GiB in all)",
                    gib(all_done),
                    gib(all_total)
                );
                if done >= total {
                    eprintln!();
                }
            }
        }
        hf_download::Event::Finished { file, .. } => eprintln!("  {file}: verified"),
    }
}

/// A path as a shell argument: `~/...` when that needs no quoting,
/// otherwise the full path in single quotes.
fn shell_arg(path: &Path) -> String {
    let short = display::path(path);
    let plain = |s: &str| {
        s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"/~._-+:,@".contains(&b))
    };
    if plain(&short) {
        short
    } else {
        format!("'{}'", path.display().to_string().replace('\'', r"'\''"))
    }
}

/// Asks a yes/no question; without a terminal, fails with `hint`.
fn ask(question: &str, hint: &str) -> Result<bool, String> {
    if !std::io::stdin().is_terminal() {
        return Err(format!("not asking without a terminal; {hint}"));
    }
    print!("{question} [y/N] ");
    std::io::stdout().flush().map_err(|e| e.to_string())?;
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|e| e.to_string())?;
    Ok(matches!(
        answer.trim().to_ascii_lowercase().as_str(),
        "y" | "yes"
    ))
}

/// 6185830 → "6.2M", 1418 → "1.4k", 950 → "950".
fn compact(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.1}k", n as f64 / 1e3),
        1_000_000..1_000_000_000 => format!("{:.1}M", n as f64 / 1e6),
        _ => format!("{:.1}B", n as f64 / 1e9),
    }
}

/// 131072 → "131,072".
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}
