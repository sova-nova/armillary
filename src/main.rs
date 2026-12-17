use std::fs::File;
use std::io::{BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use local_dashchat::arch_support::ArchSupport;
use local_dashchat::display;
use local_dashchat::doctor::{self, Level};
use local_dashchat::gguf::GgufHeader;
use local_dashchat::import::{self, Done, Event, ImportOptions, ImportPlan, Verification};
use local_dashchat::model_info::{ModelInfo, format_parameter_count};
use local_dashchat::ollama::{self, Client};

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
    // Rust ignores SIGPIPE, so `local-dashchat doctor | head -1` would panic
    // on the closed pipe. Restore the default: exit quietly, like other tools.
    // SAFETY: called before any other thread exists.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inspect { file } => inspect(&file).map(|()| ExitCode::SUCCESS),
        Command::Doctor { host } => run_doctor(host),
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

fn print_plan(plan: &ImportPlan) {
    let info = &plan.info;
    let unknown = "unknown".to_owned();
    println!("Import plan");
    println!("  Name:          {}", plan.name);
    println!(
        "  Model:         {}, {} parameters, {}, trained context {}",
        info.architecture.as_ref().unwrap_or(&unknown),
        if info.parameter_count > 0 {
            format_parameter_count(info.parameter_count)
        } else {
            unknown.clone()
        },
        info.file_type
            .map(|t| t.to_string())
            .unwrap_or_else(|| unknown.clone()),
        info.context_length
            .map(|c| c.to_string())
            .unwrap_or_else(|| unknown.clone()),
    );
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
        Event::Uploading { file, size } => {
            eprintln!("  Uploading {file} ({:.1} GiB)...", gib(size))
        }
        Event::Creating(status) => eprintln!("  Ollama: {status}"),
        Event::Verifying => eprintln!("  Loading the model once to check it runs..."),
    }
}

/// Asks a yes/no question on the terminal; without one, the answer is no.
fn confirm(question: &str) -> Result<bool, String> {
    if !std::io::stdin().is_terminal() {
        return Err("there are warnings; re-run with --yes to continue anyway".into());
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

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}
