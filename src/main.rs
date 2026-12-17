use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use local_dashchat::gguf::GgufHeader;
use local_dashchat::model_info::{ModelInfo, format_parameter_count};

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
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Inspect { file } => inspect(&file),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn inspect(path: &Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let file_size = file.metadata().map(|m| m.len()).ok();
    let header = GgufHeader::read(BufReader::new(file))
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let info = ModelInfo::from_header(&header, path);

    let unknown = || "unknown".to_owned();
    println!("File:            {}", path.display());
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
