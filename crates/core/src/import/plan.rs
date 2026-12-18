//! The pure parts of planning an import: suggesting a model name, finding
//! the shards of a split model, and writing the equivalent Modelfile.

use std::path::{Path, PathBuf};

use crate::model_info::{FileType, ModelInfo};

/// Longest name part we suggest. Ollama allows more, but `ollama list`
/// gets hard to read well before that.
const MAX_BASE_LEN: usize = 60;

/// Suggests `<base>-<size>:<quant>` for a model file.
///
/// The base comes from the file name, not `general.name`, which is often
/// generic ("Model") or misleading. The size is the measured parameter count,
/// added only when the file name does not already state a size.
pub fn suggest_name(path: &Path, info: &ModelInfo) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut base = base_name(stem);
    if base.is_empty() {
        base = info
            .architecture
            .clone()
            .map(|a| sanitize(&a))
            .unwrap_or_else(|| "model".into());
    }
    if !has_size_token(&base) && info.parameter_count > 0 {
        base = format!("{base}-{}", size_token(info.parameter_count));
    }
    let tag = info
        .file_type
        .and_then(FileType::name)
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "latest".into());
    format!("{base}:{tag}")
}

/// Strips shard and quantization suffixes and normalizes the rest.
fn base_name(stem: &str) -> String {
    let mut s = stem.to_ascii_lowercase();
    if let Some((prefix, _, _)) = split_shard_suffix(&s) {
        s = prefix.to_owned();
    }
    for quant in QUANT_SUFFIXES {
        if let Some(rest) = s.strip_suffix(quant)
            && let Some(rest) = rest.strip_suffix(['-', '.', '_'])
        {
            s = rest.to_owned();
            break;
        }
    }
    let mut base = sanitize(&s);
    if base.len() > MAX_BASE_LEN {
        base.truncate(MAX_BASE_LEN);
        base = base.trim_end_matches(['-', '.', '_']).to_owned();
    }
    base
}

/// Quantization names as they appear at the end of GGUF file names,
/// longest first so `q4_k_m` wins over `q4_k`.
const QUANT_SUFFIXES: &[&str] = &[
    "mxfp4_moe",
    "iq2_xxs",
    "iq3_xxs",
    "q4_k_m",
    "q4_k_s",
    "q5_k_m",
    "q5_k_s",
    "q3_k_s",
    "q3_k_m",
    "q3_k_l",
    "q2_k_s",
    "iq2_xs",
    "iq3_xs",
    "iq4_xs",
    "iq4_nl",
    "iq1_s",
    "iq1_m",
    "iq2_s",
    "iq2_m",
    "iq3_s",
    "iq3_m",
    "tq1_0",
    "tq2_0",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "bf16",
    "fp16",
    "f16",
    "f32",
];

/// Lowercases and replaces anything Ollama does not accept in a name.
fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars().flat_map(char::to_lowercase) {
        let c = if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            c
        } else {
            '-'
        };
        if !(c == '-' && out.ends_with('-')) {
            out.push(c);
        }
    }
    out.trim_matches(['-', '.', '_']).to_owned()
}

/// Whether a dash- or underscore-separated part looks like a size, such as
/// "9b", "1.5b", "350m" or "35b".
fn has_size_token(base: &str) -> bool {
    base.split(['-', '_']).any(|part| {
        let Some(number) = part.strip_suffix(['b', 'm']) else {
            return false;
        };
        let mut pieces = number.splitn(2, '.');
        let whole = pieces.next().unwrap_or("");
        let frac = pieces.next().unwrap_or("0");
        !whole.is_empty()
            && whole.bytes().all(|b| b.is_ascii_digit())
            && frac.bytes().all(|b| b.is_ascii_digit())
    })
}

/// Formats a measured parameter count as a name part: 12b, 9.2b, 350m.
fn size_token(params: u64) -> String {
    let billions = params as f64 / 1e9;
    if billions >= 10.0 {
        format!("{}b", billions.round())
    } else if billions >= 1.0 {
        let s = format!("{billions:.1}");
        format!("{}b", s.trim_end_matches(".0"))
    } else {
        format!("{}m", (params as f64 / 1e6).round())
    }
}

/// Checks a name given with `--name`, and adds `:latest` when there is no
/// tag, as Ollama does.
pub fn normalize_name(name: &str) -> Result<String, String> {
    let (model, tag) = match name.rsplit_once(':') {
        Some((model, tag)) => (model, tag),
        None => (name, "latest"),
    };
    let valid = |s: &str, extra: &[char]| {
        !s.is_empty()
            && s.chars().all(|c| {
                c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') || extra.contains(&c)
            })
    };
    if !valid(model, &['/']) || model.starts_with(['/', '.', '-']) {
        return Err(format!(
            "invalid model name {model:?}: use letters, digits, '.', '_', '-' (and '/' for a namespace)"
        ));
    }
    if !valid(tag, &[]) || tag.len() > 128 {
        return Err(format!(
            "invalid tag {tag:?}: use letters, digits, '.', '_' and '-'"
        ));
    }
    Ok(format!("{model}:{tag}"))
}

/// Splits `<prefix>-00002-of-00005` into the prefix, part and total.
pub(crate) fn split_shard_suffix(stem: &str) -> Option<(&str, u32, u32)> {
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, part) = rest.rsplit_once('-')?;
    let five_digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !five_digits(part) || !five_digits(total) {
        return None;
    }
    Some((prefix, part.parse().ok()?, total.parse().ok()?))
}

/// The files that make up a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFiles {
    /// One file, or every shard in order.
    pub files: Vec<PathBuf>,
    /// Shard file names that should exist but do not.
    pub missing: Vec<String>,
}

/// Given one file, returns all files of the model. For a shard of a split
/// model, that is every `<prefix>-NNNNN-of-TTTTT.gguf` next to it.
pub fn model_files(path: &Path) -> ModelFiles {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let Some((prefix, _, total)) = split_shard_suffix(stem).filter(|(_, _, total)| *total > 1)
    else {
        return ModelFiles {
            files: vec![path.to_path_buf()],
            missing: vec![],
        };
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let (mut files, mut missing) = (Vec::new(), Vec::new());
    for name in shard_names(prefix, total) {
        let candidate = dir.join(&name);
        if candidate.is_file() {
            files.push(candidate);
        } else {
            missing.push(name);
        }
    }
    ModelFiles { files, missing }
}

fn shard_names(prefix: &str, total: u32) -> Vec<String> {
    (1..=total)
        .map(|i| format!("{prefix}-{i:05}-of-{total:05}.gguf"))
        .collect()
}

/// An `mmproj*.gguf` next to the model, worth mentioning when the user did
/// not pass `--mmproj`.
pub fn projector_next_to(path: &Path) -> Option<PathBuf> {
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            name.starts_with("mmproj") && name.ends_with(".gguf")
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// The Modelfile that `ollama create <name> -f Modelfile` would need for
/// the same import. Paths are absolute so it works from any directory.
pub fn render_modelfile(name: &str, files: &[PathBuf], projector: Option<&Path>) -> String {
    let mut out = format!("# Create with: ollama create {name} -f Modelfile\n");
    if files.len() > 1 {
        out.push_str("# Split model: one FROM line per shard, in order.\n");
    }
    for file in files {
        out.push_str(&format!("FROM {}\n", file.display()));
    }
    if let Some(projector) = projector {
        out.push_str("# Vision projector (Ollama recognises it from its metadata).\n");
        out.push_str(&format!("FROM {}\n", projector.display()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(params: u64, ftype: Option<u32>) -> ModelInfo {
        ModelInfo {
            architecture: Some("gemma4".into()),
            name: Some("Model".into()),
            size_label: None,
            parameter_count: params,
            file_type: ftype.map(FileType),
            context_length: None,
            has_chat_template: true,
            split: None,
            is_projector: false,
        }
    }

    #[test]
    fn suggests_names_from_file_names() {
        let n = |file: &str, params, ftype| suggest_name(Path::new(file), &info(params, ftype));
        assert_eq!(
            n("gemma4-coding-Q4_K_M.gguf", 11_900_000_000, Some(15)),
            "gemma4-coding-12b:q4_k_m"
        );
        assert_eq!(
            n(
                "DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_S.gguf",
                9_200_000_000,
                Some(14)
            ),
            "deepseek-v4-pro-qwen3.5-9b-uncensored-heretic:q4_k_s"
        );
        assert_eq!(
            n(
                "Qwen4-35B-A3B-abliterated-Mix-33G.gguf",
                56_400_000_000,
                Some(15)
            ),
            "qwen4-35b-a3b-abliterated-mix-33g:q4_k_m"
        );
        assert_eq!(
            n("tiny_model.f16.gguf", 137_000_000, Some(1)),
            "tiny_model-137m:f16"
        );
        assert_eq!(
            n(
                "Big-Model-Q4_K_M-00001-of-00003.gguf",
                70_600_000_000,
                Some(15)
            ),
            "big-model-71b:q4_k_m"
        );
        assert_eq!(n("phi.gguf", 3_800_000_000, None), "phi-3.8b:latest");
        assert_eq!(n("Q8_0.gguf", 7_000_000_000, Some(7)), "q8_0-7b:q8_0");
    }

    #[test]
    fn falls_back_to_architecture_for_empty_base() {
        assert_eq!(
            suggest_name(Path::new("-.gguf"), &info(2_000_000_000, Some(7))),
            "gemma4-2b:q8_0"
        );
    }

    #[test]
    fn sanitizes() {
        assert_eq!(sanitize("My Model (v2)!"), "my-model-v2");
        assert_eq!(sanitize("--a__b.."), "a__b");
    }

    #[test]
    fn detects_size_tokens() {
        assert!(has_size_token("llama-3.1-8b-instruct"));
        assert!(has_size_token("qwen-1.5b"));
        assert!(has_size_token("smol-350m"));
        assert!(!has_size_token("gemma4-coding"));
        assert!(!has_size_token("model-b"));
        assert!(!has_size_token("qwen3.5"));
    }

    #[test]
    fn formats_sizes() {
        assert_eq!(size_token(11_900_000_000), "12b");
        assert_eq!(size_token(9_200_000_000), "9.2b");
        assert_eq!(size_token(7_000_000_000), "7b");
        assert_eq!(size_token(137_000_000), "137m");
    }

    #[test]
    fn normalizes_user_names() {
        assert_eq!(normalize_name("mymodel").unwrap(), "mymodel:latest");
        assert_eq!(normalize_name("me/mymodel:q4").unwrap(), "me/mymodel:q4");
        assert!(normalize_name("bad name").is_err());
        assert!(normalize_name("model:").is_err());
        assert!(normalize_name(":tag").is_err());
        assert!(normalize_name("/abs:tag").is_err());
    }

    #[test]
    fn finds_shards() {
        let dir = std::env::temp_dir().join(format!("ldc-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for i in [1, 3] {
            std::fs::write(dir.join(format!("m-Q4_K_M-{i:05}-of-00003.gguf")), "").unwrap();
        }
        let set = model_files(&dir.join("m-Q4_K_M-00003-of-00003.gguf"));
        assert_eq!(
            set.files,
            vec![
                dir.join("m-Q4_K_M-00001-of-00003.gguf"),
                dir.join("m-Q4_K_M-00003-of-00003.gguf")
            ]
        );
        assert_eq!(set.missing, vec!["m-Q4_K_M-00002-of-00003.gguf"]);

        let single = model_files(&dir.join("plain.gguf"));
        assert_eq!(single.files, vec![dir.join("plain.gguf")]);
        assert!(single.missing.is_empty());

        assert_eq!(projector_next_to(&dir.join("plain.gguf")), None);
        std::fs::write(dir.join("mmproj-model-f16.gguf"), "").unwrap();
        assert_eq!(
            projector_next_to(&dir.join("plain.gguf")),
            Some(dir.join("mmproj-model-f16.gguf"))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn renders_modelfile() {
        let files = vec![
            PathBuf::from("/m/a-00001-of-00002.gguf"),
            PathBuf::from("/m/a-00002-of-00002.gguf"),
        ];
        let text = render_modelfile("a:q4_k_m", &files, Some(Path::new("/m/mmproj.gguf")));
        assert_eq!(
            text,
            "# Create with: ollama create a:q4_k_m -f Modelfile\n\
             # Split model: one FROM line per shard, in order.\n\
             FROM /m/a-00001-of-00002.gguf\n\
             FROM /m/a-00002-of-00002.gguf\n\
             # Vision projector (Ollama recognises it from its metadata).\n\
             FROM /m/mmproj.gguf\n"
        );
    }
}
