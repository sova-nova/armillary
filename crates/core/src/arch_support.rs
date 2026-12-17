//! A quick guess at whether the installed Ollama knows a model architecture.
//!
//! Ollama does not publish which architectures it supports, and an import of
//! an unsupported one only fails later, at load time, with a bare
//! "500 unable to load model". Both of Ollama's engines carry the
//! architecture names they support as strings: its own engine in the
//! `ollama` binary, llama.cpp's table in `libllama.so`. Searching those for
//! the name is a heuristic. A missing name is a strong hint that the version
//! is too old. A found name is only a weak hint that it is supported.

use std::fs;
use std::path::{Path, PathBuf};

use memchr::memmem;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchSupport {
    /// The name appears in the Ollama install.
    Mentioned,
    /// The name appears nowhere in the files searched.
    NotMentioned { searched: Vec<PathBuf> },
    /// The Ollama install could not be found or read.
    Unknown,
}

/// Searches the install that `ollama_binary` belongs to: the binary itself
/// and the libraries directly in `<prefix>/lib/ollama/`. GPU backend
/// subdirectories (several GB) hold compute kernels, not architecture names,
/// and are skipped.
pub fn check(architecture: &str, ollama_binary: &Path) -> ArchSupport {
    let Ok(binary) = fs::canonicalize(ollama_binary) else {
        return ArchSupport::Unknown;
    };
    let mut files = vec![binary.clone()];
    if let Some(prefix) = binary.parent().and_then(Path::parent) {
        files.extend(library_files(&prefix.join("lib").join("ollama")));
    }

    let mut searched = Vec::new();
    for file in &files {
        let Ok(bytes) = fs::read(file) else { continue };
        if contains_word(&bytes, architecture.as_bytes()) {
            return ArchSupport::Mentioned;
        }
        searched.push(file.clone());
    }
    if searched.is_empty() {
        ArchSupport::Unknown
    } else {
        ArchSupport::NotMentioned { searched }
    }
}

/// Regular files directly in `dir`. Symlinks (`libllama.so -> libllama.so.1`)
/// are skipped so each library is read once.
fn library_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(".so"))
        })
        .collect();
    files.sort();
    files
}

/// Finds `word` as a whole identifier, so that "qwen3" does not match
/// inside "qwen35".
fn contains_word(haystack: &[u8], word: &[u8]) -> bool {
    if word.is_empty() {
        return false;
    }
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    memmem::find_iter(haystack, word).any(|start| {
        let before = start.checked_sub(1).map(|i| haystack[i]);
        let after = haystack.get(start + word.len()).copied();
        !before.is_some_and(is_ident) && !after.is_some_and(is_ident)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_whole_identifiers_only() {
        let text = b"\0llama\0qwen35\0gemma4.attention\0qwen3moe\0";
        assert!(contains_word(text, b"llama"));
        assert!(contains_word(text, b"qwen35"));
        assert!(contains_word(text, b"gemma4"));
        assert!(!contains_word(text, b"qwen3"));
        assert!(!contains_word(text, b"gemma"));
        assert!(!contains_word(text, b""));
    }

    #[test]
    fn searches_binary_and_top_level_libraries() {
        let root = std::env::temp_dir().join(format!("ldc-arch-{}", std::process::id()));
        let bin = root.join("bin");
        let lib = root.join("lib/ollama");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(lib.join("rocm")).unwrap();
        fs::write(bin.join("ollama"), b"\0gemma4\0").unwrap();
        fs::write(lib.join("libllama.so.1"), b"\0qwen35\0").unwrap();
        fs::write(lib.join("rocm/libggml-hip.so"), b"\0hiddenarch\0").unwrap();

        let ollama = bin.join("ollama");
        assert_eq!(check("gemma4", &ollama), ArchSupport::Mentioned);
        assert_eq!(check("qwen35", &ollama), ArchSupport::Mentioned);
        assert!(
            matches!(check("hiddenarch", &ollama), ArchSupport::NotMentioned { searched } if searched.len() == 2)
        );
        assert_eq!(check("x", &root.join("missing")), ArchSupport::Unknown);
        fs::remove_dir_all(&root).unwrap();
    }
}
