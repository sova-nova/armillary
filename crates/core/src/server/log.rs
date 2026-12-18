//! Reading `ollama serve`'s log: how serious each line is, plain-words
//! explanations for failures people actually hit, and a bounded buffer.
//!
//! The log mixes two formats. Ollama's own lines are Go `slog` text
//! (`time=... level=WARN source=... msg="..."`); lines from the
//! `llama-server` runners it starts are llama.cpp's, with no level field.

use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Normal,
    Warning,
    Error,
}

impl Severity {
    pub fn name(self) -> &'static str {
        match self {
            Severity::Normal => "normal",
            Severity::Warning => "warning",
            Severity::Error => "error",
        }
    }
}

/// How serious a line is. Ollama's lines say so themselves; llama.cpp's
/// are judged by their wording.
pub fn severity(line: &str) -> Severity {
    if let Some(level) = slog_level(line) {
        return match level {
            "ERROR" => Severity::Error,
            "WARN" => Severity::Warning,
            _ => Severity::Normal,
        };
    }
    if explain(line).is_some() {
        return Severity::Error;
    }
    let lower = line.to_ascii_lowercase();
    if ["error", "failed", "fatal", "panic:", "abort"]
        .iter()
        .any(|w| lower.contains(w))
    {
        Severity::Error
    } else if lower.contains("warning") || lower.contains("warn:") {
        Severity::Warning
    } else {
        Severity::Normal
    }
}

fn slog_level(line: &str) -> Option<&str> {
    if !line.starts_with("time=") {
        return None;
    }
    let rest = &line[line.find(" level=")? + " level=".len()..];
    Some(rest.split(' ').next().unwrap_or(rest))
}

/// Known failures, matched by a fragment of the line, with what they mean.
const KNOWN: &[(&[&str], &str)] = &[
    (
        &["unknown model architecture"],
        "Your Ollama is too old for this model's architecture. Update Ollama, then start the server again.",
    ),
    (
        &["quantized V cache requires flash_attn"],
        "A quantized KV cache (q8_0 or q4_0) needs flash attention. Set flash attention to auto or on, or use an f16 cache.",
    ),
    (
        &[
            "out of memory",
            "cudaMalloc failed",
            "hipMalloc failed",
            "ErrorOutOfDeviceMemory",
            "unable to allocate",
            "failed to allocate",
            "insufficient memory",
            "model requires more system memory",
        ],
        "Not enough memory to load the model. Try a smaller context, a q8_0 cache, fewer parallel requests, or a smaller quant. The planner shows what fits.",
    ),
    (
        &["address already in use"],
        "Another program already listens on Ollama's port. Is another ollama serve running?",
    ),
    (
        &["no compatible GPUs were discovered"],
        "Ollama found no GPU it can use, so models will run on the CPU only.",
    ),
];

/// A plain-words explanation for a known failure, if this line is one.
pub fn explain(line: &str) -> Option<&'static str> {
    KNOWN
        .iter()
        .find(|(fragments, _)| fragments.iter().any(|f| line.contains(f)))
        .map(|(_, text)| *text)
}

/// The newest lines of a log, up to a fixed count.
#[derive(Debug, Clone)]
pub struct LogRing {
    lines: VecDeque<String>,
    capacity: usize,
}

impl LogRing {
    pub fn new(capacity: usize) -> Self {
        LogRing {
            lines: VecDeque::with_capacity(capacity.min(1024)),
            capacity,
        }
    }

    pub fn push(&mut self, line: String) {
        if self.lines.len() == self.capacity {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    /// The last `n` lines, oldest first.
    pub fn tail(&self, n: usize) -> impl Iterator<Item = &str> {
        self.lines
            .iter()
            .skip(self.lines.len().saturating_sub(n))
            .map(String::as_str)
    }

    /// Every line, joined with newlines.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for line in &self.lines {
            out.push_str(line);
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ollama_levels() {
        let line = |level: &str| {
            format!(r#"time=2026-12-17T22:25:47.724-06:00 level={level} source=x.go:1 msg="hi""#)
        };
        assert_eq!(severity(&line("ERROR")), Severity::Error);
        assert_eq!(severity(&line("WARN")), Severity::Warning);
        assert_eq!(severity(&line("INFO")), Severity::Normal);
        assert_eq!(severity(&line("DEBUG")), Severity::Normal);
        // The level field wins over words in the message.
        assert_eq!(
            severity(
                r#"time=x level=INFO source=y msg="total unused blobs removed: 0" error=none"#
            ),
            Severity::Normal
        );
    }

    #[test]
    fn judges_llama_cpp_lines_by_wording() {
        assert_eq!(
            severity("common_fit_params: encountered an error while trying to fit params"),
            Severity::Error
        );
        assert_eq!(
            severity("llama_init_from_model: quantized V cache requires flash_attn to be enabled"),
            Severity::Error
        );
        assert_eq!(
            severity("load_backend: loaded ROCm backend"),
            Severity::Normal
        );
        assert_eq!(
            severity("llama_context: warning: something odd"),
            Severity::Warning
        );
    }

    #[test]
    fn explains_known_failures() {
        assert!(
            explain("error loading model: unknown model architecture: 'gemma4'")
                .unwrap()
                .contains("too old")
        );
        assert!(
            explain("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 2048 MiB on device 0: cudaMalloc failed: out of memory")
                .unwrap()
                .contains("memory")
        );
        assert_eq!(explain("load_backend: loaded CPU backend"), None);
    }

    #[test]
    fn ring_keeps_the_newest_lines() {
        let mut ring = LogRing::new(3);
        for i in 0..5 {
            ring.push(i.to_string());
        }
        assert_eq!(ring.len(), 3);
        assert_eq!(ring.text(), "2\n3\n4\n");
        assert_eq!(ring.tail(2).collect::<Vec<_>>(), ["3", "4"]);
        assert_eq!(ring.tail(10).count(), 3);
        ring.clear();
        assert!(ring.is_empty());
    }
}
