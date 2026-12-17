//! Turns raw GGUF metadata into the facts needed to import a model:
//! what it is, how big it is, and whether it needs special handling.

use std::path::Path;

use crate::gguf::GgufHeader;

/// The facts about a model file that matter for importing it into Ollama.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub architecture: Option<String>,
    pub name: Option<String>,
    /// Size class declared by the file, e.g. "12B".
    pub size_label: Option<String>,
    /// Weights counted from the tensor shapes. This is the real number,
    /// whatever the name or size label claims.
    pub parameter_count: u64,
    /// Quantization from `general.file_type`, e.g. "Q4_K_M".
    pub file_type: Option<FileType>,
    /// Context length the model was trained with (`<arch>.context_length`).
    pub context_length: Option<u64>,
    pub has_chat_template: bool,
    pub split: Option<SplitInfo>,
    /// The file is a multimodal projector (an "mmproj" file), not a
    /// language model. It goes alongside a model, not on its own.
    pub is_projector: bool,
}

/// A part of a model that was split across several files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitInfo {
    /// 1-based index of this part.
    pub part: u64,
    pub total: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileType(pub u32);

impl FileType {
    /// Name of the `llama_ftype` value, as used in GGUF file names.
    /// Values come from `enum llama_ftype` in llama.cpp's `llama.h`.
    pub fn name(self) -> Option<&'static str> {
        Some(match self.0 {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            7 => "Q8_0",
            8 => "Q5_0",
            9 => "Q5_1",
            10 => "Q2_K",
            11 => "Q3_K_S",
            12 => "Q3_K_M",
            13 => "Q3_K_L",
            14 => "Q4_K_S",
            15 => "Q4_K_M",
            16 => "Q5_K_S",
            17 => "Q5_K_M",
            18 => "Q6_K",
            19 => "IQ2_XXS",
            20 => "IQ2_XS",
            21 => "Q2_K_S",
            22 => "IQ3_XS",
            23 => "IQ3_XXS",
            24 => "IQ1_S",
            25 => "IQ4_NL",
            26 => "IQ3_S",
            27 => "IQ3_M",
            28 => "IQ2_S",
            29 => "IQ2_M",
            30 => "IQ4_XS",
            31 => "IQ1_M",
            32 => "BF16",
            36 => "TQ1_0",
            37 => "TQ2_0",
            38 => "MXFP4_MOE",
            39 => "NVFP4",
            40 => "Q1_0",
            41 => "Q2_0",
            42 => "F8_E4M3",
            143 => "PTQ1_0",
            _ => return None,
        })
    }
}

impl std::fmt::Display for FileType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "unknown ({})", self.0),
        }
    }
}

impl ModelInfo {
    /// Interprets a parsed header. `path` is used for hints that only the
    /// file name carries (split part numbers, the "mmproj" prefix).
    pub fn from_header(header: &GgufHeader, path: &Path) -> Self {
        let string = |key: &str| header.get(key).and_then(|v| v.as_str()).map(str::to_owned);
        let uint = |key: &str| header.get(key).and_then(|v| v.as_u64());

        let architecture = string("general.architecture");
        let context_length = architecture
            .as_deref()
            .and_then(|arch| uint(&format!("{arch}.context_length")));

        // llama.cpp's gguf-split tool writes these keys into every part.
        // They are not in the GGUF spec, so the file name is a fallback.
        let split = match (uint("split.no"), uint("split.count")) {
            (Some(no), Some(count)) if count > 1 => Some(SplitInfo {
                part: no + 1,
                total: count,
            }),
            _ => split_from_file_name(path),
        };

        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let is_projector = architecture.as_deref() == Some("clip")
            || file_name.to_ascii_lowercase().starts_with("mmproj");

        ModelInfo {
            name: string("general.name"),
            size_label: string("general.size_label"),
            parameter_count: header.parameter_count(),
            file_type: uint("general.file_type")
                .and_then(|v| u32::try_from(v).ok())
                .map(FileType),
            context_length,
            has_chat_template: header.get("tokenizer.chat_template").is_some(),
            split,
            is_projector,
            architecture,
        }
    }
}

/// Parses the `-00001-of-00003.gguf` suffix used for split models.
fn split_from_file_name(path: &Path) -> Option<SplitInfo> {
    let stem = path.file_stem()?.to_str()?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (_, part) = rest.rsplit_once('-')?;
    let is_number = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !is_number(part) || !is_number(total) {
        return None;
    }
    let total: u64 = total.parse().ok()?;
    (total > 1).then_some(SplitInfo {
        part: part.parse().ok()?,
        total,
    })
}

/// Formats a parameter count the way model names do: 12.2B, 350M.
pub fn format_parameter_count(n: u64) -> String {
    let n = n as f64;
    if n >= 1e9 {
        format!("{:.1}B", n / 1e9)
    } else if n >= 1e6 {
        format!("{:.0}M", n / 1e6)
    } else {
        format!("{:.0}K", n / 1e3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::tests::Builder;

    fn info(bytes: Vec<u8>, file: &str) -> ModelInfo {
        let header = GgufHeader::read(bytes.as_slice()).unwrap();
        ModelInfo::from_header(&header, Path::new(file))
    }

    #[test]
    fn reads_core_fields() {
        let bytes = Builder::default()
            .str_kv("general.architecture", "gemma4")
            .str_kv("general.name", "Gemma4 Coder")
            .str_kv("general.size_label", "12B")
            .u32_kv("general.file_type", 15)
            .u32_kv("gemma4.context_length", 131072)
            .str_kv("tokenizer.chat_template", "{{ messages }}")
            .tensor("w", &[1000, 1000], 12)
            .build();
        let i = info(bytes, "model.gguf");

        assert_eq!(i.architecture.as_deref(), Some("gemma4"));
        assert_eq!(i.name.as_deref(), Some("Gemma4 Coder"));
        assert_eq!(i.size_label.as_deref(), Some("12B"));
        assert_eq!(i.file_type.and_then(FileType::name), Some("Q4_K_M"));
        assert_eq!(i.context_length, Some(131072));
        assert!(i.has_chat_template);
        assert_eq!(i.parameter_count, 1_000_000);
        assert_eq!(i.split, None);
        assert!(!i.is_projector);
    }

    #[test]
    fn missing_fields_are_none() {
        let i = info(Builder::default().build(), "x.gguf");
        assert_eq!(i.architecture, None);
        assert_eq!(i.context_length, None);
        assert!(!i.has_chat_template);
    }

    #[test]
    fn split_from_metadata() {
        let bytes = Builder::default()
            .raw_kv("split.no", 2, &1u16.to_le_bytes())
            .raw_kv("split.count", 2, &3u16.to_le_bytes())
            .build();
        assert_eq!(
            info(bytes, "model.gguf").split,
            Some(SplitInfo { part: 2, total: 3 })
        );
    }

    #[test]
    fn split_from_file_name_only() {
        let i = info(
            Builder::default().build(),
            "Big-Model-Q4_K_M-00002-of-00004.gguf",
        );
        assert_eq!(i.split, Some(SplitInfo { part: 2, total: 4 }));
        assert_eq!(
            info(Builder::default().build(), "model-of-x.gguf").split,
            None
        );
    }

    #[test]
    fn detects_projector() {
        let clip = Builder::default()
            .str_kv("general.architecture", "clip")
            .build();
        assert!(info(clip, "whatever.gguf").is_projector);
        assert!(info(Builder::default().build(), "mmproj-model-f16.gguf").is_projector);
    }

    #[test]
    fn unknown_file_type_displays_number() {
        assert_eq!(FileType(15).to_string(), "Q4_K_M");
        assert_eq!(FileType(999).to_string(), "unknown (999)");
    }

    #[test]
    fn formats_parameter_counts() {
        assert_eq!(format_parameter_count(12_187_000_000), "12.2B");
        assert_eq!(format_parameter_count(137_000_000), "137M");
    }
}
