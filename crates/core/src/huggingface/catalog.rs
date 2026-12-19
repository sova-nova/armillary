//! Sorting a repo's files into what Ollama can import: model quants
//! (split ones grouped into a single entry) and vision projectors.
//!
//! GGUF repos also hold files Ollama doesn't use, such as MTP draft heads
//! (`mtp-*.gguf`) and importance matrices; those are left out. This is
//! decided from file names; reading a file's header later confirms it.

use std::collections::{BTreeMap, HashMap};

use crate::estimate::{self, Fit};
use crate::import::plan::split_shard_suffix;

/// Memory a model needs beyond its weights at a small default context
/// (KV cache and compute buffers), for the rough fit shown per quant
/// before its header has been read.
pub const CONTEXT_ALLOWANCE: u64 = 1 << 30;

/// Where a quant of this size would land, roughly: its file size plus
/// [`CONTEXT_ALLOWANCE`], against free GPU memory and RAM.
pub fn rough_fit(size: u64, gpu_free: u64, ram_free: u64) -> Fit {
    estimate::fit(size.saturating_add(CONTEXT_ALLOWANCE), gpu_free, ram_free)
}

/// A file in a repo, as the Hub lists it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// Path inside the repo, `/`-separated (e.g. `BF16/model-00001-of-00002.gguf`).
    pub path: String,
    pub size: u64,
    /// The SHA-256 of the content (lower-case hex), from the Hub's LFS record.
    pub sha256: Option<String>,
}

impl RepoFile {
    fn file_name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

/// One quantization of the model: a single file, or every shard in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quant {
    /// Short name such as `Q4_K_M` or `UD-IQ2_XXS`; unique in the catalog.
    pub label: String,
    pub files: Vec<RepoFile>,
}

impl Quant {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

/// A vision projector (`mmproj*.gguf`), needed for image input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Projector {
    /// Its precision, such as `F16`; unique in the catalog.
    pub label: String,
    pub file: RepoFile,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Catalog {
    /// Smallest first.
    pub quants: Vec<Quant>,
    /// Smallest first.
    pub projectors: Vec<Projector>,
}

impl Catalog {
    pub fn from_files(files: &[RepoFile]) -> Self {
        let mut singles = Vec::new();
        let mut projectors = Vec::new();
        // (folder, prefix, total) -> shards by part number
        let mut split: BTreeMap<(String, String, u32), BTreeMap<u32, RepoFile>> = BTreeMap::new();

        for file in files.iter().filter(|f| usable_path(&f.path)) {
            let name = file.file_name();
            let lower = name.to_ascii_lowercase();
            let Some(stem) = lower
                .strip_suffix(".gguf")
                .map(|_| &name[..name.len() - ".gguf".len()])
            else {
                continue;
            };
            if lower.contains("mmproj") {
                projectors.push(file.clone());
                continue;
            }
            if !is_model_file(&file.path) {
                continue;
            }
            match split_shard_suffix(stem).filter(|(_, _, total)| *total > 1) {
                Some((prefix, part, total)) => {
                    let folder = file.path[..file.path.len() - name.len()].to_owned();
                    split
                        .entry((folder, prefix.to_owned(), total))
                        .or_default()
                        .insert(part, file.clone());
                }
                None => singles.push(vec![file.clone()]),
            }
        }

        // A split model is only offered when every shard is there.
        let groups = singles.into_iter().chain(
            split
                .into_iter()
                .filter(|((_, _, total), parts)| {
                    parts.len() == *total as usize && parts.keys().copied().eq(1..=*total)
                })
                .map(|(_, parts)| parts.into_values().collect()),
        );

        let mut quants: Vec<Quant> = unique_labels(groups.map(|files: Vec<RepoFile>| {
            let label = quant_label(model_stem(&files[0]));
            (label, files)
        }))
        .into_iter()
        .map(|(label, files)| Quant { label, files })
        .collect();
        quants.sort_by(|a, b| a.size().cmp(&b.size()).then(a.label.cmp(&b.label)));

        let mut projectors: Vec<Projector> = unique_labels(projectors.into_iter().map(|file| {
            let stem = model_stem(&file);
            // `mmproj-F16`, `mmproj-model-f16`, `gemma-3-mmproj-bf16`...
            let label = quant_token(stem).unwrap_or_else(|| stem.to_owned());
            (label, vec![file])
        }))
        .into_iter()
        .map(|(label, mut files)| Projector {
            label,
            file: files.remove(0),
        })
        .collect();
        projectors.sort_by(|a, b| a.file.size.cmp(&b.file.size).then(a.label.cmp(&b.label)));

        Catalog { quants, projectors }
    }

    /// The projector to offer first: F16 (llama.cpp's usual choice), else
    /// BF16, else the smallest.
    pub fn default_projector(&self) -> Option<&Projector> {
        ["F16", "BF16"]
            .iter()
            .find_map(|want| self.projectors.iter().find(|p| p.label == *want))
            .or_else(|| self.projectors.first())
    }

    /// The quant to offer first: the largest that fits on the GPU, with
    /// Q4_K_M (what most people run) chosen among quants of about that
    /// size. Unquantized files (F16, BF16, F32) are never picked: a
    /// quantized one is nearly as good and much faster. Nothing larger
    /// than the repo's Q8_0 either: quants above it (such as Unsloth's
    /// UD-Q8_K_XL) cost memory and speed for a difference hard to notice.
    /// When nothing fits on the GPU: Q4_K_M, or else the smallest quant.
    pub fn recommended(&self, gpu_free: u64, ram_free: u64) -> Option<&Quant> {
        let quantized = || self.quants.iter().filter(|q| !is_unquantized(&q.label));
        let cap = self
            .quants
            .iter()
            .find(|q| q.label.eq_ignore_ascii_case("Q8_0"))
            .map_or(u64::MAX, Quant::size);
        let on_gpu: Vec<&Quant> = quantized()
            .filter(|q| q.size() <= cap)
            .filter(|q| rough_fit(q.size(), gpu_free, ram_free) == Fit::Gpu)
            .collect();
        if let Some(largest) = on_gpu.iter().map(|q| q.size()).max() {
            let near: Vec<&&Quant> = on_gpu
                .iter()
                .filter(|q| q.size() as f64 >= largest as f64 * 0.95)
                .collect();
            return near
                .iter()
                .find(|q| q.label.to_ascii_uppercase().ends_with("Q4_K_M"))
                .or_else(|| near.iter().max_by_key(|q| q.size()))
                .map(|q| **q);
        }
        quantized()
            .find(|q| q.label.to_ascii_uppercase().ends_with("Q4_K_M"))
            .or_else(|| quantized().next())
            .or_else(|| self.quants.first())
    }

    /// Finds a quant by label, ignoring case (`q4_k_m` finds `Q4_K_M`).
    pub fn quant(&self, label: &str) -> Option<&Quant> {
        self.quants
            .iter()
            .find(|q| q.label.eq_ignore_ascii_case(label))
    }
}

/// Paths from the Hub become paths on disk later: refuse anything that
/// could point outside the download folder.
pub(crate) fn usable_path(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.contains('\\')
        && !path.contains('\0')
        && path
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
}

/// Leaves out GGUF files that are not a model Ollama would import.
fn is_model_file(path: &str) -> bool {
    path.split('/').all(|part| {
        let part = part.to_ascii_lowercase();
        !(part == "mtp" || part.starts_with("mtp-") || part.contains("imatrix"))
    })
}

/// The file name without `.gguf` and without a shard suffix.
fn model_stem(file: &RepoFile) -> &str {
    let name = file.file_name();
    let stem = &name[..name.len().saturating_sub(".gguf".len())];
    split_shard_suffix(stem).map_or(stem, |(prefix, _, _)| prefix)
}

/// The quantization named in a file stem, e.g. `Q4_K_M` in
/// `gemma-3-4b-it-Q4_K_M`, keeping Unsloth's `UD-` prefix. Falls back to
/// the whole stem.
fn quant_label(stem: &str) -> String {
    quant_token(stem).unwrap_or_else(|| stem.to_owned())
}

fn quant_token(stem: &str) -> Option<String> {
    let tokens: Vec<&str> = stem.split(['-', '.']).collect();
    let index = tokens.iter().rposition(|t| is_quant(t))?;
    let token = tokens[index].to_ascii_uppercase();
    match index.checked_sub(1).map(|i| tokens[i]) {
        Some(prev) if prev.eq_ignore_ascii_case("ud") => Some(format!("UD-{token}")),
        _ => Some(token),
    }
}

fn is_unquantized(label: &str) -> bool {
    matches!(
        label.to_ascii_uppercase().trim_start_matches("UD-"),
        "F16" | "BF16" | "F32" | "F64" | "FP16" | "FP32"
    )
}

fn is_quant(token: &str) -> bool {
    let t = token.to_ascii_uppercase();
    let digit_after = |prefix: &str| {
        t.strip_prefix(prefix)
            .and_then(|rest| rest.bytes().next())
            .is_some_and(|b| b.is_ascii_digit())
    };
    digit_after("Q")
        || digit_after("IQ")
        || digit_after("TQ")
        || matches!(t.as_str(), "F16" | "BF16" | "F32" | "F64" | "FP16" | "FP32")
        || t.starts_with("MXFP4")
        || t.starts_with("NVFP4")
}

/// Keeps labels unique: entries whose labels collide are named by their
/// path instead (e.g. two Q4_K_M files of different fine-tunes).
fn unique_labels(
    entries: impl Iterator<Item = (String, Vec<RepoFile>)>,
) -> Vec<(String, Vec<RepoFile>)> {
    let entries: Vec<_> = entries.collect();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (label, _) in &entries {
        *counts.entry(label.to_ascii_uppercase()).or_default() += 1;
    }
    entries
        .into_iter()
        .map(|(label, files)| {
            if counts[&label.to_ascii_uppercase()] > 1 {
                let path = &files[0].path;
                let folder = &path[..path.len() - files[0].file_name().len()];
                (format!("{folder}{}", model_stem(&files[0])), files)
            } else {
                (label, files)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64) -> RepoFile {
        RepoFile {
            path: path.to_owned(),
            size,
            sha256: None,
        }
    }

    fn labels(catalog: &Catalog) -> Vec<&str> {
        catalog.quants.iter().map(|q| q.label.as_str()).collect()
    }

    /// The layout of unsloth/gemma-4-26B-A4B-it-GGUF as listed in December 2026.
    fn unsloth_layout() -> Vec<RepoFile> {
        vec![
            file(".gitattributes", 4448),
            file(
                "BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf",
                49_923_215_552,
            ),
            file(
                "BF16/gemma-4-26B-A4B-it-BF16-00002-of-00002.gguf",
                581_922_272,
            ),
            file("MTP/README.md", 2175),
            file("MTP/mtp-gemma-4-26B-A4B-it-F16.gguf", 855_228_576),
            file("README.md", 28516),
            file("gemma-4-26B-A4B-it-MXFP4_MOE.gguf", 16_551_048_928),
            file("gemma-4-26B-A4B-it-Q8_0.gguf", 26_859_861_728),
            file("gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf", 9_922_480_608),
            file("gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", 16_947_541_728),
            file("imatrix_unsloth.gguf_file", 56_941_536),
            file("imatrix_unsloth.gguf", 56_941_536),
            file("mmproj-BF16.gguf", 1_194_828_256),
            file("mmproj-F16.gguf", 1_193_058_784),
            file("mmproj-F32.gguf", 2_291_200_480),
            file("mtp-gemma-4-26B-A4B-it.gguf", 461_766_816),
        ]
    }

    #[test]
    fn keeps_only_what_ollama_imports() {
        let catalog = Catalog::from_files(&unsloth_layout());
        assert_eq!(
            labels(&catalog),
            ["UD-IQ2_XXS", "MXFP4_MOE", "UD-Q4_K_M", "Q8_0", "BF16"]
        );
        let projectors: Vec<_> = catalog.projectors.iter().map(|p| &p.label).collect();
        assert_eq!(projectors, ["F16", "BF16", "F32"]);
    }

    #[test]
    fn groups_shards_in_order() {
        let catalog = Catalog::from_files(&unsloth_layout());
        let bf16 = catalog.quant("bf16").unwrap();
        assert_eq!(bf16.files.len(), 2);
        assert!(bf16.files[0].path.ends_with("00001-of-00002.gguf"));
        assert_eq!(bf16.size(), 49_923_215_552 + 581_922_272);
    }

    #[test]
    fn drops_incomplete_split_models() {
        let catalog = Catalog::from_files(&[
            file("m-Q8_0-00001-of-00003.gguf", 10),
            file("m-Q8_0-00003-of-00003.gguf", 10),
            file("m-Q4_K_M.gguf", 10),
        ]);
        assert_eq!(labels(&catalog), ["Q4_K_M"]);
    }

    #[test]
    fn prefers_f16_projector() {
        let catalog = Catalog::from_files(&unsloth_layout());
        assert_eq!(catalog.default_projector().unwrap().label, "F16");

        let only_q8 = Catalog::from_files(&[file("mmproj-model-q8_0.gguf", 1)]);
        assert_eq!(only_q8.default_projector().unwrap().label, "Q8_0");
        assert_eq!(Catalog::default().default_projector(), None);
    }

    #[test]
    fn colliding_labels_fall_back_to_paths() {
        let catalog = Catalog::from_files(&[
            file("Base-7B-Q4_K_M.gguf", 1),
            file("Base-7B-Instruct-Q4_K_M.gguf", 2),
            file("Base-7B-Q8_0.gguf", 3),
        ]);
        assert_eq!(
            labels(&catalog),
            ["Base-7B-Q4_K_M", "Base-7B-Instruct-Q4_K_M", "Q8_0"]
        );
    }

    #[test]
    fn recommends_the_largest_quant_that_fits() {
        const GIB: u64 = 1 << 30;
        let catalog = Catalog::from_files(&[
            file("m-Q2_K.gguf", 3 * GIB),
            file("m-Q4_K_S.gguf", 5 * GIB),
            file("m-Q4_K_M.gguf", 5 * GIB + GIB / 10),
            file("m-Q5_K_M.gguf", 5 * GIB + GIB / 5),
            file("m-Q8_0.gguf", 8 * GIB),
            file("m-BF16.gguf", 14 * GIB),
        ]);
        let pick = |gpu| catalog.recommended(gpu, 32 * GIB).unwrap().label.as_str();
        // 12 GiB card: Q8_0 fits with room for the context; BF16 is never picked.
        assert_eq!(pick(12 * GIB), "Q8_0");
        assert_eq!(pick(40 * GIB), "Q8_0");
        // 8 GiB: Q5_K_M is largest, but Q4_K_M is within 5% of it.
        assert_eq!(pick(8 * GIB), "Q4_K_M");
        // Nothing fits on a 2 GiB card: Q4_K_M, partly on the CPU.
        assert_eq!(pick(2 * GIB), "Q4_K_M");
        assert_eq!(rough_fit(5 * GIB, 8 * GIB, 0), Fit::Gpu);
        assert_eq!(rough_fit(8 * GIB, 8 * GIB, 32 * GIB), Fit::Spills(2 * GIB));
        assert_eq!(rough_fit(80 * GIB, 8 * GIB, 32 * GIB), Fit::DoesNotFit);

        // Above Q8_0 is never offered, though it fits.
        let unsloth = Catalog::from_files(&[
            file("m-Q4_K_M.gguf", GIB / 4),
            file("m-Q8_0.gguf", GIB / 3),
            file("m-UD-Q8_K_XL.gguf", GIB / 2),
        ]);
        assert_eq!(
            unsloth.recommended(12 * GIB, 32 * GIB).unwrap().label,
            "Q8_0"
        );

        let unquantized_only = Catalog::from_files(&[file("m-F16.gguf", GIB)]);
        assert_eq!(
            unquantized_only.recommended(12 * GIB, 0).unwrap().label,
            "F16"
        );
    }

    #[test]
    fn names_without_a_quant_keep_their_stem() {
        let catalog = Catalog::from_files(&[file("ggml-model.gguf", 1)]);
        assert_eq!(labels(&catalog), ["ggml-model"]);
    }

    #[test]
    fn refuses_paths_that_escape_the_folder() {
        let catalog = Catalog::from_files(&[
            file("../evil-Q4_K_M.gguf", 1),
            file("/abs-Q4_K_M.gguf", 1),
            file("a//b-Q4_K_M.gguf", 1),
            file("a\\b-Q4_K_M.gguf", 1),
            file("ok/./x-Q4_K_M.gguf", 1),
        ]);
        assert!(catalog.quants.is_empty());
    }
}
