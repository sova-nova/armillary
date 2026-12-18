//! `import`: bring a GGUF file into Ollama.
//!
//! [`plan`] reads the files and the server and decides everything without
//! changing anything, which is all `--dry-run` needs. [`execute`] carries the
//! plan out and reports progress through [`Event`]s, so the CLI and a future
//! GUI can each display it their own way.

pub mod plan;

use std::fs::File;
use std::io::BufReader;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::arch_support::{self, ArchSupport};
use crate::blob::{self, BlobDigest, Placement, ReflinkSupport};
use crate::display;
use crate::doctor::{self, Facts, Level, ServerOwner, ServerStatus, StoreRole};
use crate::gguf::GgufHeader;
use crate::model_info::ModelInfo;
use crate::ollama::{Client, CreateRequest, OllamaError};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default)]
pub struct ImportOptions {
    pub name: Option<String>,
    pub mmproj: Option<PathBuf>,
    /// Allow hardlinks when reflinks are not available (`--link`).
    pub allow_hardlink: bool,
    /// Replace an existing model with the same name.
    pub force: bool,
    /// Load the model once after creating it.
    pub verify: bool,
}

#[derive(Debug, Clone)]
pub struct ImportPlan {
    pub name: String,
    pub info: ModelInfo,
    /// The first shard's metadata, keyed as `/api/show` reports it, for
    /// estimating memory before the model exists.
    pub metadata: Map<String, Value>,
    pub files: Vec<PlannedFile>,
    pub modelfile: String,
    pub server_version: Option<String>,
    pub architecture_support: ArchSupport,
    /// Where files can be placed directly (ADR 0003), if anywhere.
    pub local_blobs: Option<PathBuf>,
    /// Bytes that may be copied, and free bytes where they would go.
    pub space: Option<(u64, u64)>,
    /// A model with this name exists already. It is a blocker unless the
    /// options say to replace it.
    pub name_taken: bool,
    /// A vision projector (mmproj) next to the model that wasn't chosen.
    pub projector_nearby: Option<PathBuf>,
    /// Problems that stop the import.
    pub blockers: Vec<String>,
    /// Problems worth confirming before going ahead.
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PlannedFile {
    pub path: PathBuf,
    /// The name the server records, which for shards must stay unchanged.
    pub file_name: String,
    pub size: u64,
    pub is_projector: bool,
    pub method: Method,
}

/// How a file is expected to reach the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Reflink,
    /// XFS: reflink if the filesystem was made with it, upload otherwise.
    ReflinkOrUpload,
    Hardlink,
    Upload,
}

impl Method {
    pub fn describe(self) -> &'static str {
        match self {
            Method::Reflink => {
                "reflink into your store, or reuse it if already there (no extra space)"
            }
            Method::ReflinkOrUpload => {
                "reflink if the filesystem allows, otherwise upload (copy); reused if already there"
            }
            Method::Hardlink => {
                "hardlink into your store, or reuse it if already there (no extra space)"
            }
            Method::Upload => "upload to the server (full copy), unless it already has this file",
        }
    }

    fn may_copy(self) -> bool {
        matches!(self, Method::Upload | Method::ReflinkOrUpload)
    }
}

/// Works out the whole import without changing anything.
pub async fn plan(
    path: &Path,
    options: &ImportOptions,
    client: &Client,
) -> Result<ImportPlan, String> {
    let mut blockers = Vec::new();
    let mut warnings = Vec::new();
    let mut notes = Vec::new();

    // The model files. Metadata lives in the first shard.
    let set = plan::model_files(path);
    if !set.missing.is_empty() {
        blockers.push(format!(
            "Shards of this split model are missing: {}",
            set.missing.join(", ")
        ));
    }
    let first = set
        .files
        .first()
        .cloned()
        .unwrap_or_else(|| path.to_path_buf());
    let (info, metadata) = read_header(&first)?;
    if info.is_projector {
        blockers.push(
            "This file is a vision projector (mmproj), not a model. Import the model file, and add this one to it as its projector"
                .into(),
        );
    }
    warnings.extend(template_warning(&info));
    if set.files.len() > 1 {
        notes.push(format!(
            "Split model: importing all {} shards",
            set.files.len()
        ));
    }

    let mut files = Vec::new();
    for shard in &set.files {
        files.push(planned_file(shard, false)?);
    }

    // The projector, if any.
    let mut projector_nearby = None;
    match &options.mmproj {
        Some(projector) => {
            if !read_info(projector)?.is_projector {
                blockers.push(format!(
                    "{} is not a vision projector (mmproj) file",
                    display::path(projector)
                ));
            }
            files.push(planned_file(projector, true)?);
        }
        None => {
            // Each front end says how to add it.
            projector_nearby = plan::projector_next_to(path).filter(|_| !info.is_projector);
        }
    }

    let name = match &options.name {
        Some(name) => plan::normalize_name(name)?,
        None => plan::suggest_name(&first, &info),
    };

    // The server, exactly as `doctor` sees it.
    let facts = doctor::probe(client).await;
    for finding in doctor::diagnose(&facts) {
        let text = match &finding.fix {
            Some(fix) => format!("{} ({fix})", finding.message),
            None => finding.message,
        };
        match finding.level {
            Level::Fail => blockers.push(text),
            Level::Warn => warnings.push(text),
            Level::Ok | Level::Info => {}
        }
    }
    let mut name_taken = false;
    let server_version = match &facts.server {
        ServerStatus::Answering {
            version, models, ..
        } => {
            if models.iter().any(|m| m.name.eq_ignore_ascii_case(&name)) {
                name_taken = true;
                if options.force {
                    notes.push(format!("{name} already exists and will be replaced"));
                } else {
                    blockers.push(format!(
                        "A model named {name} already exists. Choose another name, or replace it"
                    ));
                }
            }
            Some(version.clone())
        }
        _ => None,
    };

    let (architecture_support, warning) =
        architecture_check(&info, &facts, server_version.as_deref());
    warnings.extend(warning);

    // Placement and disk space.
    let local_blobs = writable_local_blobs(&facts);
    for file in &mut files {
        file.method = choose_method(&file.path, local_blobs.as_deref(), options.allow_hardlink);
    }
    let needed: u64 = files
        .iter()
        .filter(|f| f.method.may_copy())
        .map(|f| f.size)
        .sum();
    let store_dir = facts
        .stores
        .iter()
        .find(|s| s.is(StoreRole::Answering))
        .map(|s| s.path.clone());
    let space = store_dir
        .as_deref()
        .and_then(blob::free_space)
        .map(|free| (needed, free));
    match space {
        Some((needed, free)) if needed > free => blockers.push(format!(
            "Not enough disk space: the import may copy {:.1} GiB, but only {:.1} GiB is free in {}",
            gib(needed),
            gib(free),
            display::path(store_dir.as_deref().unwrap_or(Path::new("?")))
        )),
        None if needed > 0 => notes.push(format!(
            "Could not check free space where the server stores models; the import copies {:.1} GiB",
            gib(needed)
        )),
        _ => {}
    }

    let shard_paths: Vec<PathBuf> = files
        .iter()
        .filter(|f| !f.is_projector)
        .map(|f| f.path.clone())
        .collect();
    let projector = files
        .iter()
        .find(|f| f.is_projector)
        .map(|f| f.path.as_path());
    let modelfile = plan::render_modelfile(&name, &shard_paths, projector);

    Ok(ImportPlan {
        name,
        info,
        metadata,
        files,
        modelfile,
        server_version,
        architecture_support,
        local_blobs,
        space,
        name_taken,
        projector_nearby,
        blockers,
        warnings,
        notes,
    })
}

/// What can be known about a model file before it is on disk: its
/// metadata and whether the running Ollama knows its architecture. Used
/// to review a file on Hugging Face from its header alone.
#[derive(Debug, Clone)]
pub struct HeaderReview {
    pub info: ModelInfo,
    /// Keyed as `/api/show` reports it, for estimating memory.
    pub metadata: Map<String, Value>,
    pub server_version: Option<String>,
    pub architecture_support: ArchSupport,
    /// Reasons this file is the wrong one to download.
    pub blockers: Vec<String>,
    pub warnings: Vec<String>,
    pub notes: Vec<String>,
}

/// Reviews a GGUF header with the same checks as [`plan`]. `file_name` is
/// the file's name, for the hints only it carries (shard numbers).
pub async fn review_header(header: &GgufHeader, file_name: &str, client: &Client) -> HeaderReview {
    let info = ModelInfo::from_header(header, Path::new(file_name));
    let mut blockers = Vec::new();
    let mut notes = Vec::new();
    if info.is_projector {
        blockers.push("This file is a vision projector (mmproj), not a model".to_owned());
    }
    let mut warnings = template_warning(&info).into_iter().collect::<Vec<_>>();

    let facts = doctor::probe(client).await;
    let server_version = match &facts.server {
        ServerStatus::Answering { version, .. } => Some(version.clone()),
        _ => None,
    };
    let (architecture_support, warning) =
        architecture_check(&info, &facts, server_version.as_deref());
    warnings.extend(warning);
    if server_version.is_none() {
        notes.push(
            "Start the Ollama server to check whether your Ollama can run this architecture".into(),
        );
    }
    HeaderReview {
        info,
        metadata: header.model_info(),
        server_version,
        architecture_support,
        blockers,
        warnings,
        notes,
    }
}

fn template_warning(info: &ModelInfo) -> Option<String> {
    (!info.has_chat_template && !info.is_projector).then(|| {
        "No chat template is embedded, so Ollama will treat this as a plain text-completion model and chat \
         will not work properly. Look for a GGUF of the same model that includes one"
            .to_owned()
    })
}

/// Architecture support, checked against the binary the server runs, and
/// the warning to give when that Ollama most likely can't run the model.
fn architecture_check(
    info: &ModelInfo,
    facts: &Facts,
    server_version: Option<&str>,
) -> (ArchSupport, Option<String>) {
    let support = match (&info.architecture, ollama_binary(facts)) {
        (Some(arch), Some(binary)) => arch_support::check(arch, &binary),
        _ => ArchSupport::Unknown,
    };
    let warning = match (&support, &info.architecture) {
        (ArchSupport::NotMentioned { .. }, Some(arch)) => {
            let version = server_version.unwrap_or("installed");
            Some(format!(
                "Ollama {version} does not mention the `{arch}` architecture anywhere, so it most likely cannot run \
                 this model yet. Update Ollama first (re-run the install script, then restart `ollama serve`)"
            ))
        }
        _ => None,
    };
    (support, warning)
}

fn read_info(path: &Path) -> Result<ModelInfo, String> {
    read_header(path).map(|(info, _)| info)
}

fn read_header(path: &Path) -> Result<(ModelInfo, Map<String, Value>), String> {
    let file = File::open(path).map_err(|e| format!("cannot open {}: {e}", display::path(path)))?;
    let header = GgufHeader::read(BufReader::new(file))
        .map_err(|e| format!("cannot read {}: {e}", display::path(path)))?;
    Ok((ModelInfo::from_header(&header, path), header.model_info()))
}

fn planned_file(path: &Path, is_projector: bool) -> Result<PlannedFile, String> {
    let meta =
        std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", display::path(path)))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| format!("{} has no usable file name", display::path(path)))?
        .to_owned();
    Ok(PlannedFile {
        path: path.to_path_buf(),
        file_name,
        size: meta.len(),
        is_projector,
        method: Method::Upload,
    })
}

/// The `ollama` binary the answering server runs, when we can see it, or
/// else the one on PATH.
fn ollama_binary(facts: &Facts) -> Option<PathBuf> {
    if let ServerOwner::You { pid: Some(pid) } = facts.owner
        && let Ok(exe) = std::fs::read_link(format!("/proc/{pid}/exe"))
    {
        return Some(exe);
    }
    facts.binaries.first().map(|b| b.path.clone())
}

/// The answering server's `blobs/` directory, if it is your own server, we
/// know its store for certain, and you can write there (ADR 0003).
fn writable_local_blobs(facts: &Facts) -> Option<PathBuf> {
    if !matches!(facts.owner, ServerOwner::You { .. }) {
        return None;
    }
    let store = facts
        .stores
        .iter()
        .find(|s| s.is(StoreRole::Answering) && !s.guessed)?;
    let blobs = blob::blobs_dir(&store.path);
    (blobs.is_dir() && blob::is_writable(&blobs)).then_some(blobs)
}

fn choose_method(file: &Path, blobs: Option<&Path>, allow_hardlink: bool) -> Method {
    let Some(blobs) = blobs else {
        return Method::Upload;
    };
    let same_fs = match (std::fs::metadata(file), std::fs::metadata(blobs)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev(),
        _ => false,
    };
    if !same_fs {
        return Method::Upload;
    }
    match blob::reflink_support(blobs) {
        ReflinkSupport::Yes => Method::Reflink,
        ReflinkSupport::Probably => Method::ReflinkOrUpload,
        ReflinkSupport::No if allow_hardlink => Method::Hardlink,
        ReflinkSupport::No => Method::Upload,
    }
}

/// Progress reported while importing.
#[derive(Debug, Clone)]
pub enum Event {
    Hashing {
        file: String,
        done: u64,
        total: u64,
    },
    Placed {
        file: String,
        how: Done,
    },
    /// Copying a file to the server, starting at `done` 0.
    Uploading {
        file: String,
        done: u64,
        total: u64,
    },
    Creating(String),
    Verifying,
}

/// How a file actually reached the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Done {
    Reflinked,
    Hardlinked,
    Uploaded,
    /// The server already had this exact file.
    AlreadyThere,
}

#[derive(Debug, Clone)]
pub struct ImportOutcome {
    pub placed: Vec<(String, Done)>,
    pub copied_bytes: u64,
    pub verification: Verification,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verification {
    Loaded,
    Skipped,
    /// The model was created but failed to load; holds an explanation.
    Failed(String),
}

/// Carries out a plan. Call only when the plan has no blockers.
///
/// Dropping the returned future cancels the import, which is safe until
/// [`Event::Creating`] is reported: hashing stops at its next chunk, an
/// upload is cut off (the server drops the partial file), and nothing is
/// recorded as a model. A file already reflinked or hardlinked into the
/// store stays there unused, costing no space, and Ollama prunes it the
/// next time it starts.
pub async fn execute(
    plan: &ImportPlan,
    options: &ImportOptions,
    client: &Client,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<ImportOutcome, String> {
    let mut placed = Vec::new();
    let mut copied_bytes = 0;
    let mut files_map = Vec::new();

    for file in &plan.files {
        let digest = hash(file, report).await?;
        let how = put_on_server(file, &digest, plan, options, client, report).await?;
        if how == Done::Uploaded {
            copied_bytes += file.size;
        }
        report(Event::Placed {
            file: file.file_name.clone(),
            how,
        });
        placed.push((file.file_name.clone(), how));
        files_map.push((file.file_name.clone(), digest.to_string()));
    }

    let request = CreateRequest {
        model: plan.name.clone(),
        files: files_map,
        ..CreateRequest::default()
    };
    client
        .create(&request, |status| {
            report(Event::Creating(status.to_owned()))
        })
        .await
        .map_err(|e| format!("creating {} failed: {e}", plan.name))?;

    let verification = if options.verify {
        report(Event::Verifying);
        match client.load_and_unload(&plan.name).await {
            Ok(()) => Verification::Loaded,
            Err(e) => Verification::Failed(explain_load_failure(&e, plan)),
        }
    } else {
        Verification::Skipped
    };

    Ok(ImportOutcome {
        placed,
        copied_bytes,
        verification,
    })
}

/// Hashes on a blocking thread: it is CPU and disk work that would
/// otherwise stall the async runtime for many seconds. A digest verified
/// by the download ([`blob::stamp_digest`]) is used instead when the file
/// is still the same one.
async fn hash(
    file: &PlannedFile,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<BlobDigest, String> {
    // Verified while downloading, and the file is unchanged since.
    let path = file.path.clone();
    let stamped = {
        let path = path.clone();
        tokio::task::spawn_blocking(move || blob::stamped_digest(&path))
            .await
            .ok()
            .flatten()
    };
    if let Some(digest) = stamped {
        report(Event::Hashing {
            file: file.file_name.clone(),
            done: file.size,
            total: file.size,
        });
        return Ok(digest);
    }

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let task = tokio::task::spawn_blocking(move || {
        // Once the import is dropped (cancelled), nobody receives, and
        // hashing stops at the next chunk.
        blob::sha256_file(&path, |done| tx.send(done).is_ok())
    });
    let mut last_percent = None;
    while let Some(done) = rx.recv().await {
        let percent = (done * 100).checked_div(file.size).unwrap_or(100);
        if last_percent != Some(percent) {
            last_percent = Some(percent);
            report(Event::Hashing {
                file: file.file_name.clone(),
                done,
                total: file.size,
            });
        }
    }
    task.await
        .map_err(|e| format!("hashing {} stopped: {e}", file.file_name))?
        .map_err(|e| format!("cannot read {}: {e}", display::path(&file.path)))
}

async fn put_on_server(
    file: &PlannedFile,
    digest: &BlobDigest,
    plan: &ImportPlan,
    options: &ImportOptions,
    client: &Client,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<Done, String> {
    let digest_text = digest.to_string();

    if let Some(blobs) = &plan.local_blobs
        && file.method != Method::Upload
    {
        // Any failure here falls through to a normal upload (ADR 0003).
        if let Ok(Some(placement)) =
            blob::place_in_store(&file.path, blobs, digest, options.allow_hardlink)
        {
            if client.blob_exists(&digest_text).await.unwrap_or(false) {
                return Ok(match placement {
                    Placement::Reflink => Done::Reflinked,
                    Placement::Hardlink => Done::Hardlinked,
                    Placement::AlreadyPresent => Done::AlreadyThere,
                });
            }
            // The server does not see our store: undo, then upload.
            if placement != Placement::AlreadyPresent {
                let _ = blob::remove_placed(blobs, digest);
            }
        }
    }

    if client
        .blob_exists(&digest_text)
        .await
        .map_err(|e| e.to_string())?
    {
        return Ok(Done::AlreadyThere);
    }
    report(Event::Uploading {
        file: file.file_name.clone(),
        done: 0,
        total: file.size,
    });
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let upload = client.upload_blob(&digest_text, &file.path, move |done| {
        let _ = tx.send(done);
    });
    tokio::pin!(upload);
    let mut last_percent = 0;
    let result = loop {
        tokio::select! {
            result = &mut upload => break result,
            Some(done) = rx.recv() => {
                let percent = (done * 100).checked_div(file.size).unwrap_or(100);
                if percent != last_percent {
                    last_percent = percent;
                    report(Event::Uploading {
                        file: file.file_name.clone(),
                        done,
                        total: file.size,
                    });
                }
            }
        }
    };
    result.map_err(|e| format!("uploading {} failed: {e}", file.file_name))?;
    Ok(Done::Uploaded)
}

/// Turns Ollama's load error, often a bare "unable to load model", into
/// something actionable.
fn explain_load_failure(error: &OllamaError, plan: &ImportPlan) -> String {
    let raw = error.to_string();
    let arch = plan.info.architecture.as_deref().unwrap_or("unknown");
    let version = plan.server_version.as_deref().unwrap_or("this version");
    let lower = raw.to_ascii_lowercase();
    if lower.contains("unknown model architecture") || lower.contains("unsupported") {
        return format!(
            "Ollama {version} does not support the `{arch}` architecture. Update Ollama. ({raw})"
        );
    }
    if matches!(plan.architecture_support, ArchSupport::NotMentioned { .. }) {
        return format!(
            "The model was created but does not load. Ollama {version} does not mention the `{arch}` architecture, \
             so it most likely needs a newer Ollama. Update Ollama, then try `ollama run {}`. ({raw})",
            plan.name
        );
    }
    format!(
        "The model was created but does not load: {raw}. The server log says why: stop the server and run \
         `OLLAMA_DEBUG=1 ollama serve`, then `ollama run {}` again",
        plan.name
    )
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_with(arch_support: ArchSupport) -> ImportPlan {
        ImportPlan {
            name: "gemma4-12b:q4_k_m".into(),
            info: ModelInfo {
                architecture: Some("gemma4".into()),
                name: None,
                size_label: None,
                parameter_count: 0,
                file_type: None,
                context_length: None,
                has_chat_template: true,
                split: None,
                is_projector: false,
            },
            metadata: Map::new(),
            files: vec![],
            modelfile: String::new(),
            server_version: Some("0.12.10".into()),
            architecture_support: arch_support,
            local_blobs: None,
            space: None,
            name_taken: false,
            projector_nearby: None,
            blockers: vec![],
            warnings: vec![],
            notes: vec![],
        }
    }

    fn api_error(message: &str) -> OllamaError {
        OllamaError::Api {
            status: 500,
            message: message.into(),
        }
    }

    #[test]
    fn explains_unknown_architecture() {
        let msg = explain_load_failure(
            &api_error("unknown model architecture: 'gemma4'"),
            &plan_with(ArchSupport::Unknown),
        );
        assert!(msg.starts_with(
            "Ollama 0.12.10 does not support the `gemma4` architecture. Update Ollama."
        ));
    }

    #[test]
    fn bare_500_plus_missing_name_points_to_update() {
        // Problem #3 in CLAUDE.md: the 500 says nothing useful by itself.
        let plan = plan_with(ArchSupport::NotMentioned { searched: vec![] });
        let msg =
            explain_load_failure(&api_error("unable to load model: /blobs/sha256-abc"), &plan);
        assert!(msg.contains("most likely needs a newer Ollama"));
        assert!(msg.contains("ollama run gemma4-12b:q4_k_m"));
    }

    #[test]
    fn other_failures_point_to_the_server_log() {
        let msg = explain_load_failure(
            &api_error("out of memory"),
            &plan_with(ArchSupport::Mentioned),
        );
        assert!(msg.contains("OLLAMA_DEBUG=1 ollama serve"));
    }

    #[test]
    fn only_uploads_count_against_disk_space() {
        assert!(Method::Upload.may_copy() && Method::ReflinkOrUpload.may_copy());
        assert!(!Method::Reflink.may_copy() && !Method::Hardlink.may_copy());
    }
}
