//! Downloading model files from the Hub: resumable, and verified against
//! the SHA-256 the Hub publishes for each file.
//!
//! A file is written to `<name>.part` next to where it belongs. The `.part`
//! file carries what it is a part of (repo, commit, path, SHA-256, size)
//! in an extended attribute, so a later run can resume it with a Range
//! request, and can tell when the file changed on the Hub meanwhile. The
//! bytes are hashed as they arrive; a finished file whose hash doesn't
//! match is deleted. A verified file gets its digest stamped on it
//! ([`blob::stamp_digest`]), so importing it skips hashing it again.
//!
//! Dropping the future returned by [`download`] cancels it at any point;
//! the `.part` file stays for next time.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;

use reqwest::StatusCode;
use reqwest::header::{CONTENT_RANGE, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use super::remote::content_range_start;
use super::{Hub, HubError, RepoFile, RepoId};
use crate::blob::{self, BlobDigest};
use crate::display;

/// Where a partial download records what it is.
const STATE_XATTR: &str = "user.armillary.download";
const PART_SUFFIX: &str = ".part";

/// A connection that delivers nothing for this long is given up on.
const STALL_TIMEOUT: Duration = Duration::from_secs(60);
/// No limit on the whole transfer beyond the stall check.
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Progress is reported every this many bytes.
const REPORT_EVERY: u64 = 4 * 1024 * 1024;
const READ_CHUNK: usize = 4 * 1024 * 1024;

/// Repos are laid out at most this deep under the download folder
/// (`<user>/<repo>/<folders...>/<file>`); deeper is not searched.
const MAX_SCAN_DEPTH: usize = 8;

/// Files to download from one repo at one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Download {
    pub repo: RepoId,
    pub commit: String,
    /// The quant's files (shards in order), then any projector.
    pub files: Vec<RepoFile>,
    /// The download folder, e.g. `~/Models`. Files go to
    /// `<root>/<user>/<repo>/<path in the repo>`.
    pub root: PathBuf,
}

impl Download {
    /// `<root>/<user>/<repo>`.
    pub fn folder(&self) -> PathBuf {
        repo_folder(&self.root, &self.repo)
    }

    /// Where a file ends up. Paths in [`super::Catalog`] are already
    /// checked to stay inside the repo.
    pub fn target(&self, file: &RepoFile) -> PathBuf {
        let mut path = self.folder();
        path.extend(file.path.split('/'));
        path
    }

    /// Bytes still to fetch: finished files count nothing, partial ones
    /// only what is missing.
    pub fn remaining(&self) -> u64 {
        self.files
            .iter()
            .map(|file| {
                let target = self.target(file);
                let expected = file.sha256.as_deref().and_then(BlobDigest::from_hex);
                if expected.is_some() && blob::stamped_digest(&target) == expected {
                    return 0;
                }
                let part = part_path(&target);
                match (read_state(&part), fs::metadata(&part)) {
                    (Some(state), Ok(meta))
                        if state.sha256 == file.sha256.as_deref().unwrap_or("")
                            && meta.len() <= file.size =>
                    {
                        file.size - meta.len()
                    }
                    _ => file.size,
                }
            })
            .sum()
    }

    /// Free space where the files go (the nearest folder that exists).
    pub fn free_space(&self) -> Option<u64> {
        let folder = self.folder();
        let existing = folder.ancestors().find(|p| p.is_dir())?;
        blob::free_space(existing)
    }
}

fn repo_folder(root: &Path, repo: &RepoId) -> PathBuf {
    root.join(repo.namespace()).join(repo.name())
}

/// `model.gguf` → `model.gguf.part`.
fn part_path(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_owned();
    name.push(PART_SUFFIX);
    target.with_file_name(name)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// Reading back bytes already on disk to check them: a partial
    /// download being resumed, or a file that is already there.
    Checking { file: String, done: u64, total: u64 },
    Downloading {
        file: String,
        done: u64,
        total: u64,
        /// Over all files of the download, including bytes already there.
        all_done: u64,
        all_total: u64,
    },
    /// The file is in place and matches its checksum.
    Finished { file: String, path: PathBuf },
}

#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    #[error(transparent)]
    Hub(#[from] HubError),
    #[error("cannot write {path}: {source}")]
    Io { path: String, source: io::Error },
    #[error("Hugging Face publishes no checksum for {0}, so it cannot be verified")]
    NoChecksum(String),
    #[error(
        "{file} changed on Hugging Face since this download started; discard the partial file and start again"
    )]
    Changed { file: String, part: PathBuf },
    #[error("{0} did not match its checksum, so the download was deleted; try again")]
    Mismatch(String),
    #[error("a different file is already at {0}; move it away or choose another folder")]
    Occupied(String),
    #[error(
        "not enough disk space: {:.1} GiB still to download, {:.1} GiB free in {dir}",
        *needed as f64 / GIB, *free as f64 / GIB
    )]
    NoSpace { needed: u64, free: u64, dir: String },
    #[error("the download stalled (nothing arrived for a minute); run it again to resume")]
    Stalled,
}

const GIB: f64 = (1u64 << 30) as f64;

fn io_error(path: &Path) -> impl Fn(io::Error) -> DownloadError + '_ {
    move |source| DownloadError::Io {
        path: display::path(path),
        source,
    }
}

/// What a `.part` file is a part of.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PartState {
    repo: String,
    commit: String,
    path: String,
    sha256: String,
    size: u64,
}

fn read_state(part: &Path) -> Option<PartState> {
    serde_json::from_slice(&blob::get_xattr(part, STATE_XATTR)?).ok()
}

/// Downloads every file of `job` that isn't there yet, and returns where
/// they are, in the same order.
pub async fn download(
    hub: &Hub,
    job: &Download,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<Vec<PathBuf>, DownloadError> {
    if let Some(file) = job.files.iter().find(|f| f.sha256.is_none()) {
        return Err(DownloadError::NoChecksum(file.path.clone()));
    }
    let needed = job.remaining();
    if let Some(free) = job.free_space()
        && needed > free
    {
        return Err(DownloadError::NoSpace {
            needed,
            free,
            dir: display::path(&job.folder()),
        });
    }

    let mut progress = Progress {
        all_done: 0,
        all_total: job.files.iter().map(|f| f.size).sum(),
    };
    let mut paths = Vec::new();
    for file in &job.files {
        paths.push(fetch_file(hub, job, file, &mut progress, report).await?);
    }
    Ok(paths)
}

struct Progress {
    all_done: u64,
    all_total: u64,
}

async fn fetch_file(
    hub: &Hub,
    job: &Download,
    file: &RepoFile,
    progress: &mut Progress,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<PathBuf, DownloadError> {
    let sha256 = file.sha256.clone().unwrap_or_default();
    let expected = BlobDigest::from_hex(&sha256)
        .ok_or_else(|| DownloadError::NoChecksum(file.path.clone()))?;
    let target = job.target(file);
    let finished = |progress: &mut Progress, path: &Path| {
        progress.all_done += file.size;
        report(Event::Finished {
            file: file.path.clone(),
            path: path.to_owned(),
        });
    };

    // Already there: from an earlier download, or put there by hand.
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.is_file() && blob::stamped_digest(&target).as_ref() == Some(&expected) {
            finished(progress, &target);
            return Ok(target);
        }
        if meta.is_file() && meta.len() == file.size {
            let hasher = hash_prefix(&target, file.size, &file.path, report).await?;
            if hex(hasher) == expected.hex() {
                let _ = blob::stamp_digest(&target, &expected);
                finished(progress, &target);
                return Ok(target);
            }
        }
        return Err(DownloadError::Occupied(display::path(&target)));
    }

    let part = part_path(&target);
    let folder = part.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(folder).map_err(io_error(folder))?;

    // Resume what an earlier run left, if it is the same file.
    let state = PartState {
        repo: job.repo.to_string(),
        commit: job.commit.clone(),
        path: file.path.clone(),
        sha256: sha256.clone(),
        size: file.size,
    };
    let mut have = 0;
    let mut hasher = Sha256::new();
    if let Ok(meta) = fs::symlink_metadata(&part) {
        if !meta.is_file() {
            return Err(DownloadError::Occupied(display::path(&part)));
        }
        match read_state(&part) {
            Some(old) if old.sha256 != sha256 => {
                return Err(DownloadError::Changed {
                    file: file.path.clone(),
                    part,
                });
            }
            Some(_) if meta.len() <= file.size => {
                hasher = hash_prefix(&part, meta.len(), &file.path, report).await?;
                have = meta.len();
            }
            // Of unknown origin, or longer than the file: start over.
            _ => {}
        }
    }

    let mut out = tokio::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&part)
        .await
        .map_err(io_error(&part))?;
    out.set_len(have).await.map_err(io_error(&part))?;
    // Without attribute support the download still works; it just can't
    // be resumed.
    let _ = blob::set_xattr(
        &part,
        STATE_XATTR,
        &serde_json::to_vec(&state).unwrap_or_default(),
    );

    if have < file.size {
        let url = hub.resolve_url(&job.repo, &job.commit, &file.path);
        let mut request = hub.http.get(url.clone()).timeout(DOWNLOAD_TIMEOUT);
        if have > 0 {
            request = request.header(RANGE, format!("bytes={have}-"));
        }
        let mut response = tokio::time::timeout(STALL_TIMEOUT, request.send())
            .await
            .map_err(|_| DownloadError::Stalled)?
            .map_err(|e| HubError::Unreachable(e.to_string()))?;
        match response.status() {
            StatusCode::PARTIAL_CONTENT if have > 0 => {
                let start = response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(content_range_start);
                if start != Some(have) {
                    return Err(HubError::BadResponse(
                        "the server resumed from a different place".into(),
                    )
                    .into());
                }
            }
            StatusCode::OK => {
                // The whole file is coming: start the part over.
                if have > 0 {
                    out.set_len(0).await.map_err(io_error(&part))?;
                    have = 0;
                    hasher = Sha256::new();
                }
            }
            status => return Err(hub.file_error(status, &url).into()),
        }

        progress.all_done += have;
        let mut reported = have;
        loop {
            let chunk = tokio::time::timeout(STALL_TIMEOUT, response.chunk())
                .await
                .map_err(|_| DownloadError::Stalled)?
                .map_err(|e| HubError::Unreachable(e.to_string()))?;
            let Some(chunk) = chunk else { break };
            if have + chunk.len() as u64 > file.size {
                return Err(HubError::BadResponse(format!(
                    "{} is longer than the Hub's file list says",
                    file.path
                ))
                .into());
            }
            hasher.update(&chunk);
            out.write_all(&chunk).await.map_err(io_error(&part))?;
            have += chunk.len() as u64;
            progress.all_done += chunk.len() as u64;
            if have - reported >= REPORT_EVERY || have == file.size {
                reported = have;
                report(Event::Downloading {
                    file: file.path.clone(),
                    done: have,
                    total: file.size,
                    all_done: progress.all_done,
                    all_total: progress.all_total,
                });
            }
        }
        // Undo this file's share; `finished` adds the whole file below.
        progress.all_done -= have;
    }
    out.flush().await.map_err(io_error(&part))?;
    out.sync_all().await.map_err(io_error(&part))?;
    drop(out);

    if have < file.size {
        return Err(HubError::Unreachable(
            "the connection closed before the file was complete; run it again to resume".into(),
        )
        .into());
    }
    if hex(hasher) != expected.hex() {
        let _ = fs::remove_file(&part);
        return Err(DownloadError::Mismatch(file.path.clone()));
    }
    fs::rename(&part, &target).map_err(io_error(&target))?;
    let _ = blob::stamp_digest(&target, &expected);
    finished(progress, &target);
    Ok(target)
}

fn hex(hasher: Sha256) -> String {
    hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Hashes the first `len` bytes of a file on a blocking thread, reporting
/// [`Event::Checking`]. Stops when the download is dropped.
async fn hash_prefix(
    path: &Path,
    len: u64,
    name: &str,
    report: &(dyn Fn(Event) + Send + Sync),
) -> Result<Sha256, DownloadError> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let owned = path.to_owned();
    let task = tokio::task::spawn_blocking(move || -> io::Result<Sha256> {
        let mut file = fs::File::open(&owned)?.take(len);
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; READ_CHUNK];
        let mut done = 0u64;
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            done += n as u64;
            if tx.send(done).is_err() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
            }
        }
        if done != len {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
        }
        Ok(hasher)
    });
    let mut last = None;
    while let Some(done) = rx.recv().await {
        let percent = (done * 100).checked_div(len).unwrap_or(100);
        if last != Some(percent) {
            last = Some(percent);
            report(Event::Checking {
                file: name.to_owned(),
                done,
                total: len,
            });
        }
    }
    task.await
        .map_err(|e| io_error(path)(io::Error::other(e)))?
        .map_err(io_error(path))
}

/// A download that was stopped before it finished.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unfinished {
    pub repo: RepoId,
    pub commit: String,
    /// The file's path in the repo.
    pub path: String,
    pub sha256: String,
    pub size: u64,
    /// Bytes already downloaded.
    pub done: u64,
    /// The `.part` file.
    pub part: PathBuf,
}

/// Unfinished downloads under the download folder. Only `.part` files
/// whose record matches where they are count, so a stray file can't
/// pose as a download of something else.
pub fn unfinished(root: &Path) -> Vec<Unfinished> {
    let mut found = Vec::new();
    scan(root, root, 0, &mut found);
    found.sort_by(|a, b| a.part.cmp(&b.part));
    found
}

fn scan(root: &Path, dir: &Path, depth: usize, found: &mut Vec<Unfinished>) {
    if depth > MAX_SCAN_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            scan(root, &path, depth + 1, found);
        } else if kind.is_file()
            && path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(PART_SUFFIX))
            && let Some(item) = unfinished_at(root, &path)
        {
            found.push(item);
        }
    }
}

fn unfinished_at(root: &Path, part: &Path) -> Option<Unfinished> {
    let state = read_state(part)?;
    let repo = RepoId::parse(&state.repo)?;
    let file = RepoFile {
        path: state.path.clone(),
        size: state.size,
        sha256: Some(state.sha256.clone()),
    };
    let job = Download {
        repo: repo.clone(),
        commit: state.commit.clone(),
        files: vec![],
        root: root.to_owned(),
    };
    if !super::catalog::usable_path(&state.path) || part_path(&job.target(&file)) != part {
        return None;
    }
    Some(Unfinished {
        repo,
        commit: state.commit,
        path: state.path,
        sha256: state.sha256,
        size: state.size,
        done: fs::metadata(part).ok()?.len().min(state.size),
        part: part.to_owned(),
    })
}

/// Deletes an unfinished download.
pub fn discard(item: &Unfinished) -> io::Result<()> {
    fs::remove_file(&item.part)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::huggingface::remote::tests::Ranged;
    use reqwest::Url;
    use std::sync::Mutex;
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const COMMIT: &str = "5a3566e716d80f709ed7b79817eaf7733d2a1fce";

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("armillary-dl-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        hex(h)
    }

    fn body(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 7 % 251) as u8).collect()
    }

    fn job(root: &Path, files: Vec<RepoFile>) -> Download {
        Download {
            repo: RepoId::parse("u/r").unwrap(),
            commit: COMMIT.into(),
            files,
            root: root.to_owned(),
        }
    }

    fn file(path: &str, bytes: &[u8]) -> RepoFile {
        RepoFile {
            path: path.into(),
            size: bytes.len() as u64,
            sha256: Some(sha(bytes)),
        }
    }

    async fn serve(server: &MockServer, path_in_repo: &str, bytes: Vec<u8>) {
        Mock::given(path(
            format!("/u/r/resolve/{COMMIT}/{path_in_repo}").as_str(),
        ))
        .respond_with(Ranged(bytes))
        .mount(server)
        .await;
    }

    async fn hub(server: &MockServer) -> Hub {
        Hub::with_base(Url::parse(&server.uri()).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn downloads_verifies_and_stamps() {
        let root = temp_root("plain");
        let server = MockServer::start().await;
        let model = body(10 << 20);
        let proj = body(1000);
        serve(&server, "BF16/m-00001-of-00001.gguf", model.clone()).await;
        serve(&server, "mmproj-F16.gguf", proj.clone()).await;
        let job = job(
            &root,
            vec![
                file("BF16/m-00001-of-00001.gguf", &model),
                file("mmproj-F16.gguf", &proj),
            ],
        );
        assert_eq!(job.remaining(), (model.len() + proj.len()) as u64);

        let events = Mutex::new(Vec::new());
        let paths = download(&hub(&server).await, &job, &|e| {
            events.lock().unwrap().push(e)
        })
        .await
        .unwrap();
        assert_eq!(paths[0], root.join("u/r/BF16/m-00001-of-00001.gguf"));
        assert_eq!(fs::read(&paths[0]).unwrap(), model);
        assert_eq!(fs::read(&paths[1]).unwrap(), proj);
        assert!(!part_path(&paths[0]).exists());
        assert_eq!(job.remaining(), 0);

        let events = events.into_inner().unwrap();
        let last_progress = events
            .iter()
            .rev()
            .find_map(|e| match e {
                Event::Downloading {
                    all_done,
                    all_total,
                    ..
                } => Some((*all_done, *all_total)),
                _ => None,
            })
            .unwrap();
        assert_eq!(last_progress.0, last_progress.1);
        assert!(matches!(events.last(), Some(Event::Finished { .. })));

        // A second run finds both files done, without downloading.
        let before = server.received_requests().await.unwrap().len();
        download(&hub(&server).await, &job, &|_| {}).await.unwrap();
        assert_eq!(server.received_requests().await.unwrap().len(), before);
        // Import can reuse the digest, if the filesystem keeps attributes.
        if blob::stamped_digest(&paths[0]).is_some() {
            assert_eq!(blob::stamped_digest(&paths[0]).unwrap().hex(), sha(&model));
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn resumes_where_it_stopped() {
        let root = temp_root("resume");
        let server = MockServer::start().await;
        let model = body(3 << 20);
        serve(&server, "m-Q4_K_M.gguf", model.clone()).await;
        let job = job(&root, vec![file("m-Q4_K_M.gguf", &model)]);

        // An earlier run got the first megabyte.
        let target = job.target(&job.files[0]);
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        let part = part_path(&target);
        fs::write(&part, &model[..1 << 20]).unwrap();
        let state = PartState {
            repo: "u/r".into(),
            commit: COMMIT.into(),
            path: "m-Q4_K_M.gguf".into(),
            sha256: sha(&model),
            size: model.len() as u64,
        };
        if blob::set_xattr(&part, STATE_XATTR, &serde_json::to_vec(&state).unwrap()).is_err() {
            eprintln!("skipping: no user xattrs");
            return;
        }
        assert_eq!(job.remaining(), (2 << 20) as u64);
        let listed = unfinished(&root);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].done, 1 << 20);
        assert_eq!(listed[0].path, "m-Q4_K_M.gguf");

        download(&hub(&server).await, &job, &|_| {}).await.unwrap();
        assert_eq!(fs::read(&target).unwrap(), model);
        let requests = server.received_requests().await.unwrap();
        assert_eq!(
            requests[0].headers.get("range").unwrap().to_str().unwrap(),
            format!("bytes={}-", 1 << 20)
        );
        assert!(unfinished(&root).is_empty());
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn refuses_to_resume_a_changed_file() {
        let root = temp_root("changed");
        let server = MockServer::start().await;
        let model = body(1000);
        let job = job(&root, vec![file("m.gguf", &model)]);
        let part = part_path(&job.target(&job.files[0]));
        fs::create_dir_all(part.parent().unwrap()).unwrap();
        fs::write(&part, b"old bytes").unwrap();
        let state = PartState {
            repo: "u/r".into(),
            commit: "0".repeat(40),
            path: "m.gguf".into(),
            sha256: sha(b"the old version"),
            size: 1000,
        };
        if blob::set_xattr(&part, STATE_XATTR, &serde_json::to_vec(&state).unwrap()).is_err() {
            return;
        }
        let err = download(&hub(&server).await, &job, &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, DownloadError::Changed { .. }), "{err}");
        // Discarding it lets the download start over.
        discard(&unfinished(&root)[0]).unwrap();
        serve(&server, "m.gguf", model.clone()).await;
        download(&hub(&server).await, &job, &|_| {}).await.unwrap();
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn deletes_a_download_that_fails_its_checksum() {
        let root = temp_root("mismatch");
        let server = MockServer::start().await;
        let model = body(1000);
        let mut tampered = model.clone();
        tampered[500] ^= 1;
        serve(&server, "m.gguf", tampered).await;
        let job = job(&root, vec![file("m.gguf", &model)]);
        let err = download(&hub(&server).await, &job, &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, DownloadError::Mismatch(_)), "{err}");
        let target = job.target(&job.files[0]);
        assert!(!target.exists());
        assert!(!part_path(&target).exists());
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn stops_a_server_that_sends_too_much() {
        let root = temp_root("too-much");
        let server = MockServer::start().await;
        let model = body(1000);
        Mock::given(path(format!("/u/r/resolve/{COMMIT}/m.gguf").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(body(5000)))
            .mount(&server)
            .await;
        let job = job(&root, vec![file("m.gguf", &model)]);
        let err = download(&hub(&server).await, &job, &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, DownloadError::Hub(HubError::BadResponse(_))));
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn keeps_files_it_did_not_write() {
        let root = temp_root("occupied");
        let server = MockServer::start().await;
        let model = body(1000);
        let job = job(&root, vec![file("m.gguf", &model)]);
        let target = job.target(&job.files[0]);
        fs::create_dir_all(target.parent().unwrap()).unwrap();

        // Something else with that name stays untouched.
        fs::write(&target, b"my own notes").unwrap();
        let err = download(&hub(&server).await, &job, &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, DownloadError::Occupied(_)));
        assert_eq!(fs::read(&target).unwrap(), b"my own notes");

        // The right file put there by hand is checked and accepted.
        fs::write(&target, &model).unwrap();
        download(&hub(&server).await, &job, &|_| {}).await.unwrap();
        assert!(server.received_requests().await.unwrap().is_empty());
        fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn checks_space_and_checksums_first() {
        let root = temp_root("checks");
        let server = MockServer::start().await;
        let mut huge = file("m.gguf", b"x");
        huge.size = u64::MAX / 2;
        let err = download(
            &hub(&server).await,
            &job(&root, vec![huge.clone()]),
            &|_| {},
        )
        .await
        .unwrap_err();
        assert!(matches!(err, DownloadError::NoSpace { .. }), "{err}");

        huge.sha256 = None;
        let err = download(&hub(&server).await, &job(&root, vec![huge]), &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(err, DownloadError::NoChecksum(_)));
        assert!(server.received_requests().await.unwrap().is_empty());
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn ignores_part_files_that_pose_as_others() {
        let root = temp_root("pose");
        let dir = root.join("u/r");
        fs::create_dir_all(&dir).unwrap();
        let part = dir.join("elsewhere.gguf.part");
        fs::write(&part, b"x").unwrap();
        let state = PartState {
            repo: "u/r".into(),
            commit: COMMIT.into(),
            path: "m.gguf".into(),
            sha256: "0".repeat(64),
            size: 10,
        };
        if blob::set_xattr(&part, STATE_XATTR, &serde_json::to_vec(&state).unwrap()).is_err() {
            return;
        }
        assert!(unfinished(&root).is_empty());
        fs::remove_dir_all(&root).unwrap();
    }
}
