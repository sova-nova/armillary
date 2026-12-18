//! Reading a GGUF file's header from the Hub without downloading the file.
//!
//! The header (metadata and tensor list) sits at the start of the file, and
//! the Hub serves byte ranges, so the first few MiB are enough to review a
//! model before fetching gigabytes. The tokenizer makes headers of a few
//! MiB; anything past [`HEADER_MAX`] is refused rather than read.

use std::io::Cursor;

use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::{StatusCode, Url};

use super::{Hub, HubError, RepoFile, RepoId};
use crate::gguf::{GgufError, GgufHeader};

/// The first request reads this much.
pub const HEADER_FIRST_READ: u64 = 4 * 1024 * 1024;

/// The most read before giving up.
pub const HEADER_MAX: u64 = 64 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum HeaderError {
    #[error(transparent)]
    Hub(#[from] HubError),
    #[error("the header is larger than {} MiB, too large to check before downloading", HEADER_MAX >> 20)]
    TooLarge,
    #[error("not a readable GGUF file: {0}")]
    Invalid(GgufError),
}

impl Hub {
    /// Where a file is downloaded from, at a fixed commit.
    ///
    /// `path` must come from the repo's file list (already checked to stay
    /// inside the repo); each part is escaped as a path segment.
    pub fn resolve_url(&self, repo: &RepoId, commit: &str, path: &str) -> Url {
        let mut segments = vec![repo.namespace(), repo.name(), "resolve", commit];
        segments.extend(path.split('/'));
        self.url(&segments)
    }

    /// Reads the GGUF header of a file in a repo, fetching only as much of
    /// the file as the header takes.
    pub async fn read_header(
        &self,
        repo: &RepoId,
        commit: &str,
        file: &RepoFile,
    ) -> Result<GgufHeader, HeaderError> {
        let url = self.resolve_url(repo, commit, &file.path);
        let limit = HEADER_MAX.min(file.size);
        let mut bytes = self
            .fetch_range(&url, 0, HEADER_FIRST_READ.min(limit))
            .await?;
        loop {
            match GgufHeader::read(Cursor::new(&bytes)) {
                Ok(header) => return Ok(header),
                Err(GgufError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    let have = bytes.len() as u64;
                    if have >= file.size {
                        return Err(HeaderError::Invalid(GgufError::Io(e)));
                    }
                    if have >= limit {
                        return Err(HeaderError::TooLarge);
                    }
                    let more = self.fetch_range(&url, have, (have * 2).min(limit)).await?;
                    if more.is_empty() {
                        return Err(HeaderError::Hub(HubError::BadResponse(
                            "the file ended early".into(),
                        )));
                    }
                    bytes.extend_from_slice(&more);
                }
                Err(e) => return Err(HeaderError::Invalid(e)),
            }
        }
    }

    /// Bytes `start..end` of a file. Reads at most `end - start` bytes
    /// whatever the server sends; a server that ignores the range (HTTP 200)
    /// is read from the start and the first `start` bytes are skipped.
    async fn fetch_range(&self, url: &Url, start: u64, end: u64) -> Result<Vec<u8>, HubError> {
        let mut response = self
            .http
            .get(url.clone())
            .header(RANGE, format!("bytes={start}-{}", end.saturating_sub(1)))
            .send()
            .await
            .map_err(|e| HubError::Unreachable(e.to_string()))?;
        let mut skip = match response.status() {
            StatusCode::PARTIAL_CONTENT => {
                let range_start = response
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(content_range_start);
                if range_start != Some(start) {
                    return Err(HubError::BadResponse(
                        "the server sent a different part of the file".into(),
                    ));
                }
                0
            }
            StatusCode::OK => start,
            status => return Err(self.file_error(status, url)),
        };

        let want = (end - start) as usize;
        let mut out = Vec::with_capacity(want.min(HEADER_FIRST_READ as usize));
        while out.len() < want {
            let Some(chunk) = response
                .chunk()
                .await
                .map_err(|e| HubError::Unreachable(e.to_string()))?
            else {
                break;
            };
            let mut chunk = &chunk[..];
            let skipped = (skip as usize).min(chunk.len());
            chunk = &chunk[skipped..];
            skip -= skipped as u64;
            let take = chunk.len().min(want - out.len());
            out.extend_from_slice(&chunk[..take]);
        }
        Ok(out)
    }

    /// The error for a failed file request. Without a login, gated and
    /// private files answer 401 or 403.
    pub(crate) fn file_error(&self, status: StatusCode, url: &Url) -> HubError {
        match status {
            StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => HubError::NeedsLogin,
            StatusCode::NOT_FOUND => HubError::Status {
                status: 404,
                url: super::without_query(url),
            },
            StatusCode::TOO_MANY_REQUESTS => HubError::RateLimited,
            s => HubError::Status {
                status: s.as_u16(),
                url: super::without_query(url),
            },
        }
    }
}

/// The first byte of `Content-Range: bytes <start>-<end>/<size>`.
pub(crate) fn content_range_start(value: &str) -> Option<u64> {
    value
        .strip_prefix("bytes ")?
        .split_once('-')?
        .0
        .trim()
        .parse()
        .ok()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::gguf::tests::Builder;
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

    const COMMIT: &str = "5a3566e716d80f709ed7b79817eaf7733d2a1fce";

    /// Serves `body` honouring `Range: bytes=a-b`, like the Hub's CDN.
    pub(crate) struct Ranged(pub Vec<u8>);

    impl Respond for Ranged {
        fn respond(&self, request: &Request) -> ResponseTemplate {
            let Some(range) = request
                .headers
                .get("range")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("bytes="))
            else {
                return ResponseTemplate::new(200).set_body_bytes(self.0.clone());
            };
            let (a, b) = range.split_once('-').unwrap();
            let a: usize = a.parse().unwrap();
            let b: usize = if b.is_empty() {
                self.0.len() - 1
            } else {
                b.parse::<usize>().unwrap().min(self.0.len() - 1)
            };
            if a >= self.0.len() {
                return ResponseTemplate::new(416);
            }
            ResponseTemplate::new(206)
                .insert_header(
                    "content-range",
                    format!("bytes {a}-{b}/{}", self.0.len()).as_str(),
                )
                .set_body_bytes(self.0[a..=b].to_vec())
        }
    }

    fn repo() -> RepoId {
        RepoId::parse("u/r").unwrap()
    }

    fn file(size: usize) -> RepoFile {
        RepoFile {
            path: "sub dir/m-Q4_K_M.gguf".into(),
            size: size as u64,
            sha256: None,
        }
    }

    async fn hub(server: &MockServer) -> Hub {
        Hub::with_base(Url::parse(&server.uri()).unwrap()).unwrap()
    }

    /// A small model whose header carries a long string, so it is bigger
    /// than the first read.
    fn big_header_model(padding: usize) -> Vec<u8> {
        let mut bytes = Builder::default()
            .str_kv("general.architecture", "llama")
            .str_kv("general.description", &"x".repeat(padding))
            .u32_kv("llama.context_length", 8192)
            .tensor("token_embd.weight", &[64, 32], 0)
            .build();
        bytes.extend(std::iter::repeat_n(0u8, 4096)); // tensor data
        bytes
    }

    #[test]
    fn escapes_path_segments() {
        let hub = Hub::with_base(Url::parse("https://huggingface.co").unwrap()).unwrap();
        let url = hub.resolve_url(&repo(), COMMIT, "BF16/a b#?.gguf");
        assert_eq!(
            url.as_str(),
            format!("https://huggingface.co/u/r/resolve/{COMMIT}/BF16/a%20b%23%3F.gguf")
        );
    }

    #[tokio::test]
    async fn reads_a_header_in_growing_ranges() {
        let server = MockServer::start().await;
        let model = big_header_model(HEADER_FIRST_READ as usize + 100);
        let route = format!("/u/r/resolve/{COMMIT}/sub%20dir/m-Q4_K_M.gguf");
        Mock::given(path(route.as_str()))
            .respond_with(Ranged(model.clone()))
            .mount(&server)
            .await;

        let header = hub(&server)
            .await
            .read_header(&repo(), COMMIT, &file(model.len()))
            .await
            .unwrap();
        assert_eq!(
            header.get("llama.context_length").and_then(|v| v.as_u64()),
            Some(8192)
        );
        let requests = server.received_requests().await.unwrap();
        let ranges: Vec<_> = requests
            .iter()
            .map(|r| r.headers.get("range").unwrap().to_str().unwrap().to_owned())
            .collect();
        let first = HEADER_FIRST_READ;
        // Never past the end of the file.
        let second_end = (2 * first).min(model.len() as u64) - 1;
        assert_eq!(
            ranges,
            [
                format!("bytes=0-{}", first - 1),
                format!("bytes={first}-{second_end}")
            ]
        );
    }

    #[tokio::test]
    async fn stops_at_the_limit() {
        let server = MockServer::start().await;
        // Two 40 MiB strings: a valid header, but larger than we read.
        let forty = "a".repeat(40 << 20);
        let model = Builder::default()
            .str_kv("general.architecture", "llama")
            .str_kv("one", &forty)
            .str_kv("two", &forty)
            .build();
        let size = model.len() + 4096;
        Mock::given(path(
            format!("/u/r/resolve/{COMMIT}/sub%20dir/m-Q4_K_M.gguf").as_str(),
        ))
        .respond_with(Ranged(model))
        .mount(&server)
        .await;

        let err = hub(&server)
            .await
            .read_header(&repo(), COMMIT, &file(size))
            .await
            .unwrap_err();
        assert!(matches!(err, HeaderError::TooLarge), "{err}");
        let fetched: usize = server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| {
                let range = r.headers.get("range").unwrap().to_str().unwrap();
                let (a, b) = range["bytes=".len()..].split_once('-').unwrap();
                b.parse::<usize>().unwrap() + 1 - a.parse::<usize>().unwrap()
            })
            .sum();
        assert_eq!(fetched as u64, HEADER_MAX);
    }

    #[tokio::test]
    async fn copes_with_servers_that_ignore_ranges() {
        let server = MockServer::start().await;
        let model = big_header_model(HEADER_FIRST_READ as usize + 100);
        Mock::given(path(
            format!("/u/r/resolve/{COMMIT}/sub%20dir/m-Q4_K_M.gguf").as_str(),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(model.clone()))
        .mount(&server)
        .await;
        let header = hub(&server)
            .await
            .read_header(&repo(), COMMIT, &file(model.len()))
            .await
            .unwrap();
        assert!(header.get("general.description").is_some());
    }

    #[tokio::test]
    async fn rejects_files_that_are_not_gguf() {
        let server = MockServer::start().await;
        Mock::given(path(
            format!("/u/r/resolve/{COMMIT}/sub%20dir/m-Q4_K_M.gguf").as_str(),
        ))
        .respond_with(Ranged(b"<html>not a model</html>".to_vec()))
        .mount(&server)
        .await;
        let err = hub(&server)
            .await
            .read_header(&repo(), COMMIT, &file(24))
            .await
            .unwrap_err();
        assert!(matches!(err, HeaderError::Invalid(GgufError::BadMagic(_))));
    }

    #[tokio::test]
    async fn gated_files_need_a_login() {
        let server = MockServer::start().await;
        Mock::given(path(
            format!("/u/r/resolve/{COMMIT}/sub%20dir/m-Q4_K_M.gguf").as_str(),
        ))
        .respond_with(ResponseTemplate::new(401))
        .mount(&server)
        .await;
        let err = hub(&server)
            .await
            .read_header(&repo(), COMMIT, &file(100))
            .await
            .unwrap_err();
        assert!(matches!(err, HeaderError::Hub(HubError::NeedsLogin)));
    }

    #[test]
    fn reads_content_range() {
        assert_eq!(content_range_start("bytes 100-199/2489894016"), Some(100));
        assert_eq!(content_range_start("bytes */100"), None);
        assert_eq!(content_range_start("items 1-2/3"), None);
    }
}
