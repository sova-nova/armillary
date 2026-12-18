//! Finding GGUF models on Hugging Face.
//!
//! Only public repos, without a login: nothing is sent but the request
//! itself and a `armillary/<version>` User-Agent. This module knows
//! nothing about Ollama; downloaded files go through the normal import.
//!
//! Endpoints (checked against the live Hub in December 2026):
//! - `GET /api/models?search=&filter=gguf&sort=downloads`: search, paged
//!   by a cursor in the `Link: <...>; rel="next"` header;
//! - `GET /api/models/<repo>?expand=sha&expand=gated`: the current commit;
//! - `GET /api/models/<repo>/tree/<commit>?recursive=true`: the files, with
//!   sizes and, for LFS files, the SHA-256 as `lfs.oid`.
//!
//! Without a login the Hub answers 401 both for a repo that does not
//! exist and for a private one, so both are reported as "not found".

pub mod catalog;
pub mod download;
pub mod query;
pub mod remote;
pub mod settings;

use std::time::Duration;

use reqwest::{StatusCode, Url};
use serde::Deserialize;

pub use catalog::{Catalog, Projector, Quant, RepoFile};
pub use query::{Query, RepoId};

pub const HUB_URL: &str = "https://huggingface.co";

/// Results per search page.
pub const SEARCH_PAGE: u32 = 30;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// API answers are JSON from a remote server: read at most this much.
/// A file listing of a large repo is a few hundred KB.
const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// The Hub lists up to 1000 files per page; repos with more than this many
/// pages are not GGUF repos anyone would download from.
const MAX_TREE_PAGES: usize = 20;

const USER_AGENT: &str = concat!("armillary/", env!("CARGO_PKG_VERSION"));

#[derive(Debug, thiserror::Error)]
pub enum HubError {
    #[error("cannot reach Hugging Face ({0})")]
    Unreachable(String),
    #[error("Hugging Face has no public model {0} (the name may be wrong, or the repo private)")]
    NotFound(String),
    #[error("this file needs a Hugging Face login (the repo is gated or private)")]
    NeedsLogin,
    #[error("Hugging Face is limiting requests from this address; try again in a few minutes")]
    RateLimited,
    #[error("Hugging Face answered HTTP {status} for {url}")]
    Status { status: u16, url: String },
    #[error("unexpected answer from Hugging Face ({0})")]
    BadResponse(String),
}

/// A repo in the search results.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoSummary {
    pub id: RepoId,
    pub downloads: u64,
    pub likes: u64,
    /// ISO 8601, as the Hub sends it (`2026-12-09T11:43:14.000Z`).
    pub last_modified: String,
    /// Downloading needs a login and an accepted license.
    pub gated: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SearchPage {
    pub repos: Vec<RepoSummary>,
    /// Pass to [`Hub::search`] for the next page.
    pub next: Option<String>,
}

/// A repo's files at one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repo {
    pub id: RepoId,
    /// The commit the file list belongs to. Downloads use it, so a repo
    /// that changes meanwhile can't mix files from two versions.
    pub commit: String,
    pub gated: bool,
    pub files: Vec<RepoFile>,
}

impl Repo {
    pub fn catalog(&self) -> Catalog {
        Catalog::from_files(&self.files)
    }
}

/// Cheap to clone: clones share one connection pool.
#[derive(Clone)]
pub struct Hub {
    base: Url,
    http: reqwest::Client,
}

impl Hub {
    pub fn new() -> Result<Self, HubError> {
        Self::with_base(Url::parse(HUB_URL).expect("valid URL"))
    }

    /// A client for another address, such as a test server.
    pub fn with_base(base: Url) -> Result<Self, HubError> {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(REQUEST_TIMEOUT)
            .connect_timeout(CONNECT_TIMEOUT)
            .build()
            .map_err(|e| HubError::Unreachable(e.to_string()))?;
        Ok(Hub { base, http })
    }

    /// The repo's page on the Hub, for "View on Hugging Face".
    pub fn repo_page(&self, id: &RepoId) -> Url {
        self.url(&[id.namespace(), id.name()])
    }

    /// GGUF repos matching `text`, most downloaded first. An empty `text`
    /// lists the most downloaded GGUF repos. `cursor` is a previous page's
    /// [`SearchPage::next`].
    pub async fn search(&self, text: &str, cursor: Option<&str>) -> Result<SearchPage, HubError> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Entry {
            id: String,
            #[serde(default)]
            downloads: u64,
            #[serde(default)]
            likes: u64,
            #[serde(default)]
            last_modified: String,
            #[serde(default)]
            gated: Gated,
        }

        let mut url = self.url(&["api", "models"]);
        {
            let mut q = url.query_pairs_mut();
            if !text.trim().is_empty() {
                q.append_pair("search", text.trim());
            }
            q.append_pair("filter", "gguf")
                .append_pair("sort", "downloads")
                .append_pair("direction", "-1")
                .append_pair("limit", &SEARCH_PAGE.to_string());
            for field in ["downloads", "likes", "lastModified", "gated"] {
                q.append_pair("expand", field);
            }
            if let Some(cursor) = cursor {
                q.append_pair("cursor", cursor);
            }
        }
        let (entries, next): (Vec<Entry>, _) = self.get_json(url, None).await?;
        let repos = entries
            .into_iter()
            // The search only returns valid ids; skip anything odd.
            .filter_map(|e| {
                Some(RepoSummary {
                    id: RepoId::parse(&e.id)?,
                    downloads: e.downloads,
                    likes: e.likes,
                    last_modified: e.last_modified,
                    gated: e.gated.0,
                })
            })
            .collect();
        Ok(SearchPage { repos, next })
    }

    /// The repo's current commit and all its files.
    pub async fn repo(&self, id: &RepoId) -> Result<Repo, HubError> {
        #[derive(Deserialize)]
        struct Info {
            sha: String,
            #[serde(default)]
            gated: Gated,
        }
        #[derive(Deserialize)]
        struct Entry {
            #[serde(rename = "type")]
            kind: String,
            path: String,
            #[serde(default)]
            size: u64,
            lfs: Option<Lfs>,
        }
        #[derive(Deserialize)]
        struct Lfs {
            oid: String,
        }

        let mut url = self.url(&["api", "models", id.namespace(), id.name()]);
        url.query_pairs_mut()
            .append_pair("expand", "sha")
            .append_pair("expand", "gated");
        let (info, _): (Info, _) = self.get_json(url, Some(id)).await?;
        if !is_hex(&info.sha, 40) {
            return Err(HubError::BadResponse(format!(
                "commit {:?} is not a commit id",
                info.sha
            )));
        }

        let mut files = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..MAX_TREE_PAGES {
            let mut url = self.url(&[
                "api",
                "models",
                id.namespace(),
                id.name(),
                "tree",
                &info.sha,
            ]);
            {
                let mut q = url.query_pairs_mut();
                q.append_pair("recursive", "true");
                if let Some(cursor) = &cursor {
                    q.append_pair("cursor", cursor);
                }
            }
            let (entries, next): (Vec<Entry>, _) = self.get_json(url, Some(id)).await?;
            files.extend(entries.into_iter().filter(|e| e.kind == "file").map(|e| {
                RepoFile {
                    sha256: e
                        .lfs
                        .map(|l| l.oid.to_ascii_lowercase())
                        .filter(|oid| is_hex(oid, 64)),
                    path: e.path,
                    size: e.size,
                }
            }));
            match next {
                Some(next) => cursor = Some(next),
                None => {
                    return Ok(Repo {
                        id: id.clone(),
                        commit: info.sha,
                        gated: info.gated.0,
                        files,
                    });
                }
            }
        }
        Err(HubError::BadResponse(format!(
            "{id} lists more than {MAX_TREE_PAGES} pages of files"
        )))
    }

    fn url(&self, segments: &[&str]) -> Url {
        let mut url = self.base.clone();
        url.path_segments_mut()
            .expect("the Hub address has a path")
            .pop_if_empty()
            .extend(segments);
        url
    }

    /// GETs JSON, reading at most [`MAX_JSON_BYTES`], and returns the
    /// cursor of the next page if the answer has one.
    async fn get_json<T: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        repo: Option<&RepoId>,
    ) -> Result<(T, Option<String>), HubError> {
        let mut response = self.http.get(url.clone()).send().await.map_err(|e| {
            HubError::Unreachable(if e.is_timeout() {
                "timed out".to_owned()
            } else if e.is_connect() {
                "could not connect".to_owned()
            } else {
                e.to_string()
            })
        })?;
        let status = response.status();
        if !status.is_success() {
            return Err(match (status, repo) {
                (StatusCode::UNAUTHORIZED | StatusCode::NOT_FOUND, Some(repo)) => {
                    HubError::NotFound(repo.to_string())
                }
                (StatusCode::TOO_MANY_REQUESTS, _) => HubError::RateLimited,
                _ => HubError::Status {
                    status: status.as_u16(),
                    url: without_query(&url),
                },
            });
        }
        let next = next_cursor(response.headers());

        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| HubError::Unreachable(e.to_string()))?
        {
            if body.len() + chunk.len() > MAX_JSON_BYTES {
                return Err(HubError::BadResponse(format!(
                    "answer larger than {} MiB",
                    MAX_JSON_BYTES >> 20
                )));
            }
            body.extend_from_slice(&chunk);
        }
        let value =
            serde_json::from_slice(&body).map_err(|e| HubError::BadResponse(e.to_string()))?;
        Ok((value, next))
    }
}

/// `gated` is `false`, `"auto"` or `"manual"`.
#[derive(Default)]
struct Gated(bool);

impl<'de> Deserialize<'de> for Gated {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Gated(match serde_json::Value::deserialize(d)? {
            serde_json::Value::Bool(b) => b,
            serde_json::Value::String(_) => true,
            _ => false,
        }))
    }
}

/// The `cursor` of the `rel="next"` link. Only the cursor is kept: the next
/// request is built from our own address, never from a URL the server sent.
fn next_cursor(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get_all(reqwest::header::LINK)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .find_map(|link| {
            let (target, params) = link.trim().split_once(';')?;
            params
                .split(';')
                .any(|p| matches!(p.trim(), r#"rel="next""# | "rel=next"))
                .then_some(())?;
            let target = target.trim().strip_prefix('<')?.strip_suffix('>')?;
            Url::parse(target)
                .ok()?
                .query_pairs()
                .find(|(k, _)| k == "cursor")
                .map(|(_, v)| v.into_owned())
        })
}

fn without_query(url: &Url) -> String {
    let mut url = url.clone();
    url.set_query(None);
    url.to_string()
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const COMMIT: &str = "5a3566e716d80f709ed7b79817eaf7733d2a1fce";
    const SHA: &str = "7bcfca74279608552011d3c4d11e9298934502ffa410eb21b9047a6276b87ba6";

    async fn hub(server: &MockServer) -> Hub {
        Hub::with_base(Url::parse(&server.uri()).unwrap()).unwrap()
    }

    fn id() -> RepoId {
        RepoId::parse("unsloth/gemma-3-4b-it-GGUF").unwrap()
    }

    #[tokio::test]
    async fn searches_gguf_repos_and_pages_by_cursor() {
        let server = MockServer::start().await;
        let next = format!(
            r#"<{}/api/models?search=gemma&cursor=abc%3D%3D>; rel="next""#,
            "https://huggingface.co"
        );
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .and(query_param("search", "gemma"))
            .and(query_param("filter", "gguf"))
            .and(query_param("sort", "downloads"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("link", next.as_str())
                    .set_body_json(json!([
                        {"id": "unsloth/gemma-3-4b-it-GGUF", "downloads": 6185830,
                         "likes": 1418, "lastModified": "2026-04-01T14:42:29.000Z",
                         "gated": false},
                        {"id": "google/gemma-3-4b-it-qat-q4_0-gguf", "gated": "manual"},
                        {"id": "not a valid id"}
                    ])),
            )
            .mount(&server)
            .await;

        let page = hub(&server).await.search("gemma", None).await.unwrap();
        assert_eq!(page.next.as_deref(), Some("abc=="));
        assert_eq!(page.repos.len(), 2);
        assert_eq!(page.repos[0].id, id());
        assert_eq!(page.repos[0].downloads, 6185830);
        assert!(!page.repos[0].gated);
        assert!(page.repos[1].gated);

        // Request headers carry nothing but the client name.
        let request = &server.received_requests().await.unwrap()[0];
        let agent = request.headers.get("user-agent").unwrap().to_str().unwrap();
        assert!(agent.starts_with("armillary/"));
        assert!(request.headers.get("authorization").is_none());
    }

    #[tokio::test]
    async fn sends_the_cursor_for_the_next_page() {
        let server = MockServer::start().await;
        Mock::given(path("/api/models"))
            .and(query_param("cursor", "abc=="))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .expect(1)
            .mount(&server)
            .await;
        let page = hub(&server).await.search("", Some("abc==")).await.unwrap();
        assert_eq!(page, SearchPage::default());
    }

    #[tokio::test]
    async fn lists_files_at_the_current_commit_across_pages() {
        let server = MockServer::start().await;
        Mock::given(path("/api/models/unsloth/gemma-3-4b-it-GGUF"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"sha": COMMIT, "gated": false})),
            )
            .mount(&server)
            .await;
        let tree = format!("/api/models/unsloth/gemma-3-4b-it-GGUF/tree/{COMMIT}");
        Mock::given(path(tree.as_str()))
            .and(query_param("cursor", "page2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([
                {"type": "file", "path": "mmproj-F16.gguf", "size": 5,
                 "lfs": {"oid": SHA.to_uppercase(), "size": 5}}
            ])))
            .with_priority(1)
            .mount(&server)
            .await;
        Mock::given(path(tree.as_str()))
            .and(query_param("recursive", "true"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header(
                        "link",
                        r#"<https://elsewhere.example/x?cursor=page2>; rel="next""#,
                    )
                    .set_body_json(json!([
                        {"type": "directory", "path": "BF16", "size": 0},
                        {"type": "file", "path": "README.md", "size": 10},
                        {"type": "file", "path": "gemma-3-4b-it-Q4_K_M.gguf", "size": 7,
                         "lfs": {"oid": SHA, "size": 7}},
                        {"type": "file", "path": "bad-Q8_0.gguf", "size": 7,
                         "lfs": {"oid": "not-hex", "size": 7}}
                    ])),
            )
            .with_priority(2)
            .mount(&server)
            .await;

        let repo = hub(&server).await.repo(&id()).await.unwrap();
        assert_eq!(repo.commit, COMMIT);
        assert!(!repo.gated);
        let paths: Vec<_> = repo.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "README.md",
                "gemma-3-4b-it-Q4_K_M.gguf",
                "bad-Q8_0.gguf",
                "mmproj-F16.gguf"
            ]
        );
        assert_eq!(repo.files[1].sha256.as_deref(), Some(SHA));
        assert_eq!(repo.files[2].sha256, None);
        // Upper-case hex from the server is normalized.
        assert_eq!(repo.files[3].sha256.as_deref(), Some(SHA));
        // The next page came from our own server, not the address in the link.
        assert_eq!(server.received_requests().await.unwrap().len(), 3);

        let catalog = repo.catalog();
        assert_eq!(catalog.quants.len(), 2);
        assert_eq!(catalog.projectors[0].label, "F16");
    }

    #[tokio::test]
    async fn unknown_or_private_repos_are_not_found() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(401)
                    .set_body_json(json!({"error": "Invalid username or password."})),
            )
            .mount(&server)
            .await;
        let err = hub(&server).await.repo(&id()).await.unwrap_err();
        assert!(matches!(err, HubError::NotFound(ref r) if r == "unsloth/gemma-3-4b-it-GGUF"));
    }

    #[tokio::test]
    async fn reports_rate_limits_and_other_errors() {
        let server = MockServer::start().await;
        Mock::given(path("/api/models"))
            .respond_with(ResponseTemplate::new(429))
            .mount(&server)
            .await;
        Mock::given(path("/api/models/unsloth/gemma-3-4b-it-GGUF"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let hub = hub(&server).await;
        assert!(matches!(
            hub.search("x", None).await,
            Err(HubError::RateLimited)
        ));
        assert!(matches!(
            hub.repo(&id()).await,
            Err(HubError::Status { status: 503, .. })
        ));
    }

    #[tokio::test]
    async fn refuses_oversized_or_odd_answers() {
        let server = MockServer::start().await;
        Mock::given(path("/api/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_string(" ".repeat(MAX_JSON_BYTES + 1)),
            )
            .mount(&server)
            .await;
        Mock::given(path("/api/models/unsloth/gemma-3-4b-it-GGUF"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"sha": "../../etc"})))
            .mount(&server)
            .await;
        let hub = hub(&server).await;
        assert!(matches!(
            hub.search("x", None).await,
            Err(HubError::BadResponse(_))
        ));
        assert!(matches!(
            hub.repo(&id()).await,
            Err(HubError::BadResponse(_))
        ));
    }

    #[test]
    fn reads_only_the_next_link() {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::LINK,
            r#"<https://huggingface.co/api/models?cursor=prev>; rel="prev", <https://huggingface.co/api/models?limit=2&cursor=nxt>; rel="next""#
                .parse()
                .unwrap(),
        );
        assert_eq!(next_cursor(&headers).as_deref(), Some("nxt"));
        assert_eq!(next_cursor(&reqwest::header::HeaderMap::new()), None);
    }
}
