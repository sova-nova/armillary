//! Client for Ollama's native HTTP API (`/api/...`).
//!
//! Every request to Ollama goes through this module (see ADR 0001), so the
//! HTTP stack or the backend can change without touching the rest of the code.

use std::net::IpAddr;
use std::time::Duration;

use reqwest::Url;
use serde::Deserialize;

/// The address Ollama uses when `OLLAMA_HOST` is not set.
pub const DEFAULT_HOST: &str = "http://127.0.0.1:11434";

/// Requests against a local server answer in milliseconds; a server that has
/// not answered after this long is treated as unreachable.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(3);

/// Uploads, creates and model loads can legitimately take many minutes.
const LONG_TIMEOUT: Duration = Duration::from_secs(24 * 60 * 60);

/// Unloading frees memory and returns quickly, but the server finishes any
/// request still running on the model first.
const UNLOAD_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, thiserror::Error)]
pub enum OllamaError {
    #[error("invalid server address {0:?}")]
    InvalidHost(String),
    #[error("no server is answering at {url} ({reason})")]
    Unreachable { url: String, reason: String },
    #[error("the server at {url} answered, but not like Ollama ({reason})")]
    NotOllama { url: String, reason: String },
    #[error("request to {url} failed: {reason}")]
    Request { url: String, reason: String },
    /// Ollama answered with an error of its own, e.g. `{"error": "..."}`.
    #[error("Ollama reported an error: {message}")]
    Api { status: u16, message: String },
}

/// Resolves an `OLLAMA_HOST` value the same way the `ollama` CLI does.
///
/// This is a port of `envconfig.Host()` in Ollama's Go source, so a given
/// value points both tools at the same server:
/// - no scheme: `http`, default port 11434 (`"ollama.com"` alone means
///   `https://ollama.com:443`);
/// - `http://` without a port: port 80; `https://` without a port: port 443;
/// - no host: `127.0.0.1`; anything after the first `/` becomes the path;
/// - an invalid port falls back to the default port.
pub fn resolve_host(raw: &str) -> Result<Url, OllamaError> {
    // Ollama trims whitespace, then quotes, then whitespace again.
    let s = raw.trim().trim_matches(['"', '\'']).trim();

    let (scheme, hostport, default_port) = match s.split_once("://") {
        None if s == "ollama.com" => ("https", "ollama.com:443", "11434"),
        None => ("http", s, "11434"),
        Some(("http", rest)) => ("http", rest, "80"),
        Some(("https", rest)) => ("https", rest, "443"),
        Some((scheme, rest)) => (scheme, rest, "11434"),
    };

    let (hostport, path) = hostport.split_once('/').unwrap_or((hostport, ""));
    let (host, mut port) = match split_host_port(hostport) {
        // Go dials ":8080" as the local machine; a URL needs the host spelled out.
        Some(("", port)) => ("127.0.0.1".to_owned(), port.to_owned()),
        Some((host, port)) => (host.to_owned(), port.to_owned()),
        None => {
            let bare = hostport.trim_matches(['[', ']']);
            let host = if let Ok(ip) = bare.parse::<IpAddr>() {
                ip.to_string()
            } else if !hostport.is_empty() {
                hostport.to_owned()
            } else {
                "127.0.0.1".to_owned()
            };
            (host, default_port.to_owned())
        }
    };
    if !port.parse::<u32>().is_ok_and(|p| p <= 65535) {
        port = default_port.to_owned();
    }

    let host = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    Url::parse(&format!("{scheme}://{host}:{port}/{path}"))
        .map_err(|_| OllamaError::InvalidHost(raw.to_owned()))
}

/// Splits `host:port` or `[v6]:port` like Go's `net.SplitHostPort`.
/// Returns `None` when there is no port or the host has stray colons.
fn split_host_port(s: &str) -> Option<(&str, &str)> {
    if let Some(rest) = s.strip_prefix('[') {
        let (host, after) = rest.split_once(']')?;
        let port = after.strip_prefix(':')?;
        return Some((host, port));
    }
    let (host, port) = s.rsplit_once(':')?;
    (!host.contains(':')).then_some((host, port))
}

/// A model stored on the server (`GET /api/tags`).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct LocalModel {
    pub name: String,
    pub size: u64,
    pub digest: String,
    pub details: ModelDetails,
}

/// A model to create from blobs already on the server (`POST /api/create`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CreateRequest {
    pub model: String,
    /// File name and `sha256:<hex>` digest of each GGUF. Split models must
    /// keep their shard names (`-00001-of-00003.gguf`).
    pub files: Vec<(String, String)>,
    /// LoRA adapters, named and addressed the same way.
    pub adapters: Vec<(String, String)>,
    /// Modelfile parameters; `stop` is an array.
    pub parameters: serde_json::Map<String, serde_json::Value>,
    pub system: Option<String>,
}

/// What `POST /api/show` says about an installed model.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ModelShow {
    /// GGUF metadata, keyed as in the file (`gemma4.block_count`, ...).
    pub model_info: serde_json::Map<String, serde_json::Value>,
    /// The Modelfile's PARAMETER lines, one `name value` pair per line.
    pub parameters: String,
    /// An equivalent Modelfile; its FROM and ADAPTER lines name the blobs.
    pub modelfile: String,
    pub system: String,
    pub template: String,
    /// Where the prompt format comes from, e.g. `gguf_chat_template` or
    /// `renderer_parser` (Ollama's built-in handling for the architecture).
    pub template_source: String,
    pub capabilities: Vec<String>,
    pub details: ModelDetails,
}

impl ModelShow {
    /// A `PARAMETER` value set in the model's Modelfile, such as `num_ctx`.
    pub fn parameter(&self, name: &str) -> Option<&str> {
        self.parameters.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            (parts.next()? == name).then(|| parts.next()).flatten()
        })
    }
}

/// A model loaded in memory (`GET /api/ps`).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RunningModel {
    pub name: String,
    /// Total memory the loaded model uses, in bytes.
    pub size: u64,
    /// The part of `size` that sits in GPU memory. Anything less than `size`
    /// means some layers run on the CPU.
    pub size_vram: u64,
    pub context_length: u64,
    pub details: ModelDetails,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ModelDetails {
    pub format: String,
    pub family: String,
    pub parameter_size: String,
    pub quantization_level: String,
}

/// Cheap to clone: clones share one connection pool.
#[derive(Clone)]
pub struct Client {
    base: Url,
    http: reqwest::Client,
}

impl Client {
    pub fn new(base: Url) -> Result<Self, OllamaError> {
        let http = reqwest::Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| OllamaError::Request {
                url: base.to_string(),
                reason: e.to_string(),
            })?;
        Ok(Client { base, http })
    }

    pub fn base_url(&self) -> &Url {
        &self.base
    }

    /// The server's version (`GET /api/version`).
    pub async fn version(&self) -> Result<String, OllamaError> {
        #[derive(Deserialize)]
        struct Version {
            version: String,
        }
        Ok(self.get::<Version>("api/version").await?.version)
    }

    /// Models stored on the server (`GET /api/tags`).
    pub async fn local_models(&self) -> Result<Vec<LocalModel>, OllamaError> {
        #[derive(Deserialize)]
        struct Tags {
            models: Vec<LocalModel>,
        }
        Ok(self.get::<Tags>("api/tags").await?.models)
    }

    /// A model's GGUF metadata and Modelfile parameters (`POST /api/show`).
    pub async fn show(&self, model: &str) -> Result<ModelShow, OllamaError> {
        let response = self
            .http
            .post(self.endpoint("api/show"))
            .json(&serde_json::json!({ "model": model }))
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        let response = Self::check(response).await?;
        response.json().await.map_err(|e| self.request_error(e))
    }

    /// Models currently loaded in memory (`GET /api/ps`).
    pub async fn running_models(&self) -> Result<Vec<RunningModel>, OllamaError> {
        #[derive(Deserialize)]
        struct Ps {
            models: Vec<RunningModel>,
        }
        Ok(self.get::<Ps>("api/ps").await?.models)
    }

    async fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T, OllamaError> {
        let url = self.endpoint(path);
        let response = self.http.get(url.clone()).send().await.map_err(|e| {
            let reason = if e.is_timeout() {
                "timed out".to_owned()
            } else if e.is_connect() {
                "connection refused".to_owned()
            } else {
                e.to_string()
            };
            OllamaError::Unreachable {
                url: self.base.to_string(),
                reason,
            }
        })?;

        let status = response.status();
        if !status.is_success() {
            return Err(OllamaError::NotOllama {
                url: self.base.to_string(),
                reason: format!("{url} returned HTTP {status}"),
            });
        }
        response
            .json::<T>()
            .await
            .map_err(|e| OllamaError::NotOllama {
                url: self.base.to_string(),
                reason: format!("unexpected response from {url}: {e}"),
            })
    }

    /// Whether the server has a blob (`HEAD /api/blobs/<digest>`).
    pub async fn blob_exists(&self, digest: &str) -> Result<bool, OllamaError> {
        let url = self.endpoint(&format!("api/blobs/{digest}"));
        let response = self
            .http
            .head(url)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        match response.status().as_u16() {
            200 => Ok(true),
            404 => Ok(false),
            status => Err(OllamaError::Api {
                status,
                message: format!("HEAD blob returned HTTP {status}"),
            }),
        }
    }

    /// Uploads a file as a blob (`POST /api/blobs/<digest>`). The server
    /// checks the bytes against the digest and rejects a mismatch.
    pub async fn upload_blob(
        &self,
        digest: &str,
        path: &std::path::Path,
    ) -> Result<(), OllamaError> {
        let file = tokio::fs::File::open(path)
            .await
            .map_err(|e| OllamaError::Request {
                url: crate::display::path(path),
                reason: e.to_string(),
            })?;
        let url = self.endpoint(&format!("api/blobs/{digest}"));
        let response = self
            .http
            .post(url)
            .timeout(LONG_TIMEOUT)
            .body(reqwest::Body::from(file))
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        Self::check(response).await.map(|_| ())
    }

    /// Creates a model from uploaded blobs (`POST /api/create`), calling
    /// `on_status` for each progress message the server streams back.
    ///
    /// Every blob the request names must already be on the server.
    pub async fn create(
        &self,
        request: &CreateRequest,
        mut on_status: impl FnMut(&str),
    ) -> Result<(), OllamaError> {
        let pairs = |list: &[(String, String)]| -> serde_json::Map<String, serde_json::Value> {
            list.iter()
                .map(|(name, digest)| (name.clone(), digest.clone().into()))
                .collect()
        };
        let mut body = serde_json::json!({
            "model": request.model,
            "files": pairs(&request.files),
            "stream": true,
        });
        if !request.adapters.is_empty() {
            body["adapters"] = pairs(&request.adapters).into();
        }
        if !request.parameters.is_empty() {
            body["parameters"] = request.parameters.clone().into();
        }
        if let Some(system) = &request.system {
            body["system"] = system.clone().into();
        }
        let mut response = self
            .http
            .post(self.endpoint("api/create"))
            .timeout(LONG_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        response = Self::check(response).await?;

        // The body is newline-delimited JSON. Once streaming has started the
        // HTTP status stays 200, so errors arrive as {"error": "..."} lines.
        let mut pending = Vec::new();
        let mut succeeded = false;
        while let Some(chunk) = response.chunk().await.map_err(|e| self.request_error(e))? {
            pending.extend_from_slice(&chunk);
            while let Some(end) = pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = pending.drain(..=end).collect();
                match parse_status_line(&line)? {
                    Some(status) => {
                        succeeded |= status == "success";
                        on_status(&status);
                    }
                    None => continue,
                }
            }
        }
        if let Some(status) = parse_status_line(&pending)? {
            succeeded |= status == "success";
            on_status(&status);
        }
        if succeeded {
            Ok(())
        } else {
            Err(OllamaError::Api {
                status: 200,
                message: "create ended without reporting success".into(),
            })
        }
    }

    /// Loads a model into memory and unloads it straight away, to prove it
    /// can run: `POST /api/generate` with no prompt and `keep_alive: 0`.
    pub async fn load_and_unload(&self, model: &str) -> Result<(), OllamaError> {
        let body = serde_json::json!({ "model": model, "keep_alive": 0, "stream": false });
        let response = self
            .http
            .post(self.endpoint("api/generate"))
            .timeout(LONG_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        Self::check(response).await.map(|_| ())
    }

    /// Frees a loaded model's memory now instead of waiting for its
    /// keep-alive to run out. A generate request with no prompt and a
    /// keep-alive of 0 is Ollama's documented way to unload.
    pub async fn unload(&self, model: &str) -> Result<(), OllamaError> {
        let body = serde_json::json!({ "model": model, "keep_alive": 0, "stream": false });
        let response = self
            .http
            .post(self.endpoint("api/generate"))
            .timeout(UNLOAD_TIMEOUT)
            .json(&body)
            .send()
            .await
            .map_err(|e| self.request_error(e))?;
        Self::check(response).await.map(|_| ())
    }

    /// Turns a non-success response into `OllamaError::Api`, using Ollama's
    /// `{"error": "..."}` body when there is one.
    async fn check(response: reqwest::Response) -> Result<reqwest::Response, OllamaError> {
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let text = response.text().await.unwrap_or_default();
        let message = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| v.get("error")?.as_str().map(str::to_owned))
            .unwrap_or_else(|| {
                if text.is_empty() {
                    format!("HTTP {status}")
                } else {
                    text
                }
            });
        Err(OllamaError::Api {
            status: status.as_u16(),
            message,
        })
    }

    fn request_error(&self, e: reqwest::Error) -> OllamaError {
        if e.is_connect() {
            OllamaError::Unreachable {
                url: self.base.to_string(),
                reason: "connection refused".into(),
            }
        } else {
            OllamaError::Request {
                url: self.base.to_string(),
                reason: e.to_string(),
            }
        }
    }

    /// Joins an API path onto the base URL, keeping any base path
    /// (an `OLLAMA_HOST` such as `host:8080/proxy` is allowed).
    fn endpoint(&self, path: &str) -> Url {
        let mut url = self.base.clone();
        let base_path = url.path().trim_end_matches('/').to_owned();
        url.set_path(&format!("{base_path}/{path}"));
        url
    }
}

/// Parses one line of a streamed status response. Returns the status text,
/// `None` for a blank line, or the error the server reported.
fn parse_status_line(line: &[u8]) -> Result<Option<String>, OllamaError> {
    let line = String::from_utf8_lossy(line);
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_str(line).map_err(|_| OllamaError::Api {
        status: 200,
        message: format!("unexpected line in response: {line}"),
    })?;
    if let Some(error) = value.get("error").and_then(|e| e.as_str()) {
        return Err(OllamaError::Api {
            status: 200,
            message: error.to_owned(),
        });
    }
    Ok(Some(
        value
            .get("status")
            .and_then(|s| s.as_str())
            .unwrap_or_default()
            .to_owned(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(raw: &str) -> String {
        resolve_host(raw).unwrap().to_string()
    }

    #[test]
    fn empty_means_default() {
        assert_eq!(host(""), "http://127.0.0.1:11434/");
        assert_eq!(
            resolve_host(DEFAULT_HOST).unwrap(),
            resolve_host("").unwrap()
        );
    }

    #[test]
    fn bare_host_and_port() {
        assert_eq!(host("0.0.0.0"), "http://0.0.0.0:11434/");
        assert_eq!(host("0.0.0.0:9999"), "http://0.0.0.0:9999/");
        assert_eq!(host("myserver"), "http://myserver:11434/");
        assert_eq!(host(":8080"), "http://127.0.0.1:8080/");
    }

    #[test]
    fn scheme_sets_default_port() {
        assert_eq!(host("http://example.com"), "http://example.com/");
        assert_eq!(host("https://example.com"), "https://example.com/");
        assert_eq!(
            host("https://example.com:8443"),
            "https://example.com:8443/"
        );
        assert_eq!(host("ollama.com"), "https://ollama.com/");
    }

    #[test]
    fn quotes_spaces_and_paths() {
        assert_eq!(host("  \"localhost:1234\" "), "http://localhost:1234/");
        assert_eq!(
            host("example.com:8080/proxy"),
            "http://example.com:8080/proxy"
        );
    }

    #[test]
    fn ipv6() {
        assert_eq!(host("[::1]:11434"), "http://[::1]:11434/");
        assert_eq!(host("::1"), "http://[::1]:11434/");
    }

    #[test]
    fn invalid_port_falls_back() {
        assert_eq!(host("localhost:99999"), "http://localhost:11434/");
        assert_eq!(host("localhost:abc"), "http://localhost:11434/");
    }

    #[test]
    fn endpoint_keeps_base_path() {
        let c = Client::new(resolve_host("example.com:8080/proxy").unwrap()).unwrap();
        assert_eq!(
            c.endpoint("api/tags").as_str(),
            "http://example.com:8080/proxy/api/tags"
        );
        let c = Client::new(resolve_host("").unwrap()).unwrap();
        assert_eq!(
            c.endpoint("api/tags").as_str(),
            "http://127.0.0.1:11434/api/tags"
        );
    }

    #[test]
    fn parses_api_responses() {
        let tags = r#"{"models":[{"name":"gemma4:latest","model":"gemma4:latest","size":7376000000,
            "digest":"abc","details":{"format":"gguf","family":"gemma4","parameter_size":"11.9B",
            "quantization_level":"Q4_K_M"},"unknown_future_field":1}]}"#;
        let v: serde_json::Value = serde_json::from_str(tags).unwrap();
        let m: LocalModel = serde_json::from_value(v["models"][0].clone()).unwrap();
        assert_eq!(m.name, "gemma4:latest");
        assert_eq!(m.details.quantization_level, "Q4_K_M");

        let ps = r#"{"name":"gemma4:latest","size":9000,"size_vram":6000,"context_length":4096}"#;
        let r: RunningModel = serde_json::from_str(ps).unwrap();
        assert_eq!((r.size, r.size_vram, r.context_length), (9000, 6000, 4096));
        assert_eq!(r.details, ModelDetails::default());
    }

    #[test]
    fn parses_create_status_lines() {
        assert_eq!(
            parse_status_line(b"{\"status\":\"parsing GGUF\"}\n")
                .unwrap()
                .as_deref(),
            Some("parsing GGUF")
        );
        assert_eq!(parse_status_line(b"  \n").unwrap(), None);
        let err = parse_status_line(br#"{"error":"invalid split GGUF","status":400}"#).unwrap_err();
        assert!(
            matches!(err, OllamaError::Api { ref message, .. } if message == "invalid split GGUF")
        );
        assert!(parse_status_line(b"not json").is_err());
    }
}
