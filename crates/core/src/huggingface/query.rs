//! What the text typed into the Hugging Face box means: a repo to open, or
//! words to search for.

use std::fmt;

use reqwest::Url;

/// A model repo on Hugging Face, `<namespace>/<name>`.
///
/// Both parts are checked against the Hub's naming rules, so an id is safe
/// to put into a URL path and, later, into a folder name on disk.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RepoId {
    namespace: String,
    name: String,
}

impl RepoId {
    pub fn new(namespace: &str, name: &str) -> Option<Self> {
        (valid_part(namespace) && valid_part(name)).then(|| RepoId {
            namespace: namespace.to_owned(),
            name: name.to_owned(),
        })
    }

    /// Parses `namespace/name`.
    pub fn parse(s: &str) -> Option<Self> {
        let (namespace, name) = s.split_once('/')?;
        Self::new(namespace, name)
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for RepoId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.namespace, self.name)
    }
}

/// The Hub allows letters, digits, `-`, `_` and `.`, up to 96 characters,
/// not starting or ending with `-` or `.`, and no `--` or `..`.
fn valid_part(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 96
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !s.starts_with(['-', '.'])
        && !s.ends_with(['-', '.'])
        && !s.contains("--")
        && !s.contains("..")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Query {
    /// Open this repo. `quant` is the tag of an Ollama-style reference
    /// (`hf.co/user/repo:Q4_K_M`), if there was one.
    Repo { id: RepoId, quant: Option<String> },
    /// Search GGUF repos for these words (empty: the most downloaded).
    Search(String),
}

/// Reads what was typed: a Hugging Face link, `hf.co/user/repo[:quant]`,
/// `user/repo`, or anything else as search words.
pub fn parse(input: &str) -> Result<Query, String> {
    let text = input.trim();

    let link = text
        .strip_prefix("https://")
        .or_else(|| text.strip_prefix("http://"));
    let bare_host = ["huggingface.co/", "hf.co/", "www.huggingface.co/"]
        .iter()
        .any(|h| text.starts_with(h));
    if link.is_some() || bare_host {
        return parse_link(text);
    }

    // `user/repo` (or `user/repo:Q4_K_M`): exactly one slash, no spaces.
    if !text.contains(char::is_whitespace)
        && text.matches('/').count() == 1
        && let Some(query) = repo_with_tag(text)
    {
        return Ok(query);
    }
    Ok(Query::Search(text.to_owned()))
}

fn parse_link(text: &str) -> Result<Query, String> {
    let with_scheme = if text.contains("://") {
        text.to_owned()
    } else {
        format!("https://{text}")
    };
    let not_a_model = || format!("{text:?} is not a link to a model on Hugging Face");
    let url = Url::parse(&with_scheme).map_err(|_| not_a_model())?;
    let host = url.host_str().unwrap_or("");
    if !matches!(host, "huggingface.co" | "www.huggingface.co" | "hf.co") {
        return Err(not_a_model());
    }
    // https://huggingface.co/<ns>/<name>[/tree/main/...|/blob/...]
    let mut segments = url.path_segments().into_iter().flatten();
    let (Some(namespace), Some(name)) = (segments.next(), segments.next()) else {
        return Err(not_a_model());
    };
    // Datasets and Spaces live under their own prefixes and hold no models.
    if matches!(namespace, "datasets" | "spaces" | "api" | "models") {
        return Err(not_a_model());
    }
    repo_with_tag(&format!("{namespace}/{name}")).ok_or_else(not_a_model)
}

fn repo_with_tag(s: &str) -> Option<Query> {
    let (repo, quant) = match s.split_once(':') {
        Some((repo, tag)) if !tag.is_empty() => (repo, Some(tag.to_owned())),
        Some(_) => return None,
        None => (s, None),
    };
    let id = RepoId::parse(repo)?;
    Some(Query::Repo { id, quant })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(s: &str) -> Query {
        Query::Repo {
            id: RepoId::parse(s).unwrap(),
            quant: None,
        }
    }

    #[test]
    fn repo_ids_follow_the_hub_rules() {
        assert!(RepoId::parse("unsloth/gemma-3-4b-it-GGUF").is_some());
        assert!(RepoId::parse("bartowski/Qwen2.5-7B_Instruct").is_some());
        for bad in [
            "a/b/c",
            "/repo",
            "user/",
            "user/../etc",
            "user/.hidden",
            "user/name-",
            "us er/name",
            "user/na%2Fme",
            "user/a--b",
        ] {
            assert_eq!(RepoId::parse(bad), None, "{bad}");
        }
        assert_eq!(RepoId::parse(&format!("u/{}", "x".repeat(97))), None);
    }

    #[test]
    fn reads_links_and_ids() {
        let id = "unsloth/gemma-3-4b-it-GGUF";
        for input in [
            id,
            "  unsloth/gemma-3-4b-it-GGUF  ",
            "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF",
            "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/tree/main/BF16",
            "https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/blob/main/x.gguf?download=true",
            "huggingface.co/unsloth/gemma-3-4b-it-GGUF",
            "http://www.huggingface.co/unsloth/gemma-3-4b-it-GGUF",
        ] {
            assert_eq!(parse(input), Ok(repo(id)), "{input}");
        }
    }

    #[test]
    fn reads_ollama_style_references() {
        assert_eq!(
            parse("hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M"),
            Ok(Query::Repo {
                id: RepoId::parse("unsloth/gemma-3-4b-it-GGUF").unwrap(),
                quant: Some("Q4_K_M".to_owned()),
            })
        );
        assert_eq!(
            parse("bartowski/Llama-3.2-3B-Instruct-GGUF:IQ4_XS"),
            Ok(Query::Repo {
                id: RepoId::parse("bartowski/Llama-3.2-3B-Instruct-GGUF").unwrap(),
                quant: Some("IQ4_XS".to_owned()),
            })
        );
    }

    #[test]
    fn everything_else_is_a_search() {
        for input in ["gemma", "qwen 7b", "", "a/b c", "x/y/z", "user/repo:"] {
            assert_eq!(
                parse(input),
                Ok(Query::Search(input.trim().to_owned())),
                "{input}"
            );
        }
    }

    #[test]
    fn rejects_links_that_are_not_models() {
        for input in [
            "https://example.com/unsloth/gemma",
            "https://huggingface.co/datasets/user/data",
            "https://huggingface.co/spaces/user/app",
            "https://huggingface.co/unsloth",
            "https://huggingface.co/",
            "https://evil.huggingface.co.example/a/b",
        ] {
            assert!(parse(input).is_err(), "{input}");
        }
    }
}
