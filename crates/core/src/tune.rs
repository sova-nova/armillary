//! Editing a model's parameters and system prompt, saved as a new
//! variant.
//!
//! Ollama merges parameters when a model is created `from` another, so a
//! setting can be changed but never removed. Instead the variant is
//! rebuilt from the original's blobs with exactly the settings the editor
//! shows: what you see is what the model gets. The weights are reused, so
//! a variant costs a few kilobytes of disk.
//!
//! A rebuild is a fresh import as far as Ollama is concerned, so the
//! variant gets the prompt format today's Ollama picks for the
//! architecture, which can differ from the original's (`TemplateChange`).

use serde_json::{Map, Value};
use thiserror::Error;

use crate::ollama::{Client, CreateRequest, ModelShow, OllamaError};

/// What kind of value a parameter takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
        max: f64,
    },
    /// A list of strings (only `stop`).
    Texts,
}

/// One parameter the editor offers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub name: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    /// Ollama's built-in default (`api.DefaultOptions`), used when neither
    /// the Modelfile nor the GGUF's own sampling defaults set a value.
    /// `None` when the default depends on the setup (`num_ctx`).
    pub ollama_default: Option<f64>,
    /// GGUF key under `general.sampling.` that can supply the default.
    pub gguf_default: Option<&'static str>,
    pub advanced: bool,
    pub help: &'static str,
}

/// The parameters Ollama 0.40 still passes to llama-server. Mirostat,
/// typical_p and the old memory flags are gone or rejected, so they are
/// not offered.
pub const SPECS: &[Spec] = &[
    Spec {
        name: "num_ctx",
        label: "Context length",
        kind: Kind::Int {
            min: 256,
            max: 4_194_304,
        },
        ollama_default: None,
        gguf_default: None,
        advanced: false,
        help: "How many tokens the model can see at once. More context needs more memory; the estimate at the top shows what fits.",
    },
    Spec {
        name: "temperature",
        label: "Temperature",
        kind: Kind::Float { min: 0.0, max: 2.0 },
        ollama_default: Some(0.8),
        gguf_default: Some("temp"),
        advanced: false,
        help: "Randomness. Lower (0.2–0.5) gives focused, repeatable answers, good for code and facts; higher (0.8–1.2) gives more varied, creative ones.",
    },
    Spec {
        name: "top_p",
        label: "Top P",
        kind: Kind::Float { min: 0.0, max: 1.0 },
        ollama_default: Some(0.9),
        gguf_default: Some("top_p"),
        advanced: false,
        help: "Only picks from the most likely words that together make up this share of probability. Lower is safer and more predictable.",
    },
    Spec {
        name: "top_k",
        label: "Top K",
        kind: Kind::Int { min: 0, max: 1000 },
        ollama_default: Some(40.0),
        gguf_default: Some("top_k"),
        advanced: false,
        help: "Only picks from this many most likely next words. 0 turns the limit off.",
    },
    Spec {
        name: "min_p",
        label: "Min P",
        kind: Kind::Float { min: 0.0, max: 1.0 },
        ollama_default: Some(0.0),
        gguf_default: Some("min_p"),
        advanced: false,
        help: "Drops words less likely than this fraction of the most likely one. 0.05–0.1 trims nonsense while keeping variety.",
    },
    Spec {
        name: "repeat_penalty",
        label: "Repeat penalty",
        kind: Kind::Float { min: 0.0, max: 2.0 },
        ollama_default: Some(1.0),
        gguf_default: Some("penalty_repeat"),
        advanced: false,
        help: "Discourages repeating recent words. 1.0 is off; 1.05–1.15 helps a model that loops. Too high makes answers odd.",
    },
    Spec {
        name: "num_predict",
        label: "Maximum reply length",
        kind: Kind::Int {
            min: -1,
            max: 1_048_576,
        },
        ollama_default: Some(-1.0),
        gguf_default: None,
        advanced: false,
        help: "The most tokens one reply may use. -1 means no fixed limit (Ollama still stops runaway replies).",
    },
    Spec {
        name: "stop",
        label: "Stop sequences",
        kind: Kind::Texts,
        ollama_default: None,
        gguf_default: None,
        advanced: false,
        help: "Text that ends a reply as soon as the model writes it. Models usually need their own end-of-turn marker here; remove one only if you know why.",
    },
    Spec {
        name: "repeat_last_n",
        label: "Repeat window",
        kind: Kind::Int {
            min: -1,
            max: 4_194_304,
        },
        ollama_default: Some(64.0),
        gguf_default: Some("penalty_last_n"),
        advanced: true,
        help: "How many recent tokens the repeat penalty looks at. -1 means the whole context.",
    },
    Spec {
        name: "presence_penalty",
        label: "Presence penalty",
        kind: Kind::Float {
            min: -2.0,
            max: 2.0,
        },
        ollama_default: Some(0.0),
        gguf_default: Some("penalty_present"),
        advanced: true,
        help: "Pushes the model towards words it hasn't used yet, encouraging new topics. 0 is off.",
    },
    Spec {
        name: "frequency_penalty",
        label: "Frequency penalty",
        kind: Kind::Float {
            min: -2.0,
            max: 2.0,
        },
        ollama_default: Some(0.0),
        gguf_default: Some("penalty_freq"),
        advanced: true,
        help: "Penalises words by how often they have appeared so far. 0 is off.",
    },
    Spec {
        name: "seed",
        label: "Seed",
        kind: Kind::Int {
            min: -1,
            max: i32::MAX as i64,
        },
        ollama_default: Some(-1.0),
        gguf_default: None,
        advanced: true,
        help: "Fixes the random choices so the same prompt gives the same answer. -1 picks a new seed each time.",
    },
    Spec {
        name: "num_gpu",
        label: "GPU layers",
        kind: Kind::Int { min: -1, max: 4096 },
        ollama_default: Some(-1.0),
        gguf_default: None,
        advanced: true,
        help: "How many layers to put on the GPU. -1 lets llama.cpp decide; 0 runs on the CPU only. Lower it if the model fails to load for lack of VRAM.",
    },
];

pub fn spec(name: &str) -> Option<&'static Spec> {
    SPECS.iter().find(|s| s.name == name)
}

/// A model's current settings and where they came from.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Values the model's Modelfile sets.
    pub parameters: Map<String, Value>,
    pub system: String,
    /// Sampling defaults the GGUF's author recommends
    /// (`general.sampling.*`), which Ollama applies before the Modelfile.
    pub gguf_defaults: Map<String, Value>,
}

impl Settings {
    pub fn from_show(show: &ModelShow) -> Self {
        let mut gguf_defaults = Map::new();
        for spec in SPECS {
            if let Some(key) = spec.gguf_default
                && let Some(v) = show.model_info.get(&format!("general.sampling.{key}"))
                && v.is_number()
            {
                gguf_defaults.insert(spec.name.to_owned(), v.clone());
            }
        }
        Settings {
            parameters: parse_parameters(&show.parameters),
            system: show.system.clone(),
            gguf_defaults,
        }
    }

    /// The value a parameter falls back to when the Modelfile does not set
    /// it, and where that value comes from.
    pub fn default_for(&self, spec: &Spec) -> Option<(Value, &'static str)> {
        if let Some(v) = self.gguf_defaults.get(spec.name) {
            return Some((v.clone(), "the model's recommended value"));
        }
        spec.ollama_default
            .map(|v| (number(spec.kind, v), "Ollama's default"))
    }
}

fn number(kind: Kind, v: f64) -> Value {
    match kind {
        Kind::Int { .. } => Value::from(v as i64),
        _ => serde_json::Number::from_f64(v).map_or(Value::Null, Value::Number),
    }
}

/// Parses `/api/show`'s `parameters`: one `name value` per line, values
/// printed with Go's `%#v` (strings quoted), `stop` once per entry, in no
/// particular order.
pub fn parse_parameters(text: &str) -> Map<String, Value> {
    let mut out = Map::new();
    for line in text.lines() {
        let Some((name, raw)) = line.trim().split_once(char::is_whitespace) else {
            continue;
        };
        let raw = raw.trim();
        if raw == "<nil>" || raw.is_empty() {
            continue;
        }
        let value = if raw.starts_with('"') {
            // Go's quoting matches JSON for everything a stop string
            // realistically holds; keep the raw text if it doesn't.
            serde_json::from_str::<String>(raw)
                .map(Value::from)
                .unwrap_or_else(|_| Value::from(raw))
        } else if let Ok(i) = raw.parse::<i64>() {
            Value::from(i)
        } else if let Ok(f) = raw.parse::<f64>() {
            number(Kind::Float { min: 0.0, max: 0.0 }, f)
        } else if raw == "true" || raw == "false" {
            Value::from(raw == "true")
        } else {
            Value::from(raw)
        };
        if name == "stop" {
            let list = out
                .entry("stop")
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Value::Array(items) = list {
                items.push(value);
            }
        } else {
            out.insert(name.to_owned(), value);
        }
    }
    out
}

/// Checks edited parameters against `SPECS` and returns them with values
/// coerced to the right JSON type, or an error message per bad parameter.
/// Ollama does not validate at create time, and a wrongly typed value
/// would break every request to the model, so this runs before saving.
pub fn validate(
    parameters: &Map<String, Value>,
) -> Result<Map<String, Value>, Vec<(String, String)>> {
    let mut clean = Map::new();
    let mut errors = Vec::new();
    for (name, value) in parameters {
        let Some(spec) = spec(name) else {
            errors.push((name.clone(), "not a parameter Ollama uses".to_owned()));
            continue;
        };
        if value.is_null() {
            continue;
        }
        let as_f64 = value
            .as_f64()
            .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()));
        let checked = match spec.kind {
            Kind::Int { min, max } => match as_f64 {
                Some(f) if f.fract() == 0.0 && f >= min as f64 && f <= max as f64 => {
                    Ok(Value::from(f as i64))
                }
                Some(f) if f.fract() != 0.0 => Err("must be a whole number".to_owned()),
                Some(_) => Err(format!("must be between {min} and {max}")),
                None => Err("must be a number".to_owned()),
            },
            Kind::Float { min, max } => match as_f64 {
                Some(f) if f >= min && f <= max => Ok(number(spec.kind, f)),
                Some(_) => Err(format!("must be between {min} and {max}")),
                None => Err("must be a number".to_owned()),
            },
            Kind::Texts => match value {
                Value::Array(items) => {
                    let texts: Option<Vec<Value>> = items
                        .iter()
                        .map(|v| v.as_str().filter(|s| !s.is_empty()).map(Value::from))
                        .collect();
                    texts
                        .map(Value::Array)
                        .ok_or_else(|| "entries must be non-empty text".to_owned())
                }
                _ => Err("must be a list of text".to_owned()),
            },
        };
        match checked {
            // An empty stop list is the same as not setting one.
            Ok(Value::Array(items)) if items.is_empty() => {}
            Ok(v) => {
                clean.insert(name.clone(), v);
            }
            Err(e) => errors.push((name.clone(), e)),
        }
    }
    if errors.is_empty() {
        Ok(clean)
    } else {
        Err(errors)
    }
}

/// Adds back the original's parameters that the editor doesn't offer
/// (such as `num_batch`), so a rebuild keeps them unchanged.
pub fn keep_unlisted(parameters: &mut Map<String, Value>, original: &Settings) {
    for (name, value) in &original.parameters {
        if spec(name).is_none() {
            parameters
                .entry(name.clone())
                .or_insert_with(|| value.clone());
        }
    }
}

/// The blobs a model is built from, as `/api/show`'s Modelfile names them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parts {
    /// Model and projector layers, in order, as (path, digest).
    pub files: Vec<(String, String)>,
    pub adapters: Vec<(String, String)>,
}

/// Reads the FROM and ADAPTER lines. Each must name a blob
/// (`.../blobs/sha256-<hex>`); anything else (a model built from
/// safetensors, or from another model by name) cannot be rebuilt.
pub fn parts(modelfile: &str) -> Result<Parts, String> {
    let mut files = Vec::new();
    let mut adapters = Vec::new();
    for line in modelfile.lines() {
        let (keyword, rest) = match line.split_once(' ') {
            Some((k, r)) if k == "FROM" || k == "ADAPTER" => (k, r.trim()),
            _ => continue,
        };
        let digest = rest
            .rsplit('/')
            .next()
            .and_then(|name| name.strip_prefix("sha256-"))
            .filter(|hex| hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(|hex| format!("sha256:{hex}"))
            .ok_or_else(|| format!("{keyword} {rest} is not a blob Armillary can rebuild from"))?;
        let entry = (rest.to_owned(), digest);
        if keyword == "FROM" {
            files.push(entry)
        } else {
            adapters.push(entry)
        }
    }
    if files.is_empty() {
        return Err("the model's Modelfile names no weights".to_owned());
    }
    Ok(Parts { files, adapters })
}

/// File names for the create request. Several FROM blobs are the shards
/// of a split model plus maybe a projector; Ollama tells them apart by
/// their metadata but needs shard-style names to join the shards.
/// `(file name, digest)` pairs for a create request.
type Named = Vec<(String, String)>;

fn file_names(parts: &Parts) -> (Named, Named) {
    let n = parts.files.len();
    let files = parts
        .files
        .iter()
        .enumerate()
        .map(|(i, (_, digest))| {
            let name = if n == 1 {
                "model.gguf".to_owned()
            } else {
                format!("model-{:05}-of-{n:05}.gguf", i + 1)
            };
            (name, digest.clone())
        })
        .collect();
    let adapters = parts
        .adapters
        .iter()
        .enumerate()
        .map(|(i, (_, digest))| (format!("adapter-{}.gguf", i + 1), digest.clone()))
        .collect();
    (files, adapters)
}

/// The Modelfile equivalent to a variant, for showing and copying.
pub fn render_modelfile(parts: &Parts, parameters: &Map<String, Value>, system: &str) -> String {
    let mut out = String::new();
    for (path, _) in &parts.files {
        out.push_str(&format!("FROM {path}\n"));
    }
    for (path, _) in &parts.adapters {
        out.push_str(&format!("ADAPTER {path}\n"));
    }
    if !parameters.is_empty() {
        out.push('\n');
    }
    // In SPECS order, so the preview doesn't jump around while editing.
    for spec in SPECS {
        match parameters.get(spec.name) {
            Some(Value::Array(items)) => {
                for item in items {
                    out.push_str(&format!(
                        "PARAMETER {} {}\n",
                        spec.name,
                        quote(item.as_str().unwrap_or_default())
                    ));
                }
            }
            Some(v) => out.push_str(&format!("PARAMETER {} {v}\n", spec.name)),
            None => {}
        }
    }
    // Parameters the editor doesn't offer, kept from the original.
    for (name, value) in parameters.iter().filter(|(name, _)| spec(name).is_none()) {
        match value {
            Value::Array(items) => {
                for item in items {
                    out.push_str(&format!("PARAMETER {name} {item}\n"));
                }
            }
            v => out.push_str(&format!("PARAMETER {name} {v}\n")),
        }
    }
    if !system.is_empty() {
        out.push_str(&format!("\nSYSTEM \"\"\"{system}\"\"\"\n"));
    }
    out
}

/// Modelfile quoting: plain unless the value has spaces, quotes or
/// newlines.
fn quote(s: &str) -> String {
    if s.is_empty() || s.contains(char::is_whitespace) || s.contains('"') {
        format!("{s:?}")
    } else {
        s.to_owned()
    }
}

/// Whether the variant's prompt format differs from the original's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateChange {
    pub original: String,
    pub variant: String,
}

#[derive(Debug, Error)]
pub enum SaveError {
    #[error("cannot rebuild this model: {0}")]
    NotRebuildable(String),
    #[error(transparent)]
    Ollama(#[from] OllamaError),
}

/// Creates `name` from `original`'s blobs with exactly these settings.
/// `parameters` must have passed `validate`.
pub async fn save(
    client: &Client,
    original: &ModelShow,
    name: &str,
    parameters: Map<String, Value>,
    system: &str,
    on_status: impl FnMut(&str),
) -> Result<Option<TemplateChange>, SaveError> {
    let parts = parts(&original.modelfile).map_err(SaveError::NotRebuildable)?;
    let (files, adapters) = file_names(&parts);
    let request = CreateRequest {
        model: name.to_owned(),
        files,
        adapters,
        parameters,
        system: (!system.is_empty()).then(|| system.to_owned()),
    };
    client.create(&request, on_status).await?;
    let variant = client.show(name).await?;
    Ok(
        (variant.template_source != original.template_source).then(|| TemplateChange {
            original: original.template_source.clone(),
            variant: variant.template_source,
        }),
    )
}

/// Plain words for `/api/show`'s `template_source`.
pub fn describe_template_source(source: &str) -> &str {
    match source {
        "gguf_chat_template" => "the chat template embedded in the GGUF file",
        "renderer_parser" => "Ollama's built-in prompt format for this architecture",
        "" => "an unknown source",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_show_parameters() {
        let text = "stop                           \"<|im_end|>\"\n\
                    temperature                    0.7\n\
                    stop                           \"a\\\"b\"\n\
                    num_ctx                        8192\n\
                    top_p                          1\n\
                    seed                           <nil>\n";
        let p = parse_parameters(text);
        assert_eq!(p["stop"], json!(["<|im_end|>", "a\"b"]));
        assert_eq!(p["temperature"], json!(0.7));
        assert_eq!(p["num_ctx"], json!(8192));
        assert_eq!(p["top_p"], json!(1));
        assert!(!p.contains_key("seed"));
    }

    #[test]
    fn validates_and_coerces() {
        let input: Map<String, Value> = serde_json::from_value(json!({
            "num_ctx": "16384",
            "temperature": 0.5,
            "top_k": null,
            "stop": [],
        }))
        .unwrap();
        let clean = validate(&input).unwrap();
        assert_eq!(clean["num_ctx"], json!(16384));
        assert_eq!(clean["temperature"], json!(0.5));
        // null means "use the default"; an empty stop list likewise.
        assert!(!clean.contains_key("top_k") && !clean.contains_key("stop"));

        let bad: Map<String, Value> = serde_json::from_value(json!({
            "num_ctx": 1.5,
            "temperature": 9,
            "mirostat": 1,
            "stop": [""],
        }))
        .unwrap();
        let errors = validate(&bad).unwrap_err();
        let names: Vec<_> = errors.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["mirostat", "num_ctx", "stop", "temperature"]);
    }

    #[test]
    fn reads_parts_from_the_modelfile() {
        let hex = "1fe90b72e105d7bc71650aa59883edece3e84751af489075217a7ae717b1fe8d";
        let modelfile = format!(
            "# Modelfile generated by \"ollama show\"\n# FROM gemma4:latest\n\n\
             FROM /home/you/.ollama/models/blobs/sha256-{hex}\n\
             TEMPLATE \"\"\"FROM inside a template is not a line start\"\"\"\n\
             ADAPTER /home/you/.ollama/models/blobs/sha256-{hex}\n"
        );
        let p = parts(&modelfile).unwrap();
        assert_eq!(p.files.len(), 1);
        assert_eq!(p.files[0].1, format!("sha256:{hex}"));
        assert_eq!(p.adapters.len(), 1);

        assert!(parts("FROM llama3.2\n").is_err());
        assert!(parts("# nothing\n").is_err());
    }

    #[test]
    fn split_models_get_shard_names() {
        let parts = Parts {
            files: vec![
                ("a".into(), "sha256:1".into()),
                ("b".into(), "sha256:2".into()),
            ],
            adapters: vec![],
        };
        let (files, _) = file_names(&parts);
        assert_eq!(files[0].0, "model-00001-of-00002.gguf");
        assert_eq!(files[1].0, "model-00002-of-00002.gguf");
    }

    #[test]
    fn renders_a_modelfile() {
        let parts = Parts {
            files: vec![("/blobs/sha256-ab".into(), "sha256:ab".into())],
            adapters: vec![],
        };
        let params: Map<String, Value> = serde_json::from_value(json!({
            "temperature": 0.5,
            "num_ctx": 8192,
            "stop": ["<turn|>", "two words"],
        }))
        .unwrap();
        assert_eq!(
            render_modelfile(&parts, &params, "Be brief."),
            "FROM /blobs/sha256-ab\n\n\
             PARAMETER num_ctx 8192\n\
             PARAMETER temperature 0.5\n\
             PARAMETER stop <turn|>\n\
             PARAMETER stop \"two words\"\n\
             \nSYSTEM \"\"\"Be brief.\"\"\"\n"
        );
    }

    #[test]
    fn defaults_prefer_the_models_own_values() {
        let show = ModelShow {
            model_info: serde_json::from_value(json!({ "general.sampling.temp": 1.0 })).unwrap(),
            ..ModelShow::default()
        };
        let settings = Settings::from_show(&show);
        let temp = spec("temperature").unwrap();
        assert_eq!(
            settings.default_for(temp).unwrap().1,
            "the model's recommended value"
        );
        let top_k = spec("top_k").unwrap();
        assert_eq!(
            settings.default_for(top_k).unwrap(),
            (json!(40), "Ollama's default")
        );
        assert!(settings.default_for(spec("num_ctx").unwrap()).is_none());
    }
}
