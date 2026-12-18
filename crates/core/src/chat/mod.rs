//! Conversations with a model: what is said, how it is sent to Ollama,
//! and how much of the context it fills.
//!
//! The desktop app's chat page is a thin layer over this module, so the
//! same logic can later drive a command-line chat or an agent harness.

mod answer;
pub mod settings;
pub mod store;

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::ollama::{ChatMessage, ChatRequest, Client, OllamaError};
use crate::{estimate, hardware};

pub use answer::Answer;
pub use settings::ChatSettings;
pub use store::{ConversationStore, JsonStore, Listing, StoreError, Summary};

/// The format version written to every saved conversation. A file with a
/// higher version was written by a newer Armillary and is not loaded.
pub const FORMAT_VERSION: u32 = 1;

/// Longest title made from a first message, in characters.
const TITLE_CHARS: usize = 50;

/// Characters per token when no answer has measured it yet. English text
/// averages about four.
const DEFAULT_CHARS_PER_TOKEN: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// The model's reasoning. Kept for reading, never sent back.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub thinking: String,
    /// Which model wrote an answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// The answer was stopped before the model finished.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stopped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<Stats>,
    /// Milliseconds since the Unix epoch.
    pub created_at: u64,
    // Reserved so later versions can add images, attached files and the
    // agent harness's tool calls without changing the format.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<serde_json::Value>,
}

fn is_false(b: &bool) -> bool {
    !b
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Message {
            role: Role::User,
            content: content.into(),
            thinking: String::new(),
            model: None,
            stopped: false,
            stats: None,
            created_at: now_ms(),
            images: Vec::new(),
            attachments: Vec::new(),
            tool_calls: Vec::new(),
        }
    }
}

/// How an answer went. Counts come from Ollama; the times the user waited
/// for are measured here, since they include loading the model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Stats {
    /// The whole history as the model saw it, in tokens.
    pub prompt_tokens: u64,
    /// Tokens generated, thinking included.
    pub output_tokens: u64,
    /// From sending to the first piece of thinking or text.
    pub first_token_ms: u64,
    /// From the first piece of thinking to the first piece of text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_ms: Option<u64>,
    /// Generation time as Ollama measured it, for tokens per second.
    pub generation_ms: u64,
    pub load_ms: u64,
    /// `stop`, `length`, ...; empty for a stopped answer.
    pub done_reason: String,
}

impl Stats {
    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.generation_ms > 0 && self.output_tokens > 0)
            .then(|| self.output_tokens as f64 * 1000.0 / self.generation_ms as f64)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conversation {
    pub version: u32,
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    /// The model the next message goes to.
    pub model: Option<String>,
    /// Ask models that can think to do so. Only sent to models that list
    /// the "thinking" capability.
    #[serde(default = "yes")]
    pub think: bool,
    pub messages: Vec<Message>,
}

fn yes() -> bool {
    true
}

impl Conversation {
    pub fn new(model: Option<String>) -> Self {
        let now = now_ms();
        Conversation {
            version: FORMAT_VERSION,
            id: new_id(),
            title: String::new(),
            created_at: now,
            updated_at: now,
            model,
            think: true,
            messages: Vec::new(),
        }
    }

    /// Adds the user's message; the first one also names the conversation.
    pub fn push_user(&mut self, text: &str) {
        if self.title.is_empty() {
            self.title = title_from(text);
        }
        self.messages.push(Message::user(text));
        self.touch();
    }

    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
        self.touch();
    }

    pub fn touch(&mut self) {
        self.updated_at = now_ms();
    }

    /// The request for the next answer. `can_think` is whether the model
    /// lists the "thinking" capability.
    pub fn request(&self, model: &str, can_think: bool) -> ChatRequest {
        ChatRequest {
            model: model.to_owned(),
            messages: self
                .messages
                .iter()
                // An answer stopped before any text would read to the model
                // as if it had answered with nothing, and it may then make
                // up what it "said". Leave it out.
                .filter(|m| !(m.role == Role::Assistant && m.content.trim().is_empty()))
                .map(|m| ChatMessage {
                    role: m.role.name().to_owned(),
                    content: m.content.clone(),
                })
                .collect(),
            think: can_think.then_some(self.think),
        }
    }

    /// Context in use after the last answer: the prompt it saw plus what
    /// it wrote. `None` before the first answer.
    pub fn context_used(&self) -> Option<u64> {
        self.last_stats().map(|s| s.prompt_tokens + s.output_tokens)
    }

    fn last_stats(&self) -> Option<&Stats> {
        self.messages.iter().rev().find_map(|m| m.stats.as_ref())
    }

    /// An estimate of the first message the model can still see with a
    /// context of `limit` tokens; 0 when it sees them all.
    ///
    /// Ollama drops the oldest messages that don't fit and doesn't say
    /// which. Message sizes are estimated from their length, calibrated
    /// by the last answer's real prompt count, so the result is
    /// approximate.
    pub fn first_visible(&self, limit: u64) -> usize {
        let per_token = self.chars_per_token();
        let tokens = |m: &Message| (m.content.chars().count() as f64 / per_token).ceil() as u64;
        let mut total = 0;
        for (i, message) in self.messages.iter().enumerate().rev() {
            total += tokens(message);
            // Ollama always keeps system messages and the newest message.
            if total > limit && message.role != Role::System && i + 1 < self.messages.len() {
                return i + 1;
            }
        }
        0
    }

    /// Characters per token, measured from the newest answer whose
    /// measurement is plausible: its prompt count against the characters
    /// of the messages before it.
    ///
    /// Once Ollama has dropped messages, an answer's prompt count no longer
    /// covers all the characters before it, and the ratio comes out too
    /// high, so that answer can't be trusted to calibrate. Real text runs
    /// about 1.5 to 6 characters per token; outside that, look further
    /// back, or use the default. Short prompts are skipped too, since the
    /// template's own tokens dominate them.
    fn chars_per_token(&self) -> f64 {
        let mut chars_before = 0usize;
        let mut best = None;
        for message in &self.messages {
            if let Some(stats) = &message.stats
                && stats.prompt_tokens >= 64
            {
                let ratio = chars_before as f64 / stats.prompt_tokens as f64;
                if (1.5..=6.0).contains(&ratio) {
                    best = Some(ratio);
                }
            }
            chars_before += message.content.chars().count();
        }
        best.unwrap_or(DEFAULT_CHARS_PER_TOKEN)
    }
}

/// Where a context limit came from, so the page can say why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitSource {
    /// The model is loaded with this context right now.
    Loaded,
    /// The model's own `num_ctx`.
    Modelfile,
    /// The server's `OLLAMA_CONTEXT_LENGTH`.
    Server,
    /// Ollama's default for this much VRAM.
    Default,
}

impl LimitSource {
    pub fn name(self) -> &'static str {
        match self {
            LimitSource::Loaded => "loaded",
            LimitSource::Modelfile => "modelfile",
            LimitSource::Server => "server",
            LimitSource::Default => "default",
        }
    }
}

/// How many tokens of context `model` gets: what it is loaded with if it
/// is, otherwise what Ollama will give it when it loads. `server_context`
/// is the server's `OLLAMA_CONTEXT_LENGTH`, when known.
pub async fn context_limit(
    client: &Client,
    model: &str,
    server_context: Option<u64>,
) -> Result<(u64, LimitSource), OllamaError> {
    let running = client.running_models().await?;
    if let Some(loaded) = running
        .iter()
        .find(|m| m.name == model && m.context_length > 0)
    {
        return Ok((loaded.context_length, LimitSource::Loaded));
    }
    let show = client.show(model).await?;
    let wanted = if let Some(ctx) = show.parameter("num_ctx").and_then(|v| v.parse().ok()) {
        (ctx, LimitSource::Modelfile)
    } else if let Some(ctx) = server_context.filter(|&c| c > 0) {
        (ctx, LimitSource::Server)
    } else {
        let vram = hardware::gpus().await.first().map_or(0, |g| g.total);
        (estimate::ollama_default_context(vram), LimitSource::Default)
    };
    // Ollama caps a request at what the model was trained for.
    let trained = show
        .model_info
        .get("general.architecture")
        .and_then(|a| a.as_str())
        .and_then(|arch| show.model_info.get(&format!("{arch}.context_length")))
        .and_then(|v| v.as_u64())
        .filter(|&t| t > 0);
    Ok(match trained {
        Some(t) if t < wanted.0 => (t, wanted.1),
        _ => wanted,
    })
}

/// What kind of failure an answer ran into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemKind {
    /// No server answers; the page already offers to start one.
    NoServer,
    /// Ollama answered with an error, whose cause is often in its log.
    Ollama,
    Other,
}

impl ProblemKind {
    pub fn name(self) -> &'static str {
        match self {
            ProblemKind::NoServer => "noServer",
            ProblemKind::Ollama => "ollama",
            ProblemKind::Other => "other",
        }
    }
}

/// A failed answer, in plain words, with what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    pub kind: ProblemKind,
    pub message: String,
    pub hint: Option<String>,
}

/// Turns a failed request into something a person can act on, instead
/// of a bare "500 Internal Server Error".
pub fn problem(error: &OllamaError) -> Problem {
    match error {
        OllamaError::Unreachable { .. } => Problem {
            kind: ProblemKind::NoServer,
            message: "No Ollama server is answering.".into(),
            hint: None,
        },
        OllamaError::Api { message, .. } => {
            let hint = crate::server::log::explain(message).map(str::to_owned).or_else(|| {
                if message.contains("not found") {
                    Some("This model isn't installed on the server that is answering. If you have more than one Ollama (your own and the systemd service), the Overview's checks show which one answers and where its models are.".into())
                } else if message.contains("unable to load model") || message.contains("unexpectedly stopped") {
                    Some("Ollama's own log says why. If Armillary started the server, its log is on the Server page; otherwise run ollama serve in a terminal with OLLAMA_DEBUG=1 and try again.".into())
                } else {
                    None
                }
            });
            Problem {
                kind: ProblemKind::Ollama,
                message: format!("Ollama could not answer: {message}"),
                hint,
            }
        }
        other => Problem {
            kind: ProblemKind::Other,
            message: other.to_string(),
            hint: None,
        },
    }
}

/// The first line of a message, shortened on a character boundary.
pub fn title_from(text: &str) -> String {
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if line.chars().count() <= TITLE_CHARS {
        return line.to_owned();
    }
    let cut: String = line.chars().take(TITLE_CHARS - 1).collect();
    format!("{}…", cut.trim_end())
}

/// Prepares an answer for a Markdown view. Models end lines with a single
/// newline and expect a line break, but CommonMark joins such lines into
/// one paragraph ("1 2 3"). Each one becomes a hard break (two trailing
/// spaces), except inside fenced code, which keeps its lines anyway.
pub fn markdown_with_line_breaks(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 8);
    let mut in_fence = false;
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }
        out.push_str(line);
        let Some(next) = lines.peek() else {
            break;
        };
        let breaks = !in_fence && !line.trim().is_empty() && !next.trim().is_empty();
        if breaks && !line.ends_with("  ") {
            out.push_str("  ");
        }
        out.push('\n');
    }
    out
}

pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// A new conversation id: the time in hex, then random hex, so ids sort
/// by creation and never collide in practice.
fn new_id() -> String {
    let mut random = [0u8; 4];
    let read = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut random));
    if read.is_err() {
        // Fall back to the clock's nanoseconds and our pid.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        random = (nanos ^ std::process::id().rotate_left(16)).to_le_bytes();
    }
    format!("{:x}-{}", now_ms(), hex(&random))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Ids are used as file names, so only accept what `new_id` makes.
pub fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b) || b == b'-')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answer(text: &str, prompt_tokens: u64, output_tokens: u64) -> Message {
        Message {
            role: Role::Assistant,
            model: Some("m".into()),
            stats: Some(Stats {
                prompt_tokens,
                output_tokens,
                ..Default::default()
            }),
            ..Message::user(text)
        }
    }

    #[test]
    fn titles_come_from_the_first_line() {
        assert_eq!(
            title_from("\n  How big is gemma4?\nmore"),
            "How big is gemma4?"
        );
        let long = "a".repeat(80);
        let title = title_from(&long);
        assert_eq!(title.chars().count(), TITLE_CHARS);
        assert!(title.ends_with('…'));
        // Never splits a multi-byte character.
        assert!(title_from(&"é".repeat(80)).ends_with('…'));
        assert_eq!(title_from("   "), "");
    }

    #[test]
    fn first_message_names_the_conversation() {
        let mut c = Conversation::new(Some("gemma4".into()));
        c.push_user("First question");
        c.push_user("Second question");
        assert_eq!(c.title, "First question");
        assert_eq!(c.messages.len(), 2);
    }

    #[test]
    fn requests_leave_out_thinking_and_respect_capability() {
        let mut c = Conversation::new(None);
        c.push_user("hi");
        c.push(Message {
            thinking: "secret reasoning".into(),
            ..answer("hello", 10, 5)
        });
        let r = c.request("qwen", true);
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[1].role, "assistant");
        assert_eq!(r.messages[1].content, "hello");
        assert_eq!(r.think, Some(true));
        let json = serde_json::to_string(&r).unwrap();
        assert!(!json.contains("secret reasoning"));
        // A model without the capability must not get `think` at all.
        assert_eq!(c.request("gemma4", false).think, None);
        c.think = false;
        assert_eq!(c.request("qwen", true).think, Some(false));
    }

    #[test]
    fn empty_stopped_answers_are_not_sent() {
        let mut c = Conversation::new(None);
        c.push_user("Count to 200");
        c.push(Message {
            stopped: true,
            stats: None,
            ..answer("", 0, 0)
        });
        c.push_user("What was the last number?");
        let roles: Vec<_> = c
            .request("m", false)
            .messages
            .into_iter()
            .map(|m| m.role)
            .collect();
        assert_eq!(roles, ["user", "user"]);
    }

    #[test]
    fn context_used_is_the_last_answer_and_its_prompt() {
        let mut c = Conversation::new(None);
        assert_eq!(c.context_used(), None);
        c.push_user("hi");
        c.push(answer("hello", 10, 5));
        c.push_user("more");
        c.push(answer("sure", 30, 7));
        assert_eq!(c.context_used(), Some(37));
    }

    #[test]
    fn estimates_which_messages_fell_out_of_the_context() {
        let mut c = Conversation::new(None);
        // 400 characters at the default 4 per token: 100 tokens each.
        for _ in 0..5 {
            c.push_user(&"x".repeat(400));
        }
        assert_eq!(c.first_visible(10_000), 0);
        // Room for three of the five.
        assert_eq!(c.first_visible(300), 2);
        // The newest message is always kept, even if it alone is too big.
        assert_eq!(c.first_visible(50), 4);
    }

    #[test]
    fn calibrates_from_the_last_answer() {
        let mut c = Conversation::new(None);
        c.push_user(&"x".repeat(200));
        // 200 characters were 100 tokens: 2 characters per token.
        c.push(answer(&"y".repeat(200), 100, 100));
        c.push_user(&"z".repeat(200));
        // Each message is now ~100 tokens, so 250 fits only the last two.
        assert_eq!(c.first_visible(250), 1);
    }

    #[test]
    fn ignores_answers_measured_after_messages_were_dropped() {
        let mut c = Conversation::new(None);
        c.push_user(&"x".repeat(400));
        // Untruncated: 400 characters were 133 tokens, 3 per token.
        c.push(answer("ok", 133, 5));
        c.push_user(&"y".repeat(400));
        c.push_user(&"z".repeat(400));
        // Truncated: 1,202 characters came to only 110 tokens (> 6 per
        // token), so this answer must not calibrate.
        c.push(answer("ok", 110, 5));
        assert!((c.chars_per_token() - 3.0).abs() < 0.01);
        // At 3 per token the three long messages need ~400 tokens, so a
        // 250-token context has lost the first.
        assert!(c.first_visible(250) > 0);
    }

    #[test]
    fn ids_are_unique_and_safe_as_file_names() {
        let a = new_id();
        let b = new_id();
        assert_ne!(a, b);
        assert!(is_valid_id(&a), "{a}");
        assert!(!is_valid_id("../etc/passwd"));
        assert!(!is_valid_id(""));
        assert!(!is_valid_id("ABC"));
    }

    #[test]
    fn round_trips_through_json_and_skips_empty_fields() {
        let mut c = Conversation::new(Some("gemma4".into()));
        c.push_user("hi");
        c.push(Message {
            stopped: true,
            ..answer("partial", 5, 2)
        });
        let json = serde_json::to_string(&c).unwrap();
        assert!(!json.contains("tool_calls"));
        assert!(!json.contains("\"thinking\":"));
        assert!(!json.contains("thinking_ms"));
        let back: Conversation = serde_json::from_str(&json).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn keeps_single_line_breaks_outside_code() {
        assert_eq!(markdown_with_line_breaks("1\n2\n3"), "1  \n2  \n3");
        // Paragraph breaks stay as they are.
        assert_eq!(markdown_with_line_breaks("a\n\nb"), "a\n\nb");
        // Code keeps its lines without help, and must not gain spaces.
        assert_eq!(
            markdown_with_line_breaks("see:\n```\nx = 1\ny = 2\n```\nend"),
            "see:  \n```\nx = 1\ny = 2\n```  \nend"
        );
        assert_eq!(markdown_with_line_breaks(""), "");
    }

    #[test]
    fn explains_failed_answers() {
        let api = |message: &str| OllamaError::Api {
            status: 500,
            message: message.into(),
        };
        let p = problem(&OllamaError::Unreachable {
            url: "http://127.0.0.1:11434/".into(),
            reason: "connection refused".into(),
        });
        assert_eq!(p.kind, ProblemKind::NoServer);

        let p = problem(&api(
            "unable to load model: /home/me/.ollama/models/blobs/sha256-abc",
        ));
        assert_eq!(p.kind, ProblemKind::Ollama);
        assert!(p.hint.unwrap().contains("log"));

        let p = problem(&api("model \"gemma4\" not found, try pulling it first"));
        assert!(p.hint.unwrap().contains("server that is answering"));

        // A known cause in the message itself is explained directly.
        let p = problem(&api(
            "model requires more system memory (12 GiB) than is available",
        ));
        assert!(p.hint.unwrap().contains("Not enough memory"));
    }

    #[test]
    fn tokens_per_second() {
        let s = Stats {
            output_tokens: 50,
            generation_ms: 1000,
            ..Default::default()
        };
        assert_eq!(s.tokens_per_second(), Some(50.0));
        assert_eq!(Stats::default().tokens_per_second(), None);
    }
}
