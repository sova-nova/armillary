//! Conversations with a model: what is said, how it is sent to Ollama,
//! and how much of the context it fills.
//!
//! The desktop app's chat page is a thin layer over this module, so the
//! same logic can later drive a command-line chat or an agent harness.

mod answer;
pub mod settings;
pub mod store;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::agent::tools::Kind;
use crate::ollama::{self, ChatMessage, ChatOptions, ChatRequest, Client, ModelShow, OllamaError};
use crate::{estimate, hardware};

pub use answer::Answer;
pub use settings::ChatSettings;
pub use store::{ConversationStore, JsonStore, Listing, StoreError, Summary};

/// The newest format version this Armillary reads. A file with a higher
/// version was written by a newer Armillary and is not loaded.
pub const FORMAT_VERSION: u32 = 2;

/// Plain chats are still saved as version 1, so an older Armillary keeps
/// opening them; only chats with tools need version 2.
const PLAIN_FORMAT_VERSION: u32 = 1;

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
    /// The result of a tool call, for the model.
    Tool,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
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
    // Reserved so later versions can add images and attached files
    // without changing the format.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<serde_json::Value>,
    /// The tools an answer called, in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For a [`Role::Tool`] message: which call it answers and how it went.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<ToolRecord>,
    /// Written by Armillary, not the user, such as "the workspace
    /// changed". Sent to the model with the next user message.
    #[serde(default, skip_serializing_if = "is_false")]
    pub notice: bool,
}

/// One call an answer made, exactly as the model asked for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

/// What happened to a call, kept with its result so a saved chat shows
/// what ran and who allowed it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolRecord {
    pub call_id: String,
    pub name: String,
    /// What the call did, in plain words: "Read src/main.rs".
    pub title: String,
    pub kind: Kind,
    pub outcome: Outcome,
    pub approval: Approval,
    /// For changes: the unified diff that was approved or declined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Completed,
    /// The call ran, or was checked, and failed; the model got the error.
    Failed,
    Declined,
    /// Stopped before it ran.
    NotRun,
}

/// Who let a call run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approval {
    /// Reading inside the workspace runs without asking.
    NotNeeded,
    /// The user allowed this call.
    Once,
    /// Covered by "Allow edits for this chat".
    ForChat,
    /// The user declined it, or was never asked because the turn stopped.
    No,
}

/// The tools of a chat that has them on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Tools {
    /// The one folder the model may look at and change.
    pub workspace: PathBuf,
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
            tool: None,
            notice: false,
        }
    }

    /// A message from Armillary to the model, such as "the workspace
    /// changed".
    pub fn notice(content: impl Into<String>) -> Self {
        Message {
            notice: true,
            ..Message::user(content)
        }
    }

    /// The result of a tool call, as the model receives it.
    pub fn tool_result(content: impl Into<String>, record: ToolRecord) -> Self {
        Message {
            role: Role::Tool,
            tool: Some(record),
            ..Message::user(content)
        }
    }

    /// Worth sending: an answer stopped before any text or call would
    /// read to the model as if it had answered with nothing, and it may
    /// then make up what it "said".
    fn is_sent(&self) -> bool {
        !(self.role == Role::Assistant
            && self.content.trim().is_empty()
            && self.tool_calls.is_empty())
    }

    fn to_wire(&self) -> ChatMessage {
        let tool = self.tool.as_ref();
        ChatMessage {
            role: self.role.name().to_owned(),
            content: self.content.clone(),
            tool_calls: self
                .tool_calls
                .iter()
                .map(|c| ollama::ToolCall {
                    id: c.id.clone(),
                    function: ollama::ToolFunction {
                        name: c.name.clone(),
                        arguments: c.arguments.clone(),
                    },
                })
                .collect(),
            tool_name: tool.map(|t| t.name.clone()),
            tool_call_id: tool.map(|t| t.call_id.clone()),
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
    // The format version isn't kept here: the store writes the one from
    // `format_version` and checks it when reading.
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
    /// The context this chat asks for (`num_ctx`), when it has its own.
    /// Kept as chosen; a model trained for less uses its maximum instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    /// Set when the chat has tools on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Tools>,
    /// "Allow edits for this chat": file changes in the workspace run
    /// without asking. Never saved, so it ends when the chat is closed.
    #[serde(skip)]
    pub edits_allowed: bool,
    pub messages: Vec<Message>,
}

fn yes() -> bool {
    true
}

impl Conversation {
    pub fn new(model: Option<String>) -> Self {
        let now = now_ms();
        Conversation {
            id: new_id(),
            title: String::new(),
            created_at: now,
            updated_at: now,
            model,
            think: true,
            context: None,
            tools: None,
            edits_allowed: false,
            messages: Vec::new(),
        }
    }

    /// The format version this conversation is saved with: 1 for plain
    /// chats, 2 once tools are involved.
    pub fn format_version(&self) -> u32 {
        let uses_tools = self.tools.is_some()
            || self
                .messages
                .iter()
                .any(|m| m.role == Role::Tool || !m.tool_calls.is_empty() || m.notice);
        if uses_tools {
            FORMAT_VERSION
        } else {
            PLAIN_FORMAT_VERSION
        }
    }

    /// Turns tools on in `workspace`, moves them to another folder, or
    /// turns them off with `None`. A move during the chat is recorded, so
    /// the model knows its earlier results came from elsewhere.
    pub fn set_workspace(&mut self, workspace: Option<&Path>) {
        let old = self.tools.as_ref().map(|t| t.workspace.clone());
        if old.as_deref() == workspace {
            return;
        }
        if let (Some(old), Some(new)) = (&old, workspace)
            && !self.messages.is_empty()
        {
            let name = |p: &Path| {
                p.file_name().map_or_else(
                    || p.display().to_string(),
                    |n| n.to_string_lossy().into_owned(),
                )
            };
            self.push(Message::notice(format!(
                "The user moved the workspace from the folder {} to the folder {}. Paths are now relative to the new folder, and earlier tool results describe the old one.",
                name(old),
                name(new),
            )));
        }
        self.tools = workspace.map(|w| Tools {
            workspace: w.to_owned(),
        });
        // Approval given for one folder doesn't carry over to another.
        self.edits_allowed = false;
        self.touch();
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
    ///
    /// A chat with tools also gets the built-in instructions, the tool
    /// definitions, and `truncate: false` and `shift: false`: an agent
    /// that silently loses part of its task, before the answer or while
    /// writing it, does worse than one that stops and says the context is
    /// full.
    pub fn request(&self, model: &str, can_think: bool) -> ChatRequest {
        let mut messages: Vec<ChatMessage> = Vec::with_capacity(self.messages.len() + 1);
        if self.tools.is_some() {
            messages.push(ChatMessage {
                role: Role::System.name().to_owned(),
                content: crate::agent::INSTRUCTIONS.to_owned(),
                ..Default::default()
            });
        }
        // Notices go in front of the next user message instead of on their
        // own: many chat templates refuse two user messages in a row.
        let mut notices: Vec<&str> = Vec::new();
        for message in self.messages.iter().filter(|m| m.is_sent()) {
            if message.notice {
                notices.push(&message.content);
                continue;
            }
            let mut wire = message.to_wire();
            if !notices.is_empty() && message.role == Role::User {
                notices.push(&message.content);
                wire.content = notices.join("\n\n");
                notices.clear();
            }
            messages.push(wire);
        }
        // Notices after the last user message (none in practice).
        messages.extend(notices.into_iter().map(|n| ChatMessage {
            role: Role::User.name().to_owned(),
            content: n.to_owned(),
            ..Default::default()
        }));
        ChatRequest {
            model: model.to_owned(),
            messages,
            think: self.think_setting(can_think),
            options: self.context.map(|n| ChatOptions { num_ctx: Some(n) }),
            tools: self.tools.is_some().then(crate::agent::tools::definitions),
            truncate: self.tools.is_some().then_some(false),
            shift: self.tools.is_some().then_some(false),
        }
    }

    /// What to send as `think`. Some models that don't list the
    /// "thinking" ability reason anyway when not told otherwise (gemma4
    /// imported from a GGUF does: its own template turns it on), and Ollama
    /// can't turn it on for them, only off. In a chat with tools that
    /// reasoning costs tool calls: such a model often reasons about a call
    /// and then never makes it. So tool chats turn it off.
    fn think_setting(&self, can_think: bool) -> Option<bool> {
        if can_think {
            Some(self.think)
        } else if self.tools.is_some() {
            Some(false)
        } else {
            None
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
        // Chats with tools never drop messages; a full context is an
        // error instead.
        if self.tools.is_some() {
            return 0;
        }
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
    /// The conversation's own context.
    Chat,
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
            LimitSource::Chat => "chat",
            LimitSource::Loaded => "loaded",
            LimitSource::Modelfile => "modelfile",
            LimitSource::Server => "server",
            LimitSource::Default => "default",
        }
    }
}

/// The context a conversation's next answer gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextLimit {
    pub tokens: u64,
    pub source: LimitSource,
    /// The wanted context was more than the model was trained for, so
    /// `tokens` is the model's maximum.
    pub capped: bool,
}

/// What Ollama knows about a model's context, for [`pick_limit`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContextFacts {
    /// What the model is loaded with now, if it is.
    pub loaded: Option<u64>,
    /// The model's own `num_ctx` parameter.
    pub modelfile: Option<u64>,
    /// The server's `OLLAMA_CONTEXT_LENGTH`.
    pub server: Option<u64>,
    /// Ollama's default for this machine's VRAM.
    pub default: u64,
    /// The model's trained context, from its GGUF metadata.
    pub trained: Option<u64>,
}

/// Picks the context for the next answer in a conversation that asks for
/// `chat` (its own context, if any).
///
/// Ollama reloads the model whenever a request's context differs from the
/// loaded one, including a request with no context after one with, so
/// what is loaded now says little about the next answer. Known settings
/// come first: the chat's, the model's `num_ctx`, the server's. What is
/// loaded only beats Ollama's VRAM-based default, which is a guess when
/// the server's settings can't be read.
pub fn pick_limit(chat: Option<u64>, facts: &ContextFacts) -> ContextLimit {
    let (wanted, source) = if let Some(n) = chat {
        (n, LimitSource::Chat)
    } else if let Some(n) = facts.modelfile {
        (n, LimitSource::Modelfile)
    } else if let Some(n) = facts.server {
        (n, LimitSource::Server)
    } else if let Some(n) = facts.loaded {
        // Already what Ollama settled on, cap included.
        return ContextLimit {
            tokens: n,
            source: LimitSource::Loaded,
            capped: false,
        };
    } else {
        (facts.default, LimitSource::Default)
    };
    // Ollama caps a request at what the model was trained for.
    match facts.trained {
        Some(t) if t < wanted => ContextLimit {
            tokens: t,
            source,
            capped: true,
        },
        _ => ContextLimit {
            tokens: wanted,
            source,
            capped: false,
        },
    }
}

/// The context `model` was trained for, from its metadata.
pub fn trained_context(show: &ModelShow) -> Option<u64> {
    show.model_info
        .get("general.architecture")
        .and_then(|a| a.as_str())
        .and_then(|arch| show.model_info.get(&format!("{arch}.context_length")))
        .and_then(|v| v.as_u64())
        .filter(|&t| t > 0)
}

/// How many tokens of context a conversation with `model` gets; see
/// [`pick_limit`]. `chat` is the conversation's own context, and
/// `server_context` the server's `OLLAMA_CONTEXT_LENGTH`, when known.
pub async fn context_limit(
    client: &Client,
    model: &str,
    chat: Option<u64>,
    server_context: Option<u64>,
) -> Result<(ContextLimit, ContextFacts), OllamaError> {
    let running = client.running_models().await?;
    let show = client.show(model).await?;
    let mut facts = ContextFacts {
        loaded: running
            .iter()
            .find(|m| m.name == model && m.context_length > 0)
            .map(|m| m.context_length),
        modelfile: show.parameter("num_ctx").and_then(|v| v.parse().ok()),
        server: server_context.filter(|&c| c > 0),
        default: 0,
        trained: trained_context(&show),
    };
    let vram = hardware::gpus().await.first().map_or(0, |g| g.total);
    facts.default = estimate::ollama_default_context(vram);
    Ok((pick_limit(chat, &facts), facts))
}

/// What kind of failure an answer ran into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProblemKind {
    /// No server answers; the page already offers to start one.
    NoServer,
    /// Ollama answered with an error, whose cause is often in its log.
    Ollama,
    /// The conversation no longer fits the context (chats with tools,
    /// which never drop messages). The page links to the context setting.
    ContextFull,
    Other,
}

impl ProblemKind {
    pub fn name(self) -> &'static str {
        match self {
            ProblemKind::NoServer => "noServer",
            ProblemKind::Ollama => "ollama",
            ProblemKind::ContextFull => "contextFull",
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
        OllamaError::Api { message, .. } if is_context_full(message) => Problem {
            kind: ProblemKind::ContextFull,
            message: "The conversation no longer fits in the model's context.".into(),
            hint: Some("Chats with tools never drop earlier messages, since the model would lose track of its task. Give this chat a larger context, or start a new chat for the next task.".into()),
        },
        OllamaError::Api { message, .. }
            if message.contains("does not support") && message.contains("tools") =>
        {
            Problem {
                kind: ProblemKind::Ollama,
                message: "This model can't call tools.".into(),
                hint: Some("Choose a model that lists tools among its abilities, or turn Tools off for this chat.".into()),
            }
        }
        // llama-server could not read the call the model wrote: arguments
        // that aren't JSON, or output its parser gave up on.
        OllamaError::Api { message, .. }
            if message.contains("invalid tool call arguments")
                || message.contains("levels deep") =>
        {
            Problem {
                kind: ProblemKind::Ollama,
                message: "The model tried to call a tool but wrote the call in a way Ollama could not read.".into(),
                hint: Some("Models do this now and then. Retry sends the same conversation again; if it keeps happening, try a larger model.".into()),
            }
        }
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

/// Ollama's two wordings for a prompt that doesn't fit the context, from
/// llama.cpp's server and from Ollama's own check.
fn is_context_full(message: &str) -> bool {
    message.contains("exceeds the available context size")
        || message.contains("the prompt is longer than the context length")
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
    fn a_chat_context_is_saved_and_sent_as_num_ctx() {
        let mut c = Conversation::new(Some("gemma4".into()));
        c.push_user("hi");
        // Files written before chats had their own context still open.
        let json = serde_json::to_string(&c).unwrap();
        assert!(!json.contains("\"context\""));
        let back: Conversation = serde_json::from_str(&json).unwrap();
        assert_eq!(back.context, None);
        let request = serde_json::to_value(c.request("gemma4", false)).unwrap();
        assert!(request.get("options").is_none());

        c.context = Some(16384);
        let back: Conversation = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back.context, Some(16384));
        let request = serde_json::to_value(c.request("gemma4", false)).unwrap();
        assert_eq!(request["options"], serde_json::json!({ "num_ctx": 16384 }));
    }

    #[test]
    fn plain_chats_send_no_tools_and_stay_version_1() {
        let mut c = Conversation::new(Some("gemma4".into()));
        c.push_user("hi");
        let request = serde_json::to_value(c.request("gemma4", false)).unwrap();
        assert!(request.get("tools").is_none());
        assert!(request.get("truncate").is_none());
        assert!(request.get("shift").is_none());
        assert_eq!(request["messages"][0]["role"], "user");
        assert_eq!(c.format_version(), 1);
    }

    #[test]
    fn tool_chats_get_instructions_tools_and_no_truncation() {
        let mut c = Conversation::new(Some("qwen3".into()));
        c.set_workspace(Some(Path::new("/home/me/project")));
        // Turning tools on before the first message tells the model nothing.
        assert!(c.messages.is_empty());
        assert_eq!(c.format_version(), 2);
        c.push_user("What is here?");
        c.push(Message {
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "list_directory".into(),
                arguments: serde_json::Map::new(),
            }],
            ..answer("", 10, 2)
        });
        let r = c.request("qwen3", false);
        assert_eq!(r.messages[0].role, "system");
        assert_eq!(r.messages[0].content, crate::agent::INSTRUCTIONS);
        assert_eq!(r.truncate, Some(false));
        assert_eq!(r.shift, Some(false));
        assert!(r.tools.is_some());
        // An answer with calls but no text is still sent.
        assert_eq!(r.messages.len(), 3);
        assert_eq!(r.messages[2].tool_calls[0].function.name, "list_directory");
        // Nothing is ever dropped, so every message stays visible.
        assert_eq!(c.first_visible(1), 0);
    }

    #[test]
    fn a_workspace_move_is_told_with_the_next_message() {
        let mut c = Conversation::new(None);
        c.set_workspace(Some(Path::new("/home/me/one")));
        c.push_user("hi");
        c.push(answer("hello", 10, 2));
        c.edits_allowed = true;
        c.set_workspace(Some(Path::new("/home/me/two")));
        assert!(!c.edits_allowed);
        c.push_user("And now?");
        let r = c.request("m", false);
        let last = r.messages.last().unwrap();
        assert_eq!(last.role, "user");
        assert!(
            last.content.contains("folder one to the folder two"),
            "{}",
            last.content
        );
        assert!(last.content.ends_with("And now?"));
        // Never two user messages in a row, and the full path stays private.
        assert_eq!(r.messages.len(), 4);
        assert!(!last.content.contains("/home/me"));
        // Choosing the same folder again records nothing.
        let before = c.messages.len();
        c.set_workspace(Some(Path::new("/home/me/two")));
        assert_eq!(c.messages.len(), before);
    }

    #[test]
    fn tool_results_round_trip_with_their_record() {
        let mut c = Conversation::new(None);
        c.set_workspace(Some(Path::new("/home/me/project")));
        c.push(Message::tool_result(
            "Error: not found",
            ToolRecord {
                call_id: "c1".into(),
                name: "read_file".into(),
                title: "Read a.txt".into(),
                kind: Kind::Read,
                outcome: Outcome::Failed,
                approval: Approval::NotNeeded,
                diff: None,
            },
        ));
        let json = serde_json::to_string(&c).unwrap();
        assert!(json.contains("\"outcome\":\"failed\""));
        assert!(json.contains("\"approval\":\"not_needed\""));
        assert!(!json.contains("edits_allowed"));
        let back: Conversation = serde_json::from_str(&json).unwrap();
        assert_eq!(back, c);
    }

    fn facts() -> ContextFacts {
        ContextFacts {
            loaded: Some(8192),
            modelfile: Some(6144),
            server: Some(5120),
            default: 4096,
            trained: Some(131072),
        }
    }

    #[test]
    fn known_settings_come_before_what_is_loaded() {
        let pick = |chat, f: &ContextFacts| {
            let l = pick_limit(chat, f);
            (l.tokens, l.source)
        };
        let mut f = facts();
        // The next message reloads the model with the chat's choice.
        assert_eq!(pick(Some(32768), &f), (32768, LimitSource::Chat));
        // Another chat may have loaded it at 8192; this one gets 6144.
        assert_eq!(pick(None, &f), (6144, LimitSource::Modelfile));
        f.modelfile = None;
        assert_eq!(pick(None, &f), (5120, LimitSource::Server));
        f.server = None;
        // Better than guessing from VRAM.
        assert_eq!(pick(None, &f), (8192, LimitSource::Loaded));
        f.loaded = None;
        assert_eq!(pick(None, &f), (4096, LimitSource::Default));
    }

    #[test]
    fn a_context_past_the_trained_one_is_capped() {
        let f = ContextFacts {
            trained: Some(8192),
            ..facts()
        };
        let capped = pick_limit(Some(32768), &f);
        assert_eq!((capped.tokens, capped.capped), (8192, true));
        let fits = pick_limit(Some(8192), &f);
        assert_eq!((fits.tokens, fits.capped), (8192, false));
        // Unknown training length: trust the choice.
        let unknown = ContextFacts { trained: None, ..f };
        assert_eq!(pick_limit(Some(32768), &unknown).tokens, 32768);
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
    fn explains_a_full_context_and_bad_tool_calls() {
        let api = |message: &str| OllamaError::Api {
            status: 400,
            message: message.into(),
        };
        for message in [
            "request (9000 tokens) exceeds the available context size (8192 tokens), try increasing it",
            "the prompt is longer than the context length currently available to the model; shorten the prompt",
        ] {
            assert_eq!(problem(&api(message)).kind, ProblemKind::ContextFull);
        }
        let p = problem(&api(
            "llama-server returned invalid tool call arguments for \"edit_file\": unexpected end of JSON input",
        ));
        assert_eq!(p.kind, ProblemKind::Ollama);
        assert!(p.message.contains("could not read"));
        let p = problem(&api(
            "registry.ollama.ai/library/gemma3:latest does not support tools",
        ));
        assert_eq!(p.message, "This model can't call tools.");
        let p = problem(&api(
            "llama-server chat error: map[code:500 message:input is nested more than 64 levels deep type:server_error]",
        ));
        assert!(p.message.contains("could not read"), "{}", p.message);
    }

    #[test]
    fn tool_chats_turn_off_reasoning_the_model_cant_choose() {
        let mut c = Conversation::new(None);
        c.push_user("hi");
        // A plain chat leaves such a model alone.
        assert_eq!(c.request("gemma4", false).think, None);
        // With tools it is turned off, which Ollama accepts for any model.
        c.set_workspace(Some(Path::new("/home/me/project")));
        assert_eq!(c.request("gemma4", false).think, Some(false));
        // A model that can think still follows the Think switch.
        assert_eq!(c.request("qwen3", true).think, Some(true));
        c.think = false;
        assert_eq!(c.request("qwen3", true).think, Some(false));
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
