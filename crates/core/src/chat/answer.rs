//! Collects a streamed answer and times it.
//!
//! The answer lives outside the request future on purpose: stopping an
//! answer drops the request, and what arrived so far must survive that.

use std::time::{Duration, Instant};

use super::{Message, Role, Stats, ToolCall};
use crate::ollama::{self, ChatDelta, ChatDone};

#[derive(Debug, Clone)]
pub struct Answer {
    model: String,
    sent: Instant,
    first_token: Option<Duration>,
    thinking_started: Option<Duration>,
    thinking_ended: Option<Duration>,
    pub thinking: String,
    pub content: String,
    pub tool_calls: Vec<ollama::ToolCall>,
}

impl Answer {
    /// Starts the clock: call it just before sending the request.
    pub fn new(model: impl Into<String>) -> Self {
        Self::started_at(model, Instant::now())
    }

    fn started_at(model: impl Into<String>, sent: Instant) -> Self {
        Answer {
            model: model.into(),
            sent,
            first_token: None,
            thinking_started: None,
            thinking_ended: None,
            thinking: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        }
    }

    pub fn push(&mut self, delta: &ChatDelta) {
        self.push_at(delta, Instant::now());
    }

    fn push_at(&mut self, delta: &ChatDelta, at: Instant) {
        let elapsed = at.saturating_duration_since(self.sent);
        self.first_token.get_or_insert(elapsed);
        if !delta.thinking.is_empty() {
            self.thinking_started.get_or_insert(elapsed);
            self.thinking.push_str(&delta.thinking);
        }
        if !delta.content.is_empty() {
            if self.thinking_started.is_some() {
                self.thinking_ended.get_or_insert(elapsed);
            }
            self.content.push_str(&delta.content);
        }
        self.tool_calls.extend(delta.tool_calls.iter().cloned());
    }

    /// Whether the model is still thinking, for "Thinking…" in the UI.
    pub fn is_thinking(&self) -> bool {
        self.thinking_started.is_some() && self.thinking_ended.is_none()
    }

    /// Seconds spent thinking so far, or in total once text started.
    pub fn thinking_time(&self) -> Option<Duration> {
        let start = self.thinking_started?;
        let end = self.thinking_ended.unwrap_or_else(|| self.sent.elapsed());
        Some(end.saturating_sub(start))
    }

    pub fn waiting_for_first_token(&self) -> bool {
        self.first_token.is_none()
    }

    pub fn elapsed(&self) -> Duration {
        self.sent.elapsed()
    }

    /// The finished message. `done` is `None` when the answer was stopped
    /// or failed part-way, which marks it as stopped.
    pub fn finish(self, done: Option<&ChatDone>) -> Message {
        self.finish_at(done, Instant::now())
    }

    /// Like [`finish`](Self::finish), giving calls without an id one
    /// made from `id_prefix` and their position, since the results must
    /// name the call they answer.
    pub fn finish_with_ids(self, done: Option<&ChatDone>, id_prefix: &str) -> Message {
        let mut message = self.finish(done);
        for (i, call) in message.tool_calls.iter_mut().enumerate() {
            if call.id.is_empty() {
                call.id = format!("{id_prefix}{i}");
            }
        }
        message
    }

    fn finish_at(self, done: Option<&ChatDone>, at: Instant) -> Message {
        let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let elapsed = at.saturating_duration_since(self.sent);
        let thinking_ms = self
            .thinking_started
            .map(|start| ms(self.thinking_ended.unwrap_or(elapsed).saturating_sub(start)));
        let stats = Stats {
            prompt_tokens: done.map_or(0, |d| d.prompt_eval_count),
            output_tokens: done.map_or(0, |d| d.eval_count),
            first_token_ms: self.first_token.map_or(0, ms),
            thinking_ms,
            generation_ms: done.map_or(0, |d| d.eval_duration / 1_000_000),
            load_ms: done.map_or(0, |d| d.load_duration / 1_000_000),
            done_reason: done.map(|d| d.done_reason.clone()).unwrap_or_default(),
        };
        let tool_calls = self
            .tool_calls
            .into_iter()
            .map(|c| ToolCall {
                id: c.id,
                name: c.function.name,
                arguments: c.function.arguments,
            })
            .collect();
        Message {
            role: Role::Assistant,
            content: self.content,
            tool_calls,
            thinking: self.thinking,
            model: Some(self.model),
            stopped: done.is_none(),
            // A stopped answer has no counts; keep it out of the meter.
            stats: done.is_some().then_some(stats),
            ..Message::user("")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delta(thinking: &str, content: &str) -> ChatDelta {
        ChatDelta {
            thinking: thinking.into(),
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn times_thinking_and_the_first_token() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let mut a = Answer::started_at("qwen", t0);
        assert!(a.waiting_for_first_token());
        a.push_at(&delta("Let me ", ""), at(800));
        a.push_at(&delta("think.", ""), at(900));
        assert!(a.is_thinking());
        a.push_at(&delta("", "Hi"), at(3800));
        a.push_at(&delta("", " there"), at(3900));
        assert!(!a.is_thinking());

        let done = ChatDone {
            done_reason: "stop".into(),
            prompt_eval_count: 20,
            eval_count: 40,
            eval_duration: 2_000_000_000,
            load_duration: 500_000_000,
            ..Default::default()
        };
        let m = a.finish_at(Some(&done), at(4000));
        assert_eq!(m.content, "Hi there");
        assert_eq!(m.thinking, "Let me think.");
        assert_eq!(m.model.as_deref(), Some("qwen"));
        assert!(!m.stopped);
        let s = m.stats.unwrap();
        assert_eq!(s.first_token_ms, 800);
        assert_eq!(s.thinking_ms, Some(3000));
        assert_eq!((s.generation_ms, s.load_ms), (2000, 500));
        assert_eq!(s.tokens_per_second(), Some(20.0));
    }

    #[test]
    fn a_stopped_answer_keeps_its_text_but_no_counts() {
        let t0 = Instant::now();
        let mut a = Answer::started_at("gemma4", t0);
        a.push_at(&delta("", "Half an ans"), t0 + Duration::from_millis(500));
        let m = a.finish_at(None, t0 + Duration::from_millis(900));
        assert_eq!(m.content, "Half an ans");
        assert!(m.stopped);
        assert_eq!(m.stats, None);
        assert_eq!(m.role, Role::Assistant);
    }
}
