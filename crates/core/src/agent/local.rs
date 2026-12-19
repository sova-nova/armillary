//! The built-in agent: a model on Ollama, the tools in [`super::tools`],
//! and your approval for every change.
//!
//! One turn goes: send the conversation, stream the answer, run the calls
//! it makes in order (asking where needed), send the results back, and
//! repeat until the model answers without calling anything.

use std::collections::HashSet;

use super::tools::{self, Kind, Prepared};
use super::workspace::Workspace;
use super::{
    Agent, AgentError, CallInfo, CallResult, Decision, Frontend, REPLY_ATTEMPTS, STEP_LIMIT,
    StopReason, Update,
};
use crate::chat::{Answer, Approval, Conversation, Message, Outcome, Role, ToolCall, ToolRecord};
use crate::ollama::Client;

/// More output tokens than this with nothing delivered means the reply was
/// lost on the way. A model that really says nothing writes one or two.
const LOST_AFTER_TOKENS: u64 = 4;

/// What the model is told about a call that never ran.
const NOT_RUN: &str = "Not run: the user stopped before this call ran.";

/// Runs turns of one conversation, which must have tools on.
pub struct LocalAgent<'a> {
    client: &'a Client,
    conversation: &'a mut Conversation,
    model: String,
    can_think: bool,
}

impl<'a> LocalAgent<'a> {
    /// `can_think` is whether the model lists the "thinking" capability.
    pub fn new(
        client: &'a Client,
        conversation: &'a mut Conversation,
        model: impl Into<String>,
        can_think: bool,
    ) -> Self {
        LocalAgent {
            client,
            conversation,
            model: model.into(),
            can_think,
        }
    }

    async fn run(&mut self, mut frontend: Frontend) -> Result<StopReason, AgentError> {
        let result = self.turn(&mut frontend).await;
        // Withdrawn after the last change: it still ends with the turn.
        self.check_revoked(&frontend);
        result
    }

    fn check_revoked(&mut self, frontend: &Frontend) {
        if frontend.take_revoked() {
            self.conversation.edits_allowed = false;
        }
    }

    async fn turn(&mut self, frontend: &mut Frontend) -> Result<StopReason, AgentError> {
        let tools = self.conversation.tools.clone().ok_or(AgentError::NoTools)?;
        let ws = Workspace::open(&tools.workspace)?;
        // A turn that ended abruptly (the app quit mid-call) may have left
        // calls without results, which the model must not be sent.
        self.close_open_calls(frontend);
        let mut calls = 0;
        // Attempts at the reply being asked for now.
        let mut attempt = 1;
        loop {
            if frontend.is_cancelled() {
                return Ok(StopReason::Cancelled);
            }
            if calls >= STEP_LIMIT {
                return Ok(StopReason::MaxTurnRequests);
            }
            let request = self.conversation.request(&self.model, self.can_think);
            let mut answer = Answer::new(&self.model);
            let updates = frontend.updates.clone();
            let result = {
                let chat = self.client.chat(&request, |delta| {
                    if !delta.thinking.is_empty() {
                        let _ = updates.send(Update::Thought(delta.thinking.clone()));
                    }
                    if !delta.content.is_empty() {
                        let _ = updates.send(Update::Text(delta.content.clone()));
                    }
                    answer.push(&delta);
                });
                tokio::select! {
                    result = chat => Some(result),
                    // Dropping the request closes the connection, and
                    // Ollama stops generating.
                    () = frontend.cancelled() => None,
                }
            };
            let done = match result {
                Some(Ok(done)) => done,
                // What streamed before the error is left out, so a retry
                // starts the answer afresh.
                Some(Err(e)) => return Err(e.into()),
                None => {
                    if !answer.content.is_empty() || !answer.thinking.is_empty() {
                        let prefix = self.call_id_prefix();
                        self.conversation
                            .push(answer.finish_with_ids(None, &prefix));
                    }
                    self.close_open_calls(frontend);
                    return Ok(StopReason::Cancelled);
                }
            };
            let lost = answer.content.is_empty()
                && answer.thinking.is_empty()
                && answer.tool_calls.is_empty()
                && done.done_reason == "stop"
                && done.eval_count > LOST_AFTER_TOKENS;
            if lost && attempt < REPLY_ATTEMPTS {
                attempt += 1;
                frontend.send(Update::Retrying {
                    attempt,
                    attempts: REPLY_ATTEMPTS,
                });
                continue;
            }
            attempt = 1;
            frontend.send(Update::Usage {
                used: done.prompt_eval_count + done.eval_count,
            });
            let prefix = self.call_id_prefix();
            let message = answer.finish_with_ids(Some(&done), &prefix);
            let made = message.tool_calls.clone();
            self.conversation.push(message);
            if made.is_empty() {
                return Ok(if done.done_reason == "length" {
                    StopReason::MaxTokens
                } else {
                    StopReason::EndTurn
                });
            }
            for call in &made {
                if frontend.is_cancelled() || !self.run_call(&ws, call, frontend).await {
                    self.close_open_calls(frontend);
                    return Ok(StopReason::Cancelled);
                }
                calls += 1;
            }
        }
    }

    /// Runs one call, asking first where needed. Returns false if the
    /// turn was stopped while it waited; the call is then recorded as
    /// not run.
    async fn run_call(&mut self, ws: &Workspace, call: &ToolCall, frontend: &mut Frontend) -> bool {
        let proposal = match tools::prepare(ws, &call.name, &call.arguments) {
            Prepared::Done(output) => {
                frontend.send(Update::ToolCall(info(
                    call,
                    output.kind,
                    &output.title,
                    None,
                    false,
                )));
                self.record(
                    frontend,
                    call,
                    Entry::ran(output, None, Approval::NotNeeded),
                );
                return true;
            }
            Prepared::Ask(proposal) => proposal,
        };
        frontend.send(Update::ToolCall(info(
            call,
            proposal.kind,
            &proposal.title,
            proposal.diff.clone(),
            true,
        )));
        let unified = proposal.diff.as_ref().map(|d| d.unified.clone());
        let can_cover = proposal.kind == Kind::Edit && !proposal.secret;
        self.check_revoked(frontend);
        let approval = if can_cover && self.conversation.edits_allowed {
            Approval::ForChat
        } else {
            let decision = frontend
                .ask(
                    &call.id,
                    &proposal.title,
                    proposal.diff.clone(),
                    proposal.secret,
                    can_cover,
                )
                .await;
            match decision {
                None => {
                    let entry = Entry::not_run(proposal.kind, proposal.title.clone(), unified);
                    self.record(frontend, call, entry);
                    return false;
                }
                Some(Decision::AllowOnce) => Approval::Once,
                Some(Decision::AllowForChat) if can_cover => {
                    self.conversation.edits_allowed = true;
                    Approval::ForChat
                }
                Some(Decision::AllowForChat) => Approval::Once,
                Some(Decision::Decline { reason }) => {
                    let output = tools::declined(&proposal, reason.as_deref());
                    let entry = Entry {
                        outcome: Outcome::Declined,
                        ..Entry::ran(output, unified, Approval::No)
                    };
                    self.record(frontend, call, entry);
                    return true;
                }
            }
        };
        // A write runs to the end even if Stop is pressed meanwhile: it is
        // quick, and half of an allowed change would be worse.
        let output = tools::apply(ws, &proposal);
        self.record(frontend, call, Entry::ran(output, unified, approval));
        true
    }

    /// Adds a call's result to the conversation and tells the app.
    fn record(&mut self, frontend: &Frontend, call: &ToolCall, entry: Entry) {
        frontend.send(Update::ToolCallDone(CallResult {
            id: call.id.clone(),
            outcome: entry.outcome,
            approval: entry.approval,
            output: entry.text.clone(),
        }));
        self.conversation.push(Message::tool_result(
            entry.text,
            ToolRecord {
                call_id: call.id.clone(),
                name: call.name.clone(),
                title: entry.title,
                kind: entry.kind,
                outcome: entry.outcome,
                approval: entry.approval,
                diff: entry.diff,
            },
        ));
    }

    /// Records every call of the last answer that has no result yet as
    /// not run.
    fn close_open_calls(&mut self, frontend: &Frontend) {
        let Some(start) = self
            .conversation
            .messages
            .iter()
            .rposition(|m| m.role == Role::Assistant)
        else {
            return;
        };
        let answered: HashSet<String> = self.conversation.messages[start + 1..]
            .iter()
            .filter_map(|m| m.tool.as_ref().map(|t| t.call_id.clone()))
            .collect();
        let open: Vec<ToolCall> = self.conversation.messages[start]
            .tool_calls
            .iter()
            .filter(|c| !answered.contains(&c.id))
            .cloned()
            .collect();
        for call in open {
            let (kind, title) = tools::describe(&call.name, &call.arguments);
            self.record(frontend, &call, Entry::not_run(kind, title, None));
        }
    }

    /// Ids for calls Ollama sent without one, unique in the conversation.
    fn call_id_prefix(&self) -> String {
        format!("call_{}_", self.conversation.messages.len())
    }
}

/// How a call ended, before it is recorded.
struct Entry {
    kind: Kind,
    title: String,
    /// The unified diff, for changes.
    diff: Option<String>,
    outcome: Outcome,
    approval: Approval,
    /// What the model receives.
    text: String,
}

impl Entry {
    fn ran(output: tools::Output, diff: Option<String>, approval: Approval) -> Self {
        Entry {
            kind: output.kind,
            title: output.title,
            diff,
            outcome: if output.ok {
                Outcome::Completed
            } else {
                Outcome::Failed
            },
            approval,
            text: output.text,
        }
    }

    fn not_run(kind: Kind, title: String, diff: Option<String>) -> Self {
        Entry {
            kind,
            title,
            diff,
            outcome: Outcome::NotRun,
            approval: Approval::No,
            text: NOT_RUN.to_owned(),
        }
    }
}

fn info(
    call: &ToolCall,
    kind: Kind,
    title: &str,
    diff: Option<tools::Diff>,
    needs_approval: bool,
) -> CallInfo {
    CallInfo {
        id: call.id.clone(),
        name: call.name.clone(),
        kind,
        title: title.to_owned(),
        arguments: call.arguments.clone(),
        diff,
        needs_approval,
    }
}

impl Agent for LocalAgent<'_> {
    async fn prompt(&mut self, text: &str, frontend: Frontend) -> Result<StopReason, AgentError> {
        self.conversation.push_user(text);
        self.run(frontend).await
    }

    async fn resume(&mut self, frontend: Frontend) -> Result<StopReason, AgentError> {
        self.run(frontend).await
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::Mutex;

    use serde_json::{Value, json};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

    use super::*;
    use crate::agent::workspace::tests::Scratch;
    use crate::agent::{AgentError, Controls, PermissionRequest, connect};
    use crate::chat::Tools;

    /// Answers each chat request with the next scripted reply.
    struct Script(Mutex<VecDeque<String>>);

    impl Respond for Script {
        fn respond(&self, _: &Request) -> ResponseTemplate {
            let body = self.0.lock().unwrap().pop_front().expect("script ran out");
            ResponseTemplate::new(200).set_body_string(body)
        }
    }

    fn says(text: &str) -> String {
        format!(
            "{}\n{}\n",
            json!({"message": {"role": "assistant", "content": text}, "done": false}),
            json!({"message": {"role": "assistant", "content": ""}, "done": true,
                   "done_reason": "stop", "prompt_eval_count": 100, "eval_count": 10}),
        )
    }

    /// A reply with nothing in it, after the model wrote `tokens`.
    fn empty(tokens: u64) -> String {
        format!(
            "{}\n",
            json!({"message": {"role": "assistant", "content": ""}, "done": true,
                   "done_reason": "stop", "prompt_eval_count": 100, "eval_count": tokens})
        )
    }

    /// A reply that calls tools, which, as for imported models, come with
    /// the last line.
    fn calls(list: &[(&str, &str, Value)]) -> String {
        let calls: Vec<Value> = list
            .iter()
            .enumerate()
            .map(|(i, (id, name, args))| {
                json!({"id": id, "function": {"index": i, "name": name, "arguments": args}})
            })
            .collect();
        format!(
            "{}\n",
            json!({"message": {"role": "assistant", "content": "", "tool_calls": calls},
                   "done": true, "done_reason": "stop", "prompt_eval_count": 50, "eval_count": 5})
        )
    }

    struct Setup {
        server: MockServer,
        client: Client,
        scratch: Scratch,
        conversation: Conversation,
    }

    async fn setup(name: &str, replies: Vec<String>) -> Setup {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(Script(Mutex::new(replies.into())))
            .mount(&server)
            .await;
        let client = Client::new(server.uri().parse().unwrap()).unwrap();
        let scratch = Scratch::new(name);
        let mut conversation = Conversation::new(Some("qwen3".into()));
        conversation.set_workspace(Some(&scratch.dir.join("ws")));
        Setup {
            server,
            client,
            scratch,
            conversation,
        }
    }

    impl Setup {
        async fn bodies(&self) -> Vec<Value> {
            self.server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .map(|r| r.body_json().unwrap())
                .collect()
        }

        fn records(&self) -> Vec<&ToolRecord> {
            self.conversation
                .messages
                .iter()
                .filter_map(|m| m.tool.as_ref())
                .collect()
        }
    }

    /// Plays the app: notes what it hears and answers permission requests
    /// with `decide`, where `None` presses Stop.
    async fn drive(
        mut controls: Controls,
        mut decide: impl FnMut(&PermissionRequest) -> Option<Decision>,
    ) -> Vec<String> {
        let mut heard = Vec::new();
        while let Some(update) = controls.next().await {
            heard.push(match update {
                Update::Permission(request) => {
                    let note = format!("ask {}", request.title);
                    match decide(&request) {
                        Some(decision) => request.answer(decision),
                        None => controls.cancel(),
                    }
                    note
                }
                Update::Text(t) => format!("text {t}"),
                Update::Thought(t) => format!("thought {t}"),
                Update::ToolCall(c) => format!("call {}", c.title),
                Update::ToolCallDone(r) => format!("done {} {:?}", r.id, r.outcome),
                Update::Usage { used } => format!("usage {used}"),
                Update::Retrying { attempt, attempts } => format!("retry {attempt} of {attempts}"),
            });
        }
        heard
    }

    async fn turn(
        s: &mut Setup,
        text: &str,
        decide: impl FnMut(&PermissionRequest) -> Option<Decision>,
    ) -> (Result<StopReason, AgentError>, Vec<String>) {
        let (frontend, controls) = connect();
        let mut agent = LocalAgent::new(&s.client, &mut s.conversation, "qwen3", false);
        tokio::join!(agent.prompt(text, frontend), drive(controls, decide))
    }

    fn never_asked(r: &PermissionRequest) -> Option<Decision> {
        panic!("asked about {}", r.title)
    }

    #[tokio::test]
    async fn reads_run_without_asking_and_their_results_go_back() {
        let mut s = setup(
            "loop-read",
            vec![
                calls(&[("c1", "list_directory", json!({"path": "."}))]),
                says("There is a src folder."),
            ],
        )
        .await;
        let (result, heard) = turn(&mut s, "What is here?", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(
            heard,
            [
                "usage 55",
                "call Listed .",
                "done c1 Completed",
                "text There is a src folder.",
                "usage 110"
            ]
        );
        let roles: Vec<_> = s.conversation.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        assert_eq!(s.records()[0].approval, Approval::NotNeeded);

        let bodies = s.bodies().await;
        assert_eq!(bodies.len(), 2);
        let first = &bodies[0];
        assert_eq!(first["messages"][0]["role"], "system");
        assert_eq!(first["messages"][0]["content"], crate::agent::INSTRUCTIONS);
        assert_eq!(first["tools"].as_array().unwrap().len(), 5);
        assert_eq!(first["truncate"], false);
        // The result goes back naming its call.
        let result = bodies[1]["messages"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .clone();
        assert_eq!(result["role"], "tool");
        assert_eq!(result["tool_call_id"], "c1");
        assert_eq!(result["tool_name"], "list_directory");
        assert!(result["content"].as_str().unwrap().contains("src/"));
        let call = &bodies[1]["messages"][2];
        assert_eq!(call["tool_calls"][0]["function"]["name"], "list_directory");
    }

    #[tokio::test]
    async fn a_lost_reply_is_asked_for_again() {
        let mut s = setup(
            "loop-lost",
            vec![
                calls(&[("c1", "list_directory", json!({"path": "."}))]),
                empty(40),
                says("There is a src folder."),
            ],
        )
        .await;
        let (result, heard) = turn(&mut s, "What is here?", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(
            heard,
            [
                "usage 55",
                "call Listed .",
                "done c1 Completed",
                "retry 2 of 3",
                "text There is a src folder.",
                "usage 110"
            ]
        );
        // The lost reply leaves nothing behind, and the request goes again
        // unchanged.
        let roles: Vec<_> = s.conversation.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        let bodies = s.bodies().await;
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[1], bodies[2]);
    }

    #[tokio::test]
    async fn gives_up_after_three_lost_replies_and_keeps_the_last() {
        let mut s = setup("loop-lost-thrice", vec![empty(40), empty(41), empty(42)]).await;
        let (result, heard) = turn(&mut s, "What is here?", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(heard, ["retry 2 of 3", "retry 3 of 3", "usage 142"]);
        let last = s.conversation.messages.last().unwrap();
        assert_eq!(last.role, Role::Assistant);
        assert!(last.content.is_empty());
        assert_eq!(s.bodies().await.len(), 3);
    }

    #[tokio::test]
    async fn a_reply_that_says_nothing_is_not_retried() {
        let mut s = setup("loop-quiet", vec![empty(1)]).await;
        let (result, heard) = turn(&mut s, "What is here?", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(heard, ["usage 101"]);
        assert_eq!(s.bodies().await.len(), 1);
    }

    #[tokio::test]
    async fn changes_wait_for_approval_and_a_decline_says_why() {
        let mut s = setup(
            "loop-approve",
            vec![
                calls(&[
                    ("c1", "write_file", json!({"path": "notes.txt", "content": "hi\n"})),
                    (
                        "c2",
                        "edit_file",
                        json!({"path": "src/main.rs", "old_text": "fn main() {}", "new_text": "fn main() { panic!() }"}),
                    ),
                ]),
                says("Done."),
            ],
        )
        .await;
        let mut asked = Vec::new();
        let (result, _) = turn(&mut s, "Make notes", |r| {
            asked.push((r.title.clone(), r.offer_for_chat, r.diff.is_some()));
            Some(if r.call_id == "c1" {
                Decision::AllowOnce
            } else {
                Decision::Decline {
                    reason: Some("leave main alone".into()),
                }
            })
        })
        .await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(
            asked,
            [
                ("Create notes.txt".to_owned(), true, true),
                ("Edit src/main.rs".to_owned(), true, true)
            ]
        );
        let ws = s.scratch.dir.join("ws");
        assert_eq!(fs::read_to_string(ws.join("notes.txt")).unwrap(), "hi\n");
        assert_eq!(
            fs::read_to_string(ws.join("src/main.rs")).unwrap(),
            "fn main() {}\n"
        );
        let records = s.records();
        assert_eq!(
            (records[0].outcome, records[0].approval),
            (Outcome::Completed, Approval::Once)
        );
        assert_eq!(
            (records[1].outcome, records[1].approval),
            (Outcome::Declined, Approval::No)
        );
        // The diff that was shown is kept with the record.
        assert!(
            records[1]
                .diff
                .as_ref()
                .unwrap()
                .contains("+fn main() { panic!() }")
        );
        let declined = &s.conversation.messages[3].content;
        assert!(declined.contains("declined"), "{declined}");
        assert!(declined.contains("leave main alone"), "{declined}");
        assert!(!s.conversation.edits_allowed);
    }

    #[tokio::test]
    async fn allowing_edits_for_the_chat_covers_later_edits_but_not_secrets() {
        let mut s = setup(
            "loop-for-chat",
            vec![
                calls(&[("c1", "write_file", json!({"path": "a.txt", "content": "a"}))]),
                calls(&[("c2", "write_file", json!({"path": "b.txt", "content": "b"}))]),
                calls(&[("c3", "read_file", json!({"path": ".env"}))]),
                says("Done."),
            ],
        )
        .await;
        fs::write(s.scratch.dir.join("ws/.env"), "TOKEN=1\n").unwrap();
        let mut asked = Vec::new();
        let (result, _) = turn(&mut s, "Write two files", |r| {
            asked.push((r.call_id.clone(), r.secret, r.offer_for_chat));
            Some(Decision::AllowForChat)
        })
        .await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        // b.txt ran without asking; the secret file was asked about, and
        // "for this chat" wasn't offered for it.
        assert_eq!(
            asked,
            [
                ("c1".to_owned(), false, true),
                ("c3".to_owned(), true, false)
            ]
        );
        assert!(s.scratch.dir.join("ws/b.txt").exists());
        let approvals: Vec<_> = s.records().iter().map(|r| r.approval).collect();
        assert_eq!(
            approvals,
            [Approval::ForChat, Approval::ForChat, Approval::Once]
        );
        assert!(s.conversation.edits_allowed);
        // A different folder starts over.
        s.conversation
            .set_workspace(Some(&s.scratch.dir.join("ws/src")));
        assert!(!s.conversation.edits_allowed);
    }

    #[tokio::test]
    async fn allowing_edits_can_be_withdrawn_during_the_turn() {
        let mut s = setup(
            "loop-revoke",
            vec![
                calls(&[("c1", "write_file", json!({"path": "a.txt", "content": "a"}))]),
                calls(&[("c2", "write_file", json!({"path": "b.txt", "content": "b"}))]),
                says("Done."),
            ],
        )
        .await;
        let (frontend, mut controls) = connect();
        let mut agent = LocalAgent::new(&s.client, &mut s.conversation, "qwen3", false);
        let drive = async {
            let mut asked = Vec::new();
            while let Some(update) = controls.next().await {
                match update {
                    Update::Permission(r) => {
                        let first = r.call_id == "c1";
                        asked.push(r.call_id.clone());
                        r.answer(if first {
                            Decision::AllowForChat
                        } else {
                            Decision::Decline { reason: None }
                        });
                    }
                    // Withdrawn as soon as the first change is done.
                    Update::ToolCallDone(r) if r.id == "c1" => controls.revoke_edits(),
                    _ => {}
                }
            }
            asked
        };
        let (result, asked) = tokio::join!(agent.prompt("Write", frontend), drive);
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        // b.txt was asked about again, and the chat no longer allows edits.
        assert_eq!(asked, ["c1", "c2"]);
        assert!(!s.scratch.dir.join("ws/b.txt").exists());
        assert!(!s.conversation.edits_allowed);
    }

    #[tokio::test]
    async fn stopping_while_asked_runs_nothing_more() {
        let mut s = setup(
            "loop-stop",
            vec![calls(&[
                ("c1", "write_file", json!({"path": "a.txt", "content": "a"})),
                ("c2", "list_directory", json!({})),
            ])],
        )
        .await;
        let (result, heard) = turn(&mut s, "Write", |_| None).await;
        assert_eq!(result.unwrap(), StopReason::Cancelled);
        assert!(!s.scratch.dir.join("ws/a.txt").exists());
        let outcomes: Vec<_> = s
            .records()
            .iter()
            .map(|r| (r.title.as_str(), r.outcome))
            .collect();
        assert_eq!(
            outcomes,
            [
                ("Create a.txt", Outcome::NotRun),
                ("List .", Outcome::NotRun)
            ]
        );
        assert!(heard.contains(&"done c2 NotRun".to_owned()), "{heard:?}");
        assert_eq!(s.bodies().await.len(), 1);
        // Every call has a result, so the next message can be sent.
        let request = s.conversation.request("qwen3", false);
        let tool_ids: Vec<_> = request
            .messages
            .iter()
            .filter_map(|m| m.tool_call_id.as_deref())
            .collect();
        assert_eq!(tool_ids, ["c1", "c2"]);
    }

    #[tokio::test]
    async fn pauses_after_the_step_limit_and_resumes() {
        let mut replies: Vec<String> = (0..STEP_LIMIT)
            .map(|i| calls(&[(&format!("c{i}"), "list_directory", json!({}))]))
            .collect();
        replies.push(says("Enough looking."));
        let mut s = setup("loop-limit", replies).await;
        let (result, _) = turn(&mut s, "Look around", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::MaxTurnRequests);
        assert_eq!(s.bodies().await.len(), STEP_LIMIT);

        let (frontend, controls) = connect();
        let mut agent = LocalAgent::new(&s.client, &mut s.conversation, "qwen3", false);
        let (result, _) = tokio::join!(agent.resume(frontend), drive(controls, never_asked));
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        assert_eq!(s.bodies().await.len(), STEP_LIMIT + 1);
    }

    #[tokio::test]
    async fn calls_without_an_id_get_one() {
        let mut s = setup(
            "loop-ids",
            vec![calls(&[("", "list_directory", json!({}))]), says("ok")],
        )
        .await;
        let (result, _) = turn(&mut s, "hi", never_asked).await;
        assert_eq!(result.unwrap(), StopReason::EndTurn);
        let id = &s.conversation.messages[1].tool_calls[0].id;
        assert_eq!(id, "call_1_0");
        assert_eq!(&s.records()[0].call_id, id);
    }

    #[tokio::test]
    async fn a_failed_request_leaves_the_conversation_ready_to_retry() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(500).set_body_json(json!({
                "error": "llama-server returned invalid tool call arguments for \"edit_file\": unexpected end of JSON input"
            })))
            .mount(&server)
            .await;
        let client = Client::new(server.uri().parse().unwrap()).unwrap();
        let scratch = Scratch::new("loop-error");
        let mut conversation = Conversation::new(None);
        conversation.set_workspace(Some(&scratch.dir.join("ws")));
        let (frontend, controls) = connect();
        let mut agent = LocalAgent::new(&client, &mut conversation, "qwen3", false);
        let (result, _) = tokio::join!(
            agent.prompt("Fix it", frontend),
            drive(controls, never_asked)
        );
        let problem = result.unwrap_err().problem();
        assert!(
            problem.message.contains("could not read"),
            "{}",
            problem.message
        );
        assert!(problem.hint.unwrap().contains("Retry"));
        let roles: Vec<_> = conversation.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [Role::User]);
    }

    #[tokio::test]
    async fn needs_tools_and_a_usable_folder() {
        let client = Client::new("http://127.0.0.1:9".parse().unwrap()).unwrap();
        let mut conversation = Conversation::new(None);
        let (frontend, _controls) = connect();
        let result = LocalAgent::new(&client, &mut conversation, "m", false)
            .prompt("hi", frontend)
            .await;
        assert!(matches!(result, Err(AgentError::NoTools)));

        conversation.tools = Some(Tools {
            workspace: "/nonexistent/armillary-test".into(),
        });
        let (frontend, _controls) = connect();
        let result = LocalAgent::new(&client, &mut conversation, "m", false)
            .resume(frontend)
            .await;
        let err = result.unwrap_err();
        assert!(matches!(err, AgentError::Workspace(_)));
        assert!(err.problem().hint.unwrap().contains("Choose the folder"));
    }
}
