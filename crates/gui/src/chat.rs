//! The Chat page: conversations with one model at a time, streamed as
//! the model writes, saved as they grow.
//!
//! A worker thread owns the open conversation and talks to Ollama and
//! the store; QML only shows what it publishes and sends commands. While
//! an answer streams, the worker also listens for Stop, and sends the
//! growing text to the page a few times a second instead of on every
//! token.
//!
//! A chat with tools on runs its turns through an [`Agent`]: the page
//! then sees the turn as it happens, answers and tool calls in order.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::time::{Duration, Instant};

use armillary_core::agent::tools::Kind;
use armillary_core::agent::workspace::Workspace;
use armillary_core::agent::{
    self, Agent, CallInfo, Decision, INSTRUCTIONS, LocalAgent, PermissionRequest, STEP_LIMIT,
    StopReason, Update,
};
use armillary_core::chat::{
    self, Answer, Approval, ChatSettings, ContextFacts, Conversation, ConversationStore, JsonStore,
    Message, Outcome, ProblemKind, Role, ToolCall, ToolRecord, markdown_with_line_breaks,
};
use armillary_core::ollama::{self, ChatDone, Client, OllamaError};
use cxx_qt::{CxxQtThread, CxxQtType, Threading};
use cxx_qt_lib::QString;
use serde_json::{Value, json};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

/// How often a streaming answer is sent to the page.
const STREAM_FLUSH: Duration = Duration::from_millis(60);

#[cxx_qt::bridge]
pub mod qobject {
    unsafe extern "C++" {
        include!("cxx-qt-lib/qstring.h");
        type QString = cxx_qt_lib::QString;
    }

    #[auto_cxx_name]
    extern "RustQt" {
        #[qobject]
        #[qml_element]
        /// Installed model names, as a JSON array.
        #[qproperty(QString, models)]
        /// Saved conversations, newest first: `[{id, title, updatedAt, model}]`.
        #[qproperty(QString, conversations)]
        /// The open conversation; see `Worker::conversation_json`.
        #[qproperty(QString, conversation)]
        /// The answer being written: `{content, thinking, waiting, elapsedMs}`,
        /// or `{}` when none is.
        #[qproperty(QString, live)]
        #[qproperty(bool, busy)]
        /// Whether the open conversation's model can think (and so
        /// accepts the thinking switch).
        #[qproperty(bool, can_think)]
        /// Whether the open conversation's model can call tools (and so
        /// gets the Tools switch).
        #[qproperty(bool, can_use_tools)]
        /// The last problem: `{message, hint, kind, at}` or `{}`. `at`
        /// tells repeated errors apart.
        #[qproperty(QString, error)]
        /// Context use: `{used, limit, source, capped, firstVisible,
        /// chatContext, modelDefault, trained}`; `used` is
        /// null before the first answer.
        #[qproperty(QString, meter)]
        /// The server's OLLAMA_CONTEXT_LENGTH, set by QML from the Server
        /// page; 0 when unknown or unset.
        #[qproperty(i32, server_context)]
        /// Whether the open conversation is saved on disk as it grows.
        #[qproperty(bool, saved)]
        /// Whether new chats are saved: the app-wide default.
        #[qproperty(bool, save_by_default)]
        /// Chats with messages that exist only in memory, lost on quit.
        #[qproperty(i32, unsaved_count)]
        /// Whether the open conversation's model is in memory now.
        #[qproperty(bool, model_loaded)]
        type Chat = super::ChatRust;

        /// Re-reads installed models and saved conversations.
        #[qinvokable]
        fn refresh(self: Pin<&mut Self>);
        #[qinvokable]
        fn new_chat(self: Pin<&mut Self>);
        #[qinvokable]
        fn open(self: Pin<&mut Self>, id: &QString);
        #[qinvokable]
        fn send(self: Pin<&mut Self>, text: &QString);
        #[qinvokable]
        fn stop(self: Pin<&mut Self>);
        /// Replaces the last answer with a new one, or answers a last
        /// message that has none (after an error).
        #[qinvokable]
        fn regenerate(self: Pin<&mut Self>);
        /// Changes the last message and answers it again. Only allowed
        /// when it has no answer yet or its answer was stopped.
        #[qinvokable]
        fn edit_last(self: Pin<&mut Self>, text: &QString);
        #[qinvokable]
        fn set_model(self: Pin<&mut Self>, model: &QString);
        #[qinvokable]
        fn set_think(self: Pin<&mut Self>, think: bool);
        /// Turns tools on in a folder, moves them to another, or turns
        /// them off with an empty path.
        #[qinvokable]
        fn set_workspace(self: Pin<&mut Self>, path: &QString);
        /// Answers the change waiting for approval: run it once.
        #[qinvokable]
        fn allow(self: Pin<&mut Self>, call_id: &QString);
        /// Runs it, and every later edit in this chat's folder without
        /// asking, until revoked or the chat is closed.
        #[qinvokable]
        fn allow_for_chat(self: Pin<&mut Self>, call_id: &QString);
        /// Declines it; a reason, if given, is passed on to the model.
        #[qinvokable]
        fn decline(self: Pin<&mut Self>, call_id: &QString, reason: &QString);
        /// Withdraws "allow edits for this chat", also during a turn.
        #[qinvokable]
        fn revoke_edits(self: Pin<&mut Self>);
        /// Gives the open chat its own context, in tokens; 0 goes back to
        /// the model's default. Takes effect on the next message.
        #[qinvokable]
        fn set_context(self: Pin<&mut Self>, tokens: i32);
        #[qinvokable]
        fn rename(self: Pin<&mut Self>, id: &QString, title: &QString);
        #[qinvokable]
        fn remove(self: Pin<&mut Self>, id: &QString);
        /// Saves the open chat from now on, or deletes its saved copy and
        /// keeps it in memory only. QML asks before turning it off.
        #[qinvokable]
        fn set_saved_now(self: Pin<&mut Self>, saved: bool);
        /// The app-wide default for new chats, kept in chat.toml.
        #[qinvokable]
        fn set_default_saving(self: Pin<&mut Self>, saved: bool);
        /// Frees the model's memory, for every app using it. Stops an
        /// answer being written first.
        #[qinvokable]
        fn unload(self: Pin<&mut Self>);
        /// Asks Ollama whether the model is still loaded; QML calls this
        /// every few seconds, since keep-alive can unload it at any time.
        #[qinvokable]
        fn check_loaded(self: Pin<&mut Self>);
    }

    impl cxx_qt::Threading for Chat {}
    impl cxx_qt::Initialize for Chat {}
}

pub struct ChatRust {
    models: QString,
    conversations: QString,
    conversation: QString,
    live: QString,
    busy: bool,
    can_think: bool,
    can_use_tools: bool,
    error: QString,
    meter: QString,
    server_context: i32,
    saved: bool,
    save_by_default: bool,
    unsaved_count: i32,
    model_loaded: bool,
    commands: Option<UnboundedSender<Command>>,
}

impl Default for ChatRust {
    fn default() -> Self {
        ChatRust {
            models: QString::from("[]"),
            conversations: QString::from("[]"),
            conversation: QString::from("{}"),
            live: QString::from("{}"),
            busy: false,
            can_think: false,
            can_use_tools: false,
            error: QString::from("{}"),
            meter: QString::from("{}"),
            server_context: 0,
            saved: true,
            save_by_default: true,
            unsaved_count: 0,
            model_loaded: false,
            commands: None,
        }
    }
}

enum Command {
    Refresh,
    New,
    Open(String),
    Send(String),
    Stop,
    Regenerate,
    EditLast(String),
    SetModel(String),
    SetThink(bool),
    SetWorkspace(Option<PathBuf>),
    Decide(String, Decision),
    RevokeEdits,
    SetContext(Option<u64>),
    Rename(String, String),
    Remove(String),
    ServerContext(Option<u64>),
    SetSaved(bool),
    SetDefaultSaving(bool),
    Unload,
    CheckLoaded,
}

impl qobject::Chat {
    fn command(&self, command: Command) {
        if let Some(commands) = &self.rust().commands {
            let _ = commands.send(command);
        }
    }

    pub fn refresh(self: Pin<&mut Self>) {
        self.command(Command::Refresh);
    }
    pub fn new_chat(self: Pin<&mut Self>) {
        self.command(Command::New);
    }
    pub fn open(self: Pin<&mut Self>, id: &QString) {
        self.command(Command::Open(id.to_string()));
    }
    pub fn send(self: Pin<&mut Self>, text: &QString) {
        let text = text.to_string();
        if !text.trim().is_empty() {
            self.command(Command::Send(text));
        }
    }
    pub fn stop(self: Pin<&mut Self>) {
        self.command(Command::Stop);
    }
    pub fn unload(self: Pin<&mut Self>) {
        self.command(Command::Unload);
    }
    pub fn check_loaded(self: Pin<&mut Self>) {
        self.command(Command::CheckLoaded);
    }
    pub fn regenerate(self: Pin<&mut Self>) {
        self.command(Command::Regenerate);
    }
    pub fn edit_last(self: Pin<&mut Self>, text: &QString) {
        let text = text.to_string();
        if !text.trim().is_empty() {
            self.command(Command::EditLast(text));
        }
    }
    pub fn set_model(self: Pin<&mut Self>, model: &QString) {
        self.command(Command::SetModel(model.to_string()));
    }
    pub fn set_think(self: Pin<&mut Self>, think: bool) {
        self.command(Command::SetThink(think));
    }
    pub fn allow(self: Pin<&mut Self>, call_id: &QString) {
        self.command(Command::Decide(call_id.to_string(), Decision::AllowOnce));
    }
    pub fn allow_for_chat(self: Pin<&mut Self>, call_id: &QString) {
        self.command(Command::Decide(call_id.to_string(), Decision::AllowForChat));
    }
    pub fn decline(self: Pin<&mut Self>, call_id: &QString, reason: &QString) {
        let reason = reason.to_string();
        let reason = (!reason.trim().is_empty()).then_some(reason);
        self.command(Command::Decide(
            call_id.to_string(),
            Decision::Decline { reason },
        ));
    }
    pub fn revoke_edits(self: Pin<&mut Self>) {
        self.command(Command::RevokeEdits);
    }
    pub fn set_workspace(self: Pin<&mut Self>, path: &QString) {
        let path = path.to_string();
        let path = (!path.trim().is_empty()).then(|| PathBuf::from(path));
        self.command(Command::SetWorkspace(path));
    }
    pub fn set_context(self: Pin<&mut Self>, tokens: i32) {
        let context = u64::try_from(tokens).ok().filter(|&n| n > 0);
        self.command(Command::SetContext(context));
    }
    pub fn rename(self: Pin<&mut Self>, id: &QString, title: &QString) {
        self.command(Command::Rename(id.to_string(), title.to_string()));
    }
    pub fn remove(self: Pin<&mut Self>, id: &QString) {
        self.command(Command::Remove(id.to_string()));
    }
    pub fn set_saved_now(self: Pin<&mut Self>, saved: bool) {
        self.command(Command::SetSaved(saved));
    }
    pub fn set_default_saving(self: Pin<&mut Self>, saved: bool) {
        self.command(Command::SetDefaultSaving(saved));
    }
}

impl cxx_qt::Initialize for qobject::Chat {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
        self.as_mut()
            .on_server_context_changed(|c| {
                let context = u64::try_from(*c.server_context()).ok().filter(|&n| n > 0);
                c.command(Command::ServerContext(context));
            })
            .release();
        let qt_thread = self.qt_thread();
        std::thread::spawn(move || {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                let _ = qt_thread.queue(|mut c| {
                    c.as_mut().set_error(QString::from(
                        r#"{"message":"Cannot start background work"}"#,
                    ));
                });
                return;
            };
            runtime.block_on(Worker::run(qt_thread, receiver));
        });
    }
}

/// How an answer ended.
enum Ending {
    Done(ChatDone),
    /// The user stopped the answer; `unload` also frees the model.
    Stopped {
        unload: bool,
    },
    Failed(OllamaError),
    /// The page is gone; stop everything.
    Closed,
}

struct Worker {
    qt_thread: CxxQtThread<qobject::Chat>,
    commands: UnboundedReceiver<Command>,
    client: Option<Client>,
    store: Option<JsonStore>,
    conversation: Conversation,
    /// Each model's capabilities ("thinking", "tools", ...), as asked.
    capabilities: HashMap<String, Vec<String>>,
    server_context: Option<u64>,
    /// Whether the open conversation is kept on disk.
    saved: bool,
    /// Chats that are not saved and not open, by id. They live until the
    /// app quits, which warns about them.
    memory: HashMap<String, Conversation>,
    settings: ChatSettings,
    settings_path: Option<PathBuf>,
}

impl Worker {
    async fn run(qt_thread: CxxQtThread<qobject::Chat>, commands: UnboundedReceiver<Command>) {
        let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
        let (client, client_error) = match ollama::resolve_host(&raw_host).and_then(Client::new) {
            Ok(client) => (Some(client), None),
            Err(e) => (None, Some(e.to_string())),
        };
        let settings_path = chat::settings::config_path();
        let (settings, settings_error) = match settings_path.as_deref().map(ChatSettings::load) {
            Some(Ok(settings)) => (settings, None),
            Some(Err(e)) => (ChatSettings::default(), Some(e)),
            None => (ChatSettings::default(), None),
        };
        let mut worker = Worker {
            qt_thread,
            commands,
            client,
            store: JsonStore::default_dir().map(JsonStore::new),
            conversation: Conversation::new(None),
            capabilities: HashMap::new(),
            server_context: None,
            saved: settings.save_by_default,
            memory: HashMap::new(),
            settings,
            settings_path,
        };
        if let Some(e) = settings_error {
            worker.fail(
                &format!("Chat settings could not be read, so the defaults apply: {e}"),
                None,
                "other",
            );
        }
        if let Some(e) = client_error {
            worker.fail(&e, None, "other");
        }
        if worker.store.is_none() {
            worker.fail(
                "Cannot find where to save conversations: HOME is not set",
                None,
                "other",
            );
        }
        // Start a new chat with the model used last.
        let last_model = worker.refresh().await;
        worker.conversation.model = last_model;
        if !worker.publish_conversation().await {
            return;
        }

        while let Some(command) = worker.commands.recv().await {
            if !worker.handle(command).await {
                break; // The QML object is gone.
            }
        }
    }

    async fn handle(&mut self, command: Command) -> bool {
        match command {
            Command::Refresh => {
                self.refresh().await;
                self.publish_conversation().await
            }
            Command::New => {
                self.start_new(true);
                self.publish_list() && self.publish_conversation().await
            }
            Command::Open(id) => {
                if id == self.conversation.id {
                    return true;
                }
                let opened = match self.memory.remove(&id) {
                    Some(conversation) => Ok((conversation, false)),
                    None => match &self.store {
                        Some(store) => store.load(&id).map(|c| (c, true)),
                        None => return true,
                    },
                };
                match opened {
                    Ok((conversation, saved)) => {
                        self.stash_current();
                        self.conversation = conversation;
                        self.saved = saved;
                        self.publish_list() && self.publish_conversation().await
                    }
                    Err(e) => self.fail(&e.to_string(), None, "other"),
                }
            }
            Command::Send(text) => {
                if self.conversation.model.is_none() {
                    return self.fail("Choose a model first", None, "other");
                }
                self.conversation.push_user(&text);
                self.save() && self.publish_conversation().await && self.answer().await
            }
            // Only meaningful while an answer streams; see `stream`.
            Command::Stop => true,
            Command::Unload => {
                let (Some(client), Some(model)) =
                    (self.client.clone(), self.conversation.model.clone())
                else {
                    return true;
                };
                self.unload_model(&client, &model).await
            }
            Command::CheckLoaded => self.check_loaded().await,
            Command::Regenerate => {
                let tools = self.conversation.tools.is_some();
                let messages = &mut self.conversation.messages;
                // An answer that called tools has its results after it;
                // only a final answer is replaced.
                if messages
                    .last()
                    .is_some_and(|m| m.role == Role::Assistant && m.tool_calls.is_empty())
                {
                    messages.pop();
                }
                // In a chat with tools, the model can also go on from the
                // results of its last calls (after a pause or an error).
                let answerable = messages
                    .last()
                    .is_some_and(|m| m.role == Role::User || (tools && m.role == Role::Tool));
                if !answerable {
                    return true;
                }
                self.publish_conversation().await && self.answer().await
            }
            Command::EditLast(text) => {
                let messages = &mut self.conversation.messages;
                if messages
                    .last()
                    .is_some_and(|m| m.role == Role::Assistant && m.stopped)
                {
                    messages.pop();
                }
                let Some(last) = messages.last_mut().filter(|m| m.role == Role::User) else {
                    return self.fail(
                        "Only your last message can be edited, before it is answered or after you stop the answer",
                        None,
                        "other",
                    );
                };
                last.content = text.clone();
                if messages.len() == 1 {
                    self.conversation.title = chat::title_from(&text);
                }
                self.conversation.touch();
                self.save() && self.publish_conversation().await && self.answer().await
            }
            Command::SetModel(model) => {
                let previous = self.conversation.model.replace(model.clone());
                if previous.as_deref() == Some(model.as_str()) {
                    return true;
                }
                // One model at a time: free the previous one's memory.
                if let (Some(previous), Some(client)) = (previous, &self.client)
                    && client
                        .running_models()
                        .await
                        .is_ok_and(|running| running.iter().any(|m| m.name == previous))
                {
                    let _ = client.unload(&previous).await;
                }
                self.save_if_started() && self.publish_conversation().await
            }
            Command::SetThink(think) => {
                self.conversation.think = think;
                self.save_if_started() && self.publish_conversation().await
            }
            Command::SetWorkspace(path) => {
                match path {
                    None => self.conversation.set_workspace(None),
                    Some(path) => match Workspace::open(&path) {
                        // The resolved folder, so a symlink chosen in the
                        // dialog can't later point somewhere else.
                        Ok(ws) => self.conversation.set_workspace(Some(ws.root())),
                        Err(e) => {
                            return self.fail(
                                &format!("Tools can't use this folder: {e}"),
                                Some("Choose a project folder: the model may read anything in it, so your whole home folder can't be used."),
                                "other",
                            );
                        }
                    },
                }
                self.save_if_started() && self.publish_list() && self.publish_conversation().await
            }
            // Only meaningful while a turn waits; see `agent_answer`.
            Command::Decide(..) => true,
            Command::RevokeEdits => {
                self.conversation.edits_allowed = false;
                self.publish_conversation().await
            }
            Command::SetContext(context) => {
                self.conversation.context = context;
                self.save_if_started() && self.publish_conversation().await
            }
            Command::Rename(id, title) => {
                let title = title.trim().to_owned();
                if title.is_empty() {
                    return true;
                }
                if id == self.conversation.id {
                    self.conversation.title = title;
                    self.save_if_started();
                } else if let Some(other) = self.memory.get_mut(&id) {
                    other.title = title;
                } else if let Some(store) = &self.store {
                    match store.load(&id) {
                        Ok(mut other) => {
                            other.title = title;
                            if let Err(e) = store.save(&other) {
                                return self.fail(&e.to_string(), None, "other");
                            }
                        }
                        Err(e) => return self.fail(&e.to_string(), None, "other"),
                    }
                }
                self.publish_list() && self.publish_conversation().await
            }
            Command::ServerContext(context) => {
                self.server_context = context;
                self.publish_meter().await
            }
            Command::Remove(id) => {
                let on_disk = if id == self.conversation.id {
                    self.saved
                } else {
                    self.memory.remove(&id).is_none()
                };
                if on_disk
                    && let Some(store) = &self.store
                    && let Err(e) = store.delete(&id)
                {
                    return self.fail(&e.to_string(), None, "other");
                }
                if id == self.conversation.id {
                    self.start_new(false);
                }
                self.publish_list() && self.publish_conversation().await
            }
            Command::SetSaved(saved) => {
                if saved == self.saved {
                    return true;
                }
                if saved {
                    self.saved = true;
                    if !self.save_if_started() {
                        self.saved = false;
                    }
                } else {
                    // "Not saved" means not on disk: remove the copy.
                    if let Some(store) = &self.store
                        && let Err(e) = store.delete(&self.conversation.id)
                    {
                        return self.fail(&e.to_string(), None, "other");
                    }
                    self.saved = false;
                }
                self.publish_list() && self.publish_conversation().await
            }
            Command::SetDefaultSaving(saved) => {
                self.settings.save_by_default = saved;
                if let Some(path) = &self.settings_path
                    && let Err(e) = self.settings.save(path)
                {
                    self.fail(&e, None, "other");
                }
                // A chat with nothing in it yet follows the new default.
                if self.conversation.messages.is_empty() {
                    self.saved = saved;
                }
                self.publish_conversation().await
            }
        }
    }

    /// Streams the model's answer to the last message and adds it.
    async fn answer(&mut self) -> bool {
        let Some(model) = self.conversation.model.clone() else {
            return true;
        };
        let Some(client) = self.client.clone() else {
            return self.fail("No Ollama server address", None, "other");
        };
        if self.conversation.tools.is_some() {
            return self.agent_answer(client, model).await;
        }
        let can_think = self.can_think(&model).await;
        let request = self.conversation.request(&model, can_think);
        if !self.set_busy(true) {
            return false;
        }
        // A new attempt replaces whatever went wrong last time.
        self.clear_error(None);
        // A model that isn't loaded takes seconds to load before the first
        // token; say so instead of showing a silent wait.
        let loading = !client
            .running_models()
            .await
            .is_ok_and(|running| running.iter().any(|m| m.name == model));
        let mut answer = Answer::new(&model);
        let ending = self.stream(&client, &request, &mut answer, loading).await;
        if !self.queue(|mut c| c.as_mut().set_live(QString::from("{}"))) {
            return false;
        }
        let alive = match ending {
            Ending::Closed => return false,
            Ending::Done(done) => {
                self.conversation.push(answer.finish(Some(&done)));
                true
            }
            Ending::Stopped { unload } => {
                self.conversation.push(answer.finish(None));
                if unload {
                    self.unload_model(&client, &model).await;
                }
                true
            }
            Ending::Failed(e) => {
                // Keep what arrived, if anything; the user can regenerate.
                if !answer.content.is_empty() || !answer.thinking.is_empty() {
                    self.conversation.push(answer.finish(None));
                }
                self.fail_with(&e)
            }
        };
        alive && self.save() && self.set_busy(false) && self.publish_conversation().await
    }

    /// Runs the request until it finishes, fails or the user stops it,
    /// sending the growing answer to the page as it goes.
    async fn stream(
        &mut self,
        client: &Client,
        request: &ollama::ChatRequest,
        answer: &mut Answer,
        loading: bool,
    ) -> Ending {
        // The request borrows `answer` through its callback, so updates
        // for the page are read from a shared copy.
        let shared = std::cell::RefCell::new(std::mem::replace(answer, Answer::new("")));
        // The request lives in this block, so dropping it (on Stop) ends
        // its borrow of `shared` before the answer is taken back.
        let ending = {
            let chat = client.chat(request, |delta| shared.borrow_mut().push(&delta));
            tokio::pin!(chat);
            let mut flush = tokio::time::interval(STREAM_FLUSH);
            let (commands, qt_thread) = (&mut self.commands, &self.qt_thread);
            loop {
                tokio::select! {
                    result = &mut chat => break match result {
                        Ok(done) => Ending::Done(done),
                        Err(e) => Ending::Failed(e),
                    },
                    command = commands.recv() => match command {
                        // Dropping the request closes the connection, and
                        // Ollama stops generating.
                        Some(Command::Stop) => break Ending::Stopped { unload: false },
                        Some(Command::Unload) => break Ending::Stopped { unload: true },
                        None => break Ending::Closed,
                        // Everything else waits until the answer is done; the
                        // page doesn't offer it meanwhile.
                        Some(_) => {}
                    },
                    _ = flush.tick() => {
                        let live = live_json(&shared.borrow(), loading).to_string();
                        if qt_thread.queue(move |mut c| c.as_mut().set_live(QString::from(&live))).is_err() {
                            break Ending::Closed;
                        }
                    }
                }
            }
        };
        *answer = shared.into_inner();
        ending
    }

    /// Runs one turn of a chat with tools, showing its answers and
    /// calls as they happen.
    async fn agent_answer(&mut self, client: Client, model: String) -> bool {
        let can_think = self.can_think(&model).await;
        if !self.set_busy(true) {
            return false;
        }
        self.clear_error(None);
        let loading = !client
            .running_models()
            .await
            .is_ok_and(|running| running.iter().any(|m| m.name == model));
        let (frontend, mut controls) = agent::connect();
        let mut live = LiveTurn::new(loading, self.conversation.edits_allowed);
        let mut unload = false;
        // The change waiting for the user, if any: calls run one at a time.
        let mut waiting: Option<PermissionRequest> = None;
        let result = {
            let mut agent =
                LocalAgent::new(&client, &mut self.conversation, model.clone(), can_think);
            let run = agent.resume(frontend);
            tokio::pin!(run);
            let mut flush = tokio::time::interval(STREAM_FLUSH);
            let (commands, qt_thread) = (&mut self.commands, &self.qt_thread);
            loop {
                tokio::select! {
                    result = &mut run => break Some(result),
                    Some(update) = controls.next() => {
                        if let Some(request) = live.apply(update) {
                            waiting = Some(request);
                        }
                    }
                    command = commands.recv() => match command {
                        Some(Command::Decide(id, decision)) => {
                            if let Some(request) = waiting.take_if(|r| r.call_id == id) {
                                live.answered(&id);
                                request.answer(decision);
                            }
                        }
                        Some(Command::RevokeEdits) => {
                            controls.revoke_edits();
                            live.edits_allowed = false;
                        }
                        Some(Command::Stop) => controls.cancel(),
                        Some(Command::Unload) => {
                            controls.cancel();
                            unload = true;
                        }
                        None => break None,
                        // Everything else waits until the turn is over;
                        // the page doesn't offer it meanwhile.
                        Some(_) => {}
                    },
                    _ = flush.tick() => {
                        let json = live.json().to_string();
                        if qt_thread.queue(move |mut c| c.as_mut().set_live(QString::from(&json))).is_err() {
                            break None;
                        }
                    }
                }
            }
        };
        let Some(result) = result else {
            return false; // The page is gone.
        };
        if !self.queue(|mut c| c.as_mut().set_live(QString::from("{}"))) {
            return false;
        }
        let alive = match result {
            Ok(StopReason::EndTurn | StopReason::Cancelled) => true,
            // With tools, Ollama ends an answer when the context is full
            // instead of dropping part of it.
            Ok(StopReason::MaxTokens) => self.fail(
                "The answer stopped because the model's context is full.",
                Some("Chats with tools never drop earlier messages, since the model would lose track of its task. Give this chat a larger context, or start a new chat for the next task."),
                ProblemKind::ContextFull.name(),
            ),
            Ok(StopReason::MaxTurnRequests) => self.fail(
                &format!("Paused after {STEP_LIMIT} tool calls."),
                Some("Models sometimes go round in circles. Look over what it did, then let it go on, or tell it what to do instead."),
                "paused",
            ),
            Err(e) => {
                let p = e.problem();
                self.fail(&p.message, p.hint.as_deref(), p.kind.name())
            }
        };
        if unload {
            self.unload_model(&client, &model).await;
        }
        alive && self.save() && self.set_busy(false) && self.publish_conversation().await
    }

    async fn capable(&mut self, model: &str, capability: &str) -> bool {
        if !self.capabilities.contains_key(model) {
            let Some(client) = &self.client else {
                return false;
            };
            // A failed check counts as not capable, and is asked again.
            let Ok(show) = client.show(model).await else {
                return false;
            };
            self.capabilities
                .insert(model.to_owned(), show.capabilities);
        }
        self.capabilities[model].iter().any(|c| c == capability)
    }

    async fn can_think(&mut self, model: &str) -> bool {
        self.capable(model, "thinking").await
    }

    /// Re-reads models and saved conversations. Returns the model of the
    /// most recent conversation, for starting new ones.
    async fn refresh(&mut self) -> Option<String> {
        if let Some(client) = &self.client {
            match client.local_models().await {
                Ok(list) => {
                    let names = json!(list.iter().map(|m| &m.name).collect::<Vec<_>>()).to_string();
                    self.queue(move |mut c| c.as_mut().set_models(QString::from(&names)));
                    self.capabilities.clear();
                    // The server answers now, so an earlier "no server" is stale.
                    self.clear_error(Some(ProblemKind::NoServer));
                }
                Err(e) => {
                    self.fail_with(&e);
                }
            }
        }
        self.publish_list();
        self.store
            .as_ref()
            .and_then(|s| s.list().ok())
            .and_then(|l| l.conversations.into_iter().find_map(|c| c.model))
    }

    /// Opens a fresh chat with the same model, following the default for
    /// saving. With `keep`, an unsaved open chat stays in memory.
    fn start_new(&mut self, keep: bool) {
        if keep {
            self.stash_current();
        }
        let model = self.conversation.model.clone();
        self.conversation = Conversation::new(model);
        self.saved = self.settings.save_by_default;
    }

    /// Keeps the open chat in memory when switching away, if it isn't
    /// saved and has something in it.
    fn stash_current(&mut self) {
        if !self.saved && !self.conversation.messages.is_empty() {
            let current = self.conversation.clone();
            self.memory.insert(current.id.clone(), current);
        }
    }

    /// Saves the open conversation once it has a message.
    fn save(&mut self) -> bool {
        self.save_if_started() && self.publish_list()
    }

    fn save_if_started(&mut self) -> bool {
        if !self.saved || self.conversation.messages.is_empty() {
            return true;
        }
        match &self.store {
            Some(store) => match store.save(&self.conversation) {
                Ok(()) => true,
                Err(e) => self.fail(
                    &format!("Could not save this conversation: {e}"),
                    None,
                    "other",
                ),
            },
            None => true,
        }
    }

    fn publish_list(&mut self) -> bool {
        let summary = |c: &Conversation, saved: bool| json!({ "id": c.id, "title": c.title, "updatedAt": c.updated_at, "model": c.model, "saved": saved });
        // Unsaved chats first come from memory, and the open one if it is
        // unsaved and has messages.
        let mut unsaved: Vec<Value> = self.memory.values().map(|c| summary(c, false)).collect();
        if !self.saved && !self.conversation.messages.is_empty() {
            unsaved.push(summary(&self.conversation, false));
        }
        let unsaved_count = i32::try_from(unsaved.len()).unwrap_or(i32::MAX);
        let (saved, problem) = match &self.store {
            None => (Vec::new(), None),
            Some(store) => match store.list() {
                Ok(listing) => {
                    let problem = (!listing.unreadable.is_empty()).then(|| {
                        format!(
                            "{} saved conversation(s) could not be read: {}",
                            listing.unreadable.len(),
                            listing.unreadable[0]
                        )
                    });
                    let list: Vec<Value> = listing
                    .conversations
                    .iter()
                    .map(|c| {
                        json!({ "id": c.id, "title": c.title, "updatedAt": c.updated_at, "model": c.model, "saved": true })
                    })
                    .collect();
                    (list, problem)
                }
                Err(e) => (Vec::new(), Some(e.to_string())),
            },
        };
        let mut list: Vec<Value> = unsaved.into_iter().chain(saved).collect();
        list.sort_by_key(|c| std::cmp::Reverse(c["updatedAt"].as_u64().unwrap_or(0)));
        let text = Value::Array(list).to_string();
        if !self.queue(move |mut c| {
            c.as_mut().set_conversations(QString::from(&text));
            if *c.unsaved_count() != unsaved_count {
                c.as_mut().set_unsaved_count(unsaved_count);
            }
        }) {
            return false;
        }
        match problem {
            Some(p) => self.fail(&p, None, "other"),
            None => true,
        }
    }

    async fn publish_conversation(&mut self) -> bool {
        let (can_think, can_use_tools) = match self.conversation.model.clone() {
            Some(model) => (
                self.can_think(&model).await,
                self.capable(&model, "tools").await,
            ),
            None => (false, false),
        };
        let text = conversation_json(&self.conversation).to_string();
        let (saved, by_default) = (self.saved, self.settings.save_by_default);
        self.queue(move |mut c| {
            c.as_mut().set_conversation(QString::from(&text));
            if *c.can_think() != can_think {
                c.as_mut().set_can_think(can_think);
            }
            if *c.can_use_tools() != can_use_tools {
                c.as_mut().set_can_use_tools(can_use_tools);
            }
            if *c.saved() != saved {
                c.as_mut().set_saved(saved);
            }
            if *c.save_by_default() != by_default {
                c.as_mut().set_save_by_default(by_default);
            }
        }) && self.publish_meter().await
            && self.check_loaded().await
    }

    /// Frees the model's memory and shows the result.
    async fn unload_model(&self, client: &Client, model: &str) -> bool {
        if let Err(e) = client.unload(model).await {
            self.fail_with(&e);
        }
        self.check_loaded().await
    }

    /// Whether the open conversation's model is in memory, for the
    /// Unload button. A failed check counts as not loaded.
    async fn check_loaded(&self) -> bool {
        let loaded = match (&self.client, &self.conversation.model) {
            (Some(client), Some(model)) => client
                .running_models()
                .await
                .is_ok_and(|running| running.iter().any(|m| &m.name == model)),
            _ => false,
        };
        self.queue(move |mut c| {
            if *c.model_loaded() != loaded {
                c.as_mut().set_model_loaded(loaded);
            }
        })
    }

    /// How full the context is, and which messages fell out of it.
    async fn publish_meter(&mut self) -> bool {
        let (Some(model), Some(client)) = (self.conversation.model.clone(), &self.client) else {
            return self.queue(|mut c| c.as_mut().set_meter(QString::from("{}")));
        };
        let chat_context = self.conversation.context;
        let meter = match chat::context_limit(client, &model, chat_context, self.server_context)
            .await
        {
            Ok((limit, facts)) => json!({
                "used": self.conversation.context_used(),
                "limit": limit.tokens,
                "source": limit.source.name(),
                "capped": limit.capped,
                "firstVisible": self.conversation.first_visible(limit.tokens),
                // For changing the context: the chat's own choice, what it
                // gets without one, and the most the model takes.
                "chatContext": chat_context,
                // What is loaded may come from a chat's own context, so
            // it can't tell the default.
            "modelDefault": chat::pick_limit(None, &ContextFacts { loaded: None, ..facts }).tokens,
                "trained": facts.trained,
            }),
            // No server: nothing to measure against.
            Err(_) => json!({}),
        }
        .to_string();
        self.queue(move |mut c| c.as_mut().set_meter(QString::from(&meter)))
    }

    fn set_busy(&self, busy: bool) -> bool {
        self.queue(move |mut c| c.as_mut().set_busy(busy))
    }

    /// Shows a failed request in plain words.
    fn fail_with(&self, error: &OllamaError) -> bool {
        let p = chat::problem(error);
        self.fail(&p.message, p.hint.as_deref(), p.kind.name())
    }

    fn fail(&self, message: &str, hint: Option<&str>, kind: &str) -> bool {
        // The time tells repeated errors apart, so a closed one can
        // show again when it happens again.
        let at = chat::now_ms();
        let text = json!({ "message": message, "hint": hint, "kind": kind, "at": at }).to_string();
        self.queue(move |mut c| c.as_mut().set_error(QString::from(&text)))
    }

    /// Takes down the shown error: any error, or only one of `kind`.
    fn clear_error(&self, kind: Option<ProblemKind>) -> bool {
        self.queue(move |mut c| {
            let shown: Value = serde_json::from_str(&c.error().to_string()).unwrap_or_default();
            let Some(shown_kind) = shown.get("kind").and_then(Value::as_str) else {
                return;
            };
            if kind.is_none_or(|k| k.name() == shown_kind) {
                c.as_mut().set_error(QString::from("{}"));
            }
        })
    }

    fn queue(&self, f: impl FnOnce(Pin<&mut qobject::Chat>) + Send + 'static) -> bool {
        self.qt_thread.queue(f).is_ok()
    }
}

fn live_json(answer: &Answer, loading: bool) -> Value {
    json!({
        "loading": loading,
        "content": answer.content,
        "display": markdown_with_line_breaks(&answer.content),
        "thinking": answer.thinking,
        "thinkingDisplay": markdown_with_line_breaks(&answer.thinking),
        "thinkingNow": answer.is_thinking(),
        "thinkingMs": answer.thinking_time().map(|d| d.as_millis() as u64),
        "waiting": answer.waiting_for_first_token(),
        "elapsedMs": answer.elapsed().as_millis() as u64,
    })
}

/// What the page needs to draw a conversation.
fn conversation_json(c: &Conversation) -> Value {
    // A result is shown with the call it answers.
    let calls: HashMap<&str, &ToolCall> = c
        .messages
        .iter()
        .flat_map(|m| &m.tool_calls)
        .map(|call| (call.id.as_str(), call))
        .collect();
    let messages: Vec<Value> = c
        .messages
        .iter()
        .map(|m| {
            let mut json = message_json(m);
            if let Some(record) = &m.tool {
                let input = calls.get(record.call_id.as_str()).map(|c| &c.arguments);
                json["call"] = record_json(record, input, &m.content);
            }
            json
        })
        .collect();
    json!({
        "id": c.id,
        "title": c.title,
        "model": c.model,
        "think": c.think,
        "context": c.context,
        "tools": c.tools.as_ref().map(|t| json!({
            "workspace": t.workspace,
            "display": home_relative(&t.workspace),
        })),
        "instructions": c.tools.is_some().then_some(INSTRUCTIONS),
        "editsAllowed": c.edits_allowed,
        "messages": messages,
    })
}

/// `~/project` for a folder in your home.
fn home_relative(path: &Path) -> String {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    match home.as_deref().and_then(|h| path.strip_prefix(h).ok()) {
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    }
}

/// A tool call as the page shows it, live or saved: `{title, kind,
/// status, approval, input, output, diff}`. `status` is `running`,
/// `waiting` or one of the outcomes.
fn call_json(
    title: &str,
    kind: Kind,
    status: &str,
    approval: Option<Approval>,
    input: Option<&serde_json::Map<String, Value>>,
    output: &str,
    diff: Option<&str>,
) -> Value {
    json!({
        "title": title,
        "kind": kind,
        "status": status,
        "approval": approval,
        // Exactly what the model sent, laid out to read.
        "input": input.map(|i| serde_json::to_string_pretty(i).unwrap_or_default()),
        "output": output,
        "diff": diff,
    })
}

fn record_json(
    r: &ToolRecord,
    input: Option<&serde_json::Map<String, Value>>,
    output: &str,
) -> Value {
    call_json(
        &r.title,
        r.kind,
        outcome_name(r.outcome),
        Some(r.approval),
        input,
        output,
        r.diff.as_deref(),
    )
}

fn outcome_name(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Completed => "completed",
        Outcome::Failed => "failed",
        Outcome::Declined => "declined",
        Outcome::NotRun => "not_run",
    }
}

/// A turn of a chat with tools as it happens: the answers and calls so
/// far, in order.
struct LiveTurn {
    started: Instant,
    loading: bool,
    blocks: Vec<Block>,
    /// "Allow edits for this chat" is on, as far as this turn knows.
    edits_allowed: bool,
    /// A lost reply is being asked for again: (attempt, attempts).
    retry: Option<(u32, u32)>,
}

enum Block {
    Answer {
        content: String,
        thinking: String,
        thinking_started: Option<Instant>,
        thinking_ended: Option<Instant>,
    },
    Call {
        info: CallInfo,
        status: &'static str,
        approval: Option<Approval>,
        output: String,
        /// Set while the call waits for the user's answer.
        ask: Option<Ask>,
    },
}

/// What the approval card offers.
struct Ask {
    secret: bool,
    offer_for_chat: bool,
}

impl LiveTurn {
    fn new(loading: bool, edits_allowed: bool) -> Self {
        LiveTurn {
            started: Instant::now(),
            loading,
            blocks: Vec::new(),
            edits_allowed,
            retry: None,
        }
    }

    fn call(&mut self, id: &str) -> Option<&mut Block> {
        self.blocks
            .iter_mut()
            .find(|b| matches!(b, Block::Call { info, .. } if info.id == id))
    }

    /// The user answered: the card stops asking while the call runs.
    fn answered(&mut self, id: &str) {
        if let Some(Block::Call { status, ask, .. }) = self.call(id) {
            *status = "running";
            *ask = None;
        }
    }

    /// The answer being written, starting one after a call.
    fn answer(&mut self) -> &mut Block {
        if !matches!(self.blocks.last(), Some(Block::Answer { .. })) {
            self.blocks.push(Block::Answer {
                content: String::new(),
                thinking: String::new(),
                thinking_started: None,
                thinking_ended: None,
            });
        }
        self.blocks.last_mut().expect("just pushed")
    }

    /// Takes in an update; a permission request is handed back to be
    /// kept until the user answers it.
    fn apply(&mut self, update: Update) -> Option<PermissionRequest> {
        // Anything from the model means the reply arrived this time.
        if matches!(
            update,
            Update::Text(_) | Update::Thought(_) | Update::ToolCall(_) | Update::Usage { .. }
        ) {
            self.retry = None;
        }
        match update {
            Update::Thought(text) => {
                if let Block::Answer {
                    thinking,
                    thinking_started,
                    ..
                } = self.answer()
                {
                    thinking_started.get_or_insert_with(Instant::now);
                    thinking.push_str(&text);
                }
            }
            Update::Text(text) => {
                if let Block::Answer {
                    content,
                    thinking_started,
                    thinking_ended,
                    ..
                } = self.answer()
                {
                    if thinking_started.is_some() {
                        thinking_ended.get_or_insert_with(Instant::now);
                    }
                    content.push_str(&text);
                }
            }
            Update::ToolCall(info) => {
                let status = if info.needs_approval {
                    "waiting"
                } else {
                    "running"
                };
                self.blocks.push(Block::Call {
                    info,
                    status,
                    approval: None,
                    output: String::new(),
                    ask: None,
                });
            }
            Update::ToolCallDone(result) => {
                if result.approval == Approval::ForChat {
                    self.edits_allowed = true;
                }
                if let Some(Block::Call {
                    status,
                    approval,
                    output,
                    ask,
                    ..
                }) = self.call(&result.id)
                {
                    *status = outcome_name(result.outcome);
                    *approval = Some(result.approval);
                    *output = result.output;
                    *ask = None;
                }
            }
            Update::Permission(request) => {
                if let Some(Block::Call { ask, .. }) = self.call(&request.call_id) {
                    *ask = Some(Ask {
                        secret: request.secret,
                        offer_for_chat: request.offer_for_chat,
                    });
                }
                return Some(request);
            }
            Update::Usage { .. } => {}
            Update::Retrying { attempt, attempts } => self.retry = Some((attempt, attempts)),
        }
        None
    }

    fn json(&self) -> Value {
        let ms = |d: Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
        let blocks: Vec<Value> = self
            .blocks
            .iter()
            .map(|block| match block {
                Block::Answer {
                    content,
                    thinking,
                    thinking_started,
                    thinking_ended,
                } => json!({
                    "type": "answer",
                    "content": content,
                    "display": markdown_with_line_breaks(content),
                    "thinking": thinking,
                    "thinkingDisplay": markdown_with_line_breaks(thinking),
                    "thinkingNow": thinking_started.is_some() && thinking_ended.is_none(),
                    "thinkingMs": thinking_started.map(|start| {
                        ms(thinking_ended.unwrap_or_else(Instant::now).saturating_duration_since(start))
                    }),
                }),
                Block::Call {
                    info,
                    status,
                    approval,
                    output,
                    ask,
                } => {
                    let mut json = call_json(
                        &info.title,
                        info.kind,
                        status,
                        *approval,
                        Some(&info.arguments),
                        output,
                        info.diff.as_ref().map(|d| d.unified.as_str()),
                    );
                    json["type"] = "call".into();
                    json["id"] = info.id.clone().into();
                    json["ask"] = ask.as_ref().map_or(Value::Null, |a| {
                        json!({ "secret": a.secret, "offerForChat": a.offer_for_chat })
                    });
                    json
                }
            })
            .collect();
        // Between a call and the next answer, the model reads again.
        let waiting = match self.blocks.last() {
            None => true,
            Some(Block::Call { status, .. }) => *status != "running" && *status != "waiting",
            Some(Block::Answer { .. }) => false,
        };
        json!({
            "agent": true,
            "editsAllowed": self.edits_allowed,
            "loading": self.loading && self.blocks.is_empty(),
            "waiting": waiting,
            "elapsedMs": ms(self.started.elapsed()),
            "retry": self.retry.map_or(Value::Null, |(attempt, attempts)| {
                json!({ "attempt": attempt, "attempts": attempts })
            }),
            "blocks": blocks,
        })
    }
}

fn message_json(m: &Message) -> Value {
    json!({
        "role": m.role.name(),
        "notice": m.notice,
        "toolCalls": m.tool_calls.len(),
        "content": m.content,
        // What the page renders; `content` is what Copy copies.
        "display": markdown_with_line_breaks(&m.content),
        "thinking": m.thinking,
        "thinkingDisplay": markdown_with_line_breaks(&m.thinking),
        "model": m.model,
        "stopped": m.stopped,
        "stats": m.stats.as_ref().map(|s| json!({
            "promptTokens": s.prompt_tokens,
            "outputTokens": s.output_tokens,
            "firstTokenMs": s.first_token_ms,
            "thinkingMs": s.thinking_ms,
            "tokensPerSecond": s.tokens_per_second(),
            "doneReason": s.done_reason,
        })),
    })
}
