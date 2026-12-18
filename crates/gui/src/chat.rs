//! The Chat page: conversations with one model at a time, streamed as
//! the model writes, saved as they grow.
//!
//! A worker thread owns the open conversation and talks to Ollama and
//! the store; QML only shows what it publishes and sends commands. While
//! an answer streams, the worker also listens for Stop, and sends the
//! growing text to the page a few times a second instead of on every
//! token.

use std::collections::HashMap;
use std::pin::Pin;
use std::time::Duration;

use armillary_core::chat::{
    Answer, Conversation, ConversationStore, JsonStore, Message, Role, markdown_with_line_breaks,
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
        /// The last problem, shown once: `{message}` or `{}`.
        #[qproperty(QString, error)]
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
        #[qinvokable]
        fn rename(self: Pin<&mut Self>, id: &QString, title: &QString);
        #[qinvokable]
        fn remove(self: Pin<&mut Self>, id: &QString);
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
    error: QString,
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
            error: QString::from("{}"),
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
    Rename(String, String),
    Remove(String),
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
    pub fn rename(self: Pin<&mut Self>, id: &QString, title: &QString) {
        self.command(Command::Rename(id.to_string(), title.to_string()));
    }
    pub fn remove(self: Pin<&mut Self>, id: &QString) {
        self.command(Command::Remove(id.to_string()));
    }
}

impl cxx_qt::Initialize for qobject::Chat {
    fn initialize(mut self: Pin<&mut Self>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.as_mut().rust_mut().get_mut().commands = Some(sender);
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
    Stopped,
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
    /// Whether each model lists the "thinking" capability, as asked.
    thinks: HashMap<String, bool>,
}

impl Worker {
    async fn run(qt_thread: CxxQtThread<qobject::Chat>, commands: UnboundedReceiver<Command>) {
        let raw_host = std::env::var("OLLAMA_HOST").unwrap_or_default();
        let (client, client_error) = match ollama::resolve_host(&raw_host).and_then(Client::new) {
            Ok(client) => (Some(client), None),
            Err(e) => (None, Some(e.to_string())),
        };
        let mut worker = Worker {
            qt_thread,
            commands,
            client,
            store: JsonStore::default_dir().map(JsonStore::new),
            conversation: Conversation::new(None),
            thinks: HashMap::new(),
        };
        if let Some(e) = client_error {
            worker.fail(&e);
        }
        if worker.store.is_none() {
            worker.fail("Cannot find where to save conversations: HOME is not set");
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
                let model = self.conversation.model.clone();
                self.conversation = Conversation::new(model);
                self.publish_conversation().await
            }
            Command::Open(id) => {
                let Some(store) = &self.store else {
                    return true;
                };
                match store.load(&id) {
                    Ok(conversation) => {
                        self.conversation = conversation;
                        self.publish_conversation().await
                    }
                    Err(e) => self.fail(&e.to_string()),
                }
            }
            Command::Send(text) => {
                if self.conversation.model.is_none() {
                    return self.fail("Choose a model first");
                }
                self.conversation.push_user(&text);
                self.save() && self.publish_conversation().await && self.answer().await
            }
            // Only meaningful while an answer streams; see `stream`.
            Command::Stop => true,
            Command::Regenerate => {
                let messages = &mut self.conversation.messages;
                if messages.last().is_some_and(|m| m.role == Role::Assistant) {
                    messages.pop();
                }
                if !messages.last().is_some_and(|m| m.role == Role::User) {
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
                    return self.fail("Only your last message can be edited, before it is answered or after you stop the answer");
                };
                last.content = text.clone();
                if messages.len() == 1 {
                    self.conversation.title = armillary_core::chat::title_from(&text);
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
            Command::Rename(id, title) => {
                let title = title.trim().to_owned();
                if title.is_empty() {
                    return true;
                }
                if id == self.conversation.id {
                    self.conversation.title = title;
                    self.save_if_started();
                } else if let Some(store) = &self.store {
                    match store.load(&id) {
                        Ok(mut other) => {
                            other.title = title;
                            if let Err(e) = store.save(&other) {
                                return self.fail(&e.to_string());
                            }
                        }
                        Err(e) => return self.fail(&e.to_string()),
                    }
                }
                self.publish_list() && self.publish_conversation().await
            }
            Command::Remove(id) => {
                if let Some(store) = &self.store
                    && let Err(e) = store.delete(&id)
                {
                    return self.fail(&e.to_string());
                }
                if id == self.conversation.id {
                    let model = self.conversation.model.clone();
                    self.conversation = Conversation::new(model);
                }
                self.publish_list() && self.publish_conversation().await
            }
        }
    }

    /// Streams the model's answer to the last message and adds it.
    async fn answer(&mut self) -> bool {
        let Some(model) = self.conversation.model.clone() else {
            return true;
        };
        let Some(client) = self.client.clone() else {
            return self.fail("No Ollama server address");
        };
        let can_think = self.can_think(&model).await;
        let request = self.conversation.request(&model, can_think);
        if !self.set_busy(true) {
            return false;
        }
        let mut answer = Answer::new(&model);
        let ending = self.stream(&client, &request, &mut answer).await;
        if !self.queue(|mut c| c.as_mut().set_live(QString::from("{}"))) {
            return false;
        }
        let alive = match ending {
            Ending::Closed => return false,
            Ending::Done(done) => {
                self.conversation.push(answer.finish(Some(&done)));
                true
            }
            Ending::Stopped => {
                self.conversation.push(answer.finish(None));
                true
            }
            Ending::Failed(e) => {
                // Keep what arrived, if anything; the user can regenerate.
                if !answer.content.is_empty() || !answer.thinking.is_empty() {
                    self.conversation.push(answer.finish(None));
                }
                self.fail(&e.to_string())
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
                        Some(Command::Stop) => break Ending::Stopped,
                        None => break Ending::Closed,
                        // Everything else waits until the answer is done; the
                        // page doesn't offer it meanwhile.
                        Some(_) => {}
                    },
                    _ = flush.tick() => {
                        let live = live_json(&shared.borrow()).to_string();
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

    async fn can_think(&mut self, model: &str) -> bool {
        if let Some(&known) = self.thinks.get(model) {
            return known;
        }
        let Some(client) = &self.client else {
            return false;
        };
        let thinks = client
            .show(model)
            .await
            .is_ok_and(|show| show.capabilities.iter().any(|c| c == "thinking"));
        self.thinks.insert(model.to_owned(), thinks);
        thinks
    }

    /// Re-reads models and saved conversations. Returns the model of the
    /// most recent conversation, for starting new ones.
    async fn refresh(&mut self) -> Option<String> {
        if let Some(client) = &self.client {
            match client.local_models().await {
                Ok(list) => {
                    let names = json!(list.iter().map(|m| &m.name).collect::<Vec<_>>()).to_string();
                    self.queue(move |mut c| c.as_mut().set_models(QString::from(&names)));
                    self.thinks.clear();
                }
                Err(e) => {
                    self.fail(&e.to_string());
                }
            }
        }
        self.publish_list();
        self.store
            .as_ref()
            .and_then(|s| s.list().ok())
            .and_then(|l| l.conversations.into_iter().find_map(|c| c.model))
    }

    /// Saves the open conversation once it has a message.
    fn save(&mut self) -> bool {
        self.save_if_started() && self.publish_list()
    }

    fn save_if_started(&mut self) -> bool {
        if self.conversation.messages.is_empty() {
            return true;
        }
        match &self.store {
            Some(store) => match store.save(&self.conversation) {
                Ok(()) => true,
                Err(e) => self.fail(&format!("Could not save this conversation: {e}")),
            },
            None => true,
        }
    }

    fn publish_list(&mut self) -> bool {
        let Some(store) = &self.store else {
            return true;
        };
        let (list, problem) = match store.list() {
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
                        json!({ "id": c.id, "title": c.title, "updatedAt": c.updated_at, "model": c.model })
                    })
                    .collect();
                (list, problem)
            }
            Err(e) => (Vec::new(), Some(e.to_string())),
        };
        let text = Value::Array(list).to_string();
        if !self.queue(move |mut c| c.as_mut().set_conversations(QString::from(&text))) {
            return false;
        }
        match problem {
            Some(p) => self.fail(&p),
            None => true,
        }
    }

    async fn publish_conversation(&mut self) -> bool {
        let can_think = match self.conversation.model.clone() {
            Some(model) => self.can_think(&model).await,
            None => false,
        };
        let text = conversation_json(&self.conversation).to_string();
        self.queue(move |mut c| {
            c.as_mut().set_conversation(QString::from(&text));
            if *c.can_think() != can_think {
                c.as_mut().set_can_think(can_think);
            }
        })
    }

    fn set_busy(&self, busy: bool) -> bool {
        self.queue(move |mut c| c.as_mut().set_busy(busy))
    }

    fn fail(&self, message: &str) -> bool {
        // The time tells repeated errors apart, so a closed one can
        // show again when it happens again.
        let at = armillary_core::chat::now_ms();
        let text = json!({ "message": message, "at": at }).to_string();
        self.queue(move |mut c| c.as_mut().set_error(QString::from(&text)))
    }

    fn queue(&self, f: impl FnOnce(Pin<&mut qobject::Chat>) + Send + 'static) -> bool {
        self.qt_thread.queue(f).is_ok()
    }
}

fn live_json(answer: &Answer) -> Value {
    json!({
        "content": answer.content,
        "display": markdown_with_line_breaks(&answer.content),
        "thinking": answer.thinking,
        "thinkingNow": answer.is_thinking(),
        "thinkingMs": answer.thinking_time().map(|d| d.as_millis() as u64),
        "waiting": answer.waiting_for_first_token(),
        "elapsedMs": answer.elapsed().as_millis() as u64,
    })
}

/// What the page needs to draw a conversation.
fn conversation_json(c: &Conversation) -> Value {
    let messages: Vec<Value> = c.messages.iter().map(message_json).collect();
    json!({
        "id": c.id,
        "title": c.title,
        "model": c.model,
        "think": c.think,
        "messages": messages,
    })
}

fn message_json(m: &Message) -> Value {
    json!({
        "role": m.role.name(),
        "content": m.content,
        // What the page renders; `content` is what Copy copies.
        "display": markdown_with_line_breaks(&m.content),
        "thinking": m.thinking,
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
