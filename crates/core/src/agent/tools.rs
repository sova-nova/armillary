//! The tools an agent chat offers the model: three that read and two that
//! change files.
//!
//! [`prepare`] checks a call. Reading runs at once; a change, or reading
//! a file that looks secret, comes back as a [`Proposal`] that does
//! nothing until [`apply`] is called with your approval. Every result is
//! the exact text the model receives, so the app can show it as is.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use similar::{ChangeTag, TextDiff};

use super::secrets::is_secret;
use super::workspace::{PathError, Workspace};

/// Text returned by one `read_file` call at most.
pub const READ_LIMIT: usize = 64 * 1024;
/// Larger files aren't read as text at all.
const MAX_READ_FILE: u64 = 16 << 20;
/// Files `write_file` may replace and `edit_file` may change, and the
/// largest content `write_file` takes.
const MAX_EDIT_FILE: u64 = 1 << 20;
const MAX_LIST: usize = 500;
const MAX_MATCHES: usize = 100;
/// Files larger than this are skipped by search.
const MAX_SEARCH_FILE: u64 = 4 << 20;
const MAX_SEARCH_FILES: usize = 20_000;
/// A matching line is shown up to this many characters.
const MAX_LINE_SHOWN: usize = 200;
/// Lines of context around each change in a diff.
const DIFF_CONTEXT: usize = 3;

/// What a call does, named as in the Agent Client Protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Read,
    Search,
    Edit,
}

/// A finished call: what the model receives, and a title for people.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub kind: Kind,
    pub title: String,
    pub text: String,
    /// False for errors and declined calls.
    pub ok: bool,
}

/// A call that waits for your approval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Proposal {
    pub kind: Kind,
    pub title: String,
    /// The file, absolute.
    pub path: PathBuf,
    /// The file looks secret: asked about every time, never covered by
    /// "allow edits for this chat".
    pub secret: bool,
    /// For changes: what the file becomes.
    pub diff: Option<Diff>,
    action: Action,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Action {
    /// `expected`: the SHA-256 the file must still have, or `None` when it
    /// must still not exist.
    Write {
        content: String,
        expected: Option<[u8; 32]>,
        done: String,
    },
    Read {
        start: usize,
        count: Option<usize>,
    },
}

/// A change to one file, both as whole texts (what ACP's diff carries)
/// and as a unified diff for display.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diff {
    pub path: PathBuf,
    /// `None` for a new file.
    pub old_text: Option<String>,
    pub new_text: String,
    pub unified: String,
    pub added: usize,
    pub removed: usize,
}

/// The result of checking a call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prepared {
    Done(Output),
    Ask(Proposal),
}

/// The tool definitions sent to Ollama with every request.
pub fn definitions() -> Value {
    let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": { "type": "object", "properties": properties, "required": required },
            },
        })
    };
    let path = |what: &str| json!({ "type": "string", "description": what });
    json!([
        tool(
            "list_directory",
            "List the files and folders in a folder of the workspace, with file sizes.",
            json!({ "path": path("Folder relative to the workspace; \".\" for the workspace itself.") }),
            &[],
        ),
        tool(
            "read_file",
            "Read a text file from the workspace. Long files come in parts; the result says where to continue.",
            json!({
                "path": path("File relative to the workspace."),
                "start_line": { "type": "integer", "description": "First line to read, counted from 1. Default 1." },
                "line_count": { "type": "integer", "description": "How many lines to read. Default: as many as fit." },
            }),
            &["path"],
        ),
        tool(
            "search_files",
            "Search the text of the workspace's files. Lowercase text matches any case. Returns file:line: text for each match.",
            json!({
                "text": { "type": "string", "description": "The exact text to find." },
                "path": path("Folder or file to search in, relative to the workspace. Default: the whole workspace."),
            }),
            &["text"],
        ),
        tool(
            "write_file",
            "Create a file, or replace a file's whole content. The user approves it first. To change part of a file, use edit_file instead.",
            json!({
                "path": path("File relative to the workspace. Missing folders are created."),
                "content": { "type": "string", "description": "The complete new content of the file." },
            }),
            &["path", "content"],
        ),
        tool(
            "edit_file",
            "Replace one piece of text in a file. old_text must match the file exactly, including spaces and line breaks, and appear only once. The user approves it first.",
            json!({
                "path": path("File relative to the workspace."),
                "old_text": { "type": "string", "description": "The exact text to replace, copied from the file." },
                "new_text": { "type": "string", "description": "The text to put in its place." },
            }),
            &["path", "old_text", "new_text"],
        ),
    ])
}

/// Checks a call and runs it if it only reads. Nothing is written here.
pub fn prepare(ws: &Workspace, name: &str, args: &Map<String, Value>) -> Prepared {
    let result = match name {
        "list_directory" => list_directory(ws, args),
        "read_file" => read_file(ws, args),
        "search_files" => search_files(ws, args),
        "write_file" => write_file(ws, args),
        "edit_file" => edit_file(ws, args),
        _ => Err(Failure::new(
            Kind::Read,
            format!("Call {name}"),
            format!(
                "There is no tool named {name}. The tools are list_directory, read_file, search_files, write_file and edit_file."
            ),
        )),
    };
    result.unwrap_or_else(|f| Prepared::Done(f.into_output()))
}

/// The kind and title of a call without checking or running it, for
/// calls that never ran.
pub fn describe(name: &str, args: &Map<String, Value>) -> (Kind, String) {
    let path = text_arg(args, "path").unwrap_or(".");
    match name {
        "list_directory" => (Kind::Read, format!("List {path}")),
        "read_file" => (Kind::Read, format!("Read {path}")),
        "search_files" => (
            Kind::Search,
            format!("Search for “{}”", text_arg(args, "text").unwrap_or("")),
        ),
        "write_file" => (Kind::Edit, format!("Write {path}")),
        "edit_file" => (Kind::Edit, format!("Edit {path}")),
        _ => (Kind::Read, format!("Call {name}")),
    }
}

/// Carries out an approved proposal. The checks run again first, since
/// the file may have changed while you were looking at the diff.
pub fn apply(ws: &Workspace, proposal: &Proposal) -> Output {
    let rel = ws.relative(&proposal.path);
    let result = match &proposal.action {
        Action::Read { start, count } => read_text(ws, &proposal.path, *start, *count)
            .map(|(_, text)| text)
            .map_err(|e| e.to_string()),
        Action::Write {
            content,
            expected,
            done,
        } => write_checked(ws, &proposal.path, &rel, content, *expected).map(|()| done.clone()),
    };
    let (text, ok) = match result {
        Ok(text) => (text, true),
        Err(message) => (format!("Error: {message}"), false),
    };
    Output {
        kind: proposal.kind,
        title: proposal.title.clone(),
        text,
        ok,
    }
}

/// What the model is told when you decline a call.
pub fn declined(proposal: &Proposal, reason: Option<&str>) -> Output {
    let mut text = "The user declined this call. Nothing was done.".to_owned();
    if let Some(reason) = reason.map(str::trim).filter(|r| !r.is_empty()) {
        text.push_str(&format!(" They said: {reason}"));
    }
    Output {
        kind: proposal.kind,
        title: proposal.title.clone(),
        text,
        ok: false,
    }
}

/// A call that failed before running: the model gets the message.
struct Failure {
    kind: Kind,
    title: String,
    message: String,
}

impl Failure {
    fn new(kind: Kind, title: impl Into<String>, message: impl Into<String>) -> Self {
        Failure {
            kind,
            title: title.into(),
            message: message.into(),
        }
    }

    fn into_output(self) -> Output {
        Output {
            kind: self.kind,
            title: self.title,
            text: format!("Error: {}", self.message),
            ok: false,
        }
    }
}

type Step = Result<Prepared, Failure>;

fn list_directory(ws: &Workspace, args: &Map<String, Value>) -> Step {
    let given = text_arg(args, "path").unwrap_or(".");
    let title = format!("List {given}");
    let fail = |m: String| Failure::new(Kind::Read, title.clone(), m);
    let dir = ws.existing(given).map_err(|e| fail(e.to_string()))?;
    let rel = ws.relative(&dir);
    if !dir.is_dir() {
        return Err(fail(format!(
            "{rel} is a file, not a folder; use read_file to read it"
        )));
    }
    let mut entries: Vec<(bool, String, String)> = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|e| fail(format!("can't open {rel}: {e}")))? {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == ".git" {
            continue;
        }
        let Ok(meta) = entry.path().symlink_metadata() else {
            continue;
        };
        let kind = meta.file_type();
        let (is_dir, shown) = if kind.is_symlink() {
            (false, format!("{name} (symlink)"))
        } else if kind.is_dir() {
            (true, format!("{name}/"))
        } else {
            (false, format!("{name}  ({})", size(meta.len())))
        };
        entries.push((is_dir, name.to_lowercase(), shown));
    }
    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let total = entries.len();
    let mut text = match total {
        0 => format!("{rel}: empty folder"),
        1 => format!("{rel}: 1 entry"),
        n => format!("{rel}: {n} entries"),
    };
    for (_, _, shown) in entries.iter().take(MAX_LIST) {
        text.push('\n');
        text.push_str(shown);
    }
    if total > MAX_LIST {
        text.push_str(&format!("\n[{} more not shown.]", total - MAX_LIST));
    }
    Ok(Prepared::Done(Output {
        kind: Kind::Read,
        title: format!("Listed {rel}"),
        text,
        ok: true,
    }))
}

fn read_file(ws: &Workspace, args: &Map<String, Value>) -> Step {
    let given = text_arg(args, "path").unwrap_or("");
    let title = format!("Read {given}");
    let fail = |m: String| Failure::new(Kind::Read, title.clone(), m);
    let path = ws.existing(given).map_err(|e| fail(e.to_string()))?;
    let rel = ws.relative(&path);
    if path.is_dir() {
        return Err(fail(format!(
            "{rel} is a folder; use list_directory to see what's in it"
        )));
    }
    let start = number_arg(args, "start_line")
        .map_err(fail)?
        .unwrap_or(1)
        .max(1);
    let count = number_arg(args, "line_count")
        .map_err(fail)?
        .filter(|&n| n > 0);
    if is_secret(&path) {
        return Ok(Prepared::Ask(Proposal {
            kind: Kind::Read,
            title: format!("Read {rel} (looks like it holds secrets)"),
            path,
            secret: true,
            diff: None,
            action: Action::Read { start, count },
        }));
    }
    let (title, text) = read_text(ws, &path, start, count).map_err(|e| fail(e.to_string()))?;
    Ok(Prepared::Done(Output {
        kind: Kind::Read,
        title,
        text,
        ok: true,
    }))
}

/// Lines `start..` of a text file, up to `count` lines and [`READ_LIMIT`]
/// bytes. Returns a title and the text for the model.
fn read_text(
    ws: &Workspace,
    path: &Path,
    start: usize,
    count: Option<usize>,
) -> Result<(String, String), String> {
    let rel = ws.relative(path);
    let text = text_file(path, &rel, MAX_READ_FILE)?;
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let total = lines.len();
    if total == 0 {
        return Ok((format!("Read {rel}"), format!("{rel} is empty.")));
    }
    if start > total {
        return Err(format!(
            "{rel} has only {total} lines; start_line {start} is past the end"
        ));
    }
    let wanted = count.unwrap_or(usize::MAX);
    let mut body = String::new();
    let mut end = start - 1;
    let mut cut_line = false;
    for line in lines.iter().skip(start - 1).take(wanted) {
        if body.len() + line.len() > READ_LIMIT {
            if body.is_empty() {
                // A single line longer than the limit: give its start.
                let mut cut = READ_LIMIT;
                while !line.is_char_boundary(cut) {
                    cut -= 1;
                }
                body.push_str(&line[..cut]);
                end += 1;
                cut_line = true;
            }
            break;
        }
        body.push_str(line);
        end += 1;
    }
    let whole = start == 1 && end == total && !cut_line;
    let title = if whole {
        format!("Read {rel}")
    } else {
        format!("Read {rel} (lines {start}–{end})")
    };
    let mut out = if whole {
        format!("{rel} ({}):\n", count_lines(total))
    } else {
        format!("{rel}, lines {start}–{end} of {total}:\n")
    };
    out.push_str(&body);
    if cut_line {
        out.push_str("\n[Line cut: it is too long to show whole.]");
    }
    if end < total {
        out.push_str(&format!(
            "\n[The file continues. Read again with start_line={} for more.]",
            end + 1
        ));
    }
    Ok((title, out))
}

fn search_files(ws: &Workspace, args: &Map<String, Value>) -> Step {
    let needle = text_arg(args, "text").unwrap_or("");
    let given = text_arg(args, "path").unwrap_or(".");
    let title = format!("Search for “{needle}”");
    let fail = |m: String| Failure::new(Kind::Search, title.clone(), m);
    if needle.is_empty() {
        return Err(fail("no text to search for was given".into()));
    }
    let base = ws.existing(given).map_err(|e| fail(e.to_string()))?;
    let rel_base = ws.relative(&base);
    // Lowercase text matches any case, like ripgrep's smart case.
    let fold = !needle.chars().any(char::is_uppercase);
    let needle_cmp = if fold {
        needle.to_lowercase()
    } else {
        needle.to_owned()
    };

    let walker = ignore::WalkBuilder::new(&base)
        .hidden(false)
        .follow_links(false)
        .require_git(false)
        .filter_entry(|e| e.file_name() != ".git")
        .build();
    let mut matches = Vec::new();
    let mut more = false;
    let mut files = 0;
    'files: for entry in walker.flatten() {
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        files += 1;
        if files > MAX_SEARCH_FILES {
            more = true;
            break;
        }
        let path = entry.path();
        if is_secret(path) || entry.metadata().map_or(true, |m| m.len() > MAX_SEARCH_FILE) {
            continue;
        }
        let Ok(bytes) = fs::read(path) else { continue };
        if is_binary(&bytes) {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        let rel = ws.relative(path);
        for (number, line) in text.lines().enumerate() {
            let hit = if fold {
                line.to_lowercase().contains(&needle_cmp)
            } else {
                line.contains(&needle_cmp)
            };
            if !hit {
                continue;
            }
            if matches.len() == MAX_MATCHES {
                more = true;
                break 'files;
            }
            matches.push(format!("{rel}:{}: {}", number + 1, shorten(line.trim())));
        }
    }

    let found = match (matches.len(), more) {
        (0, _) => "no matches".to_owned(),
        (1, false) => "1 match".to_owned(),
        (n, false) => format!("{n} matches"),
        (n, true) => format!("{n}+ matches"),
    };
    let place = if rel_base == "." {
        String::new()
    } else {
        format!(" in {rel_base}")
    };
    let mut text = format!("Searched for “{needle}”{place}: {found}.");
    for m in &matches {
        text.push('\n');
        text.push_str(m);
    }
    if more {
        text.push_str("\n[More matches not shown. Search for something more specific, or in a smaller folder.]");
    }
    Ok(Prepared::Done(Output {
        kind: Kind::Search,
        title: format!("Searched for “{needle}”{place}: {found}"),
        text,
        ok: true,
    }))
}

fn write_file(ws: &Workspace, args: &Map<String, Value>) -> Step {
    let given = text_arg(args, "path").unwrap_or("");
    let fail = |m: String| Failure::new(Kind::Edit, format!("Write {given}"), m);
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        return Err(fail(
            "no content was given; pass the complete new file as content".into(),
        ));
    };
    if content.len() as u64 > MAX_EDIT_FILE {
        return Err(fail(format!(
            "the content is {}; files of at most {} can be written",
            size(content.len() as u64),
            size(MAX_EDIT_FILE)
        )));
    }
    let path = ws.writable(given).map_err(|e| fail(e.to_string()))?;
    let rel = ws.relative(&path);
    let (old, expected) = match fs::symlink_metadata(&path) {
        Err(_) => (None, None),
        Ok(meta) if meta.is_dir() => {
            return Err(fail(format!("{rel} is a folder")));
        }
        Ok(_) => {
            let old = text_file(&path, &rel, MAX_EDIT_FILE).map_err(fail)?;
            let hash = sha256(old.as_bytes());
            (Some(old), Some(hash))
        }
    };
    if old.as_deref() == Some(content) {
        return Ok(Prepared::Done(Output {
            kind: Kind::Edit,
            title: format!("Write {rel}"),
            text: format!("{rel} already has exactly this content; nothing to change."),
            ok: true,
        }));
    }
    let lines = content.lines().count();
    let (title, done) = match &old {
        None => (
            format!("Create {rel}"),
            format!("Created {rel} ({}).", count_lines(lines)),
        ),
        Some(_) => (
            format!("Replace {rel}"),
            format!("Replaced the content of {rel} ({}).", count_lines(lines)),
        ),
    };
    Ok(Prepared::Ask(Proposal {
        kind: Kind::Edit,
        title,
        secret: is_secret(&path),
        diff: Some(diff(&path, &rel, old.as_deref(), content)),
        path,
        action: Action::Write {
            content: content.to_owned(),
            expected,
            done,
        },
    }))
}

fn edit_file(ws: &Workspace, args: &Map<String, Value>) -> Step {
    let given = text_arg(args, "path").unwrap_or("");
    let fail = |m: String| Failure::new(Kind::Edit, format!("Edit {given}"), m);
    let (Some(old_text), Some(new_text)) = (
        args.get("old_text").and_then(Value::as_str),
        args.get("new_text").and_then(Value::as_str),
    ) else {
        return Err(fail("both old_text and new_text are needed".into()));
    };
    if old_text.is_empty() {
        return Err(fail(
            "old_text is empty; copy the exact text to replace from the file".into(),
        ));
    }
    if old_text == new_text {
        return Err(fail(
            "old_text and new_text are the same; nothing would change".into(),
        ));
    }
    let path = match ws.writable(given) {
        Ok(path) if path.is_file() => path,
        Ok(_) => return Err(fail(PathError::NotFound(given.to_owned()).to_string())),
        Err(e) => return Err(fail(e.to_string())),
    };
    let rel = ws.relative(&path);
    let old = text_file(&path, &rel, MAX_EDIT_FILE).map_err(fail)?;
    let found = old.matches(old_text).count();
    if found == 0 {
        return Err(fail(format!(
            "old_text was not found in {rel}. Read the file again and copy the text exactly, including spaces and line breaks."
        )));
    }
    if found > 1 {
        return Err(fail(format!(
            "old_text appears {found} times in {rel}. Include more of the surrounding lines so it matches only once."
        )));
    }
    let new = old.replacen(old_text, new_text, 1);
    Ok(Prepared::Ask(Proposal {
        kind: Kind::Edit,
        title: format!("Edit {rel}"),
        secret: is_secret(&path),
        diff: Some(diff(&path, &rel, Some(&old), &new)),
        path,
        action: Action::Write {
            content: new,
            expected: Some(sha256(old.as_bytes())),
            done: format!("Edited {rel}."),
        },
    }))
}

/// Writes `content` to `path` all at once (a temporary file renamed over
/// it), only if the file is still what the diff was made from.
fn write_checked(
    ws: &Workspace,
    path: &Path,
    rel: &str,
    content: &str,
    expected: Option<[u8; 32]>,
) -> Result<(), String> {
    // The same checks as when the change was proposed.
    let again = ws
        .writable(&path.to_string_lossy())
        .map_err(|e| e.to_string())?;
    if again != path {
        return Err(format!(
            "{rel} now resolves somewhere else; nothing was written"
        ));
    }
    let current = fs::symlink_metadata(path);
    let mode = match (expected, &current) {
        (None, Err(_)) => None,
        (None, Ok(_)) => {
            return Err(format!(
                "{rel} was created by something else meanwhile; nothing was written. Read it before changing it."
            ));
        }
        (Some(_), Err(_)) => {
            return Err(format!("{rel} was deleted meanwhile; nothing was written"));
        }
        (Some(hash), Ok(meta)) => {
            let now = fs::read(path).map_err(|e| format!("can't read {rel}: {e}"))?;
            if !meta.is_file() || sha256(&now) != hash {
                return Err(format!(
                    "{rel} changed after the change was proposed, so nothing was written. Read it again and redo the change."
                ));
            }
            Some(meta.permissions().mode())
        }
    };

    let parent = path
        .parent()
        .ok_or_else(|| format!("{rel} has no folder"))?;
    fs::create_dir_all(parent).map_err(|e| format!("can't create the folder for {rel}: {e}"))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temp = parent.join(format!(
        ".{name}.armillary-{}-{stamp}.tmp",
        std::process::id()
    ));
    let result = (|| {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temp)?;
        file.write_all(content.as_bytes())?;
        if let Some(mode) = mode {
            file.set_permissions(fs::Permissions::from_mode(mode))?;
        }
        file.sync_all()?;
        fs::rename(&temp, path)
    })();
    result.map_err(|e| {
        let _ = fs::remove_file(&temp);
        format!("can't write {rel}: {e}")
    })
}

fn diff(path: &Path, rel: &str, old: Option<&str>, new: &str) -> Diff {
    let before = old.unwrap_or("");
    let text_diff = TextDiff::from_lines(before, new);
    let (mut added, mut removed) = (0, 0);
    for change in text_diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Insert => added += 1,
            ChangeTag::Delete => removed += 1,
            ChangeTag::Equal => {}
        }
    }
    let from = if old.is_some() {
        format!("a/{rel}")
    } else {
        "/dev/null".to_owned()
    };
    let unified = text_diff
        .unified_diff()
        .context_radius(DIFF_CONTEXT)
        .header(&from, &format!("b/{rel}"))
        .to_string();
    Diff {
        path: path.to_owned(),
        old_text: old.map(str::to_owned),
        new_text: new.to_owned(),
        unified,
        added,
        removed,
    }
}

/// A file's text, if it is a text file of at most `limit` bytes.
fn text_file(path: &Path, rel: &str, limit: u64) -> Result<String, String> {
    let meta = fs::metadata(path).map_err(|e| format!("can't open {rel}: {e}"))?;
    if meta.len() > limit {
        return Err(format!(
            "{rel} is {}; files of at most {} can be used here",
            size(meta.len()),
            size(limit)
        ));
    }
    let bytes = fs::read(path).map_err(|e| format!("can't read {rel}: {e}"))?;
    if is_binary(&bytes) {
        return Err(format!("{rel} is a binary file, not text"));
    }
    String::from_utf8(bytes).map_err(|_| format!("{rel} is not UTF-8 text"))
}

/// A NUL byte near the start marks a binary file, as git decides.
fn is_binary(bytes: &[u8]) -> bool {
    memchr::memchr(0, &bytes[..bytes.len().min(8192)]).is_some()
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// "1 line", "3 lines".
fn count_lines(n: usize) -> String {
    if n == 1 {
        "1 line".to_owned()
    } else {
        format!("{n} lines")
    }
}

fn text_arg<'a>(args: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// A whole number, also when a small model sends it as a string ("12").
fn number_arg(args: &Map<String, Value>, key: &str) -> Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(|n| Some(n as usize))
            .ok_or_else(|| format!("{key} must be a whole number of at least 1")),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => s
            .trim()
            .parse()
            .map(Some)
            .map_err(|_| format!("{key} must be a whole number, not {s:?}")),
        Some(other) => Err(format!("{key} must be a whole number, not {other}")),
    }
}

fn shorten(line: &str) -> String {
    match line.char_indices().nth(MAX_LINE_SHOWN) {
        Some((cut, _)) => format!("{}…", &line[..cut]),
        None => line.to_owned(),
    }
}

fn size(bytes: u64) -> String {
    match bytes {
        0..1024 => format!("{bytes} B"),
        1024..1_048_576 => format!("{:.1} KiB", bytes as f64 / 1024.0),
        _ => format!("{:.1} MiB", bytes as f64 / 1_048_576.0),
    }
}

#[cfg(test)]
mod tests {
    use super::super::workspace::tests::Scratch;
    use super::*;
    use std::os::unix::fs::symlink;

    fn args(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    fn run(ws: &Workspace, name: &str, value: Value) -> Output {
        match prepare(ws, name, &args(value)) {
            Prepared::Done(output) => output,
            Prepared::Ask(p) => panic!("{name} asked for approval: {}", p.title),
        }
    }

    fn ask(ws: &Workspace, name: &str, value: Value) -> Proposal {
        match prepare(ws, name, &args(value)) {
            Prepared::Ask(proposal) => proposal,
            Prepared::Done(o) => panic!("{name} did not ask: {}", o.text),
        }
    }

    #[test]
    fn definitions_name_all_five_tools() {
        let names: Vec<String> = definitions()
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            names,
            [
                "list_directory",
                "read_file",
                "search_files",
                "write_file",
                "edit_file"
            ]
        );
    }

    #[test]
    fn lists_folders_first_and_hides_git() {
        let s = Scratch::new("list");
        let ws = s.ws();
        fs::create_dir(ws.root().join(".git")).unwrap();
        fs::write(ws.root().join("README.md"), "hello").unwrap();
        let out = run(&ws, "list_directory", json!({}));
        assert!(out.ok);
        assert_eq!(out.title, "Listed .");
        assert_eq!(out.text, ".: 2 entries\nsrc/\nREADME.md  (5 B)");
        let out = run(&ws, "list_directory", json!({ "path": "src/main.rs" }));
        assert!(!out.ok && out.text.contains("use read_file"));
    }

    #[test]
    fn reads_in_parts_and_says_where_to_continue() {
        let s = Scratch::new("read");
        let ws = s.ws();
        let body: String = (1..=10).map(|i| format!("line {i}\n")).collect();
        fs::write(ws.root().join("ten.txt"), &body).unwrap();

        let out = run(&ws, "read_file", json!({ "path": "ten.txt" }));
        assert_eq!(out.title, "Read ten.txt");
        assert_eq!(out.text, format!("ten.txt (10 lines):\n{body}"));

        let out = run(
            &ws,
            "read_file",
            json!({ "path": "ten.txt", "start_line": "3", "line_count": 2 }),
        );
        assert_eq!(out.title, "Read ten.txt (lines 3–4)");
        assert_eq!(
            out.text,
            "ten.txt, lines 3–4 of 10:\nline 3\nline 4\n\n[The file continues. Read again with start_line=5 for more.]"
        );
        let out = run(
            &ws,
            "read_file",
            json!({ "path": "ten.txt", "start_line": 11 }),
        );
        assert!(!out.ok && out.text.contains("only 10 lines"));
        let out = run(
            &ws,
            "read_file",
            json!({ "path": "ten.txt", "start_line": "x" }),
        );
        assert!(!out.ok && out.text.contains("whole number"));
    }

    #[test]
    fn long_files_stop_at_the_read_limit() {
        let s = Scratch::new("long");
        let ws = s.ws();
        let line = format!("{}\n", "x".repeat(99));
        fs::write(ws.root().join("big.txt"), line.repeat(1000)).unwrap();
        let out = run(&ws, "read_file", json!({ "path": "big.txt" }));
        let shown = READ_LIMIT / 100;
        assert!(out.title.ends_with(&format!("(lines 1–{shown})")));
        assert!(
            out.text
                .ends_with(&format!("start_line={} for more.]", shown + 1))
        );
        fs::write(ws.root().join("one.txt"), "y".repeat(READ_LIMIT * 2)).unwrap();
        let out = run(&ws, "read_file", json!({ "path": "one.txt" }));
        assert!(out.text.contains("[Line cut"));
    }

    #[test]
    fn refuses_binary_and_outside_files() {
        let s = Scratch::new("binary");
        let ws = s.ws();
        fs::write(ws.root().join("blob.bin"), [1u8, 0, 2]).unwrap();
        let out = run(&ws, "read_file", json!({ "path": "blob.bin" }));
        assert_eq!(out.text, "Error: blob.bin is a binary file, not text");
        let out = run(&ws, "read_file", json!({ "path": "../outside/secret.txt" }));
        assert!(!out.ok && out.text.contains("outside the workspace"));
        let out = run(&ws, "nope", json!({}));
        assert!(!out.ok && out.text.contains("no tool named nope"));
    }

    #[test]
    fn secret_files_ask_before_reading_and_are_never_searched() {
        let s = Scratch::new("secret");
        let ws = s.ws();
        fs::write(ws.root().join(".env"), "TOKEN=hunter2\n").unwrap();
        let proposal = ask(&ws, "read_file", json!({ "path": ".env" }));
        assert!(proposal.secret && proposal.diff.is_none());
        assert_eq!(proposal.title, "Read .env (looks like it holds secrets)");
        let out = run(&ws, "search_files", json!({ "text": "hunter2" }));
        assert_eq!(out.text, "Searched for “hunter2”: no matches.");
        let out = apply(&ws, &proposal);
        assert!(out.ok && out.text.contains("TOKEN=hunter2"));
        let out = declined(&proposal, Some("  not that one "));
        assert_eq!(
            out.text,
            "The user declined this call. Nothing was done. They said: not that one"
        );
    }

    #[test]
    fn searches_with_smart_case_and_respects_gitignore() {
        let s = Scratch::new("search");
        let ws = s.ws();
        fs::write(
            ws.root().join("src/lib.rs"),
            "fn Parse() {}\nfn other() {}\n// parse here\n",
        )
        .unwrap();
        fs::write(ws.root().join(".gitignore"), "target/\n").unwrap();
        fs::create_dir(ws.root().join("target")).unwrap();
        fs::write(ws.root().join("target/out.rs"), "parse\n").unwrap();
        symlink(s.dir.join("outside"), ws.root().join("link-out")).unwrap();
        fs::write(s.dir.join("outside/x.rs"), "parse\n").unwrap();

        let out = run(&ws, "search_files", json!({ "text": "parse" }));
        assert_eq!(
            out.text,
            "Searched for “parse”: 2 matches.\nsrc/lib.rs:1: fn Parse() {}\nsrc/lib.rs:3: // parse here"
        );
        let out = run(
            &ws,
            "search_files",
            json!({ "text": "Parse", "path": "src" }),
        );
        assert_eq!(out.title, "Searched for “Parse” in src: 1 match");
        let out = run(&ws, "search_files", json!({ "text": "" }));
        assert!(!out.ok);
    }

    #[test]
    fn search_stops_at_the_match_limit() {
        let s = Scratch::new("many");
        let ws = s.ws();
        fs::write(ws.root().join("many.txt"), "hit\n".repeat(150)).unwrap();
        let out = run(&ws, "search_files", json!({ "text": "hit" }));
        assert!(out.title.ends_with("100+ matches"));
        assert!(out.text.contains("[More matches not shown."));
    }

    #[test]
    fn edits_wait_for_approval_and_then_write() {
        let s = Scratch::new("edit");
        let ws = s.ws();
        let main = ws.root().join("src/main.rs");
        let proposal = ask(
            &ws,
            "edit_file",
            json!({
                "path": "src/main.rs", "old_text": "fn main() {}", "new_text": "fn main() {\n    println!(\"hi\");\n}"
            }),
        );
        assert_eq!(proposal.title, "Edit src/main.rs");
        assert!(!proposal.secret);
        let diff = proposal.diff.as_ref().unwrap();
        assert_eq!((diff.added, diff.removed), (3, 1));
        assert!(
            diff.unified
                .starts_with("--- a/src/main.rs\n+++ b/src/main.rs\n")
        );
        assert_eq!(diff.old_text.as_deref(), Some("fn main() {}\n"));
        // Nothing is written before approval.
        assert_eq!(fs::read_to_string(&main).unwrap(), "fn main() {}\n");

        let out = apply(&ws, &proposal);
        assert!(out.ok, "{}", out.text);
        assert_eq!(
            fs::read_to_string(&main).unwrap(),
            "fn main() {\n    println!(\"hi\");\n}\n"
        );
        // No temporary file is left behind.
        assert_eq!(fs::read_dir(ws.root().join("src")).unwrap().count(), 1);
    }

    #[test]
    fn edit_errors_tell_the_model_what_to_do() {
        let s = Scratch::new("edit-errors");
        let ws = s.ws();
        fs::write(ws.root().join("twice.txt"), "a\na\n").unwrap();
        let cases = [
            (
                json!({ "path": "twice.txt", "old_text": "b", "new_text": "c" }),
                "was not found",
            ),
            (
                json!({ "path": "twice.txt", "old_text": "a", "new_text": "c" }),
                "appears 2 times",
            ),
            (
                json!({ "path": "twice.txt", "old_text": "", "new_text": "c" }),
                "old_text is empty",
            ),
            (
                json!({ "path": "twice.txt", "old_text": "a", "new_text": "a" }),
                "the same",
            ),
            (
                json!({ "path": "twice.txt", "old_text": "a" }),
                "both old_text and new_text",
            ),
            (
                json!({ "path": "nope.txt", "old_text": "a", "new_text": "b" }),
                "doesn't exist",
            ),
            (
                json!({ "path": "../outside/secret.txt", "old_text": "o", "new_text": "x" }),
                "outside the workspace",
            ),
        ];
        for (value, expected) in cases {
            let out = run(&ws, "edit_file", value.clone());
            assert!(
                !out.ok && out.text.contains(expected),
                "{value}: {}",
                out.text
            );
        }
    }

    #[test]
    fn writes_new_files_into_new_folders_keeping_permissions_of_old_ones() {
        let s = Scratch::new("write");
        let ws = s.ws();
        let proposal = ask(
            &ws,
            "write_file",
            json!({ "path": "docs/a/notes.md", "content": "one\ntwo\n" }),
        );
        assert_eq!(proposal.title, "Create docs/a/notes.md");
        let diff = proposal.diff.clone().unwrap();
        assert!(diff.old_text.is_none() && diff.unified.starts_with("--- /dev/null\n"));
        assert!(apply(&ws, &proposal).ok);
        assert_eq!(
            fs::read_to_string(ws.root().join("docs/a/notes.md")).unwrap(),
            "one\ntwo\n"
        );

        let script = ws.root().join("run.sh");
        fs::write(&script, "echo old\n").unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let proposal = ask(
            &ws,
            "write_file",
            json!({ "path": "run.sh", "content": "echo new\n" }),
        );
        assert_eq!(proposal.title, "Replace run.sh");
        {
            let o = apply(&ws, &proposal);
            assert!(o.ok, "{}", o.text);
        }
        assert_eq!(
            fs::metadata(&script).unwrap().permissions().mode() & 0o777,
            0o755
        );

        let out = run(
            &ws,
            "write_file",
            json!({ "path": "run.sh", "content": "echo new\n" }),
        );
        assert!(out.ok && out.text.contains("nothing to change"));
    }

    #[test]
    fn nothing_is_written_if_the_file_changed_meanwhile() {
        let s = Scratch::new("changed");
        let ws = s.ws();
        let main = ws.root().join("src/main.rs");
        let proposal = ask(
            &ws,
            "edit_file",
            json!({ "path": "src/main.rs", "old_text": "main", "new_text": "start" }),
        );
        fs::write(&main, "fn main() { changed }\n").unwrap();
        let out = apply(&ws, &proposal);
        assert!(!out.ok && out.text.contains("changed after the change was proposed"));
        assert_eq!(
            fs::read_to_string(&main).unwrap(),
            "fn main() { changed }\n"
        );

        let proposal = ask(
            &ws,
            "write_file",
            json!({ "path": "new.txt", "content": "mine" }),
        );
        fs::write(ws.root().join("new.txt"), "theirs").unwrap();
        let out = apply(&ws, &proposal);
        assert!(!out.ok && out.text.contains("created by something else"));

        // A symlink put in place of the file after the proposal.
        let proposal = ask(
            &ws,
            "write_file",
            json!({ "path": "late.txt", "content": "x" }),
        );
        symlink(s.dir.join("outside/secret.txt"), ws.root().join("late.txt")).unwrap();
        let out = apply(&ws, &proposal);
        assert!(!out.ok, "{}", out.text);
        assert_eq!(
            fs::read_to_string(s.dir.join("outside/secret.txt")).unwrap(),
            "outside"
        );
    }

    #[test]
    fn never_writes_through_symlinks_or_outside() {
        let s = Scratch::new("write-escape");
        let ws = s.ws();
        symlink(s.dir.join("outside/secret.txt"), ws.root().join("link.txt")).unwrap();
        symlink(s.dir.join("outside"), ws.root().join("dir-link")).unwrap();
        for path in [
            "link.txt",
            "dir-link/new.txt",
            "../outside/new.txt",
            "/tmp/armillary-escape.txt",
        ] {
            let out = run(
                &ws,
                "write_file",
                json!({ "path": path, "content": "pwned" }),
            );
            assert!(!out.ok, "{path}: {}", out.text);
        }
        assert_eq!(
            fs::read_to_string(s.dir.join("outside/secret.txt")).unwrap(),
            "outside"
        );
        assert!(!s.dir.join("outside/new.txt").exists());
    }

    #[test]
    fn writing_a_secret_file_is_marked_secret() {
        let s = Scratch::new("secret-write");
        let ws = s.ws();
        let proposal = ask(
            &ws,
            "write_file",
            json!({ "path": ".env", "content": "A=1\n" }),
        );
        assert!(proposal.secret);
    }
}
